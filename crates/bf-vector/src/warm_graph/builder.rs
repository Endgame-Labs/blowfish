use super::{
    HotGraph, check, quant,
    vamana::{self, LINKS, Neighbors},
};
use crate::{Error, Result, rabitq::RaBitQ};
use half::f16;
use numkong::Dot;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::sync::Arc;
/// Rows one pool task encodes at a time.
const BLOCK_ROWS: usize = 64;
/// The encoded form of a block of consecutive source rows.
struct Block {
    values: Vec<i8>,
    scales: Vec<f32>,
    norms: Vec<crate::CosineNorm>,
    /// The sum of the block's normalized rows, added in row order.
    sum: Vec<f64>,
    /// The first normalized row of the block.
    first: Vec<f32>,
}
fn encode_block(
    transform: &RaBitQ,
    dims: usize,
    packed: &[u8],
    cancelled: &(impl Fn() -> bool + Sync),
) -> Result<Block> {
    let rows = packed.len() / (dims * 2);
    let mut block = Block {
        values: Vec::with_capacity(rows * dims.next_power_of_two()),
        scales: Vec::with_capacity(rows),
        norms: Vec::with_capacity(rows),
        sum: vec![0.; dims],
        first: Vec::new(),
    };
    for row in packed.chunks_exact(dims * 2) {
        check(cancelled)?;
        let values = row
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_le_bytes(*b))
            .collect::<Vec<_>>();
        // SAFETY: both transparent half wrappers have identical layout and alignment.
        let half = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<numkong::f16>(), values.len())
        };
        let original = values.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
        block.norms.push(crate::CosineNorm::new(&original)?);
        let inv = 1. / numkong::f16::dot(half, half).unwrap().sqrt();
        let normalized = if inv.is_finite() && inv > 0. {
            values.iter().map(|x| x.to_f32() * inv).collect::<Vec<_>>()
        } else {
            let norm = values
                .iter()
                .map(|x| x.to_f64().powi(2))
                .sum::<f64>()
                .sqrt();
            values
                .iter()
                .map(|x| (x.to_f64() / norm) as f32)
                .collect::<Vec<_>>()
        };
        if block.first.is_empty() {
            block.first.clone_from(&normalized);
        }
        for (sum, value) in block.sum.iter_mut().zip(&normalized) {
            *sum += f64::from(*value);
        }
        let (values, scale) = quant::encode(&transform.rotate(&normalized));
        block.scales.push(scale);
        block.values.extend(values);
    }
    Ok(block)
}
/// Streaming SQ8 collector for a disposable, whole-tier row graph.
/// Final code arrays are filled directly under the caller's memory reservation. Run collection
/// and `finish` on a bounded CPU pool. Original f16 rows are never retained or reread.
pub struct HotGraphBuilder {
    codes: quant::Codes,
    transform: RaBitQ,
    dims: usize,
    count: usize,
    rows: Vec<u32>,
    sum: Vec<f64>,
    first: Vec<f32>,
    norms: Vec<crate::CosineNorm>,
    encode_seconds: f64,
    crew: Option<Arc<dyn vamana::Crew + Send>>,
}
impl HotGraphBuilder {
    /// Reserve final SQ8 arrays without creating temporary files. At most `count` rows may
    /// be appended, in immutable source-leaf order. The caller reserves the complete build.
    pub fn new(dims: usize, count: usize) -> Result<Self> {
        if HotGraph::reservation(count, dims, 1, 1).is_none() {
            return Err(Error::InvalidInput("unsupported graph source shape".into()));
        }
        let values: Vec<i8> = Vec::with_capacity(count * dims.next_power_of_two());
        quant::advise_huge(values.as_ptr(), values.capacity());
        Ok(Self {
            codes: quant::Codes {
                dims: dims.next_power_of_two(),
                values,
                scales: Vec::with_capacity(count),
                dot: quant::dot_kernel(),
            },
            transform: RaBitQ::new(dims, 42)?,
            dims,
            count,
            rows: Vec::with_capacity(count),
            sum: vec![0.; dims],
            first: Vec::new(),
            norms: Vec::with_capacity(count),
            encode_seconds: 0.,
            crew: None,
        })
    }
    /// Append little-endian f16 rows. Immutable tier coordinates are preserved explicitly;
    /// graph node IDs follow arrival order. Nonfinite and zero vectors are rejected.
    /// Cancellation is checked for each row. Drop the builder after a cancellation error.
    pub fn append(
        &mut self,
        rows: &[u32],
        packed: &[u8],
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> Result<()> {
        if self.rows.len().saturating_add(rows.len()) > self.count
            || rows.len().checked_mul(self.dims * 2) != Some(packed.len())
        {
            return Err(Error::InvalidInput("invalid graph source rows".into()));
        }
        let started = std::time::Instant::now();
        // Validate the entire append before changing its logical state.
        for row in packed.chunks_exact(self.dims * 2) {
            check(cancelled)?;
            let norm = row
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b).to_f64().powi(2))
                .sum::<f64>();
            if !norm.is_finite() || norm == 0. {
                return Err(Error::InvalidInput(
                    "graph requires finite, nonzero rows".into(),
                ));
            }
        }
        // Rows are independent until the running sum, so blocks of rows are encoded across the
        // pool (the caller runs inside it) and joined in order: the codes, scales, and norms land
        // exactly where a serial pass put them, and the sum adds the block sums in block order.
        // Round G40 measured this pass as the largest single-threaded stretch of a rebuild.
        let (dims, transform) = (self.dims, &self.transform);
        let blocks = packed
            .par_chunks(BLOCK_ROWS * dims * 2)
            .map(|block| encode_block(transform, dims, block, cancelled))
            .collect::<Result<Vec<_>>>()?;
        for block in blocks {
            if self.first.is_empty() {
                self.first = block.first;
            }
            for (sum, add) in self.sum.iter_mut().zip(&block.sum) {
                *sum += *add;
            }
            self.norms.extend(block.norms);
            self.codes.scales.extend(block.scales);
            self.codes.values.extend(block.values);
        }
        self.rows.extend_from_slice(rows);
        self.encode_seconds += started.elapsed().as_secs_f64();
        Ok(())
    }
    /// Run the graph's point insertions on `crew` instead of the current rayon pool.
    #[must_use]
    pub fn with_crew(mut self, crew: Arc<dyn vamana::Crew + Send>) -> Self {
        self.crew = Some(crew);
        self
    }
    /// Build one monolithic degree-48 SQ8 Vamana graph, with two passes and bounded adjacency.
    /// Construction checks cancellation between source rows, graph points, and bounded phases.
    pub fn finish(self, cancelled: &(impl Fn() -> bool + Sync)) -> Result<HotGraph> {
        Ok(self.finish_with(&vamana::Plan::production(), cancelled)?.0)
    }
    /// [`HotGraphBuilder::finish`] with the passes given, and what each pass spent. Measurement
    /// rounds use it to build a graph after fewer passes or at another beam.
    #[doc(hidden)]
    pub fn finish_with(
        self,
        plan: &vamana::Plan,
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> Result<(HotGraph, Vec<vamana::PassProfile>)> {
        self.finish_inner(plan, None, cancelled)
    }
    /// Build as [`HotGraphBuilder::finish`] does, but hand `first` a complete, servable graph the
    /// moment the first pass has finished (Round G41), then run the remaining passes and return the
    /// final graph. The two graphs share their codes and one-bit codes, and nothing the later
    /// passes do changes the first graph. Returns after the last pass.
    pub fn finish_staged(
        self,
        plan: &vamana::Plan,
        mut first: impl FnMut(HotGraph) -> Result<()>,
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> Result<(HotGraph, Vec<vamana::PassProfile>)> {
        self.finish_inner(plan, Some(&mut first), cancelled)
    }
    /// The build behind [`HotGraphBuilder::finish`] and [`HotGraphBuilder::finish_staged`]: without a
    /// `first`, no graph is made after the first pass, so a build nobody serves early does not pay
    /// for one (its flat links, and the copies of the row tables).
    fn finish_inner(
        mut self,
        plan: &vamana::Plan,
        mut first: Option<&mut dyn FnMut(HotGraph) -> Result<()>>,
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> Result<(HotGraph, Vec<vamana::PassProfile>)> {
        check(cancelled)?;
        if self.rows.len() != self.count
            || self.codes.values.len() != self.count * self.codes.dims
            || self.codes.scales.len() != self.count
            || self.norms.len() != self.count
        {
            return Err(Error::InvalidInput("incomplete graph source".into()));
        }
        let mut sorted = self.rows.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|p| p[0] == p[1]) {
            return Err(Error::InvalidInput("duplicate tier row".into()));
        }
        drop(sorted);
        let count = self.count;
        let codes = Arc::new(self.codes);
        let norm = self.sum.iter().map(|x| x * x).sum::<f64>().sqrt();
        let center = if norm > 0. {
            self.sum.iter().map(|x| (x / norm) as f32).collect()
        } else {
            self.first.clone()
        };
        let (query, scale) = codes.prepare(&center);
        let mut best = (0, f32::INFINITY);
        for id in 0..count as u32 {
            check(cancelled)?;
            let distance = codes.score(&query, scale, id);
            if distance < best.1 {
                best = (id, distance);
            }
        }
        let started = std::time::Instant::now();
        let bits = Arc::new(super::binary::Bits::new(&codes, cancelled)?);
        let bits_seconds = started.elapsed().as_secs_f64();
        let rows = std::mem::take(&mut self.rows);
        // A dense row-to-node table when tier row numbers are within 4x the node count.
        let top = rows.iter().max().map_or(0, |m| *m as usize + 1);
        let mut table = Vec::new();
        if top <= count.saturating_mul(4) {
            table = vec![u32::MAX; top];
            for (node, row) in rows.iter().enumerate() {
                table[*row as usize] = node as u32;
            }
        }
        let norms = std::mem::take(&mut self.norms);
        let encode = self.encode_seconds;
        let dims = self.dims;
        let entry = best.0;
        let graph_of = |lists: &mut dyn Iterator<Item = Neighbors>,
                        phases: super::BuildPhases,
                        rows: Vec<u32>,
                        nodes: Vec<u32>,
                        norms: Vec<crate::CosineNorm>|
         -> Result<HotGraph> {
            let mut links = Vec::with_capacity(count);
            let mut degrees = Vec::with_capacity(count);
            for (id, neighbors) in lists.enumerate() {
                check(cancelled)?;
                let mut row = [0; LINKS];
                let mut used = neighbors.as_slice().len();
                row[..used].copy_from_slice(neighbors.as_slice());
                for other in [(id + 1) % count, (id + count - 1) % count] {
                    if other != id && !row[..used].contains(&(other as u32)) {
                        row[used] = other as u32;
                        used += 1;
                    }
                }
                links.push(row);
                degrees.push(used as u8);
            }
            Ok(HotGraph {
                phases,
                dims,
                rows,
                nodes,
                links,
                degrees,
                entries: vec![entry],
                codes: codes.clone(),
                bits: bits.clone(),
                norms,
            })
        };
        let (lists, passes) = vamana::build(
            &codes,
            &bits,
            entry,
            plan,
            &mut |lists, pass| {
                let Some(first) = first.as_deref_mut() else {
                    return Ok(());
                };
                let layout = std::time::Instant::now();
                let phases = super::BuildPhases {
                    encode,
                    bits: bits_seconds,
                    pass1: pass.wall,
                    pass2: 0.,
                    layout: 0.,
                };
                let mut graph = graph_of(
                    &mut lists.iter().map(|row| *row.read()),
                    phases,
                    rows.clone(),
                    table.clone(),
                    norms.clone(),
                )?;
                graph.phases.layout = layout.elapsed().as_secs_f64();
                first(graph)
            },
            self.crew.as_deref().unwrap_or(&vamana::Rayon),
            cancelled,
        )?;
        let layout_started = std::time::Instant::now();
        let phases = super::BuildPhases {
            encode,
            bits: bits_seconds,
            pass1: passes.first().map_or(0., |p| p.wall),
            pass2: passes.get(1).map_or(0., |p| p.wall),
            layout: 0.,
        };
        let mut graph = graph_of(
            &mut lists.into_iter().map(RwLock::into_inner),
            phases,
            rows,
            table,
            norms,
        )?;
        graph.phases.layout = layout_started.elapsed().as_secs_f64();
        Ok((graph, passes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Round G40: rows are encoded across the pool in blocks, but the codes, scales, and norms are
    /// those of the rows one at a time, however the source splits its appends.
    #[test]
    fn parallel_encoding_matches_per_row_encoding_for_any_split() {
        let (dims, n) = (24, 700);
        let packed = (0..n)
            .flat_map(|id| {
                (0..dims)
                    .map(move |d| ((id * 31 + d * 17) as f32 * 0.071).sin() + 0.01 * d as f32)
                    .flat_map(|x| f16::from_f32(x).to_le_bytes())
            })
            .collect::<Vec<_>>();
        let rows = (0..n as u32).collect::<Vec<_>>();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let build = |split: usize| {
            let mut b = HotGraphBuilder::new(dims, n).unwrap();
            pool.install(|| {
                for (part, ids) in rows.chunks(split).enumerate() {
                    let at = part * split * dims * 2;
                    b.append(ids, &packed[at..at + ids.len() * dims * 2], &|| false)
                        .unwrap();
                }
            });
            b
        };
        let (whole, pieces, singles) = (build(n), build(37), build(1));
        for other in [&pieces, &singles] {
            assert_eq!(whole.codes.values, other.codes.values);
            assert_eq!(whole.codes.scales, other.codes.scales);
            assert_eq!(format!("{:?}", whole.norms), format!("{:?}", other.norms));
        }
        assert_eq!(whole.codes.scales.len(), n);
    }
}
