//! Disposable, bounded-memory row graphs for warm immutable tiers of any dense metric and type.
//!
//! Source rows fill the final code arrays directly. Construction retains global SQ8
//! and fixed-capacity adjacency, without a full f16 corpus or spatial partitions. Nothing here
//! defines a bucket format. Construction runs on the caller's rayon pool.
mod binary;
mod builder;
#[cfg(feature = "diag")]
mod diag;
mod navigation;
mod quant;
mod stitch;
mod vamana;
mod vectors;
use crate::{Error, Result, RoaringBitmap, rabitq};
pub use builder::HotGraphBuilder;
#[cfg(feature = "diag")]
pub use diag::DiagWalk;
pub use quant::dot_i8;
use rayon::prelude::*;
use std::sync::{
    Arc, Weak,
    atomic::{AtomicBool, Ordering},
};
pub use stitch::{BRIDGES, Candidate, Stitch, StitchStats, UP_CAP};
use vamana::LINKS;
pub use vamana::{Crew, Pass, PassProfile, Plan, Rayon};
/// Bytes of one flat link row.
const LINK_ROW: usize = LINKS * 4;
/// Minimum rows in a parallel scan chunk or a separately packed scan.
const MIN_SCAN_CHUNK: usize = 8192;

/// Rows of one scan chunk: the allowed rows split over two chunks per pool thread, but never
/// below 8,192 rows, so a small scan stays on one thread and pays no fan-out.
fn scan_chunk(allowed: usize, threads: usize) -> usize {
    allowed.div_ceil(threads.max(1) * 2).max(MIN_SCAN_CHUNK)
}

/// Remembers the first `true` a parallel worker saw from `cancelled`. A flag that can flip back
/// (memory pressure that passes) must not let a build that skipped rows look complete, so the
/// final check reads the latch, not the closure.
pub(crate) struct Latch(std::sync::atomic::AtomicBool);
impl Latch {
    pub(crate) fn new() -> Self {
        Self(std::sync::atomic::AtomicBool::new(false))
    }
    /// Polls `cancelled`, latching a `true`. Workers skip their row when this returns true.
    pub(crate) fn poll(&self, cancelled: &impl Fn() -> bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.0.load(Relaxed) {
            return true;
        }
        if cancelled() {
            self.0.store(true, Relaxed);
            return true;
        }
        false
    }
    /// An `Interrupted` error when any worker skipped work, or `cancelled` says so now.
    pub(crate) fn check(&self, cancelled: &(impl Fn() -> bool + Sync)) -> Result<()> {
        if self.0.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(interrupted());
        }
        check(cancelled)
    }
}

fn interrupted() -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::Interrupted,
        "graph construction cancelled",
    ))
}

fn check(cancelled: &(impl Fn() -> bool + Sync)) -> Result<()> {
    if cancelled() {
        Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "graph construction cancelled",
        )))
    } else {
        Ok(())
    }
}
/// Wall seconds of each construction phase (the encode is the sum over every `append`).
#[derive(Clone, Copy, Debug, Default)]
pub struct BuildPhases {
    /// Normalizing, rotating, and SQ8-encoding the source rows.
    pub encode: f64,
    /// One-bit codes.
    pub bits: f64,
    /// The first Vamana pass (alpha 1.0).
    pub pass1: f64,
    /// The second Vamana pass (alpha 1.2).
    pub pass2: f64,
    /// Flattening the adjacency into the serving layout.
    pub layout: f64,
}
/// Immutable graph, rotated SQ8 codes, and original tier-row coordinates.
pub struct HotGraph {
    phases: BuildPhases,
    dims: usize,
    rows: Vec<u32>,
    links: Vec<[u32; LINKS]>,
    degrees: Vec<u8>,
    entries: Vec<u32>,
    codes: Arc<quant::Codes>,
    norms: Vec<crate::CosineNorm>,
    /// Graph node of each tier row (`u32::MAX` where the tier row is not a node), or empty when
    /// the tier's row numbers are too sparse for a dense table. Serves [`HotGraph::scan`].
    nodes: Vec<u32>,
    /// One-bit codes, which screen the rows of a filtered scan.
    bits: Arc<binary::Bits>,
}
/// Reusable per-query exact visitation and bounded beam.
pub struct HotScratch(navigation::Scratch);
/// Graph nodes selected by a filter, in code-storage order for reuse between queries.
pub struct HotScanRows {
    graph: Weak<binary::Bits>,
    nodes: Vec<u32>,
    packed: Option<binary::Bits>,
}
impl HotGraph {
    /// How long each construction phase took.
    pub fn phases(&self) -> BuildPhases {
        self.phases
    }
    /// Number of graph nodes.
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    /// Whether this graph contains no nodes.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    /// Original vector dimensions, before rotation padding.
    pub fn dims(&self) -> usize {
        self.dims
    }
    /// Capacities retained by the graph, excluding allocator overhead and query scratch.
    pub fn resident_bytes(&self) -> u64 {
        (self.rows.capacity() * 4
            + self.links.capacity() * LINK_ROW
            + self.degrees.capacity()
            + self.entries.capacity() * 4
            + self.codes.values.capacity()
            + self.codes.scales.capacity() * 4
            + self.codes.energy.capacity() * 4
            + self.norms.capacity() * 4
            + self.nodes.capacity() * 4
            + self.bits.bytes()) as u64
    }
    /// Bytes a row adds that a graph does not share with the graph built from the same codes after
    /// another pass: its flat links, degree, row, node-table slot, and norm.
    pub const OWN_BYTES_PER_ROW: u64 = 4 + LINK_ROW as u64 + 1 + 4 + 4;
    /// Capacities this graph holds beyond the codes and one-bit codes it shares with the graph that
    /// a staged build goes on to return (see [`HotGraphBuilder::finish_staged`]).
    pub fn own_bytes(&self) -> u64 {
        (self.rows.capacity() * 4
            + self.links.capacity() * LINK_ROW
            + self.degrees.capacity()
            + self.entries.capacity() * 4
            + self.norms.capacity() * 4
            + self.nodes.capacity() * 4) as u64
    }
    /// Conservative construction/load reservation, excluding source-index metadata.
    /// `workers` is the maximum number of simultaneous query scratch arrays, and `threads` the most
    /// threads that build at once, each with a scratch array of its own.
    pub fn reservation(rows: usize, dims: usize, workers: usize, threads: usize) -> Option<u64> {
        if rows == 0 || rows > u32::MAX as usize || dims == 0 || dims > 4096 {
            return None;
        }
        vamana::reservation(
            rows as u64,
            dims.next_power_of_two() as u64,
            workers as u64,
            threads as u64,
        )
    }
    /// `bytes` plus the one stated safety margin (1/16) every graph reservation carries.
    pub fn with_margin(bytes: u64) -> u64 {
        vamana::with_margin(bytes)
    }
    /// Number of source rows still eligible in the supplied tier mask.
    pub fn live_count(&self, mask: &RoaringBitmap) -> usize {
        self.rows.iter().filter(|row| mask.contains(**row)).count()
    }
    /// Whether this graph ranks by Euclidean distance (and not cosine).
    pub fn euclidean(&self) -> bool {
        self.codes.euclidean()
    }
    /// Whether `query` is one this graph can answer: finite, and not all zero for a cosine graph
    /// (which has no direction for it) or beyond [`builder::EUCLIDEAN_NORM2_MAX`] for a Euclidean
    /// one (whose scores would overflow).
    pub fn accepts_query(euclidean: bool, query: &[f32]) -> bool {
        if query.iter().any(|x| !x.is_finite()) {
            return false;
        }
        if euclidean {
            query.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() <= builder::EUCLIDEAN_NORM2_MAX
        } else {
            query.iter().any(|x| *x != 0.)
        }
    }
    pub(crate) fn validate_query(&self, query: &[f32]) -> Result<()> {
        crate::distance::validate(query, self.dims)?;
        if !Self::accepts_query(self.euclidean(), query) {
            return Err(Error::InvalidInput("unsupported graph query shape".into()));
        }
        Ok(())
    }
    /// Whether [`Self::scan`] can serve this graph (its tier row numbers are dense enough).
    pub fn can_scan(&self) -> bool {
        !self.nodes.is_empty()
    }
    /// Answer a filtered query from the codes of the `allowed` rows alone, in two stages. The
    /// one-bit codes screen every allowed row by Hamming distance to the query's signs, keeping
    /// the `keep` nearest; the SQ8 codes then rescore those, and the `count` nearest (ascending,
    /// ties by tier row) are returned with their cached norms for exact reranking, plus the
    /// number of rows screened. Rows of `allowed` that are not graph nodes are skipped. A `keep`
    /// of at least the allowed rows skips the screen.
    pub fn scan(
        &self,
        query: &[f32],
        count: usize,
        keep: usize,
        allowed: &RoaringBitmap,
        parallel: bool,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        self.validate_scan(query, count)?;
        let nodes = self.allowed_nodes(allowed);
        self.scan_nodes(query, count, keep, &nodes, None, parallel)
    }
    /// Prepare the nodes selected by the tier-row bitmap for repeated scans of this graph.
    pub fn scan_rows(&self, allowed: &RoaringBitmap) -> HotScanRows {
        self.scan_rows_with_codes(allowed, false)
    }
    /// Upper bound on the extra bytes held when the prepared scan packs its sign codes.
    /// Zero for small filters and layouts that use the graph's existing codes.
    pub fn scan_code_bytes(&self, allowed: u64) -> u64 {
        if cfg!(target_arch = "aarch64")
            && self.codes.dims == binary::PACKED_WORDS * u64::BITS as usize
            && allowed >= MIN_SCAN_CHUNK as u64
        {
            allowed.saturating_mul((binary::PACKED_WORDS * size_of::<u64>()) as u64)
        } else {
            0
        }
    }
    /// Prepare the ordered nodes and optionally pack their sign codes into contiguous storage.
    /// Use `scan_code_bytes` to account for the copy before building it.
    pub fn scan_rows_with_codes(&self, allowed: &RoaringBitmap, pack: bool) -> HotScanRows {
        let mut nodes = self.allowed_nodes(allowed);
        nodes.sort_unstable();
        let packed = (pack && self.scan_code_bytes(nodes.len() as u64) > 0)
            .then(|| self.bits.gather(&nodes));
        HotScanRows {
            graph: Arc::downgrade(&self.bits),
            nodes,
            packed,
        }
    }
    fn allowed_nodes(&self, allowed: &RoaringBitmap) -> Vec<u32> {
        // The bitmap yields distinct rows in order. Once a row is outside the table,
        // the remaining rows are outside as well.
        let mut nodes = Vec::with_capacity(allowed.len().min(self.nodes.len() as u64) as usize);
        nodes.extend(
            allowed
                .iter()
                .map(|row| row as usize)
                .take_while(|row| *row < self.nodes.len())
                .map(|row| self.nodes[row])
                .filter(|node| *node != u32::MAX),
        );
        nodes
    }
    /// Scan a previously prepared filter from this graph, with the same cutoff and ranked results
    /// as [`Self::scan`].
    pub fn scan_prepared(
        &self,
        query: &[f32],
        count: usize,
        keep: usize,
        rows: &HotScanRows,
        parallel: bool,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        self.validate_scan(query, count)?;
        if rows.graph.as_ptr() != Arc::as_ptr(&self.bits) {
            return Err(Error::InvalidInput(
                "scan rows belong to another graph".into(),
            ));
        }
        self.scan_nodes(query, count, keep, &rows.nodes, Some(rows), parallel)
    }
    fn validate_scan(&self, query: &[f32], count: usize) -> Result<()> {
        self.validate_query(query)?;
        if count == 0 || self.nodes.is_empty() {
            return Err(Error::InvalidInput("unsupported graph query shape".into()));
        }
        Ok(())
    }
    fn scan_nodes(
        &self,
        query: &[f32],
        count: usize,
        keep: usize,
        nodes: &[u32],
        prepared: Option<&HotScanRows>,
        parallel: bool,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        let chunk = if parallel {
            scan_chunk(nodes.len(), rayon::current_num_threads())
        } else {
            usize::MAX
        };
        self.scan_chunked(query, count, keep, nodes, prepared, chunk)
    }
    /// [`Self::scan`] with the allowed rows split into chunks of `chunk` rows, screened and
    /// rescored on the current rayon pool. The result does not depend on `chunk`: the screen's
    /// cutoff comes from the merged histograms, ties at the cutoff go to the earliest rows, and
    /// every chunk's local best `count` merge under the same total order.
    fn scan_chunked(
        &self,
        query: &[f32],
        count: usize,
        keep: usize,
        ids: &[u32],
        prepared: Option<&HotScanRows>,
        chunk: usize,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        let rotated = self.codes.rotated_query(query)?;
        let (code, scale) = quant::encode(&rotated);
        let scanned = ids.len();
        let keep = keep.max(count);
        let chunk = chunk.max(1);
        // Prefetching a fixed distance ahead overlaps the row-sized random reads.
        const AHEAD: usize = 24;
        let screen = ids.len() > keep;
        // Stage one: Hamming distance of every allowed row, with a histogram per chunk.
        let (distances, histograms): (Vec<Vec<u16>>, Vec<Vec<usize>>) = if screen {
            let signs = self.bits.query(&rotated);
            let packed = prepared.and_then(|rows| rows.packed.as_ref());
            ids.par_chunks(chunk)
                .enumerate()
                .map(|(index, part)| {
                    let mut distance = Vec::with_capacity(part.len());
                    let mut histogram = vec![0usize; self.codes.dims + 1];
                    let mut record = |d: u16| {
                        histogram[d as usize] += 1;
                        distance.push(d);
                    };
                    if let Some(packed) = packed {
                        packed.packed_distances(&signs, index * chunk, part.len(), record);
                    } else {
                        for (i, &id) in part.iter().enumerate() {
                            if let Some(&next) = part.get(i + AHEAD) {
                                self.bits.prefetch(next);
                            }
                            record(self.bits.hamming(&signs, id));
                        }
                    }
                    (distance, histogram)
                })
                .unzip()
        } else {
            (Vec::new(), Vec::new())
        };
        // Get the global Hamming cutoff, and with it the rows to rescore: every row under the cutoff,
        // and the earliest tier rows among those at it (the rows of the cutoff's ties that fill `keep`).
        let order = |a: &(f32, u32), b: &(f32, u32)| {
            a.0.total_cmp(&b.0)
                .then(self.rows[a.1 as usize].cmp(&self.rows[b.1 as usize]))
        };
        let best = |mut scored: Vec<(f32, u32)>| {
            if scored.len() > count {
                scored.select_nth_unstable_by(count - 1, order);
                scored.truncate(count);
            }
            scored
        };
        // Stage two: rescore each chunk's survivors with SQ8 and keep its best `count`.
        let rescore = |survivors: &[u32]| {
            let mut scored = Vec::with_capacity(survivors.len());
            for (i, &id) in survivors.iter().enumerate() {
                if let Some(&next) = survivors.get(i + AHEAD) {
                    self.codes.prefetch(next);
                }
                scored.push((self.codes.score(&code, scale, id), id));
            }
            best(scored)
        };
        let mut locals: Vec<Vec<(f32, u32)>> = if screen {
            let mut total = vec![0usize; self.codes.dims + 1];
            for h in &histograms {
                total.iter_mut().zip(h).for_each(|(t, x)| *t += x);
            }
            let (mut cutoff, mut below) = (0, 0);
            while below + total[cutoff] < keep {
                below += total[cutoff];
                cutoff += 1;
            }
            let wanted = keep - below;
            // One pass over each chunk's distances splits its rows into those under the cutoff and
            // those at it.
            let (mut under, ties): (Vec<Vec<u32>>, Vec<Vec<u32>>) = ids
                .par_chunks(chunk)
                .zip(&distances)
                .map(|(part, distance)| {
                    let (mut under, mut ties) = (Vec::new(), Vec::new());
                    for (&id, &d) in part.iter().zip(distance) {
                        let d = usize::from(d);
                        if d < cutoff {
                            under.push(id);
                        } else if d == cutoff {
                            ties.push(id);
                        }
                    }
                    (under, ties)
                })
                .unzip();
            let mut ties: Vec<u32> = ties.into_iter().flatten().collect();
            if wanted < ties.len() {
                ties.select_nth_unstable_by_key(wanted - 1, |&node| self.rows[node as usize]);
                ties.truncate(wanted);
            }
            under.push(ties);
            under
                .par_iter()
                .map(|survivors| rescore(survivors))
                .collect()
        } else {
            ids.par_chunks(chunk).map(rescore).collect()
        };
        let mut scored = if locals.len() == 1 {
            locals.pop().unwrap()
        } else {
            best(locals.into_iter().flatten().collect())
        };
        scored.sort_unstable_by(order);
        Ok((
            scored
                .into_iter()
                .map(|(_, id)| (self.rows[id as usize], self.norms[id as usize]))
                .collect(),
            scanned,
        ))
    }
    /// Allocate cache-sized visitation state. Callers bound and reserve the number retained.
    pub fn scratch(&self) -> HotScratch {
        HotScratch(navigation::Scratch::new(self.len()))
    }
    /// Navigate SQ8 codes (screening each full-beam hop's neighbors with the one-bit codes first), returning original tier rows and the number of distance evaluations.
    /// Dead rows remain traversable and are removed before the exact-rerank pool is selected.
    pub fn candidates(
        &self,
        query: &[f32],
        ef: usize,
        count: usize,
        live: Option<&RoaringBitmap>,
        scratch: &mut HotScratch,
    ) -> Result<(Vec<u32>, usize)> {
        let (hits, evaluations) = self.candidates_with_norms(query, ef, count, live, scratch)?;
        Ok((hits.into_iter().map(|(row, _)| row).collect(), evaluations))
    }
    /// Navigate identically to [`Self::candidates`], carrying each immutable row's cached norm
    /// for exact reranking. Norms describe original stored f16 values, before normalization.
    pub fn candidates_with_norms(
        &self,
        query: &[f32],
        ef: usize,
        count: usize,
        live: Option<&RoaringBitmap>,
        scratch: &mut HotScratch,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        // One graph is a stitch with no deltas: the same walk as a plan of several tiers.
        let (hits, evaluations) =
            Stitch::single().candidates_with_norms(&[self], query, ef, count, &[live], scratch)?;
        Ok((
            hits.into_iter().map(|(_, row, norm)| (row, norm)).collect(),
            evaluations,
        ))
    }

    /// Retry a short walk on this graph using its query and scratch. `scratch` must hold the beam
    /// of this query's walk on this graph (the `candidates` call that came up short). A scratch
    /// that is fresh, or that last served a stitched walk, has no beam to seed from here: the
    /// nodes it names beyond this graph are skipped, and a fresh one returns nothing. Screen
    /// eligible beam rows and neighbors, then expand from the best candidate through eligible rows only.
    /// At most `ef` adjacency lists are read for seeding, and at most `ef` more for the retry.
    /// Returns up to `count` candidates by SQ8 distance and the number of rows screened or scored.
    pub fn retry_filtered(
        &self,
        query: &[f32],
        allowed: &RoaringBitmap,
        ef: usize,
        count: usize,
        keep: usize,
        scratch: &mut HotScratch,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        let mut nearby = RoaringBitmap::new();
        for hit in scratch.0.hits().take(ef) {
            let node = hit.id as usize;
            if node >= self.rows.len() {
                continue;
            }
            let row = self.rows[node];
            if allowed.contains(row) {
                nearby.insert(row);
            }
            for &neighbor in &self.links[node][..self.degrees[node] as usize] {
                let row = self.rows[neighbor as usize];
                if allowed.contains(row) {
                    nearby.insert(row);
                }
            }
        }
        let (seeds, screened) = self.scan(query, count, keep, &nearby, false)?;
        let Some(&(seed, _)) = seeds.first() else {
            return Ok((seeds, screened));
        };
        let entry = self.nodes[seed as usize];
        let rotated = self.codes.rotated_query(query)?;
        let (code, scale) = quant::encode(&rotated);
        let signs = self.bits.query(&rotated);
        let mut remaining = ef;
        let scored = scratch.0.search_with(
            |id, out| {
                if remaining == 0 {
                    return 0;
                }
                remaining -= 1;
                let node = id as usize;
                let mut count = 0;
                for &neighbor in &self.links[node][..self.degrees[node] as usize] {
                    if allowed.contains(self.rows[neighbor as usize]) {
                        out[count] = neighbor;
                        count += 1;
                    }
                }
                count
            },
            entry,
            ef.min(self.len()),
            |id| self.codes.score(&code, scale, id),
            |id| self.codes.prefetch(id),
            |_| {},
            Some(navigation::Screen::new(&self.bits, &signs)),
        );
        // Keep good candidates from the first neighborhood if the retry stayed in one part of it.
        let mut finalists: RoaringBitmap = seeds.into_iter().map(|(row, _)| row).collect();
        finalists.extend(
            scratch
                .0
                .hits()
                .filter_map(|hit| self.rows.get(hit.id as usize).copied()),
        );
        let (hits, rescanned) = self.scan(query, count, keep, &finalists, false)?;
        Ok((hits, screened + scored + rescanned))
    }
}
/// A cancellation flag usable by source streaming and CPU construction alike.
#[derive(Clone, Default)]
pub struct HotCancellation(std::sync::Arc<AtomicBool>);
impl HotCancellation {
    /// Cancel this build. Cancellation is irreversible.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    /// Whether cancellation has been requested.
    pub fn cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod metrics_tests;
#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    fn root() -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.scratch")
            .join(format!(
                "g4-vector-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ))
    }
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn streaming_build_maps_rows_masks_dead_nodes_and_never_spills() {
        let root = root();
        let _cleanup = Cleanup(root.clone());
        let dims = 16;
        let n = 160;
        let source = (0..n)
            .map(|id| {
                (0..dims)
                    .map(|d| ((id * 19 + d * 37) as f32 * 0.127).sin())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut b = HotGraphBuilder::new(dims, n).unwrap();
        for (part, rows) in source.chunks(40).enumerate() {
            let ids = (part * 40..part * 40 + rows.len())
                .map(|i| 1000 + i as u32 * 3)
                .collect::<Vec<_>>();
            let packed = rows
                .iter()
                .flatten()
                .flat_map(|x| f16::from_f32(*x).to_le_bytes())
                .collect::<Vec<_>>();
            b.append(&ids, &packed, &|| false).unwrap();
        }
        let graph = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| b.finish(&|| false))
            .unwrap();
        assert!(!root.exists());
        let mut scratch = graph.scratch();
        let live = (0..n)
            .filter(|i| *i != 7)
            .map(|i| 1000 + i as u32 * 3)
            .collect::<RoaringBitmap>();
        let (hits, _) = graph
            .candidates(&source[7], n, n, Some(&live), &mut scratch)
            .unwrap();
        assert_eq!(hits.len(), n - 1);
        assert!(hits.iter().all(|id| live.contains(*id)));
        let (hits, _) = graph
            .candidates(&source[51], n, 10, None, &mut scratch)
            .unwrap();
        // SQ8 navigation supplies candidates; exact storage rerank chooses the winner.
        assert!(hits.contains(&(1000 + 51 * 3)));
        let direction = (0..dims)
            .map(|i| if i % 2 == 0 { 1. } else { -1. })
            .collect::<Vec<_>>();
        let expected = graph
            .candidates(&direction, n, 30, None, &mut scratch)
            .unwrap()
            .0;
        for scale in [f32::MAX, f32::from_bits(1)] {
            let query = direction.iter().map(|x| x * scale).collect::<Vec<_>>();
            assert_eq!(
                graph
                    .candidates(&query, n, 30, None, &mut scratch)
                    .unwrap()
                    .0,
                expected
            );
        }

        assert!(graph.resident_bytes() < HotGraph::reservation(n, dims, 2, 2).unwrap());
    }

    #[test]
    fn a_short_walk_restarts_from_an_allowed_neighbor_and_keeps_the_mask() {
        let rows = [4, 0, 5, 1, 3, 2];
        let source = [
            [1., 0.],
            [0.99, 0.1],
            [0.6, 0.8],
            [0.8, 0.6],
            [0.9, 0.44],
            [0.7, 0.71],
        ];
        let packed: Vec<_> = source
            .iter()
            .flatten()
            .flat_map(|&x| f16::from_f32(x).to_le_bytes())
            .collect();
        let mut builder = HotGraphBuilder::new(2, rows.len()).unwrap();
        builder.append(&rows, &packed, &|| false).unwrap();
        let mut graph = builder.finish(&|| false).unwrap();
        graph.entries = vec![0];
        graph.degrees.fill(0);
        for (node, next) in [(0, &[1][..]), (1, &[2]), (2, &[3, 4]), (4, &[5])] {
            graph.links[node][..next.len()].copy_from_slice(next);
            graph.degrees[node] = next.len() as u8;
        }
        let query = source[0];
        let allowed = RoaringBitmap::from_iter([rows[2], rows[3], rows[5]]);
        let mut scratch = graph.scratch();
        let first = graph
            .candidates(&query, 2, 2, Some(&allowed), &mut scratch)
            .unwrap();
        assert!(first.0.is_empty());
        let (retry, _) = graph
            .retry_filtered(&query, &allowed, 2, 2, 2, &mut scratch)
            .unwrap();
        let found: Vec<_> = retry.into_iter().map(|(row, _)| row).collect();
        assert_eq!(found, [rows[3], rows[2]]);

        let unreachable = RoaringBitmap::from_iter([rows[5]]);
        graph
            .candidates(&query, 2, 2, Some(&unreachable), &mut scratch)
            .unwrap();
        let (retry, _) = graph
            .retry_filtered(&query, &unreachable, 2, 2, 2, &mut scratch)
            .unwrap();
        assert!(retry.is_empty());

        // A fresh scratch has no beam: nothing to seed from, and no panic.
        let (retry, _) = graph
            .retry_filtered(&query, &allowed, 2, 2, 2, &mut graph.scratch())
            .unwrap();
        assert!(retry.is_empty());
    }

    /// Round F8b: recall and timing of `retry_filtered` just above the one-in-four eligibility
    /// cutoff, on a synthetic set. The filter is a half-space on the first coordinate (so a query
    /// on the far side has no allowed row near it, the case that makes a walk come up short) and
    /// passes 26 percent of the rows. Run with
    /// `cargo test --release -p bf-vector --lib f8b_retry -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement: prints recall and microseconds per retry"]
    fn f8b_retry_recall_and_time_just_above_the_quarter_cutoff() {
        let (dims, n, queries, k) = (64usize, 30_000usize, 300usize, 10usize);
        let mut seed = 99u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let source: Vec<Vec<f32>> = (0..n)
            .map(|_| (0..dims).map(|_| next()).collect())
            .collect();
        let stored: Vec<Vec<f32>> = source
            .iter()
            .map(|v| v.iter().map(|x| f16::from_f32(*x).to_f32()).collect())
            .collect();
        let mut builder = HotGraphBuilder::new(dims, n).unwrap();
        let ids = (0..n as u32).collect::<Vec<_>>();
        let packed = source
            .iter()
            .flatten()
            .flat_map(|x| f16::from_f32(*x).to_le_bytes())
            .collect::<Vec<_>>();
        builder.append(&ids, &packed, &|| false).unwrap();
        let graph = builder.finish(&|| false).unwrap();
        // Allow the 26 percent of rows with the largest first coordinate.
        let mut firsts: Vec<f32> = stored.iter().map(|v| v[0]).collect();
        firsts.sort_by(f32::total_cmp);
        let cut = firsts[n - n * 26 / 100];
        let allowed: RoaringBitmap = (0..n as u32)
            .filter(|&r| stored[r as usize][0] >= cut)
            .collect();
        assert!(allowed.len() * 4 > n as u64);
        let cosine = |a: &[f32], b: &[f32]| {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            1. - dot / (na * nb)
        };
        // Queries from the far end of the disallowed side, so the filtered walk's beam holds no allowed rows.
        let mut picks: Vec<usize> = (0..n).collect();
        picks.sort_by(|a, b| stored[*a][0].total_cmp(&stored[*b][0]));
        picks.truncate(queries);
        let (ef, shortlist, keep) = (256, 64, 256);
        let mut scratch = graph.scratch();
        let (mut hit, mut total, mut short, mut micros) = (0usize, 0usize, 0usize, Vec::new());
        for &q in &picks {
            let query = &source[q];
            let (first, _) = graph
                .candidates(query, ef, shortlist, Some(&allowed), &mut scratch)
                .unwrap();
            let started = std::time::Instant::now();
            let (cands, _) = graph
                .retry_filtered(query, &allowed, ef, shortlist, keep, &mut scratch)
                .unwrap();
            micros.push(started.elapsed().as_secs_f64() * 1e6);
            short += (first.len() < k) as usize;
            let mut exact: Vec<_> = cands
                .iter()
                .map(|(r, _)| (cosine(&stored[q], &stored[*r as usize]), *r))
                .collect();
            exact.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut truth: Vec<_> = allowed
                .iter()
                .map(|r| (cosine(&stored[q], &stored[r as usize]), r))
                .collect();
            truth.sort_by(|a, b| a.0.total_cmp(&b.0));
            let truth: Vec<u32> = truth.iter().take(k).map(|t| t.1).collect();
            hit += exact
                .iter()
                .take(k)
                .filter(|e| truth.contains(&e.1))
                .count();
            total += k;
        }
        micros.sort_by(f64::total_cmp);
        println!(
            "F8B allowed {} of {n}; first walk short on {short}/{}; retry recall@{k} {:.4} ({hit}/{total}); retry p50 {:.1} us p90 {:.1} us",
            allowed.len(),
            picks.len(),
            hit as f64 / total as f64,
            micros[micros.len() / 2],
            micros[micros.len() * 9 / 10]
        );
    }

    /// Round G41: a staged build hands over a servable graph after the first pass, and the graph it
    /// returns after the last pass is a separate one (the first is unchanged by the later passes).
    #[test]
    fn a_staged_build_hands_over_a_servable_graph_after_the_first_pass() {
        let (dims, n) = (16, 300);
        let source = (0..n)
            .map(|id| {
                (0..dims)
                    .map(|d| ((id * 23 + d * 41) as f32 * 0.113).sin())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut b = HotGraphBuilder::new(dims, n).unwrap();
        let ids = (0..n as u32).collect::<Vec<_>>();
        let packed = source
            .iter()
            .flatten()
            .flat_map(|x| f16::from_f32(*x).to_le_bytes())
            .collect::<Vec<_>>();
        b.append(&ids, &packed, &|| false).unwrap();
        let mut staged = Vec::new();
        let (last, passes) = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| {
                b.finish_staged(
                    &Plan::production(),
                    |graph| {
                        staged.push(graph);
                        Ok(())
                    },
                    &|| false,
                )
            })
            .unwrap();
        assert_eq!(passes.len(), 2);
        assert_eq!(
            staged.len(),
            1,
            "one hand-over, after the first of two passes"
        );
        let first = &staged[0];
        assert_eq!((first.len(), last.len()), (n, n));
        assert!(first.phases().pass1 > 0. && first.phases().pass2 == 0.);
        assert!(last.phases().pass2 > 0.);
        for graph in [first, &last] {
            let mut scratch = graph.scratch();
            let found = (0..n)
                .step_by(7)
                .filter(|&i| {
                    let (hits, _) = graph
                        .candidates(&source[i], 64, 10, None, &mut scratch)
                        .unwrap();
                    hits.contains(&(i as u32))
                })
                .count();
            assert_eq!(found, (0..n).step_by(7).count());
        }
        // The two graphs share their codes rather than copying them.
        assert!(Arc::ptr_eq(&first.codes, &last.codes));
        assert!(Arc::ptr_eq(&first.bits, &last.bits));
    }
    #[test]
    fn scan_scores_only_allowed_rows_and_matches_a_brute_force_order() {
        let dims = 16;
        let n = 160;
        let mut seed = 5u64;
        let source = (0..n)
            .map(|_| {
                (0..dims)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        (seed >> 40) as f32 / 16777216. * 2. - 1.
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut b = HotGraphBuilder::new(dims, n).unwrap();
        // Tier rows are not node order: node i holds row (i * 7) % n + 5 (a permutation plus a gap).
        let row = |i: usize| ((i * 7) % n) as u32 + 5;
        let ids = (0..n).map(row).collect::<Vec<_>>();
        let packed = source
            .iter()
            .flatten()
            .flat_map(|x| f16::from_f32(*x).to_le_bytes())
            .collect::<Vec<_>>();
        b.append(&ids, &packed, &|| false).unwrap();
        let graph = b.finish(&|| false).unwrap();
        assert!(graph.can_scan());
        let query = &source[41];
        // Every third row, a single row, none of the graph's rows, and every row.
        let thirds = (0..n)
            .map(row)
            .filter(|r| r % 3 == 0)
            .collect::<RoaringBitmap>();
        let one = RoaringBitmap::from_iter([row(41)]);
        let outside = RoaringBitmap::from_iter([0, 1, 100_000]);
        let all = (0..n).map(row).collect::<RoaringBitmap>();
        for allowed in [&thirds, &one, &outside, &all] {
            let (hits, scanned) = graph.scan(query, 12, usize::MAX, allowed, true).unwrap();
            let inside = allowed.iter().filter(|r| ids.contains(r)).count();
            assert_eq!(scanned, inside);
            assert_eq!(hits.len(), inside.min(12));
            assert!(hits.iter().all(|(r, _)| allowed.contains(*r)));
            // With the whole allowed set shortlisted, the scan equals a full ranking.
            let (full, _) = graph.scan(query, n, usize::MAX, allowed, true).unwrap();
            assert_eq!(
                full[..hits.len()].iter().map(|h| h.0).collect::<Vec<_>>(),
                hits.iter().map(|h| h.0).collect::<Vec<_>>()
            );
        }
        // The nearest allowed row to a stored vector is that row when it is allowed.
        assert_eq!(
            graph.scan(query, 3, usize::MAX, &all, true).unwrap().0[0].0,
            row(41)
        );
        let mut wider = RoaringBitmap::new();
        wider.insert_range(0..100_000);
        let (hits, scanned) = graph.scan(query, 3, usize::MAX, &wider, true).unwrap();
        assert_eq!(scanned, n);
        assert_eq!(
            hits.iter().map(|hit| hit.0).collect::<Vec<_>>(),
            graph
                .scan(query, 3, usize::MAX, &all, true)
                .unwrap()
                .0
                .iter()
                .map(|hit| hit.0)
                .collect::<Vec<_>>()
        );
        // Zero queries and zero counts are refused like graph navigation.
        assert!(
            graph
                .scan(&vec![0.; dims], 3, usize::MAX, &all, true)
                .is_err()
        );
        assert!(graph.scan(query, 0, usize::MAX, &all, true).is_err());
    }
    #[test]
    fn one_bit_screen_keeps_the_nearest_rows_and_the_exact_shortlist_size() {
        let (dims, n) = (256, 3000);
        let mut seed = 17u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / 16777216. * 2. - 1.
        };
        // Clustered rows: each is a cluster centre plus noise, so near neighbors exist.
        let centres = (0..30)
            .map(|_| (0..dims).map(|_| next()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let source = (0..n)
            .map(|i| {
                (0..dims)
                    .map(|d| centres[i % 30][d] + next() * 0.4)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let packed = source
            .iter()
            .flatten()
            .flat_map(|x| f16::from_f32(*x).to_le_bytes())
            .collect::<Vec<_>>();
        let mut b = HotGraphBuilder::new(dims, n).unwrap();
        b.append(&(0..n as u32).collect::<Vec<_>>(), &packed, &|| false)
            .unwrap();
        let graph = b.finish(&|| false).unwrap();
        let allowed = (0..n as u32)
            .filter(|r| r % 2 == 0)
            .collect::<RoaringBitmap>();
        let prepared = graph.scan_rows(&allowed);
        let mut hit = 0;
        for q in (0..40).map(|i| &source[i * 37]) {
            let (full, scanned) = graph.scan(q, 10, usize::MAX, &allowed, true).unwrap();
            assert_eq!(scanned, 1500);
            let (screened, _) = graph.scan(q, 10, 600, &allowed, true).unwrap();
            assert_eq!(screened.len(), 10);
            assert!(screened.iter().all(|(r, _)| allowed.contains(*r)));
            hit += screened
                .iter()
                .filter(|s| full.iter().any(|f| f.0 == s.0))
                .count();
        }
        // A 600-row shortlist of 1,500 rows (chance is 40%) keeps nearly every true top-10 row.
        assert!(hit >= 380, "{hit} of 400");
        // Splitting the scan into chunks changes nothing: same cutoff, ties, and ranking.
        for q in (0..10).map(|i| &source[i * 211]) {
            for keep in [10, 50, 600, 1100] {
                let whole = graph
                    .scan_chunked(q, 10, keep, &prepared.nodes, Some(&prepared), usize::MAX)
                    .unwrap();
                for chunk in [1, 7, 64, 333, 1499] {
                    let split = graph
                        .scan_chunked(q, 10, keep, &prepared.nodes, Some(&prepared), chunk)
                        .unwrap();
                    assert_eq!(whole.1, split.1);
                    assert_eq!(whole.0.len(), split.0.len());
                    for (a, b) in whole.0.iter().zip(&split.0) {
                        assert_eq!(a.0, b.0, "keep {keep} chunk {chunk}");
                    }
                }
            }
        }
        // A shortlist as large as the request returns exactly that many distinct rows.
        let (hits, _) = graph.scan(&source[0], 50, 50, &allowed, true).unwrap();
        let mut rows = hits.iter().map(|h| h.0).collect::<Vec<_>>();
        rows.sort_unstable();
        rows.dedup();
        assert_eq!(rows.len(), 50);
    }
    /// The packed four-row scan (NEON on AArch64, the per-row path elsewhere) must give the same
    /// answer as the node-list scan at every chunk size, including the `index * chunk` offsets
    /// and the one to three rows each chunk leaves after its last full batch.
    #[test]
    fn packed_scan_matches_the_node_list_scan_across_chunks_and_tails() {
        let (dims, n) = (1024, 900);
        let mut seed = 99u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / 16777216. * 2. - 1.
        };
        let centres = (0..9)
            .map(|_| (0..dims).map(|_| next()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let source = (0..n)
            .map(|i| {
                (0..dims)
                    .map(|d| centres[i % 9][d] + next() * 0.5)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let bytes = source
            .iter()
            .flatten()
            .flat_map(|x| f16::from_f32(*x).to_le_bytes())
            .collect::<Vec<_>>();
        let mut b = HotGraphBuilder::new(dims, n).unwrap();
        b.append(&(0..n as u32).collect::<Vec<_>>(), &bytes, &|| false)
            .unwrap();
        let graph = b.finish(&|| false).unwrap();
        // Allowed counts of 4k + 1, 4k + 2, 4k + 3, and 4k, so the whole-list tail takes each size.
        for allowed_rows in [601, 602, 603, 604] {
            let allowed = (0..n as u32)
                .filter(|r| r % 3 != 1)
                .take(allowed_rows)
                .collect::<RoaringBitmap>();
            let plain = graph.scan_rows(&allowed);
            let nodes = plain.nodes.clone();
            let packed = HotScanRows {
                graph: plain.graph.clone(),
                nodes: nodes.clone(),
                packed: Some(graph.bits.gather(&nodes)),
            };
            for q in (0..6).map(|i| &source[i * 131]) {
                for keep in [10, 77, 400] {
                    let want = graph
                        .scan_chunked(q, 10, keep, &nodes, Some(&plain), usize::MAX)
                        .unwrap();
                    for chunk in [1, 7, 333, 1000] {
                        let got = graph
                            .scan_chunked(q, 10, keep, &nodes, Some(&packed), chunk)
                            .unwrap();
                        assert_eq!(want.1, got.1);
                        assert_eq!(
                            want.0.iter().map(|h| h.0).collect::<Vec<_>>(),
                            got.0.iter().map(|h| h.0).collect::<Vec<_>>(),
                            "rows {allowed_rows} keep {keep} chunk {chunk}"
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn prepared_scan_breaks_hamming_ties_by_tier_row_across_chunks() {
        let query = [1., -1., 2., -2., 3., -3., 4., -4.];
        let tier_rows = [21, 14, 19, 2, 9, 15, 8, 6];
        let packed: Vec<_> = tier_rows
            .iter()
            .flat_map(|_| query)
            .flat_map(|x| f16::from_f32(x).to_le_bytes())
            .collect();
        let mut builder = HotGraphBuilder::new(query.len(), tier_rows.len()).unwrap();
        builder.append(&tier_rows, &packed, &|| false).unwrap();
        let graph = builder.finish(&|| false).unwrap();
        let allowed = [2, 3, 6, 9, 14, 15, 19, 21, 99].into_iter().collect();
        let prepared = graph.scan_rows(&allowed);
        for chunk in [1, 2, 4, usize::MAX] {
            let (hits, scanned) = graph
                .scan_chunked(&query, 3, 3, &prepared.nodes, Some(&prepared), chunk)
                .unwrap();
            assert_eq!(scanned, 7);
            assert_eq!(
                hits.into_iter().map(|hit| hit.0).collect::<Vec<_>>(),
                [2, 6, 9]
            );
        }
    }
    /// Clustered synthetic rows: screening each full-beam hop with the one-bit codes must keep
    /// the recall of the unscreened walk at the same `ef` while scoring far fewer neighbors.
    #[test]
    fn screened_navigation_keeps_recall_and_scores_fewer_neighbors() {
        let (dims, n, clusters, ef, queries) = (128, 8000, 40, 48, 150);
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let centers = (0..clusters)
            .map(|_| (0..dims).map(|_| next() * 2.).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut point = |c: usize| {
            (0..dims)
                .map(|d| centers[c][d] + (next() + next() + next()) * 0.5)
                .collect::<Vec<_>>()
        };
        let source = (0..n).map(|i| point(i % clusters)).collect::<Vec<_>>();
        let held_out = (0..queries)
            .map(|i| point(i * 7 % clusters))
            .collect::<Vec<_>>();
        let mut b = HotGraphBuilder::new(dims, n).unwrap();
        for (part, rows) in source.chunks(1000).enumerate() {
            let ids = (part * 1000..part * 1000 + rows.len())
                .map(|i| i as u32)
                .collect::<Vec<_>>();
            let packed = rows
                .iter()
                .flatten()
                .flat_map(|x| f16::from_f32(*x).to_le_bytes())
                .collect::<Vec<_>>();
            b.append(&ids, &packed, &|| false).unwrap();
        }
        let graph = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| b.finish(&|| false))
            .unwrap();
        let unit = |v: &[f32]| vectors::normalized(v);
        let rows = source.iter().map(|r| unit(r)).collect::<Vec<_>>();
        let (mut scratch, mut plain) = (graph.scratch(), graph.scratch());
        let (mut found, mut found_plain, mut scored, mut scored_plain) = (0, 0, 0, 0);
        for q in &held_out {
            let qn = unit(q);
            let mut truth = (0..n as u32)
                .map(|i| {
                    let d = rows[i as usize]
                        .iter()
                        .zip(&qn)
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                    (-d, i)
                })
                .collect::<Vec<_>>();
            truth.sort_by(|a, b| a.0.total_cmp(&b.0));
            let truth = truth.iter().take(10).map(|t| t.1).collect::<Vec<_>>();
            let (hits, evaluations) = graph.candidates(q, ef, 30, None, &mut scratch).unwrap();
            found += hits.iter().filter(|h| truth.contains(h)).count();
            scored += evaluations;
            // The same walk with no screen: the previous navigation path.
            let rotated = rabitq::RaBitQ::new(dims, 42).unwrap().rotate(&qn);
            let (code, scale) = quant::encode(&rotated);
            let entry = graph
                .entries
                .iter()
                .map(|&id| (id, graph.codes.score(&code, scale, id)))
                .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                .unwrap()
                .0;
            let (hits, evaluations) = plain.0.search_prefetched(
                &graph.links,
                &graph.degrees,
                entry,
                ef,
                |id| graph.codes.score(&code, scale, id),
                |id| graph.codes.prefetch(id),
                None,
            );
            found_plain += hits
                .iter()
                .take(30)
                .filter(|h| truth.contains(&graph.rows[h.id as usize]))
                .count();
            scored_plain += evaluations;
        }
        let (recall, recall_plain) = (
            found as f64 / (queries * 10) as f64,
            found_plain as f64 / (queries * 10) as f64,
        );
        assert!(recall_plain > 0.9, "unscreened recall {recall_plain}");
        assert!(
            recall >= recall_plain - 0.01,
            "screened recall {recall} against unscreened {recall_plain}"
        );
        assert!(
            (scored as f64) < 0.8 * scored_plain as f64,
            "screened scored {scored} of {scored_plain}"
        );
    }
    #[test]
    fn cancellation_and_invalid_input_leave_no_spills() {
        let root = root();
        let _cleanup = Cleanup(root.clone());
        let mut b = HotGraphBuilder::new(2, 1).unwrap();
        assert!(b.append(&[1], &[0; 4], &|| false).is_err());
        let p = [f16::ONE, f16::ZERO]
            .into_iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        b.append(&[1], &p, &|| false).unwrap();
        let cancel = HotCancellation::default();
        cancel.cancel();
        assert!(b.finish(&|| cancel.cancelled()).is_err());
        assert!(!root.exists());
    }
}
