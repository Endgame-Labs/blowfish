//! Disposable, bounded-memory row graphs for warm immutable cosine-f16 tiers.
//!
//! Source rows fill the final code arrays directly. Construction retains global SQ8
//! and fixed-capacity adjacency, without a full f16 corpus or spatial partitions. Nothing here
//! defines a bucket format. Construction runs on the caller's rayon pool.
mod binary;
mod builder;
mod navigation;
mod quant;
mod vamana;
mod vectors;
use crate::{Error, Result, RoaringBitmap, rabitq};
pub use builder::HotGraphBuilder;
pub use quant::dot_i8;
use rayon::prelude::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use vamana::LINKS;
pub use vamana::{Pass, PassProfile, Plan};
/// Bytes of one flat link row.
const LINK_ROW: usize = LINKS * 4;

/// Rows of one scan chunk: the allowed rows split over two chunks per pool thread, but never
/// below 8,192 rows, so a small scan stays on one thread and pays no fan-out.
/// Share of the allowed rows the 128-bit prefix screen keeps before the full-width screen (0 skips the prefix screen).
const PREFIX_SHARE: f64 = 0.;
fn scan_chunk(allowed: usize, threads: usize) -> usize {
    allowed.div_ceil(threads.max(1) * 2).max(8192)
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
    /// `workers` is the maximum number of simultaneous query scratch arrays.
    pub fn reservation(rows: usize, dims: usize, workers: usize) -> Option<u64> {
        if rows == 0 || rows > u32::MAX as usize || dims == 0 || dims > 4096 {
            return None;
        }
        vamana::reservation(rows as u64, dims.next_power_of_two() as u64, workers as u64)
    }
    /// `bytes` plus the one stated safety margin (1/16) every graph reservation carries.
    pub fn with_margin(bytes: u64) -> u64 {
        vamana::with_margin(bytes)
    }
    /// Number of source rows still eligible in the supplied tier mask.
    pub fn live_count(&self, mask: &RoaringBitmap) -> usize {
        self.rows.iter().filter(|row| mask.contains(**row)).count()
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
        crate::distance::validate(query, self.dims)?;
        if count == 0 || self.nodes.is_empty() || query.iter().all(|x| *x == 0.) {
            return Err(Error::InvalidInput("unsupported graph query shape".into()));
        }
        let chunk = if parallel {
            scan_chunk(allowed.len() as usize, rayon::current_num_threads())
        } else {
            usize::MAX
        };
        self.scan_chunked(query, count, keep, allowed, chunk, PREFIX_SHARE)
    }
    /// [`Self::scan`] with an explicit share of the allowed rows the 128-bit prefix screen keeps (0 or 1 skips it).
    #[doc(hidden)]
    pub fn scan_prefix(
        &self,
        query: &[f32],
        count: usize,
        keep: usize,
        allowed: &RoaringBitmap,
        parallel: bool,
        prefix_share: f64,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        crate::distance::validate(query, self.dims)?;
        if count == 0 || self.nodes.is_empty() || query.iter().all(|x| *x == 0.) {
            return Err(Error::InvalidInput("unsupported graph query shape".into()));
        }
        let chunk = if parallel {
            scan_chunk(allowed.len() as usize, rayon::current_num_threads())
        } else {
            usize::MAX
        };
        self.scan_chunked(query, count, keep, allowed, chunk, prefix_share)
    }
    /// One screening stage: the Hamming distance of every row of every part, then the `keep` nearest rows overall (ties to the earliest rows), per part and in order.
    fn screen_stage(
        &self,
        stages: &[&[u32]],
        keep: usize,
        width: usize,
        distance: impl Fn(&[u32], usize) -> u16 + Sync,
    ) -> Vec<Vec<u32>> {
        let (distances, histograms): (Vec<Vec<u16>>, Vec<Vec<usize>>) = stages
            .par_iter()
            .map(|part| {
                let mut out = Vec::with_capacity(part.len());
                let mut histogram = vec![0usize; width + 1];
                for i in 0..part.len() {
                    let d = distance(part, i);
                    histogram[d as usize] += 1;
                    out.push(d);
                }
                (out, histogram)
            })
            .unzip();
        let mut total = vec![0usize; width + 1];
        for h in &histograms {
            total.iter_mut().zip(h).for_each(|(t, x)| *t += x);
        }
        let (mut cutoff, mut below) = (0, 0);
        while below + total[cutoff] < keep {
            below += total[cutoff];
            cutoff += 1;
        }
        let mut ties = keep - below;
        let quotas = histograms
            .iter()
            .map(|h| {
                let q = ties.min(h[cutoff]);
                ties -= q;
                q
            })
            .collect::<Vec<_>>();
        stages
            .par_iter()
            .zip(&distances)
            .zip(quotas)
            .map(|((part, distance), mut ties)| {
                part.iter()
                    .zip(distance)
                    .filter(|(_, d)| {
                        let d = **d as usize;
                        d < cutoff
                            || (d == cutoff && ties > 0 && {
                                ties -= 1;
                                true
                            })
                    })
                    .map(|(id, _)| *id)
                    .collect()
            })
            .collect()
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
        allowed: &RoaringBitmap,
        chunk: usize,
        prefix_share: f64,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        let rotated = rabitq::RaBitQ::new(query.len(), 42)?.rotate(&vectors::normalized(query));
        let (code, scale) = quant::encode(&rotated);
        let ids: Vec<u32> = allowed
            .iter()
            .filter_map(|row| self.nodes.get(row as usize).copied())
            .filter(|node| *node != u32::MAX)
            .collect();
        let scanned = ids.len();
        let keep = keep.max(count);
        let chunk = chunk.max(1);
        // Prefetching a fixed distance ahead overlaps the row-sized random reads.
        const AHEAD: usize = 24;
        let screen = ids.len() > keep;
        let mut parts: Vec<Vec<u32>> = Vec::new();
        if screen {
            let signs = self.bits.query(&rotated);
            let mut stages: Vec<&[u32]> = ids.chunks(chunk).collect();
            // Stage zero: the 128-bit prefix of every allowed row, keeping `share` of them.
            let head = (ids.len() as f64 * prefix_share).ceil() as usize;
            if self.bits.has_head() && head > keep && head < ids.len() {
                parts = self.screen_stage(&stages, head, self.bits.head_bits(), |part, i| {
                    if let Some(&next) = part.get(i + AHEAD) {
                        self.bits.prefetch_head(next);
                    }
                    self.bits.head_hamming(&signs, part[i])
                });
                stages = parts.iter().map(|p| p.as_slice()).collect();
            }
            // The full width of every row left.
            parts = self.screen_stage(&stages, keep, self.bits.width(), |part, i| {
                if let Some(&next) = part.get(i + AHEAD) {
                    self.bits.prefetch(next);
                }
                self.bits.hamming(&signs, part[i])
            });
        }
        let order = |a: &(f32, u32), b: &(f32, u32)| {
            a.0.total_cmp(&b.0)
                .then(self.rows[a.1 as usize].cmp(&self.rows[b.1 as usize]))
        };
        // Stage two: rescore each chunk's survivors with SQ8 and keep its best `count`.
        let best = |mut scored: Vec<(f32, u32)>| {
            if scored.len() > count {
                scored.select_nth_unstable_by(count - 1, order);
                scored.truncate(count);
            }
            scored
        };
        let mut locals: Vec<Vec<(f32, u32)>> = ids
            .par_chunks(chunk)
            .enumerate()
            .map(|(c, part)| {
                let survivors: &[u32] = if screen { &parts[c] } else { part };
                let mut scored = Vec::with_capacity(survivors.len());
                for (i, &id) in survivors.iter().enumerate() {
                    if let Some(&next) = survivors.get(i + AHEAD) {
                        self.codes.prefetch(next);
                    }
                    scored.push((self.codes.score(&code, scale, id), id));
                }
                best(scored)
            })
            .collect();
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
        crate::distance::validate(query, self.dims)?;
        if ef == 0 || count == 0 || query.iter().all(|x| *x == 0.) {
            return Err(Error::InvalidInput("unsupported graph query shape".into()));
        }
        let q = vectors::normalized(query);
        let rotated = rabitq::RaBitQ::new(q.len(), 42)?.rotate(&q);
        let (code, scale) = quant::encode(&rotated);
        let signs = self.bits.query(&rotated);
        let screen = navigation::Screen::new(&self.bits, &signs);
        let entry = self
            .entries
            .iter()
            .map(|&id| (id, self.codes.score(&code, scale, id)))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .unwrap()
            .0;
        let (mut hits, evaluations) = scratch.0.search_prefetched(
            &self.links,
            &self.degrees,
            entry,
            ef.max(count).min(self.len()),
            |id| self.codes.score(&code, scale, id),
            |id| self.codes.prefetch(id),
            Some(screen),
        );
        hits.retain(|h| live.is_none_or(|m| m.contains(self.rows[h.id as usize])));
        hits.truncate(count);
        Ok((
            hits.into_iter()
                .map(|h| (self.rows[h.id as usize], self.norms[h.id as usize]))
                .collect(),
            evaluations + self.entries.len(),
        ))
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

        assert!(graph.resident_bytes() < HotGraph::reservation(n, dims, 2).unwrap());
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
                    .scan_chunked(q, 10, keep, &allowed, usize::MAX, 0.)
                    .unwrap();
                for chunk in [1, 7, 64, 333, 1499] {
                    let split = graph
                        .scan_chunked(q, 10, keep, &allowed, chunk, 0.)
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
