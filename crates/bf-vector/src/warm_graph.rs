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
use std::sync::atomic::{AtomicBool, Ordering};

/// Rows of one scan chunk: the allowed rows split over two chunks per pool thread, but never
/// below 8,192 rows, so a small scan stays on one thread and pays no fan-out.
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
/// Immutable graph, rotated SQ8 codes, and original tier-row coordinates.
pub struct HotGraph {
    dims: usize,
    rows: Vec<u32>,
    links: Vec<[u32; 34]>,
    degrees: Vec<u8>,
    entries: Vec<u32>,
    codes: quant::Codes,
    norms: Vec<crate::CosineNorm>,
    /// Graph node of each tier row (`u32::MAX` where the tier row is not a node), or empty when
    /// the tier's row numbers are too sparse for a dense table. Serves [`HotGraph::scan`].
    nodes: Vec<u32>,
    /// One-bit codes, which screen the rows of a filtered scan.
    bits: binary::Bits,
}
/// Reusable per-query exact visitation and bounded beam.
pub struct HotScratch(navigation::Scratch);
impl HotGraph {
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
            + self.links.capacity() * 136
            + self.degrees.capacity()
            + self.entries.capacity() * 4
            + self.codes.values.capacity()
            + self.codes.scales.capacity() * 4
            + self.norms.capacity() * 4
            + self.nodes.capacity() * 4
            + self.bits.bytes()) as u64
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
        self.scan_chunked(query, count, keep, allowed, chunk)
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
        // Stage one: Hamming distance of every allowed row, with a histogram per chunk.
        let (distances, histograms): (Vec<Vec<u16>>, Vec<Vec<usize>>) = if screen {
            let signs = self.bits.query(&rotated);
            ids.par_chunks(chunk)
                .map(|part| {
                    let mut distance = Vec::with_capacity(part.len());
                    let mut histogram = vec![0usize; self.codes.dims + 1];
                    for (i, &id) in part.iter().enumerate() {
                        if let Some(&next) = part.get(i + AHEAD) {
                            self.bits.prefetch(next);
                        }
                        let d = self.bits.hamming(&signs, id);
                        histogram[d as usize] += 1;
                        distance.push(d);
                    }
                    (distance, histogram)
                })
                .unzip()
        } else {
            (Vec::new(), Vec::new())
        };
        // Hamming distances are small integers: find the cutoff from the merged histogram, then
        // keep every row below it and the first rows (in row order) at it. Each chunk gets the
        // share of those ties that fall inside it.
        let (cutoff, quotas) = if screen {
            let mut total = vec![0usize; self.codes.dims + 1];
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
            (cutoff, quotas)
        } else {
            (0, Vec::new())
        };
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
                let survivors: Vec<u32> = if screen {
                    let mut ties = quotas[c];
                    part.iter()
                        .zip(&distances[c])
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
                } else {
                    part.to_vec()
                };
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
/// Tier rows grouped by IVF leaf, each with a one-bit signature (the bitwise majority of its rows'
/// codes) that ranks the leaves against a query. Seeds for [`HotGraph::seeded_walk`].
pub struct LeafIndex {
    per: usize,
    signs: Vec<u64>,
    offsets: Vec<u32>,
    nodes: Vec<u32>,
}
impl LeafIndex {
    /// Number of leaves.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
    /// Whether there are no leaves.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Bytes retained.
    pub fn resident_bytes(&self) -> u64 {
        (self.signs.capacity() * 8 + self.offsets.capacity() * 4 + self.nodes.capacity() * 4) as u64
    }
}
/// The graph nodes whose tier rows a filter allows, as one bit per node.
pub struct AllowedNodes {
    words: Vec<u64>,
    count: usize,
}
impl AllowedNodes {
    /// Number of allowed nodes.
    pub fn len(&self) -> usize {
        self.count
    }
    /// Whether no node is allowed.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    fn contains(&self, node: u32) -> bool {
        self.words[node as usize / 64] >> (node % 64) & 1 == 1
    }
    /// Bytes retained.
    pub fn resident_bytes(&self) -> u64 {
        (self.words.capacity() * 8) as u64
    }
}
/// Parameters of [`HotGraph::seeded_walk`].
#[derive(Clone, Copy, Debug)]
pub struct SeedParams {
    /// Leaves (nearest first, with at least one allowed row) that supply seeds.
    pub leaves: usize,
    /// Seeds taken from each leaf: its allowed rows nearest the query by one-bit code.
    pub per_leaf: usize,
    /// Most scores the walk spends.
    pub cap: usize,
    /// Also start from the graph's own entry node.
    pub entry: bool,
}
impl HotGraph {
    /// The tier row of every node.
    pub fn rows(&self) -> &[u32] {
        &self.rows
    }
    /// Group the nodes by leaf (`leaf_of_node[node]` is below `leaves`) and sign each leaf.
    pub fn leaf_index(&self, leaf_of_node: &[u32], leaves: usize) -> LeafIndex {
        let per = self.bits.row(0).len();
        let mut offsets = vec![0u32; leaves + 1];
        for &leaf in leaf_of_node {
            offsets[leaf as usize + 1] += 1;
        }
        for i in 0..leaves {
            offsets[i + 1] += offsets[i];
        }
        let mut next = offsets.clone();
        let mut nodes = vec![0u32; leaf_of_node.len()];
        for (node, &leaf) in leaf_of_node.iter().enumerate() {
            nodes[next[leaf as usize] as usize] = node as u32;
            next[leaf as usize] += 1;
        }
        let mut signs = vec![0u64; leaves * per];
        signs
            .par_chunks_mut(per)
            .enumerate()
            .for_each(|(leaf, out)| {
                let members = &nodes[offsets[leaf] as usize..offsets[leaf + 1] as usize];
                let mut count = vec![0u32; per * 64];
                for &node in members {
                    for (w, &word) in self.bits.row(node).iter().enumerate() {
                        for b in 0..64 {
                            count[w * 64 + b] += (word >> b & 1) as u32;
                        }
                    }
                }
                for (bit, &c) in count.iter().enumerate() {
                    if c * 2 > members.len() as u32 {
                        out[bit / 64] |= 1 << (bit % 64);
                    }
                }
            });
        LeafIndex {
            per,
            signs,
            offsets,
            nodes,
        }
    }
    /// The allowed rows as nodes, or `None` when the graph has no dense row table.
    pub fn allowed_nodes(&self, allowed: &RoaringBitmap) -> Option<AllowedNodes> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut words = vec![0u64; self.rows.len().div_ceil(64)];
        let mut count = 0;
        for row in allowed {
            if let Some(&node) = self.nodes.get(row as usize)
                && node != u32::MAX
            {
                words[node as usize / 64] |= 1 << (node % 64);
                count += 1;
            }
        }
        Some(AllowedNodes { words, count })
    }
    /// A filtered walk seeded from the leaves nearest the query that hold allowed rows: one-bit
    /// signatures rank the leaves, each supplies the allowed rows nearest the query by one-bit
    /// code, and a best-first walk over the whole graph keeps the `ef` nearest allowed nodes. The
    /// `count` nearest (by SQ8, ties by tier row) come back with their norms for exact reranking,
    /// and the number of scores.
    #[allow(clippy::too_many_arguments)]
    pub fn seeded_walk(
        &self,
        query: &[f32],
        ef: usize,
        count: usize,
        leaves: &LeafIndex,
        allowed: &AllowedNodes,
        params: SeedParams,
        scratch: &mut HotScratch,
    ) -> Result<(Vec<(u32, crate::CosineNorm)>, usize)> {
        crate::distance::validate(query, self.dims)?;
        if ef == 0 || count == 0 || query.iter().all(|x| *x == 0.) || leaves.is_empty() {
            return Err(Error::InvalidInput("unsupported graph query shape".into()));
        }
        let q = vectors::normalized(query);
        let rotated = rabitq::RaBitQ::new(q.len(), 42)?.rotate(&q);
        let (code, scale) = quant::encode(&rotated);
        let signs = self.bits.query(&rotated);
        let screen = navigation::Screen::new(&self.bits, &signs);
        // Rank the leaves by the Hamming distance of their signatures to the query's signs.
        let mut order: Vec<(u16, u32)> = (0..leaves.len())
            .map(|leaf| {
                let sig = &leaves.signs[leaf * leaves.per..(leaf + 1) * leaves.per];
                (binary::hamming(&signs, sig), leaf as u32)
            })
            .collect();
        let wanted = params.leaves.max(1);
        let head = (wanted * 4).min(order.len());
        if head < order.len() {
            order.select_nth_unstable(head - 1);
        }
        order[..head].sort_unstable();
        let mut seeds: Vec<u32> = Vec::with_capacity(wanted * params.per_leaf + 1);
        let mut used = 0;
        let mut sorted_rest = false;
        let mut i = 0;
        while used < wanted && i < order.len() {
            if i == head && !sorted_rest {
                order[head..].sort_unstable();
                sorted_rest = true;
            }
            let leaf = order[i].1 as usize;
            i += 1;
            let members =
                &leaves.nodes[leaves.offsets[leaf] as usize..leaves.offsets[leaf + 1] as usize];
            let mut best: Vec<(u16, u32)> = Vec::new();
            for &node in members {
                if allowed.contains(node) {
                    let h = self.bits.hamming(&signs, node);
                    if best.len() < params.per_leaf {
                        best.push((h, node));
                        best.sort_unstable();
                    } else if h < best[best.len() - 1].0 {
                        best.pop();
                        best.push((h, node));
                        best.sort_unstable();
                    }
                }
            }
            if !best.is_empty() {
                used += 1;
                seeds.extend(best.iter().map(|b| b.1));
            }
        }
        if params.entry {
            let entry = self
                .entries
                .iter()
                .map(|&id| (id, self.codes.score(&code, scale, id)))
                .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                .unwrap()
                .0;
            seeds.push(entry);
        }
        if seeds.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let (mut hits, evaluations) = scratch.0.filtered_walk(
            &self.links,
            &self.degrees,
            &seeds,
            ef.max(count),
            params.cap,
            |id| self.codes.score(&code, scale, id),
            |id| self.codes.prefetch(id),
            |id| allowed.contains(id),
            Some(screen),
        );
        hits.truncate(count);
        Ok((
            hits.into_iter()
                .map(|h| (self.rows[h.id as usize], self.norms[h.id as usize]))
                .collect(),
            evaluations,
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
    fn seeded_walk_returns_only_allowed_rows_and_finds_the_nearest_ones() {
        let (dims, n, leaves) = (32, 1200, 40);
        let mut seed = 23u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / 16777216. * 2. - 1.
        };
        // Clustered rows: leaf `l` holds the rows `l * 30 ..`, each a leaf centre plus noise.
        let centres = (0..leaves)
            .map(|_| (0..dims).map(|_| next()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let source = (0..n)
            .map(|i| {
                centres[i / 30]
                    .iter()
                    .map(|c| c + next() * 0.25)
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
        let graph = b.finish(&|| false).unwrap();
        let leaf_of_node = (0..n).map(|i| (i / 30) as u32).collect::<Vec<_>>();
        let index = graph.leaf_index(&leaf_of_node, leaves);
        assert_eq!(index.len(), leaves);
        let mut scratch = graph.scratch();
        let params = SeedParams {
            leaves: 6,
            per_leaf: 2,
            cap: usize::MAX,
            entry: false,
        };
        // A fifth of the rows, scattered; a tenth; and a single leaf's rows.
        let fifth = (0..n as u32)
            .filter(|r| r % 5 == 1)
            .collect::<RoaringBitmap>();
        let tenth = (0..n as u32)
            .filter(|r| r % 10 == 3)
            .collect::<RoaringBitmap>();
        let one_leaf = (300..330u32).collect::<RoaringBitmap>();
        let mut found = 0;
        let mut wanted = 0;
        for allowed in [&fifth, &tenth, &one_leaf] {
            let nodes = graph.allowed_nodes(allowed).unwrap();
            assert_eq!(nodes.len(), allowed.len() as usize);
            for q in (0..n).step_by(37) {
                let (hits, _) = graph
                    .seeded_walk(&source[q], 60, 10, &index, &nodes, params, &mut scratch)
                    .unwrap();
                assert!(hits.iter().all(|(r, _)| allowed.contains(*r)));
                assert_eq!(hits.len(), 10.min(allowed.len() as usize));
                let (truth, _) = graph
                    .scan(&source[q], 10, usize::MAX, allowed, false)
                    .unwrap();
                let truth = truth.iter().map(|h| h.0).collect::<Vec<_>>();
                wanted += truth.len();
                found += hits.iter().filter(|h| truth.contains(&h.0)).count();
            }
        }
        assert!(
            found * 100 >= wanted * 95,
            "recall {found}/{wanted} against the exact scan"
        );
        // Nothing allowed yields no hits, and a zero query is refused.
        let none = graph
            .allowed_nodes(&RoaringBitmap::from_iter([5_000_000]))
            .unwrap();
        assert!(
            graph
                .seeded_walk(&source[0], 60, 10, &index, &none, params, &mut scratch)
                .unwrap()
                .0
                .is_empty()
        );
        let nodes = graph.allowed_nodes(&fifth).unwrap();
        assert!(
            graph
                .seeded_walk(
                    &vec![0.; dims],
                    60,
                    10,
                    &index,
                    &nodes,
                    params,
                    &mut scratch
                )
                .is_err()
        );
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
                    .scan_chunked(q, 10, keep, &allowed, usize::MAX)
                    .unwrap();
                for chunk in [1, 7, 64, 333, 1499] {
                    let split = graph.scan_chunked(q, 10, keep, &allowed, chunk).unwrap();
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
