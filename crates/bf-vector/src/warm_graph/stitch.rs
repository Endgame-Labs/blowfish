//! One walk across a base graph and its delta graphs (Round G50).
//!
//! The graphs keep their own links. Sparse bridges join them: every delta node links to its
//! nearest hub (base) nodes, and each of those hub nodes links back to it, up to a cap. One beam
//! then walks the union (node ids `0..nb` are the hub's, then each delta's in turn), scores each
//! node with its own tier's SQ8 codes (a row's code and scale are its own, so scores compare
//! across tiers), and screens with one-bit codes centered on the hub's mean (the deltas' are
//! recomputed on it and kept in one tail array; the hub's are never copied). Dead rows (shadowed
//! by a later write, or deleted) stay traversable and are dropped from the shortlist at query
//! time, so a write after the stitch needs no rebuild.
//!
//! A stitch is derived and disposable: it is a function of the ordered graphs and nothing else.
//! The walk with no deltas is the same code over an empty stitch, so a single graph and a plan
//! of several tiers share one walk.
use super::{
    HotGraph, HotScratch, binary,
    navigation::{MAX_LINKS, Scratch, Screen},
    quant, rabitq, vectors,
};
use crate::{CosineNorm, Error, Result, RoaringBitmap};
use rayon::prelude::*;

/// Hub nodes each delta node links to (Round G49: 4 loses 4 to 9 points of recall on new rows,
/// 32 keeps them within 0.007 of two separate walks).
pub const BRIDGES: usize = 32;
/// Links a hub node keeps to delta nodes, in all.
pub const UP_CAP: usize = 24;
/// The beam of the walk that finds a delta node's hub neighbors.
const BRIDGE_EF: usize = 128;

/// A candidate of a stitched walk: its tier (0 is the hub), its row in that tier, and its norm.
pub type Candidate = (usize, u32, CosineNorm);

/// The bridges and extra one-bit codes that join a hub graph to its deltas. Empty for one graph.
#[derive(Default)]
pub struct Stitch {
    /// First node of each delta, in order; its length is the number of deltas.
    starts: Vec<u32>,
    /// One-bit codes of every delta node, centered on the hub's mean.
    tail: Option<binary::Bits>,
    /// Links from each hub node to delta nodes (`up_off` has one slot more than the hub has nodes).
    up_off: Vec<u32>,
    up: Vec<u32>,
    /// Links from each delta node (all deltas in node order) to hub nodes, `bridges` each.
    down: Vec<u32>,
    bridges: usize,
}

/// What building a stitch cost, for reports.
#[derive(Clone, Copy, Debug, Default)]
pub struct StitchStats {
    /// Links from delta nodes to hub nodes.
    pub down_links: usize,
    /// Links from hub nodes to delta nodes (after the per-node cap).
    pub up_links: usize,
    /// Wall seconds the build took.
    pub seconds: f64,
}

impl Stitch {
    /// The stitch of a single graph: nothing to join.
    pub fn single() -> Self {
        Self::default()
    }
    /// Join `graphs[1..]` to `graphs[0]`, the hub. `cancelled` is polled between blocks of work.
    pub fn new(
        graphs: &[&HotGraph],
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> Result<(Self, StitchStats)> {
        Self::with_bridges(graphs, BRIDGES, UP_CAP, cancelled)
    }
    /// [`Self::new`] with `bridges` links from each delta node and at most `up_cap` back from each
    /// hub node (a node's list holds its own links and these: at most 96 in all).
    pub fn with_bridges(
        graphs: &[&HotGraph],
        bridges: usize,
        up_cap: usize,
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> Result<(Self, StitchStats)> {
        let started = std::time::Instant::now();
        let Some((hub, deltas)) = graphs.split_first() else {
            return Err(Error::InvalidInput("no graphs".into()));
        };
        if deltas.is_empty() {
            return Ok((Self::single(), StitchStats::default()));
        }
        let total: usize = graphs.iter().map(|g| g.len()).sum();
        if total >= u32::MAX as usize
            || graphs.iter().any(|g| g.dims != hub.dims || g.is_empty())
            || graphs
                .iter()
                .any(|g| g.links[0].len() + bridges.max(up_cap) > MAX_LINKS)
            || bridges == 0
        {
            return Err(Error::InvalidInput("graphs do not match".into()));
        }
        let nb = hub.len() as u32;
        let bridges = bridges.min(hub.len());
        let mean = binary::mean(&hub.codes, cancelled)?;
        let mut tail = hub.bits.empty_like();
        let mut starts = Vec::with_capacity(deltas.len());
        let mut next = nb;
        for delta in deltas {
            tail.append(&binary::Bits::with_mean(&delta.codes, &mean, cancelled)?);
            starts.push(next);
            next += delta.len() as u32;
        }
        let dims = hub.codes.dims;
        let delta_nodes = total - hub.len();
        // Each delta node walks the hub with its own code as the query.
        let mut down = vec![u32::MAX; delta_nodes * bridges];
        let mut at = 0usize;
        for delta in deltas {
            let part = &mut down[at * bridges..(at + delta.len()) * bridges];
            let tail = &tail;
            part.par_chunks_mut(bridges).enumerate().for_each_init(
                || Scratch::new(hub.len()),
                |scratch, (d, out)| {
                    if cancelled() {
                        return;
                    }
                    let code = &delta.codes.values[d * dims..(d + 1) * dims];
                    let scale = delta.codes.scales[d];
                    let signs = tail.row((at + d) as u32).to_vec();
                    let screen = Screen::new(&hub.bits, &signs);
                    let entry = hub
                        .entries
                        .iter()
                        .map(|&id| (id, hub.codes.score(code, scale, id)))
                        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                        .expect("a graph has entries")
                        .0;
                    let (hits, _) = scratch.search_prefetched(
                        &hub.links,
                        &hub.degrees,
                        entry,
                        BRIDGE_EF.max(bridges).min(hub.len()),
                        |id| hub.codes.score(code, scale, id),
                        |id| hub.codes.prefetch(id),
                        Some(screen),
                    );
                    for (slot, hit) in out.iter_mut().zip(hits) {
                        *slot = hit.id;
                    }
                },
            );
            at += delta.len();
        }
        super::check(cancelled)?;
        // The hub's links back, in a compressed layout: count (capped), then fill in node order.
        let mut up_off = vec![0u32; hub.len() + 1];
        for &b in down.iter().filter(|b| **b != u32::MAX) {
            let slot = &mut up_off[b as usize + 1];
            *slot = (*slot + 1).min(up_cap as u32);
        }
        for i in 0..hub.len() {
            up_off[i + 1] += up_off[i];
        }
        let mut up = vec![0u32; up_off[hub.len()] as usize];
        let mut filled = vec![0u8; hub.len()];
        let mut stats = StitchStats::default();
        // A hub node keeps `up_cap` links back, so the delta nodes compete for them. Each delta node's
        // nearest hub neighbor is placed before anyone's second, and so on, so no delta node is left
        // without a way in because its row came late in the tier (a tier's new rows follow its rewrites).
        for rank in 0..bridges {
            for d in 0..delta_nodes {
                let b = down[d * bridges + rank];
                if b == u32::MAX {
                    continue;
                }
                stats.down_links += 1;
                let used = &mut filled[b as usize];
                if (*used as usize) < up_cap {
                    up[(up_off[b as usize] + u32::from(*used)) as usize] = nb + d as u32;
                    *used += 1;
                }
            }
        }
        stats.up_links = up.len();
        stats.seconds = started.elapsed().as_secs_f64();
        Ok((
            Self {
                starts,
                tail: Some(tail),
                up_off,
                up,
                down,
                bridges,
            },
            stats,
        ))
    }
    /// Number of deltas joined.
    pub fn deltas(&self) -> usize {
        self.starts.len()
    }
    /// Bytes this stitch retains: the bridges and the deltas' one-bit codes.
    pub fn resident_bytes(&self) -> u64 {
        (self.tail.as_ref().map_or(0, |t| t.bytes())
            + 4 * (self.starts.capacity()
                + self.up_off.capacity()
                + self.up.capacity()
                + self.down.capacity())) as u64
    }
    /// Bytes [`Self::new`] retains for a hub of `hub` nodes and deltas of `delta` nodes in all, of
    /// `dims` coordinates (the bridges and the deltas' one-bit codes, not the walk scratch).
    pub fn estimate_bytes(hub: usize, delta: usize, dims: usize) -> u64 {
        let bridges = BRIDGES.min(hub);
        let bits = dims.div_ceil(64) * 8;
        // Each hub node keeps at most UP_CAP links, and there are at most as many as bridges.
        let up = (delta * bridges).min(hub * UP_CAP);
        (delta * bits + 4 * ((hub + 1) + up + delta * bridges + 8)) as u64
    }
    /// What a stitch is charged: `(retained, peak)` bytes, each with the graph reservations' stated
    /// margin. Retained is the stitch and `workers` walk scratch arrays over the union; the peak
    /// adds the build's temporaries (the per-node fill counts and one scratch per build thread).
    pub fn reservation(
        hub: usize,
        delta: usize,
        dims: usize,
        workers: usize,
        threads: usize,
    ) -> (u64, u64) {
        let retained = Self::estimate_bytes(hub, delta, dims)
            + workers as u64 * Self::scratch_bytes(hub + delta)
            + (1 << 20);
        let peak = retained + hub as u64 + threads as u64 * Self::scratch_bytes(hub);
        (HotGraph::with_margin(retained), HotGraph::with_margin(peak))
    }
    /// Reusable visitation state for a walk over `graphs`.
    pub fn scratch(&self, graphs: &[&HotGraph]) -> HotScratch {
        HotScratch(Scratch::new(graphs.iter().map(|g| g.len()).sum()))
    }
    /// Bytes of the visitation state a walk over `nodes` nodes retains.
    pub fn scratch_bytes(nodes: usize) -> u64 {
        (nodes.div_ceil(32) * 8) as u64
    }
    /// The tier of a node.
    fn tier_of(&self, nb: u32, id: u32) -> usize {
        if id < nb {
            0
        } else {
            self.starts.partition_point(|&s| s <= id)
        }
    }
    /// The nearest `count` live candidates of the union by one walk at beam `ef`, nearest first,
    /// and the number of scores. `graphs` are the graphs this stitch was built over, in order, and
    /// `live[t]` (when present) the rows of tier `t` that may be returned: dead rows are traversed
    /// and dropped.
    pub fn candidates_with_norms(
        &self,
        graphs: &[&HotGraph],
        query: &[f32],
        ef: usize,
        count: usize,
        live: &[Option<&RoaringBitmap>],
        scratch: &mut HotScratch,
    ) -> Result<(Vec<Candidate>, usize)> {
        let hub = graphs[0];
        if graphs.len() != self.starts.len() + 1 || live.len() != graphs.len() {
            return Err(Error::InvalidInput(
                "stitch does not match its graphs".into(),
            ));
        }
        crate::distance::validate(query, hub.dims)?;
        if ef == 0 || count == 0 || query.iter().all(|x| *x == 0.) {
            return Err(Error::InvalidInput("unsupported graph query shape".into()));
        }
        let q = vectors::normalized(query);
        let rotated = rabitq::RaBitQ::new(q.len(), 42)?.rotate(&q);
        let (code, scale) = quant::encode(&rotated);
        let signs = hub.bits.query(&rotated);
        let nb = hub.len() as u32;
        let screen = match &self.tail {
            Some(tail) => Screen::new(&hub.bits, &signs).with_tail(tail, nb),
            None => Screen::new(&hub.bits, &signs),
        };
        let score = |id: u32| {
            if id < nb {
                hub.codes.score(&code, scale, id)
            } else {
                let t = self.tier_of(nb, id);
                graphs[t].codes.score(&code, scale, id - self.starts[t - 1])
            }
        };
        let mut entries = 0;
        let mut entry = (u32::MAX, f32::INFINITY);
        for (t, g) in graphs.iter().enumerate() {
            let start = if t == 0 { 0 } else { self.starts[t - 1] };
            for &e in &g.entries {
                entries += 1;
                let candidate = (start + e, score(start + e));
                if candidate
                    .1
                    .total_cmp(&entry.1)
                    .then(candidate.0.cmp(&entry.0))
                    .is_lt()
                {
                    entry = candidate;
                }
            }
        }
        let total: usize = graphs.iter().map(|g| g.len()).sum();
        let evaluations = scratch.0.search_with(
            |id, out: &mut [u32; MAX_LINKS]| {
                if id < nb {
                    let b = id as usize;
                    let degree = hub.degrees[b] as usize;
                    out[..degree].copy_from_slice(&hub.links[b][..degree]);
                    if self.up_off.is_empty() {
                        return degree;
                    }
                    let extra = &self.up[self.up_off[b] as usize..self.up_off[b + 1] as usize];
                    out[degree..degree + extra.len()].copy_from_slice(extra);
                    degree + extra.len()
                } else {
                    let t = self.tier_of(nb, id);
                    let (g, start) = (graphs[t], self.starts[t - 1]);
                    let d = (id - start) as usize;
                    let degree = g.degrees[d] as usize;
                    for (slot, &l) in out.iter_mut().zip(&g.links[d][..degree]) {
                        *slot = l + start;
                    }
                    // The delta's rows in `down` run in node order across the deltas.
                    let global = (id - nb) as usize;
                    let extra = &self.down[global * self.bridges..(global + 1) * self.bridges];
                    let mut n = degree;
                    for &b in extra.iter().filter(|b| **b != u32::MAX) {
                        out[n] = b;
                        n += 1;
                    }
                    n
                }
            },
            entry.0,
            ef.max(count).min(total),
            score,
            |id| {
                if id < nb {
                    hub.codes.prefetch(id)
                } else {
                    let t = self.tier_of(nb, id);
                    graphs[t].codes.prefetch(id - self.starts[t - 1])
                }
            },
            |_| {},
            Some(screen),
        );
        let mut out = Vec::with_capacity(count);
        for h in scratch.0.hits() {
            let t = self.tier_of(nb, h.id);
            let (g, local) = if t == 0 {
                (hub, h.id)
            } else {
                (graphs[t], h.id - self.starts[t - 1])
            };
            let row = g.rows[local as usize];
            if live[t].is_some_and(|m| !m.contains(row)) {
                continue;
            }
            out.push((t, row, g.norms[local as usize]));
            if out.len() == count {
                break;
            }
        }
        Ok((out, evaluations + entries))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::warm_graph::HotGraphBuilder;
    use half::f16;

    fn vector(seed: u64, dims: usize) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..dims)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 2001) as f32 / 1000. - 1.
            })
            .collect()
    }
    fn graph(rows: &[(u32, Vec<f32>)], dims: usize) -> HotGraph {
        let mut b = HotGraphBuilder::new(dims, rows.len()).unwrap();
        for (id, v) in rows {
            let bytes: Vec<u8> = v
                .iter()
                .flat_map(|x| f16::from_f32(*x).to_le_bytes())
                .collect();
            b.append(&[*id], &bytes, &|| false).unwrap();
        }
        b.finish(&|| false).unwrap()
    }
    const DIMS: usize = 64;
    fn base_rows() -> Vec<(u32, Vec<f32>)> {
        (0..1500).map(|i| (i, vector(i as u64, DIMS))).collect()
    }
    /// Rows 0..100 rewritten to a different vector, 1500..1600 new.
    fn delta_rows() -> Vec<(u32, Vec<f32>)> {
        let mut rows: Vec<(u32, Vec<f32>)> = (0..100)
            .map(|i| (i, vector(10_000 + i as u64, DIMS)))
            .collect();
        rows.extend((1500..1600).map(|i| (i, vector(i as u64, DIMS))));
        rows
    }
    fn stitched(base: &HotGraph, deltas: &[&HotGraph]) -> Stitch {
        let mut graphs = vec![base];
        graphs.extend(deltas);
        Stitch::new(&graphs, &|| false).unwrap().0
    }

    #[test]
    fn a_rewrite_moved_to_another_vector_never_returns_from_its_shadowed_base_node() {
        let (base_rows, delta_rows) = (base_rows(), delta_rows());
        let (base, delta) = (graph(&base_rows, DIMS), graph(&delta_rows, DIMS));
        let graphs = [&base, &delta];
        let stitch = stitched(&base, &[&delta]);
        let dead: RoaringBitmap = (0..100).collect();
        let live = [Some(&dead_complement(1500, &dead)), None];
        let mut scratch = stitch.scratch(&graphs);
        for row in 0..100u32 {
            // The old vector of a rewritten row is exactly its shadowed base node's.
            let (hits, _) = stitch
                .candidates_with_norms(
                    &graphs,
                    &base_rows[row as usize].1,
                    64,
                    5,
                    &live,
                    &mut scratch,
                )
                .unwrap();
            assert!(
                hits.iter().all(|h| !(h.0 == 0 && h.1 == row)),
                "row {row} came back from its shadowed base node"
            );
        }
        // A new row is found by its own vector through the bridges.
        for (row, v) in delta_rows.iter().filter(|r| r.0 >= 1500) {
            let (hits, _) = stitch
                .candidates_with_norms(&graphs, v, 64, 3, &live, &mut scratch)
                .unwrap();
            assert_eq!((hits[0].0, hits[0].1), (1, *row));
        }
        // A rewritten row is found at its new vector, once.
        let (hits, _) = stitch
            .candidates_with_norms(&graphs, &delta_rows[7].1, 64, 5, &live, &mut scratch)
            .unwrap();
        assert_eq!((hits[0].0, hits[0].1), (1, 7));
        assert_eq!(hits.iter().filter(|h| h.1 == 7).count(), 1);
    }
    fn dead_complement(rows: u32, dead: &RoaringBitmap) -> RoaringBitmap {
        let mut live = RoaringBitmap::new();
        live.insert_range(0..rows);
        live -= dead;
        live
    }

    #[test]
    fn a_delete_in_a_delta_or_in_the_base_is_never_returned() {
        let (base_rows, delta_rows) = (base_rows(), delta_rows());
        let (base, delta) = (graph(&base_rows, DIMS), graph(&delta_rows, DIMS));
        let graphs = [&base, &delta];
        let stitch = stitched(&base, &[&delta]);
        let mut scratch = stitch.scratch(&graphs);
        // Base row 700 and delta row 1550 are deleted: no live mask holds them.
        let base_live = dead_complement(1500, &[700u32].into_iter().collect());
        let delta_live = dead_complement(1600, &[1550u32, 1551].into_iter().collect());
        let live = [Some(&base_live), Some(&delta_live)];
        let (hits, _) = stitch
            .candidates_with_norms(&graphs, &base_rows[700].1, 64, 10, &live, &mut scratch)
            .unwrap();
        assert!(hits.iter().all(|h| !(h.0 == 0 && h.1 == 700)));
        assert_eq!(hits.len(), 10);
        let (hits, _) = stitch
            .candidates_with_norms(&graphs, &delta_rows[150].1, 64, 10, &live, &mut scratch)
            .unwrap();
        assert!(
            hits.iter()
                .all(|h| !(h.0 == 1 && (h.1 == 1550 || h.1 == 1551)))
        );
        assert_eq!(hits.len(), 10);
    }

    #[test]
    fn a_single_graph_is_the_zero_delta_case_of_the_same_walk() {
        let rows = base_rows();
        let g = graph(&rows, DIMS);
        let mut scratch = g.scratch();
        for i in [3usize, 90, 777, 1400] {
            let (a, _) = g
                .candidates_with_norms(&rows[i].1, 48, 10, None, &mut scratch)
                .unwrap();
            let single = Stitch::single();
            let (b, _) = single
                .candidates_with_norms(&[&g], &rows[i].1, 48, 10, &[None], &mut scratch)
                .unwrap();
            assert_eq!(
                a.iter().map(|x| x.0).collect::<Vec<_>>(),
                b.iter().map(|x| x.1).collect::<Vec<_>>()
            );
            assert_eq!(a[0].0, i as u32);
        }
    }

    #[test]
    fn several_deltas_join_the_same_hub() {
        let base_rows = base_rows();
        let d1: Vec<(u32, Vec<f32>)> = (1500..1560).map(|i| (i, vector(i as u64, DIMS))).collect();
        let d2: Vec<(u32, Vec<f32>)> = (1560..1640).map(|i| (i, vector(i as u64, DIMS))).collect();
        let (base, g1, g2) = (graph(&base_rows, DIMS), graph(&d1, DIMS), graph(&d2, DIMS));
        let graphs = [&base, &g1, &g2];
        let stitch = stitched(&base, &[&g1, &g2]);
        assert_eq!(stitch.deltas(), 2);
        let mut scratch = stitch.scratch(&graphs);
        for (t, rows) in [(1usize, &d1), (2, &d2)] {
            for (row, v) in rows.iter() {
                let (hits, _) = stitch
                    .candidates_with_norms(&graphs, v, 64, 3, &[None, None, None], &mut scratch)
                    .unwrap();
                assert_eq!((hits[0].0, hits[0].1), (t, *row));
            }
        }
        assert!(
            stitch
                .candidates_with_norms(&[&base], &d1[0].1, 8, 3, &[None], &mut scratch)
                .is_err()
        );
    }

    #[test]
    fn resident_bytes_stay_within_the_estimate() {
        let (base_rows, delta_rows) = (base_rows(), delta_rows());
        let (base, delta) = (graph(&base_rows, DIMS), graph(&delta_rows, DIMS));
        let stitch = stitched(&base, &[&delta]);
        let estimate = Stitch::estimate_bytes(base.len(), delta.len(), DIMS);
        assert!(
            stitch.resident_bytes() <= estimate,
            "{} > {estimate}",
            stitch.resident_bytes()
        );
        assert!(Stitch::single().resident_bytes() == 0);
    }

    #[test]
    fn a_cancelled_build_fails() {
        let (base_rows, delta_rows) = (base_rows(), delta_rows());
        let (base, delta) = (graph(&base_rows, DIMS), graph(&delta_rows, DIMS));
        assert!(Stitch::new(&[&base, &delta], &|| true).is_err());
    }
}
