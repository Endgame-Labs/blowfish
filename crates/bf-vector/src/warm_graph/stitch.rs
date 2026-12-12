//! One walk across a base graph and its delta graphs (Round G50).
//!
//! The graphs keep their own links. Sparse bridges join them: every delta node links to its
//! nearest hub (base) nodes, and each of those hub nodes links back to it, up to a cap. One beam
//! then walks the union (node ids `0..nb` are the hub's, then each delta's in turn), scores each
//! node with its own tier's SQ8 codes (a row's code and scale are its own, so scores compare
//! across tiers; a Euclidean delta's codes are translated into the hub's frame first, see
//! `frames`), and screens with one-bit codes centered on the hub's mean (the deltas' are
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
    quant,
};
use crate::{CosineNorm, Error, Result, RoaringBitmap, rabitq::RaBitQ};
use rayon::prelude::*;
use std::sync::{Arc, Weak};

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
    /// One-bit codes of every delta node, centered on the hub's mean. The bridge arrays are shared
    /// (`Arc`) so [`Self::reuse`] gives a graph that keeps its codes and row order the same
    /// stitch without copying or rebuilding it.
    tail: Option<Arc<binary::Bits>>,
    /// Links from each hub node to delta nodes (`up_off` has one slot more than the hub has nodes).
    up_off: Arc<Vec<u32>>,
    up: Arc<Vec<u32>>,
    /// Links from each delta node (all deltas in node order) to hub nodes, `bridges` each.
    down: Arc<Vec<u32>>,
    bridges: usize,
    /// For a Euclidean stitch, each delta's rows coded in the hub's frame (translated by the hub's
    /// center, not the delta's own), so one query is comparable with every tier: `None` for a delta
    /// already in that frame and for every cosine delta. Derived from the delta's codes, so
    /// [`Self::reuse`] shares it; a delta that would lose too much resolution there is `None` here and
    /// listed in `own_frame`.
    frames: Vec<Option<Arc<quant::Codes>>>,
    /// For a Euclidean stitch, the deltas that keep their own frame (and their own codes' full
    /// resolution) because the hub's would code them too coarsely: the walk codes the query in
    /// their frame too, and adds the difference of the two frames' constant to their scores.
    /// Their bridges were found with codes in the hub's frame, dropped after.
    own_frame: Vec<bool>,
    /// The rotation every own-frame tier's query is coded with (the tiers share the hub's seed and
    /// width), built once with the stitch instead of per query. `None` when no tier keeps its frame.
    rotation: Option<Arc<RaBitQ>>,
    /// The codes of the graphs this stitch was built over (the hub's first), held weakly: the
    /// identity of everything the bridges derive from, except the hub's links, which the hub's
    /// identity covers.
    built_over: Vec<Weak<quant::Codes>>,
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
    /// Euclidean deltas that keep their own frame, scored with a second query code, because the
    /// hub's frame would code them more than `MAX_REFRAME_COARSENING` times coarser.
    pub own_frame_deltas: usize,
    /// The largest median coarsening a delta's rows met in the hub's frame (1 when none moved).
    pub max_coarsening: f32,
}

impl Stitch {
    /// The stitch of a single graph: nothing to join.
    pub fn single() -> Self {
        Self::default()
    }
    /// The stitch of `new` made from this one, which joined `old`, when the bridges cannot differ:
    /// the same hub graph, and delta graphs that carry the very codes (and so the row order) of
    /// the old deltas and the same tier rows, as a delta's first-pass graph and its finished graph
    /// do. Bridges come from walking the hub with each delta row's code and from those links
    /// inverted, and the deltas' own links are never read, so they are the same bits. `None`
    /// (build instead) for anything else: another hub, a repack or reorder (other codes), a
    /// different slab, or a stitch that was not built over `old`.
    pub fn reuse(&self, old: &[&HotGraph], new: &[&HotGraph]) -> Option<Self> {
        let same = |a: &HotGraph, b: &HotGraph| {
            Arc::ptr_eq(&a.codes, &b.codes)
                && a.dims == b.dims
                && a.rows == b.rows
                && a.len() == b.len()
        };
        if self.tail.is_none()
            || old.len() != new.len()
            || old.len() != self.starts.len() + 1
            || old.len() != self.built_over.len()
            || !std::ptr::eq(old[0], new[0])
            || old.iter().zip(&self.built_over).any(|(g, w)| {
                w.upgrade()
                    .is_none_or(|codes| !Arc::ptr_eq(&codes, &g.codes))
            })
            || !old.iter().zip(new).skip(1).all(|(a, b)| same(a, b))
        {
            return None;
        }
        Some(Self {
            starts: self.starts.clone(),
            tail: self.tail.clone(),
            frames: self.frames.clone(),
            own_frame: self.own_frame.clone(),
            rotation: self.rotation.clone(),
            up_off: self.up_off.clone(),
            up: self.up.clone(),
            down: self.down.clone(),
            bridges: self.bridges,
            built_over: new.iter().map(|g| Arc::downgrade(&g.codes)).collect(),
        })
    }
    /// Join `graphs[1..]` to `graphs[0]`, the hub. `cancelled` is polled between blocks of work.
    /// A Euclidean delta whose rows the hub's coordinate frame would code more than
    /// `MAX_REFRAME_COARSENING` times coarser keeps its own frame (and its own walk's resolution);
    /// the rest share the hub's. Fails (`InvalidInput`) for graphs that cannot be joined at all:
    /// other rotations, or no match in dimensions; or, rarely, a delta that is not coarsened
    /// enough to keep its own frame yet has a row past the Euclidean norm limit in the hub's frame
    /// (a delta that would be coarsened that much is kept in its own frame first, which is safe).
    /// A cancelled build, even one cancelled only briefly while rows were skipped, is an `Io`
    /// error of kind `Interrupted`, never an installed stitch.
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
        let mut stats = StitchStats {
            max_coarsening: 1.,
            ..StitchStats::default()
        };
        // `frames` holds each delta's rows in the hub's frame while the bridges are made; a delta
        // that keeps its own frame has them only until then.
        let mut own_frame = Vec::with_capacity(deltas.len());
        let mut frames = Vec::with_capacity(deltas.len());
        for d in deltas {
            super::check(cancelled)?;
            let (frame, own) = match d.codes.reframed(&hub.codes, hub.dims, cancelled)? {
                None => (None, false),
                Some(r) if r.coarsening > quant::MAX_REFRAME_COARSENING => {
                    stats.max_coarsening = stats.max_coarsening.max(r.coarsening);
                    stats.own_frame_deltas += 1;
                    (Some(Arc::new(r.codes)), true)
                }
                Some(r) if !r.in_range => {
                    return Err(Error::InvalidInput(
                        "row too large to share the hub's frame".into(),
                    ));
                }
                Some(r) => {
                    stats.max_coarsening = stats.max_coarsening.max(r.coarsening);
                    (Some(Arc::new(r.codes)), false)
                }
            };
            frames.push(frame);
            own_frame.push(own);
        }
        let mut tail = hub.bits.empty_like();
        let mut starts = Vec::with_capacity(deltas.len());
        let mut next = nb;
        for (delta, frame) in deltas.iter().zip(&frames) {
            let codes = frame.as_deref().unwrap_or(&delta.codes);
            tail.append(&binary::Bits::with_mean(codes, &mean, cancelled)?);
            starts.push(next);
            next += delta.len() as u32;
        }
        let dims = hub.codes.dims;
        let any_own = own_frame.iter().any(|&own| own);
        let delta_nodes = total - hub.len();
        // Each delta node walks the hub with its own code as the query.
        let mut down = vec![u32::MAX; delta_nodes * bridges];
        let mut at = 0usize;
        let latch = super::Latch::new();
        for (delta, frame) in deltas.iter().zip(&frames) {
            let delta_codes = frame.as_deref().unwrap_or(&delta.codes);
            let part = &mut down[at * bridges..(at + delta.len()) * bridges];
            let tail = &tail;
            part.par_chunks_mut(bridges).enumerate().for_each_init(
                || Scratch::new(hub.len()),
                |scratch, (d, out)| {
                    if latch.poll(cancelled) {
                        return;
                    }
                    let code = &delta_codes.values[d * dims..(d + 1) * dims];
                    let scale = delta_codes.scales[d];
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
        latch.check(cancelled)?;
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
        // A delta that keeps its own frame needs no copy of its rows in the hub's.
        for (frame, own) in frames.iter_mut().zip(&own_frame) {
            if *own {
                *frame = None;
            }
        }
        Ok((
            Self {
                starts,
                tail: Some(Arc::new(tail)),
                frames,
                rotation: if any_own {
                    Some(Arc::new(hub.codes.rotation(dims)?))
                } else {
                    None
                },
                own_frame,
                up_off: Arc::new(up_off),
                up: Arc::new(up),
                down: Arc::new(down),
                bridges,
                built_over: graphs.iter().map(|g| Arc::downgrade(&g.codes)).collect(),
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
            + self
                .frames
                .iter()
                .flatten()
                .map(|c| c.values.capacity() + 4 * (c.scales.capacity() + c.energy.capacity()))
                .sum::<usize>()
            + 4 * (self.starts.capacity()
                + self.up_off.capacity()
                + self.up.capacity()
                + self.down.capacity())) as u64
    }
    /// Bytes a Euclidean stitch holds for the deltas' codes in the hub's frame (the padded codes, a
    /// scale, and a half squared norm a row); a cosine stitch holds none.
    fn frame_bytes(delta: usize, dims: usize, euclidean: bool) -> usize {
        if euclidean {
            delta * (dims.next_power_of_two() + 8)
        } else {
            0
        }
    }
    /// Bytes [`Self::new`] retains for a hub of `hub` nodes and deltas of `delta` nodes in all, of
    /// `dims` coordinates (the bridges, the deltas' one-bit codes, and for a Euclidean stitch the
    /// deltas' codes in the hub's frame; not the walk scratch).
    pub fn estimate_bytes(hub: usize, delta: usize, dims: usize, euclidean: bool) -> u64 {
        let bridges = BRIDGES.min(hub);
        let bits = dims.div_ceil(64) * 8;
        // Each hub node keeps at most UP_CAP links, and there are at most as many as bridges.
        let up = (delta * bridges).min(hub * UP_CAP);
        (delta * bits
            + Self::frame_bytes(delta, dims, euclidean)
            + 4 * ((hub + 1) + up + delta * bridges + 8)) as u64
    }
    /// What a stitch is charged: `(retained, peak)` bytes, each with the graph reservations' stated
    /// margin. Retained is the stitch and `workers` walk scratch arrays over the union; the peak
    /// adds the build's temporaries (the per-node fill counts and one scratch per build thread).
    pub fn reservation(
        hub: usize,
        delta: usize,
        dims: usize,
        euclidean: bool,
        workers: usize,
        threads: usize,
    ) -> (u64, u64) {
        let retained = Self::estimate_bytes(hub, delta, dims, euclidean)
            + workers as u64 * Self::scratch_bytes(hub + delta)
            + (1 << 20);
        // Re-framing writes the new codes straight into their final arrays (counted in `retained`,
        // though a delta that keeps its own frame drops its copy afterward), and holds one f32 a
        // row for the median's selection and one f64 row per thread.
        let reframing = if euclidean {
            (4 * delta + threads * 8 * dims.next_power_of_two()) as u64
        } else {
            0
        };
        let peak = retained + hub as u64 + threads as u64 * Self::scratch_bytes(hub) + reframing;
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
    /// The codes the walk scores tier `t` with: its own, or in the hub's frame.
    fn codes_of<'a>(&'a self, graphs: &'a [&HotGraph], t: usize) -> &'a quant::Codes {
        match t.checked_sub(1).and_then(|d| self.frames[d].as_deref()) {
            Some(frame) => frame,
            None => &graphs[t].codes,
        }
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
        hub.validate_query(query)?;
        if ef == 0 || count == 0 {
            return Err(Error::InvalidInput("unsupported graph query shape".into()));
        }
        let rotated = hub.codes.rotated_query(query)?;
        let (code, scale) = quant::encode(&rotated);
        let signs = hub.bits.query(&rotated);
        let nb = hub.len() as u32;
        let screen = match &self.tail {
            Some(tail) => Screen::new(&hub.bits, &signs).with_tail(tail, nb),
            None => Screen::new(&hub.bits, &signs),
        };
        // A delta that keeps its own frame is scored with the query coded in that frame. A frame's
        // score is `d/2 - |q - c|/2` (half the squared distance, less half the query's squared
        // distance to the frame's center, the same for every row of the frame), so adding that
        // constant back puts every tier on the scale of the true half squared distance. (Shifting
        // by the difference of constants only would leave the sums at the size of the farthest
        // frame's, and f32 could no longer tell the rows of a near tier apart.) With no delta of
        // its own frame, scores stay as the hub's codes give them.
        let any_own = self.own_frame.iter().any(|&own| own);
        let half_norm = |center: &[f32]| {
            query
                .iter()
                .zip(center)
                .map(|(q, c)| (f64::from(*q) - f64::from(*c)).powi(2))
                .sum::<f64>()
                / 2.
        };
        let hub_shift = if any_own {
            half_norm(&hub.codes.center) as f32
        } else {
            0.
        };
        let own: Vec<Option<(Vec<i8>, f32, f32)>> = self
            .own_frame
            .iter()
            .zip(&graphs[1..])
            .map(|(&own, g)| {
                if !own {
                    return Ok(None);
                }
                let rotation = self
                    .rotation
                    .as_ref()
                    .ok_or_else(|| Error::InvalidInput("stitch lacks its rotation".into()))?;
                let (code, scale) = quant::encode(&g.codes.rotated_with(rotation, query));
                Ok(Some((code, scale, half_norm(&g.codes.center) as f32)))
            })
            .collect::<Result<_>>()?;
        let score = |id: u32| {
            if id < nb {
                hub.codes.score(&code, scale, id) + hub_shift
            } else {
                let t = self.tier_of(nb, id);
                let row = id - self.starts[t - 1];
                match &own[t - 1] {
                    Some((code, scale, shift)) => graphs[t].codes.score(code, *scale, row) + shift,
                    None => self.codes_of(graphs, t).score(&code, scale, row) + hub_shift,
                }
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
                    self.codes_of(graphs, t).prefetch(id - self.starts[t - 1])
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
        let estimate = Stitch::estimate_bytes(base.len(), delta.len(), DIMS, false);
        assert!(
            stitch.resident_bytes() <= estimate,
            "{} > {estimate}",
            stitch.resident_bytes()
        );
        assert!(Stitch::single().resident_bytes() == 0);
    }

    /// A delta's first-pass graph and its finished graph (they share codes and row order).
    fn staged(rows: &[(u32, Vec<f32>)]) -> (HotGraph, HotGraph) {
        let mut b = HotGraphBuilder::new(DIMS, rows.len()).unwrap();
        for (id, v) in rows {
            let bytes: Vec<u8> = v
                .iter()
                .flat_map(|x| f16::from_f32(*x).to_le_bytes())
                .collect();
            b.append(&[*id], &bytes, &|| false).unwrap();
        }
        let mut first = None;
        let (finished, _) = b
            .finish_staged(
                &crate::warm_graph::Plan::production(),
                |g| {
                    first = Some(g);
                    Ok(())
                },
                &|| false,
            )
            .unwrap();
        (first.expect("a first pass graph"), finished)
    }
    fn same_bridges(a: &Stitch, b: &Stitch) {
        assert_eq!(a.starts, b.starts);
        assert_eq!(a.up_off, b.up_off);
        assert_eq!(a.up, b.up);
        assert_eq!(a.down, b.down);
        assert_eq!(a.bridges, b.bridges);
        let (ta, tb) = (a.tail.as_ref().unwrap(), b.tail.as_ref().unwrap());
        assert_eq!(ta.bytes(), tb.bytes());
        for row in 0..(ta.bytes() / (DIMS.div_ceil(64) * 8)) as u32 {
            assert_eq!(ta.row(row), tb.row(row));
        }
    }

    #[test]
    fn a_finished_graph_reuses_its_first_pass_stitch_bit_for_bit() {
        let (base_rows, delta_rows) = (base_rows(), delta_rows());
        let base = graph(&base_rows, DIMS);
        let (first, finished) = staged(&delta_rows);
        // The passes changed the links, not the codes.
        assert!(first.links != finished.links);
        let old = stitched(&base, &[&first]);
        let reused = old
            .reuse(&[&base, &first], &[&base, &finished])
            .expect("the same codes and row order reuse the bridges");
        let built = stitched(&base, &[&finished]);
        same_bridges(&reused, &built);
        // And it walks the same: identical candidates over the finished graph.
        let graphs = [&base, &finished];
        let (mut a, mut b) = (reused.scratch(&graphs), built.scratch(&graphs));
        for (_, v) in delta_rows.iter().step_by(9) {
            let ra = reused
                .candidates_with_norms(&graphs, v, 64, 10, &[None, None], &mut a)
                .unwrap();
            let rb = built
                .candidates_with_norms(&graphs, v, 64, 10, &[None, None], &mut b)
                .unwrap();
            assert_eq!(ra.0.len(), rb.0.len());
            assert!(
                ra.0.iter()
                    .zip(&rb.0)
                    .all(|(x, y)| (x.0, x.1) == (y.0, y.1))
            );
        }
        // The reused stitch is itself reusable for the next swap.
        assert!(
            reused
                .reuse(&[&base, &finished], &[&base, &finished])
                .is_some()
        );
    }

    #[test]
    fn reuse_is_refused_when_the_bridges_could_differ() {
        let (base_rows, delta_rows) = (base_rows(), delta_rows());
        let base = graph(&base_rows, DIMS);
        let (first, finished) = staged(&delta_rows);
        let old = stitched(&base, &[&first]);
        // Another hub graph, even over the same rows (a recluster or a hub's own swap).
        let other_hub = graph(&base_rows, DIMS);
        assert!(
            old.reuse(&[&base, &first], &[&other_hub, &finished])
                .is_none()
        );
        // A delta rebuilt from the same rows has its own codes: a repack or reorder looks like it.
        let rebuilt = graph(&delta_rows, DIMS);
        assert!(old.reuse(&[&base, &first], &[&base, &rebuilt]).is_none());
        // The same vectors in another order, and another slab's rows.
        let mut shuffled = delta_rows.clone();
        shuffled.reverse();
        let reordered = graph(&shuffled, DIMS);
        assert!(old.reuse(&[&base, &first], &[&base, &reordered]).is_none());
        // Different tier rows over the very same codes are not the same stitch either.
        let mut moved = staged(&delta_rows).1;
        moved.rows = moved.rows.iter().map(|r| r + 1).collect();
        assert!(old.reuse(&[&base, &first], &[&base, &moved]).is_none());
        // A stitch that was not built over `old`, a different count, and a single graph.
        let unrelated = stitched(&base, &[&rebuilt]);
        assert!(
            unrelated
                .reuse(&[&base, &first], &[&base, &finished])
                .is_none()
        );
        assert!(old.reuse(&[&base, &first], &[&base]).is_none());
        assert!(Stitch::single().reuse(&[&base], &[&base]).is_none());
        // The old stitch stays valid for its own graphs.
        assert!(old.reuse(&[&base, &first], &[&base, &first]).is_some());
    }

    #[test]
    fn a_cancelled_build_fails() {
        let (base_rows, delta_rows) = (base_rows(), delta_rows());
        let (base, delta) = (graph(&base_rows, DIMS), graph(&delta_rows, DIMS));
        assert!(Stitch::new(&[&base, &delta], &|| true).is_err());
    }
}
