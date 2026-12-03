//! Compact, disposable Vamana construction. Two passes, with reciprocal robust pruning.
//! Locks protect only adjacency; a search copies one list before releasing its read lock.
//! Construction searches with the same beam core as serving, and prunes from the distances
//! that search already computed.
use super::{
    navigation::{Hit, Scratch},
    quant::Codes,
};
use parking_lot::RwLock;
use rayon::prelude::*;
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

/// Reusable per-thread construction state. Nothing here allocates after warm-up.
struct Work {
    search: Scratch,
    /// Nodes the last search expanded, then their exact distances from the point being inserted.
    expanded: Vec<Hit>,
    /// Candidate pool being pruned, sorted by distance from the center.
    pool: Vec<Hit>,
    picked: Vec<u32>,
    /// A copy of the point's new neighbors, which receive reverse edges while `picked` is reused.
    targets: Vec<u32>,
}
impl Work {
    fn new(n: usize) -> Self {
        Self {
            search: Scratch::new(n),
            expanded: Vec::with_capacity(256),
            pool: Vec::with_capacity(256),
            picked: Vec::with_capacity(DEGREE * 2),
            targets: Vec::with_capacity(DEGREE * 2),
        }
    }
    /// Robust-prune `self.pool` (distances already measured from `center`) into `self.picked`.
    ///
    /// `Codes::between` is `1 - dot` on unit vectors, which is half the *squared* L2 distance, so
    /// `alpha` here is DiskANN's alpha squared (1.2 here acts like 1.095 in unsquared L2 terms).
    /// Round G33 swept the second-pass alpha on the 2.68M NQ fixture (1.0, 1.2, 1.44, 1.6, 1.75):
    /// raising it only keeps more redundant short edges (mean degree 30.96 at 1.2, 31.90 at 1.44)
    /// and recall@10 at a fixed `ef` fell monotonically, so 1.2 stays.
    fn prune(&mut self, v: &Codes, center: u32, degree: usize, alpha: f32) {
        self.pool.retain(|p| p.id != center);
        self.pool.sort_unstable();
        self.picked.clear();
        while !self.pool.is_empty() && self.picked.len() < degree {
            let picked = self.pool[0];
            self.picked.push(picked.id);
            self.pool
                .retain(|p| p.id != picked.id && alpha * v.between(picked.id, p.id) > p.distance);
        }
    }
}
/// Out-degree cap of the graph. Round G46 measured 48 against 32 on the 2.68M NQ fixture: at matched
/// recall@10 the walk runs 1.23 to 1.47 times as fast (half the hops and a quarter fewer SQ8 scores),
/// because the one-bit screen makes the extra edges cheap. 64 gains 1 to 3 percent more for twice the
/// memory. Every size that depends on it derives from this constant.
pub(super) const DEGREE: usize = 48;
/// Ids per flat link row: the out-degree plus the two ring links (previous and next node).
pub(crate) const LINKS: usize = DEGREE + 2;
/// Construction beam width, steered by one-bit Hamming distance. Round GB1 measured this
/// matching or beating exact SQ8 steering at the same width on recall, with far fewer row reads.
pub(super) const BEAM: usize = 96;
/// Construction beam of the second pass; see [`Plan::production`].
const SECOND_BEAM: usize = 24;
#[derive(Clone, Copy)]
pub(super) struct Neighbors {
    ids: [u32; DEGREE * 2],
    len: u8,
}
impl Neighbors {
    fn empty() -> Self {
        Self {
            ids: [0; DEGREE * 2],
            len: 0,
        }
    }
    pub(super) fn as_slice(&self) -> &[u32] {
        &self.ids[..self.len as usize]
    }
    fn replace(&mut self, ids: &[u32]) {
        assert!(ids.len() <= self.ids.len());
        self.ids[..ids.len()].copy_from_slice(ids);
        self.len = ids.len() as u8;
    }
    fn push(&mut self, id: u32) {
        self.ids[self.len as usize] = id;
        self.len += 1;
    }
}
/// Fixed allowance on top of the per-row peak: per-thread visitation bitsets and construction
/// scratch for the largest build pool (six threads), the beam and neighbor scratch, and allocator
/// slack. Round GM1 measured the real fixed part far below it.
const FIXED: u64 = 64 << 20;
/// Safety margin on the per-row peak, as a fraction: 1/16, covering allocator rounding of the
/// large arrays and the capacities the build's vectors grow to. Round GM1 measured the true peak
/// within 1% of the per-row sum below, so this margin is real headroom, not a fudge.
const MARGIN_DIVISOR: u64 = 16;

/// Exact bytes per row at the construction peak. While `build` runs the graph holds the SQ8 codes
/// and scale, the tier row coordinate and cosine norm, the build-time adjacency (`RwLock<Neighbors>`),
/// the one-bit codes, and the insertion permutation. The one-bit codes stay resident (filtered scans
/// screen with them), so the publication peak (build adjacency, flat links, and one-bit codes
/// together) is the other candidate; the larger of the two is the peak.
pub(super) fn peak_bytes_per_row(padded: u64) -> Option<u64> {
    let lock = std::mem::size_of::<RwLock<Neighbors>>() as u64;
    // Codes (`padded` bytes) and scale (4), tier row (4), and norm (4).
    let base = padded.checked_add(4 + 4 + 4)?;
    let building = base
        .checked_add(lock)?
        .checked_add(padded.div_ceil(8).next_multiple_of(8))?
        .checked_add(4)?;
    // Flat links ([`LINKS`] ids of 4 bytes) and the degree byte, while the build adjacency still exists,
    // plus the one-bit codes, which stay resident for filtered scans.
    let publication = base
        .checked_add(lock)?
        .checked_add(LINKS as u64 * 4 + 1)?
        .checked_add(padded.div_ceil(8).next_multiple_of(8))?;
    Some(building.max(publication))
}
/// Bytes per row that the finished graph retains, as `HotGraph::resident_bytes` counts them.
fn retained_bytes_per_row(padded: u64) -> Option<u64> {
    // Codes, scale, tier row, norm, flat links and degree, and the resident one-bit codes.
    padded
        .checked_add(4 + 4 + 4 + LINKS as u64 * 4 + 1)?
        .checked_add(padded.div_ceil(8).next_multiple_of(8))
}
/// Reservation for building and then serving a graph: the construction peak with a stated 1/16
/// margin, or the retained graph with `queries` simultaneous visitation arrays, whichever is
/// larger. Round GM1 replaced a 25% surcharge on a doubled per-row estimate by this exact
/// breakdown, which a test checks against a counting allocator.
pub(super) fn reservation(rows: u64, padded: u64, queries: u64) -> Option<u64> {
    let construction = rows
        .checked_mul(peak_bytes_per_row(padded)?)?
        .checked_add(FIXED)?;
    let serving = rows
        .checked_mul(retained_bytes_per_row(padded)?)?
        .checked_add(
            queries.checked_mul(rows.div_ceil(32).checked_mul(8)?.checked_add(2 << 20)?)?,
        )?;
    construction
        .max(serving)
        .checked_add(construction.max(serving) / MARGIN_DIVISOR)
}
/// `bytes` with the stated 1/16 margin.
pub(super) fn with_margin(bytes: u64) -> u64 {
    bytes.saturating_add(bytes / MARGIN_DIVISOR)
}
/// One link-construction pass over a slice of the insertion order.
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    /// DiskANN's alpha squared (see `Work::prune`).
    pub alpha: f32,
    /// Construction beam width.
    pub beam: usize,
    /// The slice of the shuffled insertion order this pass inserts, as fractions of the rows.
    pub from: f64,
    /// The end of that slice.
    pub to: f64,
    /// Fill pass (Round GR1): keep every current neighbor, add the nearest searched nodes into the
    /// list's spare slots, and add no reverse edges.
    pub fill: bool,
    /// Bridge pass (Round GR1): see [`Bridge`].
    pub bridge: Option<Bridge>,
}
/// A pass that walks toward a perturbed copy of each point and gives the point extra in-edges from
/// nodes that sit near the perturbed copy (a query-like target at some distance from the point).
#[derive(Clone, Copy, Debug)]
pub struct Bridge {
    /// Norm of the random perturbation added to the unit point before normalizing.
    pub sigma: f32,
    /// In-edges added per point, from the nearest found nodes that do not already list it.
    pub edges: usize,
    /// Nodes to skip first: the nearest to the perturbed copy are the point's own near neighbors.
    pub skip: usize,
}
impl Pass {
    /// A pass over every row.
    pub const fn full(alpha: f32, beam: usize) -> Self {
        Self {
            alpha,
            beam,
            from: 0.,
            to: 1.,
            fill: false,
            bridge: None,
        }
    }
}
/// The passes of one build. Production runs [`Plan::production`].
#[derive(Clone, Debug)]
pub struct Plan {
    /// The passes, in order.
    pub passes: Vec<Pass>,
    /// After the last pass, give each node reverse edges from nodes that chose it, into its spare
    /// out-slots (Round GR1). `None` leaves the lists as the passes made them.
    pub reciprocate: Option<Reciprocate>,
}
/// Which reverse edges [`Plan::reciprocate`] adds.
#[derive(Clone, Copy, Debug)]
pub struct Reciprocate {
    /// Only add an edge into a node whose in-degree is below this (`u32::MAX` for every node).
    pub below: u32,
    /// At most this many edges per list (the list never exceeds the degree bound).
    pub cap: usize,
}
impl Plan {
    /// Alpha 1.0 at beam 96, then alpha 1.2 at beam 24.
    ///
    /// Round G46 raised the first beam from 64 to 96 with the degree from 32 to 48: a degree-48 list
    /// needs more candidates, and at beam 64 the new degree ran only 1.04 to 1.09 times as fast as
    /// degree 32 in process (full path, matched recall@10), while at beam 96 it runs 1.20 and 1.21
    /// times (0.965 and 0.975) for 23 s more build (79 s against 56 s on 2.68M NQ, 10 threads).
    /// A wider second beam (36, 48) buys a little more speed for more build time, and the same wide
    /// beams barely help degree 32 (1.07 and 1.01 times).
    ///
    /// Round G41's notes, at degree 32 and beam 64:
    ///
    /// Round G41 measured on the 2.68M-row NQ fixture (three workers, recall@10 at effort 100 from
    /// a 3,452-query exact truth): the first pass needs the wide beam (at beam 32 the graph reads
    /// 0.927 and at 24 it reads 0.909, against 0.960), but the second pass starts from a graph that
    /// already navigates, and a beam of 24 finishes it in 45 s instead of 97 with the same recall
    /// (0.9698 against 0.9694 to 0.9709 for two builds at beam 64). Retrying the rows whose pruning
    /// leaves fewer than 12 or 16 links at beam 64 changed nothing measurable (0.9691 to 0.9727,
    /// inside the spread between builds), and a point keeps its current neighbors in the pool it
    /// prunes, so no row loses the links the first pass gave it.
    pub fn production() -> Self {
        Self {
            passes: vec![Pass::full(1., BEAM), Pass::full(1.2, SECOND_BEAM)],
            reciprocate: None,
        }
    }
}
/// What one pass spent, summed over its workers (CPU nanoseconds) with event counts.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassProfile {
    /// Wall seconds of the pass, closing prune included.
    pub wall: f64,
    /// The beam search (Hamming-steered).
    pub search_ns: u64,
    /// True distances for the expanded nodes.
    pub dist_ns: u64,
    /// The point's own write lock, the candidate pool, the prune, and the list replace.
    pub own_ns: u64,
    /// Reverse edges in all: lock waits, pushes, and the overflow prunes.
    pub reverse_ns: u64,
    /// Of `reverse_ns`: waiting to take the targets' write locks.
    pub lock_wait_ns: u64,
    /// Of `reverse_ns`: the overflow prunes (distances and prune together).
    pub overflow_ns: u64,
    /// The closing prune of lists above the degree bound.
    pub cleanup_ns: u64,
    /// Points inserted.
    pub points: u64,
    /// Reverse edges that found the target's list full and pruned it.
    pub overflows: u64,
    /// Reverse edges appended to a list with room.
    pub pushes: u64,
    /// Scores made by the searches.
    pub scores: u64,
}
/// Per-pass totals the workers add into when they finish.
#[derive(Default)]
struct Totals {
    search: AtomicU64,
    dist: AtomicU64,
    own: AtomicU64,
    reverse: AtomicU64,
    lock_wait: AtomicU64,
    overflow: AtomicU64,
    points: AtomicU64,
    overflows: AtomicU64,
    pushes: AtomicU64,
    scores: AtomicU64,
}
#[derive(Default)]
struct Local {
    search: u64,
    dist: u64,
    own: u64,
    reverse: u64,
    lock_wait: u64,
    overflow: u64,
    points: u64,
    overflows: u64,
    pushes: u64,
    scores: u64,
}
struct Meter<'a> {
    total: &'a Totals,
    local: Local,
}
impl Drop for Meter<'_> {
    fn drop(&mut self) {
        let (t, l) = (self.total, &self.local);
        t.search.fetch_add(l.search, Ordering::Relaxed);
        t.dist.fetch_add(l.dist, Ordering::Relaxed);
        t.own.fetch_add(l.own, Ordering::Relaxed);
        t.reverse.fetch_add(l.reverse, Ordering::Relaxed);
        t.lock_wait.fetch_add(l.lock_wait, Ordering::Relaxed);
        t.overflow.fetch_add(l.overflow, Ordering::Relaxed);
        t.points.fetch_add(l.points, Ordering::Relaxed);
        t.overflows.fetch_add(l.overflows, Ordering::Relaxed);
        t.pushes.fetch_add(l.pushes, Ordering::Relaxed);
        t.scores.fetch_add(l.scores, Ordering::Relaxed);
    }
}
fn ns(since: Instant) -> u64 {
    since.elapsed().as_nanos() as u64
}
/// Called after every pass but the last, with the adjacency and what the pass spent.
pub(super) type BetweenPasses<'a> =
    dyn FnMut(&[RwLock<Neighbors>], &PassProfile) -> crate::Result<()> + 'a;
pub(super) fn build(
    v: &Codes,
    bits: &super::binary::Bits,
    entry: u32,
    plan: &Plan,
    between_passes: &mut BetweenPasses<'_>,
    cancelled: &(impl Fn() -> bool + Sync),
) -> crate::Result<(Vec<RwLock<Neighbors>>, Vec<PassProfile>)> {
    let n = v.scales.len();
    let mut profiles = Vec::new();
    let degree = DEGREE.min(n.saturating_sub(1));
    let mut links = Vec::with_capacity(n);
    for i in 0..n {
        super::check(cancelled)?;
        let mut seed = i as u64 + 7;
        let mut neighbors = Neighbors::empty();
        while neighbors.as_slice().len() < degree {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let id = (seed % n as u64) as u32;
            if id != i as u32 && !neighbors.as_slice().contains(&id) {
                neighbors.push(id);
            }
        }
        links.push(RwLock::new(neighbors));
    }
    let mut ids = (0..n as u32).collect::<Vec<_>>();
    let mut seed = 7u64;
    for i in (1..n).rev() {
        if i.is_multiple_of(4096) {
            super::check(cancelled)?;
        }
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ids.swap(i, seed as usize % (i + 1));
    }
    for (index, pass) in plan.passes.iter().enumerate() {
        let pass_started = Instant::now();
        let totals = Totals::default();
        let from = ((n as f64 * pass.from) as usize).min(n);
        let to = ((n as f64 * pass.to) as usize).clamp(from, n);
        ids[from..to].par_iter().for_each_init(
            || {
                (
                    Work::new(n),
                    Meter {
                        total: &totals,
                        local: Local::default(),
                    },
                )
            },
            |(w, m), &point| {
                if cancelled() {
                    return;
                }
                if let Some(b) = pass.bridge {
                    let t = Instant::now();
                    bridge_point(v, bits, &links, entry, point, b, pass.beam, degree, w);
                    m.local.search += ns(t);
                    m.local.points += 1;
                    return;
                }
                let own = bits.row(point);
                {
                    let beam = pass.beam;
                    let t = Instant::now();
                    w.expanded.clear();
                    let Work {
                        search, expanded, ..
                    } = w;
                    let scored = search.search_with(
                        |id, out| {
                            let row = links[id as usize].read();
                            let row = row.as_slice();
                            out[..row.len()].copy_from_slice(row);
                            row.len()
                        },
                        entry,
                        beam,
                        |id| bits.distance(own, id),
                        |id| bits.prefetch(id),
                        |hit| expanded.push(hit),
                        None,
                    );
                    m.local.scores += scored as u64;
                    m.local.search += ns(t);
                    // Steering used Hamming distance; the prune test needs true distances. Only the
                    // expanded nodes are measured, a small fraction of everything the search scored.
                    let t = Instant::now();
                    for i in 0..w.expanded.len() {
                        if let Some(next) = w.expanded.get(i + 4) {
                            v.prefetch(next.id);
                        }
                        let id = w.expanded[i].id;
                        w.expanded[i].distance = v.between(point, id);
                    }
                    m.local.dist += ns(t);
                    let t = Instant::now();
                    let mut current = links[point as usize].write();
                    // Candidates are unique, so only current neighbors they miss cost another score.
                    w.pool.clear();
                    w.pool.extend_from_slice(&w.expanded);
                    w.expanded.sort_unstable_by_key(|h| h.id);
                    for &id in current.as_slice() {
                        if w.expanded.binary_search_by_key(&id, |h| h.id).is_err() {
                            w.pool.push(Hit {
                                id,
                                distance: v.between(point, id),
                            });
                        }
                    }
                    if pass.fill {
                        let Work { pool, .. } = w;
                        pool.retain(|p| p.id != point && !current.as_slice().contains(&p.id));
                        pool.sort_unstable();
                        let room = degree.saturating_sub(current.as_slice().len());
                        for p in pool.iter().take(room) {
                            current.push(p.id);
                        }
                        drop(current);
                        m.local.own += ns(t);
                        m.local.points += 1;
                        return;
                    }
                    w.prune(v, point, degree, pass.alpha);
                    current.replace(&w.picked);
                    drop(current);
                    m.local.own += ns(t);
                }
                let t = Instant::now();
                w.targets.clear();
                w.targets.extend_from_slice(&w.picked);
                for target in 0..w.targets.len() {
                    let neighbor = w.targets[target];
                    let waited = Instant::now();
                    let mut incoming = links[neighbor as usize].write();
                    m.local.lock_wait += ns(waited);
                    if incoming.as_slice().contains(&point) {
                        continue;
                    }
                    if incoming.as_slice().len() < degree * 2 {
                        incoming.push(point);
                        m.local.pushes += 1;
                    } else {
                        let over = Instant::now();
                        w.pool.clear();
                        w.pool
                            .extend(incoming.as_slice().iter().chain([&point]).map(|&id| Hit {
                                id,
                                distance: v.between(neighbor, id),
                            }));
                        w.prune(v, neighbor, degree, pass.alpha);
                        incoming.replace(&w.picked);
                        m.local.overflow += ns(over);
                        m.local.overflows += 1;
                    }
                }
                m.local.reverse += ns(t);
                m.local.points += 1;
            },
        );
        super::check(cancelled)?;
        let cleanup_ns = AtomicU64::new(0);
        links.par_iter().enumerate().for_each_init(
            || Work::new(0),
            |w, (point, row)| {
                if cancelled() {
                    return;
                }
                let mut row = row.write();
                if row.as_slice().len() > degree {
                    let t = Instant::now();
                    w.pool.clear();
                    w.pool.extend(row.as_slice().iter().map(|&id| Hit {
                        id,
                        distance: v.between(point as u32, id),
                    }));
                    w.prune(v, point as u32, degree, pass.alpha);
                    row.replace(&w.picked);
                    cleanup_ns.fetch_add(ns(t), Ordering::Relaxed);
                }
            },
        );
        super::check(cancelled)?;
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        profiles.push(PassProfile {
            wall: pass_started.elapsed().as_secs_f64(),
            search_ns: get(&totals.search),
            dist_ns: get(&totals.dist),
            own_ns: get(&totals.own),
            reverse_ns: get(&totals.reverse),
            lock_wait_ns: get(&totals.lock_wait),
            overflow_ns: get(&totals.overflow),
            cleanup_ns: get(&cleanup_ns),
            points: get(&totals.points),
            overflows: get(&totals.overflows),
            pushes: get(&totals.pushes),
            scores: get(&totals.scores),
        });
        if index + 1 < plan.passes.len() {
            // Every list is at the degree bound and no worker holds a lock: a consistent graph.
            between_passes(&links, &profiles[index])?;
        }
    }
    if let Some(r) = plan.reciprocate {
        let t = Instant::now();
        reciprocate(v, &links, degree, r, cancelled)?;
        profiles.push(PassProfile {
            wall: t.elapsed().as_secs_f64(),
            ..PassProfile::default()
        });
    }
    Ok((links, profiles))
}

/// One point of a [`Bridge`] pass.
#[allow(clippy::too_many_arguments)]
fn bridge_point(
    v: &Codes,
    bits: &super::binary::Bits,
    links: &[RwLock<Neighbors>],
    entry: u32,
    point: u32,
    b: Bridge,
    beam: usize,
    degree: usize,
    w: &mut Work,
) {
    let d = v.dims;
    let row = &v.values[point as usize * d..(point as usize + 1) * d];
    let scale = f64::from(v.scales[point as usize]);
    let mut state = (u64::from(point) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut gauss = || {
        // Irwin-Hall: the sum of four uniforms, centered, is close enough to a Gaussian.
        let mut sum = 0f64;
        for _ in 0..4 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            sum += (state >> 11) as f64 / (1u64 << 53) as f64;
        }
        sum - 2.
    };
    let noise = (0..d).map(|_| gauss()).collect::<Vec<_>>();
    let norm = noise.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    let mut q = row
        .iter()
        .zip(&noise)
        .map(|(&c, g)| f64::from(c) * scale + f64::from(b.sigma) * g / norm)
        .collect::<Vec<_>>();
    let unit = q.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    q.iter_mut().for_each(|x| *x /= unit);
    let (code, qscale) = super::quant::encode(&q);
    let signs = bits.query(&q);
    w.expanded.clear();
    let Work {
        search, expanded, ..
    } = w;
    search.search_with(
        |id, out| {
            let row = links[id as usize].read();
            let row = row.as_slice();
            out[..row.len()].copy_from_slice(row);
            row.len()
        },
        entry,
        beam,
        |id| f32::from(bits.hamming(&signs, id)),
        |id| bits.prefetch(id),
        |hit| expanded.push(hit),
        None,
    );
    for h in w.expanded.iter_mut() {
        h.distance = v.score(&code, qscale, h.id);
    }
    w.expanded.sort_unstable();
    let mut added = 0;
    for h in w.expanded.iter().filter(|h| h.id != point).skip(b.skip) {
        if added == b.edges {
            break;
        }
        let mut list = links[h.id as usize].write();
        if list.as_slice().len() < degree && !list.as_slice().contains(&point) {
            list.push(point);
            added += 1;
        }
    }
}

/// Fill each list's spare slots with the nearest in-neighbors the list does not already hold (an edge
/// `t -> u` gains `u -> t`), when the in-degree of `t` is below the plan's bound. Reads a frozen copy of the in-neighbor table, so every list is
/// written by one task.
fn reciprocate(
    v: &Codes,
    links: &[RwLock<Neighbors>],
    degree: usize,
    r: Reciprocate,
    cancelled: &(impl Fn() -> bool + Sync),
) -> crate::Result<()> {
    let n = links.len();
    let mut off = vec![0usize; n + 1];
    for row in links {
        for &t in row.read().as_slice() {
            off[t as usize + 1] += 1;
        }
    }
    let indeg = off[1..].iter().map(|&d| d as u32).collect::<Vec<_>>();
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let mut cursor = off.clone();
    let mut rev = vec![0u32; off[n]];
    for (i, row) in links.iter().enumerate() {
        for &t in row.read().as_slice() {
            rev[cursor[t as usize]] = i as u32;
            cursor[t as usize] += 1;
        }
    }
    drop(cursor);
    links
        .par_iter()
        .enumerate()
        .for_each_init(Vec::<Hit>::new, |pool, (u, row)| {
            if cancelled() {
                return;
            }
            let mut row = row.write();
            let spare = degree.saturating_sub(row.as_slice().len()).min(r.cap);
            if spare == 0 {
                return;
            }
            pool.clear();
            for &t in &rev[off[u]..off[u + 1]] {
                if indeg[t as usize] < r.below && !row.as_slice().contains(&t) {
                    pool.push(Hit {
                        id: t,
                        distance: v.between(u as u32, t),
                    });
                }
            }
            pool.sort_unstable();
            for h in pool.iter().take(spare) {
                row.push(h.id);
            }
        });
    super::check(cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    /// Pins the pruning rule: a candidate survives when `alpha * between(picked, p) > d(center, p)`,
    /// with `between` the squared-distance scale (`1 - dot`).
    #[test]
    fn prune_keeps_a_candidate_only_when_alpha_times_its_distance_to_the_pick_exceeds_its_own() {
        let dims = 16;
        let transform = crate::rabitq::RaBitQ::new(dims, 42).unwrap();
        let mut codes = Codes {
            dims,
            values: Vec::new(),
            scales: Vec::new(),
            dot: super::super::quant::dot_kernel(),
        };
        // Angles in the first plane, in degrees: 0 is the center, 1 the nearest pick, 2 lies behind
        // the pick on the same side, 3 on the far side of the center.
        for degrees in [0f32, 20., 40., 200.] {
            let r = degrees.to_radians();
            let mut row = vec![0.; dims];
            row[0] = r.cos();
            row[1] = r.sin();
            let (code, scale) = super::super::quant::encode(&transform.rotate(&row));
            codes.values.extend(code);
            codes.scales.push(scale);
        }
        let run = |alpha: f32| {
            let mut w = Work::new(4);
            w.pool = (1..4u32)
                .map(|id| Hit {
                    id,
                    distance: codes.between(0, id),
                })
                .collect();
            w.prune(&codes, 0, DEGREE, alpha);
            w.picked.clone()
        };
        // Node 2 (40 degrees) is 0.0603 from the pick and 0.234 from the center: alpha 1.0 occludes it.
        assert_eq!(run(1.0), vec![1, 3]);
        // At alpha 4 the same node survives: 4 * 0.0603 > 0.234. The pruning compares squared scales.
        assert_eq!(run(4.0), vec![1, 2, 3]);
    }
    #[test]
    fn fixed_adjacency_cancels_mid_build_and_finishes_at_degree_bound() {
        let dims = 16;
        let n = 600;
        let transform = crate::rabitq::RaBitQ::new(dims, 42).unwrap();
        let mut codes = Codes {
            dims,
            values: Vec::new(),
            scales: Vec::new(),
            dot: super::super::quant::dot_kernel(),
        };
        for id in 0..n {
            let row = (0..dims)
                .map(|i| ((id * 29 + i * 37) as f32 * 0.127).sin())
                .collect::<Vec<_>>();
            let row = super::super::vectors::normalized(&row);
            let (code, scale) = super::super::quant::encode(&transform.rotate(&row));
            codes.values.extend(code);
            codes.scales.push(scale);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let checks = AtomicUsize::new(0);
        let bits = super::super::binary::Bits::new(&codes, &|| false).unwrap();
        let result = pool.install(|| {
            build(
                &codes,
                &bits,
                0,
                &Plan::production(),
                &mut |_, _| Ok(()),
                &|| checks.fetch_add(1, Ordering::Relaxed) >= 2000,
            )
        });
        assert!(
            matches!(result, Err(crate::Error::Io(e)) if e.kind() == std::io::ErrorKind::Interrupted)
        );
        assert!(checks.load(Ordering::Relaxed) >= 2000);
        let (nodes, _) = pool
            .install(|| {
                build(
                    &codes,
                    &bits,
                    0,
                    &Plan::production(),
                    &mut |_, _| Ok(()),
                    &|| false,
                )
            })
            .unwrap();
        assert_eq!(nodes.len(), n);
        assert!(std::mem::size_of::<RwLock<Neighbors>>() <= 4 * 2 * DEGREE + 32);
        for (id, row) in nodes.into_iter().enumerate() {
            let row = row.into_inner();
            assert!(row.as_slice().len() <= DEGREE);
            assert!(
                row.as_slice()
                    .iter()
                    .all(|x| *x < n as u32 && *x != id as u32)
            );
            let mut unique = row.as_slice().to_vec();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), row.as_slice().len());
        }
    }
}
