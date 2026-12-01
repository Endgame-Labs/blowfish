//! Round G45 experiment (not production): split the highest in-degree hubs into `k` directional
//! clones that share the hub's codes, and a copy of the serving walk that runs over the split
//! graph. A clone is a graph node of its own (its own adjacency: one angular cone of the hub's
//! out-edges) whose vector is the hub's. Each in-edge `u -> h` is rewired to the clone whose cone
//! best continues the direction `h - u`. Visitation, scoring, and the one-bit screen are keyed by
//! the vector, so a hub is scored at most once per query, whichever clone reached it first.
//! Enabled by the `g43-experiment` feature; used only by the `g45_split` example.
#![allow(missing_docs)]
use super::navigation::{Hit, MAX_LINKS};
use super::{HotGraph, quant, vectors};
use rayon::prelude::*;

/// Counters of one walk.
#[derive(Clone, Copy, Default, Debug)]
pub struct W45 {
    pub expanded: usize,
    pub scored: usize,
    /// Neighbor ids read from adjacency lists (before the visited check).
    pub edges: usize,
}

/// A graph with some hubs split into clones. Node ids below `base` are the original nodes
/// (a split hub keeps its full adjacency there, for entry points); ids from `base` up are clones.
pub struct G45Split {
    pub links: Vec<[u32; 34]>,
    pub degrees: Vec<u8>,
    pub base: u32,
    /// Vector (original node) of each clone, indexed by `id - base`.
    pub vec_of: Vec<u32>,
    pub hubs: usize,
    pub clones: usize,
    /// Mean out-degree of the non-empty clones.
    pub mean_clone_degree: f64,
    /// Share of the rewired in-edges that went to each clone index (0..k).
    pub choice_share: Vec<f64>,
}

impl G45Split {
    pub fn bytes(&self) -> usize {
        self.links.len() * 136 + self.degrees.len() + self.vec_of.len() * 4
    }
}

/// Visited set and beam of a G45 walk.
pub struct Scr45 {
    words: Vec<u64>,
    stamp: u64,
    beam: Vec<B>,
}
#[derive(Clone, Copy)]
struct B {
    hit: Hit,
    node: u32,
    h: u16,
    expanded: bool,
}
impl Scr45 {
    const GEN: u64 = 1 << 32;
    fn begin(&mut self) {
        self.stamp = self.stamp.wrapping_add(Self::GEN);
        if self.stamp == 0 {
            self.words.fill(0);
            self.stamp = Self::GEN;
        }
    }
    #[inline(always)]
    fn insert(&mut self, id: u32) -> bool {
        let word = &mut self.words[id as usize / 32];
        let bit = 1u64 << (id % 32);
        if *word & !(u32::MAX as u64) != self.stamp {
            *word = self.stamp | bit;
            true
        } else {
            let previous = *word;
            *word |= bit;
            previous & bit == 0
        }
    }
    fn tail_hamming(&self) -> u16 {
        let n = 8.min(self.beam.len()).max(1);
        let sum: u32 = self.beam[self.beam.len() - n..]
            .iter()
            .map(|b| u32::from(b.h))
            .sum();
        sum.div_ceil(n as u32) as u16
    }
}

struct HubPlan {
    /// Cone of each out-edge position of the hub (0..k).
    cone: Vec<u8>,
    /// Cone centroids as SQ8 codes (k rows of dims), scales, and `<centroid, hub>`.
    codes: Vec<i8>,
    scales: Vec<f32>,
    along: Vec<f32>,
    used: Vec<bool>,
}

impl HotGraph {
    /// In-degree of every node.
    pub fn g45_in_degrees(&self) -> Vec<u32> {
        let mut deg = vec![0u32; self.len()];
        for (l, &d) in self.links.iter().zip(&self.degrees) {
            for &t in &l[..d as usize] {
                deg[t as usize] += 1;
            }
        }
        deg
    }

    /// Fresh scratch for G45 walks.
    pub fn g45_scratch(&self) -> Scr45 {
        Scr45 {
            words: vec![0; self.len().div_ceil(32)],
            stamp: 0,
            beam: Vec::new(),
        }
    }

    /// The graph as served, as a split graph with no clones (adjacency borrowed by the caller).
    pub fn g45_links(&self) -> (&[[u32; 34]], &[u8]) {
        (&self.links, &self.degrees)
    }

    fn deq(&self, id: u32, out: &mut [f32]) {
        let d = self.codes.dims;
        let s = self.codes.scales[id as usize];
        for (o, &c) in out
            .iter_mut()
            .zip(&self.codes.values[id as usize * d..(id as usize + 1) * d])
        {
            *o = f32::from(c) * s;
        }
    }

    /// Spherical k-means of the unit directions from `hub` to its out-neighbors.
    fn plan(&self, hub: u32, k: usize) -> HubPlan {
        let d = self.codes.dims;
        let deg = self.degrees[hub as usize] as usize;
        let mut vh = vec![0f32; d];
        self.deg_vec(hub, &mut vh);
        let mut dirs = vec![0f32; deg * d];
        let mut tmp = vec![0f32; d];
        for (j, &w) in self.links[hub as usize][..deg].iter().enumerate() {
            self.deq(w, &mut tmp);
            let row = &mut dirs[j * d..(j + 1) * d];
            for ((r, &a), &b) in row.iter_mut().zip(&tmp).zip(&vh) {
                *r = a - b;
            }
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|x| *x /= n);
        }
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let k = k.min(deg).max(1);
        // Farthest-first initialization.
        let mut cent: Vec<Vec<f32>> = vec![dirs[..d].to_vec()];
        while cent.len() < k {
            let far = (0..deg)
                .map(|j| {
                    let best = cent
                        .iter()
                        .map(|c| dot(c, &dirs[j * d..(j + 1) * d]))
                        .fold(f32::MIN, f32::max);
                    (best, j)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap()
                .1;
            cent.push(dirs[far * d..(far + 1) * d].to_vec());
        }
        let mut cone = vec![0u8; deg];
        for _ in 0..8 {
            for (j, c) in cone.iter_mut().enumerate() {
                let row = &dirs[j * d..(j + 1) * d];
                *c = (0..k)
                    .max_by(|&a, &b| dot(&cent[a], row).total_cmp(&dot(&cent[b], row)))
                    .unwrap() as u8;
            }
            for (ci, c) in cent.iter_mut().enumerate() {
                let mut sum = vec![0f32; d];
                let mut any = false;
                for (j, &cj) in cone.iter().enumerate() {
                    if cj as usize == ci {
                        any = true;
                        sum.iter_mut()
                            .zip(&dirs[j * d..(j + 1) * d])
                            .for_each(|(s, x)| *s += x);
                    }
                }
                if any {
                    let n = sum.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                    sum.iter_mut().for_each(|x| *x /= n);
                    *c = sum;
                }
            }
        }
        let mut codes = vec![0i8; k * d];
        let mut scales = vec![0f32; k];
        let mut along = vec![0f32; k];
        let mut used = vec![false; k];
        for &c in &cone {
            used[c as usize] = true;
        }
        for (ci, c) in cent.iter().enumerate() {
            let wide: Vec<f64> = c.iter().map(|&x| f64::from(x)).collect();
            let (q, s) = quant::encode(&wide);
            codes[ci * d..(ci + 1) * d].copy_from_slice(&q);
            scales[ci] = s;
            along[ci] = dot(c, &vh);
        }
        HubPlan {
            cone,
            codes,
            scales,
            along,
            used,
        }
    }

    fn deg_vec(&self, id: u32, out: &mut [f32]) {
        self.deq(id, out)
    }

    /// Split the top `hub_frac` of nodes by in-degree into `k` clones each.
    pub fn g45_split(&self, hub_frac: f64, k: usize) -> G45Split {
        let n = self.len();
        let d = self.codes.dims;
        let indeg = self.g45_in_degrees();
        let want = ((n as f64) * hub_frac).round() as usize;
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.par_sort_unstable_by(|&a, &b| {
            indeg[b as usize].cmp(&indeg[a as usize]).then(a.cmp(&b))
        });
        let mut hubs: Vec<u32> = order[..want]
            .iter()
            .copied()
            .filter(|&h| self.degrees[h as usize] as usize >= 2)
            .collect();
        hubs.sort_unstable();
        let mut slot = vec![u32::MAX; n];
        for (s, &h) in hubs.iter().enumerate() {
            slot[h as usize] = s as u32;
        }
        let plans: Vec<HubPlan> = hubs.par_iter().map(|&h| self.plan(h, k)).collect();
        let base = n as u32;
        let ids = |slot: usize, c: usize| base + (slot * k + c) as u32;
        // Rewire one source's adjacency. `from` is the vector the edges leave.
        let rewire = |from: u32, out: &mut [u32; 34]| -> (usize, [u64; 8]) {
            let deg = self.degrees[from as usize] as usize;
            let fc = &self.codes.values[from as usize * d..(from as usize + 1) * d];
            let fs = self.codes.scales[from as usize];
            let mut chosen = [0u64; 8];
            for (j, &t) in self.links[from as usize][..deg].iter().enumerate() {
                let s = slot[t as usize];
                if s == u32::MAX {
                    out[j] = t;
                    continue;
                }
                let p = &plans[s as usize];
                let mut best = (f32::MIN, 0usize);
                for c in 0..p.scales.len() {
                    if !p.used[c] {
                        continue;
                    }
                    let dp = (self.codes.dot)(&p.codes[c * d..(c + 1) * d], fc) as f32
                        * p.scales[c]
                        * fs;
                    let score = p.along[c] - dp;
                    if score > best.0 {
                        best = (score, c);
                    }
                }
                out[j] = ids(s as usize, best.1);
                chosen[best.1.min(7)] += 1;
            }
            (deg, chosen)
        };
        let total = n + hubs.len() * k;
        let mut links = vec![[0u32; 34]; total];
        let mut degrees = vec![0u8; total];
        let chosen: Vec<[u64; 8]> = links[..n]
            .par_iter_mut()
            .zip(degrees[..n].par_iter_mut())
            .enumerate()
            .map(|(u, (l, dg))| {
                let (deg, ch) = rewire(u as u32, l);
                *dg = deg as u8;
                ch
            })
            .collect();
        let mut share = vec![0f64; k.min(8)];
        for ch in &chosen {
            for (s, &c) in share.iter_mut().zip(ch) {
                *s += c as f64;
            }
        }
        let sum: f64 = share.iter().sum::<f64>().max(1.);
        share.iter_mut().for_each(|s| *s /= sum);
        let (mut clone_deg, mut nonempty) = (0usize, 0usize);
        let mut vec_of = vec![0u32; hubs.len() * k];
        for (s, &h) in hubs.iter().enumerate() {
            let p = &plans[s];
            for c in 0..k {
                vec_of[s * k + c] = h;
                let id = n + s * k + c;
                let mut dg = 0;
                for (j, &cj) in p.cone.iter().enumerate() {
                    if cj as usize == c {
                        links[id][dg] = links[h as usize][j];
                        dg += 1;
                    }
                }
                degrees[id] = dg as u8;
                if dg > 0 {
                    nonempty += 1;
                    clone_deg += dg;
                }
            }
        }
        G45Split {
            links,
            degrees,
            base,
            vec_of,
            hubs: hubs.len(),
            clones: nonempty,
            mean_clone_degree: clone_deg as f64 / nonempty.max(1) as f64,
            choice_share: share,
        }
    }

    /// The walk over `links` and `degrees` (the served adjacency or a split graph's), with ids
    /// from `base` up mapped to vectors by `vec_of`. Returns the vectors of the beam (nearest
    /// first) and counters. With `counts`, tallies each expanded vector.
    #[allow(clippy::too_many_arguments)]
    pub fn g45_walk(
        &self,
        links: &[[u32; 34]],
        degrees: &[u8],
        base: u32,
        vec_of: &[u32],
        prep: &super::Prep,
        ef: usize,
        count: usize,
        st: &mut Scr45,
        counts: Option<&mut [u32]>,
    ) -> (Vec<u32>, W45) {
        if let Some(c) = counts {
            self.g45_walk_inner::<true>(links, degrees, base, vec_of, prep, ef, count, st, c)
        } else {
            self.g45_walk_inner::<false>(links, degrees, base, vec_of, prep, ef, count, st, &mut [])
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn g45_walk_inner<const STATS: bool>(
        &self,
        links: &[[u32; 34]],
        degrees: &[u8],
        base: u32,
        vec_of: &[u32],
        prep: &super::Prep,
        ef: usize,
        count: usize,
        st: &mut Scr45,
        counts: &mut [u32],
    ) -> (Vec<u32>, W45) {
        let ef = ef.max(count).min(self.len());
        let margin = (((prep.signs.len() * 64) as f32).sqrt() / 2.).ceil() as u16;
        let skips = |tail: u16, h: u16| h > tail.saturating_add(margin);
        let map = |id: u32| {
            if id >= base {
                vec_of[(id - base) as usize]
            } else {
                id
            }
        };
        let score = |id: u32| self.codes.score(&prep.code, prep.scale, id);
        st.begin();
        st.beam.clear();
        st.insert(prep.entry);
        st.beam.push(B {
            hit: Hit {
                id: prep.entry,
                distance: score(prep.entry),
            },
            node: prep.entry,
            h: self.bits.hamming(&prep.signs, prep.entry),
            expanded: false,
        });
        let mut w = W45 {
            scored: 1,
            ..W45::default()
        };
        let mut next = 0;
        let mut pn = [0u32; MAX_LINKS];
        let mut pv = [0u32; MAX_LINKS];
        loop {
            while next < st.beam.len() && st.beam[next].expanded {
                next += 1;
            }
            if next == st.beam.len() {
                break;
            }
            let cur = st.beam[next].node;
            st.beam[next].expanded = true;
            next += 1;
            w.expanded += 1;
            if STATS {
                counts[cur as usize] += 1;
            }
            let degree = degrees[cur as usize] as usize;
            w.edges += degree;
            let mut cnt = 0;
            for &node in &links[cur as usize][..degree] {
                let v = map(node);
                if st.insert(v) {
                    pn[cnt] = node;
                    pv[cnt] = v;
                    cnt += 1;
                }
            }
            let mut hamming = [0u16; MAX_LINKS];
            for &v in &pv[..cnt] {
                self.bits.prefetch(v);
            }
            for (h, &v) in hamming.iter_mut().zip(&pv[..cnt]) {
                *h = self.bits.hamming(&prep.signs, v);
            }
            let mut tail = st.tail_hamming();
            let (mut ahead, mut issued) = (0, 0);
            for position in 0..cnt {
                while issued < position + 3 && ahead < cnt {
                    if !(st.beam.len() >= ef && skips(tail, hamming[ahead])) {
                        self.codes.prefetch(pv[ahead]);
                        issued += 1;
                    }
                    ahead += 1;
                }
                let (node, v, h) = (pn[position], pv[position], hamming[position]);
                if st.beam.len() >= ef && skips(tail, h) {
                    continue;
                }
                let hit = Hit {
                    id: v,
                    distance: score(v),
                };
                w.scored += 1;
                if st.beam.len() < ef || hit < st.beam.last().unwrap().hit {
                    let pos = st.beam.partition_point(|b| b.hit < hit);
                    st.beam.insert(
                        pos,
                        B {
                            hit,
                            node,
                            h,
                            expanded: false,
                        },
                    );
                    if st.beam.len() > ef {
                        st.beam.pop();
                    }
                    next = next.min(pos);
                    tail = st.tail_hamming();
                }
            }
        }
        let mut out: Vec<u32> = st.beam.iter().map(|b| b.hit.id).collect();
        out.truncate(count);
        (out, w)
    }

    /// Prepared query for G45 walks (the G43 one).
    pub fn g45_prepare(&self, q: &[f32]) -> super::Prep {
        let _ = vectors::normalized;
        self.g43_prepare(q)
    }
}
