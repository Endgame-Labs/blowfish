//! Round G43 experiment (not production): the production graph copied into one record per node
//! (array of structures), and a copy of the serving walk that runs over either layout with a
//! configurable software prefetch. Every variant takes the same steps as the production walk,
//! so results and scored counts are identical; the harness asserts it.
//! Enabled by the `g43-experiment` feature; used only by the `g43_pack` example.
use super::navigation::{Hit, MAX_LINKS};
use super::{HotGraph, quant, rabitq, vectors};
use crate::CosineNorm;
use rayon::prelude::*;
use std::alloc::{Layout, alloc_zeroed, dealloc};

/// A query rotated, quantized, and sign-coded once, so walks can be timed alone.
pub struct Prep {
    pub(super) code: Vec<i8>,
    pub(super) scale: f32,
    pub(super) signs: Vec<u64>,
    pub(super) entry: u32,
}

/// One packed record per node, `stride` bytes apart, from a page-aligned allocation:
/// `[bits | scale f32, degree u8 | links | pad to codes_at | SQ8 codes]`.
pub struct Packed {
    base: *mut u8,
    layout: Layout,
    stride: usize,
    per: usize,
    dims: usize,
    meta_at: usize,
    links_at: usize,
    codes_at: usize,
    dot: fn(&[i8], &[i8]) -> i32,
}
// SAFETY: the buffer is written once during `pack` and only read afterward.
unsafe impl Send for Packed {}
unsafe impl Sync for Packed {}
impl Drop for Packed {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `pack`.
        unsafe { dealloc(self.base, self.layout) }
    }
}
impl Packed {
    /// Bytes of one record.
    pub fn stride(&self) -> usize {
        self.stride
    }
    /// Total bytes.
    pub fn bytes(&self) -> usize {
        self.layout.size()
    }
    #[inline(always)]
    fn rec(&self, id: u32) -> *const u8 {
        self.base.wrapping_add(id as usize * self.stride)
    }
}

impl HotGraph {
    /// Copy this graph into packed records. `aligned` pads the record to whole 128-byte lines
    /// with the codes starting on a line; otherwise records are tight and the codes follow the links.
    pub fn g43_pack(&self, aligned: bool) -> Packed {
        let n = self.len();
        let dims = self.dims.next_power_of_two();
        let per = self.bits.row(0).len();
        let meta_at = per * 8;
        let links_at = meta_at + 8;
        let mut codes_at = links_at + 34 * 4;
        if aligned {
            codes_at = codes_at.next_multiple_of(128);
        }
        let stride = if aligned {
            (codes_at + dims).next_multiple_of(128)
        } else {
            (codes_at + dims).next_multiple_of(16)
        };
        assert_eq!(self.codes.dims, dims);
        let layout = Layout::from_size_align(n * stride, 16384).unwrap();
        // SAFETY: nonzero size, valid alignment.
        let base = unsafe { alloc_zeroed(layout) };
        assert!(!base.is_null());
        // SAFETY: freshly allocated, exclusively owned until returned.
        let all = unsafe { std::slice::from_raw_parts_mut(base, n * stride) };
        all.par_chunks_mut(stride).enumerate().for_each(|(id, r)| {
            for (i, w) in self.bits.row(id as u32).iter().enumerate() {
                r[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }
            r[meta_at..meta_at + 4].copy_from_slice(&self.codes.scales[id].to_le_bytes());
            r[meta_at + 4] = self.degrees[id];
            for (i, l) in self.links[id].iter().enumerate() {
                r[links_at + i * 4..links_at + i * 4 + 4].copy_from_slice(&l.to_le_bytes());
            }
            let c = &self.codes.values[id * dims..(id + 1) * dims];
            // SAFETY: i8 and u8 have the same layout.
            r[codes_at..codes_at + dims]
                .copy_from_slice(unsafe { std::slice::from_raw_parts(c.as_ptr().cast(), dims) });
        });
        Packed {
            base,
            layout,
            stride,
            per,
            dims,
            meta_at,
            links_at,
            codes_at,
            dot: self.codes.dot,
        }
    }

    /// Everything a walk needs about one query.
    pub fn g43_prepare(&self, query: &[f32]) -> Prep {
        let q = vectors::normalized(query);
        let rotated = rabitq::RaBitQ::new(q.len(), 42).unwrap().rotate(&q);
        let (code, scale) = quant::encode(&rotated);
        let signs = self.bits.query(&rotated);
        let entry = self
            .entries
            .iter()
            .map(|&id| (id, self.codes.score(&code, scale, id)))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .unwrap()
            .0;
        Prep {
            code,
            scale,
            signs,
            entry,
        }
    }

    /// The production walk, on a prepared query. Returns hits (graph nodes) and scored count.
    pub fn g43_prod_walk(
        &self,
        prep: &Prep,
        ef: usize,
        count: usize,
        scratch: &mut super::HotScratch,
    ) -> (Vec<Hit>, usize) {
        let screen = super::navigation::Screen::new(&self.bits, &prep.signs);
        let (mut hits, evals) = scratch.0.search_prefetched(
            &self.links,
            &self.degrees,
            prep.entry,
            ef.max(count).min(self.len()),
            |id| self.codes.score(&prep.code, prep.scale, id),
            |id| self.codes.prefetch(id),
            Some(screen),
        );
        hits.truncate(count);
        (hits, evals)
    }

    /// Tier row and cached norm of a graph node.
    pub fn g43_row_norm(&self, node: u32) -> (u32, CosineNorm) {
        (self.rows[node as usize], self.norms[node as usize])
    }

    /// The experiment walk over the separate arrays.
    pub fn g43_walk_soa(
        &self,
        prep: &Prep,
        ef: usize,
        count: usize,
        cfg: Cfg,
        st: &mut Scr,
    ) -> (Vec<Hit>, usize) {
        walk(
            &Soa(self),
            prep,
            ef.max(count).min(self.len()),
            cfg,
            st,
            count,
        )
    }

    /// The experiment walk over packed records.
    pub fn g43_walk_aos(
        &self,
        packed: &Packed,
        prep: &Prep,
        ef: usize,
        count: usize,
        cfg: Cfg,
        st: &mut Scr,
    ) -> (Vec<Hit>, usize) {
        walk(packed, prep, ef.max(count).min(self.len()), cfg, st, count)
    }

    /// Fresh scratch for the experiment walks.
    pub fn g43_scratch(&self) -> Scr {
        Scr {
            words: vec![0; self.len().div_ceil(32)],
            stamp: 0,
            beam: Vec::new(),
        }
    }
}

/// Prefetch settings of an experiment walk. Production is `bits: 0, codes: 3, links: false`.
#[derive(Clone, Copy, Debug)]
pub struct Cfg {
    /// Rolling prefetch distance of the one-bit rows (0 prefetches the whole batch first).
    pub bits: usize,
    /// How many unrejected neighbors ahead the SQ8 codes are prefetched.
    pub codes: usize,
    /// Prefetch the adjacency lines of each node as it enters the beam.
    pub links: bool,
}

trait Lay: Sync {
    fn adjacent(&self, id: u32, out: &mut [u32; MAX_LINKS]) -> usize;
    fn hamming(&self, q: &[u64], id: u32) -> u16;
    fn pf_bits(&self, id: u32);
    fn pf_codes(&self, id: u32);
    fn pf_links(&self, id: u32);
    fn score(&self, code: &[i8], scale: f32, id: u32) -> f32;
}
struct Soa<'a>(&'a HotGraph);
impl Lay for Soa<'_> {
    #[inline(always)]
    fn adjacent(&self, id: u32, out: &mut [u32; MAX_LINKS]) -> usize {
        let degree = self.0.degrees[id as usize] as usize;
        out[..degree].copy_from_slice(&self.0.links[id as usize][..degree]);
        degree
    }
    #[inline(always)]
    fn hamming(&self, q: &[u64], id: u32) -> u16 {
        self.0.bits.hamming(q, id)
    }
    #[inline(always)]
    fn pf_bits(&self, id: u32) {
        self.0.bits.prefetch(id)
    }
    #[inline(always)]
    fn pf_codes(&self, id: u32) {
        self.0.codes.prefetch(id)
    }
    #[inline(always)]
    fn pf_links(&self, id: u32) {
        quant::prefetch_lines(self.0.links[id as usize].as_ptr().cast(), 136);
        quant::prefetch_line((&self.0.degrees[id as usize] as *const u8).cast());
    }
    #[inline(always)]
    fn score(&self, code: &[i8], scale: f32, id: u32) -> f32 {
        self.0.codes.score(code, scale, id)
    }
}
impl Lay for Packed {
    #[inline(always)]
    fn adjacent(&self, id: u32, out: &mut [u32; MAX_LINKS]) -> usize {
        let r = self.rec(id);
        // SAFETY: `id` is a node; the record holds meta and 34 links at these offsets.
        unsafe {
            let degree = *r.add(self.meta_at + 4) as usize;
            let links = r.add(self.links_at).cast::<u32>();
            for (i, o) in out.iter_mut().take(degree).enumerate() {
                *o = links.add(i).read_unaligned();
            }
            degree
        }
    }
    #[inline(always)]
    fn hamming(&self, q: &[u64], id: u32) -> u16 {
        // SAFETY: bits sit at offset 0 of an 8-aligned record, `per` words long.
        let row = unsafe { std::slice::from_raw_parts(self.rec(id).cast::<u64>(), self.per) };
        super::binary::hamming(q, row)
    }
    #[inline(always)]
    fn pf_bits(&self, id: u32) {
        quant::prefetch_lines(self.rec(id), self.per * 8)
    }
    #[inline(always)]
    fn pf_codes(&self, id: u32) {
        quant::prefetch_lines(self.rec(id).wrapping_add(self.codes_at), self.dims)
    }
    #[inline(always)]
    fn pf_links(&self, id: u32) {
        quant::prefetch_lines(self.rec(id).wrapping_add(self.meta_at), 8 + 136)
    }
    #[inline(always)]
    fn score(&self, code: &[i8], scale: f32, id: u32) -> f32 {
        let r = self.rec(id);
        // SAFETY: the record holds `dims` code bytes and the scale at these offsets.
        unsafe {
            let c = std::slice::from_raw_parts(r.add(self.codes_at).cast::<i8>(), self.dims);
            let s = r.add(self.meta_at).cast::<f32>().read_unaligned();
            1. - (self.dot)(code, c) as f32 * scale * s
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct BeamHit {
    pub(super) hit: Hit,
    pub(super) h: u16,
    pub(super) expanded: bool,
}
/// Visited set and beam of an experiment walk.
pub struct Scr {
    pub(super) words: Vec<u64>,
    pub(super) stamp: u64,
    pub(super) beam: Vec<BeamHit>,
}
impl Scr {
    const GENERATION: u64 = 1 << 32;
    pub(super) fn begin(&mut self) {
        self.stamp = self.stamp.wrapping_add(Self::GENERATION);
        if self.stamp == 0 {
            self.words.fill(0);
            self.stamp = Self::GENERATION;
        }
    }
    #[inline(always)]
    pub(super) fn insert(&mut self, id: u32) -> bool {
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
    pub(super) fn tail_hamming(&self) -> u16 {
        let n = 8.min(self.beam.len()).max(1);
        let sum: u32 = self.beam[self.beam.len() - n..]
            .iter()
            .map(|b| u32::from(b.h))
            .sum();
        sum.div_ceil(n as u32) as u16
    }
}

#[inline(always)]
fn walk<L: Lay>(
    lay: &L,
    prep: &Prep,
    ef: usize,
    cfg: Cfg,
    st: &mut Scr,
    count: usize,
) -> (Vec<Hit>, usize) {
    // Margin and screen rule as in `navigation::Screen::new`.
    let margin = (((prep.signs.len() * 64) as f32).sqrt() / 2.).ceil() as u16;
    let skips = |tail: u16, h: u16| h > tail.saturating_add(margin);
    st.begin();
    st.beam.clear();
    st.insert(prep.entry);
    st.beam.push(BeamHit {
        hit: Hit {
            id: prep.entry,
            distance: lay.score(&prep.code, prep.scale, prep.entry),
        },
        h: lay.hamming(&prep.signs, prep.entry),
        expanded: false,
    });
    let mut evaluations = 1;
    let mut next = 0;
    let mut pending = [0u32; MAX_LINKS];
    loop {
        while next < st.beam.len() && st.beam[next].expanded {
            next += 1;
        }
        if next == st.beam.len() {
            break;
        }
        let current = st.beam[next].hit;
        st.beam[next].expanded = true;
        next += 1;
        let degree = lay.adjacent(current.id, &mut pending);
        let mut n = 0;
        for position in 0..degree {
            let id = pending[position];
            if st.insert(id) {
                pending[n] = id;
                n += 1;
            }
        }
        let pending = &pending[..n];
        let mut hamming = [0u16; MAX_LINKS];
        if cfg.bits == 0 {
            for &id in pending {
                lay.pf_bits(id);
            }
            for (h, &id) in hamming.iter_mut().zip(pending) {
                *h = lay.hamming(&prep.signs, id);
            }
        } else {
            for &id in pending.iter().take(cfg.bits) {
                lay.pf_bits(id);
            }
            for i in 0..pending.len() {
                if let Some(&far) = pending.get(i + cfg.bits) {
                    lay.pf_bits(far);
                }
                hamming[i] = lay.hamming(&prep.signs, pending[i]);
            }
        }
        let mut tail = st.tail_hamming();
        let (mut ahead, mut issued) = (0, 0);
        for position in 0..pending.len() {
            while issued < position + cfg.codes && ahead < pending.len() {
                if !(st.beam.len() >= ef && skips(tail, hamming[ahead])) {
                    lay.pf_codes(pending[ahead]);
                    issued += 1;
                }
                ahead += 1;
            }
            let (id, h) = (pending[position], hamming[position]);
            if st.beam.len() >= ef && skips(tail, h) {
                continue;
            }
            let hit = Hit {
                id,
                distance: lay.score(&prep.code, prep.scale, id),
            };
            evaluations += 1;
            if st.beam.len() < ef || hit < st.beam.last().unwrap().hit {
                let pos = st.beam.partition_point(|b| b.hit < hit);
                st.beam.insert(
                    pos,
                    BeamHit {
                        hit,
                        h,
                        expanded: false,
                    },
                );
                if st.beam.len() > ef {
                    st.beam.pop();
                }
                next = next.min(pos);
                tail = st.tail_hamming();
                if cfg.links {
                    lay.pf_links(id);
                }
            }
        }
    }
    let mut out: Vec<Hit> = st.beam.iter().map(|b| b.hit).collect();
    out.truncate(count);
    (out, evaluations)
}
