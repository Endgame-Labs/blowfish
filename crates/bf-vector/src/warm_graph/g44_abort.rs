//! Round G44 experiment (not production): SQ8 codes of the *unrotated* vectors with the
//! coordinates sorted by descending energy, scored in chunks with an early abort once a
//! neighbor cannot enter the beam. Benchmark-only, behind the `g43-experiment` feature.
use super::g43_pack::{BeamHit, Scr};
use super::navigation::{Hit, MAX_LINKS};
use super::{HotGraph, quant, rabitq, vectors};
use half::f16;
use rayon::prelude::*;

/// Granularity of the stored residual (tail) norms, in dimensions.
pub const UNIT: usize = 128;
const BOUNDS: usize = 7; // boundaries at 128, 256, ..., 896

/// How a chunked score decides to stop.
#[derive(Clone, Debug, PartialEq)]
pub enum AbortMode {
    /// Always score all chunks.
    None,
    /// Stop only when partial plus Cauchy-Schwarz bound on the tail cannot enter: exact.
    Exact,
    /// Stop when partial plus `f` times the bound cannot enter, with `f` the `1 - eps` quantile
    /// of (true tail dot) / (bound) measured on training queries.
    Quantile(f64),
}

/// One experiment variant.
#[derive(Clone, Debug)]
pub struct G44Variant {
    /// Name used in the tables.
    pub name: String,
    /// Keep the one-bit Hamming screen of the production walk.
    pub screen: bool,
    /// Early-abort rule.
    pub abort: AbortMode,
    /// Chunk size in dims (multiple of 128 dividing 1,024).
    pub chunk: usize,
    /// Calibrated factors for each chunk boundary (set by the harness for `Quantile`).
    pub factors: Vec<f32>,
}

/// Variance-ordered unrotated SQ8 codes of every node, plus per-node tail norms.
pub struct G44Codes {
    pub(super) dims: usize,
    pub(super) order: Vec<u32>,
    pub(super) values: Vec<i8>,
    pub(super) scales: Vec<f32>,
    pub(super) tails: Vec<[f32; BOUNDS]>,
}

/// A prepared query for the chunked walk.
pub struct G44Query {
    code: Vec<i8>,
    scale: f32,
    tails: [f32; BOUNDS],
    /// The production prepared query (rotated one-bit signs for the screen).
    pub prep: super::Prep,
    entry: u32,
}

fn tails_of(code: &[i8]) -> [f32; BOUNDS] {
    let mut out = [0f32; BOUNDS];
    for (b, o) in out.iter_mut().enumerate() {
        let from = (b + 1) * UNIT;
        *o = code[from..]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt() as f32;
    }
    out
}

/// Per-dimension energy (mean of squared coordinates of the normalized vectors) over the rows.
pub fn energy(dims: usize, bytes: &[u8], rows: usize, stride: usize) -> Vec<f64> {
    let total = (0..rows)
        .step_by(stride)
        .collect::<Vec<_>>()
        .par_chunks(4096)
        .map(|idx| {
            let mut e = vec![0f64; dims];
            for &r in idx {
                let row = &bytes[r * dims * 2..(r + 1) * dims * 2];
                let v: Vec<f32> = row
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                    .collect();
                let v = vectors::normalized(&v);
                for (e, x) in e.iter_mut().zip(&v) {
                    *e += f64::from(*x) * f64::from(*x);
                }
            }
            e
        })
        .reduce(
            || vec![0f64; dims],
            |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                a
            },
        );
    let n = rows.div_ceil(stride) as f64;
    total.into_iter().map(|x| x / n).collect()
}

/// Per-dimension energy after the production rotation, over every `stride`th row.
pub fn energy_rotated(dims: usize, bytes: &[u8], rows: usize, stride: usize) -> Vec<f64> {
    let rq = rabitq::RaBitQ::new(dims, 42).unwrap();
    let total = (0..rows)
        .step_by(stride)
        .collect::<Vec<_>>()
        .par_chunks(1024)
        .map(|idx| {
            let mut e = vec![0f64; dims.next_power_of_two()];
            for &r in idx {
                let row = &bytes[r * dims * 2..(r + 1) * dims * 2];
                let v: Vec<f32> = row
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                    .collect();
                let v = vectors::normalized(&v);
                for (e, x) in e.iter_mut().zip(rq.rotate(&v)) {
                    *e += x * x;
                }
            }
            e
        })
        .reduce(
            || vec![0f64; dims.next_power_of_two()],
            |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                a
            },
        );
    let n = rows.div_ceil(stride) as f64;
    total.into_iter().map(|x| x / n).collect()
}

impl G44Codes {
    /// Encode every node's vector (from the f16 corpus bytes, row-major) in `order` (descending
    /// energy). Must run on the caller's rayon pool.
    pub fn build(graph: &HotGraph, bytes: &[u8], order: Vec<u32>) -> Self {
        let dims = graph.dims;
        assert_eq!(dims, 1024);
        assert_eq!(order.len(), dims);
        let n = graph.len();
        let mut values = vec![0i8; n * dims];
        let mut scales = vec![0f32; n];
        let mut tails = vec![[0f32; BOUNDS]; n];
        values
            .par_chunks_mut(dims)
            .zip(scales.par_iter_mut())
            .zip(tails.par_iter_mut())
            .enumerate()
            .for_each(|(node, ((out, scale), tail))| {
                let row = graph.rows[node] as usize;
                let v: Vec<f32> = bytes[row * dims * 2..(row + 1) * dims * 2]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                    .collect();
                let v = vectors::normalized(&v);
                let sorted: Vec<f64> = order.iter().map(|&j| f64::from(v[j as usize])).collect();
                let (code, s) = quant::encode(&sorted);
                out.copy_from_slice(&code);
                *scale = s;
                *tail = tails_of(&code);
            });
        Self {
            dims,
            order,
            values,
            scales,
            tails,
        }
    }

    /// Bytes resident (codes, scales, tails).
    pub fn bytes(&self) -> usize {
        self.values.len() + self.scales.len() * 4 + self.tails.len() * BOUNDS * 4
    }
}

/// Counters of one walk.
#[derive(Default, Clone, Copy, Debug)]
pub struct Work {
    /// Nodes that got at least one chunk scored.
    pub started: usize,
    /// Nodes scored in full.
    pub full: usize,
    /// Chunk dots computed.
    pub chunks: usize,
}

impl HotGraph {
    /// Prepare a query for the chunked walk: normalized, coordinates in `codes.order`, SQ8.
    pub fn g44_prepare(&self, codes: &G44Codes, query: &[f32]) -> G44Query {
        let q = vectors::normalized(query);
        let sorted: Vec<f64> = codes
            .order
            .iter()
            .map(|&j| f64::from(q[j as usize]))
            .collect();
        let (code, scale) = quant::encode(&sorted);
        let tails = tails_of(&code);
        let prep = self.g43_prepare(query);
        let dot = self.codes.dot;
        let entry = self
            .entries
            .iter()
            .map(|&id| {
                let s = id as usize * codes.dims;
                (
                    id,
                    1. - dot(&code, &codes.values[s..s + codes.dims]) as f32
                        * scale
                        * codes.scales[id as usize],
                )
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .unwrap()
            .0;
        G44Query {
            code,
            scale,
            tails,
            prep,
            entry,
        }
    }

    /// The chunked walk. Returns hits (graph nodes), work counters. When `calib` is given, every
    /// node is scored in full and, at each boundary of `v.chunk`, `(tail dot) / (bound)` is
    /// pushed to `calib[boundary index]` (bound is `||q_tail|| * ||x_tail||` in the code domain).
    pub fn g44_walk(
        &self,
        codes: &G44Codes,
        q: &G44Query,
        v: &G44Variant,
        ef: usize,
        count: usize,
        st: &mut Scr,
        mut calib: Option<&mut Vec<Vec<f32>>>,
    ) -> (Vec<Hit>, Work) {
        let ef = ef.max(count).min(self.len());
        let dims = codes.dims;
        let chunk = v.chunk;
        let nch = dims / chunk;
        let step = chunk / UNIT;
        let dot = self.codes.dot;
        let abort_on = v.abort != AbortMode::None && calib.is_none();
        let mut work = Work::default();
        // Score one node; None if aborted.
        let mut score = |id: u32, worst: Option<f32>, work: &mut Work| -> Option<f32> {
            let base = id as usize * dims;
            let row = &codes.values[base..base + dims];
            let xs = codes.scales[id as usize];
            let xt = &codes.tails[id as usize];
            work.started += 1;
            let mut partial = 0i32;
            let mut parts = [0i32; BOUNDS];
            let mut bounds = [0f32; BOUNDS];
            for c in 0..nch {
                if c + 1 < nch {
                    quant::prefetch_lines(row[(c + 1) * chunk..].as_ptr().cast(), chunk.min(256));
                }
                let from = c * chunk;
                partial += dot(&q.code[from..from + chunk], &row[from..from + chunk]);
                work.chunks += 1;
                if c + 1 < nch {
                    let b = (c + 1) * step - 1;
                    if calib.is_some() {
                        parts[c] = partial;
                        bounds[c] = q.tails[b] * xt[b];
                    } else if abort_on && let Some(w) = worst {
                        let f = if v.abort == AbortMode::Exact {
                            1.
                        } else {
                            v.factors[c]
                        };
                        let best = partial as f32 + f * q.tails[b] * xt[b] + 1.;
                        if 1. - best * q.scale * xs > w + 1e-5 {
                            return None;
                        }
                    }
                }
            }
            if let Some(calib) = calib.as_deref_mut() {
                for c in 0..nch - 1 {
                    if bounds[c] > 1e-3 {
                        calib[c].push((partial - parts[c]) as f32 / bounds[c]);
                    }
                }
            }
            work.full += 1;
            Some(1. - partial as f32 * q.scale * xs)
        };
        let prep = &q.prep;
        let margin = (((prep.signs.len() * 64) as f32).sqrt() / 2.).ceil() as u16;
        let skips = |tail: u16, h: u16| h > tail.saturating_add(margin);
        st.begin();
        st.beam.clear();
        st.insert(q.entry);
        let d0 = score(q.entry, None, &mut work).unwrap();
        st.beam.push(BeamHit {
            hit: Hit {
                id: q.entry,
                distance: d0,
            },
            h: if v.screen {
                self.bits.hamming(&prep.signs, q.entry)
            } else {
                0
            },
            expanded: false,
        });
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
            let degree = self.degrees[current.id as usize] as usize;
            pending[..degree].copy_from_slice(&self.links[current.id as usize][..degree]);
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
            if v.screen {
                for &id in pending {
                    self.bits.prefetch(id);
                }
                for (h, &id) in hamming.iter_mut().zip(pending) {
                    *h = self.bits.hamming(&prep.signs, id);
                }
            } else {
                for &id in pending {
                    quant::prefetch_lines(
                        codes.values[id as usize * dims..].as_ptr().cast(),
                        chunk.min(256),
                    );
                }
            }
            let mut tail = st.tail_hamming();
            let (mut ahead, mut issued) = (0, 0);
            for position in 0..pending.len() {
                if v.screen {
                    while issued < position + 3 && ahead < pending.len() {
                        if !(st.beam.len() >= ef && skips(tail, hamming[ahead])) {
                            quant::prefetch_lines(
                                codes.values[pending[ahead] as usize * dims..]
                                    .as_ptr()
                                    .cast(),
                                chunk.min(256),
                            );
                            issued += 1;
                        }
                        ahead += 1;
                    }
                }
                let (id, h) = (pending[position], hamming[position]);
                if v.screen && st.beam.len() >= ef && skips(tail, h) {
                    continue;
                }
                let worst = (st.beam.len() >= ef).then(|| st.beam.last().unwrap().hit.distance);
                let Some(distance) = score(id, worst, &mut work) else {
                    continue;
                };
                let hit = Hit { id, distance };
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
                }
            }
        }
        let mut out: Vec<Hit> = st.beam.iter().map(|b| b.hit).collect();
        out.truncate(count);
        (out, work)
    }

    /// Collect calibration samples for a variant's chunk size over the given queries: for each
    /// boundary, the sorted `(tail dot) / (bound)` ratios of every node the walk scored.
    pub fn g44_calibrate(
        &self,
        codes: &G44Codes,
        queries: &[&G44Query],
        v: &G44Variant,
        ef: usize,
        count: usize,
    ) -> Vec<Vec<f32>> {
        let nch = codes.dims / v.chunk;
        let mut st = self.g43_scratch();
        let mut ratios: Vec<Vec<f32>> = vec![Vec::new(); nch - 1];
        for q in queries {
            self.g44_walk(codes, q, v, ef, count, &mut st, Some(&mut ratios));
        }
        for r in &mut ratios {
            r.sort_by(|a, b| a.total_cmp(b));
        }
        ratios
    }
}

/// The factor at the `1 - eps` quantile of each boundary's ratios, capped at 1 (the exact bound).
pub fn factors(ratios: &[Vec<f32>], eps: f64) -> Vec<f32> {
    ratios
        .iter()
        .map(|r| {
            let i = (((1. - eps) * r.len() as f64) as usize).min(r.len() - 1);
            r[i].clamp(-1., 1.)
        })
        .collect()
}
