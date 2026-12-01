//! Round G49 experiment (not production): walk a base graph and a delta graph with one beam.
//!
//! The two graphs keep their own links. Sparse bridges join them: every delta node links to its
//! nearest base nodes, and each of those base nodes links back to it (up to a cap). One beam then
//! walks the union (node ids `0..nb` are the base's, `nb..` the delta's), scored with each tier's
//! own SQ8 codes (the codes are per row, so scores compare across tiers) and screened with one-bit
//! codes centered on the base's mean. Shadowed base rows stay traversable and never reach the
//! shortlist, as in a single tier.
use super::{
    HotGraph, HotScratch, binary,
    navigation::{MAX_LINKS, Screen},
    quant, rabitq, vectors,
};
use crate::{CosineNorm, Error, Result, RoaringBitmap};
use rayon::prelude::*;

/// Two graphs joined by bridges.
pub struct Stitched<'a> {
    base: &'a HotGraph,
    delta: &'a HotGraph,
    nb: u32,
    bits: binary::Bits,
    up_off: Vec<u32>,
    up: Vec<u32>,
    down_off: Vec<u32>,
    down: Vec<u32>,
    dead: RoaringBitmap,
    entries: Vec<u32>,
}

/// Bridge counts, for reports.
#[derive(Clone, Copy, Debug, Default)]
pub struct BridgeStats {
    pub down_links: usize,
    pub up_links: usize,
    pub base_nodes_with_up: usize,
    pub build_seconds: f64,
}

impl<'a> Stitched<'a> {
    /// Join `delta` to `base`. `dead` holds the base rows the delta shadows. Every delta node gets
    /// its `m` nearest base nodes as links, and each of those links back, `up_cap` at most per base
    /// node. `bridge_ef` is the beam of the walk that finds a delta node's base neighbors.
    pub fn new(
        base: &'a HotGraph,
        delta: &'a HotGraph,
        dead: RoaringBitmap,
        m: usize,
        up_cap: usize,
        bridge_ef: usize,
    ) -> Result<(Self, BridgeStats)> {
        let started = std::time::Instant::now();
        if base.dims != delta.dims || base.len() + delta.len() >= u32::MAX as usize {
            return Err(Error::InvalidInput("graphs do not match".into()));
        }
        if base.links[0].len() + up_cap > MAX_LINKS || delta.links[0].len() + m > MAX_LINKS {
            return Err(Error::InvalidInput("too many bridges".into()));
        }
        let nb = base.len() as u32;
        let mean = binary::mean(&base.codes, &|| false)?;
        let delta_bits = binary::Bits::with_mean(&delta.codes, &mean, &|| false)?;
        let bits = base.bits.concat(&delta_bits);
        let dims = base.codes.dims;
        // Each delta node walks the base graph with its own code as the query.
        let found: Vec<Vec<u32>> = (0..delta.len())
            .into_par_iter()
            .map_init(
                || super::navigation::Scratch::new(base.len()),
                |scratch, d| {
                    let code = &delta.codes.values[d * dims..(d + 1) * dims];
                    let scale = delta.codes.scales[d];
                    let signs = bits.row(nb + d as u32).to_vec();
                    let screen = Screen::new(&bits, &signs);
                    let entry = base
                        .entries
                        .iter()
                        .map(|&id| (id, base.codes.score(code, scale, id)))
                        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                        .unwrap()
                        .0;
                    let (hits, _) = scratch.search_prefetched(
                        &base.links,
                        &base.degrees,
                        entry,
                        bridge_ef.max(m).min(base.len()),
                        |id| base.codes.score(code, scale, id),
                        |id| base.codes.prefetch(id),
                        Some(screen),
                    );
                    hits.into_iter().take(m).map(|h| h.id).collect()
                },
            )
            .collect();
        let mut stats = BridgeStats::default();
        let mut down_off = vec![0u32];
        let mut down = Vec::new();
        let mut ups: Vec<Vec<u32>> = vec![Vec::new(); base.len()];
        for (d, list) in found.iter().enumerate() {
            for &b in list {
                down.push(b);
                let u = &mut ups[b as usize];
                if u.len() < up_cap {
                    u.push(nb + d as u32);
                }
            }
            down_off.push(down.len() as u32);
        }
        let mut up_off = vec![0u32];
        let mut up = Vec::new();
        for u in &ups {
            up.extend_from_slice(u);
            up_off.push(up.len() as u32);
            stats.base_nodes_with_up += usize::from(!u.is_empty());
        }
        stats.down_links = down.len();
        stats.up_links = up.len();
        let mut entries = base.entries.clone();
        entries.extend(delta.entries.iter().map(|e| e + nb));
        stats.build_seconds = started.elapsed().as_secs_f64();
        Ok((
            Self {
                base,
                delta,
                nb,
                bits,
                up_off,
                up,
                down_off,
                down,
                dead,
                entries,
            },
            stats,
        ))
    }

    /// Bytes the bridges and the combined one-bit codes add over the two graphs.
    pub fn extra_bytes(&self) -> usize {
        self.bits.bytes()
            + 4 * (self.up_off.len() + self.up.len() + self.down_off.len() + self.down.len())
    }

    /// One scratch sized for the union.
    pub fn scratch(&self) -> HotScratch {
        HotScratch(super::navigation::Scratch::new(
            self.base.len() + self.delta.len(),
        ))
    }

    /// The nearest `count` live rows of the union by one walk at beam `ef`, as `(row, norm)`, and
    /// the number of scores. Shadowed base rows are traversed and dropped.
    pub fn candidates_with_norms(
        &self,
        query: &[f32],
        ef: usize,
        count: usize,
        scratch: &mut HotScratch,
    ) -> Result<(Vec<(u32, CosineNorm)>, usize)> {
        crate::distance::validate(query, self.base.dims)?;
        let q = vectors::normalized(query);
        let rotated = rabitq::RaBitQ::new(q.len(), 42)?.rotate(&q);
        let (code, scale) = quant::encode(&rotated);
        let signs = self.bits.query(&rotated);
        let screen = Screen::new(&self.bits, &signs);
        let nb = self.nb;
        let score = |id: u32| {
            if id < nb {
                self.base.codes.score(&code, scale, id)
            } else {
                self.delta.codes.score(&code, scale, id - nb)
            }
        };
        let entry = self
            .entries
            .iter()
            .map(|&id| (id, score(id)))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .unwrap()
            .0;
        let evaluations = scratch.0.search_with(
            |id, out: &mut [u32; MAX_LINKS]| {
                if id < nb {
                    let b = id as usize;
                    let degree = self.base.degrees[b] as usize;
                    out[..degree].copy_from_slice(&self.base.links[b][..degree]);
                    let extra = &self.up[self.up_off[b] as usize..self.up_off[b + 1] as usize];
                    out[degree..degree + extra.len()].copy_from_slice(extra);
                    degree + extra.len()
                } else {
                    let d = (id - nb) as usize;
                    let degree = self.delta.degrees[d] as usize;
                    for (slot, &l) in out.iter_mut().zip(&self.delta.links[d][..degree]) {
                        *slot = l + nb;
                    }
                    let extra =
                        &self.down[self.down_off[d] as usize..self.down_off[d + 1] as usize];
                    out[degree..degree + extra.len()].copy_from_slice(extra);
                    degree + extra.len()
                }
            },
            entry,
            ef.max(count).min(self.base.len() + self.delta.len()),
            score,
            |id| {
                if id < nb {
                    self.base.codes.prefetch(id)
                } else {
                    self.delta.codes.prefetch(id - nb)
                }
            },
            |_| {},
            Some(screen),
        );
        let mut out = Vec::with_capacity(count);
        for h in scratch.0.hits() {
            let (row, norm) = if h.id < nb {
                let row = self.base.rows[h.id as usize];
                if self.dead.contains(row) {
                    continue;
                }
                (row, self.base.norms[h.id as usize])
            } else {
                let d = (h.id - nb) as usize;
                (self.delta.rows[d], self.delta.norms[d])
            };
            out.push((row, norm));
            if out.len() == count {
                break;
            }
        }
        Ok((out, evaluations + self.entries.len()))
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

    #[test]
    fn a_stitched_walk_never_returns_a_shadowed_base_row() {
        let dims = 64;
        let base_rows: Vec<(u32, Vec<f32>)> =
            (0..1500).map(|i| (i, vector(i as u64, dims))).collect();
        // Rows 0..100 are rewritten to a different vector; 1500..1600 are new.
        let mut delta_rows: Vec<(u32, Vec<f32>)> = (0..100)
            .map(|i| (i, vector(10_000 + i as u64, dims)))
            .collect();
        delta_rows.extend((1500..1600).map(|i| (i, vector(i as u64, dims))));
        let (base, delta) = (graph(&base_rows, dims), graph(&delta_rows, dims));
        let dead: RoaringBitmap = (0..100).collect();
        let (stitched, _) = Stitched::new(&base, &delta, dead, 4, 8, 64).unwrap();
        let mut scratch = stitched.scratch();
        for row in 0..100u32 {
            // The old vector of a rewritten row is exactly its shadowed base node's.
            let (hits, _) = stitched
                .candidates_with_norms(&base_rows[row as usize].1, 64, 5, &mut scratch)
                .unwrap();
            assert!(
                hits.iter().all(|h| h.0 != row),
                "row {row} came back from its shadowed base node"
            );
        }
        // A new row is found by its own vector through the bridges.
        for (row, v) in delta_rows.iter().filter(|r| r.0 >= 1500) {
            let (hits, _) = stitched
                .candidates_with_norms(v, 64, 3, &mut scratch)
                .unwrap();
            assert_eq!(hits[0].0, *row);
        }
        // A rewritten row is found at its new vector, once.
        let (hits, _) = stitched
            .candidates_with_norms(&delta_rows[7].1, 64, 5, &mut scratch)
            .unwrap();
        assert_eq!(hits[0].0, 7);
        assert_eq!(hits.iter().filter(|h| h.0 == 7).count(), 1);
    }
}
