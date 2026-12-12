//! One-bit codes: graph construction steers with them, and filtered scans screen with them. Each row keeps the signs of its rotated,
//! mean-centered coordinates. Hamming distance orders neighbors well enough to steer a beam,
//! and it reads 128 bytes per row instead of 1,024; construction scores only the nodes it
//! expands, and those the pruner needs, with the exact SQ8 kernel. The graph keeps the codes.
use super::quant::Codes;
use rayon::prelude::*;

pub(super) const PACKED_WORDS: usize = 16;

/// Mean of the dequantized rows. Checks cancellation between row blocks.
pub(super) fn mean(
    codes: &Codes,
    cancelled: &(impl Fn() -> bool + Sync),
) -> crate::Result<Vec<f32>> {
    let dims = codes.dims;
    let n = codes.scales.len();
    let latch = super::Latch::new();
    let sums = codes
        .values
        .par_chunks(dims * 4096)
        .zip(codes.scales.par_chunks(4096))
        .map(|(rows, scales)| {
            let mut sum = vec![0f64; dims];
            if latch.poll(cancelled) {
                return sum;
            }
            for (row, &scale) in rows.chunks_exact(dims).zip(scales) {
                for (s, &x) in sum.iter_mut().zip(row) {
                    *s += f64::from(x) * f64::from(scale);
                }
            }
            sum
        })
        .reduce(
            || vec![0f64; dims],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                a
            },
        );
    latch.check(cancelled)?;
    Ok(sums.iter().map(|s| (s / n as f64) as f32).collect())
}

/// Hamming distance between two equal-length word slices (at most 4,096 bits each).
pub(super) fn hamming(a: &[u64], b: &[u64]) -> u16 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64, and every load stays inside the slices.
        unsafe { hamming_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("popcnt") {
        // SAFETY: the feature was detected on this CPU.
        return unsafe { hamming_popcnt(a, b) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    hamming_generic(a, b)
}
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn hamming_generic(a: &[u64], b: &[u64]) -> u16 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a ^ b).count_ones() as u16)
        .sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn hamming_popcnt(a: &[u64], b: &[u64]) -> u16 {
    hamming_generic(a, b)
}
#[cfg(target_arch = "aarch64")]
unsafe fn hamming_neon(a: &[u64], b: &[u64]) -> u16 {
    use std::arch::aarch64::*;
    // SAFETY: each 16-byte load is inside both slices; the pairwise add widens bytes to u16 lanes, so
    // no lane overflows for rows of any supported length.
    unsafe {
        let mut sum = vdupq_n_u16(0);
        let mut i = 0;
        while i + 2 <= a.len() {
            let x = veorq_u8(
                vld1q_u8(a.as_ptr().add(i).cast()),
                vld1q_u8(b.as_ptr().add(i).cast()),
            );
            sum = vpadalq_u8(sum, vcntq_u8(x));
            i += 2;
        }
        let mut total = vaddvq_u16(sum);
        if i < a.len() {
            total += (a[i] ^ b[i]).count_ones() as u16;
        }
        total
    }
}

pub(super) struct Bits {
    words: Vec<u64>,
    per: usize,
    /// The mean the rows were centered on, when queries are centered on it too (a Euclidean graph:
    /// the distance to a query depends on where the query lies against the mean, where a cosine
    /// query's direction does not).
    center: Vec<f32>,
}
impl Bits {
    /// Sign codes for every row of `codes`, centered on the mean of the dequantized rows.
    /// Checks cancellation between row blocks; a cancelled build returns an error.
    pub(super) fn new(
        codes: &Codes,
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> crate::Result<Self> {
        let mean = mean(codes, cancelled)?;
        Self::with_mean(codes, &mean, cancelled)
    }
    /// Sign codes of `codes` centered on a given `mean` (a delta tier's rows centered on the
    /// hub's mean, so one beam compares codes across tiers).
    pub(super) fn with_mean(
        codes: &Codes,
        mean: &[f32],
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> crate::Result<Self> {
        let dims = codes.dims;
        let per = dims.div_ceil(64);
        let n = codes.scales.len();
        let latch = super::Latch::new();
        let mut words = vec![0u64; n * per];
        super::quant::advise_huge(words.as_ptr(), words.len());
        words
            .par_chunks_mut(per)
            .zip(codes.values.par_chunks(dims))
            .zip(codes.scales.par_iter())
            .for_each(|((out, row), &scale)| {
                if latch.poll(cancelled) {
                    return;
                }
                for (i, (&x, &m)) in row.iter().zip(mean).enumerate() {
                    if f32::from(x) * scale > m {
                        out[i / 64] |= 1 << (i % 64);
                    }
                }
            });
        latch.check(cancelled)?;
        let center = if codes.euclidean() {
            mean.to_vec()
        } else {
            Vec::new()
        };
        Ok(Self { words, per, center })
    }
    /// Sign bits of a rotated query, in the layout of a row. The rows were centered on their
    /// mean, and a query's dot product with the mean is the same for every row, so the query is
    /// not centered.
    pub(super) fn query(&self, rotated: &[f64]) -> Vec<u64> {
        let mut out = vec![0u64; self.per];
        for (i, x) in rotated.iter().enumerate().take(self.per * 64) {
            let x = *x - self.center.get(i).map_or(0., |m| f64::from(*m));
            if x > 0. {
                out[i / 64] |= 1 << (i % 64);
            }
        }
        out
    }
    /// An empty set of rows of the same width as `self`'s.
    pub(super) fn empty_like(&self) -> Self {
        Self {
            words: Vec::new(),
            per: self.per,
            center: self.center.clone(),
        }
    }
    /// Add the rows of `other` after this one's.
    pub(super) fn append(&mut self, other: &Self) {
        self.words.extend_from_slice(&other.words);
    }
    /// Bytes retained.
    pub(super) fn bytes(&self) -> usize {
        self.words.capacity() * 8
    }
    #[cfg(test)]
    pub(super) fn from_words(words: Vec<u64>, per: usize) -> Self {
        Self {
            words,
            per,
            center: Vec::new(),
        }
    }
    pub(super) fn row(&self, id: u32) -> &[u64] {
        let start = id as usize * self.per;
        &self.words[start..start + self.per]
    }
    pub(super) fn distance(&self, a: &[u64], id: u32) -> f32 {
        f32::from(hamming(a, self.row(id)))
    }
    /// Copy the codes of a repeated filter into contiguous storage, in the given node order.
    pub(super) fn gather(&self, nodes: &[u32]) -> Self {
        let mut words = Vec::with_capacity(nodes.len() * self.per);
        for &node in nodes {
            words.extend_from_slice(self.row(node));
        }
        Self {
            words,
            per: self.per,
            center: self.center.clone(),
        }
    }
    pub(super) fn packed_distances(
        &self,
        signs: &[u64],
        start: usize,
        count: usize,
        mut emit: impl FnMut(u16),
    ) {
        let end = start + count;
        #[cfg(target_arch = "aarch64")]
        let start = if self.per == PACKED_WORDS
            && let Ok(query) = <&[u64; PACKED_WORDS]>::try_from(signs)
        {
            let (rows, _) = self.words.as_chunks::<PACKED_WORDS>();
            let (batches, tail) = rows[start..end].as_chunks::<4>();
            for rows in batches {
                for distance in hamming_four(query, rows) {
                    emit(distance);
                }
            }
            end - tail.len()
        } else {
            start
        };
        for i in start..end {
            emit(self.hamming(signs, i as u32));
        }
    }
    /// Hamming distance between a query's signs and a row.
    pub(super) fn hamming(&self, query: &[u64], id: u32) -> u16 {
        hamming(query, self.row(id))
    }
    pub(super) fn prefetch(&self, id: u32) {
        let row = self.row(id);
        super::quant::prefetch_lines(row.as_ptr().cast(), row.len() * 8);
    }
}

/// Four full 1,024-bit distances sharing the query loads and pairwise reductions.
#[cfg(target_arch = "aarch64")]
#[inline]
fn hamming_four(query: &[u64; PACKED_WORDS], rows: &[[u64; PACKED_WORDS]; 4]) -> [u16; 4] {
    use std::arch::aarch64::*;

    // SAFETY: NEON is baseline on aarch64. Each 16-byte load stays inside its code.
    unsafe {
        let mut sums = [vdupq_n_u8(0); 4];
        for i in (0..PACKED_WORDS).step_by(2) {
            let q = vld1q_u8(query.as_ptr().add(i).cast());
            for (sum, row) in sums.iter_mut().zip(rows) {
                let r = vld1q_u8(row.as_ptr().add(i).cast());
                *sum = vaddq_u8(*sum, vcntq_u8(veorq_u8(q, r)));
            }
        }
        // Eight byte popcounts add to at most 64. The first pairwise add fits in a byte,
        // and the remaining pairwise adds use u16 lanes.
        let first = vpaddlq_u8(vpaddq_u8(sums[0], sums[1]));
        let last = vpaddlq_u8(vpaddq_u8(sums[2], sums[3]));
        let pairs = vpaddq_u16(first, last);
        let totals = vpadd_u16(vget_low_u16(pairs), vget_high_u16(pairs));
        let mut out = [0; 4];
        vst1_u16(out.as_mut_ptr(), totals);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hamming_kernels_match_the_scalar_count_for_every_length() {
        let mut seed = 7u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for len in 0..=64 {
            let a = (0..len).map(|_| next()).collect::<Vec<_>>();
            let b = (0..len).map(|_| next()).collect::<Vec<_>>();
            assert_eq!(hamming(&a, &b), hamming_generic(&a, &b), "len {len}");
        }
        assert_eq!(hamming(&[u64::MAX; 64], &[0; 64]), 4096);
    }
    #[test]
    fn packed_distances_keep_order_across_batches_and_tails() {
        let words = (0..10)
            .flat_map(|row| {
                (0..PACKED_WORDS).map(move |word| match row {
                    0 => u64::MAX,
                    1 => 0,
                    _ => (1u64 << row) | (1u64 << (word + 17)),
                })
            })
            .collect();
        let bits = Bits::from_words(words, PACKED_WORDS);
        let nodes = [3, 4, 1, 7, 0, 6, 5, 2, 8, 9];
        let packed = bits.gather(&nodes);
        let query = [u64::MAX; PACKED_WORDS];
        for (start, end) in [(0, 10), (1, 9), (3, 9), (4, 4)] {
            let mut actual = Vec::new();
            packed.packed_distances(&query, start, end - start, |d| actual.push(d));
            let expected: Vec<_> = nodes[start..end]
                .iter()
                .map(|&node| hamming_generic(&query, bits.row(node)))
                .collect();
            assert_eq!(actual, expected);
        }
    }
    /// Round F5b measurement, not a check: `cargo test --release -p bf-vector gather_cost -- --ignored --nocapture`.
    /// Times the second-sighting gather of half of a 5M-row graph's 128-byte codes (2.5M allowed
    /// rows, 320 MB) against one screening pass over the same rows.
    #[test]
    #[ignore]
    fn gather_cost_at_2_5m_allowed_rows() {
        use std::time::Instant;
        let rows = 5_000_000usize;
        let mut seed = 5u64;
        let words = (0..rows * PACKED_WORDS)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            })
            .collect::<Vec<_>>();
        let bits = Bits::from_words(words, PACKED_WORDS);
        // A random half, in node order: the sorted list the build gathers.
        let nodes = (0..rows as u32)
            .filter(|n| (n.wrapping_mul(2654435761) >> 7) & 1 == 0)
            .collect::<Vec<_>>();
        let query = [0x5555_5555_5555_5555u64; PACKED_WORDS];
        let started = Instant::now();
        let packed = bits.gather(&nodes);
        let gather = started.elapsed();
        let (mut sum, mut list) = (0u64, std::time::Duration::ZERO);
        let started = Instant::now();
        for &node in &nodes {
            sum += u64::from(bits.hamming(&query, node));
        }
        list += started.elapsed();
        let started = Instant::now();
        packed.packed_distances(&query, 0, nodes.len(), |d| sum += u64::from(d));
        let scan = started.elapsed();
        println!(
            "allowed {} gather {gather:?} node-list screen {list:?} packed screen {scan:?} ({sum})",
            nodes.len()
        );
    }
    #[test]
    fn hamming_distance_tracks_cosine_on_centered_codes() {
        let dims = 256;
        let n = 64;
        let mut seed = 99u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 2001) as f32 / 1000. - 1.
        };
        // Row 0 is the anchor, row 1 a small perturbation of it, and the rest are independent.
        let anchor = (0..dims).map(|_| next() + 0.5).collect::<Vec<_>>();
        let mut rows = vec![anchor.clone()];
        rows.push(anchor.iter().map(|x| x + next() * 0.2).collect());
        for _ in 2..n {
            rows.push((0..dims).map(|_| next() + 0.5).collect());
        }
        let mut codes = Codes {
            dims,
            values: Vec::new(),
            scales: Vec::new(),
            energy: Vec::new(),
            center: Vec::new(),
            rotation_seed: super::super::quant::ROTATION_SEED,
            dot: super::super::quant::dot_kernel(),
        };
        for row in &rows {
            let (code, scale) =
                super::super::quant::encode(&row.iter().map(|x| f64::from(*x)).collect::<Vec<_>>());
            codes.values.extend(code);
            codes.scales.push(scale);
        }
        let bits = Bits::new(&codes, &|| false).unwrap();
        let near = bits.distance(bits.row(0), 1);
        assert!(bits.distance(bits.row(0), 0) == 0.);
        for id in 2..n as u32 {
            assert!(near < bits.distance(bits.row(0), id), "row {id}");
        }
        assert!(Bits::new(&codes, &|| true).is_err());
    }
}
