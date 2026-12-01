//! One-bit codes: graph construction steers with them, and filtered scans screen with them. Each row keeps the signs of its rotated,
//! mean-centered coordinates. Hamming distance orders neighbors well enough to steer a beam,
//! and it reads 128 bytes per row instead of 1,024; construction scores only the nodes it
//! expands, and those the pruner needs, with the exact SQ8 kernel. The graph keeps the codes.
use super::quant::Codes;
use rayon::prelude::*;

/// Mean of the dequantized rows. Checks cancellation between row blocks.
pub(super) fn mean(
    codes: &Codes,
    cancelled: &(impl Fn() -> bool + Sync),
) -> crate::Result<Vec<f32>> {
    let dims = codes.dims;
    let n = codes.scales.len();
    let sums = codes
        .values
        .par_chunks(dims * 4096)
        .zip(codes.scales.par_chunks(4096))
        .map(|(rows, scales)| {
            let mut sum = vec![0f64; dims];
            if cancelled() {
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
    super::check(cancelled)?;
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
    /// Sign codes of `codes` centered on a given `mean` (Round G49: a delta tier's rows centered
    /// on the base's mean, so one beam can compare codes across both tiers).
    pub(super) fn with_mean(
        codes: &Codes,
        mean: &[f32],
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> crate::Result<Self> {
        let dims = codes.dims;
        let per = dims.div_ceil(64);
        let n = codes.scales.len();
        let mut words = vec![0u64; n * per];
        words
            .par_chunks_mut(per)
            .zip(codes.values.par_chunks(dims))
            .zip(codes.scales.par_iter())
            .for_each(|((out, row), &scale)| {
                if cancelled() {
                    return;
                }
                for (i, (&x, &m)) in row.iter().zip(mean).enumerate() {
                    if f32::from(x) * scale > m {
                        out[i / 64] |= 1 << (i % 64);
                    }
                }
            });
        super::check(cancelled)?;
        Ok(Self { words, per })
    }
    /// Sign bits of a rotated query, in the layout of a row. The rows were centered on their
    /// mean, and a query's dot product with the mean is the same for every row, so the query is
    /// not centered.
    pub(super) fn query(&self, rotated: &[f64]) -> Vec<u64> {
        let mut out = vec![0u64; self.per];
        for (i, x) in rotated.iter().enumerate().take(self.per * 64) {
            if *x > 0. {
                out[i / 64] |= 1 << (i % 64);
            }
        }
        out
    }
    /// The rows of `self` followed by the rows of `other` (Round G49).
    #[cfg(feature = "g49-experiment")]
    pub(super) fn concat(&self, other: &Self) -> Self {
        let mut words = Vec::with_capacity(self.words.len() + other.words.len());
        words.extend_from_slice(&self.words);
        words.extend_from_slice(&other.words);
        Self {
            words,
            per: self.per,
        }
    }
    /// Bytes retained.
    pub(super) fn bytes(&self) -> usize {
        self.words.capacity() * 8
    }
    #[cfg(test)]
    pub(super) fn from_words(words: Vec<u64>, per: usize) -> Self {
        Self { words, per }
    }
    pub(super) fn row(&self, id: u32) -> &[u64] {
        let start = id as usize * self.per;
        &self.words[start..start + self.per]
    }
    pub(super) fn distance(&self, a: &[u64], id: u32) -> f32 {
        f32::from(hamming(a, self.row(id)))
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
