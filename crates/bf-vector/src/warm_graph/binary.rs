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
    #[cfg(not(target_arch = "aarch64"))]
    (hamming_kernel())(a, b)
}
#[cfg(not(target_arch = "aarch64"))]
type Kernel = fn(&[u64], &[u64]) -> u16;
/// The x86-64 kernel, chosen once: AVX-512 VPOPCNTDQ, else `popcnt`, else the portable loop.
#[cfg(not(target_arch = "aarch64"))]
pub(super) fn hamming_kernel() -> Kernel {
    static KERNEL: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
    *KERNEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vpopcntdq")
            {
                // SAFETY (inside the closure): selected once after runtime detection.
                return |a, b| unsafe { hamming_vpopcnt(a, b) };
            }
            if std::is_x86_feature_detected!("popcnt") {
                return |a, b| unsafe { hamming_popcnt(a, b) };
            }
        }
        hamming_generic
    })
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
/// AVX-512 VPOPCNTDQ: xor and popcount eight words per instruction; a masked load handles the tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn hamming_vpopcnt(a: &[u64], b: &[u64]) -> u16 {
    use std::arch::x86_64::*;
    debug_assert_eq!(a.len(), b.len());
    // SAFETY: full loads stay inside both slices, the tail load is masked to the remainder, and
    // the caller detected the features. Each 64-bit lane counts at most 4,096 bits, so it never overflows.
    unsafe {
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut sum = _mm512_setzero_si512();
        let mut i = 0;
        while i + 8 <= a.len() {
            let x = _mm512_xor_si512(
                _mm512_loadu_si512(pa.add(i).cast()),
                _mm512_loadu_si512(pb.add(i).cast()),
            );
            sum = _mm512_add_epi64(sum, _mm512_popcnt_epi64(x));
            i += 8;
        }
        if i < a.len() {
            let mask = (1u8 << (a.len() - i)) - 1;
            let x = _mm512_xor_si512(
                _mm512_maskz_loadu_epi64(mask, pa.add(i).cast()),
                _mm512_maskz_loadu_epi64(mask, pb.add(i).cast()),
            );
            sum = _mm512_add_epi64(sum, _mm512_popcnt_epi64(x));
        }
        _mm512_reduce_add_epi64(sum) as u16
    }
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
    /// An empty set of rows of the same width as `self`'s.
    pub(super) fn empty_like(&self) -> Self {
        Self {
            words: Vec::new(),
            per: self.per,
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
    type Named = (&'static str, fn(&[u64], &[u64]) -> u16);
    #[allow(unused_mut)] // nothing is pushed on aarch64
    fn kernels() -> Vec<Named> {
        let mut all: Vec<Named> = vec![("generic", hamming_generic)];
        #[cfg(not(target_arch = "aarch64"))]
        all.push(("dispatched", hamming_kernel()));
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("popcnt") {
                // SAFETY: popcnt was detected.
                all.push(("popcnt", |a, b| unsafe { hamming_popcnt(a, b) }));
            }
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vpopcntdq")
            {
                // SAFETY: the features were detected.
                all.push(("vpopcnt", |a, b| unsafe { hamming_vpopcnt(a, b) }));
            }
        }
        all
    }
    #[test]
    fn every_hamming_kernel_matches_the_scalar_count() {
        let mut seed = 11u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (name, kernel) in kernels() {
            for len in 0..=64 {
                let a = (0..len).map(|_| next()).collect::<Vec<_>>();
                let b = (0..len).map(|_| next()).collect::<Vec<_>>();
                assert_eq!(kernel(&a, &b), hamming_generic(&a, &b), "{name} len {len}");
            }
            assert_eq!(kernel(&[u64::MAX; 64], &[0; 64]), 4096, "{name}");
            assert_eq!(kernel(&[7; 64], &[7; 64]), 0, "{name}");
        }
    }
    /// `cargo test -p bf-vector --release hamming_microbench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn hamming_microbench() {
        for words in [12usize, 16] {
            let rows = 65536;
            let data: Vec<u64> = (0..rows * words)
                .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .collect();
            let q = &data[..words];
            for (name, kernel) in kernels() {
                let mut best = f64::MAX;
                let mut check = 0u64;
                for _ in 0..20 {
                    let t = std::time::Instant::now();
                    for row in data.chunks_exact(words) {
                        check += u64::from(std::hint::black_box(kernel)(q, row));
                    }
                    best = best.min(t.elapsed().as_secs_f64() / rows as f64 * 1e9);
                }
                println!("hamming words={words} {name:<10} {best:7.2} ns/row (check {check})");
            }
        }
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
