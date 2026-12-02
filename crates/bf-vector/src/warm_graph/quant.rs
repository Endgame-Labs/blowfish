//! Symmetric eight-bit scalar codes after the production signed Hadamard rotation.
use super::rabitq::RaBitQ;
use numkong::Dot;
pub struct Codes {
    pub dims: usize,
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
    pub dot: fn(&[i8], &[i8]) -> i32,
}
/// The exact integer dot product of two equal-length `i8` slices of at most 4,096 elements (so no
/// partial sum overflows `i32`), with the fastest kernel this CPU has (`SDOT` on aarch64; AVX-512
/// VNNI or AVX2 on x86-64).
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    type Kernel = fn(&[i8], &[i8]) -> i32;
    static KERNEL: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
    (KERNEL.get_or_init(dot_kernel))(a, b)
}
pub(super) fn dot_kernel() -> fn(&[i8], &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        return |a, b| {
            // SAFETY: selected once after runtime detection; graph rows have equal lengths.
            unsafe { dot_neon(a, b) }
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            return |a, b| {
                // SAFETY: selected once after runtime detection; the slices have equal lengths.
                unsafe { dot_vnni(a, b) }
            };
        }
    }
    dot_portable
}
fn dot_portable(a: &[i8], b: &[i8]) -> i32 {
    // NumKong returns garbage for empty input.
    if a.is_empty() {
        return 0;
    }
    i8::dot(a, b).unwrap()
}
/// AVX-512 VNNI: `VPDPBUSD` multiplies unsigned × signed bytes, so `a` is biased by +128 (an xor
/// with 0x80) and the bias is removed with 128 × sum(b), which a second `VPDPBUSD` against a
/// vector of ones accumulates. Exact for every `i8`. A masked load handles the tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_vnni(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.len() <= 4096);
    // SAFETY: full loads stay inside matching slices, the tail load is masked to the remainder,
    // and the caller detected the features.
    unsafe {
        let bias = _mm512_set1_epi8(i8::MIN);
        let ones = _mm512_set1_epi8(1);
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut dots = [_mm512_setzero_si512(); 2];
        let mut sums = _mm512_setzero_si512();
        let mut i = 0;
        while i + 128 <= a.len() {
            for (lane, dot) in dots.iter_mut().enumerate() {
                let x = _mm512_xor_si512(_mm512_loadu_si512(pa.add(i + lane * 64).cast()), bias);
                let y = _mm512_loadu_si512(pb.add(i + lane * 64).cast());
                *dot = _mm512_dpbusd_epi32(*dot, x, y);
                sums = _mm512_dpbusd_epi32(sums, ones, y);
            }
            i += 128;
        }
        while i < a.len() {
            let n = (a.len() - i).min(64);
            let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            let x = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mask, pa.add(i).cast()), bias);
            let y = _mm512_maskz_loadu_epi8(mask, pb.add(i).cast());
            // Masked-out bytes are 0 in `y`, so they add nothing to either sum.
            dots[0] = _mm512_dpbusd_epi32(dots[0], x, y);
            sums = _mm512_dpbusd_epi32(sums, ones, y);
            i += n;
        }
        let dot = _mm512_reduce_add_epi32(_mm512_add_epi32(dots[0], dots[1]));
        dot - 128 * _mm512_reduce_add_epi32(sums)
    }
}
// Graph codes have at most 4,096 coordinates, so every partial and final integer sum fits
// i32, even for -128. Independent accumulators preserve the exact sum while breaking the
// single-accumulator dependency chain in NumKong's current neonsdot kernel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_neon(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.len() <= 4096);
    // SAFETY: each load stays inside matching slices, and the caller detected dotprod.
    unsafe {
        let mut sums = [vdupq_n_s32(0); 4];
        let mut i = 0;
        while i + 64 <= a.len() {
            for (lane, sum) in sums.iter_mut().enumerate() {
                let offset = i + lane * 16;
                *sum = vdotq_s32(
                    *sum,
                    vld1q_s8(a.as_ptr().add(offset)),
                    vld1q_s8(b.as_ptr().add(offset)),
                );
            }
            i += 64;
        }
        while i + 16 <= a.len() {
            sums[0] = vdotq_s32(
                sums[0],
                vld1q_s8(a.as_ptr().add(i)),
                vld1q_s8(b.as_ptr().add(i)),
            );
            i += 16;
        }
        let mut sum = vaddvq_s32(vaddq_s32(
            vaddq_s32(sums[0], sums[1]),
            vaddq_s32(sums[2], sums[3]),
        ));
        for (&a, &b) in a[i..].iter().zip(&b[i..]) {
            sum += i32::from(a) * i32::from(b);
        }
        sum
    }
}
pub(super) fn encode(row: &[f64]) -> (Vec<i8>, f32) {
    let scale = row.iter().map(|x| x.abs()).fold(0f64, f64::max) / 127.;
    let scale = scale.max(f64::MIN_POSITIVE);
    (
        row.iter()
            .map(|x| (x / scale).round().clamp(-127., 127.) as i8)
            .collect(),
        scale as f32,
    )
}
/// A nonfaulting L1 hint for the cache line holding `address`. It never dereferences a value.
pub(super) fn prefetch_line(address: *const u8) {
    // SAFETY: the instruction is a hint, so every address is acceptable.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        std::arch::asm!("prfm pldl1keep, [{address}]", address = in(reg) address, options(readonly, nostack, preserves_flags));
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_prefetch(address.cast(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}
/// Hint every cache line of the `len` bytes at `start`; Apple silicon's lines are 128 bytes.
pub(super) fn prefetch_lines(start: *const u8, len: usize) {
    let line = if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        128
    } else {
        64
    };
    let mut offset = 0;
    while offset < len {
        prefetch_line(start.wrapping_add(offset));
        offset += line;
    }
}
impl Codes {
    pub fn prefetch(&self, id: u32) {
        let start = id as usize * self.dims;
        prefetch_lines(
            self.values[start..start + self.dims].as_ptr().cast(),
            self.dims,
        );
    }
    pub fn between(&self, a: u32, b: u32) -> f32 {
        let a = a as usize;
        let b = b as usize;
        (1. - (self.dot)(
            &self.values[a * self.dims..(a + 1) * self.dims],
            &self.values[b * self.dims..(b + 1) * self.dims],
        ) as f32
            * self.scales[a]
            * self.scales[b])
            .max(0.)
    }
    pub fn prepare(&self, q: &[f32]) -> (Vec<i8>, f32) {
        encode(&RaBitQ::new(q.len(), 42).unwrap().rotate(q))
    }
    pub fn score(&self, q: &[i8], scale: f32, id: u32) -> f32 {
        let start = id as usize * self.dims;
        1. - (self.dot)(q, &self.values[start..start + self.dims]) as f32
            * scale
            * self.scales[id as usize]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotated_codes_preserve_dot() {
        let dims = 64;
        let q: Vec<_> = (0..dims).map(|i| (i as f32 * 1.7).sin()).collect();
        let q = super::super::vectors::normalized(&q);
        let r: Vec<_> = (0..dims).map(|i| (i as f32 * 1.3).cos()).collect();
        let r = super::super::vectors::normalized(&r);
        let rq = RaBitQ::new(dims, 42).unwrap();
        let (values, s) = encode(&rq.rotate(&r));
        let c = Codes {
            dims,
            values,
            scales: vec![s],
            dot: dot_kernel(),
        };
        let (code, s) = c.prepare(&q);
        let exact = 1. - q.iter().zip(r).map(|(a, b)| a * b).sum::<f32>();
        assert!((c.score(&code, s, 0) - exact).abs() < 0.003);
    }
    #[test]
    fn graph_dot_preserves_integer_sums_for_all_tails_and_extremes() {
        let dot = dot_kernel();
        let a = (0..4096).map(|i| (i * 37) as i8).collect::<Vec<_>>();
        let b = (0..4096).map(|i| (i * 71 + 19) as i8).collect::<Vec<_>>();
        for dims in 1..=4096 {
            let expected: i32 = a[..dims]
                .iter()
                .zip(&b[..dims])
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum();
            assert_eq!(dot(&a[..dims], &b[..dims]), expected, "dims={dims}");
            assert_eq!(
                dot(&a[..dims], &b[..dims]),
                i8::dot(&a[..dims], &b[..dims]).unwrap()
            );
        }
        for value in [i8::MIN, -127, 0, 127] {
            let a = vec![value; 4096];
            assert_eq!(dot(&a, &a), i32::from(value).pow(2) * 4096);
        }
    }
    type Named = (&'static str, fn(&[i8], &[i8]) -> i32);
    /// Every kernel this CPU can run, by name, so each one is checked, not just the dispatched one.
    #[allow(unused_mut)] // nothing is pushed on aarch64
    fn kernels() -> Vec<Named> {
        let mut all: Vec<Named> = vec![("portable", dot_portable), ("dispatched", dot_kernel())];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vnni")
            {
                // SAFETY: the features were detected.
                all.push(("vnni", |a, b| unsafe { dot_vnni(a, b) }));
            }
        }
        all
    }
    fn scalar(a: &[i8], b: &[i8]) -> i32 {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| i32::from(a) * i32::from(b))
            .sum()
    }
    #[test]
    fn every_kernel_is_exact_for_small_widths_and_extremes() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (name, dot) in kernels() {
            for width in 1..=130 {
                for pattern in 0..6 {
                    let make = |next: &mut dyn FnMut() -> u64| -> Vec<i8> {
                        (0..width)
                            .map(|_| match pattern {
                                0 => i8::MIN,
                                1 => i8::MAX,
                                2 => [i8::MIN, i8::MAX][(next() & 1) as usize],
                                3 => (next() % 3) as i8 - 1,
                                _ => next() as i8,
                            })
                            .collect()
                    };
                    let a = make(&mut next);
                    let b = if pattern == 5 {
                        a.clone()
                    } else {
                        make(&mut next)
                    };
                    assert_eq!(
                        dot(&a, &b),
                        scalar(&a, &b),
                        "{name} width={width} pattern={pattern}"
                    );
                }
            }
            let a = vec![i8::MIN; 4096];
            assert_eq!(dot(&a, &a), 16384 * 4096, "{name}");
            let b = vec![i8::MAX; 4096];
            assert_eq!(dot(&a, &b), -128 * 127 * 4096, "{name}");
            assert_eq!(dot(&[], &[]), 0, "{name}");
        }
    }
    #[test]
    fn every_kernel_matches_on_random_rows_at_production_widths() {
        let mut state = 12345u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i8
        };
        for dims in [64, 384, 768, 1024, 1536, 4096] {
            let a: Vec<i8> = (0..dims).map(|_| next()).collect();
            let b: Vec<i8> = (0..dims).map(|_| next()).collect();
            for (name, dot) in kernels() {
                assert_eq!(dot(&a, &b), scalar(&a, &b), "{name} dims={dims}");
            }
        }
    }
    /// `cargo test -p bf-vector --release dot_microbench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dot_microbench() {
        for dims in [768usize, 1024] {
            for rows in [512usize, 65536] {
                let data: Vec<i8> = (0..rows * dims)
                    .map(|i| (i.wrapping_mul(2654435761) >> 7) as i8)
                    .collect();
                let q = &data[..dims];
                for (name, dot) in kernels() {
                    let mut best = f64::MAX;
                    let mut check = 0i64;
                    for _ in 0..20 {
                        let t = std::time::Instant::now();
                        for row in data.chunks_exact(dims) {
                            check += i64::from(std::hint::black_box(dot)(q, row));
                        }
                        best = best.min(t.elapsed().as_secs_f64() / rows as f64 * 1e9);
                    }
                    println!(
                        "dot dims={dims} rows={rows} {name:<10} {best:7.1} ns/row (check {check})"
                    );
                }
            }
        }
    }
}
