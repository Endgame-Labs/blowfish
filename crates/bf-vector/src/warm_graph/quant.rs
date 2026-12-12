//! Symmetric eight-bit scalar codes after the production signed Hadamard rotation.
use super::rabitq::RaBitQ;
use numkong::Dot;
use rayon::prelude::*;
/// How many times coarser (the median row's SQ8 scale) a tier's codes may become in the hub's
/// frame before the tier is not stitched. Round WG1b, 48-d clustered rows: median ratio 1.1 to 1.3
/// kept recall@10 within 0.025 of the tier's own graph (0.95 against 0.976), 2.0 within 0.06, and
/// 3.5 lost 0.15 (0.83), the same as one graph over the rows, so such a tier keeps its own walk.
pub(super) const MAX_REFRAME_COARSENING: f32 = 2.;
pub struct Codes {
    pub dims: usize,
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
    /// Half the squared norm of each original row, for a Euclidean graph; empty for a cosine one
    /// (whose rows are unit vectors, so the term is a constant). A Euclidean row is quantized at
    /// its own magnitude, and `|a - b|^2 / 2 = energy(a) + energy(b) - a.b`.
    pub energy: Vec<f32>,
    /// The point a Euclidean graph's rows and queries are translated by before they are coded
    /// (distances do not change, but the codes' resolution follows the spread around the point,
    /// not the distance from the origin); empty for a cosine graph.
    pub center: Vec<f32>,
    pub dot: fn(&[i8], &[i8]) -> i32,
}
/// The exact integer dot product of two equal-length `i8` slices of at most 4,096 elements (so no
/// partial sum overflows `i32`), with the fastest kernel this CPU has (`SDOT` where present).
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
    |a, b| i8::dot(a, b).unwrap()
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
/// The exact integer dot products of one row `a` with four rows `b` at once. One load of each 16 bytes
/// of `a` feeds four `SDOT`s, so a pass over a group of rows needs 1.25 loads for each multiply instead
/// of 2: the single-row kernel is bound by its loads, and this one by the multipliers.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot4_neon(a: &[i8], b: [&[i8]; 4]) -> [i32; 4] {
    use std::arch::aarch64::*;
    debug_assert!(b.iter().all(|row| row.len() == a.len()));
    debug_assert!(a.len() <= 4096);
    // SAFETY: each load stays inside `a` and the matching row, and the caller detected dotprod.
    unsafe {
        let mut even = [vdupq_n_s32(0); 4];
        let mut odd = [vdupq_n_s32(0); 4];
        let mut i = 0;
        while i + 32 <= a.len() {
            let (x, y) = (
                vld1q_s8(a.as_ptr().add(i)),
                vld1q_s8(a.as_ptr().add(i + 16)),
            );
            for (row, (e, o)) in b.iter().zip(even.iter_mut().zip(odd.iter_mut())) {
                *e = vdotq_s32(*e, x, vld1q_s8(row.as_ptr().add(i)));
                *o = vdotq_s32(*o, y, vld1q_s8(row.as_ptr().add(i + 16)));
            }
            i += 32;
        }
        let mut out = [0i32; 4];
        for (r, row) in b.iter().enumerate() {
            let mut sum = vaddvq_s32(vaddq_s32(even[r], odd[r]));
            for (&x, &y) in a[i..].iter().zip(&row[i..]) {
                sum += i32::from(x) * i32::from(y);
            }
            out[r] = sum;
        }
        out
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
/// Ask the kernel to back the whole 2 MiB pages of a large, not yet touched allocation with
/// huge pages (`MADV_HUGEPAGE`, which a system set to `madvise` honors only on request). Graph
/// construction and search read rows at random across hundreds of megabytes: with 4 KiB pages
/// nearly every row read also misses the TLB. Call it before the first write. Only a hint: a
/// kernel without huge pages, or another OS, ignores it.
pub(super) fn advise_huge<T>(start: *const T, len: usize) {
    #[cfg(target_os = "linux")]
    {
        const HUGE: usize = 2 << 20;
        let start = start as usize;
        let end = start + len * std::mem::size_of::<T>();
        let first = start.next_multiple_of(HUGE);
        let last = end & !(HUGE - 1);
        if last > first {
            // SAFETY: the range lies inside the caller's allocation, and MADV_HUGEPAGE changes no contents.
            unsafe {
                libc::madvise(
                    first as *mut libc::c_void,
                    last - first,
                    libc::MADV_HUGEPAGE,
                )
            };
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (start, len);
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
    /// `between(a, id)` for every `id` in `ids`, written to `out`: the same values as one call each,
    /// four rows at a time where the CPU has the instructions for it.
    pub fn between_many(&self, a: u32, ids: &[u32], out: &mut [f32]) {
        debug_assert_eq!(ids.len(), out.len());
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut done = 0;
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let row =
                |id: u32| &self.values[id as usize * self.dims..(id as usize + 1) * self.dims];
            let mine = row(a);
            let (groups, _) = ids.as_chunks::<4>();
            let (outs, _) = out.as_chunks_mut::<4>();
            for (ids, out) in groups.iter().zip(outs) {
                // SAFETY: dotprod was detected, and every row has `dims` (at most 4,096) values.
                let dots = unsafe {
                    dot4_neon(mine, [row(ids[0]), row(ids[1]), row(ids[2]), row(ids[3])])
                };
                for ((o, &id), dot) in out.iter_mut().zip(ids.iter()).zip(dots) {
                    *o = self.distance_of(a, id, dot);
                }
            }
            done = groups.len() * 4;
        }
        for (o, &id) in out[done..].iter_mut().zip(&ids[done..]) {
            *o = self.between(a, id);
        }
    }
    /// The distance between rows `a` and `b` from the integer dot product of their codes: half the
    /// squared L2 distance in both metrics (`1 - dot` for unit rows, and the rows' half squared
    /// norms less their dot for a Euclidean graph), so pruning compares one scale.
    fn distance_of(&self, a: u32, b: u32, dot: i32) -> f32 {
        let dot = dot as f32 * self.scales[a as usize] * self.scales[b as usize];
        if self.energy.is_empty() {
            (1. - dot).max(0.)
        } else {
            (self.energy[a as usize] + self.energy[b as usize] - dot).max(0.)
        }
    }
    pub fn between(&self, a: u32, b: u32) -> f32 {
        let (x, y) = (a as usize, b as usize);
        let dot = (self.dot)(
            &self.values[x * self.dims..(x + 1) * self.dims],
            &self.values[y * self.dims..(y + 1) * self.dims],
        );
        self.distance_of(a, b, dot)
    }
    /// Whether this graph ranks by Euclidean distance (and not by cosine).
    pub fn euclidean(&self) -> bool {
        !self.energy.is_empty()
    }
    /// The query as the codes see it: rotated, and unit length for a cosine graph only.
    pub fn rotated_query(&self, q: &[f32]) -> crate::Result<Vec<f64>> {
        let rotation = RaBitQ::new(q.len(), 42)?;
        Ok(if self.euclidean() {
            let moved: Vec<f32> = q.iter().zip(&self.center).map(|(x, c)| x - c).collect();
            rotation.rotate(&moved)
        } else {
            rotation.rotate(&super::vectors::normalized(q))
        })
    }
    /// These rows in the coordinate frame of a graph translated by `hub_center` instead of their
    /// own (Euclidean graphs only): `None` when the frames are the same already (a cosine graph, or
    /// equal centers). A stitched walk scores every tier against one query, so every tier's codes
    /// must be in the hub's frame. Rotation is linear and the same for the same width, so a row's
    /// code in the new frame is the old dequantized row plus the rotated shift of the centers,
    /// coded again at its own scale; the half squared norm follows from the exact old one. Refuses
    /// (`Err`) when the new frame would code the rows much more coarsely than their own did (the
    /// median row's scale grows more than [`MAX_REFRAME_COARSENING`] times: tiers whose data lie far
    /// from the hub's center keep their own walks), or when a squared norm leaves the f32 range.
    pub(super) fn reframed(&self, hub_center: &[f32], dims: usize) -> crate::Result<Option<Codes>> {
        if !self.euclidean() || self.center == hub_center {
            return Ok(None);
        }
        if hub_center.len() != self.center.len() {
            return Err(crate::Error::InvalidInput("graphs do not match".into()));
        }
        let shift: Vec<f32> = self
            .center
            .iter()
            .zip(hub_center)
            .map(|(d, h)| d - h)
            .collect();
        let shift = RaBitQ::new(dims, 42)?.rotate(&shift);
        let shift2: f64 = shift.iter().map(|x| x * x).sum();
        let width = self.dims;
        let moved: Vec<(Vec<i8>, f32, f32, f32)> = self
            .values
            .par_chunks(width)
            .zip(self.scales.par_iter().zip(self.energy.par_iter()))
            .map(|(row, (&scale, &energy))| {
                let (mut dot, mut y) = (0f64, vec![0f64; width]);
                for ((out, &q), &s) in y.iter_mut().zip(row).zip(&shift) {
                    let x = f64::from(q) * f64::from(scale);
                    dot += x * s;
                    *out = x + s;
                }
                let (values, new_scale) = encode(&y);
                let norm2 = 2. * f64::from(energy) + 2. * dot + shift2;
                (values, new_scale, (0.5 * norm2.max(0.)) as f32, scale)
            })
            .collect();
        let mut ratios: Vec<f32> = moved
            .iter()
            .map(|m| m.1 / m.3.max(f32::MIN_POSITIVE))
            .collect();
        let mid = ratios.len() / 2;
        if !ratios.is_empty()
            && (ratios
                .select_nth_unstable_by(mid, f32::total_cmp)
                .1
                .is_nan()
                || ratios[mid] > MAX_REFRAME_COARSENING)
        {
            return Err(crate::Error::InvalidInput(
                "tier lies too far from the hub's center to share its frame".into(),
            ));
        }
        if moved
            .iter()
            .any(|m| !m.2.is_finite() || f64::from(m.2) * 2. > super::builder::EUCLIDEAN_NORM2_MAX)
        {
            return Err(crate::Error::InvalidInput(
                "row too large to share the hub's frame".into(),
            ));
        }
        let mut codes = Codes {
            dims: width,
            values: Vec::with_capacity(moved.len() * width),
            scales: Vec::with_capacity(moved.len()),
            energy: Vec::with_capacity(moved.len()),
            center: hub_center.to_vec(),
            dot: self.dot,
        };
        for (values, scale, energy, _) in moved {
            codes.values.extend(values);
            codes.scales.push(scale);
            codes.energy.push(energy);
        }
        Ok(Some(codes))
    }
    /// A query's codes for the first-pass entry search: a Euclidean query is translated, and a
    /// cosine one is as given (the caller's row is already a unit vector).
    pub fn prepare(&self, q: &[f32]) -> (Vec<i8>, f32) {
        if self.euclidean() {
            encode(&self.rotated_query(q).unwrap())
        } else {
            // A cosine graph's rows and entry point are unit vectors already.
            encode(&RaBitQ::new(q.len(), 42).unwrap().rotate(q))
        }
    }
    /// The score of row `id` against a prepared query, ordered like its distance. A Euclidean score
    /// leaves out the query's own half squared norm, which every row shares.
    pub fn score(&self, q: &[i8], scale: f32, id: u32) -> f32 {
        let start = id as usize * self.dims;
        let dot = (self.dot)(q, &self.values[start..start + self.dims]) as f32
            * scale
            * self.scales[id as usize];
        if self.energy.is_empty() {
            1. - dot
        } else {
            self.energy[id as usize] - dot
        }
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
            energy: Vec::new(),
            center: Vec::new(),
            dot: dot_kernel(),
        };
        let (code, s) = c.prepare(&q);
        let exact = 1. - q.iter().zip(r).map(|(a, b)| a * b).sum::<f32>();
        assert!((c.score(&code, s, 0) - exact).abs() < 0.003);
    }
    /// `between_many` is the same arithmetic as `between` for every group size and tail, including
    /// the extreme code values, so a graph built with it is the graph the single-row kernel builds.
    #[test]
    fn between_many_matches_between_bit_for_bit() {
        for dims in [16, 40, 64, 1024] {
            let rows = 13;
            let mut values = Vec::new();
            for r in 0..rows {
                values.extend((0..dims).map(|i| match r {
                    0 => i8::MIN,
                    1 => 127,
                    _ => ((i * 37 + r * 101) % 255) as i32 as i8,
                }));
            }
            let codes = Codes {
                dims,
                values,
                scales: (0..rows).map(|r| 0.001 + r as f32 * 0.0007).collect(),
                energy: Vec::new(),
                center: Vec::new(),
                dot: dot_kernel(),
            };
            let ids: Vec<u32> = (0..rows as u32).rev().collect();
            for count in 0..=ids.len() {
                let mut out = vec![0.; count];
                codes.between_many(3, &ids[..count], &mut out);
                for (&id, &got) in ids[..count].iter().zip(&out) {
                    assert_eq!(got.to_bits(), codes.between(3, id).to_bits(), "dims={dims}");
                }
            }
        }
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
}
