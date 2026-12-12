//! Round GM1: `HotGraph::reservation` must match the real construction peak. A counting global
//! allocator records the peak of live heap bytes while a graph is built, and the reservation's
//! per-row cost (its slope in the row count, margin removed) must sit within 3% of it.
use bf_vector::warm_graph::{HotGraph, HotGraphBuilder};
use half::f16;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
fn grow(bytes: usize) {
    let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(live, Ordering::Relaxed);
}
// SAFETY: every call forwards to the system allocator unchanged; only counters are updated.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        grow(l.size());
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        grow(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        if new >= l.size() {
            grow(new - l.size());
        } else {
            LIVE.fetch_sub(l.size() - new, Ordering::Relaxed);
        }
        unsafe { System.realloc(p, l, new) }
    }
}
#[global_allocator]
static ALLOC: Counting = Counting;
/// The allocator's counters are global: the tests of this file take turns.
static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn reservation_slope_matches_the_measured_construction_peak() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (dims, n) = (256usize, 30_000usize);
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let mut builder = HotGraphBuilder::new(dims, n).unwrap();
    let mut state = 12345u64;
    for start in (0..n).step_by(1000) {
        let rows = (start..start + 1000).map(|r| r as u32).collect::<Vec<_>>();
        let packed = (0..1000 * dims)
            .flat_map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                f16::from_f32((state % 2001) as f32 / 1000. - 1.).to_le_bytes()
            })
            .collect::<Vec<_>>();
        builder.append(&rows, &packed, &|| false).unwrap();
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let graph = pool.install(|| builder.finish(&|| false)).unwrap();
    let measured = PEAK.load(Ordering::Relaxed) - base;
    // The slope of the reservation, with its 1/16 margin removed, is the modeled bytes per row.
    let (r1, r2) = (
        HotGraph::reservation(n, dims, 1, 2).unwrap(),
        HotGraph::reservation(2 * n, dims, 1, 2).unwrap(),
    );
    let modeled_per_row = (r2 - r1) as f64 / n as f64 * 16. / 17.;
    let measured_per_row = measured as f64 / n as f64;
    eprintln!("per row: modeled {modeled_per_row:.1}, measured {measured_per_row:.1}");
    assert!(
        measured_per_row <= modeled_per_row * 1.01,
        "model undercounts the peak"
    );
    assert!(
        measured_per_row >= modeled_per_row * 0.97,
        "model overcounts the peak"
    );
    assert!(measured < HotGraph::reservation(n, dims, 2, 2).unwrap() as usize);
    // The retained graph is what the shrunken reservation must still cover.
    assert!((graph.resident_bytes() as usize) < measured);
}

#[test]
fn stitch_reservation_covers_the_measured_build_peak_and_retained_bytes() {
    use bf_vector::warm_graph::Stitch;
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let dims = 256usize;
    let build = |n: usize, seed: u64| {
        let mut builder = HotGraphBuilder::new(dims, n).unwrap();
        let mut state = seed;
        for start in (0..n).step_by(1000) {
            let count = 1000.min(n - start);
            let rows = (start..start + count).map(|r| r as u32).collect::<Vec<_>>();
            let packed = (0..count * dims)
                .flat_map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    f16::from_f32((state % 2001) as f32 / 1000. - 1.).to_le_bytes()
                })
                .collect::<Vec<_>>();
            builder.append(&rows, &packed, &|| false).unwrap();
        }
        builder.finish(&|| false).unwrap()
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let (hub, delta) = (build(20_000, 99), build(2_000, 7));
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let (stitch, _) = pool
        .install(|| Stitch::new(&[&hub, &delta], &|| false))
        .unwrap();
    let peak = PEAK.load(Ordering::Relaxed) - base;
    let retained = LIVE.load(Ordering::Relaxed) - base;
    let (kept, ceiling) = Stitch::reservation(hub.len(), delta.len(), dims, false, 0, 2);
    eprintln!(
        "stitch: retained {retained} (resident {}), peak {peak}, reserved {kept} / {ceiling}",
        stitch.resident_bytes()
    );
    assert!(
        retained as u64 <= stitch.resident_bytes() + 4096 * 4,
        "resident_bytes undercounts what the stitch holds"
    );
    assert!(
        retained as u64 <= kept && peak as u64 <= ceiling,
        "the reservation undercounts the stitch"
    );
    // The model's fixed 1 MiB of slack aside, it sits close to what was measured.
    let modeled = ceiling as f64 - (1 << 20) as f64 * 17. / 16.;
    assert!(
        peak as f64 >= modeled * 0.8,
        "the reservation ({modeled}) is far above the measured peak ({peak})"
    );
}

/// A Euclidean stitch re-codes the delta's rows in the hub's frame: its retained bytes and build
/// peak are measured against the reservation too (the delta's center differs, and its rows stay
/// within the coarsening limit, so they are kept in the hub's frame).
#[test]
fn euclidean_stitch_reservation_covers_the_measured_build_peak_and_retained_bytes() {
    use bf_vector::warm_graph::Stitch;
    use bf_vector::{Metric, VectorType};
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let dims = 256usize;
    let build = |n: usize, seed: u64, shift: f32| {
        let mut builder =
            HotGraphBuilder::for_source(dims, n, Metric::EuclideanSquared, VectorType::F32)
                .unwrap();
        let mut state = seed;
        for start in (0..n).step_by(1000) {
            let count = 1000.min(n - start);
            let rows = (start..start + count).map(|r| r as u32).collect::<Vec<_>>();
            let packed = (0..count * dims)
                .flat_map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state % 2001) as f32 / 1000. - 1. + shift).to_le_bytes()
                })
                .collect::<Vec<_>>();
            builder.append(&rows, &packed, &|| false).unwrap();
        }
        builder.finish(&|| false).unwrap()
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let (hub, delta) = (build(20_000, 99, 0.), build(2_000, 7, 0.25));
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let (stitch, stats) = pool
        .install(|| Stitch::new(&[&hub, &delta], &|| false))
        .unwrap();
    let peak = PEAK.load(Ordering::Relaxed) - base;
    let retained = LIVE.load(Ordering::Relaxed) - base;
    assert_eq!(
        stats.own_frame_deltas, 0,
        "the delta is meant to share the frame"
    );
    let (kept, ceiling) = Stitch::reservation(hub.len(), delta.len(), dims, true, 0, 2);
    eprintln!(
        "euclidean stitch: retained {retained} (resident {}), peak {peak}, reserved {kept} / {ceiling}",
        stitch.resident_bytes()
    );
    assert!(
        retained as u64 <= stitch.resident_bytes() + 4096 * 4,
        "resident_bytes undercounts what the stitch holds"
    );
    assert!(
        retained as u64 <= kept && peak as u64 <= ceiling,
        "the reservation undercounts the stitch"
    );
    let modeled = ceiling as f64 - (1 << 20) as f64 * 17. / 16.;
    assert!(
        peak as f64 >= modeled * 0.8,
        "the reservation ({modeled}) is far above the measured peak ({peak})"
    );
}
