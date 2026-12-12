//! Round WG1: the graph serves every dense metric and stored type. Each case is checked against
//! brute force over the stored values, the way the engine's exact rerank would measure them.
use super::*;
use crate::{Metric, VectorType};
use half::f16;

fn pack(rows: &[Vec<f32>], vector_type: VectorType) -> Vec<u8> {
    rows.iter()
        .flatten()
        .flat_map(|x| match vector_type {
            VectorType::F32 => x.to_le_bytes().to_vec(),
            VectorType::F16 => f16::from_f32(*x).to_le_bytes().to_vec(),
            VectorType::I8 => vec![*x as i8 as u8],
        })
        .collect()
}
/// The values as stored (an f16 row loses bits when written).
fn stored(rows: &[Vec<f32>], vector_type: VectorType) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|r| {
            r.iter()
                .map(|x| match vector_type {
                    VectorType::F16 => f16::from_f32(*x).to_f32(),
                    _ => *x,
                })
                .collect()
        })
        .collect()
}
fn build(rows: &[Vec<f32>], metric: Metric, vector_type: VectorType) -> HotGraph {
    let mut builder =
        HotGraphBuilder::for_source(rows[0].len(), rows.len(), metric, vector_type).unwrap();
    let ids = (0..rows.len() as u32)
        .map(|i| i * 2 + 1)
        .collect::<Vec<_>>();
    builder
        .append(&ids, &pack(rows, vector_type), &|| false)
        .unwrap();
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| builder.finish(&|| false))
        .unwrap()
}
/// Clustered rows around a large common offset (like SIFT: every coordinate positive).
fn dataset(n: usize, dims: usize, offset: f32) -> Vec<Vec<f32>> {
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
    };
    let centers: Vec<Vec<f32>> = (0..24)
        .map(|_| (0..dims).map(|_| next() * 40.).collect())
        .collect();
    (0..n)
        .map(|i| {
            centers[i % centers.len()]
                .iter()
                .map(|c| offset + c + next() * 12.)
                .collect()
        })
        .collect()
}
fn exact_top(
    metric: Metric,
    rows: &[Vec<f32>],
    ids: impl Fn(usize) -> u32,
    allowed: Option<&RoaringBitmap>,
    query: &[f32],
    k: usize,
) -> Vec<u32> {
    let mut all: Vec<(f32, u32)> = rows
        .iter()
        .enumerate()
        .filter(|(i, _)| allowed.is_none_or(|a| a.contains(ids(*i))))
        .map(|(i, r)| (metric.distance(query, r).unwrap(), ids(i)))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all.into_iter().take(k).map(|(_, id)| id).collect()
}
fn recall(
    graph: &HotGraph,
    metric: Metric,
    vector_type: VectorType,
    rows: &[Vec<f32>],
    queries: &[Vec<f32>],
) -> (f64, f64) {
    let kept = stored(rows, vector_type);
    let ids = |i: usize| i as u32 * 2 + 1;
    let half: RoaringBitmap = (0..rows.len()).map(ids).filter(|id| id % 4 == 1).collect();
    let mut scratch = graph.scratch();
    let (mut walk, mut scan, mut total) = (0, 0, 0);
    for q in queries {
        let truth = exact_top(metric, &kept, ids, None, q, 10);
        let (hits, _) = graph.candidates(q, 200, 40, None, &mut scratch).unwrap();
        walk += hits.iter().filter(|h| truth.contains(h)).count().min(10);
        let truth = exact_top(metric, &kept, ids, Some(&half), q, 10);
        let (hits, _) = graph.scan(q, 40, 1000, &half, false).unwrap();
        scan += hits
            .iter()
            .filter(|(h, _)| truth.contains(h))
            .count()
            .min(10);
        total += 10;
    }
    (walk as f64 / total as f64, scan as f64 / total as f64)
}

#[test]
fn every_metric_and_type_matches_brute_force() {
    let (n, dims) = (3000, 48);
    for (metric, vector_type, offset) in [
        (Metric::CosineDistance, VectorType::F16, 0.),
        (Metric::CosineDistance, VectorType::F32, 0.),
        (Metric::EuclideanSquared, VectorType::F16, 60.),
        (Metric::EuclideanSquared, VectorType::F32, 60.),
        (Metric::EuclideanSquared, VectorType::F32, 0.),
    ] {
        let rows = dataset(n, dims, offset);
        let queries = dataset(60, dims, offset)
            .into_iter()
            .map(|mut q| {
                q[0] += 1.5;
                q
            })
            .collect::<Vec<_>>();
        let graph = build(&rows, metric, vector_type);
        assert_eq!(graph.euclidean(), metric == Metric::EuclideanSquared);
        let (walk, scan) = recall(&graph, metric, vector_type, &rows, &queries);
        println!("{metric:?} {vector_type:?}: walk {walk:.4}, filtered scan {scan:.4}");
        assert!(
            walk >= 0.97,
            "{metric:?} {vector_type:?} walk recall {walk}"
        );
        assert!(
            scan >= 0.97,
            "{metric:?} {vector_type:?} scan recall {scan}"
        );
    }
}

#[test]
fn a_euclidean_graph_finds_a_stored_row_exactly_even_far_from_the_origin() {
    let rows = dataset(1500, 32, 5000.);
    let graph = build(&rows, Metric::EuclideanSquared, VectorType::F32);
    let mut scratch = graph.scratch();
    for probe in [0usize, 77, 1499] {
        let (hits, _) = graph
            .candidates(&rows[probe], 100, 10, None, &mut scratch)
            .unwrap();
        assert_eq!(hits[0], probe as u32 * 2 + 1);
    }
}

#[test]
fn euclidean_zero_rows_and_queries_are_served_and_cosine_zero_rows_decline() {
    let mut rows = dataset(400, 16, 10.);
    rows[3] = vec![0.; 16];
    rows[200] = vec![0.; 16];
    let graph = build(&rows, Metric::EuclideanSquared, VectorType::F32);
    let mut scratch = graph.scratch();
    let (hits, _) = graph
        .candidates(&[0.; 16], 100, 5, None, &mut scratch)
        .unwrap();
    let zeros = [3u32 * 2 + 1, 200 * 2 + 1];
    assert!(hits.iter().take(2).all(|h| zeros.contains(h)));
    assert!(
        graph
            .scan(&[0.; 16], 5, 400, &(0..800).collect(), false)
            .is_ok()
    );
    // A cosine graph has no direction for a zero row or query.
    let mut cosine =
        HotGraphBuilder::for_source(16, 400, Metric::CosineDistance, VectorType::F32).unwrap();
    let ids = (0..400).collect::<Vec<u32>>();
    assert!(
        cosine
            .append(&ids, &pack(&rows, VectorType::F32), &|| false)
            .is_err()
    );
    assert!(!HotGraph::accepts_query(false, &[0.; 16]));
    assert!(HotGraph::accepts_query(true, &[0.; 16]));
}

#[test]
fn huge_finite_components_never_overflow_into_nan() {
    // Rows whose squares overflow f32 are declined, not encoded into NaN distances.
    let huge = vec![vec![3.0e19f32; 8]; 4];
    let mut b =
        HotGraphBuilder::for_source(8, 4, Metric::EuclideanSquared, VectorType::F32).unwrap();
    assert!(
        b.append(&[0, 1, 2, 3], &pack(&huge, VectorType::F32), &|| false)
            .is_err()
    );
    let max = vec![vec![f32::MAX; 8]];
    let mut b =
        HotGraphBuilder::for_source(8, 1, Metric::EuclideanSquared, VectorType::F32).unwrap();
    assert!(
        b.append(&[0], &pack(&max, VectorType::F32), &|| false)
            .is_err()
    );
    // The largest rows it keeps (squared norm just under 1e30) still rank without NaN.
    let big = dataset(500, 8, 0.)
        .into_iter()
        .map(|r| r.iter().map(|x| x * 1.0e11).collect())
        .collect::<Vec<Vec<f32>>>();
    let graph = build(&big, Metric::EuclideanSquared, VectorType::F32);
    let mut scratch = graph.scratch();
    let (hits, _) = graph
        .candidates(&big[17], 100, 5, None, &mut scratch)
        .unwrap();
    assert_eq!(hits[0], 17 * 2 + 1);
    for node in 0..graph.len() as u32 {
        assert!(graph.codes.between(0, node).is_finite());
    }
    // A query too large to score is declined by the graph and by the engine's eligibility test.
    let query = vec![3.0e19f32; 8];
    assert!(!HotGraph::accepts_query(true, &query));
    assert!(
        graph
            .candidates(&query, 100, 5, None, &mut scratch)
            .is_err()
    );
    assert!(!HotGraph::accepts_query(true, &[f32::NAN; 8]));
    // Cosine ignores scale: the same huge query is fine against a cosine graph.
    let rows = dataset(300, 8, 3.);
    let graph = build(&rows, Metric::CosineDistance, VectorType::F32);
    assert!(
        graph
            .candidates(&query, 100, 5, None, &mut graph.scratch())
            .is_ok()
    );
}

#[test]
fn the_norm_limit_itself_is_the_edge_between_declined_and_served_rows() {
    // Eight components of c have a squared norm of 8c^2: 3.6e14 gives 1.04e30, just over the 1e30
    // limit, and 3.5e14 gives 9.8e29, just under it. Both are finite in f32, so the limit is what
    // declines the first, not an overflow.
    let (over, under) = (vec![vec![3.6e14f32; 8]], vec![vec![3.5e14f32; 8]]);
    let norm2 = |r: &[f32]| r.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
    assert!(norm2(&over[0]) > 1e30 && norm2(&under[0]) < 1e30);
    let mut b =
        HotGraphBuilder::for_source(8, 1, Metric::EuclideanSquared, VectorType::F32).unwrap();
    assert!(
        b.append(&[0], &pack(&over, VectorType::F32), &|| false)
            .is_err()
    );
    assert!(!HotGraph::accepts_query(true, &over[0]));
    // Just under it is served, and so is its query.
    assert!(HotGraph::accepts_query(true, &under[0]));
    let mut b =
        HotGraphBuilder::for_source(8, 1, Metric::EuclideanSquared, VectorType::F32).unwrap();
    assert!(
        b.append(&[0], &pack(&under, VectorType::F32), &|| false)
            .is_ok()
    );
}

#[test]
fn i8_rows_match_brute_force_for_both_metrics() {
    let (n, dims) = (2000, 48);
    for (metric, offset) in [
        (Metric::EuclideanSquared, 40.),
        (Metric::CosineDistance, 10.),
    ] {
        let whole = |rows: Vec<Vec<f32>>| -> Vec<Vec<f32>> {
            rows.into_iter()
                .map(|r| {
                    r.into_iter()
                        .map(|x| x.round().clamp(-127., 127.))
                        .collect()
                })
                .collect()
        };
        let rows = whole(dataset(n, dims, offset));
        let queries = whole(dataset(50, dims, offset))
            .into_iter()
            .map(|mut q| {
                q[0] += 2.;
                q
            })
            .collect::<Vec<_>>();
        let graph = build(&rows, metric, VectorType::I8);
        let (walk, scan) = recall(&graph, metric, VectorType::I8, &rows, &queries);
        println!("{metric:?} i8: walk {walk:.4}, filtered scan {scan:.4}");
        assert!(walk >= 0.97, "{metric:?} i8 walk recall {walk}");
        assert!(scan >= 0.97, "{metric:?} i8 scan recall {scan}");
    }
}

/// A stitched Euclidean family finds the new rows of its delta tiers as well as one graph over
/// the same rows does, however far apart the tiers' own centers lie (each tier is translated by
/// the first cluster it saw, and one walk must compare them all in one frame).
#[test]
fn stitched_euclidean_tiers_at_distant_offsets_recall_like_one_graph() {
    // Offsets of 10 and -6 (about a spread of the data): far enough that each tier's center is
    // its own, near enough that one frame still codes every tier well.
    let off = 10.;
    use super::Stitch;
    let dims = 48;
    let tiers: Vec<(Vec<Vec<f32>>, f32)> = vec![
        (dataset(2500, dims, 0.), 0.),
        (dataset(1200, dims, off), off),
        (dataset(800, dims, -off * 0.6), -off * 0.6),
    ];
    // Distinct vectors per tier: perturb each tier's rows so none repeats another's.
    let tiers: Vec<Vec<Vec<f32>>> = tiers
        .into_iter()
        .enumerate()
        .map(|(t, (rows, _))| {
            rows.into_iter()
                .enumerate()
                .map(|(i, r)| {
                    r.into_iter()
                        .enumerate()
                        .map(|(d, x)| x + ((i * 31 + d * 7 + t * 13) % 17) as f32 * 0.25)
                        .collect()
                })
                .collect()
        })
        .collect();
    let id = |t: usize, i: usize| (t * 100_000 + i) as u32;
    let build_ids = |rows: &[Vec<f32>], ids: Vec<u32>| {
        let mut b = HotGraphBuilder::for_source(
            dims,
            rows.len(),
            Metric::EuclideanSquared,
            VectorType::F32,
        )
        .unwrap();
        b.append(&ids, &pack(rows, VectorType::F32), &|| false)
            .unwrap();
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| b.finish(&|| false))
            .unwrap()
    };
    let graphs: Vec<HotGraph> = tiers
        .iter()
        .enumerate()
        .map(|(t, rows)| build_ids(rows, (0..rows.len()).map(|i| id(t, i)).collect()))
        .collect();
    let all_rows: Vec<Vec<f32>> = tiers.iter().flatten().cloned().collect();
    let all_ids: Vec<u32> = tiers
        .iter()
        .enumerate()
        .flat_map(|(t, rows)| (0..rows.len()).map(move |i| id(t, i)))
        .collect();
    let single = build_ids(&all_rows, all_ids.clone());
    let refs: Vec<&HotGraph> = graphs.iter().collect();
    let (stitch, _) = Stitch::new(&refs, &|| false).unwrap();
    let live = vec![None; refs.len()];
    let mut stitch_scratch = stitch.scratch(&refs);
    let mut single_scratch = single.scratch();
    let (mut a, mut b, mut total, mut own) = (0, 0, 0, 0);
    let mut single_scratch2 = graphs[1].scratch();
    for t in 1..tiers.len() {
        for i in (0..tiers[t].len()).step_by(tiers[t].len() / 40) {
            let mut q = tiers[t][i].clone();
            q[0] += 1.5;
            let mut all: Vec<(f32, u32)> = all_rows
                .iter()
                .zip(&all_ids)
                .map(|(r, id)| (Metric::EuclideanSquared.distance(&q, r).unwrap(), *id))
                .collect();
            all.sort_by(|x, y| x.0.total_cmp(&y.0));
            let truth: Vec<u32> = all.iter().take(10).map(|x| x.1).collect();
            let (hits, _) = stitch
                .candidates_with_norms(&refs, &q, 200, 10, &live, &mut stitch_scratch)
                .unwrap();
            a += hits.iter().filter(|h| truth.contains(&h.1)).count();
            let (hits, _) = graphs[t]
                .candidates(&q, 200, 10, None, &mut single_scratch2)
                .unwrap();
            own += hits.iter().filter(|h| truth.contains(h)).count();
            let (hits, _) = single
                .candidates(&q, 200, 10, None, &mut single_scratch)
                .unwrap();
            b += hits.iter().filter(|h| truth.contains(h)).count();
            total += 10;
        }
    }
    let (stitched, one) = (a as f64 / total as f64, b as f64 / total as f64);
    println!(
        "stitched {stitched:.4}, single graph {one:.4}, own tiers {:.4}",
        own as f64 / total as f64
    );
    assert!(one >= 0.9, "the reference graph itself: {one}");
    assert!(
        stitched >= one - 0.01,
        "stitched recall {stitched} against one graph's {one}"
    );
}

/// One tier far from the hub's center keeps its own frame and still answers, while a near tier
/// shares the hub's frame; the far one's own rows come back from the stitched walk exactly.
#[test]
fn a_far_tier_keeps_its_own_frame_and_the_near_tier_still_stitches() {
    use super::Stitch;
    let dims = 32;
    let hub_rows = dataset(1500, dims, 0.);
    let near_rows: Vec<Vec<f32>> = dataset(500, dims, 3.)
        .into_iter()
        .map(|r| r.into_iter().map(|x| x + 0.37).collect())
        .collect();
    let far_rows: Vec<Vec<f32>> = dataset(600, dims, 100_000.)
        .into_iter()
        .map(|r| r.into_iter().map(|x| x + 0.11).collect())
        .collect();
    let hub = build(&hub_rows, Metric::EuclideanSquared, VectorType::F32);
    let near = build(&near_rows, Metric::EuclideanSquared, VectorType::F32);
    let far = build(&far_rows, Metric::EuclideanSquared, VectorType::F32);
    // The coarsening itself is what says no: the far tier's median row would be coded far coarser.
    let moved = |g: &HotGraph| {
        g.codes
            .reframed(&hub.codes, dims, &|| false)
            .unwrap()
            .expect("different centers")
    };
    let (f, n) = (moved(&far), moved(&near));
    assert!(
        f.coarsening > quant::MAX_REFRAME_COARSENING,
        "{}",
        f.coarsening
    );
    assert!(
        n.coarsening <= quant::MAX_REFRAME_COARSENING,
        "{}",
        n.coarsening
    );
    assert!(n.in_range);
    let graphs = [&hub, &near, &far];
    let (stitch, stats) = Stitch::new(&graphs, &|| false).unwrap();
    assert_eq!((stitch.deltas(), stats.own_frame_deltas), (2, 1));
    assert!(stats.max_coarsening > quant::MAX_REFRAME_COARSENING);
    // Only the near tier's rows are kept in the hub's frame.
    assert!(stitch.resident_bytes() > 0);
    let live = vec![None; graphs.len()];
    let mut scratch = stitch.scratch(&graphs);
    for (t, rows) in [(1usize, &near_rows), (2, &far_rows)] {
        let mut found = 0;
        for i in (0..rows.len()).step_by(7) {
            let (hits, _) = stitch
                .candidates_with_norms(&graphs, &rows[i], 100, 3, &live, &mut scratch)
                .unwrap();
            found += usize::from(
                hits.first()
                    .is_some_and(|h| h.0 == t && h.1 == i as u32 * 2 + 1),
            );
        }
        let probes = rows.len().div_ceil(7);
        assert!(found * 100 >= probes * 95, "tier {t}: {found} of {probes}");
    }
}

/// Graphs coded under different rotations cannot share a frame: the stitch refuses them.
#[test]
fn graphs_with_different_rotations_are_not_stitched() {
    use super::Stitch;
    let dims = 32;
    let hub = build(
        &dataset(800, dims, 0.),
        Metric::EuclideanSquared,
        VectorType::F32,
    );
    let mut delta = build(
        &dataset(300, dims, 2.),
        Metric::EuclideanSquared,
        VectorType::F32,
    );
    assert!(Stitch::new(&[&hub, &delta], &|| false).is_ok());
    Arc::get_mut(&mut delta.codes).unwrap().rotation_seed += 1;
    let error = Stitch::new(&[&hub, &delta], &|| false).err().unwrap();
    assert!(error.to_string().contains("rotations"), "{error}");
}

/// A `cancelled` that says true on exactly one call (the `target`th, counting from 0) and false
/// before and after, like memory pressure that passes. Also counts every call.
struct Blip {
    calls: std::sync::atomic::AtomicUsize,
    target: usize,
}
impl Blip {
    fn new(target: usize) -> Self {
        Self {
            calls: std::sync::atomic::AtomicUsize::new(0),
            target,
        }
    }
    fn say(&self) -> bool {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == self.target
    }
    fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}
fn is_interrupted<T>(r: crate::Result<T>) -> bool {
    matches!(r, Err(crate::Error::Io(e)) if e.kind() == std::io::ErrorKind::Interrupted)
}

/// Round WG1d: a build that skipped any row because `cancelled` said true once is an error, even
/// when `cancelled` is false again by the final check (memory pressure that passes). Every site
/// that skips rows is covered: the mean, the one-bit codes, the re-coding, and the bridge loop.
#[test]
fn a_briefly_cancelled_build_is_an_error_at_every_skipping_site() {
    let dims = 32;
    let hub = build(
        &dataset(1200, dims, 0.),
        Metric::EuclideanSquared,
        VectorType::F32,
    );
    let delta = build(
        &dataset(300, dims, 2.),
        Metric::EuclideanSquared,
        VectorType::F32,
    );
    // The mean and the one-bit codes, directly.
    let blip = Blip::new(0);
    assert!(is_interrupted(binary::mean(&hub.codes, &|| blip.say())));
    let mean = binary::mean(&hub.codes, &|| false).unwrap();
    let blip = Blip::new(0);
    assert!(is_interrupted(binary::Bits::with_mean(
        &hub.codes,
        &mean,
        &|| blip.say()
    )));
    // The re-coding: the first poll is a worker's.
    let blip = Blip::new(0);
    assert!(is_interrupted(delta.codes.reframed(
        &hub.codes,
        hub.dims,
        &|| blip.say()
    )));
    // The whole stitch: one blip at any poll, from the first block to the last row's, is an error,
    // so the bridge loop's skipped rows never install.
    let count = Blip::new(usize::MAX);
    Stitch::new(&[&hub, &delta], &|| count.say()).unwrap();
    let total = count.calls();
    assert!(total > 300, "{total} polls");
    let mut targets: Vec<usize> = (0..total).step_by((total / 40).max(1)).collect();
    targets.extend([total - 3, total - 2, total - 1]);
    for target in targets {
        let blip = Blip::new(target);
        assert!(
            is_interrupted(Stitch::new(&[&hub, &delta], &|| blip.say())),
            "a blip at poll {target} of {total} was installed"
        );
    }
}
