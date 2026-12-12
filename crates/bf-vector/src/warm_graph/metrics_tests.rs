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
