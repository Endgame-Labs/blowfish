//! Exact resident scan of the small index segments that no recluster tier covers.
//!
//! A namespace with a tier and steady writes also holds a handful of segments the indexer flushed
//! since (a few hundred to a few thousand rows each) until a delta tier takes them in. Answering
//! them through the IVF plan reads, checksums, converts, and scores essentially every row of each
//! one on every query, because a segment that small has fewer clusters than the probe count and
//! fewer rows than the rerank shortlist (Round T10: about half of the warm query CPU). Here each
//! such segment is prepared once and kept in the decoded cache: its vectors at stored precision,
//! the eight-bit codes and error bounds of [`crate::tail::Screen`], and the squared norms. A query
//! then scores the rows with the certified screen (a row whose lower bound already exceeds the
//! current `k`th distance is skipped) and computes the exact distance of the rest with the kernel
//! the IVF rerank uses, so the answer is exact over these rows.
use crate::{
    NamespaceState, read_cache, segment,
    tail::{SCREEN_MAX_DIMS, SCREEN_SLACK, Screen},
};
use bf_storage::Storage;
use bf_types::{ApiError, DistanceMetric, Document, Id};
use bf_vector::{CosineNorm, CosineQuery, Metric, RoaringBitmap, VectorType, f16};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
    sync::Arc,
};

/// The most rows a segment may hold and still be scanned from here. Beyond this the segment's own
/// clusters make the IVF plan cheaper than reading every row.
pub(crate) const MAX_SEGMENT_ROWS: u32 = 16_384;
/// The most rows scanned per query. More uncovered rows than this wait for a delta tier.
pub(crate) const MAX_TOTAL_ROWS: u64 = 131_072;

/// Whether this segment is one the resident scan answers for `attribute`.
pub(crate) fn small(segment: &bf_wal::Segment, attribute: &str) -> bool {
    segment.row_count > 0
        && segment.row_count <= MAX_SEGMENT_ROWS
        && segment.files.contains_key(&format!("annv2:{attribute}"))
}

/// What a query needs of one row besides its vector.
#[derive(Clone, Copy)]
struct Meta {
    scale: f64,
    norm: f64,
    error: f64,
    squared: CosineNorm,
    /// The row has eight-bit codes (every row but an all-zero vector).
    screened: bool,
}

/// One segment's rows, prepared for scoring. Immutable, and keyed in the cache by the segment's
/// own (immutable) index object.
pub(crate) struct Prepared {
    usable: bool,
    dims: usize,
    kind: VectorType,
    /// The segment rows that hold a vector, ascending.
    rows: Vec<u32>,
    /// Their vectors at stored precision, `dims * width` bytes each.
    raw: Vec<u8>,
    codes: Vec<i8>,
    meta: Vec<Meta>,
}
impl Prepared {
    fn unusable() -> Self {
        Self {
            usable: false,
            dims: 0,
            kind: VectorType::F32,
            rows: Vec::new(),
            raw: Vec::new(),
            codes: Vec::new(),
            meta: Vec::new(),
        }
    }
    fn bytes(&self) -> u64 {
        (self.raw.len() + self.codes.len() + self.rows.len() * (4 + size_of::<Meta>()) + 256) as u64
    }
    fn decode(&self, i: usize, out: &mut Vec<f32>) {
        decode(
            self.kind,
            &self.raw[i * self.dims * self.kind.width()..][..self.dims * self.kind.width()],
            out,
        );
    }
}

fn decode(kind: VectorType, raw: &[u8], out: &mut Vec<f32>) {
    out.clear();
    match kind {
        VectorType::F32 => out.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b)),
        ),
        VectorType::I8 => out.extend(raw.iter().map(|b| *b as i8 as f32)),
        VectorType::F16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b).to_f32()),
        ),
    }
}

/// Prepare rows read at stored precision. `None` when a vector is not finite or the dimension
/// is outside what the screen supports (the IVF path reports or serves those).
fn prepare(kind: VectorType, dims: usize, rows: Vec<u32>, raw: Vec<u8>) -> Option<Prepared> {
    if dims == 0 || dims > SCREEN_MAX_DIMS || raw.len() != rows.len() * dims * kind.width() {
        return None;
    }
    let mut codes = vec![0i8; rows.len() * dims];
    let mut meta = Vec::with_capacity(rows.len());
    let mut values = Vec::with_capacity(dims);
    for (i, row) in raw.chunks_exact(dims * kind.width()).enumerate() {
        decode(kind, row, &mut values);
        let squared = CosineNorm::new(&values).ok()?;
        meta.push(match Screen::new(&values) {
            Some(screen) => {
                codes[i * dims..(i + 1) * dims].copy_from_slice(&screen.codes);
                Meta {
                    scale: screen.scale,
                    norm: screen.norm,
                    error: screen.error,
                    squared,
                    screened: true,
                }
            }
            None => Meta {
                scale: 0.,
                norm: 0.,
                error: 0.,
                squared,
                screened: false,
            },
        });
    }
    Some(Prepared {
        usable: true,
        dims,
        kind,
        rows,
        raw,
        codes,
        meta,
    })
}

/// One segment of a scan: its prepared rows and the rows still live.
pub(crate) struct Part {
    prepared: Arc<Prepared>,
    live: Option<Arc<RoaringBitmap>>,
}

/// The prepared block of every segment (from the cache, or built from the segment's index object
/// now), or `None` when the plan cannot be answered from here: a segment that cannot be prepared,
/// or blocks that would not stay resident in the decoded cache.
pub(crate) async fn load(
    store: &Storage,
    segments: &[&bf_wal::Segment],
    attribute: &str,
) -> Result<Option<Vec<Part>>, ApiError> {
    if segments.is_empty()
        || segments.iter().map(|s| u64::from(s.row_count)).sum::<u64>() > MAX_TOTAL_ROWS
    {
        return Ok(None);
    }
    let mut parts = Vec::with_capacity(segments.len());
    let mut total = 0u64;
    for seg in segments {
        let Some(file) = seg.files.get(&format!("annv2:{attribute}")) else {
            return Ok(None);
        };
        let key = format!("prepared:{}", file.key);
        let prepared = match read_cache::get::<Prepared>(&key, 0) {
            Some(prepared) => prepared,
            None => {
                let index = segment::vector_index(store, file).await?;
                let built = if index.metric() == Metric::CosineDistance
                    && index.len() as u64 == u64::from(seg.row_count)
                {
                    let all: RoaringBitmap = index.row_ids().into_iter().collect();
                    let (rows, raw) = index
                        .read_packed_rows(&all)
                        .await
                        .map_err(segment::index_error)?;
                    prepare(index.vector_type(), index.dims(), rows, raw)
                } else {
                    None
                };
                let built = built.unwrap_or_else(Prepared::unusable);
                let bytes = built.bytes();
                read_cache::insert(&key, bytes, built)
            }
        };
        if !prepared.usable {
            return Ok(None);
        }
        total += prepared.bytes();
        let live = if seg.live_generation == 0 {
            None
        } else {
            Some(Arc::new(segment::live(store, seg).await?))
        };
        parts.push(Part { prepared, live });
    }
    // A scan whose blocks the cache would evict between queries would rebuild them every time.
    if total > read_cache::capacity() / 8 {
        return Ok(None);
    }
    Ok(Some(parts))
}

/// A hit ordered by distance, then segment, then row (the order `ann_dir::hydrate` ties by).
struct Hit(f32, u32, u32);
impl PartialEq for Hit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Hit {}
impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .total_cmp(&other.0)
            .then(self.1.cmp(&other.1))
            .then(self.2.cmp(&other.2))
    }
}

/// The exact nearest `k` live rows over `parts`, as `(distance, part, row)`. `None` when the
/// query cannot be scored here (a different dimension, a zero or non-finite vector).
pub(crate) fn top(parts: &[Part], query: &[f32], k: usize) -> Option<Vec<(f32, usize, u32)>> {
    let dims = parts.first()?.prepared.dims;
    if query.len() != dims || k == 0 || query.iter().all(|x| *x == 0.0) {
        return None;
    }
    let cosine = CosineQuery::new(query).ok()?;
    let screen = Screen::new(query);
    let mut heap: BinaryHeap<Hit> = BinaryHeap::with_capacity(k + 1);
    let mut values = Vec::with_capacity(dims);
    for (part_index, part) in parts.iter().enumerate() {
        let p = &*part.prepared;
        for (i, &row) in p.rows.iter().enumerate() {
            if part.live.as_ref().is_some_and(|live| !live.contains(row)) {
                continue;
            }
            let m = &p.meta[i];
            // A row whose lower bound already exceeds the current `k`th distance cannot enter
            // the top `k`. Rows at exactly that distance are always scored.
            if m.screened
                && heap.len() == k
                && let (Some(q), Some(worst)) = (&screen, heap.peek())
                && f64::from(worst.0) < 2.0
            {
                let approx = q.scale
                    * m.scale
                    * f64::from(bf_vector::warm_graph::dot_i8(
                        &q.codes,
                        &p.codes[i * dims..(i + 1) * dims],
                    ));
                let bound = (q.error * m.norm + (q.norm + q.error) * m.error) * 1.001;
                let lower = 1. - (approx + bound) / (q.norm * m.norm) - SCREEN_SLACK;
                if lower > f64::from(worst.0) {
                    continue;
                }
            }
            p.decode(i, &mut values);
            let distance = if m.screened {
                cosine.distance(&values, m.squared)
            } else {
                Metric::CosineDistance.distance_unchecked(query, &values)
            };
            let hit = Hit(distance, part_index as u32, row);
            if heap.len() < k {
                heap.push(hit);
            } else if heap.peek().is_some_and(|worst| hit < *worst) {
                heap.pop();
                heap.push(hit);
            }
        }
    }
    Some(
        heap.into_iter()
            .map(|Hit(d, part, row)| (d, part as usize, row))
            .collect(),
    )
}

/// How many extra winners to take so that dropping the IDs the unindexed tail shadows still
/// leaves `k` (the directory path's rule).
fn slack(state: &NamespaceState, k: usize) -> usize {
    if state.shadowed.is_empty() {
        0
    } else {
        (2 * k).max(20)
    }
}

/// The scan for a general query: the nearest `k` rows of `view`'s segments with their documents,
/// or `None` when the caller must use the IVF plan instead. `view` holds exactly the segments
/// to scan.
pub(crate) async fn answer(
    store: &Storage,
    state: &NamespaceState,
    view: &NamespaceState,
    attribute: &str,
    vector: &[f32],
    k: usize,
    columns: &BTreeSet<String>,
) -> Result<Option<(BTreeMap<Id, f64>, BTreeMap<Id, Document>)>, ApiError> {
    if state.metric != DistanceMetric::CosineDistance {
        return Ok(None);
    }
    let segments: Vec<&bf_wal::Segment> = view.segments.iter().collect();
    let Some(parts) = load(store, &segments, attribute).await? else {
        return Ok(None);
    };
    let slack = slack(state, k);
    let Some(winners) = top(&parts, vector, k + slack) else {
        return Ok(None);
    };
    #[cfg(test)]
    SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pooled = winners.len();
    let (mut scores, mut docs) = crate::ann_dir::hydrate(
        store,
        view,
        None,
        columns,
        k + slack,
        winners,
        std::time::Instant::now(),
    )
    .await?;
    if slack > 0 {
        scores.retain(|id, _| !state.shadowed.contains(id));
        docs.retain(|id, _| !state.shadowed.contains(id));
        if scores.len() < k && pooled >= k + slack {
            return Ok(None);
        }
    }
    Ok(Some((scores, docs)))
}

/// The scan for the typed ID path: the nearest `k` rows of `segments` as `(ID, distance)`, with
/// no documents. `None` when the caller must decline.
pub(crate) async fn ids(
    store: &Storage,
    state: &NamespaceState,
    segments: &[&bf_wal::Segment],
    attribute: &str,
    vector: &[f32],
    k: usize,
) -> Result<Option<Vec<(Id, f32)>>, ApiError> {
    if state.metric != DistanceMetric::CosineDistance {
        return Ok(None);
    }
    let Some(parts) = load(store, segments, attribute).await? else {
        return Ok(None);
    };
    let slack = slack(state, k);
    let Some(mut winners) = top(&parts, vector, k + slack) else {
        return Ok(None);
    };
    #[cfg(test)]
    SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pooled = winners.len();
    winners.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut found = Vec::with_capacity(winners.len());
    for (distance, part, row) in winners {
        let index = segment::ids(store, segments[part]).await?;
        let id = index
            .get(row as usize)
            .cloned()
            .ok_or_else(segment::corrupt)?;
        if !state.shadowed.contains(&id) {
            found.push((id, distance));
        }
    }
    if slack > 0 && found.len() < k && pooled >= k + slack {
        return Ok(None);
    }
    Ok(Some(found))
}

/// Scans answered from resident blocks (tests check that the plan uses them).
#[cfg(test)]
pub(crate) static SCANS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random floats in [-1, 1).
    fn floats(seed: u64, n: usize) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
            })
            .collect()
    }

    fn block(kind: VectorType, dims: usize, vectors: &[Vec<f32>]) -> (Prepared, Vec<Vec<f32>>) {
        let mut raw = Vec::new();
        let mut stored = Vec::new();
        for v in vectors {
            let mut round = Vec::new();
            for x in v {
                match kind {
                    VectorType::F16 => {
                        let h = f16::from_f32(*x);
                        raw.extend_from_slice(&h.to_le_bytes());
                        round.push(h.to_f32());
                    }
                    VectorType::F32 => {
                        raw.extend_from_slice(&x.to_le_bytes());
                        round.push(*x);
                    }
                    VectorType::I8 => {
                        let i = (x * 100.0).round() as i8;
                        raw.push(i as u8);
                        round.push(f32::from(i));
                    }
                }
            }
            stored.push(round);
        }
        let rows = (0..vectors.len() as u32).collect();
        (prepare(kind, dims, rows, raw).expect("prepared"), stored)
    }

    fn brute(
        stored: &[&[Vec<f32>]],
        lives: &[Option<&RoaringBitmap>],
        query: &[f32],
        k: usize,
    ) -> Vec<(f32, usize, u32)> {
        let mut all = Vec::new();
        for (p, rows) in stored.iter().enumerate() {
            for (r, v) in rows.iter().enumerate() {
                if lives[p].is_some_and(|l| !l.contains(r as u32)) {
                    continue;
                }
                all.push((
                    Metric::CosineDistance.distance_unchecked(query, v),
                    p,
                    r as u32,
                ));
            }
        }
        all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        all.truncate(k);
        all
    }

    #[test]
    fn the_screened_scan_equals_the_brute_force_over_live_rows_of_every_stored_type() {
        for kind in [VectorType::F16, VectorType::F32, VectorType::I8] {
            let dims = 48;
            let mut vectors: Vec<Vec<f32>> = (0..400).map(|i| floats(i + 1, dims)).collect();
            // Clustered rows (a screen that cannot skip them), a duplicate, and a zero vector.
            for (i, slot) in vectors.iter_mut().enumerate().take(60) {
                let base = floats(9_000, dims);
                *slot = base
                    .iter()
                    .zip(floats(i as u64 + 77, dims))
                    .map(|(b, n)| b + 0.02 * n)
                    .collect();
            }
            vectors[70] = vectors[3].clone();
            vectors[71] = vec![0.0; dims];
            let (a, sa) = block(kind, dims, &vectors[..250]);
            let (b, sb) = block(kind, dims, &vectors[250..]);
            let mut live = RoaringBitmap::new();
            live.insert_range(0..150);
            live.remove(3);
            let parts = vec![
                Part {
                    prepared: Arc::new(a),
                    live: Some(Arc::new(live.clone())),
                },
                Part {
                    prepared: Arc::new(b),
                    live: None,
                },
            ];
            for q in 0..30u64 {
                let query = if q < 10 {
                    floats(9_000, dims)
                } else {
                    floats(5_000 + q, dims)
                };
                for k in [1usize, 10, 37] {
                    let mut got = top(&parts, &query, k).expect("scored");
                    got.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                    let want = brute(&[&sa, &sb], &[Some(&live), None], &query, k);
                    assert_eq!(got, want, "{kind:?} query {q} k {k}");
                }
            }
        }
    }

    #[test]
    fn a_query_the_scan_cannot_score_declines() {
        let (p, _) = block(VectorType::F32, 8, &[floats(1, 8), floats(2, 8)]);
        let parts = vec![Part {
            prepared: Arc::new(p),
            live: None,
        }];
        assert!(top(&parts, &[0.0; 8], 1).is_none());
        assert!(top(&parts, &floats(3, 7), 1).is_none());
        assert!(top(&parts, &[f32::NAN; 8], 1).is_none());
        assert!(top(&parts, &floats(3, 8), 0).is_none());
    }

    fn engine_vector(id: usize) -> Vec<f32> {
        floats(id as u64 + 1, 32)
    }

    /// A cosine namespace with a tier over 4,000 rows and small index segments after it.
    async fn namespace() -> crate::Engine {
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let engine = crate::Engine::with_config(
            store,
            crate::EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                ..Default::default()
            },
        );
        let write = |from: usize, to: usize| {
            let docs: Vec<_> = (from..to)
                .map(|n| serde_json::json!({"id": n, "vector": engine_vector(n)}))
                .collect();
            serde_json::from_value::<bf_types::WriteRequest>(serde_json::json!({
                "distance_metric": "cosine_distance", "upsert_rows": docs
            }))
            .unwrap()
        };
        for batch in 0..2 {
            engine
                .write("t", write(batch * 2000, batch * 2000 + 2000))
                .await
                .unwrap();
            engine.index_namespace("t", true).await.unwrap();
        }
        let scratch = std::env::temp_dir().join(format!("bf-uncovered-{}", std::process::id()));
        engine
            .recluster(
                "t",
                &crate::recluster::ReclusterOptions {
                    attribute: "vector".into(),
                    cells: 2,
                    cluster_rows: 50,
                    max_slab_rows: 5000,
                    scratch: scratch.clone(),
                },
            )
            .await
            .unwrap();
        let _ = std::fs::remove_dir_all(&scratch);
        for (from, to) in [(4000, 4150), (4150, 4300)] {
            engine.write("t", write(from, to)).await.unwrap();
            engine.index_namespace("t", true).await.unwrap();
        }
        engine
    }

    async fn ask(engine: &crate::Engine, vector: Vec<f32>, k: usize) -> Vec<(u64, f64)> {
        let request: bf_types::QueryRequest = serde_json::from_value(
            serde_json::json!({"rank_by": ["vector", "ANN", vector], "top_k": k}),
        )
        .unwrap();
        engine
            .query("t", request)
            .await
            .unwrap()
            .result
            .rows
            .unwrap()
            .into_iter()
            .map(|row| (row["id"].as_u64().unwrap(), row["$dist"].as_f64().unwrap()))
            .collect()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn small_uncovered_segments_are_scored_exactly_and_hide_deleted_and_shadowed_rows() {
        use std::sync::atomic::Ordering::Relaxed;
        let engine = namespace().await;
        let scans = SCANS.load(Relaxed);
        // A fresh row is its own nearest neighbor, at distance zero.
        let rows = ask(&engine, engine_vector(4100), 5).await;
        assert_eq!(rows[0].0, 4100);
        assert!(rows[0].1.abs() < 1e-5, "{rows:?}");
        assert!(SCANS.load(Relaxed) > scans, "the resident scan answered");
        // The fresh rows' exact top 3 (by brute force over them) lead a query among them.
        let query = engine_vector(4200);
        let mut exact: Vec<(f32, usize)> = (4000..4300)
            .map(|id| {
                (
                    Metric::CosineDistance.distance_unchecked(
                        &query,
                        &engine_vector(id)
                            .iter()
                            .map(|x| f16::from_f32(*x).to_f32())
                            .collect::<Vec<_>>(),
                    ),
                    id,
                )
            })
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let rows = ask(&engine, query.clone(), 10).await;
        let fresh: Vec<u64> = rows.iter().map(|r| r.0).filter(|id| *id >= 4000).collect();
        let expected: Vec<u64> = exact.iter().take(fresh.len()).map(|e| e.1 as u64).collect();
        assert_eq!(fresh, expected);
        // A deleted fresh row and an overwritten one leave the answer.
        engine
            .write(
                "t",
                serde_json::from_value(serde_json::json!({
                    "deletes": [4200],
                    "upsert_rows": [{"id": 4100, "vector": engine_vector(1)}],
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        for _ in 0..2 {
            let rows = ask(&engine, engine_vector(4200), 10).await;
            assert!(rows.iter().all(|r| r.0 != 4200), "{rows:?}");
            let rows = ask(&engine, engine_vector(4100), 10).await;
            assert!(
                rows.iter().all(|r| r.0 != 4100 || r.1 > 0.05),
                "the old vector of an overwritten row is gone: {rows:?}"
            );
            // The second pass runs after the write is indexed into a segment.
            engine.index_namespace("t", true).await.unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_id_scan_agrees_with_the_general_answer() {
        let engine = namespace().await;
        let handle = engine.0.namespaces.load().get("t").cloned().unwrap();
        let state = handle.state.load();
        let outside: Vec<&bf_wal::Segment> = state
            .segments
            .iter()
            .filter(|s| s.row_count == 150)
            .collect();
        assert_eq!(outside.len(), 2);
        let query = engine_vector(4222);
        let context = crate::read_cache::ReadContext::new(engine.0.read_cache.clone());
        let found = crate::read_cache::scope(
            context,
            ids(&engine.0.store, &state, &outside, "vector", &query, 5),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(found.len(), 5);
        assert_eq!(found[0].0, bf_types::Id::Uint(4222));
        assert!(found.windows(2).all(|w| w[0].1 <= w[1].1));
        let general = ask(&engine, query, 5).await;
        for (id, distance) in &found {
            let bf_types::Id::Uint(n) = id else { panic!() };
            if let Some(g) = general.iter().find(|g| g.0 == *n) {
                assert!((g.1 - f64::from(*distance)).abs() < 1e-6);
            }
        }
    }
}
