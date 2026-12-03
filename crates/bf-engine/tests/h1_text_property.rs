//! Round H1 property test: random BM25 and hybrid (BM25 plus vector, fused with RRF) requests
//! return the same rows, order, and score bits from the indexed path as from the exhaustive
//! evaluator (`query_exhaustive`), over a namespace of several segments and a WAL tail that
//! patches and deletes rows. A multi-segment `Sum` is decided once across the segments (its
//! rounds run in parallel when a query runs alone, and one after another when many queries run
//! at once), so both schedules are checked.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use serde_json::{Value, json};
use std::time::Duration;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

/// A skewed vocabulary: a few common words and a long tail of rare ones.
fn word(rng: &mut Rng) -> String {
    let r = rng.below(1000);
    format!("w{}", (r * r) / 20_000)
}
fn words(rng: &mut Rng, low: u64, high: u64) -> String {
    let n = low + rng.below(high - low + 1);
    (0..n).map(|_| word(rng)).collect::<Vec<_>>().join(" ")
}
fn vector(rng: &mut Rng) -> Vec<f32> {
    (0..4)
        .map(|_| (rng.below(2001) as f32 - 1000.0) / 1000.0)
        .collect()
}

async fn node() -> Engine {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    Engine::with_config(
        store,
        EngineConfig {
            indexing: false,
            retention: Duration::ZERO,
            compaction_segments: 64,
            ..Default::default()
        },
    )
}
async fn write(e: &Engine, body: Value) {
    e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
fn rows(rng: &mut Rng, ids: std::ops::Range<u64>) -> Vec<Value> {
    // IDs descend within a batch, so row order opposes ID order for tied scores.
    let mut ids: Vec<u64> = ids.collect();
    ids.reverse();
    ids.into_iter()
        .map(|id| {
            json!({"id": id, "title": words(rng, 1, 3), "text": words(rng, 4, 14),
                "n": id % 5, "vector": vector(rng)})
        })
        .collect()
}

/// A random query string of one to five words (some absent from the corpus).
fn query_text(rng: &mut Rng) -> String {
    let n = 1 + rng.below(5);
    (0..n)
        .map(|_| {
            if rng.below(12) == 0 {
                "absent".to_string()
            } else {
                word(rng)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
fn bm25(attribute: &str, text: &str) -> Value {
    json!([attribute, "BM25", text])
}
/// A random BM25 rank: one field, a `Sum` of both (optionally weighted), or a `Max`.
fn text_rank(rng: &mut Rng) -> Value {
    let text = query_text(rng);
    let other = if rng.below(3) == 0 {
        query_text(rng)
    } else {
        text.clone()
    };
    match rng.below(6) {
        0 => bm25("text", &text),
        1 => bm25("title", &text),
        2 | 3 => json!(["Sum", [bm25("title", &text), bm25("text", &other)]]),
        4 => {
            let w = *rng.pick(&[0.5, 2.0, 3.0]);
            json!([
                "Sum",
                [["Product", w, bm25("title", &text)], bm25("text", &other)]
            ])
        }
        _ => json!(["Max", [bm25("title", &text), bm25("text", &other)]]),
    }
}
fn filter(rng: &mut Rng) -> Option<Value> {
    match rng.below(4) {
        0 => Some(json!(["n", "NotEq", rng.below(5)])),
        1 => Some(json!(["n", "Lt", 1 + rng.below(4)])),
        _ => None,
    }
}
fn include(rng: &mut Rng) -> Value {
    match rng.below(3) {
        0 => json!(["n"]),
        1 => json!(["title", "text"]),
        _ => json!(["id"]),
    }
}
/// One random request: a single BM25 query or a hybrid multi-query.
fn request(rng: &mut Rng) -> Value {
    let limit = *rng.pick(&[1u64, 5, 10, 10, 50, 100]);
    if rng.below(2) == 0 {
        let mut q = json!({"rank_by": text_rank(rng), "top_k": limit, "offset": *rng.pick(&[0u64, 0, 0, 3]),
            "include_attributes": include(rng)});
        if let Some(f) = filter(rng) {
            q["filters"] = f;
        }
        return q;
    }
    let leg = *rng.pick(&[10u64, 50]);
    let mut text = json!({"rank_by": text_rank(rng), "limit": leg, "include_attributes": ["id"]});
    if let Some(f) = filter(rng) {
        text["filters"] = f;
    }
    let near = json!({"rank_by": ["vector", "ANN", vector(rng)], "limit": leg, "include_attributes": ["id"]});
    json!({"queries": [text, near], "rerank_by": ["RRF", {"rank_constant": 60}], "limit": limit})
}

/// The response, as text: compare the score bits through their decimal form.
fn shown(r: &bf_types::QueryResponse) -> String {
    format!(
        "{}{}",
        serde_json::to_string(&r.result).unwrap(),
        serde_json::to_string(&r.results).unwrap()
    )
}
async fn exhaustive(e: &Engine, q: &QueryRequest) -> String {
    shown(&e.query_exhaustive("t", q.clone()).await.unwrap())
}

async fn namespace(rng: &mut Rng) -> Engine {
    let e = node().await;
    write(
        &e,
        json!({"distance_metric": "cosine_distance", "schema": {
            "title": {"type": "string", "full_text_search": true},
            "text": {"type": "string", "full_text_search": true},
            "vector": {"type": "[4]f32", "ann": {"distance_metric": "cosine_distance"}},
            "n": {"type": "uint"}},
            "upsert_rows": rows(rng, 0..220)}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    for start in [220u64, 440, 660, 880] {
        write(&e, json!({"upsert_rows": rows(rng, start..start + 220)})).await;
        e.index_namespace("t", true).await.unwrap();
    }
    // A tail over the segments: overwrites, patches, deletes, and new rows.
    let new = rows(rng, 1100..1160);
    write(
        &e,
        json!({"patch_rows": [{"id": 0, "text": "w1 w1 w1 w2"}, {"id": 5, "title": "w3 w3"},
                {"id": 777, "text": "w0 w0 w4"}],
            "deletes": [1, 2, 9, 13, 64, 501, 600, 1000],
            "upsert_rows": new}),
    )
    .await;
    e
}

/// Alone, a query's `Sum` rounds fan out over threads: every request matches the exhaustive path.
#[tokio::test]
async fn random_bm25_and_hybrid_requests_match_the_exhaustive_path() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let e = namespace(&mut rng).await;
    for i in 0..240 {
        let body = request(&mut rng);
        let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
        let fast = shown(&e.query("t", q.clone()).await.unwrap());
        assert_eq!(fast, exhaustive(&e, &q).await, "request {i}: {body}");
    }
}

/// Many queries at once run each `Sum` on one thread: the answers are the same.
#[tokio::test]
async fn concurrent_random_requests_match_the_exhaustive_path() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let e = namespace(&mut rng).await;
    for round in 0..6 {
        let bodies: Vec<Value> = (0..48).map(|_| request(&mut rng)).collect();
        let queries: Vec<QueryRequest> = bodies
            .iter()
            .map(|b| serde_json::from_value(b.clone()).unwrap())
            .collect();
        let fast = futures::future::join_all(queries.iter().map(|q| e.query("t", q.clone()))).await;
        for (i, (q, fast)) in queries.iter().zip(fast).enumerate() {
            let fast = shown(&fast.unwrap());
            assert_eq!(
                fast,
                exhaustive(&e, q).await,
                "round {round} request {i}: {}",
                bodies[i]
            );
        }
    }
}
