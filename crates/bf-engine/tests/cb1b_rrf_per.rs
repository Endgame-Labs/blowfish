//! A multi-query request's top-level `limit.per` groups the fused rows by attributes read from the
//! candidate documents. Every leg must keep those columns, whatever its own IDs-only shortcut: the
//! indexed answer equals the exhaustive one, row for row.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use serde_json::{Value, json};
use std::time::Duration;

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
fn row(id: u64) -> Value {
    let a = ["red", "blue", "green", "gold"][(id % 4) as usize];
    let b = ["fox", "bird", "cat"][(id / 4 % 3) as usize];
    json!({"id": id, "title": format!("{a} {b}"), "text": format!("{b} {a} wolf {}", id % 7),
        "n": id % 5, "vector": [(id % 11) as f32 / 10.0 + 0.1, (id % 13) as f32 / 10.0, 0.3, 0.2]})
}
async fn write(e: &Engine, body: Value) {
    e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
fn bm25() -> Value {
    json!(["title", "BM25", "red fox"])
}
fn bm25_text() -> Value {
    json!(["text", "BM25", "fox wolf"])
}
fn sum() -> Value {
    json!([
        "Sum",
        [["title", "BM25", "red fox"], ["text", "BM25", "fox wolf"]]
    ])
}
fn ann() -> Value {
    json!(["vector", "ANN", [0.5, 0.1, 0.3, 0.2]])
}

#[tokio::test]
async fn top_level_per_reaches_every_leg_type() {
    let e = node().await;
    write(
        &e,
        json!({"schema": {"title": {"type":"string","full_text_search":true},
                          "text": {"type":"string","full_text_search":true},
                          "vector": {"type":"[4]f32","ann":{"distance_metric":"cosine_distance"}},
                          "n": {"type":"uint"}},
               "distance_metric": "cosine_distance",
               "upsert_rows": (0..400).map(row).collect::<Vec<_>>()}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(
        &e,
        json!({"upsert_rows": (400..700).map(row).collect::<Vec<_>>()}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    let legs = [
        ("bm25", vec![bm25(), bm25_text()]),
        ("sum", vec![sum(), json!(["title", "BM25", "blue cat"])]),
        (
            "ann",
            vec![ann(), json!(["vector", "ANN", [0.1, 0.9, 0.3, 0.2]])],
        ),
        ("hybrid", vec![bm25(), ann()]),
        ("hybrid sum", vec![sum(), ann()]),
    ];
    for (name, legs) in legs {
        for include in [None, Some(json!(["id"])), Some(json!(false))] {
            let queries: Vec<Value> = legs
                .iter()
                .map(|rank| {
                    let mut q = json!({"rank_by": rank, "limit": 20});
                    if let Some(include) = &include {
                        q["include_attributes"] = include.clone();
                    }
                    q
                })
                .collect();
            let body = json!({"queries": queries, "rerank_by": ["RRF"],
                              "limit": {"total": 5, "per": {"attributes": ["n"], "limit": 1}}});
            let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
            let fast = e.query("t", q.clone()).await.unwrap();
            let slow = e.query_exhaustive("t", q).await.unwrap();
            let s = |r: &bf_types::QueryResponse| {
                format!(
                    "{}{}",
                    serde_json::to_string(&r.result).unwrap(),
                    serde_json::to_string(&r.results).unwrap()
                )
            };
            assert_eq!(s(&fast), s(&slow), "{name} {body}");
            let n = fast.results.as_ref().unwrap()[0]
                .rows
                .as_ref()
                .unwrap()
                .len();
            assert_eq!(n, 5, "{name}: five groups of n exist {body}");
        }
    }
}
