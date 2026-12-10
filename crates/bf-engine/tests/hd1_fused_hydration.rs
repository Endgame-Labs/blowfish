//! A fused (`RRF`) multi-query request whose legs all name the same attributes reads them for the
//! fused winners only, in one by-ID query, not for every candidate of every leg. The answer must
//! equal the exhaustive one, row for row, attribute for attribute, whatever the legs rank by and
//! wherever the winners live (indexed segments or the unindexed tail).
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
    let mut r = json!({"id": id, "title": format!("{a} {b}"), "text": format!("{b} {a} wolf {}", id % 7),
        "n": id % 5, "vector": [(id % 11) as f32 / 10.0 + 0.1, (id % 13) as f32 / 10.0, 0.3, 0.2]});
    if id.is_multiple_of(6) {
        r.as_object_mut().unwrap().remove("text");
    }
    r
}
async fn write(e: &Engine, body: Value) {
    e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
fn ann() -> Value {
    json!(["vector", "ANN", [0.5, 0.1, 0.3, 0.2]])
}

#[tokio::test]
async fn fused_winners_carry_the_attributes_their_legs_name() {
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
    // The unindexed tail: new rows, and an edit and a delete of indexed rows.
    write(
        &e,
        json!({"upsert_rows": (700..740).map(row).chain([json!({"id": 3, "title": "red fox", "text": "edited fox", "n": 9,
            "vector": [0.5, 0.1, 0.3, 0.2]})]).collect::<Vec<_>>(), "deletes": [4, 8]}),
    )
    .await;
    let legs = [
        (
            "bm25",
            vec![
                json!(["title", "BM25", "red fox"]),
                json!(["text", "BM25", "fox wolf"]),
            ],
        ),
        (
            "sum",
            vec![
                json!([
                    "Sum",
                    [["title", "BM25", "red fox"], ["text", "BM25", "fox wolf"]]
                ]),
                json!(["title", "BM25", "blue cat"]),
            ],
        ),
        (
            "ann",
            vec![ann(), json!(["vector", "ANN", [0.1, 0.9, 0.3, 0.2]])],
        ),
        ("hybrid", vec![json!(["title", "BM25", "red fox"]), ann()]),
    ];
    let shapes = [
        // The same names on every leg: hydrated after the fusion.
        (json!(["title", "text"]), json!(["text", "title"])),
        (json!(["title", "n"]), json!(["n", "title", "id"])),
        (json!(["text"]), json!(["text"])),
        // Different names, or none: hydrated in the legs, as before.
        (json!(["title"]), json!(["text"])),
        (json!(["id"]), json!(["id"])),
    ];
    for (name, legs) in legs {
        for (first, second) in &shapes {
            for (leg_limit, limit, offset) in [(20, 5, 0), (20, 8, 3), (20, 60, 0), (500, 800, 0)] {
                let queries: Vec<Value> = legs
                    .iter()
                    .enumerate()
                    .map(|(i, rank)| {
                        json!({"rank_by": rank, "limit": leg_limit,
                               "include_attributes": if i == 0 { first } else { second }})
                    })
                    .collect();
                let body = json!({"queries": queries, "rerank_by": ["RRF"], "limit": limit, "offset": offset});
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
                let rows = fast.results.as_ref().unwrap()[0].rows.as_ref().unwrap();
                assert!(!rows.is_empty(), "{name} {body}");
            }
        }
    }
}
