//! A `Sum` of BM25 clauses alone, asked for IDs only, hydrates its winners without attribute columns
//! (and, for a consecutive ID run, without reading the documents file). The answer must equal the
//! full-scoring one, and a request that asks for attributes or adds a bonus must still return them.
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
async fn write(e: &Engine, body: Value) {
    e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
fn rows(ids: impl Iterator<Item = u64>) -> Vec<Value> {
    ids.map(|id| {
        let a = ["red", "blue", "green", "gold"][(id % 4) as usize];
        let b = ["fox", "bird", "cat"][(id / 4 % 3) as usize];
        json!({"id": id, "title": format!("{a} {b}"), "text": format!("{b} {a} wolf {}", id % 7), "n": id % 5})
    })
    .collect()
}
async fn run(e: &Engine, q: Value) -> Value {
    let q: QueryRequest = serde_json::from_value(q).unwrap();
    serde_json::to_value(e.query("t", q).await.unwrap().result).unwrap()
}
async fn exhaustive(e: &Engine, q: Value) -> Value {
    let q: QueryRequest = serde_json::from_value(q).unwrap();
    serde_json::to_value(e.query_exhaustive("t", q).await.unwrap().result).unwrap()
}
fn sum() -> Value {
    json!([
        "Sum",
        [["title", "BM25", "red fox"], ["text", "BM25", "fox wolf"]]
    ])
}

#[tokio::test]
async fn id_only_sum_of_text_matches_full_scoring_and_carries_only_ids() {
    let e = node().await;
    write(
        &e,
        json!({"schema": {"title": {"type":"string","full_text_search":true},
                          "text": {"type":"string","full_text_search":true},
                          "n": {"type":"uint"}},
               "upsert_rows": rows(0..400)}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(&e, json!({"upsert_rows": rows(400..700)})).await;
    e.index_namespace("t", true).await.unwrap();
    for include in [json!(["id"]), json!(false)] {
        for k in [1, 10, 50] {
            let q = json!({"rank_by": sum(), "top_k": k, "include_attributes": include});
            let fast = run(&e, q.clone()).await;
            assert_eq!(fast, exhaustive(&e, q).await, "k={k} include={include}");
            for row in fast["rows"].as_array().unwrap() {
                let keys: Vec<_> = row.as_object().unwrap().keys().cloned().collect();
                assert!(
                    keys.iter().all(|key| key == "id" || key == "$dist"),
                    "{keys:?}"
                );
            }
        }
    }
    // Attributes asked for, or a bonus on an attribute, still hydrate their columns.
    for q in [
        json!({"rank_by": sum(), "top_k": 10, "include_attributes": ["title", "n"]}),
        json!({"rank_by": ["Sum", [["title","BM25","red fox"], ["Product", 0.5, ["Attribute", "n"]]]],
               "top_k": 10, "include_attributes": ["id"]}),
    ] {
        assert_eq!(
            run(&e, q.clone()).await,
            exhaustive(&e, q.clone()).await,
            "{q}"
        );
    }
    let rows = run(
        &e,
        json!({"rank_by": sum(), "top_k": 5, "include_attributes": ["title", "n"]}),
    )
    .await;
    assert!(rows["rows"][0].get("title").is_some() && rows["rows"][0].get("n").is_some());
}
