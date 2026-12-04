//! Round HB1: a hybrid whose text leg is a boosted two-field BM25 that matches nothing answers
//! like the exhaustive path.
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
    let mut r = json!({"id": id, "title": format!("w{}", id % 3), "text": format!("w{} w{}", id % 5, id % 7),
        "n": id % 5, "vector": [(id % 11) as f32 / 10.0 + 0.1, (id % 13) as f32 / 10.0, 0.3, 0.2]});
    if !id.is_multiple_of(7) {
        r["p"] = json!((id * 37) % 389);
    }
    r
}

async fn run(segments: u64, per: u64, tail: bool, rank: Value, ann_filter: bool, leg_alone: bool) {
    let e = node().await;
    let schema = json!({
        "title": {"type": "string", "full_text_search": true},
        "text": {"type": "string", "full_text_search": true},
        "vector": {"type": "[4]f32", "ann": {"distance_metric": "cosine_distance"}},
        "n": {"type": "uint"}, "p": {"type": "uint"}});
    for s in 0..segments {
        let mut body = json!({"schema": schema, "upsert_rows": (s*per..(s+1)*per).map(row).collect::<Vec<_>>()});
        if s == 0 {
            body["distance_metric"] = json!("cosine_distance");
        }
        e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
            .await
            .unwrap();
        e.index_namespace("t", true).await.unwrap();
    }
    if tail {
        let b =
            json!({"upsert_rows": (segments*per..segments*per+60).map(row).collect::<Vec<_>>()});
        e.write("t", serde_json::from_value::<WriteRequest>(b).unwrap())
            .await
            .unwrap();
    }
    let mut text = json!({"filters": ["n", "Lt", 2], "limit": 10, "rank_by": rank});
    let mut near = json!({"rank_by": ["vector", "ANN", [0.5, 0.1, 0.3, 0.2]], "limit": 10});
    if ann_filter {
        near["filters"] = json!(["n", "Lt", 2]);
    }
    text["include_attributes"] = json!(["id"]);
    if leg_alone {
        let body = text.clone();
        let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
        let fast = e.query("t", q.clone()).await.unwrap();
        let slow = e.query_exhaustive("t", q).await.unwrap();
        assert_eq!(
            serde_json::to_string(&fast.result).unwrap(),
            serde_json::to_string(&slow.result).unwrap(),
            "alone {body}"
        );
        return;
    }
    let body =
        json!({"queries": [text, near], "rerank_by": ["RRF", {"rank_constant": 60}], "limit": 50});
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
    assert_eq!(s(&fast), s(&slow), "{body}");
}

fn boosted(text: &str) -> Value {
    json!([
        "Sum",
        [
            ["Sum", [["title", "BM25", text], ["text", "BM25", text]]],
            ["Product", 0.5, ["Attribute", "p"]]
        ]
    ])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boosted_absent_leg_in_hybrid() {
    run(5, 220, true, boosted("absent"), false, false).await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boosted_absent_leg_small() {
    run(1, 40, false, boosted("absent"), false, false).await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boosted_present_leg_in_hybrid() {
    run(5, 220, true, boosted("w1 w2"), false, false).await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn attribute_only_leg_in_hybrid() {
    run(
        5,
        220,
        true,
        json!(["Product", 0.5, ["Attribute", "p"]]),
        true,
        false,
    )
    .await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plain_absent_leg_in_hybrid() {
    run(
        5,
        220,
        true,
        json!(["title", "BM25", "absent"]),
        true,
        false,
    )
    .await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boosted_absent_leg_alone_small() {
    run(1, 40, false, boosted("absent"), false, true).await;
}
