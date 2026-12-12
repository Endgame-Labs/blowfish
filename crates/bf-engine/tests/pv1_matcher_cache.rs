//! A filter checks one row at a time and keeps the glob or regex it compiled for the last
//! pattern, so alternating patterns, case modes, and kinds must not reuse the wrong matcher.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::{Value, json};

async fn ids(e: &Engine, filter: Value) -> Vec<u64> {
    let r = e
        .query(
            "m",
            serde_json::from_value(json!({"rank_by":["id","asc"],"top_k":100,"filters":filter}))
                .unwrap(),
        )
        .await
        .unwrap();
    serde_json::to_value(&r).unwrap()["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect()
}

#[tokio::test]
async fn alternating_patterns_never_reuse_the_wrong_matcher() {
    let e = Engine::with_config(
        Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap(),
        EngineConfig {
            indexing: false,
            ..Default::default()
        },
    );
    e.write(
        "m",
        serde_json::from_value(json!({"schema":{
            "t":{"type":"string","regex":true,"glob":true},
            "a":{"type":"[]string","glob":true}},
            "upsert_rows":[
                {"id":1,"t":"Alpha beta","a":["Alpha","x"]},
                {"id":2,"t":"alpha BETA","a":["alpha"]},
                {"id":3,"t":"gamma","a":["GAMMA","y"]},
                {"id":4,"t":"Alpha"}]}))
        .unwrap(),
    )
    .await
    .unwrap();
    // The same thread runs every question, and each one differs from the last in the pattern,
    // the case mode, or the kind, so a stale matcher would show.
    let questions = [
        (json!(["t", "Glob", "Alpha*"]), vec![1, 4]),
        (json!(["t", "IGlob", "Alpha*"]), vec![1, 2, 4]),
        (json!(["t", "Glob", "Alpha*"]), vec![1, 4]),
        (json!(["t", "Glob", "alpha*"]), vec![2]),
        (json!(["t", "NotGlob", "alpha*"]), vec![1, 3, 4]),
        (json!(["t", "NotIGlob", "alpha*"]), vec![3]),
        (json!(["t", "Regex", "^Alpha"]), vec![1, 4]),
        (json!(["t", "Regex", "(?i)^alpha"]), vec![1, 2, 4]),
        (json!(["t", "Regex", "BETA$"]), vec![2]),
        (json!(["t", "Glob", "*BETA"]), vec![2]),
        (json!(["a", "Glob", "GAMMA"]), vec![3]),
        (json!(["a", "IGlob", "gamma"]), vec![3]),
        (json!(["a", "Glob", "alpha"]), vec![2]),
        (json!(["a", "NotGlob", "alpha"]), vec![1, 3, 4]),
    ];
    for _ in 0..2 {
        for (filter, want) in &questions {
            assert_eq!(&ids(&e, filter.clone()).await, want, "{filter}");
        }
    }
}
