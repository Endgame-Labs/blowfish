//! Round H2b: a segment that panics in the middle of a staged text round fails the query with
//! an error promptly. The other segments wait at barriers for it, so a barrier that only
//! counted arrivals would hold them (and the query's permit and threads) forever.
use bf_engine::{Engine, EngineConfig, SumSchedule, sum_outcomes};
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use serde_json::{Value, json};
use std::time::Duration;

async fn namespace(schedule: SumSchedule) -> Engine {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let e = Engine::with_config(
        store,
        EngineConfig {
            sum_schedule: schedule,
            indexing: false,
            retention: Duration::ZERO,
            compaction_segments: 64,
            ..Default::default()
        },
    );
    for start in [0u64, 200, 400, 600] {
        let rows: Vec<Value> = (start..start + 200)
            .map(|id| {
                json!({"id": id, "title": format!("w{} w{}", id % 7, id % 3),
                    "text": format!("w{} w{} w{} w1", id % 11, id % 5, id % 13)})
            })
            .collect();
        let body = json!({"schema": {"title": {"type": "string", "full_text_search": true},
                "text": {"type": "string", "full_text_search": true}},
            "upsert_rows": rows});
        e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
            .await
            .unwrap();
        e.index_namespace("t", true).await.unwrap();
    }
    e
}

fn request() -> QueryRequest {
    serde_json::from_value(json!({"rank_by": ["Sum", [["title", "BM25", "w1 w2"],
        ["text", "BM25", "w1 w3"]]], "top_k": 10, "include_attributes": ["id"]}))
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_panicking_share_fails_the_query_instead_of_hanging() {
    for schedule in [SumSchedule::Parallel, SumSchedule::Sequential] {
        let e = namespace(schedule).await;
        // The query works first, and runs a staged round.
        let before = sum_outcomes().staged_rounds;
        let good = e.query("t", request()).await.unwrap();
        assert!(sum_outcomes().staged_rounds > before, "no staged round ran");

        bf_engine::panic_in_staged_rounds(true);
        let started = std::time::Instant::now();
        let result = tokio::time::timeout(Duration::from_secs(20), e.query("t", request())).await;
        let result = result.expect("the query hung after a share panicked");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{schedule:?}: took {:?}",
            started.elapsed()
        );
        assert!(result.is_err(), "{schedule:?}: the query returned rows");

        bf_engine::panic_in_staged_rounds(false);
        // The engine still answers the same query afterwards.
        let again = e.query("t", request()).await.unwrap();
        assert_eq!(
            serde_json::to_string(&good.result).unwrap(),
            serde_json::to_string(&again.result).unwrap()
        );
    }
}
