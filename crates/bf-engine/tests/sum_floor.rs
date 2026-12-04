//! The expensive clause of a staged two-clause `Sum` is searched above the largest floor whose bound
//! stays below the lower bound the cheap lists give (`SharedRound::dear_floor`). A floor above that
//! can never return a wrong answer (the acceptance test still bounds every row the lists leave out
//! by the floors actually in force), but it makes the acceptance test fail at the first list
//! length, so the query pays another round or the full scorer. This test builds a corpus where the
//! exact floor proves the answer at the first list length, so a floor even 1e-6 too high is caught
//! by the outcome counters. Its own test binary, so no other test moves the process-wide counters.
use bf_engine::{Engine, EngineConfig, SumSchedule, sum_outcomes};
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use serde_json::{Value, json};
use std::time::Duration;

async fn node(schedule: SumSchedule) -> Engine {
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
            sum_schedule: schedule,
            ..Default::default()
        },
    )
}

async fn write(e: &Engine, rows: Vec<Value>) {
    let body = json!({"schema": {
        "title": {"type": "string", "full_text_search": true},
        "text": {"type": "string", "full_text_search": true}},
        "upsert_rows": rows});
    e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
    e.index_namespace("t", true).await.unwrap();
}

/// More cheap-clause matches than the first list (1,024 rows at `top_k` 10), in one segment, then
/// ten rows that match both clauses in a second. The ten are the top ten and tie in score, so the
/// `k`th total is the lower bound the floor is derived from, and no row of the dear clause lies
/// above that floor but the ten.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_dear_floor_lets_the_first_list_prove_the_answer() {
    for schedule in [SumSchedule::Parallel, SumSchedule::Sequential] {
        let e = node(schedule).await;
        write(
            &e,
            (0..8000u64)
                .map(|id| {
                    // One in five matches the cheap clause, at lengths from 1 to 8 words.
                    let pad = " p".repeat((id / 5 % 8) as usize);
                    let word = if id % 5 == 0 { "a" } else { "x" };
                    json!({"id": id, "title": format!("{word}{pad}"), "text": "z ".repeat(20)})
                })
                .collect(),
        )
        .await;
        write(
            &e,
            (5000..5010u64)
                .map(|id| json!({"id": id, "title": "a", "text": format!("b{}", " z".repeat(19))}))
                .collect(),
        )
        .await;
        let rank = json!(["Sum", [["title", "BM25", "a"], ["text", "BM25", "b"]]]);
        let q: QueryRequest =
            serde_json::from_value(json!({"rank_by": rank, "top_k": 10})).unwrap();
        let before = sum_outcomes();
        let fast = serde_json::to_string(&e.query("t", q.clone()).await.unwrap().result).unwrap();
        let after = sum_outcomes();
        let full =
            serde_json::to_string(&e.query_exhaustive("t", q).await.unwrap().result).unwrap();
        assert_eq!(fast, full, "{schedule:?}");
        assert!(
            after.staged_rounds > before.staged_rounds,
            "{schedule:?}: not staged"
        );
        assert!(
            after.first > before.first,
            "{schedule:?}: {before:?} {after:?}"
        );
        assert_eq!(
            after.grown, before.grown,
            "{schedule:?}: {before:?} {after:?}"
        );
        assert_eq!(
            after.fallback, before.fallback,
            "{schedule:?}: {before:?} {after:?}"
        );
    }
}
