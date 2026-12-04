//! A boosted `Sum` stops at the first window whose bound is below the `k`th total. This test builds a
//! segment where the winner's window has a bound a hair (1e-7, relative) above the `k`th total, so a
//! bound that is too tight skips it and changes the answer. The first 16 windows open as one batch
//! before any floor exists, so the corpus has more windows than that and the winner sits in the last
//! one. (Rows of a segment are in ID order, so a window that only ties the floor never holds a winner
//! by ID: ties cannot be tested within one segment.) Its own test binary, so no other test moves
//! the process-wide window counters.
#[path = "common/shapes.rs"]
mod common;
use common::*;
use serde_json::{Value, json};

const WINDOW: u64 = 128;

fn ids(result: &bf_types::SingleQueryResult) -> Vec<Value> {
    result
        .rows
        .as_ref()
        .unwrap()
        .iter()
        .map(|r| r["id"].clone())
        .collect()
}

/// Windows 0 to 15 each hold a row with a big text score and no boost (which sets the window's
/// bound) and a row with a small text score and the top boost (which sets the floor). Window 16
/// holds one row with the same small text score and a boost 1e-7 (relative) higher (10,000,001
/// against 10,000,000, weighted 5e-6). Its bound is its own total plus the text index's rounding
/// allowance, a hair above the floor and below every other window's bound, so it opens last, and a
/// bound shrunk by even 1e-6 would skip it.
#[tokio::test]
async fn a_window_whose_bound_sits_just_above_the_kth_total_is_opened() {
    let e = node().await;
    let mut docs = Vec::new();
    for w in 0..17u64 {
        for j in 0..WINDOW {
            let id = w * WINDOW + j;
            docs.push(match (w, j) {
                (16, 0) => json!({"id": id, "text": "alpha", "m": 10000001}),
                (16, _) => json!({"id": id, "text": "filler", "m": 0}),
                (_, 0) => json!({"id": id, "text": "alpha alpha alpha", "m": 0}),
                (_, 1) => json!({"id": id, "text": "alpha", "m": 10000000}),
                _ => json!({"id": id, "text": "filler", "m": 0}),
            });
        }
    }
    write(
        &e,
        json!({"schema":{"text":{"type":"string","full_text_search":true},
            "m":{"type":"uint","filterable":false}}, "upsert_rows": docs}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    let rank = json!([
        "Sum",
        [clause("alpha"), ["Product", 0.000005, ["Attribute", "m"]]]
    ]);
    let before = bf_engine::boost_outcomes();
    let q = json!({"rank_by": rank, "top_k": 1});
    identical(&e, q.clone(), "one window just above the floor").await;
    let after = bf_engine::boost_outcomes();
    assert!(after.segments > before.segments, "{before:?} {after:?}");
    let answer = e
        .query("t", serde_json::from_value(q).unwrap())
        .await
        .unwrap();
    assert_eq!(ids(&answer.result), [json!(16 * WINDOW)]);
}
