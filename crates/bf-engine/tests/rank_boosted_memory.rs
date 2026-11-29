//! A weight sweep's shared window scores scale with the windows in flight, not with the namespace:
//! the bytes alive at once stay small over many segments, and none remain when the request ends.
#[path = "common/shapes.rs"]
mod common;
use common::*;
use serde_json::json;

#[tokio::test]
async fn weight_sweep_score_memory_stays_bounded_over_many_segments() {
    let e = node().await;
    // 50 segments of 3,000 rows each: 23 windows a segment, 150,000 rows in all.
    for s in 0..50u64 {
        let mut body = json!({"upsert_rows": batch_with(s * 3000..(s + 1) * 3000, varied)});
        if s == 0 {
            body["schema"] = json!({"text":{"type":"string","full_text_search":true},
                "m":{"type":"uint","filterable":false}});
        }
        write(&e, body).await;
        e.index_namespace("t", true).await.unwrap();
    }
    let sub = |w: f64| {
        json!({"rank_by": ["Sum", [clause("w1 w2 w3"), ["Product", w, ["Attribute", "m"]]]],
            "top_k": 10})
    };
    let request: bf_types::QueryRequest =
        serde_json::from_value(json!({"queries": [sub(0.05), sub(0.5), sub(5.0), sub(40.0)]}))
            .unwrap();
    let (before, reused) = (
        bf_engine::shared_score_bytes(),
        bf_engine::boost_outcomes().reused,
    );
    bf_engine::reset_shared_score_peak();
    e.query("t", request).await.unwrap();
    let peak = bf_engine::shared_score_peak_bytes() - before;
    assert!(
        bf_engine::boost_outcomes().reused > reused,
        "the sweep must share"
    );
    assert_eq!(
        bf_engine::shared_score_bytes(),
        before,
        "scores outlived the request"
    );
    // Every row held densely would be 600,000 bytes; the windows in flight are far fewer.
    eprintln!("peak shared score bytes: {peak}");
    assert!(peak < 200_000, "peak {peak} bytes");
}
