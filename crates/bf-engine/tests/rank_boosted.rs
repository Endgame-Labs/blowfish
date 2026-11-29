//! `Sum(BM25, boost of one non-filterable attribute)` opens only the text windows that can reach the
//! `k`th total. These tests hold the shapes to full scoring (`query_exhaustive`, scores included) on
//! attributes with no filter dictionary (`m` is a uint and `q` a float, so no stream can help), across
//! segments, a WAL tail with overwrites and deletes, and a reindex, with filters and offsets, on a
//! tie-heavy corpus and a varied one, and check that the boosted path answered and answered.
#[path = "common/shapes.rs"]
mod common;
use common::*;
use serde_json::{Value, json};

fn shapes(a: &str, b: &str) -> Vec<(&'static str, Value)> {
    let (ca, cb) = (clause(a), clause(b));
    let float = json!(["Max", [["Attribute", "q"], 0]]);
    vec![
        ("bare", json!(["Sum", [ca, ["Attribute", "m"]]])),
        ("bare first", json!(["Sum", [["Attribute", "m"], ca]])),
        (
            "small weight",
            json!(["Sum", [ca, ["Product", 0.05, ["Attribute", "m"]]]]),
        ),
        (
            "weight",
            json!(["Sum", [ca, ["Product", 0.5, ["Attribute", "m"]]]]),
        ),
        (
            "big weight",
            json!(["Sum", [ca, ["Product", 40.0, ["Attribute", "m"]]]]),
        ),
        (
            "zero weight",
            json!(["Sum", [ca, ["Product", 0.0, ["Attribute", "m"]]]]),
        ),
        (
            "float",
            json!(["Sum", [ca, ["Product", 0.1, float.clone()]]]),
        ),
        (
            "float two clauses",
            json!(["Sum", [["Sum", [ca, cb]], ["Product", 0.1, float.clone()]]]),
        ),
        (
            "saturated",
            json!(["Sum", [ca, ["Product", 8.0, ["Saturate", ["Attribute", "m"], {"midpoint": 30}]]]]),
        ),
        (
            "max of attributes",
            json!(["Sum", [ca, ["Max", [["Attribute", "m"], 50]]]]),
        ),
        (
            "product of sum",
            json!(["Product", 2.0, ["Sum", [ca, ["Attribute", "m"]]]]),
        ),
    ]
}

async fn compare(e: &bf_engine::Engine, tag: &str, sets: &[(&str, &str)]) {
    for (a, b) in sets {
        for (name, rank) in shapes(a, b) {
            for (k, offset) in [(1, 0), (10, 3), (100, 0), (10, 70)] {
                let mut q = json!({"rank_by": rank, "top_k": k, "offset": offset,
                    "include_attributes": ["m", "q"]});
                if k == 10 {
                    q["filters"] = json!(["n", "NotEq", 0]);
                }
                identical(e, q, &format!("{tag} {name} {a}|{b} k={k} off={offset}")).await;
            }
        }
    }
}

async fn run(e: &bf_engine::Engine, sets: &[(&str, &str)], f: fn(u64) -> String) {
    compare(e, "segments", sets).await;
    write(
        e,
        json!({
            "patch_rows": [{"id": 0, "text": "plain"}, {"id": 5, "text": "red fox red fox wolf w3 w3 w3"},
                {"id": 77, "text": "blue bird w9 w9", "q": 99.5}, {"id": 100, "text": "nothing"}],
            "deletes": [1, 2, 9, 13, 64, 501, 600, 1200, 2100],
            "upsert_rows": batch_with(3000..3060, f),
        }),
    )
    .await;
    compare(e, "tail", sets).await;
    e.index_namespace("t", true).await.unwrap();
    compare(e, "reindexed", sets).await;
}

/// Enough rows for dozens of windows per segment.
async fn big_corpus(e: &bf_engine::Engine, f: fn(u64) -> String) {
    write(
        e,
        json!({"schema":{"text":{"type":"string","full_text_search":true},
            "q":{"type":"float","filterable":false},"m":{"type":"uint","filterable":false},
            "n":{"type":"uint","filterable":true}},
            "upsert_rows": batch_with(0..2000, f)}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(e, json!({"upsert_rows": batch_with(2000..3000, f)})).await;
    e.index_namespace("t", true).await.unwrap();
}

#[tokio::test]
async fn boosted_shapes_match_full_scoring_with_ties() {
    let e = node().await;
    big_corpus(&e, text).await;
    let before = bf_engine::boost_outcomes();
    run(&e, TIES, text).await;
    let after = bf_engine::boost_outcomes();
    assert!(after.segments > before.segments, "{before:?} {after:?}");
}
#[tokio::test]
async fn boosted_shapes_match_full_scoring_with_varied_scores() {
    let e = node().await;
    big_corpus(&e, varied).await;
    let before = bf_engine::boost_outcomes();
    run(&e, VARIED, varied).await;
    let after = bf_engine::boost_outcomes();
    assert!(after.segments > before.segments, "{before:?} {after:?}");
}

/// A sweep of weights in one multi-query shares its text work (window bounds and scored windows),
/// and every subquery still answers as its own full scoring does.
async fn compare_sweeps(e: &bf_engine::Engine, tag: &str, sets: &[(&str, &str)]) {
    let weight = |w: f64| json!(["Product", w, ["Attribute", "m"]]);
    for (a, b) in sets {
        let (ca, cb) = (clause(a), clause(b));
        let sub = |rank: Value, k: u64, offset: u64, filtered: bool| {
            let mut q = json!({"rank_by": rank, "top_k": k, "offset": offset, "include_attributes": ["m", "q"]});
            if filtered {
                q["filters"] = json!(["n", "NotEq", 0]);
            }
            q
        };
        let sum = |c: &Value, w: f64| json!(["Sum", [c.clone(), weight(w)]]);
        let bundles = vec![
            // The same clause, only the weight differs.
            vec![
                sub(sum(&ca, 0.2), 10, 0, false),
                sub(sum(&ca, 5.0), 10, 0, false),
            ],
            vec![
                sub(sum(&ca, 0.05), 10, 3, true),
                sub(sum(&ca, 0.5), 10, 3, true),
                sub(sum(&ca, 40.0), 10, 3, true),
                sub(sum(&ca, 0.0), 10, 3, true),
            ],
            // Different page sizes, a bare attribute, a nest, and a plain clause among them.
            vec![
                sub(sum(&ca, 0.5), 1, 0, false),
                sub(
                    json!(["Sum", [ca.clone(), ["Attribute", "m"]]]),
                    100,
                    0,
                    false,
                ),
                sub(
                    json!(["Sum", [ca.clone(), ["Product", 8.0, ["Saturate", ["Attribute", "m"], {"midpoint": 30}]]]]),
                    10,
                    70,
                    false,
                ),
                sub(ca.clone(), 10, 0, false),
            ],
            // Other filters and another clause do not share with these, and must not mix.
            vec![
                sub(sum(&ca, 0.5), 10, 0, false),
                sub(sum(&ca, 0.5), 10, 0, true),
                sub(sum(&cb, 0.5), 10, 0, false),
                sub(sum(&ca, 3.0), 10, 0, true),
            ],
        ];
        for (i, bundle) in bundles.into_iter().enumerate() {
            let request: bf_types::QueryRequest =
                serde_json::from_value(json!({"queries": bundle})).unwrap();
            let got = e.query("t", request).await.unwrap().results.unwrap();
            assert_eq!(got.len(), bundle.len());
            for (j, (got, q)) in got.iter().zip(&bundle).enumerate() {
                let q: bf_types::QueryRequest = serde_json::from_value(q.clone()).unwrap();
                let full = e.query_exhaustive("t", q).await.unwrap().result;
                assert_eq!(
                    serde_json::to_string(got).unwrap(),
                    serde_json::to_string(&full).unwrap(),
                    "{tag} {a}|{b} bundle {i} query {j}"
                );
            }
        }
    }
}
async fn run_sweeps(e: &bf_engine::Engine, sets: &[(&str, &str)], f: fn(u64) -> String) {
    compare_sweeps(e, "segments", sets).await;
    write(
        e,
        json!({
            "patch_rows": [{"id": 0, "text": "plain"}, {"id": 5, "text": "red fox red fox wolf w3 w3 w3"},
                {"id": 77, "text": "blue bird w9 w9", "q": 99.5}, {"id": 100, "text": "nothing"}],
            "deletes": [1, 2, 9, 13, 64, 501, 600, 1200, 2100],
            "upsert_rows": batch_with(3000..3060, f),
        }),
    )
    .await;
    compare_sweeps(e, "tail", sets).await;
    e.index_namespace("t", true).await.unwrap();
    compare_sweeps(e, "reindexed", sets).await;
}
#[tokio::test]
async fn weight_sweeps_share_text_and_match_full_scoring_with_ties() {
    let e = node().await;
    big_corpus(&e, text).await;
    let before = bf_engine::boost_outcomes();
    run_sweeps(&e, TIES, text).await;
    let after = bf_engine::boost_outcomes();
    assert!(after.reused > before.reused, "{before:?} {after:?}");
}
#[tokio::test]
async fn weight_sweeps_share_text_and_match_full_scoring_with_varied_scores() {
    let e = node().await;
    big_corpus(&e, varied).await;
    let before = bf_engine::boost_outcomes();
    run_sweeps(&e, VARIED, varied).await;
    let after = bf_engine::boost_outcomes();
    assert!(after.reused > before.reused, "{before:?} {after:?}");
}
