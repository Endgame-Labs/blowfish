//! `Sum(BM25, boost of one attribute)` where some rows hold no value: a missing value reads as 0 (as
//! `Attribute` reads it), so the segment keeps the boosted path. These tests hold it to full scoring
//! (`query_exhaustive`, scores included) at one missing value per segment, half missing, nine in ten
//! missing, and none present (a column the segments lack), with negative integers, a constant in the
//! boost (so rows that match no text still rank), attributes overwritten, deleted from a row, and
//! whole rows deleted, in two segments and a WAL tail and after a reindex.
#[path = "common/shapes.rs"]
mod common;
use common::*;
use serde_json::{Value, json};

fn doc(id: u64, text: fn(u64) -> String, present: fn(u64) -> bool) -> Value {
    let mut row = json!({"id": id, "text": text(id), "n": id % 5});
    if present(id) {
        row["m"] = json!((id * 37) % 101);
        row["g"] = json!((id * 7 % 41) as i64 - 20);
    }
    row
}

fn rows(
    ids: std::ops::Range<u64>,
    text: fn(u64) -> String,
    present: fn(u64) -> bool,
) -> Vec<Value> {
    ids.rev().map(|id| doc(id, text, present)).collect()
}

fn shapes(a: &str, b: &str) -> Vec<(&'static str, Value)> {
    let (ca, cb) = (clause(a), clause(b));
    vec![
        ("bare", json!(["Sum", [ca, ["Attribute", "m"]]])),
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
            "two clauses",
            json!([
                "Sum",
                [["Sum", [ca, cb]], ["Product", 0.2, ["Attribute", "m"]]]
            ]),
        ),
        (
            "negative ints",
            json!(["Sum", [ca, ["Max", [["Attribute", "g"], -50]]]]),
        ),
        (
            "negative ints weight",
            json!([
                "Sum",
                [ca, ["Product", 0.3, ["Max", [["Attribute", "g"], -100]]]]
            ]),
        ),
        (
            "float column that is absent",
            json!(["Sum", [ca, ["Max", [["Attribute", "q"], 0]]]]),
        ),
        (
            "saturated",
            json!(["Sum", [ca, ["Product", 8.0, ["Saturate", ["Attribute", "m"], {"midpoint": 30}]]]]),
        ),
        (
            "max with a constant",
            json!(["Sum", [ca, ["Max", [["Attribute", "m"], 50]]]]),
        ),
        // A constant lifts rows with no text match and no value: they rank by it.
        (
            "constant in the boost",
            json!([
                "Sum",
                [ca, ["Sum", [["Product", 0.1, ["Attribute", "m"]], 3]]]
            ]),
        ),
        (
            "product of sum",
            json!(["Product", 2.0, ["Sum", [ca, ["Attribute", "m"]]]]),
        ),
    ]
}

async fn compare(e: &bf_engine::Engine, tag: &str) {
    for (a, b) in [
        ("red fox", "blue bird"),
        ("wolf", "green cat owl"),
        ("w3 w9", "w1 w40"),
    ] {
        for (name, rank) in shapes(a, b) {
            for (k, offset) in [(1, 0), (10, 3), (100, 0), (10, 70)] {
                let mut q = json!({"rank_by": rank, "top_k": k, "offset": offset,
                    "include_attributes": ["m", "g"]});
                if k == 10 {
                    q["filters"] = json!(["n", "NotEq", 0]);
                }
                identical(e, q, &format!("{tag} {name} {a}|{b} k={k} off={offset}")).await;
            }
        }
    }
}

async fn scenario(present: fn(u64) -> bool, text: fn(u64) -> String, expect_boosted: bool) {
    let e = node().await;
    write(
        &e,
        json!({"schema":{"text":{"type":"string","full_text_search":true},
            "q":{"type":"float","filterable":false},"m":{"type":"uint","filterable":false},
            "g":{"type":"int","filterable":false},"n":{"type":"uint","filterable":true}},
            "upsert_rows": rows(0..2000, text, present)}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(&e, json!({"upsert_rows": rows(2000..3000, text, present)})).await;
    e.index_namespace("t", true).await.unwrap();
    let before = bf_engine::boost_outcomes();
    compare(&e, "segments").await;
    write(
        &e,
        json!({
            // Overwrite values, remove the attribute from some rows, and give it to rows that had none.
            "patch_rows": [{"id": 5, "m": 90, "g": -7}, {"id": 77, "m": null, "g": null},
                {"id": 100, "m": 3}, {"id": 700, "m": null}, {"id": 1203, "m": 100, "g": 20},
                {"id": 2500, "m": null, "g": null}, {"id": 2501, "m": 95}],
            "deletes": [1, 2, 9, 13, 64, 501, 600, 1200, 2100],
            "upsert_rows": rows(3000..3060, text, present),
        }),
    )
    .await;
    compare(&e, "tail").await;
    e.index_namespace("t", true).await.unwrap();
    compare(&e, "reindexed").await;
    let after = bf_engine::boost_outcomes();
    assert_eq!(
        after.segments > before.segments,
        expect_boosted,
        "{before:?} {after:?}"
    );
}

#[tokio::test]
async fn one_missing_value_per_segment() {
    scenario(|id| id != 321 && id != 2222, text, true).await;
    scenario(|id| id != 321 && id != 2222, varied, true).await;
}
#[tokio::test]
async fn half_missing() {
    scenario(|id| id % 2 == 0, text, true).await;
    scenario(|id| id % 2 == 0, varied, true).await;
}
#[tokio::test]
async fn nine_in_ten_missing() {
    scenario(|id| id % 10 == 3, text, true).await;
    scenario(|id| id % 10 == 3, varied, true).await;
}
#[tokio::test]
async fn whole_windows_missing() {
    // Runs of 300 rows with and without a value: some windows hold none, some all.
    scenario(|id| id / 300 % 2 == 0, varied, true).await;
}
#[tokio::test]
async fn no_value_anywhere() {
    scenario(|_| false, varied, true).await;
}
