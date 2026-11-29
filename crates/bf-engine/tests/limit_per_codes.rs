//! `limit.per` over filterable scalar attributes groups rows by a tuple of integer codes (the filter
//! dictionaries, inverted once per segment); every other attribute reads the column. Both must match
//! the full scorer: string and integer groups, rows with a null or missing value (one group),
//! arrays and non-filterable attributes (the column path), two attributes (tuples of codes, a direct table and a map), and every page shape,
//! across segments, a WAL tail, and a reindex.
#[path = "common/shapes.rs"]
mod common;
use common::*;
use serde_json::{Value, json};

fn rows(ids: std::ops::Range<u64>) -> Vec<Value> {
    ids.rev()
        .map(|id| {
            let mut row = json!({"id": id, "text": text(id), "n": id % 5, "wide": id % 300, "wider": id % 281,
                "plain": format!("p{}", id % 3), "tags": [format!("t{}", id % 2), format!("t{}", id % 7)]});
            // A string group with missing and null values.
            match id % 6 {
                0 | 1 => row["cat"] = json!(["red", "green", "blue"][(id % 3) as usize]),
                2 => row["cat"] = Value::Null,
                _ => {}
            }
            row
        })
        .collect()
}
async fn compare_all(e: &bf_engine::Engine, tag: &str) {
    for rank in [
        clause("red fox"),
        clause("wolf owl"),
        clause("blue bird green cat"),
    ] {
        for attributes in [
            vec!["cat"],
            vec!["n"],
            vec!["plain"],
            vec!["tags"],
            vec!["cat", "n"],
            vec!["n", "cat"],
            vec!["cat", "n", "cat"],
            // A plain attribute has no codes: the column path.
            vec!["cat", "plain"],
            // Two columns of 300 and 281 values: 84,300 tuples, over the direct table's size.
            vec!["wide", "wider"],
        ] {
            for (total, per, offset) in [(10, 1, 0), (10, 2, 3), (30, 3, 0), (5, 1, 4)] {
                let q = json!({"rank_by": rank, "limit": {"total": total,
                    "per": {"attributes": attributes, "limit": per}}, "offset": offset,
                    "include_attributes": ["cat", "n"]});
                identical(
                    e,
                    q,
                    &format!("{tag} {rank} per {attributes:?} {total}/{per}+{offset}"),
                )
                .await;
            }
        }
    }
}
#[tokio::test]
async fn limit_per_by_group_code_matches_full_scoring() {
    let e = node().await;
    write(
        &e,
        json!({"schema": {"text": {"type": "string", "full_text_search": true},
            "n": {"type": "uint", "filterable": true}, "wide": {"type": "uint", "filterable": true},
            "wider": {"type": "uint", "filterable": true}, "cat": {"type": "string", "filterable": true},
            "plain": {"type": "string", "filterable": false},
            "tags": {"type": "[]string", "filterable": true}},
            "upsert_rows": rows(0..400)}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(&e, json!({"upsert_rows": rows(400..700)})).await;
    e.index_namespace("t", true).await.unwrap();
    compare_all(&e, "segments").await;
    write(
        &e,
        json!({"patch_rows": [{"id": 0, "cat": "gold"}, {"id": 5, "cat": null}, {"id": 77, "text": "red fox wolf"}],
            "deletes": [1, 2, 9, 13, 64, 501],
            "upsert_rows": rows(700..760)}),
    )
    .await;
    compare_all(&e, "tail").await;
    e.index_namespace("t", true).await.unwrap();
    compare_all(&e, "reindexed").await;
}

/// More matching rows than the first bounded search reads, with one group whose rows all score far
/// below the rest: the search must widen until that group is full, and a group that only has
/// low-scoring rows (or none that match) must still come out right.
#[tokio::test]
async fn bounded_group_search_widens_until_every_group_is_full() {
    let rows = |ids: std::ops::Range<u64>| -> Vec<Value> {
        ids.map(|id| {
            let g = id % 7;
            // Group 6 pads its text, so BM25 ranks it below every other group; group 5 never
            // matches "common"; ties are everywhere (two texts per group).
            let words = match g {
                6 => format!("common {}", "pad ".repeat(60)),
                5 => "unrelated words".to_string(),
                _ => format!(
                    "common {}",
                    if id % 2 == 0 { "alpha" } else { "alpha beta" }
                ),
            };
            json!({"id": id, "text": words, "g": g, "h": id % 3})
        })
        .collect()
    };
    let e = node().await;
    write(
        &e,
        json!({"schema": {"text": {"type": "string", "full_text_search": true},
            "g": {"type": "uint", "filterable": true}, "h": {"type": "uint", "filterable": true}},
            "upsert_rows": rows(0..2800)}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(
        &e,
        json!({"upsert_rows": rows(2800..3600), "deletes": [6, 13, 20, 4000]}),
    )
    .await;
    for phase in ["segments", "reindexed"] {
        for query in ["common", "common alpha", "alpha beta", "pad"] {
            for attributes in [vec!["g"], vec!["h"], vec!["g", "h"]] {
                for (total, per, offset) in [(10, 1, 0), (10, 3, 2), (4, 2, 0)] {
                    let q = json!({"rank_by": clause(query), "limit": {"total": total,
                        "per": {"attributes": attributes, "limit": per}}, "offset": offset,
                        "include_attributes": ["g"]});
                    identical(
                        &e,
                        q,
                        &format!("{phase} {query} per {attributes:?} {total}/{per}+{offset}"),
                    )
                    .await;
                }
            }
        }
        e.index_namespace("t", true).await.unwrap();
    }
}

/// A page that only a few groups of one segment can fill ends that segment's search early, while
/// other segments hold better rows of the same groups (displacing its winners) and a group's next
/// row sits far below its cut. Four segments with different score profiles per group, many ties,
/// skewed groups (group 0 holds half the rows), and every page shape against the full scorer.
#[tokio::test]
async fn grouped_search_stops_early_across_segments_with_displacement() {
    let rows = |ids: std::ops::Range<u64>| -> Vec<Value> {
        ids.map(|id| {
            // Skewed: half the rows are in group 0, the rest spread over 1 to 19.
            let h = (id * 2654435761) % 1000;
            let g = if h % 2 == 0 { 0 } else { 1 + (h / 2) % 19 };
            // The segment (by id range) and the group decide how often the query word repeats, so
            // a group's best rows are in different segments and scores tie in bunches. Groups 1 to
            // 8 are the high scorers: a first search sees eight groups, short of a page of ten.
            let seg = id / 700;
            let reps = match g {
                1..=8 => 5 + ((h / 7 + seg) % 2) as usize,
                0 => 1 + ((h / 7 + seg) % 6) as usize,
                _ => 1 + ((h / 7 + g) % 3) as usize,
            };
            let text = format!(
                "{} {}",
                "needle ".repeat(reps),
                "filler ".repeat((h % 9) as usize)
            );
            json!({"id": id, "text": text, "g": g, "h": id % 3})
        })
        .collect()
    };
    let e = node().await;
    let schema = json!({"text": {"type": "string", "full_text_search": true},
        "g": {"type": "uint", "filterable": true}, "h": {"type": "uint", "filterable": true}});
    write(&e, json!({"schema": schema, "upsert_rows": rows(0..700)})).await;
    e.index_namespace("t", true).await.unwrap();
    for start in [700, 1400, 2100] {
        write(&e, json!({"upsert_rows": rows(start..start + 700)})).await;
        e.index_namespace("t", true).await.unwrap();
    }
    write(
        &e,
        json!({"deletes": [3, 4, 700, 1405, 2102], "upsert_rows": rows(2800..2900),
            "patch_rows": [{"id": 5, "g": 3}, {"id": 710, "g": 0}]}),
    )
    .await;
    for phase in ["segments and tail", "reindexed"] {
        for query in ["needle", "needle filler", "filler"] {
            for attributes in [vec!["g"], vec!["h"], vec!["g", "h"]] {
                for (total, per, offset) in [
                    (1, 1, 0),
                    (10, 1, 0),
                    (10, 2, 3),
                    (25, 3, 0),
                    (5, 1, 14),
                    (60, 2, 0),
                ] {
                    let q = json!({"rank_by": clause(query), "limit": {"total": total,
                        "per": {"attributes": attributes, "limit": per}}, "offset": offset,
                        "include_attributes": ["g"]});
                    identical(
                        &e,
                        q,
                        &format!("{phase} {query} per {attributes:?} {total}/{per}+{offset}"),
                    )
                    .await;
                }
            }
        }
        e.index_namespace("t", true).await.unwrap();
    }
}
