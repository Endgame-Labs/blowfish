//! A fused (`RRF`) multi-query request whose legs all name the same attributes reads them for the
//! fused winners only, in one by-ID query, not for every candidate of every leg. The answer must
//! equal the exhaustive one, row for row, attribute for attribute, whatever the legs rank by and
//! wherever the winners live (indexed segments or the unindexed tail).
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
    let a = ["red", "blue", "green", "gold"][(id % 4) as usize];
    let b = ["fox", "bird", "cat"][(id / 4 % 3) as usize];
    let mut r = json!({"id": id, "title": format!("{a} {b}"), "text": format!("{b} {a} wolf {}", id % 7),
        "n": id % 5, "vector": [(id % 11) as f32 / 10.0 + 0.1, (id % 13) as f32 / 10.0, 0.3, 0.2]});
    if id.is_multiple_of(6) {
        r.as_object_mut().unwrap().remove("text");
    }
    r
}
async fn write(e: &Engine, body: Value) {
    e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
fn ann() -> Value {
    json!(["vector", "ANN", [0.5, 0.1, 0.3, 0.2]])
}

#[tokio::test]
async fn fused_winners_carry_the_attributes_their_legs_name() {
    let e = node().await;
    write(
        &e,
        json!({"schema": {"title": {"type":"string","full_text_search":true},
                          "text": {"type":"string","full_text_search":true},
                          "vector": {"type":"[4]f32","ann":{"distance_metric":"cosine_distance"}},
                          "n": {"type":"uint"}},
               "distance_metric": "cosine_distance",
               "upsert_rows": (0..400).map(row).collect::<Vec<_>>()}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(
        &e,
        json!({"upsert_rows": (400..700).map(row).collect::<Vec<_>>()}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    // The unindexed tail: new rows, and an edit and a delete of indexed rows.
    write(
        &e,
        json!({"upsert_rows": (700..740).map(row).chain([json!({"id": 3, "title": "red fox", "text": "edited fox", "n": 9,
            "vector": [0.5, 0.1, 0.3, 0.2]})]).collect::<Vec<_>>(), "deletes": [4, 8]}),
    )
    .await;
    let legs = [
        (
            "bm25",
            vec![
                json!(["title", "BM25", "red fox"]),
                json!(["text", "BM25", "fox wolf"]),
            ],
        ),
        (
            "sum",
            vec![
                json!([
                    "Sum",
                    [["title", "BM25", "red fox"], ["text", "BM25", "fox wolf"]]
                ]),
                json!(["title", "BM25", "blue cat"]),
            ],
        ),
        (
            "ann",
            vec![ann(), json!(["vector", "ANN", [0.1, 0.9, 0.3, 0.2]])],
        ),
        ("hybrid", vec![json!(["title", "BM25", "red fox"]), ann()]),
    ];
    let shapes = [
        // The same names on every leg: hydrated after the fusion.
        (json!(["title", "text"]), json!(["text", "title"])),
        // Names differing only by `id` (always in the row) still hydrate after the fusion.
        (json!(["title", "n"]), json!(["n", "title", "id"])),
        (json!(["text"]), json!(["text"])),
        // Different names, or none: hydrated in the legs, as before.
        (json!(["title"]), json!(["text"])),
        (json!(["id"]), json!(["id"])),
    ];
    for (name, legs) in legs {
        for (first, second) in &shapes {
            for (leg_limit, limit, offset) in [(20, 5, 0), (20, 8, 3), (20, 60, 0), (500, 800, 0)] {
                let queries: Vec<Value> = legs
                    .iter()
                    .enumerate()
                    .map(|(i, rank)| {
                        json!({"rank_by": rank, "limit": leg_limit,
                               "include_attributes": if i == 0 { first } else { second }})
                    })
                    .collect();
                let body = json!({"queries": queries, "rerank_by": ["RRF"], "limit": limit, "offset": offset});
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
                assert_eq!(s(&fast), s(&slow), "{name} {body}");
                let rows = fast.results.as_ref().unwrap()[0].rows.as_ref().unwrap();
                assert!(!rows.is_empty(), "{name} {body}");
            }
        }
    }
}

fn same(a: &bf_types::QueryResponse, b: &bf_types::QueryResponse) -> (String, String) {
    let s = |r: &bf_types::QueryResponse| {
        format!(
            "{}{}",
            serde_json::to_string(&r.result).unwrap(),
            serde_json::to_string(&r.results).unwrap()
        )
    };
    (s(a), s(b))
}

/// A leg ranked by an attribute order, an attribute term, or a multi-vector reads columns of the
/// candidates the other legs found. Those candidates must carry them whatever the user projects,
/// on the fused path and on the legs-hydrate path alike.
#[tokio::test]
async fn legs_that_read_columns_see_every_candidate_whatever_is_projected() {
    let e = node().await;
    let mv = |id: u64| {
        json!([
            [(id % 7) as f32 / 7.0 + 0.1, 0.5],
            [0.2, (id % 5) as f32 / 5.0 + 0.1]
        ])
    };
    let rows: Vec<Value> = (0..500)
        .map(|id| {
            let mut r = row(id);
            r["mv"] = mv(id);
            r
        })
        .collect();
    write(
        &e,
        json!({"schema": {"title": {"type":"string","full_text_search":true},
                          "text": {"type":"string","full_text_search":true},
                          "vector": {"type":"[4]f32","ann":{"distance_metric":"cosine_distance"}},
                          "mv": {"type":"[][2]f32","ann":{"late_interaction":true}},
                          "n": {"type":"uint"}},
               "distance_metric": "cosine_distance",
               "upsert_rows": rows[..400]}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(&e, json!({"upsert_rows": rows[400..], "deletes": [101]})).await;
    let order = json!(["n", "asc"]);
    let mvrank = json!(["mv", "ANN", [[0.3, 0.5], [0.2, 0.4]]]);
    let pairs = [
        ("order+ann", vec![order.clone(), ann()]),
        (
            "order+bm25",
            vec![order.clone(), json!(["title", "BM25", "red fox"])],
        ),
        (
            "order desc+bm25+ann",
            vec![
                json!(["n", "desc"]),
                json!(["title", "BM25", "blue cat"]),
                ann(),
            ],
        ),
        (
            "sum attribute",
            vec![
                json!([
                    "Sum",
                    [
                        ["title", "BM25", "red fox"],
                        ["Product", 2, ["Attribute", "n"]]
                    ]
                ]),
                ann(),
            ],
        ),
        (
            "sum filter",
            vec![
                json!(["Sum", [["title", "BM25", "red fox"], ["n", "Lt", 2]]]),
                json!(["title", "BM25", "blue cat"]),
            ],
        ),
        (
            "multivector",
            vec![mvrank.clone(), json!(["title", "BM25", "red fox"])],
        ),
        ("multivector+order", vec![mvrank, order]),
    ];
    // Each leg's names: none, the key, other names, and `id`.
    let projections = [
        (json!(null), json!(null)),
        (json!(["id"]), json!(["id"])),
        (json!(["title"]), json!(["title"])),
        (json!(["title", "n"]), json!(["title", "n"])),
        (json!(["title", "n", "id"]), json!(["n", "title"])),
        (json!(["title"]), json!(["text"])),
        (json!(true), json!(["title"])),
    ];
    for (name, legs) in &pairs {
        for (first, second) in &projections {
            for (leg_limit, limit) in [(20, 10), (500, 40)] {
                let queries: Vec<Value> = legs
                    .iter()
                    .enumerate()
                    .map(|(i, rank)| {
                        let mut leg = json!({"rank_by": rank, "limit": leg_limit});
                        let names = if i == 0 { first } else { second };
                        if !names.is_null() {
                            leg["include_attributes"] = names.clone();
                        }
                        leg
                    })
                    .collect();
                let body = json!({"queries": queries, "rerank_by": ["RRF"], "limit": limit});
                let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
                let fast = e.query("t", q.clone()).await.unwrap();
                let slow = e.query_exhaustive("t", q).await.unwrap();
                let (f, s) = same(&fast, &slow);
                assert_eq!(f, s, "{name} {body}");
            }
        }
    }
}

/// HD1c: a leg's own `limit.per` columns, `exclude_attributes`, a filtered leg next to an
/// unfiltered one, and a `Sum(BM25, Attribute)` leg all match the exhaustive path.
#[tokio::test]
async fn leg_level_per_columns_and_other_leg_shapes_match_exhaustive() {
    let e = node().await;
    let rows: Vec<Value> = (0..500)
        .map(|id| {
            let mut r = row(id);
            r["category"] = json!(format!("c{}", id % 8));
            r
        })
        .collect();
    write(
        &e,
        json!({"schema": {"title": {"type":"string","full_text_search":true},
                          "text": {"type":"string","full_text_search":true},
                          "vector": {"type":"[4]f32","ann":{"distance_metric":"cosine_distance"}},
                          "n": {"type":"uint"}, "category": {"type":"string"}},
               "distance_metric": "cosine_distance",
               "upsert_rows": rows[..400]}),
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    write(&e, json!({"upsert_rows": rows[400..]})).await;
    let per = |attrs: Value, limit: u64| json!({"total": 30, "per": {"attributes": attrs, "limit": limit}});
    let bm25 = json!(["title", "BM25", "red fox"]);
    let cases = [
        (
            "leg per category",
            vec![
                json!({"rank_by": ["n","asc"], "limit": per(json!(["category"]), 2)}),
                json!({"rank_by": bm25, "limit": 30}),
            ],
        ),
        (
            "leg per category projected away",
            vec![
                json!({"rank_by": ["n","asc"], "limit": per(json!(["category"]), 2), "include_attributes": ["n"]}),
                json!({"rank_by": ann(), "limit": 30, "include_attributes": ["title"]}),
            ],
        ),
        (
            "exclude_attributes",
            vec![
                json!({"rank_by": ["n","asc"], "limit": 30, "exclude_attributes": ["n", "text"]}),
                json!({"rank_by": bm25, "limit": 30, "exclude_attributes": ["n"]}),
            ],
        ),
        (
            "filtered next to unfiltered",
            vec![
                json!({"rank_by": bm25, "limit": 30, "filters": ["n", "Lt", 3]}),
                json!({"rank_by": ann(), "limit": 30}),
            ],
        ),
        (
            "sum bm25 attribute",
            vec![
                json!({"rank_by": ["Sum", [bm25, ["Attribute", "n"]]], "limit": 30}),
                json!({"rank_by": ann(), "limit": 30, "include_attributes": ["title"]}),
            ],
        ),
    ];
    for (name, queries) in &cases {
        let body = json!({"queries": queries, "rerank_by": ["RRF"], "limit": 20});
        let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
        let fast = e.query("t", q.clone()).await.unwrap();
        let slow = e.query_exhaustive("t", q).await.unwrap();
        let (f, s) = same(&fast, &slow);
        assert_eq!(f, s, "{name} {body}");
    }
}
