//! Round H1 property test: random BM25 and hybrid (BM25 plus vector, fused with RRF) requests
//! return the same rows, order, and score bits from the indexed path as from the exhaustive
//! evaluator (`query_exhaustive`), over a namespace of several segments and a WAL tail that
//! patches and deletes rows. A multi-segment `Sum` is decided once across the segments (its
//! rounds run in parallel when a query runs alone, and one after another when many queries run
//! at once), so both schedules are checked: each runs under a forced `SumSchedule`, and the
//! test asserts from the round counters which schedule ran. The counters are process-wide, so
//! everything lives in one test (its own process has no other query running).
use bf_engine::{Engine, EngineConfig, SumSchedule, sum_outcomes};
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use serde_json::{Value, json};
use std::time::Duration;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

/// A skewed vocabulary: a few common words and a long tail of rare ones.
fn word(rng: &mut Rng) -> String {
    let r = rng.below(1000);
    format!("w{}", (r * r) / 20_000)
}
fn words(rng: &mut Rng, low: u64, high: u64) -> String {
    let n = low + rng.below(high - low + 1);
    (0..n).map(|_| word(rng)).collect::<Vec<_>>().join(" ")
}
fn vector(rng: &mut Rng) -> Vec<f32> {
    (0..4)
        .map(|_| (rng.below(2001) as f32 - 1000.0) / 1000.0)
        .collect()
}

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
            sum_schedule: schedule,
            indexing: false,
            retention: Duration::ZERO,
            compaction_segments: 64,
            ..Default::default()
        },
    )
}
async fn write(e: &Engine, body: Value) {
    e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
fn rows(rng: &mut Rng, ids: std::ops::Range<u64>) -> Vec<Value> {
    // IDs descend within a batch, so row order opposes ID order for tied scores.
    let mut ids: Vec<u64> = ids.collect();
    ids.reverse();
    ids.into_iter()
        .map(|id| {
            let mut row = json!({"id": id, "title": words(rng, 1, 3), "text": words(rng, 4, 14),
                "n": id % 5, "vector": vector(rng)});
            // `p` has a few hundred values, and no value at all on every seventh row (read as 0).
            // `q` is signed, so its term clips the negative values to 0 (`Max` is required around a
            // signed attribute), and the missing ones read as 0.
            if !id.is_multiple_of(7) {
                row["p"] = json!((id * 37) % 389);
                row["q"] = json!((id % 8) as i64 - 3);
            }
            row
        })
        .collect()
}

/// A random query string of one to five words (some absent from the corpus).
fn query_text(rng: &mut Rng) -> String {
    let n = 1 + rng.below(5);
    (0..n)
        .map(|_| {
            if rng.below(12) == 0 {
                "absent".to_string()
            } else {
                word(rng)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
fn bm25(attribute: &str, text: &str) -> Value {
    json!([attribute, "BM25", text])
}
/// A random BM25 rank: one field, a `Sum` of both (optionally weighted), or a `Max`.
///
/// `shapes` is how many of the eight shapes may be drawn: 6 is the plain ranks, 7 adds the staged
/// boost over both fields, and 8 adds the boost over one field or an absent text, which runs
/// per segment (see `request`).
fn text_rank(rng: &mut Rng, shapes: u64) -> Value {
    let text = query_text(rng);
    let other = if rng.below(3) == 0 {
        query_text(rng)
    } else {
        text.clone()
    };
    let shape = rng.below(shapes);
    match shape {
        6 => {
            // A boost over both fields plus a weighted attribute (the staged round bounds it by
            // the attribute's largest value).
            let attribute = *rng.pick(&["p", "p", "n", "q"]);
            let w = *rng.pick(&[0.05, 0.5, 3.0]);
            let value = if attribute == "q" {
                json!(["Max", [["Attribute", "q"]]])
            } else {
                json!(["Attribute", attribute])
            };
            json!([
                "Sum",
                [
                    ["Sum", [bm25("title", &text), bm25("text", &other)]],
                    ["Product", w, value]
                ]
            ])
        }
        7 => {
            // A boost: BM25 (one or two fields, the text sometimes absent) plus a weighted
            // attribute, so rows that match no text still rank by the boost alone.
            let text = if rng.below(3) == 0 {
                "absent".to_string()
            } else {
                text
            };
            let clause = if rng.below(2) == 0 {
                bm25("title", &text)
            } else {
                json!(["Sum", [bm25("title", &text), bm25("text", &text)]])
            };
            json!([
                "Sum",
                [
                    clause,
                    ["Product", *rng.pick(&[0.5, 2.0]), ["Attribute", "p"]]
                ]
            ])
        }
        0 => bm25("text", &text),
        1 => bm25("title", &text),
        2 | 3 => json!(["Sum", [bm25("title", &text), bm25("text", &other)]]),
        4 => {
            let w = *rng.pick(&[0.5, 2.0, 3.0]);
            json!([
                "Sum",
                [["Product", w, bm25("title", &text)], bm25("text", &other)]
            ])
        }
        _ => json!(["Max", [bm25("title", &text), bm25("text", &other)]]),
    }
}
fn filter(rng: &mut Rng) -> Option<Value> {
    match rng.below(4) {
        0 => Some(json!(["n", "NotEq", rng.below(5)])),
        1 => Some(json!(["n", "Lt", 1 + rng.below(4)])),
        _ => None,
    }
}
fn include(rng: &mut Rng) -> Value {
    match rng.below(3) {
        0 => json!(["n"]),
        1 => json!(["title", "text"]),
        _ => json!(["id"]),
    }
}
/// One random request: a single BM25 query or a hybrid multi-query.
///
/// With `all_boosts` false, only the staged boost (both fields, in a single query) is drawn
/// besides the plain ranks, so the schedule counters in `check`'s callers stay exact: a boost
/// leg of a hybrid query and a boost over one field run per segment, outside those counters.
fn request(rng: &mut Rng, all_boosts: bool) -> Value {
    let limit = *rng.pick(&[1u64, 5, 10, 10, 50, 100]);
    if rng.below(2) == 0 {
        let mut q = json!({"rank_by": text_rank(rng, if all_boosts { 8 } else { 7 }), "top_k": limit, "offset": *rng.pick(&[0u64, 0, 0, 3]),
            "include_attributes": include(rng)});
        if let Some(f) = filter(rng) {
            q["filters"] = f;
        }
        return q;
    }
    let leg = *rng.pick(&[10u64, 50]);
    let mut text = json!({"rank_by": text_rank(rng, if all_boosts { 8 } else { 6 }), "limit": leg, "include_attributes": ["id"]});
    if let Some(f) = filter(rng) {
        text["filters"] = f;
    }
    let mut near = json!({"rank_by": ["vector", "ANN", vector(rng)], "limit": leg, "include_attributes": ["id"]});
    if let Some(f) = filter(rng) {
        near["filters"] = f;
    }
    json!({"queries": [text, near], "rerank_by": ["RRF", {"rank_constant": 60}], "limit": limit})
}

/// The response, as text: compare the score bits through their decimal form.
fn shown(r: &bf_types::QueryResponse) -> String {
    format!(
        "{}{}",
        serde_json::to_string(&r.result).unwrap(),
        serde_json::to_string(&r.results).unwrap()
    )
}
async fn exhaustive(e: &Engine, q: &QueryRequest) -> String {
    shown(&e.query_exhaustive("t", q.clone()).await.unwrap())
}

/// `plain_first`: how many of the five segments are written before `text` has a full-text
/// index, so those segments hold no text index for it (a mixed namespace).
async fn namespace(rng: &mut Rng, schedule: SumSchedule, plain_first: usize) -> Engine {
    let e = node(schedule).await;
    let schema = |text_fts: bool| {
        json!({
            "title": {"type": "string", "full_text_search": true},
            "text": {"type": "string", "full_text_search": text_fts},
            "vector": {"type": "[4]f32", "ann": {"distance_metric": "cosine_distance"}},
            "n": {"type": "uint"},
            "p": {"type": "uint"},
            "q": {"type": "int"}})
    };
    for (i, start) in [0u64, 220, 440, 660, 880].into_iter().enumerate() {
        let mut body = json!({"schema": schema(i >= plain_first),
            "upsert_rows": rows(rng, start..start + 220)});
        if i == 0 {
            body["distance_metric"] = json!("cosine_distance");
        }
        write(&e, body).await;
        e.index_namespace("t", true).await.unwrap();
    }
    // A tail over the segments: overwrites, patches, deletes, and new rows.
    let new = rows(rng, 1100..1160);
    write(
        &e,
        json!({"patch_rows": [{"id": 0, "text": "w1 w1 w1 w2"}, {"id": 5, "title": "w3 w3"},
                {"id": 777, "text": "w0 w0 w4"}],
            "deletes": [1, 2, 9, 13, 64, 501, 600, 1000],
            "upsert_rows": new}),
    )
    .await;
    e
}

/// Every request on `e` matches the exhaustive path. `together` runs them at once.
async fn check(
    e: &Engine,
    rng: &mut Rng,
    rounds: usize,
    together: bool,
    all_boosts: bool,
    label: &str,
) {
    for round in 0..rounds {
        let bodies: Vec<Value> = (0..if together { 48 } else { 40 })
            .map(|_| request(rng, all_boosts))
            .collect();
        let queries: Vec<QueryRequest> = bodies
            .iter()
            .map(|b| serde_json::from_value(b.clone()).unwrap())
            .collect();
        let fast: Vec<_> = if together {
            futures::future::join_all(queries.iter().map(|q| e.query("t", q.clone()))).await
        } else {
            let mut out = vec![];
            for q in &queries {
                out.push(e.query("t", q.clone()).await);
            }
            out
        };
        for (i, (q, fast)) in queries.iter().zip(fast).enumerate() {
            assert_eq!(
                shown(&fast.unwrap()),
                exhaustive(e, q).await,
                "{label} round {round} request {i}: {}",
                bodies[i]
            );
        }
    }
}

/// The forced parallel schedule fans each round out over threads, the forced sequential one
/// drives every segment together (also when many queries run at once), and each answers like the
/// exhaustive path, over uniform segments and over a mix where some have no text index.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_schedule_matches_the_exhaustive_path() {
    for (plain_first, seed) in [
        (0usize, 0x9E37_79B9_7F4A_7C15u64),
        (2, 0xD1B5_4A32_D192_ED03),
    ] {
        let mut rng = Rng(seed);
        let label = format!("{plain_first} plain segments");

        let e = namespace(&mut rng, SumSchedule::Parallel, plain_first).await;
        let before = sum_outcomes();
        check(&e, &mut rng, 6, false, false, &format!("parallel, {label}")).await;
        let after = sum_outcomes();
        assert!(
            after.parallel_rounds > before.parallel_rounds,
            "the parallel schedule ran no parallel round ({label})"
        );
        assert_eq!(
            after.sequential_rounds, before.sequential_rounds,
            "the parallel schedule ran a sequential round ({label})"
        );
        assert!(
            after.staged_rounds > before.staged_rounds,
            "the parallel schedule ran no staged round ({label})"
        );

        // A boost over both fields takes the staged path too.
        let boost: QueryRequest = serde_json::from_value(json!({
            "rank_by": ["Sum", [["Sum", [bm25("title", "w1 w2"), bm25("text", "w1 w2")]],
                ["Product", 0.05, ["Attribute", "p"]]]],
            "top_k": 10, "include_attributes": ["id"]}))
        .unwrap();
        let before = sum_outcomes();
        let fast = e.query("t", boost.clone()).await.unwrap();
        assert_eq!(shown(&fast), exhaustive(&e, &boost).await, "boost {label}");
        if plain_first == 0 {
            assert!(
                sum_outcomes().staged_rounds > before.staged_rounds,
                "the boost ran no staged round ({label})"
            );
        }

        // A staged boost leg inside a hybrid query: the text leg filters on `n` and boosts by
        // `p` (the staged round reads both), the ANN leg names no attributes and filters on
        // `n` too, so a row in both legs merges documents of different widths (HB1) while the
        // staged leg is the one that must keep `p` and `n`.
        for (leg, filter) in [
            (10u64, json!(["n", "NotEq", 2])),
            (50, json!(["n", "Lt", 4])),
        ] {
            let hybrid: QueryRequest = serde_json::from_value(json!({
                "queries": [
                    {"rank_by": ["Sum", [["Sum", [bm25("title", "w1 w2"), bm25("text", "w1 w2 w3")]],
                        ["Product", 0.5, ["Attribute", "p"]]]],
                     "limit": leg, "filters": filter.clone(), "include_attributes": ["id"]},
                    {"rank_by": ["vector", "ANN", [0.3, 0.1, 0.9, 0.2]],
                     "limit": leg, "filters": filter, "include_attributes": ["id"]}],
                "rerank_by": ["RRF", {"rank_constant": 60}], "limit": 10}))
            .unwrap();
            let before = sum_outcomes();
            let fast = e.query("t", hybrid.clone()).await.unwrap();
            assert_eq!(
                shown(&fast),
                exhaustive(&e, &hybrid).await,
                "staged boost leg in a hybrid, leg {leg} ({label})"
            );
            if plain_first == 0 {
                assert!(
                    sum_outcomes().staged_rounds > before.staged_rounds,
                    "the hybrid's boost leg ran no staged round ({label})"
                );
            }
        }

        // Every boost, alone and in hybrid legs (where a leg's rows must keep the attributes the
        // boost and the filter read), run per segment: outside the counters above.
        check(
            &e,
            &mut rng,
            4,
            false,
            true,
            &format!("parallel boosts, {label}"),
        )
        .await;

        let e = namespace(&mut rng, SumSchedule::Sequential, plain_first).await;
        let before = sum_outcomes();
        check(
            &e,
            &mut rng,
            3,
            true,
            false,
            &format!("sequential, {label}"),
        )
        .await;
        let after = sum_outcomes();
        assert!(
            after.sequential_rounds > before.sequential_rounds,
            "the sequential schedule ran no round ({label})"
        );
        assert_eq!(
            after.parallel_rounds, before.parallel_rounds,
            "the sequential schedule ran a parallel round ({label})"
        );
        assert!(
            after.staged_rounds > before.staged_rounds,
            "the sequential schedule ran no staged round ({label})"
        );
        check(
            &e,
            &mut rng,
            2,
            true,
            true,
            &format!("sequential boosts, {label}"),
        )
        .await;
    }
    long_dictionary_boost().await;
    boost_edges().await;
}

/// A boost over an attribute whose dictionary is longer than the staged round reads whole (more
/// than 4,096 values in a segment) takes each row's value from the column, and still answers like
/// the exhaustive path. (It runs inside the one test above: the round counters are process-wide.)
async fn long_dictionary_boost() {
    let mut rng = Rng(0xC2B2_AE3D_27D4_EB4F);
    let e = node(SumSchedule::Parallel).await;
    for start in [0u64, 4_500] {
        let rows: Vec<Value> = (start..start + 4_500)
            .map(|id| {
                json!({"id": id, "title": words(&mut rng, 1, 3), "text": words(&mut rng, 4, 14),
                    "big": (id * 7_919) % 100_003})
            })
            .collect();
        write(
            &e,
            json!({"schema": {"title": {"type": "string", "full_text_search": true},
                "text": {"type": "string", "full_text_search": true}, "big": {"type": "uint"}},
                "upsert_rows": rows}),
        )
        .await;
        e.index_namespace("t", true).await.unwrap();
    }
    let before = sum_outcomes();
    for _ in 0..30 {
        let text = query_text(&mut rng);
        let weight = *rng.pick(&[0.0001, 0.0003]);
        let q: QueryRequest = serde_json::from_value(json!({
            "rank_by": ["Sum", [["Sum", [bm25("title", &text), bm25("text", &text)]],
                ["Product", weight, ["Attribute", "big"]]]],
            "top_k": *rng.pick(&[1u64, 10, 50]), "include_attributes": ["id"]}))
        .unwrap();
        assert_eq!(
            shown(&e.query("t", q.clone()).await.unwrap()),
            exhaustive(&e, &q).await,
            "{q:?}"
        );
    }
    assert!(
        sum_outcomes().staged_rounds > before.staged_rounds,
        "no boost ran a staged round"
    );
}

/// Edge cases for the staged boost bound, each checked against the exhaustive path (run inside
/// the one test above for the same reason as `long_dictionary_boost`):
/// - a `patch_rows` in the WAL tail sets `p` above every segment's dictionary maximum;
/// - `neg` holds only negative values (and missing ones), so the null entry decides the bound;
/// - `tie` makes hundreds of rows with the same text and the same `p`, so the `k`th total ties
///   exactly with the rows after it, across windows and segments.
async fn boost_edges() {
    let e = edge_namespace(3000, 3).await;
    let texts = ["w0 w1", "w1 w2 w3", "w5", "absent", "w0 w9 w40"];
    let mut cases: Vec<Value> = Vec::new();
    for text in texts {
        for weight in [0.0001, 0.05, 3.0] {
            for k in [1u64, 10, 100] {
                // Both fields take the staged `Sum` path, one field the single-clause boost path.
                for both in [
                    json!(["Sum", [bm25("title", text), bm25("text", text)]]),
                    bm25("text", text),
                ] {
                    for value in [
                        json!(["Attribute", "p"]),
                        json!(["Max", [["Attribute", "neg"]]]),
                        json!(["Attribute", "tie"]),
                        json!(["Max", [["Attribute", "f"]]]),
                    ] {
                        cases.push(json!({"rank_by": ["Sum", [both.clone(),
                            ["Product", weight, value]]],
                            "top_k": k, "include_attributes": ["id"]}));
                    }
                }
            }
        }
    }
    for body in cases {
        let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(
            shown(&e.query("t", q.clone()).await.unwrap()),
            exhaustive(&e, &q).await,
            "{body}"
        );
    }
}

/// Segments of `size` rows, `segments` of them, with the edge attributes of `boost_edges`.
async fn edge_namespace(size: u64, segments: u64) -> Engine {
    let mut rng = Rng(0x1656_67B1_9E37_79F9);
    let e = node(SumSchedule::Parallel).await;
    let schema = json!({"title": {"type": "string", "full_text_search": true},
        "text": {"type": "string", "full_text_search": true},
        "p": {"type": "uint"}, "neg": {"type": "int"}, "tie": {"type": "uint"},
        "f": {"type": "float"}});
    for (i, start) in (0..segments).map(|i| i * size).enumerate() {
        // Each segment spans more windows than the staged round's first batch opens.
        // IDs descend, so a tie is won by rows in the later windows.
        let rows: Vec<Value> = (start..start + size)
            .rev()
            .map(|id| {
                let mut row = json!({"id": id, "title": words(&mut rng, 1, 3),
                    "text": words(&mut rng, 4, 14), "p": (id * 37) % 389,
                    "f": ((id * 13) % 97) as f64 / 8.0 - 3.0});
                if id % 3 != 0 {
                    row["neg"] = json!(-1 - (id % 4) as i64);
                }
                if id % 2 == 0 {
                    // Identical text and attribute: identical totals.
                    row["title"] = json!("w0 w1");
                    row["text"] = json!("w0 w1 w2 w3 w4 w5");
                    row["tie"] = json!(7);
                }
                row
            })
            .collect();
        let mut body = json!({"upsert_rows": rows});
        if i == 0 {
            body["schema"] = schema.clone();
        }
        write(&e, body).await;
        e.index_namespace("t", true).await.unwrap();
    }
    // The tail raises `p` far above every segment's dictionary maximum (388), on rows whose
    // text matches weakly and on one that matches not at all.
    write(
        &e,
        json!({"patch_rows": [{"id": 1, "p": 5000}, {"id": size + 1, "p": 9000},
            {"id": size * segments - 1, "p": 7000}]}),
    )
    .await;
    e
}

/// The staged boost bound with popularity strata, on segments big enough that the common terms
/// are dense and the search takes its general path (a smaller segment scores every row at once).
/// The shapes are not plain weighted attributes: a saturating curve over an attribute with many
/// values, one over an attribute with missing (null) rows, and a weighted sum of both kinds.
/// The tail raises `p` above every dictionary maximum, as in `boost_edges`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn strata_match_the_exhaustive_path_on_dense_terms() {
    let e = edge_namespace(10_000, 2).await;
    let strata = bf_text::strata_searches();
    let values = [
        json!(["Attribute", "p"]),
        json!(["Saturate", ["Attribute", "p"], {"midpoint": 120}]),
        json!(["Saturate", ["Max", [["Attribute", "neg"]]], {"midpoint": 2}]),
        json!(["Sum", [["Product", 0.5, ["Attribute", "p"]],
            ["Product", 2.0, ["Saturate", ["Attribute", "f"], {"midpoint": 1}]]]]),
    ];
    for value in values {
        for weight in [0.05, 3.0] {
            for k in [10u64, 100] {
                let body = json!({"rank_by": ["Sum", [
                    ["Sum", [bm25("title", "w0 w1"), bm25("text", "w0 w1")]],
                    ["Product", weight, value.clone()]]],
                    "top_k": k, "include_attributes": ["id"]});
                let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
                assert_eq!(
                    shown(&e.query("t", q.clone()).await.unwrap()),
                    exhaustive(&e, &q).await,
                    "{body}"
                );
            }
        }
    }
    assert!(
        bf_text::strata_searches() > strata,
        "no query bounded its rows by popularity strata"
    );
}
