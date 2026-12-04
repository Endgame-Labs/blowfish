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
            // `p` is missing on every 7th id.
            if !id.is_multiple_of(7) {
                row["p"] = json!((id * 37) % 389);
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
fn text_rank(rng: &mut Rng, boosts: bool) -> Value {
    let text = query_text(rng);
    let other = if rng.below(3) == 0 {
        query_text(rng)
    } else {
        text.clone()
    };
    match rng.below(if boosts { 8 } else { 6 }) {
        6 | 7 => {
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
fn request(rng: &mut Rng, boosts: bool) -> Value {
    let limit = *rng.pick(&[1u64, 5, 10, 10, 50, 100]);
    if rng.below(2) == 0 {
        let mut q = json!({"rank_by": text_rank(rng, boosts), "top_k": limit, "offset": *rng.pick(&[0u64, 0, 0, 3]),
            "include_attributes": include(rng)});
        if let Some(f) = filter(rng) {
            q["filters"] = f;
        }
        return q;
    }
    let leg = *rng.pick(&[10u64, 50]);
    let mut text =
        json!({"rank_by": text_rank(rng, boosts), "limit": leg, "include_attributes": ["id"]});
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
            "n": {"type": "uint"}, "p": {"type": "uint"}})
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
    boosts: bool,
    label: &str,
) {
    for round in 0..rounds {
        let bodies: Vec<Value> = (0..if together { 48 } else { 40 })
            .map(|_| request(rng, boosts))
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

        // Boosts (alone and in hybrid legs, where a leg's rows must keep the attributes the
        // boost and the filter read) run per segment, so they stay out of the counters above.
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
}
