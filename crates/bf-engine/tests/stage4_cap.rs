//! The stage-4 cap prefilter of a staged boost round: rows the cheap clause does not list are
//! ruled out by a cap before the cheap clause scores them. This checks that rows really are
//! dropped that way (it takes a segment whose own popularity maximum is below the namespace's,
//! since the round's floor already uses the namespace's), and that the answers still equal the exhaustive path's. (Its own test
//! binary, so the process-wide `cap_dropped` counter is this test's alone.)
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

#[tokio::test(flavor = "multi_thread")]
async fn the_cap_drops_rows_and_the_answer_is_unchanged() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let e = node(SumSchedule::Parallel).await;
    for (i, start) in [0u64, 2500, 5000].into_iter().enumerate() {
        let rows: Vec<Value> = (start..start + 2500)
            .rev()
            .map(|id| {
                json!({"id": id, "title": words(&mut rng, 1, 3), "text": words(&mut rng, 4, 14),
                    "p": if i == 0 { id % 4 } else { (id * 37) % 389 }})
            })
            .collect();
        let mut body = json!({"upsert_rows": rows});
        if i == 0 {
            body["schema"] = json!({"title": {"type": "string", "full_text_search": true},
                "text": {"type": "string", "full_text_search": true}, "p": {"type": "uint"}});
        }
        write(&e, body).await;
        e.index_namespace("t", true).await.unwrap();
    }
    let before = sum_outcomes();
    for _ in 0..40 {
        let text = query_text(&mut rng);
        let q: QueryRequest = serde_json::from_value(json!({
            "rank_by": ["Sum", [["Sum", [bm25("title", &text), bm25("text", &text)]],
                ["Product", *rng.pick(&[0.001, 0.01, 0.05, 0.3]), ["Attribute", "p"]]]],
            "top_k": *rng.pick(&[1u64, 10, 50]), "include_attributes": ["id"]}))
        .unwrap();
        assert_eq!(
            shown(&e.query("t", q.clone()).await.unwrap()),
            exhaustive(&e, &q).await,
            "{q:?}"
        );
    }
    let after = sum_outcomes();
    assert!(
        after.staged_rounds > before.staged_rounds,
        "no staged round ran"
    );
    assert!(
        after.cap_dropped > before.cap_dropped,
        "the stage-4 cap dropped no row"
    );
}
