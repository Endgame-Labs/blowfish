//! An `id` ordered query with a glob or regex filter reads only as many rows as it needs. The
//! answer must stay the one the exhaustive reference evaluator gives over segments, deletes,
//! replacements, and the WAL tail, in both directions and for common, rare, and absent matches.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use serde_json::{Value, json};

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}
async fn write(e: &Engine, body: Value) {
    e.write("ns", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
fn tag(rng: &mut Rng) -> &'static str {
    match rng.next(40) {
        0 => "rare",
        1..=10 => "common",
        _ => "plain",
    }
}
fn id_value(string_ids: bool, id: u64) -> Value {
    if string_ids {
        json!(format!("k{id:05}"))
    } else {
        json!(id)
    }
}
async fn check(e: &Engine, rows: u64, string_ids: bool) {
    let patterns = [
        json!(["name", "Glob", "*-common-*"]),
        json!(["name", "Glob", "*-rare-*"]),
        json!(["name", "Glob", "*-absent-*"]),
        json!(["name", "IGlob", "*-COMMON-*"]),
        json!(["name", "Regex", "-common-[0-9]+3$"]),
        json!(["name", "Regex", "-rare-"]),
        json!(["name", "Regex", "-absent-"]),
        json!(["name", "Glob", "*"]),
        json!(["And", [["name", "Glob", "*-common-*"], ["n", "Lt", 3]]]),
        json!(["name", "NotGlob", "*-common-*"]),
    ];
    for cold in [true, false] {
        // A fresh engine reads everything cold; the same one a second time reads it warm.
        let engine = Engine::with_config(e.storage().clone(), config());
        for f in &patterns {
            for order in ["asc", "desc"] {
                for (limit, offset) in [(1, 0), (10, 0), (7, 5), (100, 0), (rows as usize + 5, 0)] {
                    let mut body = json!({"rank_by":["id",order],"filters":f,"limit":limit,"include_attributes":["name"]});
                    if offset > 0 {
                        body["offset"] = json!(offset);
                    }
                    let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
                    let actual = engine.query("ns", q.clone()).await.unwrap();
                    let expected = engine.query_exhaustive("ns", q).await.unwrap();
                    assert_eq!(
                        serde_json::to_value(actual.result).unwrap(),
                        serde_json::to_value(expected.result).unwrap(),
                        "cold={cold} string_ids={string_ids} {body}"
                    );
                }
            }
        }
    }
}
async fn run(seed: u64, string_ids: bool) {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let e = Engine::with_config(store, config());
    let mut rng = Rng(seed);
    let rows = 1800;
    for round in 0..7 {
        let mut seen = std::collections::BTreeSet::new();
        let docs: Vec<_> = (0..300 + rng.next(400))
            .map(|_| rng.next(rows))
            .filter(|id| seen.insert(*id))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|id| {
                let name = format!("user-{id:05}-{}-{}", tag(&mut rng), rng.next(1000));
                json!({"id":id_value(string_ids,id),"name":name,"n":rng.next(6)})
            })
            .collect();
        let mut body = json!({"upsert_rows":docs});
        if round == 0 {
            body["schema"] = json!({"name":{"type":"string","glob":true,"regex":true}});
        }
        write(&e, body).await;
        if round % 3 == 2 {
            let doomed: std::collections::BTreeSet<_> = (0..40).map(|_| rng.next(rows)).collect();
            let deletes: Vec<_> = doomed
                .into_iter()
                .map(|id| id_value(string_ids, id))
                .collect();
            write(&e, json!({"deletes":deletes})).await;
        }
        // The last two rounds stay in the WAL tail, shadowing rows in the segments.
        if round < 5 {
            e.index_namespace("ns", true).await.unwrap();
        }
    }
    check(&e, rows, string_ids).await;
}
#[tokio::test]
async fn integer_ids_match_the_reference() {
    for seed in [1, 7, 99] {
        run(seed * 2654435761, false).await;
    }
}
#[tokio::test]
async fn string_ids_match_the_reference() {
    run(12345678901, true).await;
}
