//! A glob or regex over a filterable attribute is matched once per distinct value of its
//! dictionary, and over any other attribute row by row through the trigram index. The two must
//! agree: `t` is filterable, `u` holds the same values and is not, and every question is asked of
//! both, cold and warm, over low- and high-cardinality columns, arrays, nulls, and negations.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::{Value, json};

async fn ids(e: &Engine, filter: Value) -> Vec<u64> {
    let r = e
        .query(
            "m",
            serde_json::from_value(json!({"rank_by":["id","asc"],"top_k":10000,"filters":filter}))
                .unwrap(),
        )
        .await
        .unwrap();
    serde_json::to_value(&r).unwrap()["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect()
}

fn word(x: &mut u64, distinct: u64) -> String {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    let k = *x % distinct;
    let case = ["Alpha", "alpha", "BETA", "beta", "Gamma", "gamma"][(k % 6) as usize];
    format!(
        "{case}-{k}-{}",
        if k.is_multiple_of(3) { "ünï" } else { "x" }
    )
}

/// Rows over `distinct` values: scalar strings, arrays of strings, nulls, and missing values.
async fn engine(rows: u64, distinct: u64) -> Engine {
    engine_in(rows, distinct, EngineConfig::default().decoded_cache_bytes).await
}
async fn engine_in(rows: u64, distinct: u64, cache: u64) -> Engine {
    let e = Engine::with_config(
        Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap(),
        EngineConfig {
            indexing: false,
            decoded_cache_bytes: cache,
            ..Default::default()
        },
    );
    let mut x = 0x9e3779b97f4a7c15u64 ^ distinct;
    let mut batch = vec![];
    for id in 0..rows {
        let mut row = json!({ "id": id, "k": id % 10 });
        match id % 7 {
            0 => {
                row["t"] = Value::Null;
                row["u"] = Value::Null;
            }
            1 | 5 => {
                let v = json!([word(&mut x, distinct), word(&mut x, distinct)]);
                row["ta"] = v.clone();
                row["ua"] = v;
            }
            2 => {
                row["ta"] = json!([]);
                row["ua"] = json!([]);
            }
            // Row 3 holds no value at all.
            3 => {}
            _ => {
                let v = json!(word(&mut x, distinct));
                row["t"] = v.clone();
                row["u"] = v;
            }
        }
        batch.push(row);
    }
    for chunk in batch.chunks(2000) {
        e.write(
            "m",
            serde_json::from_value(json!({"schema":{
                "t":{"type":"string","filterable":true,"regex":true,"glob":true},
                "u":{"type":"string","filterable":false,"regex":true,"glob":true},
                "ta":{"type":"[]string","filterable":true,"glob":true},
                "ua":{"type":"[]string","filterable":false,"glob":true}},
                "upsert_rows":chunk}))
            .unwrap(),
        )
        .await
        .unwrap();
    }
    e.index_namespace("m", true).await.unwrap();
    e
}
/// The tests count which path answered through a process-wide counter, so they run one at a time.
static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn the_dictionary_path_answers_as_the_row_path_does() {
    let _one = ONE_AT_A_TIME.lock().await;
    let patterns = [
        ("Glob", "Alpha*"),
        ("Glob", "*-3-*"),
        ("IGlob", "alpha-1*"),
        ("IGlob", "*BETA*"),
        ("NotGlob", "alpha*"),
        ("NotIGlob", "g*"),
        ("Regex", "^Alpha-\\d+"),
        ("Regex", "(?i)gamma-(1|2)"),
        ("Regex", "ünï$"),
        ("Glob", "zzz*"),
        ("NotGlob", "zzz*"),
    ];
    for (rows, distinct) in [(3000u64, 10u64), (3000, 400), (3000, 100_000)] {
        let e = engine(rows, distinct).await;
        for round in 0..3 {
            // Round 0 starts cold; round 1 repeats on what round 0 cached; round 2 starts cold again.
            if round != 1 {
                e.drop_caches().await;
            }
            for (op, text) in patterns {
                for (a, b) in [("t", "u"), ("ta", "ua")] {
                    // Regex is for scalar strings only.
                    if op == "Regex" && a == "ta" {
                        continue;
                    }
                    let with = |name: &str| json!([name, op, text]);
                    let narrow = |name: &str| json!(["And", [["k", "Lt", 3], with(name)]]);
                    for make in [&with as &dyn Fn(&str) -> Value, &narrow] {
                        let dictionary = ids(&e, make(a)).await;
                        let rows_path = ids(&e, make(b)).await;
                        assert_eq!(
                            dictionary, rows_path,
                            "{distinct} distinct, round {round}, {a} {op} {text}"
                        );
                    }
                }
            }
        }
    }
}

fn delta(before: [u64; 3]) -> [u64; 3] {
    let now = bf_engine::pattern_paths();
    [now[0] - before[0], now[1] - before[1], now[2] - before[2]]
}
async fn write(e: &Engine, body: Value) {
    e.write("m", serde_json::from_value(body).unwrap())
        .await
        .unwrap();
}

/// Deleted rows and superseded versions stay in an old segment's dictionary bitmaps, so only the
/// live mask keeps them out of the answer. Ask before the new writes are indexed (the WAL tail
/// overlays the segment) and after (a second segment holds the new versions).
#[tokio::test]
async fn deleted_and_superseded_rows_stay_out() {
    let _one = ONE_AT_A_TIME.lock().await;
    let patterns = [
        ("Glob", "Alpha*"),
        ("IGlob", "*beta*"),
        ("NotGlob", "alpha*"),
        ("NotIGlob", "g*"),
        ("Regex", "^Alpha-\\d+"),
        ("Glob", "*Superseded*"),
        ("NotGlob", "*Superseded*"),
    ];
    for distinct in [10u64, 1000] {
        let e = engine(3000, distinct).await;
        let deletes: Vec<u64> = (0..3000).step_by(3).collect();
        write(&e, json!({ "deletes": deletes })).await;
        // Superseded rows change their value, and some gain one they lacked.
        let replaced: Vec<Value> = (1..3000u64)
            .step_by(7)
            .map(|id| json!({"id": id, "k": 1, "t": "Superseded-9", "u": "Superseded-9"}))
            .collect();
        write(&e, json!({ "upsert_rows": replaced })).await;
        for stage in ["in the WAL tail", "indexed"] {
            if stage == "indexed" {
                e.index_namespace("m", true).await.unwrap();
            }
            for warm in [false, true, true] {
                if !warm {
                    e.drop_caches().await;
                }
                for (op, text) in patterns {
                    let with = |name: &str| json!([name, op, text]);
                    let narrow = |name: &str| json!(["And", [["k", "Lt", 3], with(name)]]);
                    for make in [&with as &dyn Fn(&str) -> Value, &narrow] {
                        let dictionary = ids(&e, make("t")).await;
                        let rows = ids(&e, make("u")).await;
                        assert_eq!(
                            dictionary, rows,
                            "{distinct} distinct, {stage}, warm {warm}, {op} {text}"
                        );
                        assert!(
                            dictionary.iter().all(|id| id % 3 != 0 || id % 7 == 1),
                            "a deleted row came back: {op} {text}"
                        );
                    }
                }
            }
        }
    }
}

/// Which path answers: a broad glob on a low-cardinality column matches the dictionary, a glob
/// narrowed to one row by an `And` verifies that row (cold, and with the dictionary resident),
/// and neither changes the answer.
#[tokio::test]
async fn a_narrow_and_verifies_rows_and_a_broad_filter_uses_the_dictionary() {
    let _one = ONE_AT_A_TIME.lock().await;
    let e = engine(6000, 10).await;
    let narrow = json!(["And", [["id", "Eq", 5], ["t", "Glob", "*x*"]]]);
    e.drop_caches().await;
    let before = bf_engine::pattern_paths();
    let narrow_answer = ids(&e, narrow.clone()).await;
    let cold = delta(before);
    assert_eq!(
        cold,
        [0, 0, 1],
        "one row is verified, not matched against every value"
    );
    e.drop_caches().await;
    let before = bf_engine::pattern_paths();
    let broad = ids(&e, json!(["t", "IGlob", "*beta*"])).await;
    let broad_paths = delta(before);
    assert_eq!(
        broad_paths,
        [1, 0, 0],
        "a cold broad glob matches the dictionary before opening the index"
    );
    assert_eq!(broad, ids(&e, json!(["u", "IGlob", "*beta*"])).await);
    // The dictionary is now decoded and resident, and the narrow query still verifies one row.
    let before = bf_engine::pattern_paths();
    assert_eq!(ids(&e, narrow).await, narrow_answer);
    let warm = delta(before);
    assert_eq!(warm[0] + warm[1], 0, "{warm:?}");
    assert_eq!(warm[2], 1, "{warm:?}");
}

/// A dictionary the cache cannot hold is never bought: it would be read and decoded again by every
/// query. The answers are the same either way.
#[tokio::test]
async fn a_dictionary_the_cache_cannot_hold_is_never_bought() {
    let _one = ONE_AT_A_TIME.lock().await;
    let e = engine_in(6000, 6000, 64 << 10).await;
    let before = bf_engine::pattern_paths();
    for i in 0..30 {
        let text = format!("*-{}-*", i * 7);
        let a = ids(&e, json!(["t", "Glob", text.clone()])).await;
        assert_eq!(a, ids(&e, json!(["u", "Glob", text])).await);
        assert_eq!(
            a,
            ids(
                &e,
                json!([
                    "And",
                    [["k", "Lt", 10], ["t", "Glob", format!("*-{}-*", i * 7)]]
                ])
            )
            .await
        );
    }
    let paths = delta(before);
    assert_eq!(paths[1], 0, "{paths:?}");
}
