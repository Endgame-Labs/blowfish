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
    let e = Engine::with_config(
        Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap(),
        EngineConfig {
            indexing: false,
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
#[tokio::test]
async fn the_dictionary_path_answers_as_the_row_path_does() {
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
