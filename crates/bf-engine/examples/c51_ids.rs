//! Round C51: cold `id Eq` and short `id In` lookups on a namespace whose IDs are `0..N` (or
//! `0, S, 2S, ...` for a control that is not a consecutive run), with an optional unindexed tail.
//!
//! `C51_URL=<store url> [C51_REGION=r] [C51_ROWS=n] [C51_STRIDE=s] c51_ids build <ns> <tail entries>`
//! writes the base rows in batches, waits for indexing, then writes the tail (40 rows of 4 KB text per
//! entry, IDs from 10^12, one overwrite and one delete of a base row in entry 7).
//! `... c51_ids read <ns> <case>` opens a fresh engine and runs one query, printing
//! `ms=<wall time> gets=<n> rows=<digest>`. Cases: `eqs eqe in16s in16e outs`
//! (`s` strong, `e` eventual; `outs` asks for an ID just past the last base row).
use bf_alloc as _;
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}
fn filler(seed: &mut u64, len: usize) -> String {
    const A: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    (0..len)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            A[(*seed >> 33) as usize % A.len()] as char
        })
        .collect()
}
async fn open() -> Storage {
    Storage::open(&StorageConfig {
        url: std::env::var("C51_URL").expect("C51_URL"),
        region: std::env::var("C51_REGION").ok(),
        ..Default::default()
    })
    .await
    .unwrap()
}
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100000001b3)
    })
}
fn query_for(case: &str) -> Value {
    let rows = env_u64("C51_ROWS", 1_000_000);
    let stride = env_u64("C51_STRIDE", 1);
    let id = |row: u64| row * stride;
    let consistency = if case.ends_with('e') {
        "eventual"
    } else {
        "strong"
    };
    let filter = match case.trim_end_matches(['s', 'e']) {
        "eq" => json!(["id", "Eq", id(rows / 2 + 7)]),
        "out" => json!(["id", "Eq", id(rows) + 1]),
        "in16" => {
            let ids: Vec<u64> = (1..=16).map(|k| id(rows * k / 17 + k)).collect();
            json!(["id", "In", ids])
        }
        other => panic!("unknown case {other}"),
    };
    json!({"rank_by": ["id", "asc"], "filters": filter, "limit": {"total": 20}, "include_attributes": true,
           "consistency": {"level": consistency}})
}
#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ns = a[2].as_str();
    match a[1].as_str() {
        "build" => {
            let entries: u64 = a[3].parse().unwrap();
            let rows = env_u64("C51_ROWS", 1_000_000);
            let stride = env_u64("C51_STRIDE", 1);
            let mut seed = 7u64;
            let base = Engine::with_config(
                open().await,
                EngineConfig {
                    recall_sample_rate: 0.0,
                    ..Default::default()
                },
            );
            let mut first = 0;
            while first < rows {
                let end = (first + 50_000).min(rows);
                let docs: Vec<Value> = (first..end)
                    .map(|i| json!({"id": i * stride, "text": format!("base {i}"), "n": i % 10}))
                    .collect();
                let mut req = json!({"upsert_rows": docs});
                if first == 0 {
                    req["schema"] = json!({"text": {"type": "string"}});
                }
                base.write(ns, serde_json::from_value(req).unwrap())
                    .await
                    .unwrap();
                first = end;
            }
            let t = Instant::now();
            loop {
                let m = base.metadata(ns).await.unwrap();
                if m["index"]["status"] == "up-to-date" {
                    break;
                }
                assert!(t.elapsed() < Duration::from_secs(3600), "never indexed");
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            base.shutdown(Duration::from_secs(60)).await;
            let tail = Engine::with_config(
                open().await,
                EngineConfig {
                    indexing: false,
                    recall_sample_rate: 0.0,
                    max_unindexed_bytes: u64::MAX / 4,
                    ..Default::default()
                },
            );
            for e in 0..entries {
                let mut docs: Vec<Value> = (0..40u64)
                    .map(|j| {
                        let id = 1_000_000_000_000u64 + e * 1000 + j;
                        json!({"id": id, "text": filler(&mut seed, 4000), "n": id % 10})
                    })
                    .collect();
                if e == 7 {
                    docs.push(json!({"id": 150 * stride, "text": "overwritten", "n": 99}));
                }
                let mut req = json!({"upsert_rows": docs});
                if e == 7 {
                    req["deletes"] = json!([140 * stride]);
                }
                tail.write(ns, serde_json::from_value(req).unwrap())
                    .await
                    .unwrap();
            }
            tail.shutdown(Duration::from_secs(10)).await;
            let m = Engine::with_config(
                open().await,
                EngineConfig {
                    indexing: false,
                    ..Default::default()
                },
            )
            .metadata(ns)
            .await
            .unwrap();
            eprintln!("built {ns}: {rows} rows, stride {stride}, {entries} tail entries; {m}");
        }
        "read" => {
            let request: bf_types::QueryRequest = serde_json::from_value(query_for(&a[3])).unwrap();
            let engine = Engine::with_config(
                open().await,
                EngineConfig {
                    indexing: false,
                    recall_sample_rate: 0.0,
                    ..Default::default()
                },
            );
            let t = Instant::now();
            let (r, diag) = engine.query_with_diagnostics(ns, request).await.unwrap();
            let gets: u64 = diag
                .backend
                .iter()
                .filter(|m| m.operation.starts_with("get"))
                .map(|m| m.requests)
                .sum();
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let rows = serde_json::to_string(&r.result.rows).unwrap();
            println!(
                "ms={ms:.1} gets={gets} rows={:016x} n={}",
                fnv(rows.as_bytes()),
                r.result.rows.as_ref().map_or(0, |r| r.len())
            );
        }
        other => panic!("unknown command {other}"),
    }
}
