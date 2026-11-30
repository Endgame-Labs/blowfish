//! Round WS3: cold strong ANN and BM25 queries against a namespace with a checkpoint (real ANN and
//! BM25 indexes) and an unindexed WAL tail. Runs against any store URL (a local `file://`
//! directory or S3), identically on every build, so the harness can alternate binaries
//! (`bench/ws3/pairs.py`).
//!
//! `WS3_URL=<store url> [WS3_REGION=<region>] ws3_query build <ns> <rows> <dims>` writes `rows`
//! base rows (`id`, an f16 cosine `vector` of `dims` dimensions, `category` = id % 8, and `text`
//! drawn from a Zipf-like vocabulary `w0 w1 ...`) and waits until they are indexed.
//! `... ws3_query tail <ns> <entries> <dims>` then writes `entries` unindexed entries of 40 rows each
//! (`dims` of 0 writes only `text`), the 8th of which also overwrites and deletes base rows.
//! `... ws3_query read <ns> <case>` opens a fresh store and engine, runs one strong query, and prints
//! `ms=<wall time> gets=<n> rows=<digest>`. Cases: `ann`, `annf` (filter category = 3), `bm1`, and
//! `bm3`. `WS3_TERMS1` and `WS3_TERMS3` replace the BM25 query strings, `WS3_DIMS` is the vector
//! dimension (default 256), and `WS3_WARM=<n>` repeats the query warm in the same process and prints
//! the median.
use bf_alloc as _;
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::{Duration, Instant};

const VOCAB: u64 = 20_000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn unit(&mut self) -> f64 {
        (self.next() % 1_000_003) as f64 / 1_000_003.0
    }
    fn normal(&mut self) -> f32 {
        let s: f64 = (0..4).map(|_| self.unit()).sum::<f64>() - 2.0;
        s as f32
    }
    fn word(&mut self) -> String {
        // A heavy-tailed rank: u^3 * VOCAB.
        let u = self.unit();
        format!("w{}", (u * u * u * VOCAB as f64) as u64)
    }
    fn vector(&mut self, dims: usize) -> Vec<f32> {
        (0..dims).map(|_| self.normal()).collect()
    }
    fn text(&mut self, words: usize) -> String {
        (0..words)
            .map(|_| self.word())
            .collect::<Vec<_>>()
            .join(" ")
    }
}
/// `WS3_STALE=1` makes every open of the namespace cold (retention of 2 ms), while the block caches
/// stay warm: the "snapshot cold, blocks warm" case when `WS3_WARM` repeats the query.
fn read_config() -> EngineConfig {
    let mut config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    };
    if std::env::var("WS3_STALE").is_ok() {
        config.retention = Duration::from_millis(2);
    }
    config
}
async fn open() -> Storage {
    Storage::open(&StorageConfig {
        url: std::env::var("WS3_URL").expect("WS3_URL"),
        region: std::env::var("WS3_REGION").ok(),
        ..Default::default()
    })
    .await
    .unwrap()
}
fn dims() -> usize {
    std::env::var("WS3_DIMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256)
}
fn query_for(case: &str) -> Value {
    let strong = json!({"level": "strong"});
    match case {
        "ann" | "annf" => {
            let v = Rng(99).vector(dims());
            let mut q = json!({"rank_by": ["vector", "ANN", v], "limit": {"total": 10},
                "include_attributes": ["id", "category"], "consistency": strong});
            if case == "annf" {
                q["filters"] = json!(["category", "Eq", 3]);
            }
            q
        }
        "bm1" | "bm3" => {
            let terms = if case == "bm1" {
                std::env::var("WS3_TERMS1").unwrap_or_else(|_| "w300".into())
            } else {
                std::env::var("WS3_TERMS3").unwrap_or_else(|_| "w300 w1200 w60".into())
            };
            json!({"rank_by": ["text", "BM25", terms], "limit": {"total": 10},
                "include_attributes": ["id"], "consistency": strong})
        }
        other => panic!("unknown case {other}"),
    }
}
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100000001b3)
    })
}
#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ns = a[2].as_str();
    match a[1].as_str() {
        "build" => {
            let rows: u64 = a[3].parse().unwrap();
            let d: usize = a[4].parse().unwrap();
            let engine = Engine::with_config(
                open().await,
                EngineConfig {
                    recall_sample_rate: 0.0,
                    ..Default::default()
                },
            );
            let mut rng = Rng(7);
            let mut next = 0;
            while next < rows {
                let n = (rows - next).min(5000);
                let docs: Vec<Value> = (next..next + n)
                    .map(|id| {
                        json!({"id": id, "vector": rng.vector(d), "category": id % 8,
                               "text": rng.text(40)})
                    })
                    .collect();
                let mut req = json!({"upsert_rows": docs});
                if next == 0 {
                    req["distance_metric"] = json!("cosine_distance");
                    req["schema"] = json!({
                        "vector": {"type": format!("[{d}]f16"), "ann": true},
                        "category": {"type": "int", "filterable": true},
                        "text": {"type": "string", "full_text_search": true}});
                }
                engine
                    .write(ns, serde_json::from_value(req).unwrap())
                    .await
                    .unwrap();
                next += n;
            }
            // Round C49b: `WS3_HISTORY=<n>` adds n one-row text-only commits first (an old
            // namespace: `wal/` keeps every commit record of its life). One write at a time, so group
            // commit cannot fold them into fewer slots.
            let history: u64 = std::env::var("WS3_HISTORY")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            for chunk in (0..history).collect::<Vec<_>>().chunks(1) {
                let writes = chunk.iter().map(|h| {
                    engine.write(
                        ns,
                        serde_json::from_value(
                            json!({"upsert_rows": [{"id": 9_000_000 + h, "text": "history",
                                    "vector": vec![0.5f32; d], "category": 1}]}),
                        )
                        .unwrap(),
                    )
                });
                for r in futures::future::join_all(writes).await {
                    r.unwrap();
                }
            }
            let t = Instant::now();
            loop {
                let m = engine.metadata(ns).await.unwrap();
                if m["index"]["status"] == "up-to-date" {
                    break;
                }
                assert!(t.elapsed() < Duration::from_secs(3600), "never indexed");
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
            engine.shutdown(Duration::from_secs(60)).await;
            eprintln!("built {ns}: {rows} indexed rows in {:?}", t.elapsed());
        }
        "tail" => {
            let entries: u64 = a[3].parse().unwrap();
            let d: usize = a[4].parse().unwrap();
            let tail = Engine::with_config(
                open().await,
                EngineConfig {
                    indexing: false,
                    recall_sample_rate: 0.0,
                    max_unindexed_bytes: u64::MAX / 4,
                    ..Default::default()
                },
            );
            let mut rng = Rng(11);
            for e in 0..entries {
                let mut docs: Vec<Value> = (0..40u64)
                    .map(|j| {
                        let id = 100_000_000 + e * 1000 + j;
                        let mut row = json!({"id": id, "text": rng.text(120)});
                        if d > 0 {
                            row["category"] = json!(id % 8);
                            row["vector"] = json!(rng.vector(d));
                        }
                        row
                    })
                    .collect();
                if e == 7 {
                    // Overwrites of base rows ride in the tail, with a delete.
                    for id in [150u64, 151, 152] {
                        let mut row = json!({"id": id, "text": rng.text(40)});
                        if d > 0 {
                            row["category"] = json!(3);
                            row["vector"] = json!(rng.vector(d));
                        }
                        docs.push(row);
                    }
                }
                let mut req = json!({"upsert_rows": docs});
                if e == 7 {
                    req["deletes"] = json!([140, 141]);
                }
                tail.write(ns, serde_json::from_value(req).unwrap())
                    .await
                    .unwrap();
            }
            tail.shutdown(Duration::from_secs(10)).await;
            eprintln!("tail {ns}: {entries} entries");
        }
        "read" => {
            let request: bf_types::QueryRequest = serde_json::from_value(query_for(&a[3])).unwrap();
            let engine = Engine::with_config(open().await, read_config());
            let warm_request = request.clone();
            let t = Instant::now();
            let (r, diag) = engine.query_with_diagnostics(ns, request).await.unwrap();
            let gets: u64 = diag
                .backend
                .iter()
                .filter(|m| m.operation.starts_with("get"))
                .map(|m| m.requests)
                .sum();
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if let Some(reps) = std::env::var("WS3_WARM")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
            {
                let mut times = vec![];
                let mut digest = 0;
                for _ in 0..reps {
                    let t = Instant::now();
                    let w = engine.query(ns, warm_request.clone()).await.unwrap();
                    times.push(t.elapsed().as_secs_f64() * 1000.0);
                    digest = fnv(serde_json::to_string(&w.result.rows).unwrap().as_bytes());
                }
                times.sort_by(|a, b| a.total_cmp(b));
                println!(
                    "warm_ms={:.2} warm_rows={digest:016x}",
                    times[times.len() / 2]
                );
            }
            let rows = serde_json::to_string(&r.result.rows).unwrap();
            println!(
                "ms={ms:.1} gets={gets} rows={:016x} n={}",
                fnv(rows.as_bytes()),
                r.result.rows.as_ref().map_or(0, |r| r.len())
            );
            if std::env::var("WS3_PRINT").is_ok() {
                println!("{rows}");
            }
        }
        "load" => {
            // `load <ns> <case> <clients> <rounds>`: each round opens `clients` fresh engines (every
            // query is a cold open) and runs one query on each at once. Prints the p50 and p90 of the
            // per-query latency and the queries per second over the rounds' wall time.
            let clients: usize = a[4].parse().unwrap();
            let rounds: usize = a[5].parse().unwrap();
            let request: bf_types::QueryRequest = serde_json::from_value(query_for(&a[3])).unwrap();
            let (mut lat, mut wall, mut digests) = (vec![], 0.0, std::collections::BTreeSet::new());
            for _ in 0..rounds {
                let mut engines = vec![];
                for _ in 0..clients {
                    engines.push(Engine::with_config(open().await, read_config()));
                }
                let start = Arc::new(tokio::sync::Barrier::new(clients + 1));
                let tasks: Vec<_> = engines
                    .into_iter()
                    .map(|engine| {
                        let (request, ns, start) = (request.clone(), ns.to_string(), start.clone());
                        tokio::spawn(async move {
                            start.wait().await;
                            let t = Instant::now();
                            let r = engine.query(&ns, request).await.unwrap();
                            (
                                t.elapsed().as_secs_f64() * 1000.0,
                                fnv(serde_json::to_string(&r.result.rows).unwrap().as_bytes()),
                            )
                        })
                    })
                    .collect();
                start.wait().await;
                let t = Instant::now();
                for task in tasks {
                    let (ms, digest) = task.await.unwrap();
                    lat.push(ms);
                    digests.insert(digest);
                }
                wall += t.elapsed().as_secs_f64();
            }
            lat.sort_by(|a, b| a.total_cmp(b));
            let at = |q: f64| lat[((lat.len() - 1) as f64 * q).round() as usize];
            println!(
                "p50={:.1} p90={:.1} qps={:.2} digests={}",
                at(0.5),
                at(0.9),
                lat.len() as f64 / wall,
                digests.len()
            );
        }
        _ => panic!("build|tail|read|load"),
    }
}
