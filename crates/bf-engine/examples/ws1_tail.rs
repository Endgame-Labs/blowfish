//! Round WS1: a cold strong ID lookup against a namespace with an unindexed tail of external WAL
//! payloads. Runs against any store URL (a local `file://` directory or S3), identically on every
//! build, so the harness can alternate binaries (`bench/ws1/pairs.py`).
//!
//! `WS1_URL=<store url> [WS1_REGION=<region>] ws1_tail build <ns> <entries>` writes 2,000 base rows,
//! waits for them to be indexed, then writes `entries` unindexed entries of 40 rows with about 4 KB
//! of text each (an external payload of roughly 100 KB stored). Some IDs are placed in chosen
//! entries so the lookups below touch 0, 1, 4, or all of them.
//! `... ws1_tail read <ns> <case>` opens a fresh store and engine, runs one strong query, and prints
//! `ms=<wall time> rows=<digest>`. Cases: `eq0 eq1 eq4 eqall in0 in1 in4 inall`.
use bf_alloc as _;
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const BASE_ROWS: u64 = 2000;
const ROWS_PER_ENTRY: u64 = 40;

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
        url: std::env::var("WS1_URL").expect("WS1_URL"),
        region: std::env::var("WS1_REGION").ok(),
        ..Default::default()
    })
    .await
    .unwrap()
}
/// Which tail entries (0-based) write each designated ID.
fn placements() -> Vec<(u64, Vec<u64>)> {
    vec![
        (130, vec![5]),
        (131, vec![11]),
        (132, vec![17]),
        (133, vec![23]),
        (110, vec![4, 12, 20, 28]),
        (120, (0..32).collect()),
    ]
}
fn query_for(case: &str) -> Value {
    let ids: Vec<u64> = match case {
        "eq0" => vec![7],
        "eq1" => vec![130],
        "eq4" => vec![110],
        "eqall" => vec![120],
        "in0" => (1..=10).collect(),
        "in1" => vec![130, 1, 2, 3, 4, 6, 7, 8, 9, 10],
        "in4" => vec![130, 131, 132, 133, 1, 2, 3, 4, 6, 7],
        "inall" => vec![120, 1, 2, 3, 4, 6, 7, 8, 9, 10],
        other => panic!("unknown case {other}"),
    };
    let filter = if case.starts_with("eq") {
        json!(["id", "Eq", ids[0]])
    } else {
        json!(["id", "In", ids])
    };
    json!({"rank_by": ["id", "asc"], "filters": filter, "limit": {"total": 20}, "include_attributes": true,
           "consistency": {"level": "strong"}})
}
/// Round C49: S3 request latencies of one cold process, for the t=0 listing decision. `ws1_tail probe <ns>
/// seq <manifest key>` times the manifest GET (the first request, so it pays the connection), then a missing-slot GET and a
/// `wal/` listing page on the warm connection. `ws1_tail probe <ns> par` times the manifest GET and both
/// listing pages started together at t=0. One line of milliseconds; the sampler is `bench/c49/probe.sh`.
async fn probe(ns: &str, mode: &str, manifest: &str) {
    let store = open().await;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    if mode == "seq" {
        store.get(manifest).await.unwrap();
        let get = ms(t);
        let t = Instant::now();
        let _ = store.get(&format!("ns/{ns}/wal/{:020}.wal", 999_999)).await;
        let miss = ms(t);
        let t = Instant::now();
        store
            .list_page(&format!("ns/{ns}/wal/"), 1000)
            .await
            .unwrap();
        println!("get={get:.1} miss={miss:.1} list_warm={:.1}", ms(t));
    } else {
        let (g, w, d) = tokio::join!(
            async {
                store.get(manifest).await.unwrap();
                ms(t)
            },
            async {
                store
                    .list_page(&format!("ns/{ns}/wal/"), 1000)
                    .await
                    .unwrap();
                ms(t)
            },
            async {
                store
                    .list_page(&format!("ns/{ns}/wal-data/"), 1000)
                    .await
                    .unwrap();
                ms(t)
            },
        );
        println!("get={g:.1} list_wal={w:.1} list_data={d:.1}");
    }
}
#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ns = a[2].as_str();
    match a[1].as_str() {
        "probe" => probe(ns, &a[3], &a[4]).await,
        "build" => {
            let entries: u64 = a[3].parse().unwrap();
            let mut seed = 7u64;
            // `WS1_PHASE=base` builds only the indexed rows (and history) and exits; `WS1_PHASE=tail`
            // writes only the tail. Two processes, so no background job of the first (a checkpoint
            // finishing late) can index the second's entries.
            let phase = std::env::var("WS1_PHASE").unwrap_or_default();
            if phase != "tail" {
                let base = Engine::with_config(
                    open().await,
                    EngineConfig {
                        recall_sample_rate: 0.0,
                        ..Default::default()
                    },
                );
                let docs: Vec<Value> = (0..BASE_ROWS)
                    .map(|id| json!({"id": id, "text": format!("base {id}"), "n": id % 10}))
                    .collect();
                // Round C49b: `WS1_HISTORY=<n>` first writes n one-row commits (an old namespace: GC
                // never deletes commit records, so `wal/` keeps every slot of the namespace's life).
                let history: u64 = std::env::var("WS1_HISTORY")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                for chunk in (0..history).collect::<Vec<_>>().chunks(1) {
                    let writes = chunk.iter().map(|h| {
                        let id = 3_000_000 + h;
                        base.write(
                            ns,
                            serde_json::from_value(json!({
                                "upsert_rows": [{"id": id, "text": "history", "n": 1}],
                                "schema": {"text": {"type": "string"}}
                            }))
                            .unwrap(),
                        )
                    });
                    for r in futures::future::join_all(writes).await {
                        r.unwrap();
                    }
                }
                base.write(
                    ns,
                    serde_json::from_value(
                        json!({"upsert_rows": docs, "schema": {"text": {"type": "string"}}}),
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
                let t = Instant::now();
                loop {
                    let m = base.metadata(ns).await.unwrap();
                    if m["index"]["status"] == "up-to-date" {
                        break;
                    }
                    assert!(t.elapsed() < Duration::from_secs(300), "never indexed");
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                base.shutdown(Duration::from_secs(30)).await;
            }
            if phase == "base" {
                eprintln!("built {ns}: base only");
                return;
            }
            let tail = Engine::with_config(
                open().await,
                EngineConfig {
                    indexing: false,
                    recall_sample_rate: 0.0,
                    max_unindexed_bytes: u64::MAX / 4,
                    ..Default::default()
                },
            );
            let place = placements();
            for e in 0..entries {
                // `WS1_MIXED=1`: odd entries are small (inline in the commit record).
                let small = std::env::var("WS1_MIXED").is_ok() && e % 2 == 1;
                let mut docs: Vec<Value> = (0..if small { 2 } else { ROWS_PER_ENTRY })
                    .map(|j| {
                        let id = 1_000_000 + e * 1000 + j;
                        let len = if small { 20 } else { 4000 };
                        json!({"id": id, "text": filler(&mut seed, len), "n": id % 10})
                    })
                    .collect();
                for (id, entries) in &place {
                    if entries.contains(&e) {
                        docs.push(json!({"id": id, "text": format!("tail {id} {e}"), "n": e}));
                    }
                }
                if e == 7 {
                    // Overwrites and deletes of base rows ride in the tail.
                    docs.push(json!({"id": 150, "text": "overwritten", "n": 99}));
                }
                let mut req = json!({"upsert_rows": docs});
                if e == 7 {
                    req["deletes"] = json!([140]);
                }
                tail.write(ns, serde_json::from_value(req).unwrap())
                    .await
                    .unwrap();
            }
            tail.shutdown(Duration::from_secs(10)).await;
            eprintln!("built {ns}: {BASE_ROWS} indexed rows, {entries} tail entries");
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
            let warm_request = request.clone();
            let now_us = || {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_micros())
            };
            eprintln!("STAGE_TIME query_start {}", now_us());
            let t = Instant::now();
            let (r, diag) = engine.query_with_diagnostics(ns, request).await.unwrap();
            let gets: u64 = diag
                .backend
                .iter()
                .filter(|m| m.operation.starts_with("get"))
                .map(|m| m.requests)
                .sum();
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            eprintln!("STAGE_TIME query_end {}", now_us());
            if std::env::var("WS1_WARM").is_ok() {
                // Warm strong lookups in the same process (the resident checkpoint skips the tail
                // once the next slot is known to be absent). `WS1_WARM=<n>` repeats n times, and
                // the median is printed; the digest is the last answer's.
                let reps: usize = std::env::var("WS1_WARM")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|n| *n > 1)
                    .unwrap_or(1);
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
            if std::env::var("WS1_PRINT").is_ok() {
                println!("{rows}");
            }
        }
        "load" => {
            // load <ns> <clients> <seconds> <rows per write> <text bytes>: write throughput.
            let (clients, secs, rows, text): (usize, u64, u64, usize) = (
                a[3].parse().unwrap(),
                a[4].parse().unwrap(),
                a[5].parse().unwrap(),
                a[6].parse().unwrap(),
            );
            let engine = Engine::with_config(
                open().await,
                EngineConfig {
                    indexing: false,
                    recall_sample_rate: 0.0,
                    max_unindexed_bytes: u64::MAX / 4,
                    ..Default::default()
                },
            );
            engine
                .write(ns, serde_json::from_value(json!({"upsert_rows": [{"id": 0, "text": "x"}], "schema": {"text": {"type": "string"}}})).unwrap())
                .await
                .unwrap();
            let next = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1));
            let stop = Instant::now() + Duration::from_secs(secs);
            let started = Instant::now();
            let mut tasks = vec![];
            for c in 0..clients {
                let (engine, next, ns) = (engine.clone(), next.clone(), ns.to_string());
                tasks.push(tokio::spawn(async move {
                    let mut seed = c as u64 + 1;
                    let mut written = 0u64;
                    while Instant::now() < stop {
                        let first = next.fetch_add(rows, std::sync::atomic::Ordering::Relaxed);
                        let docs: Vec<Value> = (first..first + rows)
                            .map(|id| json!({"id": id, "text": filler(&mut seed, text)}))
                            .collect();
                        engine
                            .write(
                                &ns,
                                serde_json::from_value(json!({"upsert_rows": docs})).unwrap(),
                            )
                            .await
                            .unwrap();
                        written += rows;
                    }
                    written
                }));
            }
            let mut total = 0;
            for t in tasks {
                total += t.await.unwrap();
            }
            let el = started.elapsed().as_secs_f64();
            engine.shutdown(Duration::from_secs(10)).await;
            println!(
                "clients={clients} rows={total} secs={el:.1} rows_per_s={:.0}",
                total as f64 / el
            );
        }
        "waldata" => {
            // Keys left in `wal-data/` and `wal/` (round C49b: is the payload listing bounded?).
            let store = open().await;
            let data = store
                .list(&format!("ns/{ns}/wal-data/"))
                .await
                .unwrap()
                .len();
            let wal = store.list(&format!("ns/{ns}/wal/")).await.unwrap().len();
            println!("wal_keys={wal} wal_data_keys={data}");
        }
        "recsize" => {
            // Sizes of the namespace's commit records (the objects under wal/).
            let store = open().await;
            let mut sizes: Vec<u64> = store
                .list(&format!("ns/{ns}/wal/"))
                .await
                .unwrap()
                .into_iter()
                .map(|o| o.size)
                .collect();
            sizes.sort();
            let n = sizes.len().max(1) as u64;
            println!(
                "records={} mean_bytes={} p50={} max={}",
                sizes.len(),
                sizes.iter().sum::<u64>() / n,
                sizes.get(sizes.len() / 2).unwrap_or(&0),
                sizes.last().unwrap_or(&0)
            );
        }
        _ => panic!("build|read|load|recsize"),
    }
}
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100000001b3)
    })
}
