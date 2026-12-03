//! Round ST1: an NB3-shaped many-tenant load, in process, on a local file store in single-writer
//! mode (so the strong-read WAL probe is skipped, as SC1 does).
//!
//! `st1_tenants build <dir> <tenants> <dims>` writes `<tenants>` namespaces `t0..` of 20 to 5,000
//! rows (log-uniform) and waits for each to be indexed.
//! `st1_tenants run <dir> <tenants> <dims> <rounds>` queries each tenant `rounds` times (the
//! first round is a warm-up), prints p50 and p90 per size class, recall@10 against a brute-force
//! scan of the same vectors, and RSS. Vectors are regenerated from a per-tenant seed.
use bf_alloc as _;
use bf_engine::{Engine, EngineConfig};
use bf_storage::Storage;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 2001) as f32 / 1000.0 - 1.0
    }
}

fn size_of(t: usize) -> usize {
    let mut r = Rng(t as u64 * 7919 + 1);
    let u = (r.next() % 10_000) as f64 / 10_000.0;
    (20.0 * (250.0f64).powf(u)) as usize
}

/// Tenant `t`'s vectors, rounded to f16 like the stored ones.
fn vectors(t: usize, d: usize) -> Vec<Vec<f32>> {
    let mut r = Rng(t as u64 + 1000);
    let centers: Vec<Vec<f32>> = (0..4).map(|_| (0..d).map(|_| r.unit()).collect()).collect();
    (0..size_of(t))
        .map(|i| {
            centers[i % 4]
                .iter()
                .map(|c| half::f16::from_f32(c + 0.6 * r.unit()).to_f32())
                .collect()
        })
        .collect()
}

/// Process CPU seconds (user plus system) so far.
fn cpu_s() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let f: Vec<&str> = s.rsplit(')').next().unwrap().split_whitespace().collect();
    (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) / 100.0
}

fn rss_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap();
    s.split_whitespace().nth(1).unwrap().parse::<f64>().unwrap() * 4096.0 / 1e6
}

async fn open(dir: &str, single: bool) -> Storage {
    Storage::open(&bf_storage::StorageConfig {
        url: format!("file://{dir}"),
        single_writer: single,
        ..Default::default()
    })
    .await
    .unwrap()
}

#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[3].parse().unwrap();
    let d: usize = a[4].parse().unwrap();
    match a[1].as_str() {
        "build" => {
            let engine = Engine::with_config(
                open(&a[2], true).await,
                EngineConfig {
                    recall_sample_rate: 0.0,
                    ..Default::default()
                },
            );
            for t in 0..n {
                let vs = vectors(t, d);
                for (c, chunk) in vs.chunks(2000).enumerate() {
                    let docs: Vec<Value> = chunk
                        .iter()
                        .enumerate()
                        .map(|(i, v)| json!({"id": c * 2000 + i, "vector": v}))
                        .collect();
                    let mut req = json!({"upsert_rows": docs});
                    if c == 0 {
                        req["distance_metric"] = json!("cosine_distance");
                        req["schema"] =
                            json!({"vector": {"type": format!("[{d}]f16"), "ann": true}});
                    }
                    engine
                        .write(&format!("t{t}"), serde_json::from_value(req).unwrap())
                        .await
                        .unwrap();
                }
            }
            for t in 0..n {
                loop {
                    let m = engine.metadata(&format!("t{t}")).await.unwrap();
                    if m["index"]["status"] == "up-to-date" {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            }
            engine.shutdown(Duration::from_secs(120)).await;
        }
        "run" => {
            let rounds: usize = a[5].parse().unwrap();
            let engine = Engine::with_config(
                open(&a[2], true).await,
                EngineConfig {
                    indexing: false,
                    recall_sample_rate: 0.0,
                    ..Default::default()
                },
            );
            let rss0 = rss_mb();
            // (rows, latencies, recall hits, total)
            let classes = [
                ("tail<100", 0, 100),
                ("mid", 100, 1000),
                ("hot>=1000", 1000, usize::MAX),
            ];
            let mut lats: Vec<Vec<f64>> = vec![vec![]; 3];
            let (mut hit, mut tot) = (0usize, 0usize);
            let mut rng = Rng(42);
            let only = std::env::var("ST1_CLASS").ok();
            let recall = std::env::var_os("ST1_RECALL").is_some();
            let (mut cpu, mut queries) = (0f64, 0usize);
            for round in 0..rounds {
                for t in 0..n {
                    let rows = size_of(t);
                    let class = classes
                        .iter()
                        .position(|c| rows >= c.1 && rows < c.2)
                        .unwrap();
                    if only
                        .as_deref()
                        .is_some_and(|o| !classes[class].0.starts_with(o))
                    {
                        continue;
                    }
                    let vs = vectors(t, d);
                    let base = &vs[(rng.next() as usize) % vs.len()];
                    let q: Vec<f32> = base.iter().map(|x| x + 0.2 * rng.unit()).collect();
                    let req: bf_types::QueryRequest = serde_json::from_value(
                        json!({"rank_by": ["vector", "ANN", q], "top_k": 10}),
                    )
                    .unwrap();
                    let s = Instant::now();
                    let c0 = cpu_s();
                    let r = engine.query(&format!("t{t}"), req).await.unwrap();
                    let ms = s.elapsed().as_secs_f64() * 1e3;
                    if round == 0 {
                        continue;
                    }
                    cpu += cpu_s() - c0;
                    queries += 1;
                    let c = class;
                    lats[c].push(ms);
                    if !recall {
                        continue;
                    }
                    let mut truth: Vec<(f64, usize)> = vs
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
                            for (x, y) in q.iter().zip(v) {
                                dot += f64::from(*x) * f64::from(*y);
                                na += f64::from(*x) * f64::from(*x);
                                nb += f64::from(*y) * f64::from(*y);
                            }
                            (1.0 - dot / (na.sqrt() * nb.sqrt()), i)
                        })
                        .collect();
                    truth.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let want: Vec<String> =
                        truth.iter().take(10).map(|x| x.1.to_string()).collect();
                    let got: Vec<String> = r
                        .result
                        .rows
                        .as_deref()
                        .unwrap_or_default()
                        .iter()
                        .map(|row| serde_json::to_value(row).unwrap()["id"].to_string())
                        .collect();
                    hit += want.iter().filter(|w| got.contains(w)).count();
                    tot += want.len().min(10);
                }
            }
            for (i, c) in classes.iter().enumerate() {
                let l = &mut lats[i];
                l.sort_by(|a, b| a.total_cmp(b));
                if l.is_empty() {
                    continue;
                }
                println!(
                    "{:10} n={:5} p50_ms={:.2} p90_ms={:.2}",
                    c.0,
                    l.len(),
                    l[l.len() / 2],
                    l[l.len() * 9 / 10]
                );
            }
            println!(
                "cpu_ms_per_query={:.2} recall@10={:.4} rss_start_mb={rss0:.0} rss_end_mb={:.0}",
                cpu * 1e3 / queries.max(1) as f64,
                hit as f64 / tot.max(1) as f64,
                rss_mb()
            );
        }
        _ => panic!("build|run"),
    }
}
