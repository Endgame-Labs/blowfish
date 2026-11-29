//! Round W10: build a frozen, unindexed WAL backlog on a local store, then time a cold strong
//! read (a fresh engine replays the whole backlog). `write <dir> <rows> <rows-per-entry>` builds
//! it; `read <dir> <ns-count-check>` times one cold strong count and prints peak RSS.
use bf_alloc as _; // jemalloc, as the server runs
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::json;
use std::time::Instant;

fn random(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*seed >> 32) as u32 as f64 / u32::MAX as f64 * 2.0 - 1.0) as f32
}
fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .unwrap_or(0.0)
        / 1024.0
}
async fn open(dir: &str) -> Storage {
    Storage::open(&StorageConfig {
        url: format!("file://{dir}"),
        ..Default::default()
    })
    .await
    .unwrap()
}
fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::fs::canonicalize(&a[2]).unwrap();
    let dir = dir.to_str().unwrap();
    let dims = 1024usize;
    let store = open(dir).await;
    match a[1].as_str() {
        "write" => {
            let rows: usize = a[3].parse().unwrap();
            let per: usize = a[4].parse().unwrap();
            let engine = Engine::with_config(
                store,
                EngineConfig {
                    max_unindexed_bytes: u64::MAX / 4,
                    ..config()
                },
            );
            let mut seed = 42u64;
            for first in (0..rows).step_by(per) {
                let docs: Vec<_> = (first..(first + per).min(rows))
                    .map(|id| {
                        let v: Vec<f32> = (0..dims).map(|_| random(&mut seed)).collect();
                        json!({"id":id,"vector":v,"text":format!("term{} term{} search engine",id%4096,(id*17+7)%4096),"bucket":id%16})
                    })
                    .collect();
                let req = if first == 0 {
                    json!({"distance_metric":"cosine_distance","schema":{"text":{"type":"string","full_text_search":true},"vector":{"type":format!("[{dims}]f16"),"ann":true}},"upsert_rows":docs})
                } else {
                    json!({"upsert_rows":docs})
                };
                engine
                    .write("w10", serde_json::from_value(req).unwrap())
                    .await
                    .unwrap();
            }
            eprintln!("wrote {rows} rows");
        }
        "read" => {
            let engine = Engine::with_config(store, config());
            let t = Instant::now();
            let q = json!({"aggregate_by":{"n":["Count"]},"consistency":{"level":"strong"}});
            let r = engine
                .query("w10", serde_json::from_value(q).unwrap())
                .await
                .unwrap();
            println!(
                "wall_ms={:.0} peak_rss_mb={:.0} reply={}",
                t.elapsed().as_secs_f64() * 1000.0,
                peak_rss_mb(),
                serde_json::to_string(&r).unwrap()
            );
        }
        _ => panic!("write|read"),
    }
}
