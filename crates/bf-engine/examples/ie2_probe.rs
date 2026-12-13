//! Round IE2: cold id-ordered queries over 10 segments with disjoint (time-ordered) or
//! overlapping (random) ID ranges. Usage: ie2_probe [--rows N] [--url URL] [--scratch DIR]
//! Builds each namespace, indexes it into 10 segments, then runs each query on a fresh engine and
//! prints cold ms, requests, and bytes. Bucket details come from `BENCH_ENDPOINT`, `BENCH_PROFILE`,
//! and `BENCH_REGION`; the namespaces are deleted at the end.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::json;
use std::{error::Error, time::Instant};

fn argument(name: &str, default: &str) -> String {
    let args: Vec<_> = std::env::args().collect();
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.into())
}
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let rows: usize = argument("--rows", "200000").parse()?;
    let per = rows / 10;
    let dir = tempfile::tempdir_in(std::path::Path::new(&argument("--scratch", ".scratch/ie2")))?;
    let url = match argument("--url", "").as_str() {
        "" => format!("file://{}", dir.path().canonicalize()?.display()),
        u => u.to_string(),
    };
    let cfg = StorageConfig {
        url,
        endpoint: std::env::var("BENCH_ENDPOINT").ok(),
        profile: std::env::var("BENCH_PROFILE").ok(),
        region: std::env::var("BENCH_REGION").ok(),
        ..Default::default()
    };
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.,
        ..Default::default()
    };
    let mut made = vec![];
    for mode in ["ordered", "random"] {
        let ns = format!("ie2-{mode}-{}", uuid::Uuid::new_v4());
        made.push(ns.clone());
        let engine = Engine::with_config(Storage::open(&cfg).await?, config.clone());
        for first in (0..rows).step_by(per) {
            let docs: Vec<_> = (first..first + per)
                .map(|i| {
                    let id = if mode == "ordered" { i } else { (i * 7919 + 13) % 200_003 };
                    json!({"id":id,"name":format!("user-{id:07}-{}", id.wrapping_mul(2654435761) % 100003),"n":id%10})
                })
                .collect();
            let req = if first == 0 {
                json!({"schema":{"name":{"type":"string","glob":true}},"upsert_rows":docs})
            } else {
                json!({"upsert_rows":docs})
            };
            engine.write(&ns, serde_json::from_value(req)?).await?;
            engine.index_namespace(&ns, true).await?;
        }
        while engine.index_namespace(&ns, true).await? {}
        engine.shutdown(std::time::Duration::from_secs(5)).await;
        for filtered in [false, true] {
            for order in ["asc", "desc"] {
                for limit in [10, 1000] {
                    let mut body = json!({"rank_by":["id",order],"limit":limit});
                    if filtered {
                        body["filters"] = json!(["n", "Eq", 3]);
                    }
                    let mut ms = vec![];
                    let (mut reqs, mut bytes) = (0, 0);
                    for _ in 0..5 {
                        let e = Engine::with_config(
                            Storage::open(&StorageConfig {
                                read_only: true,
                                ..cfg.clone()
                            })
                            .await?,
                            config.clone(),
                        );
                        let t = Instant::now();
                        let (_, d) = e
                            .query_with_diagnostics(&ns, serde_json::from_value(body.clone())?)
                            .await?;
                        ms.push(t.elapsed().as_secs_f64() * 1e3);
                        (reqs, bytes) = d
                            .backend
                            .iter()
                            .fold((0, 0), |a, m| (a.0 + m.requests, a.1 + m.bytes));
                        e.shutdown(std::time::Duration::from_secs(5)).await;
                    }
                    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    println!(
                        "{mode:8} {} {order:4} limit {limit:5}  p50 {:7.1} ms  max {:7.1}  {reqs:4} reqs {bytes:9} bytes",
                        if filtered { "n=3" } else { "all" },
                        ms[2],
                        ms[4]
                    );
                }
            }
        }
    }
    let engine = Engine::with_config(Storage::open(&cfg).await?, config);
    for ns in made {
        engine.delete_namespace(&ns).await.ok();
    }
    Ok(())
}
