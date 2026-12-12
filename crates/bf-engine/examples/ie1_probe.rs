//! Round IE1: bytes read and time for id-ordered queries with and without a pattern filter.
//! Usage: ie1_probe [--rows N] [--url URL] [--asc|--desc]
//! Builds a namespace (`name` is unique per row; every 10th contains "foo", every 10,000th "bar"),
//! indexes it, then runs each query on a fresh engine (cold) and again on the same engine (warm).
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
    let dir = tempfile::tempdir_in(std::path::Path::new(&argument("--scratch", ".scratch/ie1")))?;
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
    let engine = Engine::with_config(Storage::open(&cfg).await?, config.clone());
    let ns = format!("ie1-{}", uuid::Uuid::new_v4());
    for first in (0..rows).step_by(20000) {
        let docs: Vec<_> = (first..(first + 20000).min(rows))
            .map(|id| {
                let tag = if id % 10000 == 5000 { "bar" } else if id % 10 == 3 { "foo" } else { "baz" };
                json!({"id":id,"name":format!("user-{id:07}-{tag}-{}", id.wrapping_mul(2654435761) % 100003),"n":id%7})
            })
            .collect();
        let req = if first == 0 {
            json!({"schema":{"name":{"type":"string","regex":true,"glob":true}},"upsert_rows":docs})
        } else {
            json!({"upsert_rows":docs})
        };
        engine.write(&ns, serde_json::from_value(req)?).await?;
        engine.index_namespace(&ns, true).await?;
    }
    while engine.index_namespace(&ns, true).await? {}
    drop(engine);
    let dir_s = argument("--order", "asc");
    let shapes = [
        ("nofilter", json!(null)),
        ("glob-common", json!(["name", "Glob", "*-foo-*"])),
        ("glob-rare", json!(["name", "Glob", "*-bar-*"])),
        ("glob-absent", json!(["name", "Glob", "*-qux-*"])),
        ("regex-common", json!(["name", "Regex", "-foo-"])),
        ("regex-rare", json!(["name", "Regex", "-bar-"])),
        ("regex-absent", json!(["name", "Regex", "-qux-"])),
    ];
    for (label, f) in shapes {
        let mut body = json!({"rank_by":["id",dir_s],"limit":10});
        if !f.is_null() {
            body["filters"] = f;
        }
        let e = Engine::with_config(
            Storage::open(&StorageConfig {
                read_only: true,
                ..cfg.clone()
            })
            .await?,
            config.clone(),
        );
        for pass in ["cold", "warm"] {
            let t = Instant::now();
            let (r, d) = e
                .query_with_diagnostics(&ns, serde_json::from_value(body.clone())?)
                .await?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (reqs, bytes) = d
                .backend
                .iter()
                .fold((0, 0), |a, m| (a.0 + m.requests, a.1 + m.bytes));
            let v = serde_json::to_value(&r)?;
            let ids: Vec<_> = v["rows"]
                .as_array()
                .map(|a| a.iter().map(|x| x["id"].clone()).collect())
                .unwrap_or_default();
            println!(
                "{label:14} {pass} {ms:8.1} ms {reqs:5} reqs {bytes:10} bytes rows={} first={:?}",
                ids.len(),
                ids.first()
            );
        }
        e.shutdown(std::time::Duration::from_secs(5)).await;
    }
    Ok(())
}
