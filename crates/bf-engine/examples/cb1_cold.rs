//! Round CB1: cold text and hybrid queries through the engine, one fresh engine per process.
//! Usage: cb1_cold storage.json bodies.json shape count
//! `bodies.json` is `bench/hybrid/cold_latency.py gen` output. Prints one JSON line per query with its
//! wall time, snapshot and execution time, and the backend requests and bytes by stage, then a
//! digest of every answer (ids and `$dist`). Start from an empty disk cache.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use bf_types::QueryRequest;
use serde_json::json;
use std::{error::Error, hash::Hasher, time::Instant};
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 5 {
        return Err("usage: cb1_cold storage.json bodies.json shape count".into());
    }
    let mut storage: StorageConfig = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    storage.read_only = true;
    let bodies: serde_json::Value = serde_json::from_slice(&std::fs::read(&args[2])?)?;
    let count: usize = args[4].parse()?;
    let started = Instant::now();
    let e = Engine::with_config(
        Storage::open(&storage).await?,
        EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            ..EngineConfig::from_env()
        },
    );
    println!(
        "{}",
        json!({"open_ms": started.elapsed().as_secs_f64() * 1e3})
    );
    let namespace = std::env::var("CB1_NAMESPACE").unwrap_or_else(|_| "nq".into());
    let mut digest = std::collections::hash_map::DefaultHasher::new();
    let storage_handle = e.storage().clone();
    for pass in ["cold", "warm"] {
        if pass == "warm" {
            println!(
                "{}",
                json!({"memory_tier_bytes": storage_handle.memory_tier_bytes()})
            );
        }
        for b in bodies[&args[3]].as_array().unwrap().iter().take(count) {
            let request: QueryRequest = serde_json::from_str(b["body"].as_str().unwrap())?;
            let start = Instant::now();
            let t0_us = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_micros() as u64);
            let (response, d) = e.query_with_diagnostics(&namespace, request).await?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let value = serde_json::to_value(&response)?;
            if pass == "cold" {
                digest.write(serde_json::to_string(&value["rows"])?.as_bytes());
            }
            let mut stages = std::collections::BTreeMap::<String, (u64, u64)>::new();
            for m in &d.backend {
                let s = stages
                    .entry(format!("{}/{}", m.stage, m.operation))
                    .or_default();
                s.0 += m.requests;
                s.1 += m.bytes;
            }
            println!(
                "{}",
                json!({"pass":pass,"t0_us":t0_us,"ms":ms,"snapshot_ms":d.snapshot_elapsed.as_secs_f64()*1e3,
                    "exec_ms":d.execution_elapsed.as_secs_f64()*1e3,"backend":stages})
            );
        }
    }
    if let Some(clients) = std::env::var("CB1_CLIENTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        let e = std::sync::Arc::new(e);
        let requests: Vec<QueryRequest> = bodies[&args[3]]
            .as_array()
            .unwrap()
            .iter()
            .take(count)
            .map(|b| serde_json::from_str(b["body"].as_str().unwrap()))
            .collect::<Result<_, _>>()?;
        let requests = std::sync::Arc::new(requests);
        let started = Instant::now();
        let mut tasks = Vec::new();
        for (c, namespace) in std::iter::repeat_n(namespace.clone(), clients).enumerate() {
            let (e, requests) = (e.clone(), requests.clone());
            tasks.push(tokio::spawn(async move {
                let mut done = 0u64;
                let mut i = c * 7;
                while started.elapsed().as_secs_f64() < 10. {
                    e.query_with_diagnostics(&namespace, requests[i % requests.len()].clone())
                        .await
                        .unwrap();
                    done += 1;
                    i += 1;
                }
                done
            }));
        }
        let mut total = 0;
        for t in tasks {
            total += t.await?;
        }
        println!(
            "{}",
            json!({"clients": clients, "qps": total as f64 / started.elapsed().as_secs_f64()})
        );
        let e = std::sync::Arc::try_unwrap(e).ok().unwrap();
        e.shutdown(std::time::Duration::from_secs(5)).await;
        return Ok(());
    }
    println!("{}", json!({"digest": format!("{:016x}", digest.finish())}));
    e.shutdown(std::time::Duration::from_secs(5)).await;
    Ok(())
}
