//! Round TH1b: a burst of concurrent BM25 queries right after the tail's index was dropped (a
//! drain, or a schema change), the case where every query used to redo the same rebuild:
//! `TH1B_ROWS=300000 TH1B_CLIENTS=8 TH1B_ROUNDS=3 cargo test --release -p bf-engine --lib -- --ignored th1b_burst --nocapture`.
//! Each round makes a cold analysis cache, clears the namespace's tail index, and runs the
//! clients at once on one snapshot. It prints the burst's wall time and the process's CPU time.
use crate::{Engine, EngineConfig, indexed, read_cache};
use bf_storage::Storage;
use bf_types::{Consistency, QueryRequest};
use serde_json::json;
use std::sync::Arc;

fn process_cpu_ms() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid out-pointer for the call.
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 / 1e6
}

#[tokio::test(flavor = "multi_thread", worker_threads = 16)]
#[ignore = "timing run"]
async fn th1b_burst() {
    let env = |k: &str, d: u64| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (rows, clients, rounds) = (
        env("TH1B_ROWS", 300_000),
        env("TH1B_CLIENTS", 8),
        env("TH1B_ROUNDS", 3),
    );
    let store = Storage::open(&bf_storage::StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        max_segment_rows: 200,
        ..Default::default()
    };
    let engine = Engine::with_config(store.clone(), config.clone());
    let mut x: u64 = 88172645463325252;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut text = move || {
        (0..90)
            .map(|_| {
                let a = rnd() % 4000;
                let b = rnd() % 4000;
                format!("w{}", a.min(b) * 5)
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    engine
        .write(
            "t",
            serde_json::from_value(json!({"schema":{"text":{"type":"string","full_text_search":true}},
                "upsert_rows":(0..400u64).map(|id|json!({"id":id,"text":text()})).collect::<Vec<_>>()}))
            .unwrap(),
        )
        .await
        .unwrap();
    engine.index_namespace("t", true).await.unwrap();
    for start in (400..400 + rows).step_by(5000) {
        let end = (start + 5000).min(400 + rows);
        engine
            .write(
                "t",
                serde_json::from_value(json!({"upsert_rows":(start..end).map(|id|json!({"id":id,"text":text()})).collect::<Vec<_>>()}))
                .unwrap(),
            )
            .await
            .unwrap();
    }
    let (state, _) = engine.snapshot("t", &Consistency::Strong).await.unwrap();
    let req: QueryRequest =
        serde_json::from_value(json!({"rank_by":["text","BM25","w5 w100 w2000 w15"],"top_k":10}))
            .unwrap();
    for round in 0..rounds {
        // A cold analysis cache, as after a drain, and no index.
        let ctx =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(16 << 30, 2)));
        state.tail_text.clear();
        let (cpu, wall) = (process_cpu_ms(), std::time::Instant::now());
        let tasks: Vec<_> = (0..clients)
            .map(|_| {
                let (store, state, req, config, ctx) = (
                    store.clone(),
                    state.clone(),
                    req.clone(),
                    config.clone(),
                    ctx.clone(),
                );
                tokio::spawn(read_cache::scope(ctx, async move {
                    let started = std::time::Instant::now();
                    indexed::execute(&store, &state, &req, &config, false)
                        .await
                        .unwrap();
                    started.elapsed().as_secs_f64() * 1e3
                }))
            })
            .collect();
        let mut each = vec![];
        for task in tasks {
            each.push(task.await.unwrap());
        }
        let wall = wall.elapsed().as_secs_f64() * 1e3;
        let cpu = process_cpu_ms() - cpu;
        each.sort_by(|a, b| a.total_cmp(b));
        println!(
            "TH1B round={round} rows={rows} clients={clients} wall_ms={wall:.0} cpu_ms={cpu:.0} first_ms={:.0} last_ms={:.0}",
            each[0],
            each[each.len() - 1]
        );
    }
}
