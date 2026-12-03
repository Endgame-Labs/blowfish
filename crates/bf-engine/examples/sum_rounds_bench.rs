//! Round H1b: warm latency and throughput of a two-field BM25 `Sum` over many segments, in
//! process on an in-memory store. Usage: `sum_rounds_bench [segments] [rows per segment]`.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use serde_json::json;
use std::{sync::Arc, time::Instant};

fn word(state: &mut u64) -> String {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    let r = *state % 1000;
    format!("w{}", (r * r) / 250)
}
fn text(state: &mut u64, n: usize) -> String {
    (0..n).map(|_| word(state)).collect::<Vec<_>>().join(" ")
}

#[tokio::main]
async fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (segments, per) = (
        args.first().copied().unwrap_or(25),
        args.get(1).copied().unwrap_or(8000),
    );
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let engine = Arc::new(Engine::with_config(
        store,
        EngineConfig {
            indexing: false,
            retention: std::time::Duration::ZERO,
            compaction_segments: 1024,
            recall_sample_rate: 0.0,
            ..Default::default()
        },
    ));
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for s in 0..segments {
        let rows: Vec<_> = (0..per)
            .map(|i| {
                json!({"id": s * per + i, "title": text(&mut rng, 6), "text": text(&mut rng, 40)})
            })
            .collect();
        engine
            .write(
                "t",
                serde_json::from_value::<WriteRequest>(json!({"schema": {
                "title": {"type": "string", "full_text_search": true},
                "text": {"type": "string", "full_text_search": true}}, "upsert_rows": rows}))
                .unwrap(),
            )
            .await
            .unwrap();
        engine.index_namespace("t", true).await.unwrap();
    }
    let queries: Arc<Vec<QueryRequest>> = Arc::new(
        (0..200)
            .map(|_| {
                serde_json::from_value(json!({"rank_by": ["Sum", [
                    ["title", "BM25", text(&mut rng, 4)], ["text", "BM25", text(&mut rng, 4)]]],
                    "top_k": 10, "include_attributes": ["id"]}))
                .unwrap()
            })
            .collect(),
    );
    for q in queries.iter() {
        engine.query("t", q.clone()).await.unwrap();
    }
    for clients in [1usize, 16] {
        let started = Instant::now();
        let total = if clients == 1 { 400 } else { 3200 };
        let mut tasks = vec![];
        for c in 0..clients {
            let (engine, queries) = (engine.clone(), queries.clone());
            tasks.push(tokio::spawn(async move {
                let mut times = vec![];
                for i in 0..total / clients {
                    let q = &queries[(c * 31 + i) % queries.len()];
                    let t = Instant::now();
                    engine.query("t", q.clone()).await.unwrap();
                    times.push(t.elapsed().as_micros());
                }
                times
            }));
        }
        let mut times: Vec<u128> = vec![];
        for t in tasks {
            times.extend(t.await.unwrap());
        }
        times.sort_unstable();
        println!(
            "{segments} segments, {clients} clients: {:.0} q/s, p50 {:.2} ms, p90 {:.2} ms",
            times.len() as f64 / started.elapsed().as_secs_f64(),
            times[times.len() / 2] as f64 / 1000.0,
            times[times.len() * 9 / 10] as f64 / 1000.0
        );
    }
    println!("{:?}", bf_engine::sum_outcomes());
}
