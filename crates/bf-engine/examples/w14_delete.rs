//! Round W14: time `deletes: [ids]` on a local namespace, with a per-stage breakdown.
//!
//! `--mode build --dir D --rows N` writes N rows (a 32-d f16 vector, a text field, and `bucket`,
//! `group`, and `n` attributes) and indexes them into segments. `--mode run --dir D --batch B
//! --total T --writers W` deletes the IDs `[start, start + T)` in batches of B from W concurrent
//! writers and prints wall time, rows deleted, and the commit-stage totals as JSON. Run it on a
//! private copy of the built directory.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use metrics::{Counter, Gauge, Histogram, HistogramFn, Key, KeyName, Metadata, Recorder, Unit};
use serde_json::json;
use std::{
    collections::BTreeMap,
    error::Error,
    sync::{Arc, Mutex},
    time::Instant,
};

type Stages = Arc<Mutex<BTreeMap<String, (u64, f64)>>>;
struct Stage(Stages, String);
impl HistogramFn for Stage {
    fn record(&self, value: f64) {
        let mut map = self.0.lock().unwrap();
        let e = map.entry(self.1.clone()).or_default();
        e.0 += 1;
        e.1 += value;
    }
}
struct Capture(Stages);
impl Recorder for Capture {
    fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: metrics::SharedString) {}
    fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: metrics::SharedString) {}
    fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: metrics::SharedString) {}
    fn register_counter(&self, _: &Key, _: &Metadata<'_>) -> Counter {
        Counter::noop()
    }
    fn register_gauge(&self, _: &Key, _: &Metadata<'_>) -> Gauge {
        Gauge::noop()
    }
    fn register_histogram(&self, key: &Key, _: &Metadata<'_>) -> Histogram {
        if key.name() != "blowfish_commit_stage_seconds" {
            return Histogram::noop();
        }
        let stage = key
            .labels()
            .find(|l| l.key() == "stage")
            .map(|l| l.value().to_string())
            .unwrap_or_default();
        Histogram::from_arc(Arc::new(Stage(self.0.clone(), stage)))
    }
}

fn argument(name: &str, default: &str) -> String {
    let args: Vec<_> = std::env::args().collect();
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.into())
}
fn vector(id: usize) -> Vec<f32> {
    let mut s = id as u64 * 2654435761 + 17;
    (0..32)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}
fn row(id: usize) -> serde_json::Value {
    json!({"id":id,"vector":vector(id),
        "text":format!("term{} term{} term{} search engine word{}",id%4096,(id*17+7)%4096,(id*31)%977,id%13),
        "bucket":id%16,"group":format!("g{}",id%100),"n":id as i64})
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let stages: Stages = Default::default();
    metrics::set_global_recorder(Capture(stages.clone()))?;
    let dir = std::fs::canonicalize(argument("--dir", ""))?;
    let store = Storage::open(&StorageConfig {
        url: format!("file://{}", dir.display()),
        ..Default::default()
    })
    .await?;
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    };
    let engine = Engine::with_config(store, config);
    let ns = "w14";
    if argument("--mode", "run") == "build" {
        let rows: usize = argument("--rows", "1000000").parse()?;
        let batch = 50_000;
        for first in (0..rows).step_by(batch) {
            let docs: Vec<_> = (first..(first + batch).min(rows)).map(row).collect();
            let request = if first == 0 {
                json!({"distance_metric":"cosine_distance","schema":{"text":{"type":"string","full_text_search":true},
                    "vector":{"type":"[32]f16","ann":true},"bucket":{"type":"int","filterable":true},
                    "group":{"type":"string","filterable":true},"n":{"type":"int"}},"upsert_rows":docs})
            } else {
                json!({"upsert_rows":docs})
            };
            engine.write(ns, serde_json::from_value(request)?).await?;
            engine.index_namespace(ns, true).await?;
            eprintln!("built {}", (first + batch).min(rows));
        }
        while engine.index_namespace(ns, true).await? {}
        return Ok(());
    }
    let batch: usize = argument("--batch", "10000").parse()?;
    let total: usize = argument("--total", "100000").parse()?;
    let start: usize = argument("--start", "0").parse()?;
    let writers: usize = argument("--writers", "1").parse()?;
    // Warm the namespace (state open) before timing.
    engine
        .write(
            ns,
            serde_json::from_value(json!({"deletes":[u64::MAX >> 2]}))?,
        )
        .await?;
    stages.lock().unwrap().clear();
    // Requests are parsed before the clock starts: the HTTP layer does that work, not the engine.
    let requests: Arc<Vec<Mutex<Option<bf_types::WriteRequest>>>> = Arc::new(
        (0..total.div_ceil(batch))
            .map(|i| {
                let first = start + i * batch;
                let ids: Vec<usize> = (first..(first + batch).min(start + total)).collect();
                Mutex::new(Some(
                    serde_json::from_value(json!({"deletes":ids})).unwrap(),
                ))
            })
            .collect(),
    );
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let affected = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let t = Instant::now();
    let mut tasks = vec![];
    for _ in 0..writers {
        let (engine, next, affected, requests) = (
            engine.clone(),
            next.clone(),
            affected.clone(),
            requests.clone(),
        );
        tasks.push(tokio::spawn(async move {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let Some(request) = requests.get(i) else {
                    break;
                };
                let request = request.lock().unwrap().take().unwrap();
                let r = engine.write(ns, request).await.unwrap();
                affected.fetch_add(r.rows_affected, std::sync::atomic::Ordering::SeqCst);
            }
        }));
    }
    for t in tasks {
        t.await?;
    }
    let wall = t.elapsed().as_secs_f64();
    let stages: BTreeMap<_, _> = stages
        .lock()
        .unwrap()
        .iter()
        .map(|(k, (n, s))| {
            (
                k.clone(),
                json!({"n":n,"seconds":(s*1000.0).round()/1000.0}),
            )
        })
        .collect();
    println!(
        "{}",
        json!({"batch":batch,"total":total,"writers":writers,"wall_s":wall,
            "ids_per_s":total as f64/wall,"rows_affected":affected.load(std::sync::atomic::Ordering::SeqCst),"stages":stages})
    );
    Ok(())
}
