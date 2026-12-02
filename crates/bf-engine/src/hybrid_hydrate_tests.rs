//! Round C62: a hybrid (multi-query plus RRF) query hydrates documents only for its final
//! winners. `measure` counts `docs.bfc` reads and times queries over a latency-injecting store.
use super::*;
use async_trait::async_trait;
use bf_storage::Storage;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
};
use serde_json::{Value, json};
use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Counts ranged GETs and bytes (all files, and `docs.bfc` alone) and sleeps per GET.
#[derive(Debug, Default)]
struct Counting {
    inner: object_store::memory::InMemory,
    gets: AtomicU64,
    bytes: AtomicU64,
    doc_gets: AtomicU64,
    doc_bytes: AtomicU64,
    delay_ms: AtomicU64,
}
impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Counting")
    }
}
impl Counting {
    fn reset(&self) {
        for a in [&self.gets, &self.bytes, &self.doc_gets, &self.doc_bytes] {
            a.store(0, Ordering::SeqCst);
        }
    }
    fn snapshot(&self) -> [u64; 4] {
        [&self.gets, &self.bytes, &self.doc_gets, &self.doc_bytes].map(|a| a.load(Ordering::SeqCst))
    }
}
#[async_trait]
impl ObjectStore for Counting {
    async fn put_opts(
        &self,
        p: &Path,
        data: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(p, data, opts).await
    }
    async fn put_multipart_opts(
        &self,
        p: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(p, opts).await
    }
    async fn get_opts(&self, p: &Path, opts: GetOptions) -> object_store::Result<GetResult> {
        if let Some(object_store::GetRange::Bounded(range)) = &opts.range {
            let n = range.end - range.start;
            self.gets.fetch_add(1, Ordering::SeqCst);
            self.bytes.fetch_add(n, Ordering::SeqCst);
            if p.as_ref().ends_with("docs.bfc") {
                self.doc_gets.fetch_add(1, Ordering::SeqCst);
                self.doc_bytes.fetch_add(n, Ordering::SeqCst);
            }
            let ms = self.delay_ms.load(Ordering::Relaxed);
            if ms > 0 {
                tokio::time::sleep(Duration::from_millis(ms)).await;
            }
        }
        self.inner.get_opts(p, opts).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(paths)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

fn mix(mut seed: u64) -> u64 {
    seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    seed ^= seed >> 30;
    seed = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    seed ^= seed >> 27;
    seed = seed.wrapping_mul(0x94d0_49bb_1331_11eb);
    seed ^ (seed >> 31)
}
fn vector(id: u64) -> Vec<f32> {
    (0..16)
        .map(|i| (mix(id * 31 + i) >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
        .collect()
}
fn words(id: u64, n: u64, vocab: u64) -> String {
    (0..n)
        .map(|i| format!("w{}", mix(id * 977 + i) % vocab))
        .collect::<Vec<_>>()
        .join(" ")
}
fn row(id: u64, version: u64) -> Value {
    json!({
        "id": id, "vector": vector(id + version * 1_000_003),
        "title": words(id + version * 7919, 4, 300),
        "text": words(id + version * 104_729, 60, 300),
    })
}

async fn build(rows: u64, segments: u64) -> (Arc<Counting>, Storage, Engine) {
    let backend = Arc::new(Counting::default());
    let store = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let engine = Engine::with_config(
        store.clone(),
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            compaction_segments: usize::MAX,
            defer_compaction_segments: usize::MAX,
            ..Default::default()
        },
    );
    let per = rows / segments;
    for s in 0..segments {
        let batch: Vec<_> = (s * per..(s + 1) * per).map(|id| row(id, 0)).collect();
        let mut body = json!({"upsert_rows": batch});
        if s == 0 {
            body["distance_metric"] = json!("cosine_distance");
            body["schema"] = json!({
                "title": {"type": "string", "full_text_search": true},
                "text": {"type": "string", "full_text_search": true},
            });
        }
        engine
            .write("h", serde_json::from_value(body).unwrap())
            .await
            .unwrap();
        engine.index_namespace("h", true).await.unwrap();
    }
    (backend, store, engine)
}

fn hybrid(q: u64, limit: usize, sub: usize, attrs: [&[&str]; 2]) -> bf_types::QueryRequest {
    serde_json::from_value(json!({
        "queries": [
            {"rank_by": ["vector", "ANN", vector(q * 13 + 5)], "top_k": sub, "include_attributes": attrs[0]},
            {"rank_by": ["text", "BM25", words(q * 7 + 1, 2, 300)], "top_k": sub, "include_attributes": attrs[1]},
        ],
        "rerank_by": ["RRF"], "limit": limit,
    }))
    .unwrap()
}

/// `cargo test -p bf-engine --release hybrid_hydrate_measure -- --ignored --nocapture`
///
/// `full` returns `title` and `text` from both subqueries (today's cost). `ids` returns IDs only:
/// the floor for a path that fuses first. `ids+winners` adds, after the IDs-only query, a read of
/// only the final winners' attributes with the index files already warm, a proxy for a later
/// hydration stage.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn hybrid_hydrate_measure() {
    let (backend, _store, engine) = build(20_000, 4).await;
    let both: [&[&str]; 2] = [&["title", "text"], &["title", "text"]];
    let none: [&[&str]; 2] = [&[], &[]];
    for delay in [0u64, 25] {
        backend.delay_ms.store(delay, Ordering::SeqCst);
        for (limit, sub) in [(10, 10), (10, 20), (100, 100), (100, 200)] {
            for mode in ["full", "ids", "ids+winners"] {
                let mut times = vec![];
                let mut counts = [0u64; 4];
                let n = 15;
                for q in 0..n {
                    engine.drop_caches().await;
                    backend.reset();
                    let t = Instant::now();
                    let attrs = if mode == "full" { both } else { none };
                    let r = engine.query("h", hybrid(q, limit, sub, attrs)).await.unwrap();
                    let rows = r.results.unwrap().remove(0).rows.unwrap();
                    assert_eq!(rows.len(), limit);
                    if mode == "ids+winners" {
                        let ids: Vec<_> = rows.iter().map(|r| r["id"].clone()).collect();
                        let hydrate = serde_json::from_value(json!({
                            "filters": ["id", "In", ids], "rank_by": ["id", "asc"],
                            "top_k": limit, "include_attributes": ["title", "text"],
                        }))
                        .unwrap();
                        let got = engine.query("h", hydrate).await.unwrap();
                        assert_eq!(got.result.rows.unwrap().len(), limit);
                    }
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                    for (c, s) in counts.iter_mut().zip(backend.snapshot()) {
                        *c += s;
                    }
                }
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "MEASURE delay={delay}ms limit={limit} sub={sub} {mode} p50={:.1} p90={:.1} gets={:.1} bytes={:.0} doc_gets={:.1} doc_bytes={:.0}",
                    times[times.len() / 2],
                    times[times.len() * 9 / 10],
                    counts[0] as f64 / n as f64,
                    counts[1] as f64 / n as f64,
                    counts[2] as f64 / n as f64,
                    counts[3] as f64 / n as f64,
                );
            }
        }
    }
}
