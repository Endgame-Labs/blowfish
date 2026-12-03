//! Many small namespaces are indexed together, not one after another: with every object-store
//! request costing real latency, the background indexer must finish a few hundred tenants in far
//! less than the sum of their passes, and keep each namespace's writes in order.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig};
use bf_storage::Storage;
use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult, path::Path,
};
use serde_json::json;
use std::{
    fmt,
    sync::Arc,
    time::{Duration, Instant},
};

/// Waits before every request, as a remote store does.
#[derive(Debug, Default)]
struct Slow {
    inner: object_store::memory::InMemory,
    inflight: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
    lists: std::sync::atomic::AtomicUsize,
    puts: std::sync::atomic::AtomicUsize,
}
impl Slow {
    /// Hold a request open for the delay, counting it while it waits.
    async fn wait(&self) {
        use std::sync::atomic::Ordering::SeqCst;
        let now = self.inflight.fetch_add(1, SeqCst) + 1;
        self.peak.fetch_max(now, SeqCst);
        tokio::time::sleep(DELAY).await;
        self.inflight.fetch_sub(1, SeqCst);
    }
}
const DELAY: Duration = Duration::from_millis(20);
impl fmt::Display for Slow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("slow store")
    }
}
#[async_trait]
impl ObjectStore for Slow {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        self.puts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.wait().await;
        self.inner.put_opts(path, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        path: &Path,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.wait().await;
        self.inner.put_multipart_opts(path, opts).await
    }
    async fn get_opts(&self, path: &Path, opts: GetOptions) -> StoreResult<GetResult> {
        self.wait().await;
        self.inner.get_opts(path, opts).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.inner.delete_stream(paths)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.lists.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let inner = self.inner.list(prefix);
        futures::stream::once(async move {
            tokio::time::sleep(DELAY).await;
            inner
        })
        .flatten()
        .boxed()
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.wait().await;
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StoreResult<()> {
        self.wait().await;
        self.inner.copy_opts(from, to, opts).await
    }
}

fn vector(id: usize) -> Vec<f32> {
    (0..16)
        .map(|d| ((id * 7919 + d * 104_729) as f64).sin() as f32)
        .collect()
}

async fn updating(engine: &Engine, ns: &str) -> bool {
    engine.metadata(ns).await.unwrap()["index"]["status"] == json!("updating")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_few_hundred_tenants_index_together_and_keep_their_order() {
    const TENANTS: usize = 200;
    let slow = Arc::new(Slow::default());
    let store = Storage::from_backend(slow.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let engine = Engine::with_config(
        store,
        EngineConfig {
            index_age: Duration::from_millis(200),
            index_interval: Duration::from_millis(10),
            recall_sample_rate: 0.0,
            ..Default::default()
        },
    );
    // Each tenant gets two writes: the second overwrites some of the first's rows, so a pass that
    // ran out of order would leave the older value visible.
    let writes = futures::stream::iter(0..TENANTS)
        .map(|t| {
            let engine = engine.clone();
            async move {
                let ns = format!("tenant-{t}");
                for round in 0..2usize {
                    let rows: Vec<_> = (0..20usize)
                        .map(|n| json!({"id": n, "vector": vector(n + t), "text": format!("round {round} row {n}")}))
                        .collect();
                    engine
                        .write(
                            &ns,
                            serde_json::from_value(json!({
                                "distance_metric": "euclidean_squared",
                                "schema": {"text": {"type": "string", "full_text_search": true}},
                                "upsert_rows": rows,
                            }))
                            .unwrap(),
                        )
                        .await
                        .unwrap();
                }
            }
        })
        .buffer_unordered(32)
        .collect::<Vec<_>>()
        .await;
    drop(writes);
    // From here only the background indexer and this (sequential) polling use the store.
    slow.peak.store(0, std::sync::atomic::Ordering::SeqCst);
    let start = Instant::now();
    let mut pending: Vec<usize> = (0..TENANTS).collect();
    while !pending.is_empty() {
        let mut still = Vec::new();
        for t in pending {
            if updating(&engine, &format!("tenant-{t}")).await {
                still.push(t);
            }
        }
        pending = still;
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "{} of {TENANTS} tenants still unindexed after {:?}",
            pending.len(),
            start.elapsed()
        );
    }
    // Polling is one request at a time: many requests in flight at once are indexer passes,
    // each waiting on its own round trips, overlapping.
    let peak = slow.peak.load(std::sync::atomic::Ordering::SeqCst);
    assert!(peak >= 8, "indexer passes did not overlap (peak {peak})");
    // Quiet: every namespace is indexed and nobody writes. Checking for another writer costs one
    // HEAD of the next WAL slot, so the indexer lists and writes nothing (a whole pass per idle
    // namespace, as the sweep used to cost, would show here as hundreds of lists).
    let (lists, puts) = (
        slow.lists.load(std::sync::atomic::Ordering::SeqCst),
        slow.puts.load(std::sync::atomic::Ordering::SeqCst),
    );
    tokio::time::sleep(Duration::from_secs(3)).await;
    let lists = slow.lists.load(std::sync::atomic::Ordering::SeqCst) - lists;
    let puts = slow.puts.load(std::sync::atomic::Ordering::SeqCst) - puts;
    assert_eq!(
        (lists, puts),
        (0, 0),
        "idle indexer made requests beyond HEADs"
    );
    for t in [0usize, 77, TENANTS - 1] {
        let request = serde_json::from_value(
            json!({"rank_by": ["vector", "ANN", vector(3 + t)], "top_k": 3, "include_attributes": ["id", "text"]}),
        )
        .unwrap();
        let rows = engine
            .query(&format!("tenant-{t}"), request)
            .await
            .unwrap()
            .result
            .rows
            .unwrap();
        assert_eq!(rows[0]["id"], json!(3));
        assert_eq!(rows[0]["text"], json!("round 1 row 3"));
    }
    engine.shutdown(Duration::from_secs(5)).await;
}
