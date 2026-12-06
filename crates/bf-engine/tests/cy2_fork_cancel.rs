//! A cold hybrid query forks its ANN leg onto its own blocking thread. Dropping the request
//! while that leg waits on the object store must abort the leg, not leave it running. The check
//! counts parked reads that have been dropped (progress), and never a wall-clock delay.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig};
use bf_storage::Storage;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult, path::Path,
};
use serde_json::json;
use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

#[derive(Debug, Default)]
struct Parking {
    inner: object_store::memory::InMemory,
    armed: AtomicBool,
    /// ANN reads that started and have not yet been dropped.
    parked: AtomicUsize,
    changed: tokio::sync::Notify,
}
impl fmt::Display for Parking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("parking store")
    }
}
/// Counts a parked read until its future is dropped.
struct Parked<'a>(&'a Parking);
impl Drop for Parked<'_> {
    fn drop(&mut self) {
        self.0.parked.fetch_sub(1, Ordering::SeqCst);
        self.0.changed.notify_waiters();
    }
}
#[async_trait]
impl ObjectStore for Parking {
    async fn put_opts(&self, p: &Path, b: PutPayload, o: PutOptions) -> StoreResult<PutResult> {
        self.inner.put_opts(p, b, o).await
    }
    async fn put_multipart_opts(
        &self,
        p: &Path,
        o: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(p, o).await
    }
    async fn get_opts(&self, path: &Path, opts: GetOptions) -> StoreResult<GetResult> {
        if self.armed.load(Ordering::SeqCst) && path.as_ref().contains("/ann.") {
            self.parked.fetch_add(1, Ordering::SeqCst);
            self.changed.notify_waiters();
            let _parked = Parked(self);
            std::future::pending::<()>().await;
        }
        self.inner.get_opts(path, opts).await
    }
    fn delete_stream(
        &self,
        l: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.inner.delete_stream(l)
    }
    fn list(&self, p: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(p)
    }
    async fn list_with_delimiter(&self, p: Option<&Path>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(p).await
    }
    async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(f, t, o).await
    }
}

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        search_speculation: false,
        ..Default::default()
    }
}

/// Wait until `parked` satisfies `done`, with a bound on silence (no change for a whole window),
/// not on total time.
async fn until(backend: &Parking, done: impl Fn(usize) -> bool) {
    loop {
        let changed = backend.changed.notified();
        tokio::pin!(changed);
        changed.as_mut().enable();
        if done(backend.parked.load(Ordering::SeqCst)) {
            return;
        }
        tokio::time::timeout(Duration::from_secs(300), changed)
            .await
            .expect("no read was parked or dropped for a whole stall window");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dropping_a_cold_hybrid_query_aborts_its_forked_ann_leg() {
    let backend = Arc::new(Parking::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    let vector = |id: usize| -> Vec<f32> {
        (0..16)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    let rows: Vec<_> = (0..3000)
        .map(|id| json!({"id":id,"vector":vector(id),"text":format!("term{} common", id % 64)}))
        .collect();
    writer
        .write(
            "fork",
            serde_json::from_value(json!({
                "schema":{"vector":{"type":"[16]f16","ann":true},
                          "text":{"type":"string","full_text_search":true}},
                "distance_metric":"cosine_distance","upsert_rows":rows,
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace("fork", true).await.unwrap();
    let request: bf_types::QueryRequest = serde_json::from_value(json!({
        "queries": [
            {"rank_by":["text","BM25","term5 common"],"limit":20,"include_attributes":["id"]},
            {"rank_by":["vector","ANN",vector(7)],"limit":20,"include_attributes":["id"]},
        ],
        "rerank_by": ["RRF", {"rank_constant": 60}], "limit": 10,
    }))
    .unwrap();
    // A fresh engine on a remote-style store: the first search is cold.
    let reader = Storage::from_backend(backend.clone(), Path::default(), true, false)
        .await
        .unwrap();
    let engine = Engine::with_config(reader, config());
    backend.armed.store(true, Ordering::SeqCst);
    let query = tokio::spawn({
        let engine = engine.clone();
        async move { engine.query("fork", request).await }
    });
    until(&backend, |parked| parked > 0).await;
    // Dropping the request (aborting its task) must reach the forked leg's parked reads.
    query.abort();
    assert!(query.await.unwrap_err().is_cancelled());
    until(&backend, |parked| parked == 0).await;
    backend.armed.store(false, Ordering::SeqCst);
    // The engine still answers afterwards.
    let again: bf_types::QueryRequest = serde_json::from_value(json!({
        "rank_by":["vector","ANN",vector(7)],"limit":5,"include_attributes":["id"]
    }))
    .unwrap();
    engine.query("fork", again).await.unwrap();
}
