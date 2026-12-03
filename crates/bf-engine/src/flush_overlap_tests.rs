//! A load-sized flush builds the next range while it uploads and publishes (see
//! `indexer::lookahead`): the next range's build overlaps, its publication follows in WAL order,
//! a failed or lost predecessor never publishes it, and a crash leaves only garbage.
use super::*;
use async_trait::async_trait;
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult, path::Path,
};
use serde_json::json;
use std::{
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

/// An in-memory store that can hold the first live-rows upload of a segment (the last step of a
/// segment build, after all its CPU work), and fail the next manifest write.
struct Gate {
    inner: object_store::memory::InMemory,
    armed: AtomicBool,
    release: tokio::sync::Semaphore,
    live_puts: AtomicUsize,
    fail_manifest: AtomicBool,
    manifests: Mutex<Vec<String>>,
}
impl Default for Gate {
    fn default() -> Self {
        Self {
            inner: Default::default(),
            armed: Default::default(),
            release: tokio::sync::Semaphore::new(0),
            live_puts: Default::default(),
            fail_manifest: Default::default(),
            manifests: Default::default(),
        }
    }
}
impl fmt::Debug for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gate")
    }
}
impl fmt::Display for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("flush overlap gate store")
    }
}
#[async_trait]
impl ObjectStore for Gate {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        let key = path.as_ref();
        if key.contains("/segments/") && key.contains("/live.") {
            let first = self.live_puts.fetch_add(1, Ordering::SeqCst) == 0;
            if first && self.armed.swap(false, Ordering::SeqCst) {
                self.release.acquire().await.unwrap().forget();
            }
        }
        if key.starts_with("ns/t/manifest/") && self.fail_manifest.swap(false, Ordering::SeqCst) {
            return Err(object_store::Error::Generic {
                store: "flush-overlap-test",
                source: "injected publication failure".into(),
            });
        }
        let result = self.inner.put_opts(path, payload, opts).await;
        if key.starts_with("ns/t/manifest/") && result.is_ok() {
            self.manifests.lock().unwrap().push(key.to_string());
        }
        result
    }
    async fn put_multipart_opts(
        &self,
        path: &Path,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, opts).await
    }
    async fn get_opts(&self, path: &Path, opts: GetOptions) -> StoreResult<GetResult> {
        self.inner.get_opts(path, opts).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.inner.delete_stream(paths)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

fn vector(id: u32) -> Vec<f32> {
    (0..32)
        .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
        .collect()
}
fn config() -> crate::EngineConfig {
    crate::EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        // A flush of 30 rows is load-sized, and 20 more rows make the next one worth building.
        bulk_flush_rows: 20,
        ..Default::default()
    }
}
async fn engine_on(backend: Arc<dyn ObjectStore>) -> (Storage, Engine) {
    let store = Storage::from_backend(backend, Path::default(), false, false)
        .await
        .unwrap();
    let engine = Engine::with_config(store.clone(), config());
    (store, engine)
}
async fn memory_engine() -> (Storage, Engine) {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let engine = Engine::with_config(store.clone(), config());
    (store, engine)
}
/// Rows 0 to 29, then ids 20 to 59 (ten of them rewrites) and the deletion of ids 0 to 4.
async fn write_first(engine: &Engine) {
    let write: WriteRequest = serde_json::from_value(json!({
        "distance_metric":"cosine_distance",
        "schema":{"vector":{"type":"[32]f16","ann":true},"bucket":{"type":"uint","filterable":true}},
        "upsert_rows":(0..30).map(|id|json!({"id":id,"vector":vector(id),"bucket":id%4})).collect::<Vec<_>>()
    }))
    .unwrap();
    engine.write("t", write).await.unwrap();
}
async fn write_second(engine: &Engine) {
    let write: WriteRequest = serde_json::from_value(json!({
        "upsert_rows":(20..60).map(|id|json!({"id":id,"vector":vector(id + 1000),"bucket":id%4})).collect::<Vec<_>>(),
        "deletes":[0,1,2,3,4]
    }))
    .unwrap();
    engine.write("t", write).await.unwrap();
}
async fn answers(engine: &Engine) -> Vec<Vec<u8>> {
    let mut found = Vec::new();
    for query in [
        json!({"rank_by":["id","asc"],"include_attributes":true,"top_k":100}),
        json!({"rank_by":["vector","ANN",vector(23)],"include_attributes":["bucket"],"top_k":100}),
        json!({"rank_by":["vector","kNN",vector(1031)],"filters":["bucket","Gte",0],"include_attributes":["vector"],"top_k":100}),
    ] {
        let query: QueryRequest = serde_json::from_value(query).unwrap();
        let (answer, _) = engine.query_with_diagnostics("t", query).await.unwrap();
        found.push(serde_json::to_vec(&answer.result.rows).unwrap());
    }
    found
}
/// The answers of two ordinary passes, one per write: the pipeline must match them exactly.
async fn plain_answers() -> Vec<Vec<u8>> {
    let (_, engine) = memory_engine().await;
    write_first(&engine).await;
    assert!(engine.index_namespace("t", true).await.unwrap());
    write_second(&engine).await;
    assert!(engine.index_namespace("t", true).await.unwrap());
    answers(&engine).await
}
async fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
    for _ in 0..2000 {
        if ready() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("timed out waiting for {what}");
}
async fn manifest(store: &Storage) -> bf_wal::Manifest {
    Wal::new(store.clone(), "t")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap()
        .1
}
/// Start pass one with its first live-rows upload held, write the second range, and wait until
/// the second range's segment is fully built and uploaded behind it.
async fn overlap(
    gate: &Arc<Gate>,
    engine: &Engine,
) -> tokio::task::JoinHandle<Result<bool, ApiError>> {
    write_first(engine).await;
    gate.armed.store(true, Ordering::SeqCst);
    let pass = {
        let engine = engine.clone();
        tokio::spawn(async move { engine.index_namespace("t", true).await })
    };
    wait_for("the first live upload to be held", || {
        gate.live_puts.load(Ordering::SeqCst) == 1 && !gate.armed.load(Ordering::SeqCst)
    })
    .await;
    write_second(engine).await;
    wait_for(
        "the second range's build to upload behind the first",
        || gate.live_puts.load(Ordering::SeqCst) >= 2,
    )
    .await;
    // Let that upload finish.
    tokio::time::sleep(Duration::from_millis(50)).await;
    pass
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_next_range_builds_while_the_previous_uploads_and_publishes_in_order() {
    let want = plain_answers().await;
    let gate = Arc::new(Gate::default());
    let (store, engine) = engine_on(gate.clone()).await;
    let pass = overlap(&gate, &engine).await;
    // The second range is built, and nothing is published yet.
    assert!(!pass.is_finished());
    assert_eq!(manifest(&store).await.indexed_through, 0);
    assert!(manifest(&store).await.segments.is_empty());
    gate.release.add_permits(1);
    assert!(pass.await.unwrap().unwrap());
    let published = manifest(&store).await;
    let ranges: Vec<_> = published
        .segments
        .iter()
        .map(|s| (s.wal_start, s.wal_end))
        .collect();
    assert_eq!(
        ranges,
        vec![(1, 1), (2, 2)],
        "one segment per range, in WAL order"
    );
    assert_eq!(published.indexed_through, 2);
    // The second pass published the segment built ahead, not a second build of the same range.
    let dirs = store
        .list("ns/t/segments/")
        .await
        .unwrap()
        .into_iter()
        .filter_map(|o| o.key.split('/').nth(3).map(str::to_string))
        .filter(|d| !d.contains('.') && !d.starts_with("text-stats"))
        .collect::<std::collections::BTreeSet<_>>();
    let listed = published
        .segments
        .iter()
        .map(|s| s.id.clone())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(dirs, listed, "no orphan builds");
    // Two publications (claim and publish) per pass, in sequence order.
    let manifests = gate.manifests.lock().unwrap().clone();
    assert!(manifests.windows(2).all(|w| w[0] < w[1]), "{manifests:?}");
    assert_eq!(answers(&engine).await, want);
    // Nothing is left to index.
    assert!(!engine.index_namespace("t", true).await.unwrap());
    // The state a restarted node replays is the same.
    let (_, restarted) = engine_on(gate.clone()).await;
    assert_eq!(answers(&restarted).await, want);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_publication_never_publishes_the_range_built_ahead() {
    let want = plain_answers().await;
    let gate = Arc::new(Gate::default());
    let (store, engine) = engine_on(gate.clone()).await;
    let pass = overlap(&gate, &engine).await;
    gate.fail_manifest.store(true, Ordering::SeqCst);
    gate.release.add_permits(1);
    assert!(pass.await.unwrap().is_err(), "the first publication fails");
    let after = manifest(&store).await;
    assert_eq!(after.indexed_through, 0);
    assert!(after.segments.is_empty(), "neither range is published");
    // The built segments are unreferenced objects. The next pass indexes both writes again.
    assert!(engine.index_namespace("t", true).await.unwrap());
    let published = manifest(&store).await;
    assert_eq!(published.indexed_through, 2);
    assert_eq!(answers(&engine).await, want);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_mid_overlap_leaves_garbage_and_no_lost_rows() {
    let want = plain_answers().await;
    let gate = Arc::new(Gate::default());
    let (store, engine) = engine_on(gate.clone()).await;
    let pass = overlap(&gate, &engine).await;
    // The process dies with the first range's upload unfinished and the second range built.
    pass.abort();
    let _ = pass.await;
    drop(engine);
    let built = store
        .list("ns/t/segments/")
        .await
        .unwrap()
        .into_iter()
        .filter_map(|o| o.key.split('/').nth(3).map(str::to_string))
        .collect::<std::collections::BTreeSet<_>>();
    assert!(!built.is_empty(), "the second range's objects exist");
    assert_eq!(manifest(&store).await.indexed_through, 0);
    // A restarted node replays the WAL and indexes it, ignoring the orphans.
    let (store, restarted) = engine_on(gate.clone()).await;
    assert!(restarted.index_namespace("t", true).await.unwrap());
    let published = manifest(&store).await;
    assert_eq!(published.indexed_through, 2);
    let referenced = published
        .segments
        .iter()
        .flat_map(|s| s.files.values().map(|f| f.key.clone()))
        .collect::<Vec<_>>();
    assert!(!referenced.is_empty() && referenced.iter().all(|k| k.starts_with("ns/t/segments/")),);
    assert_eq!(answers(&restarted).await, want);
}

async fn write_third(engine: &Engine) {
    let write: WriteRequest = serde_json::from_value(json!({
        "upsert_rows":(50..90).map(|id|json!({"id":id,"vector":vector(id + 2000),"bucket":id%4})).collect::<Vec<_>>(),
        "deletes":[10,11,45]
    }))
    .unwrap();
    engine.write("t", write).await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_chain_of_ranges_built_ahead_publishes_one_range_per_pass_in_order() {
    let want = {
        let (_, engine) = memory_engine().await;
        write_first(&engine).await;
        assert!(engine.index_namespace("t", true).await.unwrap());
        write_second(&engine).await;
        assert!(engine.index_namespace("t", true).await.unwrap());
        write_third(&engine).await;
        assert!(engine.index_namespace("t", true).await.unwrap());
        answers(&engine).await
    };
    let gate = Arc::new(Gate::default());
    let (store, engine) = engine_on(gate.clone()).await;
    let pass = overlap(&gate, &engine).await;
    // The third range arrives while the first is still held: the second's build ends, the first
    // is not yet published, so the third waits for the first's publication to begin.
    write_third(&engine).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(manifest(&store).await.indexed_through, 0);
    gate.release.add_permits(1);
    assert!(pass.await.unwrap().unwrap());
    let published = manifest(&store).await;
    let ranges: Vec<_> = published
        .segments
        .iter()
        .map(|s| (s.wal_start, s.wal_end))
        .collect();
    assert_eq!(ranges, vec![(1, 1), (2, 2), (3, 3)]);
    assert_eq!(published.indexed_through, 3);
    assert_eq!(answers(&engine).await, want);
    assert!(!engine.index_namespace("t", true).await.unwrap());
}
