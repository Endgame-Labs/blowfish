//! Round SC1: a strong query skips the WAL probe only when this process is the prefix's sole
//! writer, and never misses a write that was acknowledged before the query began.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig};
use bf_storage::Storage;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use serde_json::json;
use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

/// An in-memory store that counts `HEAD` requests for WAL slots.
#[derive(Debug, Default)]
struct Counting {
    inner: InMemory,
    wal_heads: AtomicUsize,
}
impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("counting")
    }
}
#[async_trait]
impl ObjectStore for Counting {
    async fn put_opts(
        &self,
        p: &Path,
        d: PutPayload,
        o: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(p, d, o).await
    }
    async fn put_multipart_opts(
        &self,
        p: &Path,
        o: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(p, o).await
    }
    async fn get_opts(&self, p: &Path, o: GetOptions) -> object_store::Result<GetResult> {
        if o.head && p.as_ref().contains("/wal/") {
            self.wal_heads.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.get_opts(p, o).await
    }
    fn delete_stream(
        &self,
        l: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(l)
    }
    fn list(&self, p: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(p)
    }
    async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(p).await
    }
    async fn copy_opts(&self, a: &Path, b: &Path, o: CopyOptions) -> object_store::Result<()> {
        self.inner.copy_opts(a, b, o).await
    }
}

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
async fn engine(backend: &Arc<Counting>, read_only: bool, single: bool) -> Engine {
    let store = Storage::from_backend(backend.clone(), Path::default(), read_only, single)
        .await
        .unwrap();
    Engine::with_config(store, config())
}
async fn put(engine: &Engine, id: u64) {
    engine
        .write(
            "n",
            serde_json::from_value(json!({"upsert_rows":[{"id": id}]})).unwrap(),
        )
        .await
        .unwrap();
}
/// The highest id a strong query sees.
async fn newest(engine: &Engine) -> u64 {
    let request: bf_types::QueryRequest =
        serde_json::from_value(json!({"rank_by":["id","desc"],"top_k":1})).unwrap();
    let rows = engine
        .query("n", request)
        .await
        .unwrap()
        .result
        .rows
        .unwrap();
    rows[0]["id"].as_u64().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sole_writer_answers_strong_queries_without_probing_and_reads_its_writes() {
    let backend = Arc::new(Counting::default());
    let writer = engine(&backend, false, true).await;
    put(&writer, 1).await;
    writer.index_namespace("n", true).await.unwrap();
    assert_eq!(newest(&writer).await, 1);
    let before = backend.wal_heads.load(Ordering::SeqCst);
    for id in 2..40 {
        put(&writer, id).await;
        assert_eq!(newest(&writer).await, id, "read your write");
    }
    assert_eq!(
        backend.wal_heads.load(Ordering::SeqCst),
        before,
        "a sole writer never probes inside its trust window"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_writer_among_several_still_probes_and_a_second_process_reads_its_writes() {
    let backend = Arc::new(Counting::default());
    let a = engine(&backend, false, false).await;
    let b = engine(&backend, false, false).await;
    put(&a, 1).await;
    a.index_namespace("n", true).await.unwrap();
    assert_eq!(newest(&b).await, 1);
    let before = backend.wal_heads.load(Ordering::SeqCst);
    for i in 1..20 {
        put(&a, 2 * i).await;
        assert_eq!(
            newest(&b).await,
            2 * i,
            "acknowledged write visible to another writer"
        );
        put(&b, 2 * i + 1).await;
        assert_eq!(newest(&a).await, 2 * i + 1);
    }
    assert!(backend.wal_heads.load(Ordering::SeqCst) > before);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_read_only_replica_of_a_sole_writer_still_probes() {
    let backend = Arc::new(Counting::default());
    let writer = engine(&backend, false, true).await;
    put(&writer, 1).await;
    writer.index_namespace("n", true).await.unwrap();
    let replica = engine(&backend, true, true).await;
    assert_eq!(newest(&replica).await, 1);
    let before = backend.wal_heads.load(Ordering::SeqCst);
    for id in 2..20 {
        put(&writer, id).await;
        assert_eq!(newest(&replica).await, id);
    }
    assert!(backend.wal_heads.load(Ordering::SeqCst) > before);
}

/// Queries race writes: each query that begins after a write was acknowledged sees it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queries_that_start_after_an_acknowledged_write_always_see_it() {
    for single in [true, false] {
        let backend = Arc::new(Counting::default());
        let writer = engine(&backend, false, single).await;
        put(&writer, 1).await;
        writer.index_namespace("n", true).await.unwrap();
        let acked = Arc::new(AtomicUsize::new(1));
        let noise: Vec<_> = (0..4)
            .map(|_| {
                let (reader, acked) = (writer.clone(), acked.clone());
                tokio::spawn(async move {
                    for _ in 0..60 {
                        let floor = acked.load(Ordering::SeqCst) as u64;
                        assert!(newest(&reader).await >= floor);
                    }
                })
            })
            .collect();
        for id in 2..60u64 {
            put(&writer, id).await;
            acked.store(id as usize, Ordering::SeqCst);
            assert!(newest(&writer).await >= id);
        }
        for task in noise {
            task.await.unwrap();
        }
    }
}

/// Past the trust window one query probes (and renews the window); the next ones do not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_trust_window_lapses_and_one_probe_renews_it() {
    let backend = Arc::new(Counting::default());
    let writer = engine(&backend, false, true).await;
    put(&writer, 1).await;
    writer.index_namespace("n", true).await.unwrap();
    assert_eq!(newest(&writer).await, 1);
    tokio::time::sleep(std::time::Duration::from_millis(5300)).await;
    let before = backend.wal_heads.load(Ordering::SeqCst);
    assert_eq!(newest(&writer).await, 1);
    let probed = backend.wal_heads.load(Ordering::SeqCst);
    assert!(probed > before, "a lapsed window probes");
    for _ in 0..10 {
        assert_eq!(newest(&writer).await, 1);
    }
    assert_eq!(
        backend.wal_heads.load(Ordering::SeqCst),
        probed,
        "and is renewed"
    );
}
