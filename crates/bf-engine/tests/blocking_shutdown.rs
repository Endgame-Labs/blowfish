//! A `recall` call in flight at shutdown must not panic the process (round FX1b).
//!
//! The recall endpoint (and the recall sampler that about 1 percent of ANN queries start) drive
//! their work with `Handle::block_on` on a blocking thread. If the runtime begins to shut down
//! while that thread is parked on a slow store read, the read's completion polls the dead timer
//! driver and panics ("A Tokio 1.x context was found, but it is being shutdown"). The shutdown
//! sequence below is what `reactors::serve_graceful` and `main` do: stop background work, stop
//! queries, drain the counted blocking threads, then drop the runtime (or leak it when a thread
//! is still running). The store holds every read until released, and the release comes after the
//! runtime has started to drop, as a slow S3 response would.
//!
//! The query-stop switch is process-wide, so this file holds a single test.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig};
use bf_storage::Storage;
use bf_types::WriteRequest;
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
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    },
    time::Duration,
};

/// An in-memory store that can hold every read until released.
#[derive(Debug, Default)]
struct Gate {
    inner: object_store::memory::InMemory,
    hold: AtomicBool,
    held: AtomicUsize,
    released: tokio::sync::Notify,
}
impl fmt::Display for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gate")
    }
}
impl Gate {
    async fn maybe_hold(&self) {
        loop {
            let wait = self.released.notified();
            if !self.hold.load(SeqCst) {
                break;
            }
            self.held.fetch_add(1, SeqCst);
            wait.await;
            // The response arrives over the network: it needs the runtime's timer driver.
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    fn release(&self) {
        self.hold.store(false, SeqCst);
        self.released.notify_waiters();
    }
}
#[async_trait]
impl ObjectStore for Gate {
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
    async fn get_opts(&self, p: &Path, o: GetOptions) -> StoreResult<GetResult> {
        self.maybe_hold().await;
        self.inner.get_opts(p, o).await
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
        self.maybe_hold().await;
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(f, t, o).await
    }
}

#[test]
fn recall_in_flight_at_shutdown_does_not_panic() {
    let panics = Arc::new(Mutex::new(Vec::<String>::new()));
    let previous = std::panic::take_hook();
    std::panic::set_hook({
        let panics = panics.clone();
        Box::new(move |info| {
            panics.lock().unwrap().push(info.to_string());
            previous(info);
        })
    });
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let gate = Arc::new(Gate::default());
    let (engine, recall) = runtime.block_on(async {
        let open = || async {
            Storage::from_backend(gate.clone(), Path::default(), false, false)
                .await
                .unwrap()
        };
        let config = EngineConfig {
            indexing: false,
            ..Default::default()
        };
        let writer = Engine::with_config(open().await, config.clone());
        let rows: Vec<_> = (0..50)
            .map(|id| json!({"id": id, "vector": [id as f32, 1.0, 0.5]}))
            .collect();
        writer
            .write(
                "s",
                serde_json::from_value::<WriteRequest>(
                    json!({"distance_metric": "euclidean_squared", "upsert_rows": rows}),
                )
                .unwrap(),
            )
            .await
            .unwrap();
        // A cold engine on the same store reads the namespace from it, behind the gate.
        let engine = Engine::with_config(open().await, config);
        gate.hold.store(true, SeqCst);
        let recall = tokio::spawn({
            let engine = engine.clone();
            async move { engine.recall("s", json!({"num": 5, "top_k": 3})).await }
        });
        (engine, recall)
    });
    // Wait until the recall is parked on a held read inside its blocking thread.
    let began = std::time::Instant::now();
    while gate.held.load(SeqCst) == 0 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "recall never read"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    // The slow response arrives after the runtime has begun to drop.
    let releaser = std::thread::spawn({
        let gate = gate.clone();
        move || {
            std::thread::sleep(Duration::from_millis(400));
            gate.release();
        }
    });
    // Exactly what `serve_graceful` and `main` do.
    let drained = runtime.block_on(async {
        engine.shutdown(Duration::from_secs(2)).await;
        bf_engine::stop_queries();
        bf_engine::drain_blocking(Duration::from_secs(1)).await
    });
    drop(recall);
    if drained {
        runtime.shutdown_timeout(Duration::from_secs(1));
    } else {
        std::mem::forget(runtime);
    }
    releaser.join().unwrap();
    // Give any straggling thread a moment to hit the dead runtime.
    std::thread::sleep(Duration::from_millis(500));
    // Copy out, so the panic hook can still lock when the assertion fails.
    let panics = panics.lock().unwrap().clone();
    assert!(panics.is_empty(), "threads panicked: {panics:#?}");
}
