//! Round H1b: on a store with a delay per read, the segments of a multi-segment `Sum` overlap
//! their reads in each round (one round trip per round, not one per segment), under both
//! schedules.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig, SumSchedule};
use bf_storage::Storage;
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
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

const SEGMENTS: usize = 25;
const DELAY: Duration = Duration::from_millis(20);

/// An in-memory store whose reads each take `DELAY` once `slow` is set, counting them and the
/// most that were in flight at once.
#[derive(Debug, Default)]
struct Delayed {
    inner: Arc<object_store::memory::InMemory>,
    slow: AtomicBool,
    reads: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    /// The deepest finished read chain, where a read's depth is one more than the deepest read
    /// that had finished when it started: reads that overlap share a depth, reads that wait for
    /// one another stack. It counts round trips, so the test needs no wall-clock bound.
    done_depth: AtomicUsize,
    max_depth: AtomicUsize,
}
impl fmt::Display for Delayed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("delayed store")
    }
}
#[async_trait]
impl ObjectStore for Delayed {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        self.inner.put_opts(path, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        path: &Path,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, opts).await
    }
    async fn get_opts(&self, path: &Path, opts: GetOptions) -> StoreResult<GetResult> {
        if self.slow.load(Ordering::SeqCst) {
            self.reads.fetch_add(1, Ordering::SeqCst);
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            let depth = self.done_depth.load(Ordering::SeqCst) + 1;
            self.max_depth.fetch_max(depth, Ordering::SeqCst);
            tokio::time::sleep(DELAY).await;
            self.done_depth.fetch_max(depth, Ordering::SeqCst);
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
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

fn config(schedule: SumSchedule) -> EngineConfig {
    EngineConfig {
        sum_schedule: schedule,
        indexing: false,
        retention: Duration::ZERO,
        compaction_segments: 64,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
async fn open(backend: &Arc<Delayed>) -> Storage {
    Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn segments_overlap_their_reads_in_each_round() {
    let backend = Arc::new(Delayed::default());
    let builder = Engine::with_config(open(&backend).await, config(SumSchedule::Auto));
    for s in 0..SEGMENTS {
        let rows: Vec<_> = (0..40)
            .map(|i| {
                let id = s * 40 + i;
                json!({"id": id, "title": format!("w{} w{}", id % 7, id % 3),
                    "text": format!("w{} w{} w{} w1", id % 11, id % 5, id % 13)})
            })
            .collect();
        builder
            .write(
                "t",
                serde_json::from_value::<WriteRequest>(json!({"schema": {
                    "title": {"type": "string", "full_text_search": true},
                    "text": {"type": "string", "full_text_search": true}},
                    "upsert_rows": rows}))
                .unwrap(),
            )
            .await
            .unwrap();
        builder.index_namespace("t", true).await.unwrap();
    }
    drop(builder);
    let q: QueryRequest = serde_json::from_value(json!({
        "rank_by": ["Sum", [["title", "BM25", "w1 w2"], ["text", "BM25", "w1 w3"]]],
        "top_k": 10, "include_attributes": ["id"]}))
    .unwrap();
    let mut answers = vec![];
    for schedule in [SumSchedule::Parallel, SumSchedule::Sequential] {
        // A new engine: nothing is cached, so every read pays the delay.
        let engine = Engine::with_config(open(&backend).await, config(schedule));
        backend.reads.store(0, Ordering::SeqCst);
        backend.max_in_flight.store(0, Ordering::SeqCst);
        backend.done_depth.store(0, Ordering::SeqCst);
        backend.max_depth.store(0, Ordering::SeqCst);
        backend.slow.store(true, Ordering::SeqCst);
        let started = Instant::now();
        let response = engine.query("t", q.clone()).await.unwrap();
        let elapsed = started.elapsed();
        backend.slow.store(false, Ordering::SeqCst);
        let (reads, overlap, depth) = (
            backend.reads.load(Ordering::SeqCst),
            backend.max_in_flight.load(Ordering::SeqCst),
            backend.max_depth.load(Ordering::SeqCst),
        );
        eprintln!(
            "{schedule:?}: {SEGMENTS} segments, {reads} reads, up to {overlap} at once, \
             {depth} round trips deep, {} ms (one at a time: {} ms)",
            elapsed.as_millis(),
            reads as u128 * DELAY.as_millis()
        );
        assert!(
            overlap >= SEGMENTS / 2,
            "{schedule:?}: reads were not overlapped across segments (max {overlap} in flight)"
        );
        // Serial reads would chain `reads` deep; overlapped ones a small fraction of that.
        assert!(
            depth <= reads / 4,
            "{schedule:?}: {reads} reads were {depth} round trips deep"
        );
        answers.push(serde_json::to_string(&response.result).unwrap());
    }
    assert_eq!(answers[0], answers[1]);
}
