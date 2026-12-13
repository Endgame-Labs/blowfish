//! Round TR4: an `id` ordered pattern query with a limit races the first block of live rows
//! against the trigram plan. The block may end the query only when it proves the page; the plan's
//! reads are then dropped, with nothing left running.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig};
use bf_storage::Storage;
use bf_types::{QueryRequest, WriteRequest};
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult, path::Path,
};
use serde_json::{Value, json};
use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

/// Long enough that the reads of one wave all start before the first of them finishes, even when a
/// loaded VM stalls the task that issues them for tens of milliseconds.
const DELAY: Duration = Duration::from_millis(250);

/// An in-memory store whose reads each take `DELAY` once `slow` is set. A read's depth is one more
/// than the deepest read that had finished when it started, so `max_depth` counts sequential round
/// trips by completion order alone: no time bound decides whether a read continues another, so a
/// slow continuation can never be miscounted as a sibling. (A sibling is miscounted as a
/// continuation only if its issuer stalls for the whole of `DELAY`.)
#[derive(Debug, Default)]
struct Delayed {
    inner: Arc<object_store::memory::InMemory>,
    slow: AtomicBool,
    deepest_finished: AtomicUsize,
    max_depth: AtomicUsize,
    in_flight: Arc<AtomicUsize>,
}
/// Counts a read as in flight until it finishes or its future is dropped.
struct Flying(Arc<AtomicUsize>);
impl Flying {
    fn start(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        Flying(count.clone())
    }
}
impl Drop for Flying {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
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
            let _flying = Flying::start(&self.in_flight);
            let depth = 1 + self.deepest_finished.load(Ordering::SeqCst);
            self.max_depth.fetch_max(depth, Ordering::SeqCst);
            tokio::time::sleep(DELAY).await;
            self.deepest_finished.fetch_max(depth, Ordering::SeqCst);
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

static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
async fn open(backend: &Arc<Delayed>) -> Storage {
    Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap()
}
const ROWS: u64 = 3000;
/// Row `i` matches `*-hit-*` when `hit(i)`. Padding makes the trigram plan a real read.
async fn build(backend: &Arc<Delayed>, hit: impl Fn(u64) -> bool, deletes: &[u64]) {
    let e = Engine::with_config(open(backend).await, config());
    let rows: Vec<_> = (0..ROWS)
        .map(|i| {
            let tag = if hit(i) { "hit" } else { "miss" };
            json!({"id": i, "name": format!("row-{i:05}-{tag}-x")})
        })
        .collect();
    e.write(
        "ns",
        serde_json::from_value::<WriteRequest>(
            json!({"schema": {"name": {"type": "string", "glob": true}}, "upsert_rows": rows}),
        )
        .unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("ns", true).await.unwrap();
    if !deletes.is_empty() {
        e.write(
            "ns",
            serde_json::from_value::<WriteRequest>(json!({"deletes": deletes})).unwrap(),
        )
        .await
        .unwrap();
        e.index_namespace("ns", true).await.unwrap();
    }
}
async fn ids_of(backend: &Arc<Delayed>, slow: bool, f: Value, dir: &str, limit: usize) -> Vec<u64> {
    let engine = Engine::with_config(open(backend).await, config());
    backend.slow.store(slow, Ordering::SeqCst);
    let q: QueryRequest =
        serde_json::from_value(json!({"rank_by":["id",dir],"filters":f,"limit":limit})).unwrap();
    let r = engine.query("ns", q).await.unwrap();
    backend.slow.store(false, Ordering::SeqCst);
    serde_json::to_value(&r).unwrap()["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect()
}
fn expect(hit: impl Fn(u64) -> bool, deletes: &[u64], dir: &str, limit: usize) -> Vec<u64> {
    let mut all: Vec<u64> = (0..ROWS)
        .filter(|i| hit(*i) && !deletes.contains(i))
        .collect();
    if dir == "desc" {
        all.reverse();
    }
    all.truncate(limit);
    all
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_block_that_proves_the_page_ends_the_query_and_leaves_nothing_running() {
    let _serial = SERIAL.lock().await;
    let backend = Arc::new(Delayed::default());
    let deletes = [1, 2, 2999];
    build(&backend, |i| i % 2 == 0, &deletes).await;
    for dir in ["asc", "desc"] {
        let races = bf_engine::pattern_races();
        let rows = ids_of(&backend, true, json!(["name", "Glob", "*-hit-*"]), dir, 10).await;
        assert_eq!(rows, expect(|i| i % 2 == 0, &deletes, dir, 10), "{dir}");
        let races = {
            let now = bf_engine::pattern_races();
            [now[0] - races[0], now[1] - races[1]]
        };
        assert_eq!(races, [1, 1], "{dir}: the first block should have won");
        // Nothing the dropped plan started may still be running.
        assert_eq!(backend.in_flight.load(Ordering::SeqCst), 0, "{dir}");
        tokio::time::sleep(DELAY * 2).await;
        assert_eq!(backend.in_flight.load(Ordering::SeqCst), 0, "{dir}");
    }
}

/// A block with fewer than `k` matches must not answer: the mutation that returns the block's
/// matches without the `k` check fails here.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_block_without_enough_matches_does_not_end_the_query() {
    let _serial = SERIAL.lock().await;
    let backend = Arc::new(Delayed::default());
    // Five matches at each end, the rest 2,000 rows later.
    let hit = |i: u64| i < 5 || (1500..1520).contains(&i) || i >= ROWS - 5;
    build(&backend, hit, &[]).await;
    for dir in ["asc", "desc"] {
        for slow in [false, true] {
            let races = bf_engine::pattern_races();
            let rows = ids_of(&backend, slow, json!(["name", "Glob", "*-hit-*"]), dir, 10).await;
            assert_eq!(rows, expect(hit, &[], dir, 10), "{dir} slow={slow}");
            assert_eq!(
                bf_engine::pattern_races()[1],
                races[1],
                "{dir} slow={slow}: a block with five matches won a limit of ten"
            );
        }
    }
    // An absent pattern answers empty, and the race never wins.
    let rows = ids_of(
        &backend,
        false,
        json!(["name", "Glob", "*-nope-*"]),
        "asc",
        10,
    )
    .await;
    assert!(rows.is_empty());
}

/// The first block of live rows, not block zero: deletes that empty the first blocks move it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_race_starts_at_the_first_live_block() {
    let _serial = SERIAL.lock().await;
    let backend = Arc::new(Delayed::default());
    let deletes: Vec<u64> = (0..300).collect();
    // Block 1 (rows 256..511) holds matches only after row 300: of its 212 live rows, ten hit.
    let hit = |i: u64| i < 20 || (300..310).contains(&i) || i >= 1000;
    build(&backend, hit, &deletes).await;
    for dir in ["asc", "desc"] {
        let rows = ids_of(&backend, false, json!(["name", "Glob", "*-hit-*"]), dir, 10).await;
        assert_eq!(rows, expect(hit, &deletes, dir, 10), "{dir}");
    }
}

/// A short last block (descending) is topped up with the one before it, so the race still proves a
/// page that the short block alone cannot.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_short_first_block_is_topped_up_by_the_next() {
    let _serial = SERIAL.lock().await;
    let backend = Arc::new(Delayed::default());
    // Rows 2816..2990 are gone, so the last block holds 10 live rows (5 hits) and the one before
    // it is full.
    let deletes: Vec<u64> = (2816..2990).collect();
    build(&backend, |i| i % 2 == 0, &deletes).await;
    let races = bf_engine::pattern_races();
    let rows = ids_of(
        &backend,
        true,
        json!(["name", "Glob", "*-hit-*"]),
        "desc",
        8,
    )
    .await;
    assert_eq!(rows, expect(|i| i % 2 == 0, &deletes, "desc", 8));
    let now = bf_engine::pattern_races();
    assert_eq!([now[0] - races[0], now[1] - races[1]], [1, 1]);
    assert_eq!(backend.in_flight.load(Ordering::SeqCst), 0);
    // Past the two blocks the race cannot prove it, and the plan answers.
    let rows = ids_of(
        &backend,
        false,
        json!(["name", "Glob", "*-hit-*"]),
        "desc",
        100,
    )
    .await;
    assert_eq!(rows, expect(|i| i % 2 == 0, &deletes, "desc", 100));
}
