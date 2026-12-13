//! Round IE1b: an `id` ordered glob verifies its trigram candidates in a bounded number of
//! sequential waves, so a rare pattern whose candidates are mostly false positives costs at most
//! two round trips more than the full path, and the waves rent the value dictionary on the same
//! counter as the full path does.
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

/// The path counters are process-wide, so the tests in this file run one at a time.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
const ROWS: usize = 6000;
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
/// One indexed segment of `ROWS` unique values. Every row holds "xyz" before "abc", so a glob of
/// `*abc*xyz*` has every row as a trigram candidate, and only the last ten match.
async fn build(backend: &Arc<Delayed>, filterable: bool) {
    let e = Engine::with_config(open(backend).await, config());
    let rows: Vec<_> = (0..ROWS)
        .map(|i| {
            // Padding that never holds "abc" or "xyz" and does not compress, so the docs blocks are
            // big enough that each wave is its own ranged read.
            let (mut x, mut pad) = (i as u64 * 2654435761 + 1, String::new());
            for _ in 0..600 {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                pad.push(b"0123456789qrstuvw"[(x >> 33) as usize % 17] as char);
            }
            let name = if i + 10 < ROWS {
                format!("xyz-{i:05}-abc-{pad}")
            } else {
                format!("abc-{i:05}-xyz-{pad}")
            };
            json!({"id": i, "name": name, "n": i % 5})
        })
        .collect();
    let mut name = json!({"type": "string", "glob": true});
    if filterable {
        name["filterable"] = json!(true);
    }
    e.write(
        "ns",
        serde_json::from_value::<WriteRequest>(
            json!({"schema": {"name": name}, "upsert_rows": rows}),
        )
        .unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("ns", true).await.unwrap();
}
fn ids(r: &bf_types::QueryResponse) -> Vec<u64> {
    serde_json::to_value(r).unwrap()["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect()
}
/// The rows and sequential round trips of `body`, on an engine that has read nothing yet.
async fn cold(backend: &Arc<Delayed>, body: Value) -> (Vec<u64>, usize) {
    let engine = Engine::with_config(open(backend).await, config());
    backend.deepest_finished.store(0, Ordering::SeqCst);
    backend.max_depth.store(0, Ordering::SeqCst);
    backend.slow.store(true, Ordering::SeqCst);
    let q: QueryRequest = serde_json::from_value(body).unwrap();
    let r = engine.query("ns", q).await.unwrap();
    backend.slow.store(false, Ordering::SeqCst);
    (ids(&r), backend.max_depth.load(Ordering::SeqCst))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_rare_pattern_costs_at_most_two_round_trips_more_than_the_full_path() {
    let _serial = SERIAL.lock().await;
    let backend = Arc::new(Delayed::default());
    build(&backend, false).await;
    let f = json!(["name", "Glob", "*abc*xyz*"]);
    // The full path: an `n` order is not served by the ordered path.
    let (full, full_depth) = cold(
        &backend,
        json!({"rank_by":["n","asc"],"filters":f,"limit":100}),
    )
    .await;
    assert_eq!(full.len(), 10);
    for dir in ["asc", "desc"] {
        let waves = bf_engine::pattern_waves();
        let (rows, depth) = cold(
            &backend,
            json!({"rank_by":["id",dir],"filters":f,"limit":5}),
        )
        .await;
        let mut want: Vec<u64> = (ROWS as u64 - 10..ROWS as u64).collect();
        if dir == "desc" {
            want.reverse();
        }
        want.truncate(5);
        assert_eq!(rows, want, "{dir}");
        // Whatever the cache serves, the waves themselves are at most three: one block, a sized
        // wave, and the rest. (`desc` finds its five matches in the first block, which the race
        // reads while the index opens: it answers before any wave runs, so zero waves is fine.)
        let waves = bf_engine::pattern_waves() - waves;
        eprintln!("{dir}: {waves} waves, {depth} round trips deep, the full path {full_depth}");
        assert!((0..=3).contains(&waves), "{dir}: {waves} waves");
        assert!(
            depth <= full_depth + 2,
            "{dir}: {depth} round trips deep against {full_depth} for the full path"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_waves_rent_the_dictionary_on_the_shared_counter() {
    let _serial = SERIAL.lock().await;
    let backend = Arc::new(Delayed::default());
    build(&backend, true).await;
    // One engine, so the decoded cache and its rental counters outlive each query.
    let engine = Engine::with_config(open(&backend).await, config());
    let q: QueryRequest = serde_json::from_value(
        json!({"rank_by":["id","asc"],"filters":["name","Glob","*abc*xyz*"],"limit":5}),
    )
    .unwrap();
    let want: Vec<u64> = (ROWS as u64 - 10..ROWS as u64 - 5).collect();
    let mut bought_at = None;
    for query in 0..6 {
        let before = bf_engine::pattern_paths();
        let r = engine.query("ns", q.clone()).await.unwrap();
        assert_eq!(ids(&r), want, "query {query}");
        let after = bf_engine::pattern_paths();
        if after[1] > before[1] && bought_at.is_none() {
            bought_at = Some(query);
        }
        if bought_at.is_some_and(|b| b < query) {
            // Bought and resident: later queries match the dictionary and verify nothing.
            assert_eq!(after[2], before[2], "query {query} verified rows again");
            assert!(after[1] > before[1], "query {query} skipped the dictionary");
        }
    }
    assert!(
        bought_at.is_some(),
        "repeated queries never bought the dictionary: {:?}",
        bf_engine::pattern_paths()
    );
}
