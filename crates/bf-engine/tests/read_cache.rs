use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig};
use bf_storage::{CacheConfig, Storage};
use bytes::Bytes;
use futures::{StreamExt, stream::BoxStream};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult, path::Path,
};
use serde_json::json;
use std::{
    fmt,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

#[derive(Debug, Default)]
struct Counting {
    inner: object_store::memory::InMemory,
    calls: AtomicUsize,
    ranges: Mutex<Vec<Range<u64>>>,
    paths: Mutex<Vec<(String, Option<Range<u64>>)>>,
    /// All object classes, without changing segment-only wave gates used by older tests.
    all_paths: Mutex<Vec<(String, Option<Range<u64>>)>>,
    /// Optional explicit read batches for fixtures with a known cold-read plan.
    read_rounds: Mutex<Option<Arc<ReadRounds>>>,
    /// Waves of dependent segment reads (see [`Counting::wave`]).
    waves: AtomicUsize,
    /// The highest wave whose reads have returned.
    returned_wave: AtomicUsize,
    /// The highest wave that has been released from [`Counting::hold`], and the lock that elects
    /// one reader at a time to watch for the wave's end (many held reads sampling the process
    /// would keep it busy themselves).
    released_wave: AtomicUsize,
    watcher: tokio::sync::Mutex<()>,
    /// When the last segment read of each wave was issued.
    last_issue: Mutex<std::collections::HashMap<usize, std::time::Instant>>,
    heads: AtomicUsize,
    active: AtomicUsize,
    max_active: AtomicUsize,
    delay: AtomicBool,
    fail: AtomicBool,
    short: AtomicBool,
    pause_head: AtomicBool,
    head_started: tokio::sync::Notify,
    resume_head: tokio::sync::Notify,
    wal_active: AtomicUsize,
    wal_max_active: AtomicUsize,
    /// Downloads of WAL payload objects.
    wal_body_reads: Mutex<Vec<String>>,
    /// Delay every text index read (`fts.` objects) by this many milliseconds, and note when the
    /// first slab object read began and when the first text read ended.
    text_delay_ms: AtomicUsize,
    first_slab_read: Mutex<Option<std::time::Instant>>,
    first_text_done: Mutex<Option<std::time::Instant>>,
}
impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("counting store")
    }
}
/// Legacy quiet-window heuristic used by fixtures without explicit read batches. A scheduler
/// stall longer than this interval can split independent reads into apparent extra waves.
const QUIET: Duration = Duration::from_millis(50);
/// Consecutive clean samples of the process's threads that end a wave.
const QUIET_SAMPLES: usize = 4;
impl Counting {
    /// Start counting waves afresh.
    fn reset_waves(&self) {
        self.waves.store(0, Ordering::SeqCst);
        self.returned_wave.store(0, Ordering::SeqCst);
        self.released_wave.store(0, Ordering::SeqCst);
        self.last_issue.lock().unwrap().clear();
    }
    /// Approximate a read's wave as one past the highest returned wave. Holding reads until
    /// their wave goes quiet groups nearby requests, but does not prove dependency depth under
    /// scheduler stalls. Prefer [`ReadRounds`] when the fixture's batches are known.
    fn wave(&self) -> usize {
        let wave = self.returned_wave.load(Ordering::SeqCst) + 1;
        self.last_issue
            .lock()
            .unwrap()
            .insert(wave, std::time::Instant::now());
        self.waves.fetch_max(wave, Ordering::SeqCst);
        wave
    }
    /// Hold a read of `wave` until no read of that wave has been issued for [`QUIET`]. Reads of
    /// later waves (which can depend only on returned reads) do not extend it.
    async fn hold(&self, wave: usize) {
        let _watcher = self.watcher.lock().await;
        loop {
            // A reset meanwhile releases it, and so does the wave's end, seen by another reader.
            if self.released_wave.load(Ordering::SeqCst) >= wave {
                return;
            }
            let Some(last) = self.last_issue.lock().unwrap().get(&wave).copied() else {
                return;
            };
            let wait = (last + QUIET).saturating_duration_since(std::time::Instant::now());
            if !wait.is_zero() {
                tokio::time::sleep(wait).await;
                continue;
            }
            // Silence on the wall clock is not proof that the engine has finished issuing the
            // wave: a producer starved of CPU (a loaded machine, a debug build opening dozens
            // of segments) is silent too, and releasing early would count its late reads as
            // extra dependent waves. A starved thread is runnable, an engine waiting on our
            // reads is not, so the wave ends only when nothing in the process can run.
            //
            // One pass over the threads is not an atomic snapshot: a thread can wake another and
            // go to sleep between two reads of /proc, so a single clean pass can miss a handoff.
            // Every sample in a run of them must be clean, with the wave's last issue unchanged,
            // and a thread in uninterruptible sleep (page-in, disk) counts as working.
            let mut quiet = true;
            for _ in 0..QUIET_SAMPLES {
                tokio::time::sleep(Duration::from_millis(2)).await;
                if runnable_threads() != 0
                    || self.last_issue.lock().unwrap().get(&wave) != Some(&last)
                {
                    quiet = false;
                    break;
                }
            }
            if quiet {
                self.released_wave.fetch_max(wave, Ordering::SeqCst);
                return;
            }
        }
    }
}
/// How many threads of this process, other than the caller's, are runnable (running, or ready
/// and waiting for a CPU) or in uninterruptible sleep. Linux only: elsewhere it reports zero, which leaves the wall-clock
/// quiet window as the only test.
fn runnable_threads() -> usize {
    #[cfg(target_os = "linux")]
    {
        let me = std::fs::read_link("/proc/thread-self")
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_owned()));
        let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
            return 0;
        };
        tasks
            .flatten()
            .filter(|t| Some(t.file_name()) != me)
            .filter(|t| {
                std::fs::read_to_string(t.path().join("stat"))
                    // The state follows the parenthesized command name, which can hold spaces.
                    .ok()
                    .and_then(|s| {
                        s.rsplit_once(')')
                            .map(|(_, rest)| rest.trim_start().starts_with(['R', 'D']))
                    })
                    .unwrap_or(false)
            })
            .count()
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}
/// Explicit gates for a fixture's expected read batches. No response in a batch can return
/// until every request in it has started. A newly serialized dependency therefore stalls at
/// the gate instead of being mistaken for scheduler delay. The caller supplies a deadlock
/// watchdog, and checks that every expected request was issued.
#[derive(Debug)]
struct ReadRounds {
    batches: Vec<(usize, tokio::sync::Barrier)>,
    issued: AtomicUsize,
    /// Reads that have passed their gate.
    passed: AtomicUsize,
    release: tokio::sync::watch::Sender<bool>,
}
/// How long a gated query may go without issuing or releasing one read before it counts as
/// blocked. It bounds a lack of progress, not the query's total time, which a loaded host can
/// stretch without limit (a debug build opens dozens of segments).
const STALL_WINDOW: Duration = Duration::from_secs(300);
impl ReadRounds {
    fn new(sizes: &[usize]) -> Self {
        let mut end = 0;
        Self {
            batches: sizes
                .iter()
                .map(|&size| {
                    assert!(size > 0);
                    end += size;
                    (end, tokio::sync::Barrier::new(size))
                })
                .collect(),
            issued: AtomicUsize::new(0),
            passed: AtomicUsize::new(0),
            release: tokio::sync::watch::channel(false).0,
        }
    }
    /// Release blocked workers before reporting a failed query or watchdog. Query plans can
    /// run in blocking-pool continuations, which runtime shutdown otherwise waits for forever.
    fn release(&self) {
        self.release.send_replace(true);
    }
    async fn hold(&self, gate: &tokio::sync::Barrier) {
        let mut released = self.release.subscribe();
        tokio::select! {
            _ = released.wait_for(|released| *released) => {},
            _ = gate.wait() => {},
        }
        self.passed.fetch_add(1, Ordering::SeqCst);
    }
    /// Drive `work` to completion, or give up with `None` when a whole [`STALL_WINDOW`] passes
    /// with no read issued and none released: a changed plan that never issues a gate's missing
    /// peer, or a plan blocked behind one. The caller then calls [`ReadRounds::release`].
    async fn drive<T>(&self, work: impl std::future::Future<Output = T>) -> Option<T> {
        tokio::pin!(work);
        let mut seen = None;
        loop {
            tokio::select! {
                done = &mut work => return Some(done),
                () = tokio::time::sleep(STALL_WINDOW) => {
                    let now = (
                        self.issued.load(Ordering::SeqCst),
                        self.passed.load(Ordering::SeqCst),
                    );
                    if seen == Some(now) {
                        return None;
                    }
                    seen = Some(now);
                }
            }
        }
    }
    fn issue(&self) -> (usize, &tokio::sync::Barrier) {
        let request = self.issued.fetch_add(1, Ordering::SeqCst);
        let (round, (_, gate)) = self
            .batches
            .iter()
            .enumerate()
            .find(|(_, (end, _))| request < *end)
            .expect("unexpected extra segment read");
        (round + 1, gate)
    }
    fn assert_finished(&self) {
        assert_eq!(
            self.issued.load(Ordering::SeqCst),
            self.batches.last().unwrap().0,
            "all fixture reads must pass their gates"
        );
    }
}

#[tokio::test]
async fn explicit_read_rounds_hold_every_response_until_the_batch_is_issued() {
    use futures::FutureExt;
    let rounds = ReadRounds::new(&[2, 1]);
    let (wave, first) = rounds.issue();
    assert_eq!(wave, 1);
    let mut held = Box::pin(rounds.hold(first));
    assert!(held.as_mut().now_or_never().is_none());
    let (wave, second) = rounds.issue();
    assert_eq!(wave, 1);
    rounds.hold(second).await;
    held.await;
    let (wave, third) = rounds.issue();
    assert_eq!(wave, 2);
    rounds.hold(third).await;
    rounds.assert_finished();

    // A changed plan may never issue the missing peer. Releasing it must also work when
    // the worker subscribes after the watchdog has fired.
    let rounds = ReadRounds::new(&[2]);
    let (_, gate) = rounds.issue();
    let mut held = Box::pin(rounds.hold(gate));
    assert!(held.as_mut().now_or_never().is_none());
    rounds.release();
    held.await;
    let rounds = ReadRounds::new(&[2]);
    rounds.release();
    let (_, gate) = rounds.issue();
    assert!(rounds.hold(gate).now_or_never().is_some());
}

struct Active<'a>(&'a AtomicUsize);
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}
#[async_trait]
impl ObjectStore for Counting {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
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
        if path.as_ref().contains("/slabs/") {
            self.first_slab_read
                .lock()
                .unwrap()
                .get_or_insert_with(std::time::Instant::now);
        }
        self.all_paths.lock().unwrap().push((
            path.to_string(),
            match &opts.range {
                Some(object_store::GetRange::Bounded(r)) => Some(r.clone()),
                _ => None,
            },
        ));
        self.calls.fetch_add(1, Ordering::SeqCst);
        if !opts.head && path.as_ref().contains("/wal/") {
            self.wal_body_reads.lock().unwrap().push(path.to_string());
        }
        if opts.head
            && path.as_ref().contains("/wal/")
            && self.pause_head.swap(false, Ordering::SeqCst)
        {
            self.head_started.notify_one();
            self.resume_head.notified().await;
        }
        if !path.as_ref().contains("/segments/") {
            if opts.head && path.as_ref().contains("/wal/") {
                let active = self.wal_active.fetch_add(1, Ordering::SeqCst) + 1;
                self.wal_max_active.fetch_max(active, Ordering::SeqCst);
                let _active = Active(&self.wal_active);
                if self.delay.load(Ordering::SeqCst) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                return self.inner.get_opts(path, opts).await;
            }
            return self.inner.get_opts(path, opts).await;
        }
        if opts.head {
            self.heads.fetch_add(1, Ordering::SeqCst);
        }
        self.paths.lock().unwrap().push((
            path.to_string(),
            match &opts.range {
                Some(object_store::GetRange::Bounded(r)) => Some(r.clone()),
                _ => None,
            },
        ));
        if let Some(object_store::GetRange::Bounded(range)) = &opts.range {
            self.ranges.lock().unwrap().push(range.clone());
        }
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_active.fetch_max(active, Ordering::SeqCst);
        let rounds = self.read_rounds.lock().unwrap().clone();
        let gated = rounds.as_ref().map(|rounds| rounds.issue());
        let wave = gated
            .as_ref()
            .map_or_else(|| self.wave(), |(wave, _)| *wave);
        self.waves.fetch_max(wave, Ordering::SeqCst);
        let _active = Active(&self.active);
        if let (Some(rounds), Some((_, gate))) = (&rounds, gated) {
            rounds.hold(gate).await;
        } else if self.delay.load(Ordering::SeqCst) {
            self.hold(wave).await;
        }
        self.returned_wave.fetch_max(wave, Ordering::SeqCst);
        if self.fail.swap(false, Ordering::SeqCst) {
            return Err(object_store::Error::Generic {
                store: "counting",
                source: "injected failure".into(),
            });
        }
        let head = opts.head;
        let text_delay = self.text_delay_ms.load(Ordering::SeqCst);
        if text_delay > 0 && path.as_ref().contains("/fts.") {
            tokio::time::sleep(Duration::from_millis(text_delay as u64)).await;
            self.first_text_done
                .lock()
                .unwrap()
                .get_or_insert_with(std::time::Instant::now);
        }
        let mut result = self.inner.get_opts(path, opts).await?;
        if !head && self.short.swap(false, Ordering::SeqCst) {
            result.payload = object_store::GetResultPayload::Stream(
                futures::stream::once(async { Ok(Bytes::new()) }).boxed(),
            );
        }
        Ok(result)
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.inner.delete_stream(paths)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
async fn store(backend: Arc<Counting>) -> Storage {
    Storage::from_backend_with_cache(
        backend,
        Path::default(),
        true,
        false,
        CacheConfig {
            memory_bytes: 64 << 20,
            block_size: 1024,
            max_coalesce_blocks: 256,
            fetch_concurrency: 512,
            // A duplicate request for a read that outlasts the hedging floor would be one more
            // read in a gated round, and under load a round's reads can wait that long for each
            // other.
            hedge_budget: 0.0,
            ..Default::default()
        },
    )
    .await
    .unwrap()
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cold_ann_has_three_read_stages_no_heads_and_warm_queries_hit_cache() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    let docs: Vec<_> = (0..5000)
        .map(|id| {
            let vector: Vec<_> = (0..64)
                .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
                .collect();
            json!({"id":id,"vector":vector,"text":format!("term{} search engine", id % 64)})
        })
        .collect();
    writer
        .write(
            "stages",
            serde_json::from_value(json!({
                "schema":{"text":{"type":"string","full_text_search":true}},
                "distance_metric":"cosine_distance","upsert_rows":docs
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace("stages", true).await.unwrap();
    // Speculation issues the same reads ahead of the query, concurrently with it, so which task
    // reaches the cache first (and how a read counts) would depend on scheduling. Each query below
    // is held to explicit read rounds instead of a timing window, so a stalled CPU cannot split a
    // round: a round's reads all start before any of them returns, and a dependent read can
    // only come from a later round.
    let engine = Engine::with_config(
        store(backend.clone()).await,
        EngineConfig {
            search_speculation: false,
            ..config()
        },
    );
    engine.schema("stages").await.unwrap();
    backend.reset_waves();
    backend.heads.store(0, Ordering::SeqCst);
    backend.ranges.lock().unwrap().clear();
    backend.delay.store(true, Ordering::SeqCst);
    let request =
        serde_json::from_value(json!({"rank_by":["vector","ANN",docs[0]["vector"]],"top_k":10}))
            .unwrap();
    // The directory, the leaf scan (two reads), and the rerank: three sequential rounds. A
    // stall (no read issued or released for a whole window) detects a blocked or changed plan.
    let rounds = Arc::new(ReadRounds::new(&[1, 2, 1]));
    *backend.read_rounds.lock().unwrap() = Some(rounds.clone());
    let cold = rounds.drive(engine.query("stages", request)).await;
    rounds.release();
    *backend.read_rounds.lock().unwrap() = None;
    let cold = cold
        .expect("cold ANN query could not issue a complete read round")
        .unwrap();
    rounds.assert_finished();
    assert_eq!(cold.result.rows.as_ref().unwrap().len(), 10);
    assert_eq!(backend.heads.load(Ordering::SeqCst), 0);
    assert_eq!(backend.waves.load(Ordering::SeqCst), 3);
    assert!(cold.performance.cache_hit_ratio < 1.0);
    // This namespace has no tier and one small segment, so its second query builds the resident
    // exact-scan block (Round ST1), reading what the first query's plan did not. The third and
    // later queries are pure memory hits.
    let request =
        serde_json::from_value(json!({"rank_by":["vector","ANN",docs[0]["vector"]],"top_k":10}))
            .unwrap();
    let built = engine.query("stages", request).await.unwrap();
    assert_eq!(cold.result.rows, built.result.rows);
    let reads = backend.ranges.lock().unwrap().len();
    let request =
        serde_json::from_value(json!({"rank_by":["vector","ANN",docs[0]["vector"]],"top_k":10}))
            .unwrap();
    let (warm, diagnostics) = engine
        .query_with_diagnostics("stages", request)
        .await
        .unwrap();
    assert_eq!(diagnostics.backend.len(), 1, "{diagnostics:?}");
    assert_eq!(diagnostics.backend[0].operation, "head");
    assert_eq!(diagnostics.backend[0].requests, 1);
    assert_eq!(diagnostics.backend[0].bytes, 0);
    assert_eq!(cold.result.rows, warm.result.rows);
    assert_eq!(backend.ranges.lock().unwrap().len(), reads);
    assert_eq!(warm.performance.cache_hit_ratio, 1.0);
    assert_eq!(warm.performance.cache_temperature, "hot");
    // Exercise the cached snapshot even when the debug query takes more than a minute under
    // parallel load. The default freshness interval would legitimately trigger a refresh.
    let eventual = serde_json::from_value(json!({
        "rank_by":["vector","ANN",docs[0]["vector"]],"top_k":10,
        "consistency":{"level":"eventual","max_staleness_seconds":3600}
    }))
    .unwrap();
    let (response, diagnostics) = engine
        .query_with_diagnostics("stages", eventual)
        .await
        .unwrap();
    assert_eq!(warm.result.rows, response.result.rows);
    assert!(diagnostics.backend.is_empty(), "{diagnostics:?}");
    // A fresh engine and storage handle also keep the text metadata stage together: four reads
    // in the first round, then one.
    let engine = Engine::with_config(
        store(backend.clone()).await,
        EngineConfig {
            search_speculation: false,
            ..config()
        },
    );
    backend.reset_waves();
    let request =
        serde_json::from_value(json!({"rank_by":["text","BM25","search engine term1"],"top_k":10}))
            .unwrap();
    let rounds = Arc::new(ReadRounds::new(&[4, 1]));
    *backend.read_rounds.lock().unwrap() = Some(rounds.clone());
    let cold = rounds.drive(engine.query("stages", request)).await;
    rounds.release();
    *backend.read_rounds.lock().unwrap() = None;
    let cold = cold
        .expect("cold BM25 query could not issue a complete read round")
        .unwrap();
    rounds.assert_finished();
    assert_eq!(cold.result.rows.as_ref().unwrap().len(), 10);
    assert!(backend.waves.load(Ordering::SeqCst) <= 3);
    let reads = backend.ranges.lock().unwrap().len();
    let request =
        serde_json::from_value(json!({"rank_by":["text","BM25","search engine term1"],"top_k":10}))
            .unwrap();
    let warm = engine.query("stages", request).await.unwrap();
    assert_eq!(cold.result.rows, warm.result.rows);
    assert_eq!(backend.ranges.lock().unwrap().len(), reads);
    assert_eq!(warm.performance.cache_hit_ratio, 1.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cold_open_reads_the_directory_hint_alongside_the_manifest() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable.clone(), config());
    let docs: Vec<_> = (0..3000)
        .map(|id| {
            let vector: Vec<_> = (0..64)
                .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
                .collect();
            json!({"id":id,"vector":vector})
        })
        .collect();
    writer
        .write(
            "hinted",
            serde_json::from_value(json!({"distance_metric":"cosine_distance","upsert_rows":docs}))
                .unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace("hinted", true).await.unwrap();
    let cold_waves = |backend: Arc<Counting>| async move {
        let engine = Engine::with_config(store(backend.clone()).await, config());
        backend.reset_waves();
        backend.delay.store(true, Ordering::SeqCst);
        let request =
            serde_json::from_value(json!({"rank_by":["vector","ANN",docs_vector()],"top_k":10}))
                .unwrap();
        let rows = engine.query("hinted", request).await.unwrap().result.rows;
        backend.delay.store(false, Ordering::SeqCst);
        (backend.waves.load(Ordering::SeqCst), rows)
    };
    fn docs_vector() -> Vec<f32> {
        (0..64)
            .map(|d| ((d * 104729) as f64).sin() as f32)
            .collect()
    }
    let (with_hint, rows) = cold_waves(backend.clone()).await;
    let hints: Vec<_> = writable
        .list("ns/hinted/segments/")
        .await
        .unwrap()
        .into_iter()
        .filter(|o| o.key.contains("ann-dir-latest"))
        .collect();
    assert_eq!(hints.len(), 1, "one hint per vector attribute");
    for hint in &hints {
        writable.delete(&hint.key).await.unwrap();
    }
    let (without_hint, rows_without) = cold_waves(backend.clone()).await;
    assert_eq!(rows, rows_without);
    assert!(
        with_hint < without_hint,
        "the hint saves a wave: {with_hint} against {without_hint}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slab_hint_skips_the_upgraded_segment_directory_and_missing_slabs_fall_back() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable.clone(), config());
    let vector = |id: usize| -> Vec<f32> {
        (0..32)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    let docs: Vec<_> = (0..3000)
        .map(|id| json!({"id":id,"vector":vector(id)}))
        .collect();
    writer
        .write(
            "slab-hints",
            serde_json::from_value(json!({
                "distance_metric":"cosine_distance", "upsert_rows":docs,
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace("slab-hints", true).await.unwrap();
    let scratch = tempfile::tempdir().unwrap();
    writer
        .recluster(
            "slab-hints",
            &bf_engine::ReclusterOptions {
                attribute: "vector".into(),
                cells: 1,
                cluster_rows: 200,
                max_slab_rows: 10_000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
    let segment_hint = "ann-dir-latest-616e6e76323a766563746f72.bin";
    let slab_hint = "ns/slab-hints/segments/ann-dir-latest-616e6e333a766563746f72.bin";
    // Both hints exist, as they do after a lossless upgrade. Delaying reads makes an
    // eager segment-hint request observable even when it would later be canceled.
    assert!(
        writable
            .get(&format!("ns/slab-hints/segments/{segment_hint}"))
            .await
            .is_ok()
    );
    let request = json!({"rank_by":["vector","ANN",vector(17)],"top_k":10});
    backend.paths.lock().unwrap().clear();
    backend.delay.store(true, Ordering::SeqCst);
    let reader = Engine::with_config(store(backend.clone()).await, config());
    let with_slab = reader
        .query(
            "slab-hints",
            serde_json::from_value(request.clone()).unwrap(),
        )
        .await
        .unwrap()
        .result
        .rows;
    assert!(
        !backend
            .paths
            .lock()
            .unwrap()
            .iter()
            .any(|(path, _)| path.contains(segment_hint))
    );
    // An absent hint remains advisory: the reader can fetch the ordinary directory,
    // and still return exactly the same tier results.
    writable.delete(slab_hint).await.unwrap();
    backend.paths.lock().unwrap().clear();
    let reader = Engine::with_config(store(backend.clone()).await, config());
    let without_slab = reader
        .query("slab-hints", serde_json::from_value(request).unwrap())
        .await
        .unwrap()
        .result
        .rows;
    assert_eq!(with_slab, without_slab);
    assert!(
        backend
            .paths
            .lock()
            .unwrap()
            .iter()
            .any(|(path, _)| path.contains(segment_hint))
    );
    backend.delay.store(false, Ordering::SeqCst);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_wal_write_discards_speculative_results() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    writer
        .write(
            "race",
            serde_json::from_value(json!({"upsert_rows":[{"id":1,"n":1}]})).unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace("race", true).await.unwrap();
    let reader = Engine::with_config(store(backend.clone()).await, config());
    let request: bf_types::QueryRequest =
        serde_json::from_value(json!({"rank_by":["id","asc"],"top_k":1,"include_attributes":true}))
            .unwrap();
    reader.query("race", request.clone()).await.unwrap();
    backend.pause_head.store(true, Ordering::SeqCst);
    let searching = reader.clone();
    let task = tokio::spawn(async move { searching.query("race", request).await });
    tokio::time::timeout(Duration::from_secs(10), backend.head_started.notified())
        .await
        .unwrap();
    writer
        .write(
            "race",
            serde_json::from_value(json!({"patch_rows":[{"id":1,"n":2}]})).unwrap(),
        )
        .await
        .unwrap();
    backend.resume_head.notify_one();
    let response = task.await.unwrap().unwrap();
    assert_eq!(response.result.rows.unwrap()[0]["n"], 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn repeated_strong_checks_do_not_extend_checkpoint_retention() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    writer
        .write(
            "expiry",
            serde_json::from_value(json!({"upsert_rows":[{"id":1}]})).unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace("expiry", true).await.unwrap();
    let reader = Engine::with_config(
        store(backend).await,
        EngineConfig {
            retention: Duration::from_millis(100),
            ..config()
        },
    );
    let request: bf_types::QueryRequest =
        serde_json::from_value(json!({"rank_by":["id","asc"],"top_k":1})).unwrap();
    reader.query("expiry", request.clone()).await.unwrap();
    let mut refreshed = false;
    for _ in 0..4 {
        tokio::time::sleep(Duration::from_millis(20)).await;
        let (_, measured) = reader
            .query_with_diagnostics("expiry", request.clone())
            .await
            .unwrap();
        refreshed |= measured
            .backend
            .iter()
            .any(|entry| entry.operation == "list");
    }
    assert!(refreshed, "WAL freshness must not reset checkpoint age");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn independent_strong_queries_check_wal_concurrently() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    writer
        .write(
            "parallel",
            serde_json::from_value(json!({"upsert_rows":[{"id":1}]})).unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace("parallel", true).await.unwrap();
    let reader = Engine::with_config(store(backend.clone()).await, config());
    let request: bf_types::QueryRequest =
        serde_json::from_value(json!({"rank_by":["id","asc"],"top_k":1})).unwrap();
    reader.query("parallel", request.clone()).await.unwrap();
    backend.delay.store(true, Ordering::SeqCst);
    backend.wal_max_active.store(0, Ordering::SeqCst);
    futures::future::try_join_all((0..8).map(|_| reader.query("parallel", request.clone())))
        .await
        .unwrap();
    assert!(
        backend.wal_max_active.load(Ordering::SeqCst) >= 2,
        "strong checks must not serialize under the namespace lock"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn strong_ann_fallback_only_probes_in_the_general_path_when_the_graph_is_cold() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable.clone(), config());
    let ns = "cold-graph";
    let vector = |id: usize| {
        (0..32)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect::<Vec<_>>()
    };
    let docs: Vec<_> = (0..3000)
        .map(|id| json!({"id":id,"vector":vector(id)}))
        .collect();
    writer
        .write(
            ns,
            serde_json::from_value(json!({
                "distance_metric":"cosine_distance", "upsert_rows":docs,
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace(ns, true).await.unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
    std::fs::create_dir_all(&root).unwrap();
    let scratch = tempfile::Builder::new()
        .prefix("sp1-cold-graph-")
        .tempdir_in(root)
        .unwrap();
    writer
        .recluster(
            ns,
            &bf_engine::ReclusterOptions {
                attribute: "vector".into(),
                cells: 1,
                cluster_rows: 200,
                max_slab_rows: 10_000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
    let (_, manifest) = bf_wal::Wal::new(writable, ns)
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.ann_tiers["vector"].len(), 1);

    let reader = Engine::with_config(store(backend).await, config());
    let request: bf_types::QueryRequest = serde_json::from_value(json!({
        "rank_by":["vector","ANN",vector(3000)],"top_k":1,"include_attributes":["id"],
    }))
    .unwrap();
    // Load the resident tier without warming its graph.
    reader.schema(ns).await.unwrap();
    let io = tokio::runtime::Handle::current();
    tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(bf_engine::on_query_reactor(io, async move {
                let query = || async {
                    let typed = Arc::new(bf_storage::BackendStats::default());
                    assert!(matches!(
                        typed
                            .scope(
                                "typed",
                                reader.query_ids_or_ticket(ns, &request, std::time::Instant::now())
                            )
                            .await
                            .unwrap(),
                        bf_engine::Typed::Declined(_)
                    ));
                    assert!(typed.snapshot().iter().all(|op| op.operation != "head"));
                    reader
                        .query_with_diagnostics(ns, request.clone())
                        .await
                        .unwrap()
                };
                let (before, diagnostics) = query().await;
                assert_ne!(before.result.rows.unwrap()[0]["id"], 3000);
                assert_eq!(
                    diagnostics
                        .backend
                        .iter()
                        .filter(|op| op.operation == "head")
                        .map(|op| op.requests)
                        .sum::<u64>(),
                    1
                );
                writer
                    .write(
                        ns,
                        serde_json::from_value(json!({
                            "upsert_rows":[{"id":3000,"vector":vector(3000)}],
                        }))
                        .unwrap(),
                    )
                    .await
                    .unwrap();
                let (after, _) = query().await;
                assert_eq!(after.result.rows.unwrap()[0]["id"], 3000);
            }))
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn materializing_columns_fetches_bounded_block_batches_concurrently() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    writer.write("bulk", serde_json::from_value(json!({
        "distance_metric":"cosine_distance",
        "upsert_rows":(0..4096).map(|id|json!({"id":id,"vector":(0..64).map(|d| (id+d) as f32).collect::<Vec<_>>()})).collect::<Vec<_>>()
    })).unwrap()).await.unwrap();
    writer.index_namespace("bulk", true).await.unwrap();
    let cold = Engine::with_config(store(backend.clone()).await, config());
    backend.max_active.store(0, Ordering::SeqCst);
    backend.delay.store(true, Ordering::SeqCst);
    let result = cold
        .query_exhaustive(
            "bulk",
            serde_json::from_value(json!({
                "rank_by":["id","desc"],"top_k":3,"include_attributes":true
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(result.result.rows.as_ref().unwrap()[0]["id"], 4095);
    assert_eq!(
        result.result.rows.as_ref().unwrap()[0]["vector"]
            .as_array()
            .unwrap()
            .len(),
        64
    );
    assert!(backend.max_active.load(Ordering::SeqCst) > 1);
}

#[tokio::test]
async fn idle_indexing_skips_io_but_force_compaction_and_remote_polling_still_work() {
    let backend = Arc::new(Counting::default());
    let storage = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let tuning = EngineConfig {
        indexing: false,
        index_rows: 1,
        index_age: Duration::from_secs(2),
        compaction_segments: 2,
        ..config()
    };
    let local = Engine::with_config(storage.clone(), tuning.clone());
    let remote = Engine::with_config(storage.clone(), tuning);
    local
        .write(
            "idle",
            serde_json::from_value(json!({"upsert_rows":[{"id":1,"n":1}]})).unwrap(),
        )
        .await
        .unwrap();
    local.index_namespace("idle", true).await.unwrap();
    let before = backend.calls.load(Ordering::SeqCst);
    assert!(!local.index_namespace("idle", false).await.unwrap());
    assert_eq!(backend.calls.load(Ordering::SeqCst), before);
    remote
        .write(
            "idle",
            serde_json::from_value(json!({"upsert_rows":[{"id":2,"n":2}]})).unwrap(),
        )
        .await
        .unwrap();
    let before = backend.calls.load(Ordering::SeqCst);
    assert!(!local.index_namespace("idle", false).await.unwrap());
    assert_eq!(backend.calls.load(Ordering::SeqCst), before);
    assert!(local.index_namespace("idle", true).await.unwrap());
    // Two fresh one-row segments still compact immediately, without waiting for age.
    assert!(local.index_namespace("idle", false).await.unwrap());
    let wal = bf_wal::Wal::new(storage, "idle").unwrap();
    assert_eq!(
        wal.latest_manifest()
            .await
            .unwrap()
            .unwrap()
            .1
            .segments
            .len(),
        1
    );
    remote
        .write(
            "idle",
            serde_json::from_value(json!({"upsert_rows":[{"id":3,"n":3}]})).unwrap(),
        )
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(2100)).await;
    assert!(local.index_namespace("idle", false).await.unwrap());
    assert_eq!(
        wal.latest_manifest().await.unwrap().unwrap().1.stats.rows,
        3
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cold_ann_over_twenty_segments_uses_the_directory() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    let vector = |id: usize| -> Vec<f32> {
        (0..128)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    for batch in 0..20 {
        let docs: Vec<_> = (0..1200)
            .map(|n| {
                let id = batch * 1200 + n;
                json!({"id":id,"vector":vector(id),"label":format!("doc{id}")})
            })
            .collect();
        writer
            .write(
                "many",
                serde_json::from_value(json!({
                    "distance_metric":"euclidean_squared","upsert_rows":docs
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        writer.index_namespace("many", true).await.unwrap();
    }
    let segments = backend
        .inner
        .list(None)
        .filter(|o| {
            futures::future::ready(
                o.as_ref()
                    .is_ok_and(|o| o.location.as_ref().ends_with(".bfa")),
            )
        })
        .count()
        .await;
    assert!(segments >= 20, "expected 20 segments, found {segments}");
    let query = |ids_only: bool| -> bf_types::QueryRequest {
        let mut q = json!({"rank_by":["vector","ANN",vector(777)],"top_k":10});
        if !ids_only {
            q["include_attributes"] = json!(["label"]);
        }
        serde_json::from_value(q).unwrap()
    };
    for (ids_only, max_waves) in [(true, 3), (false, 4)] {
        let engine = Engine::with_config(
            store(backend.clone()).await,
            // The held read rounds below count every read, including a speculative search's.
            EngineConfig {
                search_speculation: false,
                ..config()
            },
        );
        backend.reset_waves();
        backend.ranges.lock().unwrap().clear();
        backend.paths.lock().unwrap().clear();
        // This fixed fixture issues three directory hints, 22 parallel scan and column
        // prefetch reads, and then the rerank and winner-column reads: 14 when an attribute is
        // returned, and one when only IDs are (this fixture's IDs are consecutive runs, so the
        // winners' IDs need no read). Holding each whole batch proves that the query needs at
        // most three sequential read rounds. In particular, a fourth dependent read round
        // cannot sneak through because a CPU stall split a timing window. A stall (no read
        // issued or released for a whole window) detects a blocked or changed plan.
        let rounds = Arc::new(ReadRounds::new(if ids_only {
            &[3, 22, 1][..]
        } else {
            &[3, 22, 14][..]
        }));
        *backend.read_rounds.lock().unwrap() = Some(rounds.clone());
        let cold = rounds.drive(engine.query("many", query(ids_only))).await;
        rounds.release();
        *backend.read_rounds.lock().unwrap() = None;
        let cold = cold
            .expect("cold query could not issue a complete read round")
            .unwrap();
        rounds.assert_finished();
        let rows = cold.result.rows.as_ref().unwrap();
        assert_eq!(rows.len(), 10);
        assert_eq!(rows[0]["id"], 777);
        let waves = backend.waves.load(Ordering::SeqCst);
        let requests = backend.ranges.lock().unwrap().len();
        let metadata_reads = backend
            .paths
            .lock()
            .unwrap()
            .iter()
            .filter(|(path, range)| path.ends_with(".bfa") && range.is_none())
            .count();
        eprintln!(
            "ids_only={ids_only} waves={waves} requests={requests} metadata={metadata_reads}"
        );
        if std::env::var_os("TRACE_PATHS").is_some() {
            for (path, range) in backend.paths.lock().unwrap().iter() {
                eprintln!("  {} {:?}", path.rsplit('/').next().unwrap(), range);
            }
        }
        assert!(waves <= max_waves, "{waves} waves");
        assert_eq!(metadata_reads, 0, "no ANN object is fetched whole");
        assert!(requests < 100, "{requests} requests");
        let exact = engine
            .query_exhaustive(
                "many",
                serde_json::from_value(json!({"rank_by":["vector","ANN",vector(777)],"top_k":10}))
                    .unwrap(),
            )
            .await
            .unwrap();
        let want: std::collections::BTreeSet<_> = exact
            .result
            .rows
            .unwrap()
            .iter()
            .map(|r| r["id"].clone().to_string())
            .collect();
        let got = rows
            .iter()
            .filter(|r| want.contains(&r["id"].to_string()))
            .count();
        assert!(got >= 9, "recall {got}/10");
    }
}

/// Cold ANN waves and requests, and the reads a publication needs, do not grow with the number
/// of segments (a 1M-equivalent namespace has dozens of them).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn directory_cost_and_publication_do_not_grow_with_segment_count() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    let vector = |id: usize| -> Vec<f32> {
        (0..64)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    let query = || -> bf_types::QueryRequest {
        serde_json::from_value(json!({"rank_by":["vector","ANN",vector(77)],"top_k":10})).unwrap()
    };
    let mut cold = Vec::new();
    let mut publish_reads = Vec::new();
    for batch in 0..60usize {
        let docs: Vec<_> = (0..400)
            .map(|n| {
                let id = batch * 400 + n;
                json!({"id":id,"vector":vector(id)})
            })
            .collect();
        writer
            .write(
                "grow",
                serde_json::from_value(json!({
                    "distance_metric":"euclidean_squared","upsert_rows":docs
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        backend.paths.lock().unwrap().clear();
        writer.index_namespace("grow", true).await.unwrap();
        let reads: Vec<String> = backend
            .paths
            .lock()
            .unwrap()
            .iter()
            .map(|(p, _)| p.rsplit('/').next().unwrap().to_string())
            .collect();
        // Count objects, not GETs: how many requests an object takes depends on the cache block.
        let count = |ext: &str| {
            reads
                .iter()
                .filter(|p| p.contains(ext))
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        };
        // Publishing opens no existing segment's index, and reads only new fragments.
        publish_reads.push((batch, count(".bfa"), count(".bfd")));
        if batch + 1 == 6 || batch + 1 == 60 {
            let engine = Engine::with_config(store(backend.clone()).await, config());
            backend.reset_waves();
            backend.ranges.lock().unwrap().clear();
            backend.delay.store(true, Ordering::SeqCst);
            let result = engine.query("grow", query()).await.unwrap();
            backend.delay.store(false, Ordering::SeqCst);
            assert_eq!(result.result.rows.as_ref().unwrap()[0]["id"], 77);
            cold.push((
                batch + 1,
                backend.waves.load(Ordering::SeqCst),
                backend.ranges.lock().unwrap().len(),
            ));
        }
    }
    eprintln!("cold (segments, waves, requests): {cold:?}");
    eprintln!("publication reads (batch, bfa, bfd): {publish_reads:?}");
    assert!(cold.iter().all(|c| c.1 <= 3), "waves {cold:?}");
    // Requests follow the number of probed clusters, not the segment count: ten times the
    // segments (and rows) stays well under ten times the requests.
    assert!(cold[1].2 <= cold[0].2 * 6, "requests grew: {cold:?}");
    assert!(cold[1].2 < 100, "requests {cold:?}");
    for (batch, bfa, bfd) in &publish_reads {
        // Only the new object and the compacted object contribute resident metadata.
        assert!(*bfa <= 2, "batch {batch} read {bfa} ANN objects");
        assert!(*bfd <= 1, "batch {batch} read {bfd} directories");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_ann_uses_the_directory_without_opening_id_indexes() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    let vector = |id: usize| -> Vec<f32> {
        (0..64)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    for batch in 0..12usize {
        let docs: Vec<_> = (0..400)
            .map(|n| {
                let id = batch * 400 + n;
                json!({"id":id,"vector":vector(id),"tag":(id % 50) as i64})
            })
            .collect();
        writer
            .write(
                "filt",
                serde_json::from_value(json!({
                    "schema":{"tag":{"type":"int","filterable":true}},
                    "distance_metric":"euclidean_squared","upsert_rows":docs
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        writer.index_namespace("filt", true).await.unwrap();
    }
    let distance = |id: usize| -> f32 {
        vector(id)
            .iter()
            .zip(vector(123))
            .map(|(a, b)| (a - b) * (a - b))
            .sum()
    };
    // (filter, whether the filtered set is small enough to need an exact answer)
    for (filter, tag_ok, exact) in [
        (
            json!(["tag", "Eq", 7]),
            (|t: usize| t == 7) as fn(usize) -> bool,
            true,
        ),
        (json!(["tag", "Lt", 25]), |t: usize| t < 25, false),
    ] {
        let mut expected: Vec<_> = (0..4800).filter(|id| tag_ok(id % 50)).collect();
        expected.sort_by(|a, b| distance(*a).total_cmp(&distance(*b)));
        expected.truncate(10);
        // The exact route fetches every allowed row; with a zero budget the second filter
        // goes through code scans of the nearest clusters instead.
        let engine = Engine::with_config(
            store(backend.clone()).await,
            EngineConfig {
                exact_fetch_rows: if exact { 8192 } else { 0 },
                ..config()
            },
        );
        backend.reset_waves();
        backend.paths.lock().unwrap().clear();
        backend.delay.store(true, Ordering::SeqCst);
        let request = serde_json::from_value(json!({
            "rank_by":["vector","ANN",vector(123)],"top_k":10,"filters":filter
        }))
        .unwrap();
        let result = engine.query("filt", request).await.unwrap();
        backend.delay.store(false, Ordering::SeqCst);
        let got: Vec<usize> = result
            .result
            .rows
            .as_ref()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_u64().unwrap() as usize)
            .collect();
        assert!(got.iter().all(|id| tag_ok(id % 50)), "{got:?}");
        let hits = got.iter().filter(|id| expected.contains(id)).count();
        assert!(
            if exact { hits == 10 } else { hits >= 9 },
            "{filter}: {hits} of 10, got {got:?} want {expected:?}"
        );
        let reads: Vec<String> = backend
            .paths
            .lock()
            .unwrap()
            .iter()
            .map(|(p, _)| p.clone())
            .collect();
        assert!(
            !reads.iter().any(|p| p.contains(".bfi")),
            "filtered ANN read an ID index: {reads:?}"
        );
        let waves = backend.waves.load(Ordering::SeqCst);
        assert!(waves <= 5, "{waves} waves: {reads:#?}");
    }
}

/// An unindexed tail (new rows, overwrites of segment rows, and deletes) keeps the directory
/// path: no ID index is opened, shadowed rows are dropped by ID, and answers stay exact.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unindexed_tail_keeps_the_directory_path() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    let vector = |id: usize| -> Vec<f32> {
        (0..64)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    for batch in 0..12usize {
        let docs: Vec<_> = (0..400)
            .map(|n| {
                let id = batch * 400 + n;
                json!({"id":id,"vector":vector(id)})
            })
            .collect();
        writer
            .write(
                "tail",
                serde_json::from_value(json!({
                    "distance_metric":"euclidean_squared","upsert_rows":docs
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        writer.index_namespace("tail", true).await.unwrap();
    }
    // The query's own nearest neighbours are deleted or overwritten in the tail, so shadowed
    // rows really do rank in the segments' top results.
    let target = vector(123);
    let distance =
        |v: &[f32]| -> f32 { v.iter().zip(&target).map(|(a, b)| (a - b) * (a - b)).sum() };
    let mut logical: std::collections::BTreeMap<usize, Vec<f32>> =
        (0..4800).map(|id| (id, vector(id))).collect();
    let mut by_distance: Vec<usize> = logical.keys().copied().collect();
    by_distance.sort_by(|a, b| distance(&logical[a]).total_cmp(&distance(&logical[b])));
    let doomed: Vec<usize> = by_distance[..3].to_vec();
    let moved: Vec<usize> = by_distance[3..6].to_vec();
    let mut tail_docs = Vec::new();
    for id in &moved {
        // Moved far away from the query.
        let far: Vec<f32> = vector(*id).iter().map(|x| x + 50.0).collect();
        logical.insert(*id, far.clone());
        tail_docs.push(json!({"id":id,"vector":far}));
    }
    for id in 5000..5050usize {
        logical.insert(id, vector(id));
        tail_docs.push(json!({"id":id,"vector":vector(id)}));
    }
    for id in &doomed {
        logical.remove(id);
    }
    writer
        .write(
            "tail",
            serde_json::from_value(json!({"upsert_rows":tail_docs,"deletes":doomed})).unwrap(),
        )
        .await
        .unwrap();
    let mut expected: Vec<usize> = logical.keys().copied().collect();
    expected.sort_by(|a, b| distance(&logical[a]).total_cmp(&distance(&logical[b])));
    expected.truncate(10);
    let engine = Engine::with_config(store(backend.clone()).await, config());
    backend.reset_waves();
    backend.paths.lock().unwrap().clear();
    backend.delay.store(true, Ordering::SeqCst);
    let request = serde_json::from_value(json!({
        "rank_by":["vector","ANN",target],"top_k":10
    }))
    .unwrap();
    let result = engine.query("tail", request).await.unwrap();
    backend.delay.store(false, Ordering::SeqCst);
    let got: Vec<usize> = result
        .result
        .rows
        .as_ref()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap() as usize)
        .collect();
    assert!(
        !got.iter()
            .any(|id| doomed.contains(id) || moved.contains(id)),
        "shadowed rows leaked: {got:?}"
    );
    let hits = got.iter().filter(|id| expected.contains(id)).count();
    assert!(hits >= 9, "{hits} of 10: got {got:?} want {expected:?}");
    let reads: Vec<String> = backend
        .paths
        .lock()
        .unwrap()
        .iter()
        .map(|(p, _)| p.clone())
        .collect();
    assert!(
        !reads.iter().any(|p| p.contains(".bfi")),
        "an unindexed tail opened an ID index: {reads:?}"
    );
    assert!(backend.waves.load(Ordering::SeqCst) <= 4);
}

/// While writes keep arriving, a bulk load accumulates its tail into a large segment instead
/// of flushing a small one every cycle; once the limit is reached (or the writes stop) it
/// flushes, and a forced index always flushes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_writes_accumulate_into_one_large_segment() {
    let backend = Arc::new(Counting::default());
    let engine = Engine::with_config(
        Storage::from_backend(backend.clone(), Path::default(), false, false)
            .await
            .unwrap(),
        EngineConfig {
            index_rows: 10,
            bulk_flush_rows: 1000,
            ..config()
        },
    );
    let write = |from: usize, rows: usize| {
        let docs: Vec<_> = (from..from + rows)
            .map(|id| json!({"id":id,"vector":[id as f32, 1.0]}))
            .collect();
        engine.write(
            "bulk",
            serde_json::from_value(json!({
                "distance_metric":"euclidean_squared","upsert_rows":docs
            }))
            .unwrap(),
        )
    };
    write(0, 300).await.unwrap();
    // Writes are still hot and the tail is under the limit: nothing is built.
    assert!(!engine.index_namespace("bulk", false).await.unwrap());
    write(300, 300).await.unwrap();
    assert!(!engine.index_namespace("bulk", false).await.unwrap());
    // Past the row limit the whole tail becomes one segment.
    write(600, 500).await.unwrap();
    assert!(engine.index_namespace("bulk", false).await.unwrap());
    let fresh = Engine::with_config(store(backend.clone()).await, config());
    let described = fresh
        .query(
            "bulk",
            serde_json::from_value(json!({"rank_by":["vector","ANN",[5.0,1.0]],"top_k":3}))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(described.result.rows.as_ref().unwrap().len(), 3);
    let segments = backend
        .inner
        .list(None)
        .filter(|o| {
            futures::future::ready(
                o.as_ref()
                    .is_ok_and(|o| o.location.as_ref().ends_with("docs.bfc")),
            )
        })
        .count()
        .await;
    assert_eq!(segments, 1);
    // A forced index flushes even a small hot tail.
    write(2000, 5).await.unwrap();
    assert!(engine.index_namespace("bulk", true).await.unwrap());
}

/// Garbage collection republishes the manifest without advancing the checkpoint. A node that
/// holds the unindexed tail in memory must keep it, not download the WAL payloads again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manifest_republication_keeps_the_resident_tail() {
    let backend = Arc::new(Counting::default());
    let engine = Engine::with_config(
        Storage::from_backend(backend.clone(), Path::default(), false, false)
            .await
            .unwrap(),
        EngineConfig {
            retention: std::time::Duration::from_millis(1),
            ..config()
        },
    );
    let write = |from: usize, rows: usize| {
        let docs: Vec<_> = (from..from + rows)
            .map(|id| json!({"id":id,"vector":[id as f32, 1.0],"pad":"x".repeat(200)}))
            .collect();
        engine.write(
            "gc",
            serde_json::from_value(json!({
                "distance_metric":"euclidean_squared","upsert_rows":docs
            }))
            .unwrap(),
        )
    };
    write(0, 1000).await.unwrap();
    engine.index_namespace("gc", true).await.unwrap();
    write(1000, 1000).await.unwrap();
    engine.index_namespace("gc", true).await.unwrap();
    // Slot 3 holds the unindexed tail.
    write(2000, 1000).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    backend.wal_body_reads.lock().unwrap().clear();
    let removed = engine.collect_garbage("gc").await.unwrap();
    assert!(removed > 0, "garbage collection published nothing");
    let request =
        serde_json::from_value(json!({"rank_by":["vector","ANN",[2500.0, 1.0]],"top_k":3}))
            .unwrap();
    let result = engine.query("gc", request).await.unwrap();
    assert_eq!(result.result.rows.as_ref().unwrap()[0]["id"], 2500);
    write(3000, 10).await.unwrap();
    let wal = bf_wal::Wal::new(engine.storage().clone(), "gc").unwrap();
    assert!(
        !backend.wal_body_reads.lock().unwrap().contains(&wal.key(3)),
        "the tail was downloaded again"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cold_bm25_reads_term_chunks_not_whole_dictionaries() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    let segments = 6;
    for s in 0..segments {
        // Every document carries six terms that occur nowhere else, so each segment's
        // dictionary has about 9,000 terms (several chunks).
        let docs: Vec<_> = (0..1500)
            .map(|i| {
                let n = s * 1500 + i;
                let unique: Vec<_> = (0..6).map(|t| format!("u{n}x{t}")).collect();
                json!({"id":n,"text":format!("common {}", unique.join(" "))})
            })
            .collect();
        writer
            .write(
                "chunks",
                serde_json::from_value(json!({
                    "schema":{"text":{"type":"string","full_text_search":true}},
                    "upsert_rows":docs
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        writer.index_namespace("chunks", true).await.unwrap();
    }
    let engine = Engine::with_config(store(backend.clone()).await, config());
    engine.schema("chunks").await.unwrap();
    backend.paths.lock().unwrap().clear();
    let request =
        serde_json::from_value(json!({"rank_by":["text","BM25","u7x3"],"top_k":10})).unwrap();
    let cold = engine.query("chunks", request).await.unwrap();
    assert_eq!(cold.result.rows.as_ref().unwrap().len(), 1);
    // Bytes requested from FTS and statistics objects, against the whole of those objects.
    let reads: u64 = backend
        .paths
        .lock()
        .unwrap()
        .iter()
        .filter(|(p, _)| p.contains(".bft") || p.contains("text-stats"))
        .map(|(_, r)| r.as_ref().map_or(0, |r| r.end - r.start))
        .sum();
    let total: u64 = {
        let mut sum = 0;
        let mut list = backend.inner.list(None);
        while let Some(meta) = list.next().await {
            let meta = meta.unwrap();
            if meta.location.as_ref().contains(".bft")
                || meta.location.as_ref().contains("text-stats")
            {
                sum += meta.size;
            }
        }
        sum
    };
    eprintln!("cold BM25 read {reads} of {total} FTS and statistics bytes");
    assert!(reads * 20 < total, "read {reads} of {total}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_text_keys_remove_winner_id_column_reads() {
    let backend = Arc::new(Counting::default());
    let storage = Storage::from_backend_with_cache(
        backend.clone(),
        Path::default(),
        false,
        false,
        CacheConfig {
            memory_bytes: 64 << 20,
            block_size: 1024,
            max_coalesce_blocks: 256,
            fetch_concurrency: 512,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let e = Engine::with_config(storage.clone(), config());
    let rows: Vec<_> = (0..30000u64)
        .map(|row| {
            let filler = format!("{:016x}", row.wrapping_mul(0x9e3779b97f4a7c15)).repeat(4);
            let text = if row % 3000 == 0 {
                format!("needle {filler}")
            } else {
                filler
            };
            json!({"id":1000000000+row,"text":text})
        })
        .collect();
    e.write(
        "keys",
        serde_json::from_value(json!({
            "schema":{"text":{"type":"string","full_text_search":true}},"upsert_rows":rows
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("keys", true).await.unwrap();
    let wal = bf_wal::Wal::new(storage.clone(), "keys").unwrap();
    let (seq, mut manifest) = wal.latest_manifest().await.unwrap().unwrap();
    assert_eq!(manifest.segments.len(), 1);
    assert!(manifest.segments[0].files["ids"].size > 128 << 10);
    assert!(manifest.segments[0].files["text_keys"].size < 128);
    let query =
        || serde_json::from_value(json!({"rank_by":["text","BM25","needle"],"top_k":10})).unwrap();
    e.drop_caches().await;
    backend.paths.lock().unwrap().clear();
    let with_keys = e.query("keys", query()).await.unwrap().result.rows.unwrap();
    let fast_paths = backend.paths.lock().unwrap().clone();
    assert!(
        fast_paths
            .iter()
            .any(|(path, _)| path.contains("text-keys."))
    );
    let fast_docs = fast_paths
        .iter()
        .filter(|(path, _)| path.contains("docs.bfc"))
        .count();
    // The compact map replaces both the footer prefetch and winner-ID column reads.
    assert_eq!(fast_docs, 0);
    for projection in [json!(["id"]), json!([]), json!(false)] {
        e.drop_caches().await;
        backend.paths.lock().unwrap().clear();
        let request = serde_json::from_value(json!({
            "rank_by":["text","BM25","needle"],"top_k":10,"include_attributes":projection,
        }))
        .unwrap();
        let result = e.query("keys", request).await.unwrap().result.rows.unwrap();
        assert_eq!(result, with_keys);
        assert!(
            backend
                .paths
                .lock()
                .unwrap()
                .iter()
                .all(|(path, _)| !path.contains("docs.bfc"))
        );
    }
    manifest.segments[0].files.remove("text_keys");
    wal.publish_fenced(seq, manifest.indexer_epoch, &manifest)
        .await
        .unwrap();
    e.drop_caches().await;
    backend.paths.lock().unwrap().clear();
    let without_keys = e.query("keys", query()).await.unwrap().result.rows.unwrap();
    let slow_docs = backend
        .paths
        .lock()
        .unwrap()
        .iter()
        .filter(|(path, _)| path.contains("docs.bfc"))
        .count();
    assert_eq!(with_keys, without_keys);
    assert!(
        slow_docs > fast_docs,
        "ranged IDs need a later document-column read"
    );
    // The ordinary background pass backfills the optional file and then reaches a no-op.
    assert!(e.index_namespace("keys", false).await.unwrap());
    assert!(!e.index_namespace("keys", true).await.unwrap());
}

/// A cold `Sum` of BM25 clauses asked for IDs only reads no documents file: the cold open's
/// prefetch hint makes the same IDs-only decision as execution, so it does not warm what the
/// query then skips. A projection that names an attribute still reads it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cold_sum_ids_only_warms_and_reads_no_documents() {
    let backend = Arc::new(Counting::default());
    let storage = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let e = Engine::with_config(storage.clone(), config());
    let rows: Vec<_> = (0..4000u64)
        .map(|row| {
            let filler = format!("{:016x}", row.wrapping_mul(0x9e3779b97f4a7c15)).repeat(4);
            let text = if row % 400 == 0 {
                format!("needle {filler}")
            } else {
                filler
            };
            json!({"id":1000000000+row,"text":text,"title":format!("needle {}", row % 9)})
        })
        .collect();
    e.write(
        "sumids",
        serde_json::from_value(json!({
            "schema":{"text":{"type":"string","full_text_search":true},
                      "title":{"type":"string","full_text_search":true}},"upsert_rows":rows
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("sumids", true).await.unwrap();
    let sum = json!([
        "Sum",
        [["text", "BM25", "needle"], ["title", "BM25", "needle"]]
    ]);
    let docs_gets = |backend: &Counting| {
        backend
            .all_paths
            .lock()
            .unwrap()
            .iter()
            .filter(|(path, _)| path.contains("docs.bfc"))
            .count()
    };
    let mut answers = vec![];
    for projection in [json!(["id"]), json!(false)] {
        e.drop_caches().await;
        backend.all_paths.lock().unwrap().clear();
        let request = serde_json::from_value(
            json!({"rank_by": sum, "top_k": 10, "include_attributes": projection}),
        )
        .unwrap();
        answers.push(
            e.query("sumids", request)
                .await
                .unwrap()
                .result
                .rows
                .unwrap(),
        );
        assert_eq!(docs_gets(&backend), 0, "{projection}");
    }
    assert_eq!(answers[0], answers[1]);
    e.drop_caches().await;
    backend.all_paths.lock().unwrap().clear();
    let request = serde_json::from_value(
        json!({"rank_by": sum, "top_k": 10, "include_attributes": ["title"]}),
    )
    .unwrap();
    let named = e
        .query("sumids", request)
        .await
        .unwrap()
        .result
        .rows
        .unwrap();
    assert!(
        docs_gets(&backend) > 0,
        "an attribute projection reads documents"
    );
    assert!(named.iter().all(|row| row.get("title").is_some()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn maintenance_file_replacements_do_not_download_the_known_wal_tail() {
    let backend = Arc::new(Counting::default());
    let storage = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let engine = Engine::with_config(storage.clone(), config());
    let write = |from: usize| {
        let docs: Vec<_> = (from..from + 1000)
            .map(|id| json!({"id":id,"vector":[id as f32,1.],"pad":"x".repeat(200)}))
            .collect();
        engine.write("maintenance",serde_json::from_value(json!({"distance_metric":"euclidean_squared","schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":docs})).unwrap())
    };
    write(0).await.unwrap();
    engine.index_namespace("maintenance", true).await.unwrap();
    write(1000).await.unwrap();
    let wal = bf_wal::Wal::new(storage.clone(), "maintenance").unwrap();
    let (seq, mut m) = wal.latest_manifest().await.unwrap().unwrap();
    let file = m.segments[0].files.get_mut("docs").unwrap();
    let bytes = storage.get(&file.key).await.unwrap();
    file.key = "ns/maintenance/docs-replacement.bfc".into();
    storage.create_unique(&file.key, bytes).await.unwrap();
    wal.publish_fenced(seq, m.indexer_epoch, &m).await.unwrap();
    backend.wal_body_reads.lock().unwrap().clear();
    let result = engine
        .query(
            "maintenance",
            serde_json::from_value(json!({"rank_by":["vector","ANN",[1500.,1.]],"top_k":1}))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(result.result.rows.unwrap()[0]["id"], 1500);
    assert!(
        !backend.wal_body_reads.lock().unwrap().contains(&wal.key(2)),
        "an immutable-file replacement must retain the resident overlay"
    );
}

/// Controlled strong-read latency gate. Run with `--ignored --nocapture`; the store delays
/// each WAL HEAD by ten milliseconds, while cached tail rows need no other backend reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "controlled 10 ms HEAD latency benchmark"]
async fn strong_head_latency_benchmark() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable, config());
    writer
        .write(
            "head-latency",
            serde_json::from_value(json!({
                "upsert_rows":[{"id":1,"n":7}],
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    let reader = Engine::with_config(store(backend.clone()).await, config());
    let request: bf_types::QueryRequest = serde_json::from_value(json!({
        "rank_by":["id","asc"],"top_k":1,"include_attributes":true,
    }))
    .unwrap();
    reader.query("head-latency", request.clone()).await.unwrap();
    backend.delay.store(true, Ordering::SeqCst);
    let barrier = Arc::new(tokio::sync::Barrier::new(17));
    let runs = (0..16)
        .map(|_| {
            let (reader, request, barrier) = (reader.clone(), request.clone(), barrier.clone());
            tokio::spawn(async move {
                barrier.wait().await;
                let mut times = Vec::new();
                for _ in 0..64 {
                    let start = std::time::Instant::now();
                    let result = reader.query("head-latency", request.clone()).await.unwrap();
                    times.push(start.elapsed().as_secs_f64() * 1000.);
                    assert_eq!(result.result.rows.unwrap()[0]["n"], 7);
                }
                times
            })
        })
        .collect::<Vec<_>>();
    let start = std::time::Instant::now();
    barrier.wait().await;
    let mut times = Vec::new();
    for run in runs {
        times.extend(run.await.unwrap());
    }
    let elapsed = start.elapsed().as_secs_f64();
    times.sort_by(f64::total_cmp);
    println!(
        "{}",
        json!({"clients":16,"queries":times.len(),"head_delay_ms":10,
        "qps":times.len() as f64/elapsed,"p50":times[times.len()/2],"p90":times[times.len()*9/10]})
    );
}

/// A cold empty predicate must not load any slab row maps. Nonempty predicates use the same
/// ordered IDs and distance bits with retained streaming reads and with uncached reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_slab_streaming_preserves_results_and_empty_filters_skip_memberships() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable.clone(), config());
    let vector = |id: usize| -> Vec<f32> {
        (0..16)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    for batch in 0..2 {
        let rows: Vec<_> = (batch * 50_000..(batch + 1) * 50_000)
            .map(|id| json!({"id":id,"vector":vector(id),"tag":id % 20}))
            .collect();
        writer.write("filtered-stream", serde_json::from_value(json!({
            "schema":{"vector":{"type":"[16]f16","ann":true},"tag":{"type":"uint","filterable":true}},
            "distance_metric":"cosine_distance","upsert_rows":rows,
        })).unwrap()).await.unwrap();
        writer
            .index_namespace("filtered-stream", true)
            .await
            .unwrap();
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
    std::fs::create_dir_all(&root).unwrap();
    let scratch = tempfile::Builder::new()
        .prefix("filtered-stream-")
        .tempdir_in(root)
        .unwrap();
    writer
        .recluster(
            "filtered-stream",
            &bf_engine::ReclusterOptions {
                attribute: "vector".into(),
                cells: 4,
                cluster_rows: 128,
                max_slab_rows: 25_000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
    let (_, manifest) = bf_wal::Wal::new(writable.clone(), "filtered-stream")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    let maps: Vec<_> = manifest.ann_tiers["vector"]
        .iter()
        .flat_map(|t| &t.slabs)
        .map(|s| s.files["annrows:vector"].key.clone())
        .collect();
    assert!(maps.len() >= 4);
    let tune = EngineConfig {
        exact_fetch_rows: 0,
        ..config()
    };
    let reader = Engine::with_config(store(backend.clone()).await, tune.clone());
    backend.all_paths.lock().unwrap().clear();
    let empty = reader
        .query(
            "filtered-stream",
            serde_json::from_value(json!({
                "rank_by":["vector","ANN",vector(123)],"top_k":10,"filters":["tag","Eq",99],
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    assert!(empty.result.rows.unwrap().is_empty());
    let paths = backend.all_paths.lock().unwrap().clone();
    assert!(
        !paths
            .iter()
            .any(|(p, _)| maps.iter().any(|m| p.ends_with(m))),
        "{paths:?}"
    );
    let mut references = Vec::new();
    for filter in [
        json!(["tag", "Eq", 7]),
        json!(["tag", "Lt", 10]),
        json!(["id", "Lt", 1000]),
    ] {
        let request = json!({"rank_by":["vector","ANN",vector(123)],"top_k":10,"filters":filter,"include_attributes":["id"]});
        let mut results = Vec::new();
        for memory_bytes in [64 << 20, 0] {
            let storage = Storage::from_backend_with_cache(
                backend.clone(),
                Path::default(),
                true,
                false,
                CacheConfig {
                    memory_bytes,
                    block_size: 4096,
                    max_coalesce_blocks: 32,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            let e = Engine::with_config(storage, tune.clone());
            backend.all_paths.lock().unwrap().clear();
            let rows = e
                .query(
                    "filtered-stream",
                    serde_json::from_value(request.clone()).unwrap(),
                )
                .await
                .unwrap()
                .result
                .rows
                .unwrap();
            assert_eq!(rows.len(), 10);
            {
                let reads = backend.all_paths.lock().unwrap();
                assert!(
                    reads
                        .iter()
                        .any(|(p, _)| maps.iter().any(|k| p.ends_with(k))),
                    "nonempty filter did not open row maps: {reads:?}"
                );
            }
            if memory_bytes > 0 && filter == json!(["tag", "Lt", 10]) {
                let warm = e
                    .query(
                        "filtered-stream",
                        serde_json::from_value(request.clone()).unwrap(),
                    )
                    .await
                    .unwrap()
                    .result
                    .rows
                    .unwrap();
                assert_eq!(rows, warm);
            }
            results.push(
                rows.into_iter()
                    .map(|r| (r["id"].clone(), r["$dist"].as_f64().unwrap().to_bits()))
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(results[0], results[1], "{filter}");
        references.push((request, results.remove(0)));
    }

    // A bare older index and an older blocked fragment keep serving the same filters.
    // They have no published row maps, and the stale directory is rebuilt in memory.
    let wal = bf_wal::Wal::new(writable.clone(), "filtered-stream").unwrap();
    for blocks in [false, true] {
        let (sequence, previous) = wal.latest_manifest().await.unwrap().unwrap();
        let mut older = manifest.clone();
        older.indexer_epoch = previous.indexer_epoch;
        for slab in &mut older.ann_tiers.get_mut("vector").unwrap()[0].slabs {
            let current = slab.files.remove("annv2:vector").unwrap();
            slab.files.remove("annrows:vector");
            let bytes = writable.get(&current.key).await.unwrap();
            let legacy = bf_vector::downgrade_layout(&bytes).unwrap().unwrap();
            let metadata = bf_vector::metadata_len(&legacy).unwrap();
            let mut parts = Vec::new();
            if blocks {
                let (fragment, resident) =
                    bf_vector::Fragment::legacy_fragment(&legacy, true).unwrap();
                parts.push(("annfrag2:vector", fragment, resident));
            }
            parts.push(("ann:vector", legacy, metadata));
            for (role, bytes, metadata_len) in parts {
                let key = format!("ns/filtered-stream/legacy/{blocks}/{}/{role}", slab.id);
                let file = bf_wal::SegmentFile {
                    key: key.clone(),
                    size: bytes.len() as u64,
                    metadata_len,
                    stats_index: None,
                    text_header: None,
                };
                writable.create_unique(&key, bytes).await.unwrap();
                slab.files.insert(role.into(), file);
            }
        }
        wal.publish_fenced(sequence, previous.indexer_epoch, &older)
            .await
            .unwrap();
        let legacy = Engine::with_config(store(backend.clone()).await, tune.clone());
        for (request, expected) in &references {
            legacy.drop_caches().await;
            let rows = legacy
                .query(
                    "filtered-stream",
                    serde_json::from_value(request.clone()).unwrap(),
                )
                .await
                .unwrap()
                .result
                .rows
                .unwrap();
            let actual: Vec<_> = rows
                .into_iter()
                .map(|r| (r["id"].clone(), r["$dist"].as_f64().unwrap().to_bits()))
                .collect();
            assert_eq!(&actual, expected, "legacy blocks={blocks}: {request}");
        }
    }
}

/// A hybrid query on a namespace whose slab tier covers every segment (so it has no segment ANN
/// directory) starts its vector half as soon as the directory is read, while the text half keeps
/// warming behind it. Before Round CF2 only a namespace with a segment directory split the halves,
/// so a tiered one held its vector leg's first read behind the slowest text read (about 230 ms on
/// NQ 2.68M): here, text reads take 600 ms, and the first slab read must begin before the first
/// of them ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hybrid_vector_half_does_not_wait_for_text_warming_on_a_tiered_namespace() {
    let backend = Arc::new(Counting::default());
    let writable = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = Engine::with_config(writable.clone(), config());
    let vector = |id: usize| -> Vec<f32> {
        (0..16)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    for batch in 0..2 {
        let rows: Vec<_> = (batch * 10_000..(batch + 1) * 10_000)
            .map(|id| json!({"id":id,"vector":vector(id),"text":format!("term{} common words", id % 64)}))
            .collect();
        writer
            .write(
                "hybrid-tier",
                serde_json::from_value(json!({
                    "schema":{"vector":{"type":"[16]f16","ann":true},
                              "text":{"type":"string","full_text_search":true}},
                    "distance_metric":"cosine_distance","upsert_rows":rows,
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        writer.index_namespace("hybrid-tier", true).await.unwrap();
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
    std::fs::create_dir_all(&root).unwrap();
    let scratch = tempfile::Builder::new()
        .prefix("hybrid-tier-")
        .tempdir_in(root)
        .unwrap();
    writer
        .recluster(
            "hybrid-tier",
            &bf_engine::ReclusterOptions {
                attribute: "vector".into(),
                cells: 4,
                cluster_rows: 128,
                max_slab_rows: 10_000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
    // Compaction merges the covered segments through lineage and drops their segment directory.
    let merger = Engine::with_config(
        writable.clone(),
        EngineConfig {
            compaction_segments: 2,
            max_segment_rows: 30_000,
            ..config()
        },
    );
    assert!(merger.index_namespace("hybrid-tier", true).await.unwrap());
    let (_, manifest) = bf_wal::Wal::new(writable.clone(), "hybrid-tier")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    assert!(
        manifest.ann_dirs.is_empty() && !manifest.ann_tiers["vector"].is_empty(),
        "the fixture must be tier-only"
    );
    let request: bf_types::QueryRequest = serde_json::from_value(json!({
        "queries": [
            {"rank_by":["text","BM25","term5 common"],"limit":50,"include_attributes":["id"]},
            {"rank_by":["vector","ANN",vector(123)],"limit":50,"include_attributes":["id"]},
        ],
        "rerank_by": ["RRF", {"rank_constant": 60}], "limit": 10,
    }))
    .unwrap();
    // The answer does not depend on the order the halves read in.
    let reference = Engine::with_config(store(backend.clone()).await, config())
        .query("hybrid-tier", request.clone())
        .await
        .unwrap();
    let engine = Engine::with_config(store(backend.clone()).await, config());
    backend.text_delay_ms.store(600, Ordering::SeqCst);
    *backend.first_slab_read.lock().unwrap() = None;
    *backend.first_text_done.lock().unwrap() = None;
    let answer = tokio::time::timeout(
        Duration::from_secs(120),
        engine.query("hybrid-tier", request),
    )
    .await
    .expect("hybrid query timed out")
    .unwrap();
    assert_eq!(
        serde_json::to_string(&reference.result).unwrap(),
        serde_json::to_string(&answer.result).unwrap()
    );
    let slab = backend
        .first_slab_read
        .lock()
        .unwrap()
        .expect("the tier answers the vector half from slab reads");
    let text = backend
        .first_text_done
        .lock()
        .unwrap()
        .expect("the text half reads its index");
    assert!(
        slab < text,
        "the vector half's first slab read must not wait for the text reads to finish"
    );
}
