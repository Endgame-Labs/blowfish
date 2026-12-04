//! Pipelined WAL commits: payloads upload concurrently, slots commit in order, and no writer is
//! acknowledged before its own slot exists.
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
    collections::BTreeSet,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

/// An in-memory store where payload uploads finish in reverse order of their start, and a chosen
/// slot's commit can be made to fail once.
#[derive(Debug, Default)]
struct Slow {
    inner: Arc<object_store::memory::InMemory>,
    uploads: AtomicUsize,
    payload_reads: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    fail_slot: AtomicU64,
    lose_slot_response: AtomicU64,
    fail_identity_read: AtomicU64,
    payload_delay: Option<Duration>,
    late: Option<Arc<LateUpload>>,
    commit_gate: Option<Arc<CommitGate>>,
    overlap: Option<Arc<UploadOverlap>>,
}

#[derive(Debug, Default)]
struct CommitGate {
    entered: tokio::sync::Notify,
    finish: tokio::sync::Notify,
    attempts: AtomicUsize,
    land_before_release: bool,
}

#[derive(Debug, Default)]
struct UploadOverlap {
    first_started: tokio::sync::Notify,
    second_started: tokio::sync::Notify,
    release_first: tokio::sync::Notify,
}

/// A remote PUT can outlive its canceled client future. On cancellation, force it to land
/// after the first DELETE, reproducing the orphan without relying on scheduler timing.
#[derive(Debug, Default)]
struct LateUpload {
    first_uploads: AtomicUsize,
    first_upload_entered: tokio::sync::Notify,
    finish_first_upload: tokio::sync::Notify,
    upload_entered: tokio::sync::Notify,
    finish_upload: tokio::sync::Notify,
    deleted: tokio::sync::Notify,
    cleanup_done: tokio::sync::Notify,
    landed: tokio::sync::Notify,
}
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
        let name = path.as_ref();
        if name.contains("/wal-data/") {
            if name.contains("/00000000000000000002-")
                && let Some(late) = &self.late
                && late.first_uploads.fetch_add(1, Ordering::SeqCst) == 0
            {
                late.first_upload_entered.notify_one();
                late.finish_first_upload.notified().await;
            }
            if name.contains("/00000000000000000003-")
                && let Some(late) = &self.late
            {
                let (finish, canceled) = tokio::sync::oneshot::channel();
                let (inner, path, remote_late) = (self.inner.clone(), path.clone(), late.clone());
                let remote = tokio::spawn(async move {
                    if canceled.await.is_err() {
                        // A canceled request is still being processed by the remote store.
                        remote_late.deleted.notified().await;
                    }
                    let result = inner.put_opts(&path, payload, opts).await;
                    remote_late.landed.notify_one();
                    result
                });
                late.upload_entered.notify_one();
                late.finish_upload.notified().await;
                let _ = finish.send(());
                return remote.await.unwrap();
            }
            let n = self.uploads.fetch_add(1, Ordering::SeqCst);
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            if let Some(overlap) = &self.overlap {
                if n == 0 {
                    overlap.first_started.notify_one();
                    overlap.release_first.notified().await;
                } else if n == 1 {
                    overlap.second_started.notify_one();
                }
            }
            let delay = self
                .payload_delay
                .unwrap_or(Duration::from_millis(5 + 12 * (7 - (n % 8)) as u64));
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
        } else if name.contains("/wal/") {
            if name.ends_with("/00000000000000000002.wal")
                && let Some(gate) = &self.commit_gate
                && gate.attempts.fetch_add(1, Ordering::SeqCst) == 0
            {
                if gate.land_before_release {
                    let result = self.inner.put_opts(path, payload, opts).await;
                    gate.entered.notify_one();
                    gate.finish.notified().await;
                    return result;
                }
                gate.entered.notify_one();
                gate.finish.notified().await;
            }
            let seq: u64 = name
                .rsplit('/')
                .next()
                .and_then(|n| n.strip_suffix(".wal"))
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
            if seq != 0
                && self
                    .fail_slot
                    .compare_exchange(seq, 0, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            {
                return Err(object_store::Error::Generic {
                    store: "slow",
                    source: "injected slot failure".into(),
                });
            }
        }
        let result = self.inner.put_opts(path, payload, opts).await;
        let lose = self.lose_slot_response.load(Ordering::SeqCst);
        if result.is_ok() && lose != 0 && name.ends_with(&format!("/wal/{lose:020}.wal")) {
            self.lose_slot_response.store(0, Ordering::SeqCst);
            self.fail_identity_read.store(lose, Ordering::SeqCst);
            return Err(object_store::Error::Generic {
                store: "slow",
                source: "injected timeout after durable slot PUT".into(),
            });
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
        let fail = self.fail_identity_read.load(Ordering::SeqCst);
        if fail != 0
            && path.as_ref().ends_with(&format!("/wal/{fail:020}.wal"))
            && matches!(&opts.range, Some(object_store::GetRange::Bounded(range)) if *range == (0..24))
        {
            self.fail_identity_read.store(0, Ordering::SeqCst);
            return Err(object_store::Error::Generic {
                store: "slow",
                source: "injected identity reread failure".into(),
            });
        }
        if !opts.head && path.as_ref().contains("/wal-data/") {
            self.payload_reads.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.get_opts(path, opts).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        let late = self.late.clone();
        self.inner
            .delete_stream(paths)
            .map(move |result| {
                if let (Some(late), Ok(path)) = (&late, &result)
                    && path.as_ref().contains("/wal-data/00000000000000000003-")
                {
                    late.deleted.notify_one();
                    late.cleanup_done.notify_one();
                }
                result
            })
            .boxed()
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

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
async fn engine(backend: &Arc<Slow>) -> (Engine, Storage) {
    let store = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    (Engine::with_config(store.clone(), config()), store)
}
fn row(id: u64, extra: serde_json::Value) -> serde_json::Value {
    let mut row = json!({"id": id, "pad": "x".repeat(70_000)});
    row.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    row
}
/// A deterministic high-entropy string whose compressed size exceeds the inline cap.
fn external_pad() -> &'static str {
    static PAD: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        (0..bf_wal::INLINE_PAYLOAD_BYTES * 3 / 2)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ALPHABET[state as usize % ALPHABET.len()] as char
            })
            .collect()
    });
    &PAD
}
fn external_row(id: u64) -> serde_json::Value {
    json!({"id": id, "pad": external_pad()})
}
async fn ids(engine: &Engine, ns: &str) -> BTreeSet<u64> {
    let response = engine
        .query(
            ns,
            serde_json::from_value(json!({"rank_by":["id","asc"],"top_k":1000})).unwrap(),
        )
        .await
        .unwrap();
    response
        .result
        .rows
        .unwrap()
        .iter()
        .map(|r| r.get("id").and_then(|v| v.as_u64()).unwrap())
        .collect()
}
async fn payload_objects(store: &Storage, ns: &str) -> usize {
    store
        .list(&format!("ns/{ns}/wal-data/"))
        .await
        .unwrap()
        .len()
}
async fn slots(store: &Storage, ns: &str) -> usize {
    store.list(&format!("ns/{ns}/wal/")).await.unwrap().len()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_groups_upload_together_and_commit_in_order() {
    let overlap = Arc::new(UploadOverlap::default());
    let backend = Arc::new(Slow {
        overlap: Some(overlap.clone()),
        payload_delay: Some(Duration::ZERO),
        ..Default::default()
    });
    let (engine, store) = engine(&backend).await;
    engine
        .write(
            "ordered",
            serde_json::from_value(json!({
                "schema": {"pad": {"type": "string", "filterable": false}},
                "upsert_rows": [{"id": 0, "pad": "seed"}],
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    let start = |id| {
        let engine = engine.clone();
        tokio::spawn(async move {
            engine
                .write(
                    "ordered",
                    serde_json::from_value(json!({
                        "schema": {"pad": {"type": "string", "filterable": false}},
                        "upsert_rows": [external_row(id)],
                    }))
                    .unwrap(),
                )
                .await
        })
    };
    let first = start(1);
    tokio::time::timeout(Duration::from_secs(15), overlap.first_started.notified())
        .await
        .expect("the first group started its payload PUT");
    let second = start(2);
    tokio::time::timeout(Duration::from_secs(15), overlap.second_started.notified())
        .await
        .expect("the second group started while the first payload PUT was held");
    let visible = tokio::time::timeout(Duration::from_secs(15), ids(&engine, "ordered"))
        .await
        .expect("a strong snapshot finished while the first large payload PUT was held");
    assert_eq!(visible, BTreeSet::from([0]));
    overlap.release_first.notify_one();
    first.await.unwrap().unwrap();
    second.await.unwrap().unwrap();
    assert!(
        backend.max_in_flight.load(Ordering::SeqCst) > 1,
        "payload uploads overlapped"
    );
    // A fresh node replays the log: every acknowledged write is there, with contiguous slots.
    let (fresh, _) = engine_fresh(&backend).await;
    assert_eq!(ids(&fresh, "ordered").await, BTreeSet::from([0, 1, 2]));
    let n = slots(&store, "ordered").await;
    assert_eq!(payload_objects(&store, "ordered").await, n - 1);
}
async fn engine_fresh(backend: &Arc<Slow>) -> (Engine, Storage) {
    engine(backend).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn abandoned_upload_finishes_before_its_payload_is_deleted() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let late = Arc::new(LateUpload::default());
        let backend = Arc::new(Slow {
            late: Some(late.clone()),
            ..Default::default()
        });
        let (engine, store) = engine(&backend).await;
        async fn write(
            engine: Engine,
            id: u64,
        ) -> Result<bf_types::WriteResponse, bf_types::ApiError> {
            engine
                .write(
                    "late",
                    serde_json::from_value(json!({
                        "schema":{"pad":{"type":"string","filterable":false}},
                        "upsert_rows":[external_row(id)]
                    }))
                    .unwrap(),
                )
                .await
        }
        write(engine.clone(), 1).await.unwrap();
        backend.fail_slot.store(2, Ordering::SeqCst);
        let first = tokio::spawn(write(engine.clone(), 2));
        late.first_upload_entered.notified().await;
        let later = tokio::spawn(write(engine.clone(), 3));
        late.upload_entered.notified().await;
        late.finish_first_upload.notify_one();
        assert!(first.await.unwrap().is_err());
        assert!(later.await.unwrap().is_err());
        late.finish_upload.notify_one();
        late.landed.notified().await;
        late.cleanup_done.notified().await;
        assert_eq!(ids(&engine, "late").await, BTreeSet::from([1]));
        assert_eq!(
            payload_objects(&store, "late").await,
            2,
            "the abandoned remote PUT was deleted after landing"
        );
        assert_eq!(
            ids(&engine_fresh(&backend).await.0, "late").await,
            BTreeSet::from([1])
        );
        write(engine, 4).await.unwrap();
        let wal = bf_wal::Wal::new(store.clone(), "late").unwrap();
        assert_eq!(
            wal.collect_orphan_payloads(chrono::Utc::now())
                .await
                .unwrap(),
            1
        );
        assert_eq!(payload_objects(&store, "late").await, 2);
    })
    .await
    .expect("the gated upload and cleanup completed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn conditional_writes_see_groups_that_are_still_in_flight() {
    let backend = Arc::new(Slow::default());
    let (engine, _) = engine(&backend).await;
    engine
        .write(
            "cond",
            serde_json::from_value(json!({"schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[row(1, json!({"v": -1}))]})).unwrap(),
        )
        .await
        .unwrap();
    // Each write replaces the row only when its version is higher than the stored one. Whatever
    // the interleaving, the highest version must win, which needs every write to be evaluated
    // against the effect of the groups ahead of it, committed or not.
    let tasks: Vec<_> = (0..20i64)
        .map(|v| {
            let engine = engine.clone();
            tokio::spawn(async move {
                engine
                    .write(
                        "cond",
                        serde_json::from_value(json!({
                            "schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[row(1, json!({"v": v}))],
                            "upsert_condition":["v","Lt",{"$ref_new":"v"}]
                        }))
                        .unwrap(),
                    )
                    .await
            })
        })
        .collect();
    for t in tasks {
        t.await.unwrap().unwrap();
    }
    for node in [engine.clone(), engine_fresh(&backend).await.0] {
        let rows = node
            .query(
                "cond",
                serde_json::from_value(
                    json!({"rank_by":["id","asc"],"top_k":1,"include_attributes":["v"]}),
                )
                .unwrap(),
            )
            .await
            .unwrap()
            .result
            .rows
            .unwrap();
        assert_eq!(rows[0].get("v").and_then(|v| v.as_i64()), Some(19));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_slot_fails_later_groups_and_its_unreferenced_payload_is_swept() {
    let backend = Arc::new(Slow::default());
    let (engine, store) = engine(&backend).await;
    engine
        .write(
            "crash",
            serde_json::from_value(json!({"schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[external_row(1000)]})).unwrap(),
        )
        .await
        .unwrap();
    // The commit of the first slot of the burst fails once, while later groups are in flight.
    backend.fail_slot.store(2, Ordering::SeqCst);
    let mut tasks = vec![];
    for i in 0..6u64 {
        tokio::time::sleep(Duration::from_millis(10)).await;
        tasks.push({
            let engine = engine.clone();
            tokio::spawn(async move {
                let r = engine
                    .write(
                        "crash",
                        serde_json::from_value(json!({"schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[external_row(i)]})).unwrap(),
                    )
                    .await;
                (i, r.is_ok())
            })
        });
    }
    let mut acked = BTreeSet::from([1000u64]);
    let mut failed = 0;
    for t in tasks {
        let (i, ok) = t.await.unwrap();
        if ok {
            acked.insert(i);
        } else {
            failed += 1;
        }
    }
    assert!(failed >= 1, "the injected failure reached a writer");
    let (fresh, _) = engine_fresh(&backend).await;
    assert_eq!(
        ids(&fresh, "crash").await,
        acked,
        "exactly the acknowledged writes are visible"
    );
    assert_eq!(ids(&engine, "crash").await, acked, "the live node resynced");
    // The node keeps working afterwards.
    engine
        .write(
            "crash",
            serde_json::from_value(json!({"schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[external_row(2000)]})).unwrap(),
        )
        .await
        .unwrap();
    // In-flight groups that never attempted their slots clean up in the background. Wait
    // until only the failed attempt remains before sweeping, so GC need not fence later slots.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let (payloads, slots) = (
            payload_objects(&store, "crash").await,
            slots(&store, "crash").await,
        );
        if payloads == slots + 1 || tokio::time::Instant::now() >= deadline {
            assert_eq!(
                payloads,
                slots + 1,
                "only the failed slot attempt is left for the orphan sweep"
            );
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let wal = bf_wal::Wal::new(store.clone(), "crash").unwrap();
    assert_eq!(
        wal.collect_orphan_payloads(chrono::Utc::now())
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        payload_objects(&store, "crash").await,
        slots(&store, "crash").await
    );
}

#[tokio::test]
async fn an_ambiguous_slot_put_preserves_the_durable_payload() {
    let backend = Arc::new(Slow {
        payload_delay: Some(Duration::ZERO),
        ..Default::default()
    });
    let (writer, store) = engine(&backend).await;
    let ns = "ambiguous";
    writer
        .write(
            ns,
            serde_json::from_value(json!({
                "schema":{"pad":{"type":"string","filterable":false}},
                "upsert_rows":[{"id":1,"pad":"seed"}]
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    backend.lose_slot_response.store(2, Ordering::SeqCst);
    let result = writer
        .write(
            ns,
            serde_json::from_value(json!({"upsert_rows":[external_row(2)]})).unwrap(),
        )
        .await;
    assert!(result.is_err());
    assert_eq!(backend.fail_identity_read.load(Ordering::SeqCst), 0);
    assert_eq!(slots(&store, ns).await, 2);
    assert_eq!(payload_objects(&store, ns).await, 1);

    let wal = bf_wal::Wal::new(store, ns).unwrap();
    assert_eq!(
        wal.collect_orphan_payloads(chrono::Utc::now())
            .await
            .unwrap(),
        0
    );
    let (reader, _) = engine_fresh(&backend).await;
    assert_eq!(ids(&reader, ns).await, BTreeSet::from([1, 2]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_writers_racing_lose_nothing() {
    let backend = Arc::new(Slow::default());
    let (a, _) = engine(&backend).await;
    let (b, _) = engine(&backend).await;
    a.write(
        "race2",
        serde_json::from_value(json!({"schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[row(9999, json!({}))]})).unwrap(),
    )
    .await
    .unwrap();
    let mut tasks = vec![];
    for i in 0..16u64 {
        for (side, node) in [(0u64, a.clone()), (1, b.clone())] {
            tasks.push(tokio::spawn(async move {
                node.write(
                    "race2",
                    serde_json::from_value(json!({"schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[row(side * 100 + i, json!({}))]}))
                        .unwrap(),
                )
                .await
            }));
        }
    }
    let mut acked = BTreeSet::from([9999u64]);
    for (n, t) in tasks.into_iter().enumerate() {
        let i = (n / 2) as u64;
        let side = (n % 2) as u64;
        if t.await.unwrap().is_ok() {
            acked.insert(side * 100 + i);
        }
    }
    let (fresh, _) = engine_fresh(&backend).await;
    assert_eq!(ids(&fresh, "race2").await, acked);
    assert!(acked.len() > 20, "most writes succeed: {}", acked.len());
}

#[tokio::test]
async fn a_losing_inline_writer_retries_the_next_slot() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let gate = Arc::new(CommitGate::default());
        let backend = Arc::new(Slow {
            commit_gate: Some(gate.clone()),
            ..Default::default()
        });
        let (a, store) = engine(&backend).await;
        let (b, _) = engine(&backend).await;
        let request = |id| {
            serde_json::from_value(json!({
                "schema": {"pad": {"type": "string", "filterable": false}},
                "upsert_rows": [row(id, json!({}))],
            }))
            .unwrap()
        };
        a.write("inline-race", request(1)).await.unwrap();
        assert_eq!(ids(&b, "inline-race").await, BTreeSet::from([1]));
        let first = tokio::spawn(async move { a.write("inline-race", request(2)).await });
        gate.entered.notified().await;
        b.write("inline-race", request(3)).await.unwrap();
        gate.finish.notify_one();
        first.await.unwrap().unwrap();

        let (fresh, _) = engine_fresh(&backend).await;
        assert_eq!(ids(&fresh, "inline-race").await, BTreeSet::from([1, 2, 3]));
        assert_eq!(slots(&store, "inline-race").await, 3);
        assert_eq!(payload_objects(&store, "inline-race").await, 0);
        let wal = bf_wal::Wal::new(store, "inline-race").unwrap();
        assert_eq!(
            wal.read(2).await.unwrap().unwrap().batches[0].upserts[0]["id"],
            3
        );
        assert_eq!(
            wal.read(3).await.unwrap().unwrap().batches[0].upserts[0]["id"],
            2
        );
    })
    .await
    .expect("both racing writers reached their slot");
}

#[tokio::test]
async fn strong_snapshot_replays_the_local_write_while_its_slot_put_awaits_ack() {
    tokio::time::timeout(Duration::from_secs(15), async {
        for (pad, external_objects) in [("next", 0), (external_pad(), 1)] {
            let gate = Arc::new(CommitGate {
                land_before_release: true,
                ..Default::default()
            });
            let backend = Arc::new(Slow {
                commit_gate: Some(gate.clone()),
                payload_delay: Some(Duration::ZERO),
                ..Default::default()
            });
            let (engine, store) = engine(&backend).await;
            engine
                .write(
                    "read-during-commit",
                    serde_json::from_value(json!({
                        "schema": {"pad": {"type": "string", "filterable": false}},
                        "upsert_rows": [{"id": 1, "pad": "first"}],
                    }))
                    .unwrap(),
                )
                .await
                .unwrap();
            let writer = tokio::spawn({
                let engine = engine.clone();
                async move {
                    let request =
                        serde_json::from_value(json!({"upsert_rows": [{"id": 2, "pad": pad}]}))
                            .unwrap();
                    engine.write("read-during-commit", request).await
                }
            });
            gate.entered.notified().await;
            assert_eq!(
                payload_objects(&store, "read-during-commit").await,
                external_objects
            );
            assert!(
                !writer.is_finished(),
                "the conditional PUT is still waiting"
            );
            assert_eq!(
                ids(&engine, "read-during-commit").await,
                BTreeSet::from([1, 2])
            );
            assert_eq!(
                backend.payload_reads.load(Ordering::SeqCst),
                0,
                "the reader reused our staged entry"
            );
            gate.finish.notify_one();
            writer.await.unwrap().unwrap();
            assert_eq!(slots(&store, "read-during-commit").await, 2);
            assert_eq!(
                ids(&engine, "read-during-commit").await,
                BTreeSet::from([1, 2])
            );
        }
    })
    .await
    .expect("the strong snapshot finished before the slot PUT was released");
}

#[tokio::test]
async fn cached_write_settings_follow_remote_metadata_and_namespace_recreation() {
    let backend = Arc::new(Slow::default());
    let (a, _) = engine(&backend).await;
    let (b, _) = engine(&backend).await;
    let ns = "read-only";
    let request = |id| serde_json::from_value(json!({"upsert_rows": [{"id": id}]})).unwrap();
    b.write(ns, request(1)).await.unwrap();
    b.write(ns, request(2)).await.unwrap();
    a.patch_metadata(ns, json!({"read_only": true}))
        .await
        .unwrap();
    let error = b.write(ns, request(3)).await.unwrap_err();
    assert_eq!(error.status, 400);
    assert!(error.message.contains("read-only"));

    a.delete_namespace(ns).await.unwrap();
    a.write(ns, request(4)).await.unwrap();
    b.write(ns, request(5)).await.unwrap();
    a.patch_metadata(ns, json!({"read_only": true}))
        .await
        .unwrap();
    assert_eq!(b.write(ns, request(6)).await.unwrap_err().status, 400);
    a.patch_metadata(ns, json!({"read_only": false}))
        .await
        .unwrap();
    b.write(ns, request(7)).await.unwrap();
    assert_eq!(ids(&a, ns).await, BTreeSet::from([4, 5, 7]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_uncommitted_staged_payload_is_reclaimed_once_its_slot_is_checkpointed() {
    let backend = Arc::new(Slow::default());
    let (engine, store) = engine(&backend).await;
    engine
        .write(
            "orphan",
            serde_json::from_value(json!({"schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[external_row(1)]})).unwrap(),
        )
        .await
        .unwrap();
    // A crashed pipeline leaves a payload staged for slot 2, which another write then takes.
    let wal = bf_wal::Wal::new(store.clone(), "orphan").unwrap();
    let lost = bf_wal::WalEntry::new(wal_batch());
    wal.stage(2, &lost).await.unwrap();
    assert_eq!(payload_objects(&store, "orphan").await, 2);
    assert!(wal.read(2).await.unwrap().is_none());
    let (restarted, _) = engine_fresh(&backend).await;
    assert_eq!(ids(&restarted, "orphan").await, BTreeSet::from([1]));
    engine
        .write(
            "orphan",
            serde_json::from_value(json!({"schema":{"pad":{"type":"string","filterable":false}},"upsert_rows":[external_row(2)]})).unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        payload_objects(&store, "orphan").await,
        3,
        "two live payloads and one orphan"
    );
    wal.prune_payloads(2).await.unwrap();
    assert_eq!(payload_objects(&store, "orphan").await, 0);
}
fn wal_batch() -> Vec<bf_wal::WriteBatch> {
    use bf_types::*;
    vec![bf_wal::WriteBatch {
        upserts: vec![serde_json::from_value(external_row(5)).unwrap()],
        deletes: vec![],
        schema: serde_json::from_value(json!({
            "id":{"type":"uint"}, "pad":{"type":"string","filterable":false}
        }))
        .unwrap(),
        distance_metric: DistanceMetric::default(),
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
    }]
}

#[tokio::test]
async fn restart_gc_reclaims_expired_orphans_without_checkpointing_live_payloads() {
    let backend = Arc::new(Slow::default());
    let (engine, store) = engine(&backend).await;
    let wal = bf_wal::Wal::new(store.clone(), "restart").unwrap();
    engine
        .write(
            "restart",
            serde_json::from_value(json!({
                "schema":{"pad":{"type":"string","filterable":false}},
                "upsert_rows":[external_row(5)]
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    let committed = wal.read(1).await.unwrap().unwrap();
    // One abandoned attempt lost an occupied slot; another was staged ahead of an empty slot.
    let lost = bf_wal::WalEntry::new(wal_batch());
    wal.stage(1, &lost).await.unwrap();
    let paused = bf_wal::WalEntry::new(wal_batch());
    let staged = wal.stage(3, &paused).await.unwrap();
    assert_eq!(payload_objects(&store, "restart").await, 3);
    assert_eq!(
        engine.collect_garbage("restart").await.unwrap(),
        0,
        "fresh payloads remain protected by retention"
    );
    drop(engine);
    // No index manifest exists, and slot 2 has no payload (an inline flight may have crashed).
    let restarted = Engine::with_config(
        store.clone(),
        EngineConfig {
            retention: Duration::ZERO,
            ..config()
        },
    );
    assert_eq!(restarted.collect_garbage("restart").await.unwrap(), 2);
    assert_eq!(payload_objects(&store, "restart").await, 1);
    assert_eq!(
        wal.read(1).await.unwrap().unwrap().write_id,
        committed.write_id
    );
    assert_eq!(
        slots(&store, "restart").await,
        3,
        "GC filled the gap with empty fences"
    );
    assert_eq!(
        wal.commit(3, &paused, &staged).await.unwrap(),
        bf_storage::CreateResult::Conflict,
        "a paused writer cannot publish a payload that GC removed"
    );
    assert_eq!(restarted.collect_garbage("restart").await.unwrap(), 0);
    assert_eq!(ids(&restarted, "restart").await, BTreeSet::from([5]));
    assert_eq!(
        ids(&engine_fresh(&backend).await.0, "restart").await,
        BTreeSet::from([5])
    );
    // Recovery also removes losing payloads above an existing checkpoint, without reclaiming
    // the winning, still-unindexed write in that same slot.
    restarted.index_namespace("restart", true).await.unwrap();
    wal.stage(4, &bf_wal::WalEntry::new(wal_batch()))
        .await
        .unwrap();
    restarted
        .write(
            "restart",
            serde_json::from_value(json!({
                "schema":{"pad":{"type":"string","filterable":false}},
                "upsert_rows":[external_row(6)]
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    assert!(restarted.collect_garbage("restart").await.unwrap() >= 1);
    assert_eq!(payload_objects(&store, "restart").await, 1);
    assert_eq!(
        ids(&engine_fresh(&backend).await.0, "restart").await,
        BTreeSet::from([5, 6])
    );
}

#[tokio::test]
async fn gc_preserves_a_payload_when_its_writer_wins_the_slot_fence() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let gate = Arc::new(CommitGate::default());
        let backend = Arc::new(Slow {
            commit_gate: Some(gate.clone()),
            ..Default::default()
        });
        let (_, store) = engine(&backend).await;
        let wal = bf_wal::Wal::new(store.clone(), "gc-race").unwrap();
        wal.append(1, &bf_wal::WalEntry::new(vec![])).await.unwrap();
        let entry = bf_wal::WalEntry::new(wal_batch());
        let staged = wal.stage(2, &entry).await.unwrap();
        let collecting = tokio::spawn({
            let wal = wal.clone();
            async move { wal.collect_orphan_payloads(chrono::Utc::now()).await }
        });
        gate.entered.notified().await;
        assert_eq!(
            wal.commit(2, &entry, &staged).await.unwrap(),
            bf_storage::CreateResult::Created
        );
        gate.finish.notify_one();
        assert_eq!(collecting.await.unwrap().unwrap(), 0);
        assert_eq!(payload_objects(&store, "gc-race").await, 1);
        assert_eq!(wal.read(2).await.unwrap().unwrap().write_id, entry.write_id);
        assert_eq!(
            ids(&engine_fresh(&backend).await.0, "gc-race").await,
            BTreeSet::from([5])
        );
    })
    .await
    .expect("the writer and GC completed their slot race");
}

/// Byte boundaries put ordinary writes in the backlog; those writes must not bypass the
/// configured flight depth. Each request fits the byte budget, and two requests exceed it.
#[tokio::test]
async fn byte_bounded_backlog_obeys_pipeline_depth_and_replays_exactly() {
    let backend = Arc::new(Slow {
        payload_delay: Some(Duration::from_secs(1)),
        ..Default::default()
    });
    let store = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let tuning = EngineConfig {
        wal_pipeline: 1,
        ..config()
    };
    let engine = Engine::with_config(store.clone(), tuning.clone());
    engine
        .write(
            "bounded",
            serde_json::from_value(json!({
                "schema": {"pad": {"type": "string", "filterable": false}},
                "upsert_rows": [{"id": 0, "pad": ""}]
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    // Even with the smaller external row fixture, each request needs over half the
    // 32 MiB grouping allowance and its compressible padding keeps the test cheap.
    let pad = "x".repeat(34_000);
    // Build every body before releasing the concurrent writers.
    let mut requests: Vec<bf_types::WriteRequest> = Vec::with_capacity(4);
    for group in 0..4u64 {
        let rows: Vec<_> = (0..512u64)
            .map(|row| {
                let id = 1 + group * 512 + row;
                if row == 0 {
                    external_row(id)
                } else {
                    json!({"id": id, "pad": pad})
                }
            })
            .collect();
        requests.push(serde_json::from_value(json!({"upsert_rows": rows})).unwrap());
    }
    let ready = Arc::new(tokio::sync::Barrier::new(5));
    let mut tasks = vec![];
    for request in requests {
        let (engine, ready) = (engine.clone(), ready.clone());
        tasks.push(tokio::spawn(async move {
            ready.wait().await;
            engine.write("bounded", request).await.unwrap()
        }));
    }
    ready.wait().await;
    for task in tasks {
        assert_eq!(task.await.unwrap().rows_upserted, Some(512));
    }
    assert_eq!(backend.max_in_flight.load(Ordering::SeqCst), 1);
    let entries = bf_wal::Wal::new(store.clone(), "bounded")
        .unwrap()
        .tail(0)
        .await
        .unwrap();
    assert_eq!(entries.len(), 5);
    assert!(entries.iter().all(|(_, entry)| entry.batches.len() == 1));
    let mut replayed = BTreeSet::new();
    for (_, entry) in entries {
        for batch in entry.batches {
            for doc in batch.upserts {
                let id = doc["id"].as_u64().unwrap();
                assert!(replayed.insert(id));
                let expected = match id {
                    0 => "",
                    _ if (id - 1) % 512 == 0 => external_pad(),
                    _ => &pad,
                };
                assert_eq!(doc["pad"].as_str(), Some(expected));
            }
        }
    }
    assert_eq!(replayed, (0..2049).collect());
    let fresh = Engine::with_config(store, tuning);
    let count = fresh
        .query(
            "bounded",
            serde_json::from_value(json!({
                "aggregate_by": {"count": ["Count"]}
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(count.result.aggregations.unwrap()["count"], 2049);
}

/// Rows are expanded and normalized before they queue, many writers at once. Each writer's own
/// writes still apply in the order it made them (every write is acknowledged before the next
/// starts), a write that adds an attribute while others are in flight invalidates their
/// normalization without losing anything, and a fresh node replaying the log sees exactly what
/// the live node serves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prenormalized_writers_stay_ordered_and_a_schema_change_loses_nothing() {
    let backend = Arc::new(Slow::default());
    let (engine, _store) = engine(&backend).await;
    engine
        .write(
            "pre",
            serde_json::from_value(json!({
                "schema": {"n": {"type": "int"}, "pad": {"type": "string", "filterable": false}},
                "upsert_rows": [{"id": 1000, "n": 0, "pad": "seed"}],
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    let mut tasks = vec![];
    for writer in 0..16u64 {
        let engine = engine.clone();
        tasks.push(tokio::spawn(async move {
            for round in 1..=6i64 {
                // Alternate row and columnar bodies, an upsert and a patch of the same row.
                let body = if round % 2 == 1 {
                    json!({"upsert_columns": {"id": [writer], "n": [round], "pad": ["x".repeat(70_000)]}})
                } else {
                    json!({"patch_rows": [{"id": writer, "n": round}]})
                };
                engine
                    .write("pre", serde_json::from_value(body).unwrap())
                    .await
                    .unwrap();
            }
        }));
    }
    // Meanwhile a writer introduces a new attribute: writes normalized against the old schema
    // must be redone, not dropped.
    let schema_writer = {
        let engine = engine.clone();
        tokio::spawn(async move {
            for round in 0..4i64 {
                engine
                    .write(
                        "pre",
                        serde_json::from_value(json!({"upsert_rows": [{"id": 2000 + round, "n": round, format!("added{round}"): "v"}]}))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
            }
        })
    };
    for t in tasks {
        t.await.unwrap();
    }
    schema_writer.await.unwrap();
    let read = |engine: Engine| async move {
        let response = engine
            .query(
                "pre",
                serde_json::from_value(
                    json!({"rank_by":["id","asc"],"top_k":1000,"include_attributes":["n"]}),
                )
                .unwrap(),
            )
            .await
            .unwrap();
        response
            .result
            .rows
            .unwrap()
            .iter()
            .map(|r| (r["id"].as_u64().unwrap(), r["n"].as_i64().unwrap()))
            .collect::<Vec<_>>()
    };
    let live = read(engine.clone()).await;
    let mut expected: Vec<(u64, i64)> = (0..16).map(|w| (w, 6)).collect();
    expected.push((1000, 0));
    expected.extend((0..4).map(|r| (2000 + r as u64, r)));
    assert_eq!(live, expected, "each writer's last write won, in order");
    let (fresh, _) = engine_fresh(&backend).await;
    assert_eq!(read(fresh).await, live, "the log replays to the live state");
}

/// A write that loses its slot to another node publishes nothing from its prepared rows: the
/// retry is evaluated again against the winner's state.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_slot_publishes_nothing_prenormalized_and_the_retry_sees_the_winner() {
    let backend = Arc::new(Slow::default());
    let (a, store) = engine(&backend).await;
    let (b, _) = engine(&backend).await;
    a.write(
        "lost",
        serde_json::from_value(
            json!({"schema":{"n":{"type":"int"}},"upsert_rows":[{"id":1,"n":0}]}),
        )
        .unwrap(),
    )
    .await
    .unwrap();
    // b catches up, then both race: every write is acknowledged, none is lost or doubled, and
    // the two nodes agree on the same contiguous log.
    assert_eq!(ids(&b, "lost").await, BTreeSet::from([1]));
    let mut tasks = vec![];
    for i in 0..12u64 {
        let engine = if i % 2 == 0 { a.clone() } else { b.clone() };
        tasks.push(tokio::spawn(async move {
            engine
                .write(
                    "lost",
                    serde_json::from_value(
                        json!({"upsert_columns": {"id": [10 + i], "n": [i as i64]}}),
                    )
                    .unwrap(),
                )
                .await
        }));
    }
    for t in tasks {
        t.await.unwrap().unwrap();
    }
    let want: BTreeSet<u64> = BTreeSet::from([1])
        .union(&(10..22).collect())
        .copied()
        .collect();
    assert_eq!(ids(&a, "lost").await, want);
    assert_eq!(ids(&b, "lost").await, want);
    let (fresh, _) = engine_fresh(&backend).await;
    assert_eq!(ids(&fresh, "lost").await, want);
    // Small writes share entries, but the log has no gaps: the fresh node above replayed all of it.
    assert!(slots(&store, "lost").await >= 2);
}
