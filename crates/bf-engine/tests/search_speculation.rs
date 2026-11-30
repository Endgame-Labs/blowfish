//! A cold strong ANN or BM25 query runs on the checkpoint while the WAL tail is confirmed
//! (`snapshot::SearchSpec`). The reads it makes warm the caches the query's own run uses, so
//! whatever the tail holds, the answer must be the one the query gives without it: the tail cases
//! below compare a cold answer with the exhaustive reference (BM25) or with the warm answer on the
//! same snapshot (ANN), and the held-tail tests prove the speculation runs by counting the segment
//! reads that follow the tail.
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
use std::sync::atomic::Ordering::SeqCst;
use std::{
    fmt,
    sync::{Arc, Mutex},
    time::Duration,
};

const ROWS: u64 = 5000;
const DIMS: usize = 16;

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
fn vector(id: u64) -> Vec<f32> {
    let mut state = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIMS)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect()
}
fn row(id: u64, tag: &str) -> Value {
    json!({"id":id,"vector":vector(id),"n":id % 7,
           "text":format!("{tag} common word{} alpha{}", id % 50, id % 9)})
}
/// The tests of this file run one at a time: speculation is limited to one run per process (a
/// speculation that finds the slot taken is skipped), so tests running side by side would starve
/// each other's speculations and the read counts they assert.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
async fn write(e: &Engine, body: Value) {
    e.write("s", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}

/// Records every read in order, and can hold WAL reads until released.
#[derive(Debug, Default)]
struct Probe {
    inner: object_store::memory::InMemory,
    log: Mutex<Vec<String>>,
    hold_wal: std::sync::atomic::AtomicBool,
    released: tokio::sync::Notify,
}
impl fmt::Display for Probe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("probe")
    }
}
impl Probe {
    fn segment_reads(&self) -> usize {
        let log = self.log.lock().unwrap();
        log.iter().filter(|l| l.contains("/segments/")).count()
    }
    async fn maybe_hold(&self, path: &str) {
        if path.contains("wal/") {
            loop {
                let wait = self.released.notified();
                if !self.hold_wal.load(SeqCst) {
                    break;
                }
                wait.await;
            }
        }
    }
    fn release(&self) {
        self.hold_wal.store(false, SeqCst);
        self.released.notify_waiters();
    }
}
#[async_trait]
impl ObjectStore for Probe {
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
        self.log
            .lock()
            .unwrap()
            .push(format!("get {p} {:?}", o.range));
        self.maybe_hold(p.as_ref()).await;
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
        self.maybe_hold(prefix.map_or("", |p| p.as_ref())).await;
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(f, t, o).await
    }
}
async fn open_on(probe: &Arc<Probe>) -> Storage {
    Storage::from_backend(probe.clone(), Path::default(), false, false)
        .await
        .unwrap()
}
/// 5,000 indexed rows (vector, `n`, and BM25 text) in one checkpoint.
async fn probed() -> (Arc<Probe>, Engine) {
    let probe = Arc::new(Probe::default());
    let e = Engine::with_config(open_on(&probe).await, config());
    for start in (0..ROWS).step_by(1000) {
        let rows: Vec<_> = (start..start + 1000).map(|id| row(id, "base")).collect();
        let mut body = json!({"distance_metric":"euclidean_squared","upsert_rows":rows});
        if start == 0 {
            body["schema"] = json!({"text":{"type":"string","full_text_search":true}});
        }
        write(&e, body).await;
    }
    assert!(e.index_namespace("s", true).await.unwrap());
    (probe, e)
}
fn request(kind: &str) -> QueryRequest {
    let strong = json!({"level":"strong"});
    let body = match kind {
        "ann" => json!({"rank_by":["vector","ANN",vector(77)],"limit":{"total":10},
            "include_attributes":["n"],"consistency":strong}),
        "annf" => json!({"rank_by":["vector","ANN",vector(77)],"limit":{"total":10},
            "filters":["n","Eq",3],"include_attributes":["n"],"consistency":strong}),
        "bm1" => json!({"rank_by":["text","BM25","word7"],"limit":{"total":10},
            "include_attributes":["text"],"consistency":strong}),
        "bm3" => json!({"rank_by":["text","BM25","word7 alpha3 common"],"limit":{"total":10},
            "include_attributes":["text"],"consistency":strong}),
        other => panic!("{other}"),
    };
    serde_json::from_value(body).unwrap()
}
/// Hold the WAL tail until the segment reads stop growing, then release it and finish the query.
/// Returns the segment reads made before and after the tail came back: the query that follows the
/// tail must find everything it reads cached. If the speculation were a no-op the query would read
/// nothing but the warm-up's files while the tail is held, and the count would grow afterwards.
async fn cold_query_with_held_tail(
    probe: &Arc<Probe>,
    request: QueryRequest,
) -> (usize, usize, Value) {
    let cold = Engine::with_config(open_on(probe).await, config());
    probe.log.lock().unwrap().clear();
    probe.hold_wal.store(true, SeqCst);
    let query = tokio::spawn(async move { cold.query("s", request).await });
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let mut last = (0, std::time::Instant::now());
    loop {
        let now = probe.segment_reads();
        if now != last.0 {
            last = (now, std::time::Instant::now());
        } else if now > 0 && last.1.elapsed() > Duration::from_millis(500) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no settled segment reads while the WAL tail was held"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let before = probe.segment_reads();
    probe.release();
    let result = query.await.unwrap().unwrap();
    (
        before,
        probe.segment_reads(),
        serde_json::to_value(result.result).unwrap(),
    )
}
async fn fresh_tail(e: &Engine) {
    // New IDs only (and a delete of an ID nobody has): no winner of the queries below is shadowed.
    let rows: Vec<_> = (ROWS + 1..ROWS + 41).map(|id| row(id, "tail")).collect();
    write(e, json!({"upsert_rows":rows,"deletes":[999_999]})).await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_query_after_a_held_tail_reads_nothing_new() {
    let _serial = SERIAL.lock().await;
    for kind in ["ann", "annf", "bm1", "bm3"] {
        for tail in [false, true] {
            let (probe, e) = probed().await;
            if tail {
                fresh_tail(&e).await;
            }
            let (before, after, answer) = cold_query_with_held_tail(&probe, request(kind)).await;
            // The speculation is not cancelled when the tail returns (it keeps filling the caches),
            // so with a tail the query makes no read the speculation had not already made.
            if tail {
                assert_eq!(
                    before, after,
                    "{kind}: the query re-read files the speculation fetched"
                );
            }
            assert_eq!(answer["rows"].as_array().unwrap().len(), 10, "{kind}");
        }
    }
}

fn ids(answer: &Value) -> Vec<Value> {
    answer["rows"]
        .as_array()
        .map(|rows| rows.iter().map(|r| r["id"].clone()).collect())
        .unwrap_or_default()
}
/// Ask a fresh engine (a cold open, so the speculation runs) and check the answer: BM25 must equal
/// the exhaustive reference; ANN must equal the same engine's warm answer (which does not
/// speculate) and agree with the reference on the nearest row.
async fn checked(probe: &Arc<Probe>, kind: &str) -> Value {
    let cold = Engine::with_config(open_on(probe).await, config());
    let q = request(kind);
    let actual = serde_json::to_value(cold.query("s", q.clone()).await.unwrap().result).unwrap();
    let expected = cold.query_exhaustive("s", q.clone()).await.unwrap();
    let expected = serde_json::to_value(expected.result).unwrap();
    if kind.starts_with("bm") {
        assert_eq!(actual, expected, "{kind}");
    } else {
        let warm = serde_json::to_value(cold.query("s", q).await.unwrap().result).unwrap();
        assert_eq!(actual, warm, "{kind}: cold and warm answers differ");
        assert_eq!(ids(&actual).first(), ids(&expected).first(), "{kind}");
    }
    actual
}
async fn all_kinds(probe: &Arc<Probe>) -> Vec<Value> {
    let mut out = vec![];
    for kind in ["ann", "annf", "bm1", "bm3"] {
        out.push(checked(probe, kind).await);
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_tail_and_untouched_tail_return_the_checkpoint_rows() {
    let _serial = SERIAL.lock().await;
    let (probe, e) = probed().await;
    let answers = all_kinds(&probe).await;
    assert_eq!(ids(&answers[0])[0], json!(77));
    fresh_tail(&e).await;
    let answers = all_kinds(&probe).await;
    assert_eq!(ids(&answers[0])[0], json!(77));
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tail_overwrites_deletes_and_patches_shadow_the_speculated_rows() {
    let _serial = SERIAL.lock().await;
    let (probe, e) = probed().await;
    // 77 is the query vector itself (the nearest row), and 7, 57, and 107 match "word7".
    write(
        &e,
        json!({"upsert_rows":[{"id":77,"vector":vector(4242),"n":3,"text":"overwritten"},
            {"id":57,"vector":vector(57),"n":3,"text":"word7 word7 word7 alpha3 common"}],
            "deletes":[7]}),
    )
    .await;
    write(&e, json!({"patch_rows":[{"id":57,"n":5}]})).await;
    let answers = all_kinds(&probe).await;
    assert_ne!(
        ids(&answers[0])[0],
        json!(77),
        "the overwritten row kept its old vector"
    );
    assert!(
        !ids(&answers[2]).contains(&json!(7)),
        "a deleted row came back"
    );
    assert_eq!(ids(&answers[2])[0], json!(57));
    // Restore a deleted ID, delete an overwritten one.
    write(&e, json!({"upsert_rows":[row(7, "back")]})).await;
    write(&e, json!({"deletes":[57]})).await;
    let answers = all_kinds(&probe).await;
    assert!(ids(&answers[2]).contains(&json!(7)));
    assert!(!ids(&answers[2]).contains(&json!(57)));
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn conditional_writes_and_delete_by_filter_in_the_tail() {
    let _serial = SERIAL.lock().await;
    let (probe, e) = probed().await;
    // 77 % 7 = 0, so the condition holds and the row is overwritten (its vector moves away).
    write(
        &e,
        json!({"upsert_rows":[{"id":77,"vector":vector(4243),"n":1,"text":"cond"}],
            "upsert_condition":["n","Eq",0]}),
    )
    .await;
    // The condition fails for 78 (78 % 7 = 1), so it keeps its row.
    write(
        &e,
        json!({"upsert_rows":[{"id":78,"vector":vector(4244),"n":9,"text":"nope"}],
            "upsert_condition":["n","Eq",5]}),
    )
    .await;
    write(&e, json!({"delete_by_filter":["n","Eq",3]})).await;
    let answers = all_kinds(&probe).await;
    assert_ne!(ids(&answers[0])[0], json!(77));
    assert!(ids(&answers[1]).is_empty(), "every n = 3 row was deleted");
    write(
        &e,
        json!({"patch_by_filter":{"filters":["n","Eq",4],"patch":{"n":6}}}),
    )
    .await;
    all_kinds(&probe).await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tail_that_changes_the_schema_matches_the_reference() {
    let _serial = SERIAL.lock().await;
    let (probe, e) = probed().await;
    write(
        &e,
        json!({"schema":{"text":{"type":"string","full_text_search":true},"extra":{"type":"string"}},
            "upsert_rows":[{"id":ROWS + 5,"vector":vector(77),"n":3,"text":"word7 alpha3","extra":"x"}]}),
    )
    .await;
    let answers = all_kinds(&probe).await;
    // The new row has the query's own vector: it ties with 77 for nearest, and matches "word7".
    assert!(ids(&answers[0]).contains(&json!(ROWS + 5)));
    assert!(ids(&answers[2]).contains(&json!(ROWS + 5)));
    // Dropping a column the checkpoint rows carry.
    write(
        &e,
        json!({"schema":{"n":{"drop":true}},"upsert_rows":[{"id":ROWS + 6,"vector":vector(6),"text":"drop"}]}),
    )
    .await;
    let cold = Engine::with_config(open_on(&probe).await, config());
    let q = request("bm1");
    let actual = cold.query("s", q.clone()).await.unwrap();
    let expected = cold.query_exhaustive("s", q).await.unwrap();
    assert_eq!(
        serde_json::to_value(actual.result).unwrap(),
        serde_json::to_value(expected.result).unwrap()
    );
}

/// A tail that deletes more of the nearest rows than the speculation's pool slack (`max(2k, 20)`
/// extra winners): the answer must still be the warm answer, with none of the deleted rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tail_that_deletes_more_winners_than_the_pool_slack_gives_the_same_answer() {
    let _serial = SERIAL.lock().await;
    let (probe, e) = probed().await;
    let query = vector(77);
    let dist = |id: u64| -> f32 {
        vector(id)
            .iter()
            .zip(&query)
            .map(|(a, b)| (a - b) * (a - b))
            .sum()
    };
    let mut order: Vec<u64> = (0..ROWS).collect();
    order.sort_by(|a, b| dist(*a).total_cmp(&dist(*b)));
    let doomed: Vec<u64> = order[..60].to_vec();
    write(&e, json!({ "deletes": doomed })).await;
    // The IVF scan is approximate, so compare the cold answer with the same engine's warm one
    // (which does not speculate), not with the exhaustive order.
    let cold = Engine::with_config(open_on(&probe).await, config());
    let q = request("ann");
    let first = serde_json::to_value(cold.query("s", q.clone()).await.unwrap().result).unwrap();
    let warm = serde_json::to_value(cold.query("s", q).await.unwrap().result).unwrap();
    assert_eq!(first, warm, "cold and warm answers differ");
    let got = ids(&first);
    assert_eq!(got.len(), 10);
    for id in &doomed {
        assert!(!got.contains(&json!(id)), "deleted row {id} came back");
    }
}
