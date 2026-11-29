//! A cold strong `id Eq` or `id In` lookup starts its ID seek and row hydration against the
//! checkpoint while the WAL tail is confirmed. Whatever the tail does to the requested IDs, the
//! answer must be the one the exhaustive reference evaluator gives over checkpoint plus tail.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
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
};

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
async fn write(e: &Engine, body: Value) {
    e.write("ids", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
/// A namespace of 600 indexed rows (3 blocks of 256) in one checkpoint segment.
async fn checkpointed() -> Engine {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let e = Engine::with_config(store, config());
    let rows: Vec<_> = (0..600)
        .map(|id| json!({"id":id,"n":id%7,"text":format!("row {id}")}))
        .collect();
    write(
        &e,
        json!({"schema":{"text":{"type":"string"}},"upsert_rows":rows}),
    )
    .await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    e
}
/// Ask a fresh engine (a cold open: no resident state) and compare with the reference answer.
async fn same_as_reference(e: &Engine, request: Value) -> Value {
    let cold = Engine::with_config(e.storage().clone(), config());
    let q: QueryRequest = serde_json::from_value(request.clone()).unwrap();
    let actual = cold.query("ids", q.clone()).await.unwrap();
    let expected = cold.query_exhaustive("ids", q).await.unwrap();
    let actual = serde_json::to_value(actual.result).unwrap();
    assert_eq!(
        actual,
        serde_json::to_value(expected.result).unwrap(),
        "{request}"
    );
    actual
}
fn lookups() -> Vec<Value> {
    let ids = [json!([7]), json!([7, 300, 599, 1000, 5000])];
    let mut out = vec![];
    for strong in [json!({"level":"strong"}), json!({"level":"eventual"})] {
        out.push(json!({"rank_by":["id","asc"],"filters":["id","Eq",300],"limit":{"total":20},"include_attributes":true,"consistency":strong}));
        for list in &ids {
            out.push(json!({"rank_by":["id","asc"],"filters":["id","In",list],"limit":{"total":20},"include_attributes":true,"consistency":strong}));
        }
    }
    out.push(json!({"rank_by":["id","desc"],"filters":["id","In",[1,2,3,4,5,6,7,8,9,10]],"limit":{"total":5},"include_attributes":["n"]}));
    out
}
async fn all_lookups(e: &Engine) -> Vec<Value> {
    let mut answers = vec![];
    for q in lookups() {
        answers.push(same_as_reference(e, q).await);
    }
    answers
}

#[tokio::test]
async fn no_tail_and_untouched_tail_return_the_checkpoint_rows() {
    let e = checkpointed().await;
    let answers = all_lookups(&e).await;
    assert_eq!(answers[0]["rows"][0]["text"], "row 300");
    // A tail of brand-new IDs leaves every requested checkpoint row alone.
    write(&e, json!({"upsert_rows":[{"id":9000,"n":1,"text":"new"}]})).await;
    assert_eq!(all_lookups(&e).await[0]["rows"][0]["text"], "row 300");
}
#[tokio::test]
async fn tail_overwrites_deletes_and_patches_shadow_the_fetched_rows() {
    let e = checkpointed().await;
    write(
        &e,
        json!({"upsert_rows":[{"id":300,"n":99,"text":"overwritten"},{"id":7,"n":1,"text":"seven"}],"deletes":[599]}),
    )
    .await;
    write(&e, json!({"patch_rows":[{"id":300,"n":5}]})).await;
    let answers = all_lookups(&e).await;
    let row = &answers[0]["rows"][0];
    assert_eq!(
        (row["text"].as_str(), row["n"].as_i64()),
        (Some("overwritten"), Some(5))
    );
    let list = answers[1]["rows"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["text"], "seven");
    let list = answers[2]["rows"].as_array().unwrap();
    assert!(list.iter().all(|r| r["id"] != 599), "deleted row came back");
    // A later tail entry restores a deleted ID, and a delete then removes an overwritten one.
    write(&e, json!({"upsert_rows":[{"id":599,"n":0,"text":"back"}]})).await;
    write(&e, json!({"deletes":[300]})).await;
    let answers = all_lookups(&e).await;
    assert!(answers[0]["rows"].as_array().is_none_or(Vec::is_empty));
    assert!(
        answers[2]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["text"] == "back")
    );
}
#[tokio::test]
async fn tail_touching_every_requested_id_drops_the_fetched_rows() {
    let e = checkpointed().await;
    write(
        &e,
        json!({"upsert_rows":[
            {"id":7,"n":0,"text":"a"},{"id":300,"n":0,"text":"b"},{"id":599,"n":0,"text":"c"}]}),
    )
    .await;
    let answers = all_lookups(&e).await;
    let texts: Vec<_> = answers[2]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(texts, ["a", "b", "c"]);
}
#[tokio::test]
async fn conditional_writes_and_delete_by_filter_in_the_tail() {
    let e = checkpointed().await;
    write(
        &e,
        json!({"upsert_rows":[{"id":300,"n":1,"text":"cond"}],"upsert_condition":["n","Eq",300 % 7]}),
    )
    .await;
    // 300 % 7 = 6, so the condition held and the row was overwritten.
    write(&e, json!({"delete_by_filter":["n","Eq",0]})).await;
    write(
        &e,
        json!({"patch_by_filter":{"filters":["id","Eq",1000],"patch":{"n":3}}}),
    )
    .await;
    // delete_by_filter removed every n=0 row (7 % 7 = 0, so 7 is gone). 300 now has n=1 and
    // survives with its new text, and 599 (599 % 7 = 4) stays.
    let answers = all_lookups(&e).await;
    assert_eq!(answers[0]["rows"][0]["text"], "cond");
    let ids: Vec<_> = answers[2]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].clone())
        .collect();
    assert_eq!(ids, [json!(300), json!(599)]);
}
#[tokio::test]
async fn tail_that_switches_schema_matches_the_reference() {
    let e = checkpointed().await;
    // A schema change in the tail (a new column): the speculative reads used the checkpoint's
    // schema and must not leak into the answer. (The metric cannot change after creation.)
    write(
        &e,
        json!({"schema":{"text":{"type":"string"},"extra":{"type":"string"}},
            "upsert_rows":[{"id":300,"n":1,"text":"switched","extra":"x"}]}),
    )
    .await;
    let answers = all_lookups(&e).await;
    assert_eq!(answers[0]["rows"][0]["extra"], "x");
    // Dropping a column the checkpoint rows carry.
    write(
        &e,
        json!({"schema":{"n":{"drop":true}},"upsert_rows":[{"id":8,"text":"drop"}]}),
    )
    .await;
    let answers = same_as_reference(
        &e,
        json!({"rank_by":["id","asc"],"filters":["id","In",[8,300]],"limit":{"total":5},"include_attributes":true}),
    )
    .await;
    assert!(answers["rows"][0].get("n").is_none() && answers["rows"][1].get("n").is_none());
}

/// Records every read in order, and can hold WAL reads until released.
#[derive(Debug, Default)]
struct Probe {
    inner: object_store::memory::InMemory,
    log: Mutex<Vec<String>>,
    hold_wal: std::sync::atomic::AtomicBool,
    released: tokio::sync::Notify,
    /// Milliseconds every segment read except the row blocks (`docs.bfc`) waits.
    seek_delay_ms: std::sync::atomic::AtomicU64,
}
impl fmt::Display for Probe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("probe")
    }
}
impl Probe {
    fn segment_reads(&self, file: &str) -> usize {
        let log = self.log.lock().unwrap();
        log.iter()
            .filter(|l| l.contains("/segments/") && l.contains(file))
            .count()
    }
    fn all_segment_reads(&self) -> usize {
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
        let delay = self.seek_delay_ms.load(SeqCst);
        if delay > 0 && p.as_ref().contains("/segments/") && !p.as_ref().ends_with("docs.bfc") {
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
        }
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
async fn probed() -> (Arc<Probe>, Engine) {
    let probe = Arc::new(Probe::default());
    let e = Engine::with_config(open_on(&probe).await, config());
    let rows: Vec<_> = (0..600)
        .map(|id| json!({"id":id,"n":id%7,"text":format!("row {id}")}))
        .collect();
    write(
        &e,
        json!({"schema":{"text":{"type":"string"}},"upsert_rows":rows}),
    )
    .await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    (probe, e)
}
fn lookup(ids: Value) -> QueryRequest {
    serde_json::from_value(json!({"rank_by":["id","asc"],"filters":["id","In",ids],
        "limit":{"total":20},"include_attributes":true}))
    .unwrap()
}
/// Hold the WAL tail, wait until the speculation has read the rows, then release the tail and
/// finish the query. Returns the segment reads made before and after the tail came back: the
/// scan that follows the tail must find everything cached (zero new reads). If the speculation
/// were a no-op the query would never hydrate while the tail is held, and this fails.
async fn cold_lookup_with_held_tail(
    probe: &Arc<Probe>,
    request: QueryRequest,
) -> (usize, usize, Value) {
    let cold = Engine::with_config(open_on(probe).await, config());
    probe.log.lock().unwrap().clear();
    probe.hold_wal.store(true, SeqCst);
    let query = tokio::spawn(async move { cold.query("ids", request).await });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while probe.segment_reads("docs.bfc") == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "no segment hydration while the WAL tail was held: the speculation did not run"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    // Let the rest of the speculation (the shadow-check files) settle.
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    let before = probe.all_segment_reads();
    probe.release();
    let result = query.await.unwrap().unwrap();
    (
        before,
        probe.all_segment_reads(),
        serde_json::to_value(result.result).unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_tail_scan_makes_no_new_segment_reads() {
    let (probe, _e) = probed().await;
    let (before, after, answer) = cold_lookup_with_held_tail(&probe, lookup(json!([7, 300]))).await;
    assert_eq!(
        before, after,
        "the scan re-read files the speculation fetched"
    );
    assert_eq!(answer["rows"].as_array().unwrap().len(), 2);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn short_tail_scan_makes_no_new_segment_reads() {
    let (probe, e) = probed().await;
    write(
        &e,
        json!({"upsert_rows":[{"id":9000,"n":1,"text":"new"}],"deletes":[5000]}),
    )
    .await;
    let (before, after, answer) = cold_lookup_with_held_tail(&probe, lookup(json!([7, 300]))).await;
    assert_eq!(
        before, after,
        "the scan re-read files the speculation fetched"
    );
    assert_eq!(answer["rows"].as_array().unwrap().len(), 2);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tail_shadowing_every_id_still_answers_correctly_with_a_slow_seek() {
    let (probe, e) = probed().await;
    write(
        &e,
        json!({"upsert_rows":[{"id":7,"n":0,"text":"a"}],"deletes":[300]}),
    )
    .await;
    // The slow ID seek lets the confirmed tail cancel the speculation mid-flight.
    probe.seek_delay_ms.store(200, SeqCst);
    let cold = Engine::with_config(open_on(&probe).await, config());
    let q = lookup(json!([7, 300]));
    let actual = cold.query("ids", q.clone()).await.unwrap();
    let expected = cold.query_exhaustive("ids", q).await.unwrap();
    let actual = serde_json::to_value(actual.result).unwrap();
    assert_eq!(actual, serde_json::to_value(expected.result).unwrap());
    assert_eq!(actual["rows"].as_array().unwrap().len(), 1);
    assert_eq!(actual["rows"][0]["text"], "a");
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retired_rows_across_segments_match_the_reference() {
    let probe = Arc::new(Probe::default());
    let e = Engine::with_config(open_on(&probe).await, config());
    let rows = |r: std::ops::Range<u64>, tag: &str| -> Vec<Value> {
        r.map(|id| json!({"id":id,"n":id%7,"text":format!("{tag} {id}")}))
            .collect()
    };
    write(
        &e,
        json!({"schema":{"text":{"type":"string"}},"upsert_rows":rows(0..600,"first")}),
    )
    .await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    // The second segment overwrites 300 and 7 and deletes 599, so the first segment's live set
    // moves to generation 1.
    let mut second = rows(1000..1100, "second");
    second.extend(rows(300..301, "over"));
    second.extend(rows(7..8, "over"));
    write(&e, json!({"upsert_rows":second,"deletes":[599]})).await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    let ids = json!([7, 8, 300, 599, 1000, 1050, 7777]);
    for ordering in ["asc", "desc"] {
        let q: QueryRequest = serde_json::from_value(json!({"rank_by":["id",ordering],
            "filters":["id","In",ids],"limit":{"total":20},"include_attributes":true}))
        .unwrap();
        let cold = Engine::with_config(open_on(&probe).await, config());
        let actual =
            serde_json::to_value(cold.query("ids", q.clone()).await.unwrap().result).unwrap();
        let expected =
            serde_json::to_value(cold.query_exhaustive("ids", q).await.unwrap().result).unwrap();
        assert_eq!(actual, expected);
        let texts: Vec<_> = actual["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["text"].as_str().unwrap().to_string())
            .collect();
        assert!(texts.contains(&"over 300".to_string()) && texts.contains(&"over 7".to_string()));
        assert!(
            texts.contains(&"second 1050".to_string()) && !texts.iter().any(|t| t == "first 599")
        );
    }
}
