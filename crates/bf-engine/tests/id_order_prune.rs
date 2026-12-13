//! Round IE2: an `id` ordered query skips segments whose ID range cannot beat the rows it holds.
//! The answer must stay the one the exhaustive reference gives, over time-ordered (disjoint) and
//! random (overlapping) ranges, replacements and deletes across segments, the WAL tail, both
//! directions, offsets, filters, and all three ID kinds; and disjoint ranges must open fewer
//! segments.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig};
use bf_storage::Storage;
use bf_types::{QueryRequest, WriteRequest};
use bf_wal::Wal;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult, path::Path,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::{Arc, Mutex},
};

/// An in-memory store that counts the reads of each segment directory.
#[derive(Debug, Default)]
struct Counting {
    inner: Arc<object_store::memory::InMemory>,
    reads: Mutex<BTreeMap<String, usize>>,
}
impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("counting store")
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
        let key = path.to_string();
        if let Some(rest) = key.split("/segments/").nth(1)
            && let Some(seg) = rest.split('/').next()
        {
            *self
                .reads
                .lock()
                .unwrap()
                .entry(seg.to_owned())
                .or_default() += 1;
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

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Ids {
    Integer,
    String,
    Uuid,
}
fn id_value(ids: Ids, id: u64) -> Value {
    match ids {
        Ids::Integer => json!(id),
        Ids::String => json!(format!("k{id:05}")),
        Ids::Uuid => json!(format!("00000000-0000-4000-8000-{id:012x}")),
    }
}
async fn open(backend: &Arc<Counting>) -> Storage {
    Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap()
}
async fn write(e: &Engine, body: Value) {
    e.write("ns", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
/// Eight indexed rounds and two tail rounds. `disjoint`: round `r` writes the fresh block
/// `[r * 100, r * 100 + 100)`; otherwise its IDs are random over the whole range. Either way a few
/// rounds replace and delete earlier IDs, and the tail replaces and deletes some too.
async fn build(backend: &Arc<Counting>, ids: Ids, disjoint: bool, seed: u64) {
    build_with(backend, ids, disjoint, seed, true).await
}
async fn build_with(backend: &Arc<Counting>, ids: Ids, disjoint: bool, seed: u64, replace: bool) {
    let e = Engine::with_config(open(backend).await, config());
    let mut rng = Rng(seed);
    let span = 1000;
    for round in 0..10u64 {
        let mut seen = BTreeSet::new();
        let mut picks: Vec<u64> = if disjoint {
            (round * 100..round * 100 + 100).collect()
        } else {
            (0..100).map(|_| rng.next(span)).collect()
        };
        if round > 1 && replace {
            // Replacements of older IDs, which land in a newer segment.
            picks.extend((0..8).map(|_| rng.next(round * 100)));
        }
        let docs: Vec<_> = picks
            .into_iter()
            .filter(|id| seen.insert(*id))
            .map(|id| {
                let tag = if id % 10 == 3 { "hit" } else { "miss" };
                json!({"id":id_value(ids,id),"name":format!("n-{id:05}-{tag}-{round}"),"n":id % 7})
            })
            .collect();
        let mut body = json!({"upsert_rows":docs});
        if round == 0 {
            body["schema"] = json!({"name":{"type":"string","glob":true,"regex":true}});
        }
        write(&e, body).await;
        if round % 3 == 2 {
            let deletes: BTreeSet<_> = (0..15).map(|_| rng.next((round + 1) * 100)).collect();
            let deletes: Vec<_> = deletes.into_iter().map(|id| id_value(ids, id)).collect();
            write(&e, json!({"deletes":deletes})).await;
        }
        if round < 8 {
            e.index_namespace("ns", true).await.unwrap();
        }
    }
}
fn filters(ids: Ids) -> Vec<Value> {
    vec![
        Value::Null,
        json!(["n", "Eq", 2]),
        json!(["n", "Lt", 2]),
        json!(["name", "Glob", "*-hit-*"]),
        json!(["name", "Glob", "*-absent-*"]),
        json!(["id", "Gte", id_value(ids, 450)]),
    ]
}
async fn check(backend: &Arc<Counting>, ids: Ids) {
    let engine = Engine::with_config(open(backend).await, config());
    for f in filters(ids) {
        for order in ["asc", "desc"] {
            for (limit, offset) in [(1, 0), (10, 0), (7, 5), (150, 20), (5000, 0)] {
                let mut body =
                    json!({"rank_by":["id",order],"limit":limit,"include_attributes":["name","n"]});
                if !f.is_null() {
                    body["filters"] = f.clone();
                }
                if offset > 0 {
                    body["offset"] = json!(offset);
                }
                let q: QueryRequest = serde_json::from_value(body.clone()).unwrap();
                let actual = engine.query("ns", q.clone()).await.unwrap();
                let expected = engine.query_exhaustive("ns", q).await.unwrap();
                assert_eq!(
                    serde_json::to_value(actual.result).unwrap(),
                    serde_json::to_value(expected.result).unwrap(),
                    "ids={ids:?} {body}"
                );
            }
        }
    }
}
#[tokio::test]
async fn disjoint_ranges_match_the_reference() {
    for (ids, seed) in [
        (Ids::Integer, 5),
        (Ids::Integer, 77),
        (Ids::String, 9),
        (Ids::Uuid, 31),
    ] {
        let backend = Arc::new(Counting::default());
        build(&backend, ids, true, seed * 2654435761).await;
        check(&backend, ids).await;
    }
}
#[tokio::test]
async fn overlapping_ranges_match_the_reference() {
    for (ids, seed) in [
        (Ids::Integer, 3),
        (Ids::Integer, 41),
        (Ids::String, 13),
        (Ids::Uuid, 17),
    ] {
        let backend = Arc::new(Counting::default());
        build(&backend, ids, false, seed * 2654435761).await;
        check(&backend, ids).await;
    }
}
/// Count the distinct segments a cold query reads.
async fn opened(backend: &Arc<Counting>, body: Value) -> usize {
    let engine = Engine::with_config(open(backend).await, config());
    // Load the manifest first: only the query's own reads count.
    engine
        .query(
            "ns",
            serde_json::from_value(json!({"rank_by":["id","asc"],"limit":1})).unwrap(),
        )
        .await
        .unwrap();
    engine.drop_caches().await;
    backend.reads.lock().unwrap().clear();
    let q: QueryRequest = serde_json::from_value(body).unwrap();
    engine.query("ns", q).await.unwrap();
    backend.reads.lock().unwrap().len()
}
#[tokio::test]
async fn disjoint_ranges_open_fewer_segments() {
    for ids in [Ids::Integer, Ids::String] {
        let backend = Arc::new(Counting::default());
        build_with(&backend, ids, true, 4242, false).await;
        let all = opened(
            &backend,
            json!({"rank_by":["n","asc"],"limit":10,"include_attributes":["n"]}),
        )
        .await;
        assert!(all >= 5, "{ids:?}: {all} segments read by a full query");
        for order in ["asc", "desc"] {
            let few = opened(&backend, json!({"rank_by":["id",order],"limit":10})).await;
            assert!(few <= 2, "{ids:?} {order}: {few} of {all} segments opened");
            let few = opened(
                &backend,
                json!({"rank_by":["id",order],"limit":10,"filters":["n","Eq",2]}),
            )
            .await;
            assert!(
                few <= 3,
                "{ids:?} {order} filtered: {few} of {all} segments opened"
            );
        }
    }
}
/// A bucket written partly by a binary that predates the ID range: every other segment has neither
/// `id_range` nor `consecutive_ids_from`, so it can never be skipped, and the answer must not change.
#[tokio::test]
async fn segments_without_a_range_match_the_reference() {
    for (ids, disjoint) in [
        (Ids::Integer, true),
        (Ids::Integer, false),
        (Ids::String, true),
    ] {
        let backend = Arc::new(Counting::default());
        build(&backend, ids, disjoint, 99 * 2654435761).await;
        let wal = Wal::new(open(&backend).await, "ns").unwrap();
        let (seq, mut manifest) = wal.latest_manifest().await.unwrap().unwrap();
        assert!(manifest.segments.iter().all(|s| s.id_range.is_some()));
        for segment in manifest.segments.iter_mut().step_by(2) {
            segment.id_range = None;
            segment.consecutive_ids_from = None;
        }
        wal.publish_manifest(seq + 1, &manifest).await.unwrap();
        check(&backend, ids).await;
    }
}
