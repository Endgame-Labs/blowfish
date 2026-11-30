//! A filtered ANN query on a namespace whose recluster tier covers only some segments warms the
//! tier's row maps beside the segments' predicates. The tier tasks race the shared `predicates`
//! future against "one segment matched": when a covered segment matches first they drop their
//! clones, and the original binding used to sit unpolled while its reads of the other segments
//! held every fetch permit the row maps in the same `join_all` needed, so the query hung.
use async_trait::async_trait;
use bf_engine::{Engine, EngineConfig, ReclusterOptions};
use bf_storage::{CacheConfig, Storage};
use bf_types::{QueryRequest, WriteRequest};
use bf_wal::Wal;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult, path::Path,
};
use serde_json::{Value, json};
use std::{
    fmt,
    sync::{Arc, Mutex},
    time::Duration,
};

fn vector(id: usize) -> Vec<f32> {
    (0..64)
        .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
        .collect()
}
fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
async fn write(e: &Engine, body: Value) {
    e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}

/// Holds reads of the objects of some segments until released.
#[derive(Debug, Default)]
struct Gate {
    inner: object_store::memory::InMemory,
    held: Mutex<Vec<String>>,
    open: tokio::sync::Notify,
}
impl fmt::Display for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("gate")
    }
}
impl Gate {
    fn is_held(&self, path: &str) -> bool {
        self.held.lock().unwrap().iter().any(|h| path.contains(h))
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
        loop {
            let wait = self.open.notified();
            if !self.is_held(p.as_ref()) {
                break;
            }
            wait.await;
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
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(f, t, o).await
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_filtered_query_beside_a_partial_tier_does_not_hang_on_unpolled_predicates() {
    let gate = Arc::new(Gate::default());
    let open = |cache: CacheConfig| {
        let gate = gate.clone();
        async move {
            Storage::from_backend_with_cache(gate, Path::default(), false, false, cache)
                .await
                .unwrap()
        }
    };
    let writer_store = open(CacheConfig::default()).await;
    let writer = Engine::with_config(writer_store.clone(), config());
    for batch in 0..3usize {
        let docs: Vec<_> = (0..3000)
            .map(|n| batch * 3000 + n)
            .map(|id| json!({"id":id,"vector":vector(id),"n":id % 7}))
            .collect();
        write(
            &writer,
            json!({
                "distance_metric":"euclidean_squared",
                "schema":{"vector":{"type":"[64]f16","ann":true}},
                "upsert_rows":docs
            }),
        )
        .await;
        writer.index_namespace("t", true).await.unwrap();
    }
    let scratch = tempfile::tempdir().unwrap();
    writer
        .recluster(
            "t",
            &ReclusterOptions {
                attribute: "vector".into(),
                cells: 4,
                cluster_rows: 60,
                max_slab_rows: 5000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
    // Segments outside the tier: written after it, never compacted into it.
    for round in 0..3usize {
        let docs: Vec<_> = (0..300)
            .map(|n| 9000 + round * 300 + n)
            .map(|id| json!({"id":id,"vector":vector(id),"n":id % 7}))
            .collect();
        write(&writer, json!({"upsert_rows":docs})).await;
        writer.index_namespace("t", true).await.unwrap();
    }
    let wal = Wal::new(writer_store.clone(), "t").unwrap();
    let (_, manifest) = wal.latest_manifest().await.unwrap().unwrap();
    let tier = &manifest.ann_tiers["vector"][0];
    let covered: Vec<_> = tier.covered.iter().map(|c| c.segment.clone()).collect();
    let loose: Vec<_> = manifest
        .segments
        .iter()
        .filter(|s| !covered.contains(&s.id))
        .map(|s| s.id.clone())
        .collect();
    assert!(!loose.is_empty(), "the tier must not cover everything");
    // A cold reader with two fetch permits, whose reads of the uncovered segments are held.
    let reader_store = open(CacheConfig {
        fetch_concurrency: 2,
        ..Default::default()
    })
    .await;
    *gate.held.lock().unwrap() = loose;
    let reader = Engine::with_config(reader_store, config());
    let request: QueryRequest = serde_json::from_value(json!({
        "rank_by":["vector","ANN",vector(1234)],
        "filters":["n","Eq",3],
        "top_k":10
    }))
    .unwrap();
    let releaser = {
        let gate = gate.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(500)).await;
            gate.held.lock().unwrap().clear();
            gate.open.notify_waiters();
        })
    };
    let rows = tokio::time::timeout(Duration::from_secs(20), reader.query("t", request))
        .await
        .expect("the filtered query hung: warm left predicate reads unpolled")
        .unwrap()
        .result
        .rows
        .unwrap();
    releaser.await.unwrap();
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|r| r["id"].as_u64().unwrap() % 7 == 3));
}
