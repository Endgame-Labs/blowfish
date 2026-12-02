//! An unneeded speculative column block may stall forever without holding a query response.
use super::*;
use async_trait::async_trait;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
};
use std::{
    fmt,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

#[derive(Debug, Default)]
struct Delayed {
    inner: object_store::memory::InMemory,
    reads: Mutex<Vec<(Path, Range<u64>)>>,
    blocked: Mutex<Option<(Path, Range<u64>)>>,
    started: tokio::sync::Notify,
    resume: tokio::sync::Notify,
    canceled: AtomicUsize,
    active: AtomicUsize,
    delay_docs: AtomicBool,
    /// Round T2: ranged reads of a file that overlap one of these byte ranges (the winning rows'
    /// blocks) wait until `gate_open`. Speculation is best-effort: a query that finishes its
    /// winners before the speculative task is first polled aborts it without issuing the read, so
    /// a test that needs a speculative read to start holds the winners back with this gate until
    /// that read has started. Only the winners' blocks are held (round FL1): holding every block
    /// also held speculation's own reads, and one queued behind a held read never started.
    gate: Mutex<Option<(Path, Vec<Range<u64>>)>>,
    gate_open: AtomicBool,
    gate_wake: tokio::sync::Notify,
}
impl Delayed {
    fn open_gate(&self) {
        self.gate_open.store(true, Ordering::SeqCst);
        self.gate_wake.notify_waiters();
    }
    fn close_gate(&self, path: Path, held: Vec<Range<u64>>) {
        self.gate_open.store(false, Ordering::SeqCst);
        *self.gate.lock().unwrap() = Some((path, held));
    }
    /// Waits at the gate (at most `GATE_LIMIT`, so a missing opener fails the test, not hangs it).
    async fn pass_gate(&self, p: &Path, range: &Range<u64>) {
        let held = self
            .gate
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|(path, held)| {
                path == p
                    && held
                        .iter()
                        .any(|h| h.start < range.end && range.start < h.end)
            });
        if !held {
            return;
        }
        let limit = tokio::time::Instant::now() + GATE_LIMIT;
        loop {
            let wake = self.gate_wake.notified();
            tokio::pin!(wake);
            wake.as_mut().enable();
            if self.gate_open.load(Ordering::SeqCst)
                || tokio::time::timeout_at(limit, wake).await.is_err()
            {
                return;
            }
        }
    }
}
const GATE_LIMIT: Duration = Duration::from_secs(10);
impl fmt::Display for Delayed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("delayed columns")
    }
}
struct Pending<'a>(&'a Delayed);
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        self.0.canceled.fetch_add(1, Ordering::SeqCst);
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}
struct Release(Arc<Delayed>);
impl Drop for Release {
    fn drop(&mut self) {
        *self.0.blocked.lock().unwrap() = None;
        self.0.open_gate();
        self.0.resume.notify_waiters();
    }
}
#[async_trait]
impl ObjectStore for Delayed {
    async fn put_opts(
        &self,
        p: &Path,
        data: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(p, data, opts).await
    }
    async fn put_multipart_opts(
        &self,
        p: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(p, opts).await
    }
    async fn get_opts(&self, p: &Path, opts: GetOptions) -> object_store::Result<GetResult> {
        if let Some(object_store::GetRange::Bounded(range)) = &opts.range {
            self.reads.lock().unwrap().push((p.clone(), range.clone()));
            let (armed, blocked) = {
                let block = self.blocked.lock().unwrap();
                (
                    block.is_some(),
                    block.as_ref().is_some_and(|(key, b)| {
                        key == p && range.start < b.end && b.start < range.end
                    }),
                )
            };
            if blocked {
                let resumed = self.resume.notified();
                tokio::pin!(resumed);
                resumed.as_mut().enable();
                self.active.fetch_add(1, Ordering::SeqCst);
                let _pending = Pending(self);
                self.started.notify_one();
                self.open_gate();
                if self.blocked.lock().unwrap().is_some() {
                    resumed.await;
                }
            } else {
                self.pass_gate(p, range).await;
            }
            // Let the speculative tasks start while the query awaits its exact vectors.
            if armed && p.as_ref().ends_with(".bfa") {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            if self.delay_docs.load(Ordering::Relaxed) && p.as_ref().ends_with("docs.bfc") {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        self.inner.get_opts(p, opts).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(paths)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

fn vector(id: u32) -> Vec<f32> {
    let mut seed = id as u64 + 1;
    (0..16)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}
fn title(id: u32) -> String {
    let mut seed = id as u64 + 1;
    (0..384)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            char::from(b'!' + (seed % 90) as u8)
        })
        .collect()
}

#[tokio::test]
async fn scattered_column_blocks_use_small_reads_and_keep_decoded_cache_and_crc_checks() {
    for compressed in [false, true] {
        let backend = Arc::new(Delayed::default());
        let store = Storage::from_backend_with_cache(
            backend.clone(),
            Path::default(),
            false,
            false,
            bf_storage::CacheConfig {
                memory_bytes: 8 << 20,
                hedge_budget: 0.0,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let mut body = Vec::new();
        let ids: Vec<_> = (0..BLOCK_ROWS as u64)
            .map(|n| Some(Value::from(n * 7 + 3)))
            .collect();
        let id_block = block(&mut body, &encode(&ids).unwrap());
        body.resize(1 << 20, 0);
        let titles: Vec<_> = (0..BLOCK_ROWS as u32)
            .map(|n| (n != 1).then(|| Value::from(title(n))))
            .collect();
        let raw = encode(&titles).unwrap();
        let mut title_block = block(
            &mut body,
            &if compressed {
                zstd::bulk::compress(&raw, 3).unwrap()
            } else {
                raw.clone()
            },
        );
        title_block.uncompressed_length = compressed.then_some(raw.len());
        // Keep the directory's lookbehind clear of both selected data blocks.
        body.resize(3 << 20, 0);
        let dir = Directory {
            columns: BTreeMap::from([
                (
                    "id".into(),
                    Column {
                        compressed: false,
                        blocks: vec![id_block],
                        vector: None,
                        vector_i8: false,
                    },
                ),
                (
                    "title".into(),
                    Column {
                        compressed,
                        blocks: vec![title_block.clone()],
                        vector: None,
                        vector_i8: false,
                    },
                ),
            ]),
            ..Default::default()
        };
        let (bytes, meta) = finish(body, &dir).unwrap();
        let file = put_file(&store, "docs.bfc".into(), bytes.clone(), meta)
            .await
            .unwrap();
        let segment = Segment {
            id: "s".into(),
            wal_start: 0,
            wal_end: 1,
            row_count: BLOCK_ROWS as u32,
            schema: Default::default(),
            files: BTreeMap::from([("docs".into(), file.clone())]),
            live: file,
            live_generation: 0,
            consecutive_ids_from: None,
        };
        let context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(8 << 20, 1)));
        read_cache::scope(
            context.clone(),
            directory(&ObjectReader::new(&store, &segment.files["docs"])),
        )
        .await
        .unwrap();
        backend.reads.lock().unwrap().clear();
        let rows = RoaringBitmap::from_iter([1, 255]);
        let columns = std::collections::BTreeSet::from(["title".into()]);
        let got = read_cache::scope(
            context.clone(),
            hydrated_rows(&store, &segment, &rows, &columns),
        )
        .await
        .unwrap();
        assert_eq!(
            got[&1],
            Document::from_iter([("id".into(), Value::from(10))])
        );
        assert_eq!(got[&255]["id"], Value::from(255 * 7 + 3));
        assert_eq!(got[&255]["title"], titles[255].clone().unwrap());
        {
            let reads = backend.reads.lock().unwrap();
            assert!(!reads.is_empty());
            let attributes: Vec<_> = reads
                .iter()
                .filter(|(_, r)| {
                    r.start < title_block.offset + title_block.length + 24
                        && title_block.offset + 24 < r.end
                })
                .collect();
            assert!(!attributes.is_empty());
            assert!(
                attributes.iter().all(|(_, r)| r.end - r.start <= 128 << 10),
                "small attribute blocks must not fetch 1 MiB"
            );
            assert!(attributes.iter().map(|(_, r)| r.end - r.start).sum::<u64>() < 256 << 10);
        }
        backend.reads.lock().unwrap().clear();
        let warm = read_cache::scope(context, hydrated_rows(&store, &segment, &rows, &columns))
            .await
            .unwrap();
        assert_eq!(got, warm);
        assert!(backend.reads.lock().unwrap().is_empty());

        // A new immutable object cannot reuse the decoded block, and still checks its CRC.
        let mut bad = bytes;
        bad[title_block.offset as usize] ^= 1;
        let mut corrupt_segment = segment;
        corrupt_segment.files.insert(
            "docs".into(),
            put_file(&store, "corrupt.bfc".into(), bad, meta)
                .await
                .unwrap(),
        );
        assert!(
            hydrated_rows(&store, &corrupt_segment, &rows, &columns)
                .await
                .is_err()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn staged_reranks_bound_attribute_prefetch_to_exact_early_winners() {
    let parent = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
    std::fs::create_dir_all(&parent).unwrap();
    let work = tempfile::Builder::new()
        .prefix("staged-hydration-")
        .tempdir_in(parent)
        .unwrap();
    let backend = Arc::new(Delayed::default());
    let store = Storage::from_backend_with_cache(
        backend.clone(),
        Path::default(),
        false,
        false,
        bf_storage::CacheConfig {
            memory_bytes: 16 << 20,
            disk_bytes: 32 << 20,
            block_size: 4096,
            max_coalesce_blocks: 256,
            disk_dir: Some(work.path().join("cache")),
            namespace: Some(uuid::Uuid::new_v4().to_string()),
            hedge_budget: 0.0,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let engine = crate::Engine::with_config(
        store.clone(),
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            query_concurrency: 1,
            ..Default::default()
        },
    );
    let rows: Vec<_> = (0..100_000u32)
        .map(|id| {
            serde_json::json!({
                "id":id, "vector":vector(id), "title":title(id)
            })
        })
        .collect();
    engine
        .write(
            "t",
            serde_json::from_value(serde_json::json!({
                "distance_metric":"euclidean_squared", "upsert_rows":rows
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    engine.index_namespace("t", true).await.unwrap();
    engine
        .recluster(
            "t",
            &crate::ReclusterOptions {
                attribute: "vector".into(),
                cells: 4,
                cluster_rows: 32,
                max_slab_rows: 1024,
                scratch: work.path().join("build"),
            },
        )
        .await
        .unwrap();
    let request: bf_types::QueryRequest = serde_json::from_value(serde_json::json!({
        "rank_by":["vector","ANN",vector(1007)], "top_k":1, "include_attributes":["title"]
    }))
    .unwrap();
    let expected = engine
        .query("t", request.clone())
        .await
        .unwrap()
        .result
        .rows
        .unwrap();
    assert_eq!(expected[0]["id"], 1007);
    let (_, manifest) = bf_wal::Wal::new(store.clone(), "t")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    let set = &manifest.ann_tiers["vector"][0];
    let dir = bf_vector::Directory::decode(&store.get(&set.dir.key).await.unwrap()).unwrap();
    let mut vector_ends: BTreeMap<usize, u64> = BTreeMap::new();
    for entry in dir.entries() {
        vector_ends
            .entry(entry.segment)
            .and_modify(|end| *end = (*end).max(entry.vectors_range().end))
            .or_insert(entry.vectors_range().end);
    }
    let context = read_cache::ReadContext::new(engine.0.read_cache.clone());
    // Start provisioning independently of the first query's plan.
    read_cache::scope(context.clone(), async {
        crate::local_ann::observe(
            &store,
            set,
            dir.dims(),
            dir.entries().len() as u64,
            "vector",
            &|| crate::local_ann::hydration_extras(set, &manifest.segments),
        );
    })
    .await;
    let mut coverage: Vec<bool> = Vec::new();
    let ready = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            coverage = read_cache::scope(context.clone(), async {
                vector_ends
                    .iter()
                    .map(|(&i, &end)| crate::local_ann::covers(&dir.segments()[i].key, 0..end))
                    .collect()
            })
            .await;
            if coverage.iter().all(|v| *v) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await;
    assert!(ready.is_ok(), "stage coverage: {coverage:?}");
    // Retain a manifest-confirmed snapshot after provisioning, so the measured query
    // exercises cold staged speculation rather than the initial snapshot-warming path.
    engine.drop_caches().await;
    engine.query("t", request.clone()).await.unwrap();
    assert!(
        engine
            .0
            .read_cache
            .staging
            .as_ref()
            .unwrap()
            .snapshot("", "t", "vector")
            .is_some()
    );
    let segment = &manifest.segments[0];
    let docs = &segment.files["docs"];
    let directory = directory(&ObjectReader::new(&store, docs)).await.unwrap();
    let id = &directory.columns["id"].blocks[1007 / BLOCK_ROWS];
    let metadata = docs.size.saturating_sub(docs.metadata_len.max(65536));
    engine.drop_caches().await;
    backend.reads.lock().unwrap().clear();
    backend.delay_docs.store(true, Ordering::Relaxed);
    let got = engine
        .query("t", request.clone())
        .await
        .unwrap()
        .result
        .rows
        .unwrap();
    assert_eq!(got, expected);
    {
        let reads = backend.reads.lock().unwrap();
        let docs_reads: Vec<_> = reads
            .iter()
            .filter(|(path, _)| path.as_ref() == docs.key)
            .collect();
        assert!(!docs_reads.is_empty(), "the winning column is not staged");
        let mut blocks = std::collections::BTreeSet::new();
        for (_, range) in docs_reads {
            if range.end > metadata + 24 || range.start < id.offset + id.length + 24 {
                continue;
            }
            // Ignore the small alignment overlap with adjacent blocks; the main extent
            // identifies the column block that caused this GET.
            if let Some((i, _)) = directory.columns["title"]
                .blocks
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    (
                        i,
                        range
                            .end
                            .min(b.offset + b.length + 24)
                            .saturating_sub(range.start.max(b.offset + 24)),
                    )
                })
                .filter(|(_, overlap)| *overlap > 0)
                .max_by_key(|(_, overlap)| *overlap)
            {
                blocks.insert(i);
            }
        }
        assert!(blocks.contains(&(1007 / BLOCK_ROWS)));
        assert!(
            blocks.len() <= 2,
            "at most one exact early winner, plus the final winner: {blocks:?}"
        );
        assert!(
            !reads
                .iter()
                .any(|(path, _)| path.as_ref().contains("/slabs/")),
            "exact vectors must come from the local stage"
        );
    }
    // Cancellation must reach both the final hydration and nested exact-prefix tasks.
    engine.drop_caches().await;
    *backend.blocked.lock().unwrap() = Some((Path::from(docs.key.as_str()), 0..docs.size + 24));
    let release = Release(backend.clone());
    let permits = engine.0.queries.available_permits();
    let (reader, query_request) = (engine.clone(), request.clone());
    let query = tokio::spawn(async move { reader.query("t", query_request).await });
    tokio::time::timeout(Duration::from_secs(10), backend.started.notified())
        .await
        .unwrap();
    query.abort();
    assert!(query.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(10), async {
        while backend.active.load(Ordering::SeqCst) != 0
            || engine.0.queries.available_permits() != permits
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("cancelled hydration retained a read or query permit");
    drop(release);
    // Removing the stage retains the remote speculation path and identical results.
    engine
        .0
        .read_cache
        .staging
        .as_ref()
        .unwrap()
        .remove_namespace("", "t");
    engine.drop_caches().await;
    let remote = engine
        .query("t", request)
        .await
        .unwrap()
        .result
        .rows
        .unwrap();
    assert_eq!(remote, expected);
    assert!(engine.shutdown(Duration::from_secs(5)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stalled_nonwinning_projection_is_canceled_after_winner_hydration() {
    let backend = Arc::new(Delayed::default());
    let store = Storage::from_backend_with_cache(
        backend.clone(),
        Path::default(),
        false,
        false,
        bf_storage::CacheConfig {
            memory_bytes: 16 << 20,
            block_size: 512,
            max_coalesce_blocks: 8,
            hedge_budget: 0.0,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let engine = crate::Engine::with_config(
        store.clone(),
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            ..Default::default()
        },
    );
    let rows: Vec<_> = (0..4096u32)
        .map(|id| serde_json::json!({"id":id,"vector":vector(id),"title":title(id)}))
        .collect();
    engine
        .write(
            "t",
            serde_json::from_value(serde_json::json!({
                "distance_metric":"euclidean_squared", "upsert_rows":rows
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    engine.index_namespace("t", true).await.unwrap();
    let (_, manifest) = bf_wal::Wal::new(store.clone(), "t")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.segments.len(), 1);
    let docs = &manifest.segments[0].files["docs"];
    let directory = directory(&ObjectReader::new(&store, docs)).await.unwrap();
    let path = Path::from(docs.key.as_str());

    let mut chosen = None;
    // Each query runs twice. The first, ungated, gives the expected rows and so the winners. The
    // second holds the winners' block reads at the gate while speculation issues its own, and
    // waits for the event it means: speculation's read of a nonwinning block (bounded, so a
    // missing read fails the test instead of hanging it). Only then does it open the gate.
    for q in [0, 1007, 2049, 3011] {
        engine.drop_caches().await;
        let request: bf_types::QueryRequest = serde_json::from_value(serde_json::json!({
            "rank_by":["vector","ANN",vector(q)],"top_k":10,"include_attributes":["title"]
        }))
        .unwrap();
        let expected = engine
            .query("t", request.clone())
            .await
            .unwrap()
            .result
            .rows
            .unwrap();
        let winners: std::collections::BTreeSet<_> = expected
            .iter()
            .map(|r| r["id"].as_u64().unwrap() as usize / BLOCK_ROWS)
            .collect();
        let held: Vec<Range<u64>> = directory
            .columns
            .values()
            .flat_map(|c| winners.iter().filter_map(|n| c.blocks.get(*n)))
            .map(|b| b.offset..b.offset + b.length)
            .collect();
        // A block the planner may fetch for speculation but no winning row uses: an interior
        // 512-byte cache block of a title block, excluding the footer read's 64 KiB lookbehind
        // and far enough from the winners that coalescing cannot make its GET necessary for one.
        let candidates: Vec<_> = directory.columns["title"]
            .blocks
            .iter()
            .enumerate()
            .filter(|(n, b)| {
                !winners.contains(n) && b.offset + b.length < docs.size.saturating_sub(65536)
            })
            .map(|(_, b)| {
                assert!(b.length > 8192);
                let middle = (b.offset + b.length / 2) / 512 * 512;
                middle + 24..middle + 512 + 24
            })
            .collect();
        speculation_slot_free(&engine).await;
        engine.drop_caches().await;
        backend.reads.lock().unwrap().clear();
        backend.close_gate(path.clone(), held.clone());
        let reader = engine.clone();
        let second = request.clone();
        let query = tokio::spawn(async move { reader.query("t", second).await });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let read = loop {
            let found = {
                let reads = backend.reads.lock().unwrap();
                candidates.iter().find(|range| {
                    reads
                        .iter()
                        .any(|(p, r)| *p == path && r.start < range.end && range.start < r.end)
                })
            };
            if let Some(range) = found {
                break Some(range.clone());
            }
            if tokio::time::Instant::now() >= deadline || query.is_finished() {
                break None;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        backend.open_gate();
        query.await.unwrap().unwrap();
        if let Some(range) = read {
            chosen = Some((request, expected, range, held));
            break;
        }
    }
    let (request, expected, range, held) =
        chosen.expect("fixture must exercise nonwinning speculation");
    speculation_slot_free(&engine).await;
    engine.drop_caches().await;
    // The winners' reads wait until the blocked speculative read has started, so the query cannot
    // finish and abort speculation before it gets there; the test still asserts that, once the
    // winners are hydrated, the response does not wait for the stalled read.
    backend.close_gate(path.clone(), held);
    *backend.blocked.lock().unwrap() = Some((path, range));
    let _release = Release(backend.clone());
    let reader = engine.clone();
    let mut query = tokio::spawn(async move { reader.query("t", request).await });
    tokio::time::timeout(Duration::from_secs(10), backend.started.notified())
        .await
        .unwrap();
    let actual = tokio::time::timeout(Duration::from_secs(10), &mut query)
        .await
        .expect("an unneeded speculative read held the response")
        .unwrap()
        .unwrap();
    assert_eq!(actual.result.rows.unwrap(), expected);
    tokio::time::timeout(Duration::from_secs(10), async {
        while backend.canceled.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(engine.shutdown(Duration::from_secs(5)).await);
}

/// FL2: the speculation slot is released only when the speculative run's advisory tasks have
/// finished. Aborting a spawned task cannot stop a poll it is already in, so such a task outlives
/// the run: with the slot released at once, it could insert decoded blocks after the next
/// `drop_caches` (the cause of the old `stalled_nonwinning_projection` hang: the winners' blocks
/// were cached again, so speculation never issued its read), and a second speculation could start
/// while it still worked. The hook stops one advisory task mid-poll for as long as the test wants.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_speculation_slot_waits_for_its_advisory_tasks() {
    let backend = Arc::new(Delayed::default());
    let store = Storage::from_backend_with_cache(
        backend.clone(),
        Path::default(),
        false,
        false,
        bf_storage::CacheConfig {
            memory_bytes: 16 << 20,
            block_size: 512,
            max_coalesce_blocks: 8,
            hedge_budget: 0.0,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let engine = crate::Engine::with_config(
        store.clone(),
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            ..Default::default()
        },
    );
    let rows: Vec<_> = (0..4096u32)
        .map(|id| serde_json::json!({"id":id,"vector":vector(id),"title":title(id)}))
        .collect();
    engine
        .write(
            "straggler",
            serde_json::from_value(serde_json::json!({
                "distance_metric":"euclidean_squared", "upsert_rows":rows
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    engine.index_namespace("straggler", true).await.unwrap();
    let (_, manifest) = bf_wal::Wal::new(store.clone(), "straggler")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    let path = Path::from(manifest.segments[0].files["docs"].key.as_str());
    let request: bf_types::QueryRequest = serde_json::from_value(serde_json::json!({
        "rank_by":["vector","ANN",vector(7)],"top_k":10,"include_attributes":["title"]
    }))
    .unwrap();
    speculation_slot_free(&engine).await;
    engine.drop_caches().await;
    // The query's own document reads wait at the gate until the straggler exists, so the query
    // cannot end (and abort speculation) before speculation has spawned its advisory task.
    backend.close_gate(path, std::iter::once(0..u64::MAX).collect());
    let straggler = crate::ann_dir::straggler::Gate::arm("straggler/");
    // A failed assertion must not leave the stopped task holding a runtime worker.
    struct Unstick(Arc<crate::ann_dir::straggler::Gate>);
    impl Drop for Unstick {
        fn drop(&mut self) {
            self.0.release();
        }
    }
    let _unstick = Unstick(straggler.clone());
    let reader = engine.clone();
    let query = tokio::spawn(async move { reader.query("straggler", request).await });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    while !straggler.reached() {
        assert!(
            tokio::time::Instant::now() < deadline && !query.is_finished(),
            "speculation must spawn an advisory document task"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    backend.open_gate();
    query.await.unwrap().unwrap();
    // The request ended, so its speculative run is aborted and dropped; the advisory task is
    // still inside its poll. The slot must stay held for as long as it is.
    for _ in 0..40 {
        assert_eq!(
            engine.0.speculation.available_permits(),
            0,
            "the slot was released while an advisory task still ran"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    // A cache drop while the straggler is stopped: it began before the drop, so what it decodes
    // afterwards must not refill the cache (a fence, not just a wait).
    engine.drop_caches().await;
    straggler.release();
    speculation_slot_free(&engine).await;
    let docs = manifest.segments[0].files["docs"].key.as_str();
    for block in 0..16 {
        assert!(
            engine
                .0
                .read_cache
                .column(&format!("{docs}#title#{block}"))
                .is_none(),
            "a task that began before drop_caches refilled the decoded cache"
        );
    }
    assert!(engine.shutdown(Duration::from_secs(5)).await);
}

/// Waits until the engine's one speculation slot is free. A query that ends aborts its
/// speculation, but the aborted run releases the slot only at its next poll, which a loaded
/// machine can delay; a query that opens while the slot is held goes without speculation, by
/// design, and a test that needs one would wait for a read that never comes.
async fn speculation_slot_free(engine: &crate::Engine) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while engine.0.speculation.available_permits() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the previous speculation released its slot");
}

#[tokio::test]
async fn disjoint_id_ranges_read_only_the_bounds_header() {
    let backend = Arc::new(Delayed::default());
    let store = Storage::from_backend_with_cache(
        backend.clone(),
        Path::default(),
        false,
        false,
        bf_storage::CacheConfig {
            memory_bytes: 1 << 20,
            block_size: 262_144,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let schema: Schema = serde_json::from_value(serde_json::json!({"id":{"type":"uint"}})).unwrap();
    let docs: BTreeMap<Id, Document> = (100_000..200_000u64)
        .map(|id| {
            (
                Id::Uint(id),
                Document::from_iter([("id".into(), Value::from(id))]),
            )
        })
        .collect();
    let mut segment = build_with(
        &store,
        "id-bounds",
        &schema,
        bf_types::DistanceMetric::CosineDistance,
        &docs,
        BTreeMap::new(),
        1,
        1,
    )
    .await
    .unwrap();
    // IDs 100000..200000 are a consecutive run, so the build records it, and a lookup reads nothing.
    let run = segment.consecutive_ids_from.take();
    assert_eq!(run, Some(100_000));
    backend.reads.lock().unwrap().clear();
    let live = (0..segment.row_count).collect();
    let filter: Filter = serde_json::from_value(serde_json::json!(["id", "Lt", 1000])).unwrap();
    segment.consecutive_ids_from = run;
    assert!(
        filter_rows(&store, &segment, &filter, &schema, &live)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(backend.reads.lock().unwrap().is_empty());
    // A segment built before the field existed reads just the bounds header.
    segment.consecutive_ids_from = None;
    assert!(
        filter_rows(&store, &segment, &filter, &schema, &live)
            .await
            .unwrap()
            .is_empty()
    );
    let reads = backend.reads.lock().unwrap();
    assert!(!reads.is_empty());
    assert!(
        reads
            .iter()
            .all(|(path, _)| path.as_ref().ends_with("idfilter.bff")),
        "{reads:?}"
    );
    assert!(
        reads
            .iter()
            .map(|(_, range)| range.end - range.start)
            .sum::<u64>()
            < 32_768,
        "{reads:?}"
    );
}

/// A slow segment's predicate must not hold membership reads behind the complete mask wave.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_matching_segment_starts_memberships_before_a_slow_predicate_finishes() {
    let backend = Arc::new(Delayed::default());
    let store = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let config = crate::EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    };
    let writer = crate::Engine::with_config(store.clone(), config.clone());
    let vector = |id: u32| -> Vec<f32> {
        (0..16)
            .map(|d| ((u64::from(id) * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    };
    for batch in 0..2 {
        let docs: Vec<_> = (batch * 3000..(batch + 1) * 3000)
            .map(|id| serde_json::json!({"id":id,"vector":vector(id),"tag":id % 2}))
            .collect();
        writer
            .write(
                "mask-progress",
                serde_json::from_value(serde_json::json!({
                    "schema":{"tag":{"type":"uint","filterable":true}},
                    "distance_metric":"cosine_distance", "upsert_rows":docs,
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        writer.index_namespace("mask-progress", true).await.unwrap();
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
    std::fs::create_dir_all(&root).unwrap();
    let scratch = tempfile::Builder::new()
        .prefix("mask-progress-")
        .tempdir_in(root)
        .unwrap();
    writer
        .recluster(
            "mask-progress",
            &crate::ReclusterOptions {
                attribute: "vector".into(),
                cells: 2,
                cluster_rows: 100,
                max_slab_rows: 3000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
    let (_, manifest) = bf_wal::Wal::new(store, "mask-progress")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.segments.len(), 2);
    let slow = &manifest.segments[1].files["filters"];
    let storage = Storage::from_backend(backend.clone(), Path::default(), true, false)
        .await
        .unwrap();
    let reader = crate::Engine::with_config(storage, config);
    backend.reads.lock().unwrap().clear();
    *backend.blocked.lock().unwrap() = Some((Path::from(slow.key.as_str()), 0..slow.size));
    let release = Release(backend.clone());
    let query = tokio::spawn(async move {
        reader
            .query(
                "mask-progress",
                serde_json::from_value(serde_json::json!({
                    "rank_by":["vector","ANN",vector(123)],"filters":["tag","Eq",1],"top_k":10,
                }))
                .unwrap(),
            )
            .await
            .unwrap()
    });
    tokio::time::timeout(Duration::from_secs(5), backend.started.notified())
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if backend
                .reads
                .lock()
                .unwrap()
                .iter()
                .any(|(p, _)| p.as_ref().ends_with(".rows-v1.bfr"))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("memberships waited for the blocked predicate despite another segment matching");
    assert!(
        !query.is_finished(),
        "the complete predicate still needs its slow segment"
    );
    drop(release);
    let result = tokio::time::timeout(Duration::from_secs(10), query)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result.result.rows.unwrap().len(), 10);
}

/// Remote streamed scans start their leaf reads while the WAL tail is checked (Round C33). The
/// query's own scan must attach to those flights: no object range is read twice, and a tail that
/// overwrites and deletes the nearest rows gives the same answer as indexing that tail.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn speculative_leaf_reads_never_duplicate_and_tail_shadowing_keeps_results() {
    let parent = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
    std::fs::create_dir_all(&parent).unwrap();
    let work = tempfile::Builder::new()
        .prefix("speculative-leaves-")
        .tempdir_in(parent)
        .unwrap();
    let backend = Arc::new(Delayed::default());
    let store = Storage::from_backend_with_cache(
        backend.clone(),
        Path::default(),
        false,
        false,
        bf_storage::CacheConfig {
            memory_bytes: 64 << 20,
            disk_bytes: 0,
            block_size: 4096,
            max_coalesce_blocks: 256,
            namespace: Some(uuid::Uuid::new_v4().to_string()),
            hedge_budget: 0.0,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let engine = crate::Engine::with_config(
        store.clone(),
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            query_concurrency: 1,
            ..Default::default()
        },
    );
    let rows: Vec<_> = (0..100_000u32)
        .map(|id| serde_json::json!({"id":id, "vector":vector(id)}))
        .collect();
    engine
        .write(
            "t",
            serde_json::from_value(serde_json::json!({
                "distance_metric":"euclidean_squared", "upsert_rows":rows
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    engine.index_namespace("t", true).await.unwrap();
    engine
        .recluster(
            "t",
            &crate::ReclusterOptions {
                attribute: "vector".into(),
                cells: 4,
                cluster_rows: 32,
                max_slab_rows: 1024,
                scratch: work.path().join("build"),
            },
        )
        .await
        .unwrap();
    let request: bf_types::QueryRequest = serde_json::from_value(serde_json::json!({
        "rank_by":["vector","ANN",vector(1007)], "top_k":10
    }))
    .unwrap();
    let ids = |rows: Vec<serde_json::Map<String, serde_json::Value>>| -> Vec<u64> {
        rows.iter().map(|r| r["id"].as_u64().unwrap()).collect()
    };
    let cold = |backend: &Arc<Delayed>| backend.reads.lock().unwrap().clear();
    // Untailed: every ranged read of one query is distinct.
    engine.drop_caches().await;
    cold(&backend);
    let before = ids(engine
        .query("t", request.clone())
        .await
        .unwrap()
        .result
        .rows
        .unwrap());
    assert_eq!(before[0], 1007);
    let duplicates = |backend: &Arc<Delayed>| {
        let reads = backend.reads.lock().unwrap();
        let mut seen = std::collections::BTreeSet::new();
        reads
            .iter()
            .filter(|r| {
                r.0.as_ref().contains("ann") && !seen.insert((r.0.to_string(), r.1.start, r.1.end))
            })
            .count()
    };
    assert_eq!(duplicates(&backend), 0, "an ANN range was read twice");
    // A tail overwrites the nearest row with a far vector, deletes the second, and adds a
    // row that lands exactly on the query.
    engine
        .write(
            "t",
            serde_json::from_value(serde_json::json!({
                "upsert_rows":[
                    {"id":1007, "vector":vec![9.0f32; 16]},
                    {"id":500_000, "vector":vector(1007)},
                ],
                "deletes":[before[1]],
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    engine.drop_caches().await;
    cold(&backend);
    let tailed = ids(engine
        .query("t", request.clone())
        .await
        .unwrap()
        .result
        .rows
        .unwrap());
    assert_eq!(
        duplicates(&backend),
        0,
        "an ANN range was read twice with a tail"
    );
    assert_eq!(tailed[0], 500_000);
    assert!(!tailed.contains(&1007) && !tailed.contains(&before[1]));
    engine.index_namespace("t", true).await.unwrap();
    engine.drop_caches().await;
    let indexed = ids(engine
        .query("t", request)
        .await
        .unwrap()
        .result
        .rows
        .unwrap());
    assert_eq!(tailed, indexed);
    assert!(engine.shutdown(Duration::from_secs(5)).await);
}

fn mixed(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
/// Row `id` of the filter-hydration tests: every attribute type, each missing for some rows.
fn typed_row(id: u64, version: u64) -> Value {
    let h = |salt: u64| mixed(id ^ salt.wrapping_mul(0x2545f4914f6cdd1d) ^ (version << 56));
    let mut row =
        serde_json::json!({"id": id, "vector": vector(id as u32 + 1000 * version as u32)});
    let map = row.as_object_mut().unwrap();
    if h(1) % 5 != 0 {
        map.insert("u".into(), Value::from(h(2) % 7));
    }
    if h(3) % 5 != 0 {
        map.insert("s".into(), Value::from(format!("name-{}", h(4) % 9)));
    }
    if h(5) % 5 != 0 {
        map.insert(
            "f".into(),
            serde_json::json!([0.5, 1.0, -2.25, 1e300][h(6) as usize % 4]),
        );
    }
    if h(7) % 5 != 0 {
        map.insert("b".into(), Value::from(h(8) % 2 == 0));
    }
    if h(9) % 5 != 0 {
        let tags: Vec<_> = (0..1 + h(10) % 3)
            .map(|i| format!("t{}", (h(11) + i) % 4))
            .collect();
        map.insert("tags".into(), serde_json::json!(tags));
    }
    if h(12) % 5 != 0 {
        map.insert(
            "d".into(),
            Value::from(format!("2026-01-0{}T00:00:00.000000000Z", 1 + h(13) % 9)),
        );
    }
    if h(14) % 2 == 0 {
        map.insert("plain".into(), Value::from(format!("p{}", h(15) % 5)));
    }
    row
}
const TYPED_SCHEMA: &str = r#"{"u":{"type":"uint","filterable":true},"s":{"type":"string","filterable":true},
    "f":{"type":"float","filterable":true},"b":{"type":"bool","filterable":true},
    "tags":{"type":"[]string","filterable":true},"d":{"type":"datetime","filterable":true},
    "plain":{"type":"string","filterable":false}}"#;

/// Returned attributes the filter step decoded come from its dictionaries without opening the
/// document object, and give exactly the document path's values: every type, missing values,
/// arrays, any returned set, and any row subset (seeded random draws).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filter_dictionaries_hydrate_exactly_what_the_document_path_reads() {
    let backend = Arc::new(Delayed::default());
    let store = Storage::from_backend(backend.clone(), Path::default(), false, false)
        .await
        .unwrap();
    let writer = crate::Engine::with_config(
        store.clone(),
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            ..Default::default()
        },
    );
    let rows: Vec<_> = (0..700).map(|id| typed_row(id, 0)).collect();
    writer
        .write(
            "typed",
            serde_json::from_value(serde_json::json!({
                "schema": serde_json::from_str::<Value>(TYPED_SCHEMA).unwrap(),
                "distance_metric":"cosine_distance", "upsert_rows": rows,
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    writer.index_namespace("typed", true).await.unwrap();
    let (_, manifest) = bf_wal::Wal::new(store.clone(), "typed")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    let segment = &manifest.segments[0];
    let docs_key = Path::from(segment.files["docs"].key.as_str());
    let context =
        read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(64 << 20, 1)));
    let names = ["id", "u", "s", "f", "b", "tags", "d", "plain", "vector"];
    let (mut from_filters, mut checked) = (0, 0);
    for case in 0..300u64 {
        let h = |salt: u64| mixed(case.wrapping_mul(1_000_003) ^ salt);
        let wanted: std::collections::BTreeSet<String> = names
            .iter()
            .enumerate()
            .filter(|(i, _)| h(*i as u64) % 2 == 0)
            .map(|(_, n)| n.to_string())
            .collect();
        let picked = RoaringBitmap::from_iter(
            (0..1 + h(99) % 20).map(|i| (mixed(h(100) ^ i) % u64::from(segment.row_count)) as u32),
        );
        // Warm every dictionary like a filter on each attribute would, in half the cases.
        let warm = case % 2 == 0;
        let cold_context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(64 << 20, 1)));
        let context = if warm { context.clone() } else { cold_context };
        if warm {
            for filter in [
                serde_json::json!(["u", "Gte", 0]),
                serde_json::json!(["s", "Gte", ""]),
                serde_json::json!(["f", "Gte", -1e301]),
                serde_json::json!(["b", "NotEq", true]),
                serde_json::json!(["tags", "Contains", "t0"]),
                serde_json::json!(["d", "Gte", "2000-01-01T00:00:00Z"]),
            ] {
                let filter: Filter = serde_json::from_value(filter).unwrap();
                read_cache::scope(
                    context.clone(),
                    filter_live(&store, segment, &filter, &manifest.schema),
                )
                .await
                .unwrap();
            }
        }
        backend.reads.lock().unwrap().clear();
        let fast = read_cache::scope(
            context.clone(),
            projected_rows_from(&store, segment, &picked, Some(&wanted), false, true),
        )
        .await
        .unwrap();
        let docs_reads = backend
            .reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(p, _)| *p == docs_key)
            .count();
        let general = read_cache::scope(
            context,
            projected_rows_from(&store, segment, &picked, Some(&wanted), false, false),
        )
        .await
        .unwrap();
        assert_eq!(fast, general, "case {case}: {wanted:?} rows {picked:?}");
        let covered = wanted.iter().all(|n| n != "plain" && n != "vector");
        if warm && covered && !wanted.is_empty() {
            assert_eq!(
                docs_reads, 0,
                "case {case}: {wanted:?} still read the document object"
            );
            from_filters += 1;
        }
        checked += 1;
    }
    assert!(from_filters > 10 && checked == 300);
}

/// Through the engine: filtered ANN and scalar queries return the values the oracle holds, a WAL
/// tail's newer version (and its delete) overrides the segment's, and a non-filterable attribute
/// beside filterable ones is still returned.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_queries_return_dictionary_values_and_tail_overrides() {
    let store = Storage::from_backend(
        Arc::new(object_store::memory::InMemory::new()),
        Path::default(),
        false,
        false,
    )
    .await
    .unwrap();
    let engine = crate::Engine::with_config(
        store,
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            ..Default::default()
        },
    );
    let mut oracle: BTreeMap<u64, Value> = BTreeMap::new();
    let rows: Vec<_> = (0..400).map(|id| typed_row(id, 0)).collect();
    for r in &rows {
        oracle.insert(r["id"].as_u64().unwrap(), r.clone());
    }
    engine
        .write(
            "typed",
            serde_json::from_value(serde_json::json!({
                "schema": serde_json::from_str::<Value>(TYPED_SCHEMA).unwrap(),
                "distance_metric":"cosine_distance", "upsert_rows": rows,
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    engine.index_namespace("typed", true).await.unwrap();
    // The tail: new versions of some rows (values change, some vanish) and deletes.
    let newer: Vec<_> = (0..400).step_by(7).map(|id| typed_row(id, 1)).collect();
    for r in &newer {
        oracle.insert(r["id"].as_u64().unwrap(), r.clone());
    }
    let gone: Vec<u64> = (3..400).step_by(11).filter(|id| id % 7 != 0).collect();
    for id in &gone {
        oracle.remove(id);
    }
    engine
        .write(
            "typed",
            serde_json::from_value(serde_json::json!({"upsert_rows": newer, "deletes": gone}))
                .unwrap(),
        )
        .await
        .unwrap();
    let same = |a: &Value, b: &Value| match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    };
    let sets: [&[&str]; 5] = [
        &["u"],
        &["u", "s", "tags"],
        &["f", "b", "d"],
        &["s", "plain"],
        &["u", "s", "f", "b", "tags", "d", "plain"],
    ];
    let filters = [
        serde_json::json!(["u", "Gte", 0]),
        serde_json::json!(["s", "In", ["name-1", "name-2", "name-3"]]),
        serde_json::json!(["Or", [["u", "Lt", 3], ["b", "Eq", true]]]),
    ];
    let mut returned = 0;
    for (n, filter) in filters.iter().enumerate() {
        for attrs in sets {
            for ann in [true, false] {
                for _ in 0..2 {
                    let mut body = serde_json::json!({
                        "filters": filter, "top_k": 12, "include_attributes": attrs,
                    });
                    if ann {
                        body["rank_by"] =
                            serde_json::json!(["vector", "ANN", vector(5 + n as u32)]);
                    } else {
                        body["rank_by"] = serde_json::json!(["id", "asc"]);
                    }
                    let got =
                        Box::pin(engine.query("typed", serde_json::from_value(body).unwrap()))
                            .await
                            .unwrap()
                            .result
                            .rows
                            .unwrap();
                    assert!(!got.is_empty());
                    for row in got {
                        let id = row["id"].as_u64().unwrap();
                        let expect = oracle
                            .get(&id)
                            .unwrap_or_else(|| panic!("deleted row {id} returned"));
                        for (k, v) in row
                            .iter()
                            .filter(|(k, _)| *k != "id" && !k.starts_with('$'))
                        {
                            assert!(attrs.contains(&k.as_str()), "unrequested {k}");
                            assert!(
                                expect.get(k).is_some_and(|e| same(e, v)),
                                "row {id} {k}: {v} vs {:?}",
                                expect.get(k)
                            );
                        }
                        for k in attrs {
                            assert_eq!(
                                row.contains_key(*k),
                                expect.get(*k).is_some(),
                                "row {id} {k}"
                            );
                        }
                        returned += 1;
                    }
                }
            }
        }
    }
    assert!(returned > 100);
}
