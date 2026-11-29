//! Round MB1: maintenance passes publish their segment replacements in batches.
use super::*;
use bf_storage::{Storage, StorageConfig};
use bf_types::WriteRequest;
use serde_json::json;
use std::time::Instant;

fn config() -> crate::EngineConfig {
    crate::EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        compaction_segments: usize::MAX,
        defer_compaction_segments: usize::MAX,
        ..Default::default()
    }
}

/// One segment per write: a forced index pass flushes each tail into its own segment.
async fn build(store: &Storage, segments: usize, rows: usize) -> Engine {
    let engine = Engine::with_config(store.clone(), config());
    for s in 0..segments {
        let write: WriteRequest = serde_json::from_value(json!({
            "schema":{"bucket":{"type":"uint","filterable":true},"text":{"type":"string","full_text_search":true}},
            "upsert_rows":(s*rows..(s+1)*rows).map(|id|json!({"id":id,"bucket":id%4,"text":format!("fish, water, and café {}",id%5)})).collect::<Vec<_>>()
        })).unwrap();
        engine.write("t", write).await.unwrap();
        engine.index_namespace("t", true).await.unwrap();
    }
    engine
}

/// Make every segment's documents and IDs legacy, and publish that as one manifest.
async fn legacy(store: &Storage, wal: &Wal) {
    let (seq, mut m) = wal.latest_manifest().await.unwrap().unwrap();
    for seg in &mut m.segments {
        segment::upgrade::make_legacy(store, seg).await.unwrap();
    }
    wal.publish_fenced(seq, m.indexer_epoch, &m).await.unwrap();
}

/// Slot and payload bytes the manifest log holds beyond a baseline.
async fn manifest_bytes(store: &Storage) -> (usize, u64) {
    let mut n = 0;
    let mut bytes = 0;
    for prefix in ["ns/t/manifest/", "ns/t/manifest-data/"] {
        for o in store.list(prefix).await.unwrap() {
            n += 1;
            bytes += o.size;
        }
    }
    (n, bytes)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "MB1 measurement; MB1_RUN must be an absolute directory under .scratch"]
async fn mb1_measure() {
    let run = std::path::PathBuf::from(std::env::var("MB1_RUN").expect("MB1_RUN"));
    assert!(run.is_absolute() && run.to_string_lossy().contains("/.scratch/"));
    let segments: usize = std::env::var("MB1_SEGMENTS").map_or(256, |v| v.parse().unwrap());
    std::fs::create_dir_all(run.join("store")).unwrap();
    let store = Storage::open(&StorageConfig {
        url: format!("file://{}", run.join("store").display()),
        ..Default::default()
    })
    .await
    .unwrap();
    let t = Instant::now();
    let engine = build(&store, segments, 20).await;
    let wal = Wal::new(store.clone(), "t").unwrap();
    legacy(&store, &wal).await;
    let (_, m) = wal.latest_manifest().await.unwrap().unwrap();
    let before = manifest_bytes(&store).await;
    eprintln!(
        "MB1 built {} segments in {:.1}s",
        m.segments.len(),
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let prober = {
        let (engine, done) = (engine.clone(), done.clone());
        tokio::spawn(async move {
            let mut ms = Vec::new();
            while !done.load(std::sync::atomic::Ordering::Acquire) {
                let q =
                    serde_json::from_value(json!({"rank_by":["text","BM25","fish"],"top_k":10}))
                        .unwrap();
                let t = Instant::now();
                engine.query("t", q).await.unwrap();
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(f64::total_cmp);
            (ms.len(), ms.get(ms.len() / 2).copied().unwrap_or(0.0))
        })
    };
    let r = engine
        .reindex(
            "t",
            &ReindexOptions {
                document_batch: std::env::var("MB1_BATCH").map_or(16, |v| v.parse().unwrap()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    done.store(true, std::sync::atomic::Ordering::Release);
    let (queries, p50) = prober.await.unwrap();
    let after = manifest_bytes(&store).await;
    let (_, m) = wal.latest_manifest().await.unwrap().unwrap();
    let mut keys: Vec<_> = m
        .segments
        .iter()
        .flat_map(|s| {
            s.files
                .iter()
                .map(move |(r, f)| format!("{}:{r}:{}", s.id, f.size))
        })
        .collect();
    keys.sort();
    println!(
        "MB1 {}",
        json!({"segments":m.segments.len(),"converted":r.converted_documents,
            "publications":r.publications,"manifest_slots_written":after.0-before.0,
            "manifest_bytes_written":after.1-before.1,"seconds":t.elapsed().as_secs_f64(),"queries_during":queries,"query_p50_ms":p50,
            "final_manifest_bytes":serde_json::to_vec(&m).unwrap().len(),
            "final_refs_hash":crc32fast::hash(keys.join("\n").as_bytes())})
    );
}

/// The indexer's text upgrade: clear each text object's manifest header, so every segment
/// needs a rewrite, then run index passes until none is pending.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "MB1 measurement; MB1_RUN must be an absolute directory under .scratch"]
async fn mb1_measure_text() {
    let run = std::path::PathBuf::from(std::env::var("MB1_RUN").expect("MB1_RUN"));
    assert!(run.is_absolute() && run.to_string_lossy().contains("/.scratch/"));
    let segments: usize = std::env::var("MB1_SEGMENTS").map_or(256, |v| v.parse().unwrap());
    std::fs::create_dir_all(run.join("store")).unwrap();
    let store = Storage::open(&StorageConfig {
        url: format!("file://{}", run.join("store").display()),
        ..Default::default()
    })
    .await
    .unwrap();
    let engine = build(&store, segments, 20).await;
    let wal = Wal::new(store.clone(), "t").unwrap();
    let (seq, mut m) = wal.latest_manifest().await.unwrap().unwrap();
    for seg in &mut m.segments {
        for (role, f) in &mut seg.files {
            if role.starts_with("fts:") {
                f.text_header = None;
            }
        }
    }
    wal.publish_fenced(seq, m.indexer_epoch, &m).await.unwrap();
    let before = manifest_bytes(&store).await;
    let t = Instant::now();
    let mut passes = 0;
    loop {
        let write: WriteRequest = serde_json::from_value(
            json!({"upsert_rows":[{"id":10_000_000 + passes,"bucket":1,"text":"fish"}]}),
        )
        .unwrap();
        engine.write("t", write).await.unwrap();
        engine.index_namespace("t", true).await.unwrap();
        passes += 1;
        let (_, m) = wal.latest_manifest().await.unwrap().unwrap();
        if !m.segments.iter().any(|s| {
            s.files
                .iter()
                .any(|(r, f)| r.starts_with("fts:") && segment::text_needs_upgrade(f))
        }) || passes > 60
        {
            break;
        }
    }
    let after = manifest_bytes(&store).await;
    println!(
        "MB1 {}",
        json!({"pass":"text","segments":segments,"index_passes":passes,
            "manifest_slots_written":after.0-before.0,"manifest_bytes_written":after.1-before.1,
            "seconds":t.elapsed().as_secs_f64()})
    );
}

async fn pending(store: &Storage, wal: &Wal) -> usize {
    let (_, m) = wal.latest_manifest().await.unwrap().unwrap();
    let mut n = 0;
    for s in &m.segments {
        n += usize::from(segment::upgrade::needs_upgrade(store, s).await.unwrap());
    }
    n
}

async fn mem() -> Storage {
    Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_document_pass_publishes_batches_and_keeps_every_other_reference() {
    let store = mem().await;
    let engine = build(&store, 40, 5).await;
    let wal = Wal::new(store.clone(), "t").unwrap();
    legacy(&store, &wal).await;
    let (_, before) = wal.latest_manifest().await.unwrap().unwrap();
    let slots = manifest_bytes(&store).await.0;
    let r = engine.reindex("t", &Default::default()).await.unwrap();
    assert_eq!(r.converted_documents, 40);
    assert_eq!(r.publications, 3, "16 + 16 + 8");
    assert_eq!(
        manifest_bytes(&store).await.0 - slots,
        6,
        "a claim and a swap each"
    );
    let (_, after) = wal.latest_manifest().await.unwrap().unwrap();
    assert_eq!(pending(&store, &wal).await, 0);
    assert_eq!(before.segments.len(), after.segments.len());
    for (b, a) in before.segments.iter().zip(&after.segments) {
        assert_eq!(b.id, a.id);
        assert_eq!(b.row_count, a.row_count);
        for (role, f) in &b.files {
            if role != "docs" && role != "ids" {
                assert_eq!(f.key, a.files[role].key, "{role} must not change");
            } else {
                assert_ne!(f.key, a.files[role].key);
            }
        }
        assert_eq!(
            b.files.keys().collect::<Vec<_>>(),
            a.files.keys().collect::<Vec<_>>()
        );
    }
    let again = engine.reindex("t", &Default::default()).await.unwrap();
    assert_eq!((again.publications, again.bytes_written), (0, 0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pass_killed_before_its_batch_publishes_recovers() {
    let store = mem().await;
    let engine = build(&store, 20, 5).await;
    let wal = Wal::new(store.clone(), "t").unwrap();
    legacy(&store, &wal).await;
    let (seq, before) = wal.latest_manifest().await.unwrap().unwrap();
    // The pass converted a batch, uploaded its objects, and died before publishing.
    let mut orphans = Vec::new();
    for seg in &before.segments[..16] {
        let c = convert_documents(&store, "t", seg).await.unwrap();
        orphans.extend(c.new.iter().map(|(_, f)| f.key.clone()));
    }
    let (now, m) = wal.latest_manifest().await.unwrap().unwrap();
    assert_eq!(now, seq, "nothing published");
    assert_eq!(
        serde_json::to_value(&m.segments).unwrap(),
        serde_json::to_value(&before.segments).unwrap()
    );
    assert_eq!(
        pending(&store, &wal).await,
        20,
        "readers still see the old set"
    );
    // The next pass redoes them all and ends.
    let r = engine.reindex("t", &Default::default()).await.unwrap();
    assert_eq!(r.converted_documents, 20);
    assert_eq!(pending(&store, &wal).await, 0);
    let (_, m) = wal.latest_manifest().await.unwrap().unwrap();
    let live: std::collections::BTreeSet<_> = m
        .segments
        .iter()
        .flat_map(|s| s.files.values().map(|f| f.key.clone()))
        .collect();
    assert!(
        orphans.iter().all(|k| !live.contains(k)),
        "orphans stay unreferenced"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_batch_survives_a_segment_replaced_before_it_publishes() {
    let store = mem().await;
    let engine = build(&store, 6, 5).await;
    let wal = Wal::new(store.clone(), "t").unwrap();
    legacy(&store, &wal).await;
    let (_, snapshot) = wal.latest_manifest().await.unwrap().unwrap();
    let mut list = Vec::new();
    for seg in &snapshot.segments[..4] {
        list.push(convert_documents(&store, "t", seg).await.unwrap());
    }
    // A concurrent publication replaced segment 0 (here, dropped it) and bumped the epoch.
    let (seq, mut m) = wal.latest_manifest().await.unwrap().unwrap();
    let gone = m.segments.remove(0);
    wal.publish_fenced(seq, m.indexer_epoch, &m).await.unwrap();
    let superseded_keys: Vec<_> = list[0].new.iter().map(|(_, f)| f.key.clone()).collect();
    let mut report = ReindexReport::default();
    engine
        .publish_batch(&wal, "t", Batch::Documents(list), &mut report)
        .await
        .unwrap();
    assert_eq!((report.converted_documents, report.superseded), (3, 1));
    for key in &superseded_keys {
        assert!(
            store.head(key).await.is_err(),
            "the superseded upload is deleted"
        );
    }
    let (_, m) = wal.latest_manifest().await.unwrap().unwrap();
    assert!(m.segments.iter().all(|s| s.id != gone.id));
    // Pass ends: the remaining legacy segments convert, and none is left behind.
    engine.reindex("t", &Default::default()).await.unwrap();
    assert_eq!(pending(&store, &wal).await, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_pass_publishes_a_partial_batch_after_the_wait() {
    let store = mem().await;
    let engine = build(&store, 5, 5).await;
    let wal = Wal::new(store.clone(), "t").unwrap();
    legacy(&store, &wal).await;
    let r = engine
        .reindex(
            "t",
            &ReindexOptions {
                batch_wait: std::time::Duration::ZERO,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!((r.converted_documents, r.publications), (5, 5));
}
