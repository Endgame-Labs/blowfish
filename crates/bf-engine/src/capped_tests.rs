use super::*;
use serde_json::json;
use std::{collections::BTreeSet, time::Duration};

async fn store() -> Storage {
    Storage::open(&bf_storage::StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap()
}

fn engine(store: Storage, cap: u64) -> Engine {
    Engine::with_config(
        store,
        EngineConfig {
            indexing: false,
            eventual_tail_bytes: cap,
            decoded_cache_bytes: 512 << 20,
            ..Default::default()
        },
    )
}

async fn write(engine: &Engine, ns: &str, value: Value) {
    engine
        .write(ns, serde_json::from_value(value).unwrap())
        .await
        .unwrap();
}

#[tokio::test]
async fn capped_reads_reuse_a_remote_checkpoint_with_a_stale_resident() {
    let store = store().await;
    let writer = engine(store.clone(), 2048);
    let reader = engine(store, 2048);
    for (ns, size) in [("over", 4096), ("under", 16)] {
        write(
            &writer,
            ns,
            json!({"schema":{"text":{"type":"string","full_text_search":true}},
                   "upsert_rows":[{"id":1,"text":"first turn","pad":"x".repeat(size)}]}),
        )
        .await;
        reader.snapshot(ns, &Consistency::Strong).await.unwrap();
        let handle = reader.handle(ns).await.unwrap();
        {
            let mut resident = handle.state.lock().await;
            assert_eq!(resident.tail_bytes > 2048, ns == "over");
            resident.refreshed = Instant::now() - Duration::from_secs(61);
        }
        let resident = handle.state.load();
        writer.index_namespace(ns, true).await.unwrap();
        write(
            &writer,
            ns,
            json!({"upsert_rows":[{"id":2,"text":"second turn","pad":"small"}]}),
        )
        .await;
        assert!(handle.wal.write_reader_copy().await.unwrap().is_some());
        let (_, root) = handle
            .wal
            .manifest_view_after(0, bf_wal::ManifestView::Reader)
            .await
            .unwrap()
            .unwrap();
        assert!(root.root);

        // A bounded replay can read a new checkpoint while the writer lock is held.
        let guard = handle.state.lock().await;
        let ordered = || {
            serde_json::from_value(json!({
                "rank_by":["id","asc"], "top_k":10, "consistency":{"level":"eventual"}
            }))
            .unwrap()
        };
        let (first, diagnostics) = tokio::time::timeout(
            Duration::from_secs(2),
            reader.query_with_diagnostics(ns, ordered()),
        )
        .await
        .expect("eventual refresh took the writer lock")
        .unwrap();
        assert_eq!(first.result.rows.unwrap().len(), 2);
        assert!(diagnostics.backend.iter().any(|op| op.stage == "snapshot"));
        drop(guard);
        assert!(Arc::ptr_eq(&resident, &handle.state.load()));

        let cached = || {
            reader
                .0
                .read_cache
                .get::<snapshot::CappedSnapshot>(ns)
                .unwrap()
        };
        let first_view = cached();
        assert!(first_view.0.indexed_through > resident.indexed_through);
        assert!(!first_view.0.root_only);
        let _refresh = handle.capped_refresh.lock().await;
        for query in [
            ordered(),
            serde_json::from_value(json!({
                "rank_by":["text","BM25","turn"], "top_k":10, "consistency":{"level":"eventual"}
            }))
            .unwrap(),
            ordered(),
        ] {
            let (response, diagnostics) = tokio::time::timeout(
                Duration::from_secs(2),
                reader.query_with_diagnostics(ns, query),
            )
            .await
            .expect("cached read queued behind a refresh")
            .unwrap();
            assert_eq!(response.result.rows.unwrap().len(), 2);
            assert!(diagnostics.backend.iter().all(|op| op.stage != "snapshot"));
            assert!(Arc::ptr_eq(&first_view, &cached()));
        }
    }
}

#[tokio::test]
async fn append_only_query_borrows_resident_documents() {
    let engine = engine(store().await, 2048);
    let ns = "append";
    write(&engine, ns, json!({"upsert_rows":[{"id":1,"pad":"first"}]})).await;
    write(
        &engine,
        ns,
        json!({"upsert_rows":[{"id":2,"pad":"x".repeat(4096)}]}),
    )
    .await;
    let handle = engine.handle(ns).await.unwrap();
    let resident = handle.state.load();
    assert!(resident.tail_bytes > engine.0.config.eventual_tail_bytes);
    for _ in 0..2 {
        let (response, diagnostics) = engine
            .query_with_diagnostics(
                ns,
                serde_json::from_value(json!({
                    "rank_by":["id","asc"], "top_k":10, "consistency":{"level":"eventual"}
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        let rows = response.result.rows.unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], 1);
        assert!(diagnostics.backend.iter().all(|op| op.stage != "snapshot"));
        let view = engine
            .0
            .read_cache
            .get::<snapshot::CappedSnapshot>(ns)
            .unwrap();
        assert!(Arc::ptr_eq(
            &view.0.docs[&Id::Uint(1)],
            &resident.docs[&Id::Uint(1)]
        ));
        assert!(Arc::ptr_eq(&resident, &handle.state.load()));
    }
}

#[tokio::test]
async fn a_small_row_prefix_at_the_scan_cap_fits_the_decoded_budget() {
    let cap = 128 << 20;
    let engine = engine(store().await, cap);
    let handle = engine.handle("small").await.unwrap();
    let mut first = entry(&[], &[]);
    // Use logical WAL sizes so this test exercises cache admission without encoding 128 MiB.
    first.batches[0].upserts = (0..650_000u64)
        .map(|id| json!({"id":id,"n":0}).as_object().unwrap().clone())
        .collect();
    let mut second = entry(&[650_000], &[]);
    second.batches[0].created_at = first.batches[0].created_at;
    {
        let mut state = handle.state.lock().await;
        state.replay_sized(1, first, cap);
        state.replay_sized(2, second, 512);
    }
    let (first, _) = engine.capped_snapshot(&handle, 60, None).await.unwrap();
    assert_eq!(first.shadowed.len(), 650_000);
    assert!(first.marks.is_empty() && first.entries.is_empty());
    assert_eq!(first.tail_bytes, cap);
    let cache = &engine.0.read_cache;
    let view = cache
        .get::<snapshot::CappedSnapshot>("small")
        .expect("fits the decoded cache");
    let replayed_bytes = view.cache_bytes(false);
    assert!(view.cache_bytes(true) < replayed_bytes);
    let (again, _) = engine.capped_snapshot(&handle, 60, None).await.unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    cache.insert("owned", replayed_bytes, view);
    assert!(cache.get::<snapshot::CappedSnapshot>("owned").is_some());
}

#[tokio::test]
async fn eventual_freshness_uses_the_wal_clock_and_bounds_the_checkpoint_by_retention() {
    let now = Instant::now();
    let state = NamespaceState {
        seq: 1,
        exists: true,
        refreshed: now,
        checkpoint_refreshed: now - Duration::from_secs(2),
        ..Default::default()
    };
    let engine = Engine::with_config(
        store().await,
        EngineConfig {
            retention: Duration::from_secs(10),
            indexing: false,
            ..Default::default()
        },
    );
    // A checkpoint older than the staleness bound is still fresh: the tail covers it.
    assert!(engine.eventual_fresh(&state, 1));
    assert!(engine.eventual_fresh(&state, 60));
    let expired_checkpoint = NamespaceState {
        checkpoint_refreshed: now - Duration::from_secs(6),
        ..state.clone()
    };
    assert!(!engine.eventual_fresh(&expired_checkpoint, 60));
    let lagging = NamespaceState {
        refreshed: now - Duration::from_secs(2),
        ..state.clone()
    };
    assert!(!engine.eventual_fresh(&lagging, 1));
    let fresh = NamespaceState {
        checkpoint_refreshed: now,
        ..state
    };
    assert!(engine.eventual_fresh(&fresh, 60));
    let stale = NamespaceState {
        refreshed: now - Duration::from_secs(6),
        ..fresh
    };
    assert!(!engine.eventual_fresh(&stale, 60));
}

fn entry(upserts: &[u64], deletes: &[u64]) -> WalEntry {
    let now = Utc::now();
    WalEntry::new(vec![WriteBatch {
        upserts: upserts
            .iter()
            .map(|id| json!({"id":id,"n":0}).as_object().unwrap().clone())
            .collect(),
        deletes: deletes.iter().map(|&id| Id::Uint(id)).collect(),
        schema: serde_json::from_value(json!({"id":{"type":"uint"},"n":{"type":"int"}})).unwrap(),
        distance_metric: DistanceMetric::default(),
        created_at: now,
        updated_at: now,
    }])
}

#[derive(Clone, Copy, Debug)]
enum Mutation {
    SegmentUpsert,
    Overwrite,
    Duplicate,
    Delete,
    DeleteByFilter,
    Schema,
    Metric,
    Recreate,
    Copy,
    Flush,
}

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Include exact entry boundaries, offsets on both sides, and caps in the middle of an entry.
async fn compare_to_replay(store: &Storage, wal: &Wal, seed: &mut u64) -> usize {
    let mut resident = NamespaceState::default();
    snapshot::catch_up_hinted(wal, &mut resident, None, store, None)
        .await
        .unwrap();
    let mut kept = 0;
    let mut caps = BTreeSet::from([0, 1, resident.tail_bytes, resident.tail_bytes + 1]);
    for entry in &resident.entries {
        caps.insert(kept + entry.bytes / 2);
        kept += entry.bytes;
        caps.extend([kept - 1, kept, kept + 1]);
    }
    for _ in 0..5 {
        caps.insert(next(seed) % (resident.tail_bytes + 1));
    }

    let mut compared = 0;
    for cap in caps {
        let mut replayed = NamespaceState::default();
        snapshot::catch_up_hinted(wal, &mut replayed, Some(cap), store, None)
            .await
            .unwrap();
        if let Some(fast) = snapshot::CappedSnapshot::from_resident(&resident, cap) {
            let view = &fast.0;
            assert_eq!(view.seq, replayed.seq, "cap {cap}");
            assert_eq!(view.manifest_seq, replayed.manifest_seq);
            assert_eq!(view.indexed_through, replayed.indexed_through);
            assert_eq!(view.tail_bytes, replayed.tail_bytes);
            assert_eq!(view.tail_since, replayed.tail_since);
            assert_eq!(view.created_at, replayed.created_at);
            assert_eq!(view.updated_at, replayed.updated_at);
            assert_eq!(view.exists, replayed.exists);
            assert_eq!(view.metric, replayed.metric);
            assert_eq!(view.schema, replayed.schema);
            assert_eq!(view.shadowed, replayed.shadowed);
            assert_eq!(view.docs, replayed.docs);
            assert_eq!(
                serde_json::to_value((&**view.segments, &*view.stats, view.text_stats.as_deref()))
                    .unwrap(),
                serde_json::to_value((
                    &**replayed.segments,
                    &*replayed.stats,
                    replayed.text_stats.as_deref()
                ))
                .unwrap(),
            );
            compared += 1;
        }
    }
    compared
}

#[tokio::test]
async fn resident_prefix_matches_wal_replay_across_mutations_and_caps() {
    let store = store().await;
    let engine = engine(store.clone(), 128 << 20);
    write(&engine, "source", json!({"upsert_rows":[{"id":0,"n":1}]})).await;
    engine.index_namespace("source", true).await.unwrap();

    let mut compared = 0;
    for mut seed in [341, 967, 1927, 6101] {
        let ns = format!("diff-{seed}");
        let wal = Wal::new(store.clone(), &ns).unwrap();
        let mut sequence = [
            Mutation::SegmentUpsert,
            Mutation::Overwrite,
            Mutation::Duplicate,
            Mutation::Delete,
            Mutation::DeleteByFilter,
            Mutation::Schema,
            Mutation::Metric,
            Mutation::Recreate,
            Mutation::Copy,
            Mutation::Flush,
        ];
        for i in (1..sequence.len()).rev() {
            let other = next(&mut seed) as usize % (i + 1);
            sequence.swap(i, other);
        }
        for (step, mutation) in sequence.into_iter().enumerate() {
            let base = (step as u64 + 1) * 100;
            let value = next(&mut seed) % 1000;
            write(&engine, &ns, json!({"upsert_rows":[{"id":base,"n":value}]})).await;
            engine.index_namespace(&ns, true).await.unwrap();
            let n = 2 + next(&mut seed) % 3;
            for i in 1..=n {
                write(
                    &engine,
                    &ns,
                    json!({"upsert_rows":[{"id":base+i,"n":value+i}]}),
                )
                .await;
            }
            let handle = engine.handle(&ns).await.unwrap();
            let before = handle.state.load();
            let cap = before.tail_bytes;
            assert_eq!(before.entries.len(), n as usize);
            assert!(!before.docs.contains_key(&Id::Uint(base)));
            compared += compare_to_replay(&store, &wal, &mut seed).await;

            match mutation {
                Mutation::SegmentUpsert | Mutation::Overwrite => {
                    let id = if matches!(mutation, Mutation::SegmentUpsert) {
                        base
                    } else {
                        base + 1
                    };
                    write(
                        &engine,
                        &ns,
                        json!({"upsert_rows":[{"id":id,"n":value+10}]}),
                    )
                    .await;
                }
                Mutation::Duplicate => {
                    // Two grouped batches both name the same new ID, even if a single client
                    // request would coalesce duplicate rows before committing.
                    let mut duplicate = entry(&[base + 50], &[]);
                    duplicate.batches[0].created_at = before.created_at;
                    duplicate.batches[0].schema = before.schema.clone();
                    duplicate.batches[0].distance_metric = before.metric;
                    let mut second = duplicate.batches[0].clone();
                    second.upserts[0].insert("n".into(), json!(1));
                    duplicate.batches.push(second);
                    assert_ne!(
                        wal.append(before.seq + 1, &duplicate).await.unwrap(),
                        CreateResult::Conflict
                    );
                    engine.snapshot(&ns, &Consistency::Strong).await.unwrap();
                }
                Mutation::Delete => write(&engine, &ns, json!({"deletes":[base]})).await,
                Mutation::DeleteByFilter => {
                    write(&engine, &ns, json!({"delete_by_filter":["id","Eq",base+1]})).await;
                }
                Mutation::Schema => {
                    write(&engine, &ns, json!({"schema":{"n":{"drop":true}}})).await;
                }
                Mutation::Metric => {
                    let new = match before.metric {
                        DistanceMetric::CosineDistance => DistanceMetric::EuclideanSquared,
                        DistanceMetric::EuclideanSquared => DistanceMetric::CosineDistance,
                    };
                    write(
                        &engine,
                        &ns,
                        json!({"distance_metric":new,"upsert_rows":[{"id":base+50}]}),
                    )
                    .await;
                }
                Mutation::Recreate => {
                    engine.delete_namespace(&ns).await.unwrap();
                    write(
                        &engine,
                        &ns,
                        json!({"upsert_rows":[{"id":base+50,"n":value}]}),
                    )
                    .await;
                }
                Mutation::Copy => {
                    engine.delete_namespace(&ns).await.unwrap();
                    write(
                        &engine,
                        &ns,
                        json!({"copy_from_namespace":{"source_namespace":"source"}}),
                    )
                    .await;
                    assert!(handle.state.load().entries.iter().any(|entry| entry.copy));
                }
                Mutation::Flush => {
                    engine.index_namespace(&ns, true).await.unwrap();
                }
            }

            assert_eq!(
                snapshot::CappedSnapshot::from_resident(&handle.state.load(), cap).is_some(),
                matches!(mutation, Mutation::SegmentUpsert),
                "{ns}, step {step}, {mutation:?}"
            );
            compared += compare_to_replay(&store, &wal, &mut seed).await;
            write(
                &engine,
                &ns,
                json!({"upsert_rows":[{"id":base+51,"n":value+1}]}),
            )
            .await;
            compared += compare_to_replay(&store, &wal, &mut seed).await;
        }
    }
    assert!(
        compared >= 400,
        "only {compared} resident prefixes were compared"
    );
}

/// A flush through the indexer (overwrite and delete in the flushed batch) leaves the manifest's
/// text statistics equal to the per-document oracle over the live documents.
#[tokio::test]
async fn indexer_flush_statistics_match_the_per_document_oracle() {
    let engine = engine(store().await, 2048);
    let words = [
        "red", "fox", "jumps", "lazy", "dog", "Foxes", "running", "a",
    ];
    let text = |i: usize| {
        (0..1 + i % 5)
            .map(|k| words[(i * 3 + k * 5) % words.len()])
            .collect::<Vec<_>>()
            .join(" ")
    };
    let rows: Vec<Value> = (0..120)
        .map(|i| json!({"id": i, "text": text(i), "n": i}))
        .collect();
    write(
        &engine,
        "o",
        json!({"schema":{"text":{"type":"string","full_text_search":true}},"upsert_rows":rows}),
    )
    .await;
    engine.index_namespace("o", true).await.unwrap();
    let overwrites: Vec<Value> = (0..20)
        .map(|i| json!({"id": i * 2, "text": text(i + 1000), "n": i}))
        .chain([json!({"id": 500, "text": "brand new fox"})])
        .collect();
    write(
        &engine,
        "o",
        json!({"upsert_rows":overwrites,"deletes":[1, 3, 5, 99]}),
    )
    .await;
    engine.index_namespace("o", true).await.unwrap();
    let (state, _) = engine.snapshot("o", &Consistency::Strong).await.unwrap();
    assert!(state.docs.is_empty(), "the flush covered the whole tail");
    let schema = state.schema.clone();
    let mut want = bf_wal::NamespaceStats::default();
    for i in 0..120usize {
        let live = ![1, 3, 5, 99].contains(&i);
        let doc: bf_types::Document = if i < 40 && i % 2 == 0 {
            serde_json::from_value(json!({"text": text(i / 2 + 1000)})).unwrap()
        } else {
            serde_json::from_value(json!({"text": text(i)})).unwrap()
        };
        if live {
            text::tests::adjust_reference(&mut want, &doc, &schema, true);
        }
    }
    let extra: bf_types::Document =
        serde_json::from_value(json!({"text": "brand new fox"})).unwrap();
    text::tests::adjust_reference(&mut want, &extra, &schema, true);
    let got = text::full_stats(&engine.0.store, &state).await.unwrap();
    assert!(!got.text.is_empty());
    assert_eq!(
        serde_json::to_string(&got.text).unwrap(),
        serde_json::to_string(&want.text).unwrap()
    );
    assert_eq!(state.stats.rows, 117);
}

/// Metadata's tail-byte cache keeps no reference to the tail: its documents are freed as soon as
/// the snapshot is, and an index pass changes the key.
#[tokio::test]
async fn tail_byte_cache_holds_no_tail_reference() {
    let engine = engine(store().await, 2048);
    write(
        &engine,
        "t",
        json!({"upsert_rows":[{"id":1,"v":"a"},{"id":2,"v":"b"}]}),
    )
    .await;
    let (s, _) = engine.snapshot("t", &Consistency::Strong).await.unwrap();
    let doc = s.docs.values().next().unwrap().clone();
    drop(s);
    let before = Arc::strong_count(&doc);
    engine.metadata("t").await.unwrap();
    let handle = engine.handle("t").await.unwrap();
    let key = handle.tail_json.cached_key().expect("counted");
    // The resident state holds one reference; the cache adds none.
    assert_eq!(Arc::strong_count(&doc), before);
    engine.index_namespace("t", true).await.unwrap();
    engine.metadata("t").await.unwrap();
    assert_ne!(handle.tail_json.cached_key(), Some(key));
}
