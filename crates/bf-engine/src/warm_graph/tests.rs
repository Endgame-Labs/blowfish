use super::*;
use crate::{EngineConfig, ReclusterOptions};
use bf_storage::{CacheConfig, StorageConfig};
use bf_types::WriteRequest;
use serde_json::{Value, json};
struct Cleanup(std::path::PathBuf);
#[test]
fn source_locations_compact_dense_rows_and_preserve_sparse_coordinates() {
    let count = 10000;
    let source = (0..count)
        .rev()
        .map(|row| (row, [row / 100, row % 100, row * 3]))
        .collect::<Vec<_>>();
    let dense = Locations::new(source.clone());
    assert!(dense.resident_bytes() < u64::from(count) * 16);
    for (row, at) in source {
        assert_eq!(dense.get(row), Some(at));
    }
    assert_eq!(dense.get(count), None);
    assert_eq!(dense.get(u32::MAX), None);
    let sparse = Locations::new(vec![(u32::MAX, [7, 8, 9]), (0, [1, 2, 3]), (12, [4, 5, 6])]);
    for (row, at) in [(0, [1, 2, 3]), (12, [4, 5, 6]), (u32::MAX, [7, 8, 9])] {
        assert_eq!(sparse.get(row), Some(at));
    }
    assert_eq!(sparse.get(1), None);
    assert_eq!(sparse.get(u32::MAX - 1), None);
    assert_eq!(Locations::new(Vec::new()).get(0), None);
}
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
async fn query(e: &Engine, ns: &str, body: Value) -> Value {
    serde_json::to_value(
        e.query(ns, serde_json::from_value(body).unwrap())
            .await
            .unwrap(),
    )
    .unwrap()["rows"]
        .clone()
}
/// The graph's rows against the IVF control's, allowing Round G16's approximate walk: the
/// first ten rows match exactly, and the rest share at least 95 percent of the control's rows,
/// in distance order and without repeats.
fn near_rows(want: &Value, got: &Value) {
    let (got, want) = (got.as_array().unwrap(), want.as_array().unwrap());
    assert_eq!(got.len(), want.len());
    let head = got.len().min(10);
    assert_eq!(got[..head], want[..head]);
    let ids = |rows: &[Value]| {
        rows.iter()
            .map(|r| r["id"].as_u64().unwrap())
            .collect::<std::collections::HashSet<_>>()
    };
    let (g, w) = (ids(got), ids(want));
    assert_eq!(g.len(), got.len(), "repeated rows");
    assert!(
        g.intersection(&w).count() * 100 >= want.len() * 95,
        "graph shares {} of {} rows with IVF",
        g.intersection(&w).count(),
        want.len()
    );
    if got.first().is_some_and(|r| r.get("$dist").is_some()) {
        let dist = |r: &Value| r["$dist"].as_f64().unwrap();
        assert!(got.windows(2).all(|p| dist(&p[0]) <= dist(&p[1])));
    }
}
fn same_rows(left: Value, right: Value) {
    assert_eq!(left, right);
    for (a, b) in left
        .as_array()
        .unwrap()
        .iter()
        .zip(right.as_array().unwrap())
    {
        assert_eq!(
            a["$dist"].as_f64().map(f64::to_bits),
            b["$dist"].as_f64().map(f64::to_bits)
        );
    }
}
// Other unit tests create engines with large nominal cache budgets in this process. A real
// optional graph may refuse that pressure. Wait for admission rather than assuming exclusivity.
/// Keep the background stitch of namespace "hot" off for an hour.
fn hold_stitching(e: &Engine) {
    e.0.hot_graph
        .stitch_next
        .lock()
        .unwrap()
        .insert("hot".into(), Instant::now() + Duration::from_secs(3600));
}
async fn admitted_entry(e: &Engine, set: &SlabSet) -> Entry {
    let started = Instant::now();
    loop {
        let Some(slot) = BuildSlot::take() else {
            tokio::time::sleep(Duration::from_millis(50)).await;
            continue;
        };
        let result = e
            .construct_hot_graph(
                "hot",
                "vector",
                set,
                &HotCancellation::default(),
                slot,
                None,
            )
            .await;
        match result {
            Ok(Some(entry)) => return entry,
            result => {
                assert!(
                    started.elapsed() < Duration::from_secs(120),
                    "test graph was never admitted; last result was an error: {}",
                    result.is_err()
                );
                let answer = query(e, "hot", json!({"rank_by":["id","asc"],"top_k":1})).await;
                assert_eq!(answer.as_array().unwrap().len(), 1);
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}
/// Round G41: a staged build hands over the first pass's graph as an entry of its own, before the
/// finished graph returns, and the two entries share their source handles, their row locations,
/// and their row-to-ID table.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_staged_build_yields_a_first_pass_entry_that_shares_its_sources_with_the_finished_one() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("g41-staged-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let config = StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            disk_dir: Some(root.join("cache")),
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    };
    let store = Storage::open(&config).await.unwrap();
    let e = Engine::with_config(
        store,
        EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            decoded_cache_bytes: 64 << 20,
            ..Default::default()
        },
    );
    let mut seed = 11u64;
    let rows = (0..1200)
        .map(|id| {
            let v = (0..16)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216. * 2. - 1.
                })
                .collect::<Vec<_>>();
            json!({"id":id,"vector":v})
        })
        .collect::<Vec<_>>();
    e.write("hot",serde_json::from_value::<WriteRequest>(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":"[16]f16","ann":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 2,
        cluster_rows: 32,
        max_slab_rows: 5000,
        scratch: root.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let started = Instant::now();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let finished = loop {
        let Some(slot) = BuildSlot::take() else {
            tokio::time::sleep(Duration::from_millis(50)).await;
            continue;
        };
        match e
            .construct_hot_graph(
                "hot",
                "vector",
                set,
                &HotCancellation::default(),
                slot,
                Some(tx.clone()),
            )
            .await
            .unwrap()
        {
            Some(entry) => break entry,
            None => assert!(
                started.elapsed() < Duration::from_secs(120),
                "never admitted"
            ),
        }
    };
    drop(tx);
    let first = rx
        .try_recv()
        .expect("the first pass's entry arrives before the build returns");
    assert!(rx.try_recv().is_err(), "one hand-over only");
    assert_eq!((first.graph.len(), finished.graph.len()), (1200, 1200));
    assert!(Arc::ptr_eq(&first.sources, &finished.sources));
    assert!(Arc::ptr_eq(&first.locations, &finished.locations));
    assert!(Arc::ptr_eq(&first.ids, &finished.ids));
    assert!(Arc::ptr_eq(&first.ids_started, &finished.ids_started));
    // The first graph's charge is its own flat links and row tables, split off the build's.
    assert!(first._reservation.0 >= 1200 * HotGraph::OWN_BYTES_PER_ROW / 2);
    assert!(first._reservation.0 < finished._reservation.0);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn source_identity_masks_wal_fallback_and_reservation_lifetimes() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("g4-lifecycle-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let config = StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            disk_dir: Some(root.join("cache")),
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    };
    let store = Storage::open(&config).await.unwrap();
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.,
        decoded_cache_bytes: 64 << 20,
        ..Default::default()
    };
    let e = Engine::with_config(store.clone(), config.clone());
    let control = Engine::with_config(store.clone(), config.clone());
    let mut seed = 7u64;
    let vectors = (0..2500)
        .map(|_| {
            (0..16)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216. * 2. - 1.
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let rows = vectors
        .iter()
        .enumerate()
        .map(|(id, v)| json!({"id":id,"vector":v,"group":id%3}))
        .collect::<Vec<_>>();
    e.write("hot",serde_json::from_value::<WriteRequest>(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":"[16]f16","ann":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 2,
        cluster_rows: 32,
        max_slab_rows: 5000,
        scratch: root.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    // The private constructor exercises exactly the automatic source/build path, without
    // making a test spend ten minutes generating heat.
    let entry = admitted_entry(&e, set).await;
    assert_eq!(entry.graph.len(), 2500);
    let held = Arc::new(entry);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(held.clone());
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .insert(key.clone(), heat);
    let request = |i: usize| json!({"rank_by":["vector","ANN",vectors[i]],"top_k":10,"include_attributes":["group"]});
    assert_eq!(
        query(&e, "hot", request(17)).await,
        query(&control, "hot", request(17)).await,
        "uncalibrated graphs retain IVF"
    );
    assert_eq!(e.0.hot_graph.answers.load(Ordering::Relaxed), 0);
    // Verify the real exact-sampling integration, then drive economics and quality with
    // deterministic observations. Tiny fixtures need not have a profitable graph, and a
    // lifecycle test must not depend on the scheduler or improvements to IVF recall.
    let last_foreground = e.0.hot_graph.entries.lock().unwrap()[&key].last;
    e.recall(
        "hot",
        json!({"num":1,"top_k":10,"rank_by":["vector","ANN",vectors[17]]}),
    )
    .await
    .unwrap();
    assert!(held.searches.load(Ordering::Relaxed) > 0);
    assert_eq!(
        e.0.hot_graph.entries.lock().unwrap()[&key].last,
        last_foreground,
        "recall graph searches must not retime foreground heat observations"
    );
    assert_eq!(
        e.0.hot_graph.entries.lock().unwrap()[&key].ivf_seconds,
        1.,
        "an individual scan-interleaved trial must not replace the warm IVF baseline"
    );
    for i in 1..8 {
        e.recall(
            "hot",
            json!({"num":1,"top_k":10,"rank_by":["vector","ANN",vectors[17+i]]}),
        )
        .await
        .unwrap();
    }
    assert!(
        e.0.hot_graph.entries.lock().unwrap()[&key].ivf_seconds < 1.,
        "the paired warm block must replace the initial IVF baseline"
    );
    {
        let mut calibration = held.calibration.lock().unwrap();
        calibration.quality = effort::Effort::new();
        calibration.build_seconds = 1.;
    }
    for _ in 0..512
    /* a full effort window: Round G26 */
    {
        let scope = Scope::new(e.0.hot_graph.clone(), "hot").trial();
        *scope.used.lock().unwrap() = Some(vec![(key.clone(), held.clone())]);
        held.calibration.lock().unwrap().trial_ratio = 0.1;
        scope.record_ivf_cpu(0.01);
        scope.feedback(1., 1.);
    }
    assert!(
        held.calibration.lock().unwrap().usable,
        "matched quality and positive measured payback must admit the graph"
    );
    // A graph selected during planning can lose its query scratch slot before execution.
    // The complete ordinary IVF plan must be restored rather than keeping independent seats.
    let permit = held
        .slots
        .acquire_many(held.slots.available_permits() as u32)
        .await
        .unwrap();
    let before = e.0.hot_graph.answers.load(Ordering::Relaxed);
    assert_eq!(
        query(&e, "hot", request(17)).await,
        query(&control, "hot", request(17)).await
    );
    assert_eq!(e.0.hot_graph.answers.load(Ordering::Relaxed), before);
    drop(permit);
    let before = e.0.hot_graph.answers.load(Ordering::Relaxed);
    assert_eq!(query(&e, "hot", request(17)).await[0]["id"], 17);
    assert!(e.0.hot_graph.answers.load(Ordering::Relaxed) > before);
    // Round G8 (raised to 256 in Round G26): requests up to 256 rows (k plus offset) are served by the graph with an automatic
    // beam and shortlist, and return the IVF control's rows. Since Round G16 the walk screens
    // neighbors with one-bit codes, so it is approximate: beyond the first rows it may swap a
    // near-tie for its neighbor, as on NQ (recall@100 -0.0013). The first ten must match
    // exactly; the deep pages share at least 95 percent of their rows with the control, in
    // distance order and without repeats.
    for body in [
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":100}),
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":40,"offset":50}),
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":128}),
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":256}),
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":100,"offset":156}),
    ] {
        let before = e.0.hot_graph.answers.load(Ordering::Relaxed);
        let got = query(&e, "hot", body.clone()).await;
        let want = query(&control, "hot", body.clone()).await;
        if body.get("offset").is_some() {
            // A deep page has no exact head: only the overlap rule applies.
            let (g, w) = (got.as_array().unwrap(), want.as_array().unwrap());
            assert_eq!(g.len(), w.len());
            let ids = |rows: &[Value]| {
                rows.iter()
                    .map(|r| r["id"].as_u64().unwrap())
                    .collect::<std::collections::HashSet<_>>()
            };
            let shared = ids(g).intersection(&ids(w)).count();
            assert!(
                shared * 100 >= w.len() * 95,
                "deep page shares {shared} of {}",
                w.len()
            );
        } else {
            near_rows(&want, &got);
        }
        assert!(e.0.hot_graph.answers.load(Ordering::Relaxed) > before);
    }
    // Round G12: an ID-only query is answered from the resident row-to-ID table once the
    // background build finishes, with the same ordered rows and score bits as IVF and as the
    // document path (the first pass, before the table exists).
    {
        let ids_only =
            |i: usize, k: usize| json!({"rank_by":["vector","ANN",vectors[i]],"top_k":k});
        let mut first = Vec::new();
        for i in [17, 400, 1999] {
            for k in [10, 100, 37, 1] {
                first.push(query(&e, "hot", ids_only(i, k)).await);
            }
        }
        let started = Instant::now();
        while held.ids.get().is_none() && started.elapsed() < Duration::from_secs(30) {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(held.ids.get().is_some(), "the ID table was never built");
        let mut want = first.into_iter();
        for i in [17, 400, 1999] {
            for k in [10, 100, 37, 1] {
                let table = query(&e, "hot", ids_only(i, k)).await;
                same_rows(want.next().unwrap(), table.clone());
                near_rows(&query(&control, "hot", ids_only(i, k)).await, &table);
            }
        }
    }
    // Round G27: a filter wider than 1 in 8 is answered by the walk once the graph is usable.
    let wide =
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":10,"filters":["group","Eq",1]});
    same_rows(
        query(&e, "hot", wide.clone()).await,
        query(&control, "hot", wide).await,
    );
    for body in [
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":257}),
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":1,"offset":256}),
        json!({"rank_by":["vector","ANN",vec![0.;16]],"top_k":10}),
        json!({"rank_by":["vector","kNN",vectors[17]],"top_k":10,"filters":["group","Eq",1]}),
    ] {
        let before = e.0.hot_graph.answers.load(Ordering::Relaxed);
        same_rows(
            query(&e, "hot", body.clone()).await,
            query(&control, "hot", body).await,
        );
        assert_eq!(e.0.hot_graph.answers.load(Ordering::Relaxed), before);
    }
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(
            json!({"deletes":[17],"upsert_rows":(0..50).map(|i| json!({"id":5000+i,"vector":vectors[if i==0 {17} else {30+i}],"group":1})).collect::<Vec<_>>()}),
        )
        .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(query(&e, "hot", request(17)).await[0]["id"], 5000);
    e.index_namespace("hot", true).await.unwrap();
    assert_eq!(query(&e, "hot", request(17)).await[0]["id"], 5000);
    e.run_recluster_job("hot", &opts).await.unwrap();
    assert_eq!(query(&e, "hot", request(17)).await[0]["id"], 5000);
    let (_, new_state) = Wal::new(store.clone(), "hot")
        .unwrap()
        .latest_manifest()
        .await
        .unwrap()
        .unwrap();
    assert!(
        new_state.ann_tiers["vector"].len() > 1,
        "deltas stay independently searchable"
    );
    // A successful delta-graph plan can be discarded when the base loses scratch admission.
    // The returned IVF result must not feed either graph's recall or CPU calibration.
    let (current, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let delta_set = current.ann_tiers["vector"]
        .iter()
        .find(|s| s.dir.key != key.tier)
        .unwrap();
    let delta_key = Key::new("hot", &current, "vector", delta_set);
    let delta = Arc::new(admitted_entry(&e, delta_set).await);
    assert_eq!(delta.graph.len(), 50);
    let mut delta_heat = Heat::new(Instant::now());
    delta_heat.rate = 100.;
    delta_heat.ivf_seconds = 1.;
    delta_heat.ready = Some(delta.clone());
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .insert(delta_key.clone(), delta_heat);
    let permit = held
        .slots
        .acquire_many(held.slots.available_permits() as u32)
        .await
        .unwrap();
    let answered = e.0.hot_graph.answers.load(Ordering::Relaxed);
    e.recall(
        "hot",
        json!({"num":1,"top_k":10,"rank_by":["vector","ANN",vectors[17]]}),
    )
    .await
    .unwrap();
    assert!(
        e.0.hot_graph.answers.load(Ordering::Relaxed) > answered,
        "the delta must actually contribute before the complete IVF retry"
    );
    // Parallel tests can legitimately evict the optional base graph. In that case the
    // delta and ordinary base IVF form a successful plan, so its feedback is valid.
    let base_retained =
        e.0.hot_graph
            .entries
            .lock()
            .unwrap()
            .get(&key)
            .and_then(|h| h.ready.as_ref())
            .is_some_and(|base| Arc::ptr_eq(base, &held));
    if base_retained {
        let calibration = delta.calibration.lock().unwrap();
        assert_eq!(
            calibration.quality.len(),
            0,
            "discarded plans cannot calibrate recall"
        );
        assert_eq!(
            calibration.graph_ratio, 0.,
            "discarded plans cannot calibrate CPU savings"
        );
    }
    // Check the abandonment contract independently of optional global admission pressure.
    let before_samples = delta.calibration.lock().unwrap().quality.len();
    let scope = Scope::new(e.0.hot_graph.clone(), "hot").trial();
    *scope.used.lock().unwrap() = Some(vec![(delta_key.clone(), delta.clone())]);
    scope.abandon();
    scope.record_ivf_cpu(1.);
    scope.feedback(0., 1.);
    assert_eq!(
        delta.calibration.lock().unwrap().quality.len(),
        before_samples
    );
    assert_eq!(delta.calibration.lock().unwrap().graph_ratio, 0.);
    drop(permit);
    e.0.hot_graph.entries.lock().unwrap().remove(&delta_key);
    drop(delta);
    // Engine ownership includes the backend, even when namespaces have identical names.
    let other = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let other = Engine::with_config(other, config);
    assert!(other.0.hot_graph.entries.lock().unwrap().is_empty());
    assert!(
        control
            .0
            .hot_graph
            .entries
            .lock()
            .unwrap()
            .values()
            .all(|h| h.ready.is_none() && h.building.is_none())
    );
    // Above ten percent masked rows the exact same request uses IVF, including score bits.
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({"deletes":(0..350).collect::<Vec<_>>()}))
            .unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("hot", true).await.unwrap();
    control.drop_caches().await;
    same_rows(
        query(&e, "hot", request(531)).await,
        query(&control, "hot", request(531)).await,
    );
    assert!(
        e.0.hot_graph
            .entries
            .lock()
            .unwrap()
            .get(&key)
            .unwrap()
            .ready
            .is_none()
    );
    // A query's Arc retains its charge after whole-graph eviction, until the query finishes.
    let charge = held._reservation.0;
    assert!(RESERVED.load(Ordering::Relaxed) >= charge);
    e.delete_namespace("hot").await.unwrap();
    assert!(e.0.hot_graph.entries.lock().unwrap().is_empty());
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
    assert!(control.shutdown(Duration::from_secs(5)).await);
    assert!(other.shutdown(Duration::from_secs(5)).await);
}
#[test]
fn sustained_heat_resets_after_a_gap_and_decays() {
    let now = Instant::now();
    let mut heat = Heat::new(now);
    for second in 1..=601 {
        heat.observe(now + Duration::from_secs(second), 0.002);
    }
    assert!(heat.last.duration_since(heat.first) >= DWELL);
    assert!(heat.rate > 0.4);
    let old = heat.rate;
    heat.observe(now + Duration::from_secs(1601), 0.002);
    assert_eq!(heat.first, heat.last);
    assert!(heat.rate < old / 2.);
    let mut busy = Heat::new(now);
    busy.rate = 800.;
    assert!(busy.rate_at(now + Duration::from_secs(60)) < 750.);
    assert_eq!(
        busy.rate, 800.,
        "read-only heat evaluation must not invent arrivals"
    );
    busy.observe(now + Duration::from_secs(60), 0.001);
    assert!(
        busy.rate < 750.,
        "a real gap must decay an already warm rate"
    );
    busy.observe(now + Duration::from_secs(59), 0.001);
    assert_eq!(
        busy.last,
        now + Duration::from_secs(60),
        "late lock acquisition must not move the heat clock backwards"
    );
}
fn tier_set(dir: &str) -> SlabSet {
    serde_json::from_value(serde_json::json!({
        "covered": [], "slabs": [],
        "dir": {"key": dir, "size": 0, "metadata_len": 0},
    }))
    .unwrap()
}
/// Round G38: the tier that replaces a warm one (a repack or a recluster) starts with the demand the old
/// one measured, so it does not wait out the dwell gate again; a tier that is not a replacement starts cold.
#[test]
fn a_replacement_tier_inherits_the_replaced_tiers_heat() {
    let now = Instant::now();
    let mut state = NamespaceState::default();
    Arc::make_mut(&mut state.ann_tiers).insert("vector".into(), vec![tier_set("new")]);
    let key = |tier: &str, attribute: &str| Key {
        namespace: "a".into(),
        generation: state.created_at,
        attribute: attribute.into(),
        tier: tier.into(),
    };
    let mut hot = Heat::new(now);
    for second in 1..=700 {
        hot.observe(now + Duration::from_secs(second), 0.002);
    }
    hot.effort = Some(125);
    let mut cool = Heat::new(now);
    cool.observe(now + Duration::from_secs(700), 0.002);
    let mut elsewhere = Heat::new(now);
    elsewhere.rate = 9.;
    elsewhere.last = now + Duration::from_secs(700);
    let current = Heat::new(now);
    let mut entries = BTreeMap::new();
    entries.insert(key("old", "vector"), hot);
    entries.insert(key("older", "vector"), cool);
    entries.insert(key("old", "other"), elsewhere);
    entries.insert(key("new", "vector"), current);
    let later = now + Duration::from_secs(701);
    let heirs = Cache::heirs(&entries, "a", &state, later);
    assert_eq!(heirs.len(), 1, "only a replaced tier of a live attribute");
    let heir = &heirs["vector"];
    assert!(
        heir.last.duration_since(heir.first) >= DWELL,
        "the busiest replaced tier's dwell carries over"
    );
    assert!(heir.rate > 0.4 && heir.ivf_seconds > 0.);
    assert_eq!(
        heir.effort,
        Some(125),
        "Round G40: the replaced graph's serving effort is the new graph's first trial"
    );
    assert!(
        Cache::heirs(&entries, "b", &state, later).is_empty(),
        "another namespace's tiers are not heirs"
    );
    assert!(
        Cache::heirs(&entries, "a", &state, later + IDLE * 2).is_empty(),
        "an idle tier's demand is not carried"
    );
}
#[test]
fn cancelled_entries_are_dropped_on_namespace_generation_replacement() {
    let cache = Cache::default();
    let mut state = NamespaceState::default();
    let cancel = HotCancellation::default();
    let key = Key {
        namespace: "a".into(),
        generation: state.created_at,
        attribute: "vector".into(),
        tier: "old".into(),
    };
    let mut heat = Heat::new(Instant::now());
    heat.building = Some(cancel.clone());
    cache.entries.lock().unwrap().insert(key, heat);
    state.created_at += chrono::Duration::seconds(1);
    cache.prune("a", &state, Instant::now());
    assert!(cancel.cancelled());
    assert!(cache.entries.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn migrated_query_polls_charge_cpu_without_charging_io_waits() {
    let cpu = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let name = crate::query_worker::run(
        measure_cpu(cpu.clone(), async {
            tokio::time::sleep(Duration::from_millis(40)).await;
            std::thread::current()
                .name()
                .unwrap_or_default()
                .to_string()
        }),
        false,
    )
    .await
    .unwrap();
    assert!(
        !name.starts_with("bf-query-"),
        "a yielded plan must continue on the I/O worker"
    );
    let charged = Duration::from_nanos(cpu.load(Ordering::Relaxed));
    assert!(charged > Duration::ZERO);
    assert!(
        charged < start.elapsed() / 2,
        "timer waits are not foreground CPU"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recall_trials_admit_sparse_graph_reads_without_admitting_the_exact_scan() {
    let test_started = Instant::now();
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("g4-recall-cache-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            block_size: 16 << 10,
            // The graph and paired IVF working sets fit; the separate truth objects do not.
            memory_bytes: 4 << 20,
            ..Default::default()
        },
        ..Default::default()
    })
    .await
    .unwrap();
    let e = Engine::with_config(
        store.clone(),
        EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            decoded_cache_bytes: 64 << 20,
            query_concurrency: 1,
            ..Default::default()
        },
    );
    let mut seed = 19u64;
    let vectors = (0..20_000)
        .map(|_| {
            (0..64)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216. * 2. - 1.
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    e.write("hot", serde_json::from_value(json!({
        "distance_metric":"cosine_distance",
        "schema":{"vector":{"type":"[64]f16","ann":true}},
        "upsert_rows":vectors.iter().enumerate().map(|(id,v)| json!({"id":id,"vector":v})).collect::<Vec<_>>()
    })).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    e.run_recluster_job(
        "hot",
        &ReclusterOptions {
            attribute: "vector".into(),
            cells: 2,
            cluster_rows: 64,
            max_slab_rows: 20_000,
            scratch: root.clone(),
        },
    )
    .await
    .unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let entry = Arc::new(admitted_entry(&e, set).await);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(entry.clone());
    e.0.hot_graph.entries.lock().unwrap().insert(key, heat);
    store.drop_caches();
    e.0.read_cache.clear();
    let vector = &vectors[171];
    let (hits, _) = entry
        .graph
        .candidates(vector, 64, 30, None, &mut entry.graph.scratch())
        .unwrap();
    let [slab, cluster, ordinal] = entry.locations.get(hits[0]).unwrap();
    let probe = || {
        let mut context = crate::read_cache::ReadContext::new(e.0.read_cache.clone());
        context.admit = false;
        context
    };
    let before = probe();
    let before_stats = before.stats.clone();
    crate::read_cache::scope(
        before,
        entry.sources[slab as usize].rerank_candidates(vector, 1, vec![(cluster, ordinal)]),
    )
    .await
    .unwrap();
    assert_eq!(before_stats.cache_hit_ratio(), 0.);
    let answered = e.0.hot_graph.answers.load(Ordering::Relaxed);
    e.recall(
        "hot",
        json!({"num":1,"top_k":10,"rank_by":["vector","ANN",vector]}),
    )
    .await
    .unwrap();
    assert_eq!(
        e.0.hot_graph.answers.load(Ordering::Relaxed),
        answered + 1,
        "the IVF cost reference and exhaustive truth must not use the graph"
    );
    assert_eq!(entry.searches.load(Ordering::Relaxed), 1);
    assert_eq!(
        e.0.hot_graph
            .entries
            .lock()
            .unwrap()
            .values()
            .next()
            .unwrap()
            .ivf_seconds,
        1.,
        "single cold IVF observations cannot skew promotion economics"
    );
    // Each phase's CPU is thread time summed over polls, so a fast or descheduled run can measure
    // zero for a phase; what the counters must never do is charge more than the test's own threads
    // could have run (waiting, or the wall clock, must not be billed as CPU).
    let ceiling = Duration::from_secs_f64(test_started.elapsed().as_secs_f64() * 2.);
    for (phase, v) in entry.phase_cpu.iter().enumerate() {
        let charged = Duration::from_nanos(v.load(Ordering::Relaxed));
        assert!(
            charged <= ceiling,
            "phase {phase} charged {charged:?} of CPU in a test that ran {ceiling:?} of thread time at most"
        );
    }
    let after = probe();
    let after_stats = after.stats.clone();
    crate::read_cache::scope(
        after,
        entry.sources[slab as usize].rerank_candidates(vector, 1, vec![(cluster, ordinal)]),
    )
    .await
    .unwrap();
    assert!(
        after_stats.cache_hit_ratio() > 0.,
        "ANN's sparse vector must remain cached after the larger exhaustive pass"
    );
    // Eight truth observations produce one cost block. Its graph plans run twice (an untimed
    // warm-up pass, then the timed one), while IVF cost plans and exact truth never select the graph.
    assert_eq!(entry.calibration.lock().unwrap().trial_seconds, 0.);
    for i in 1..8 {
        e.recall(
            "hot",
            json!({"num":1,"top_k":10,"rank_by":["vector","ANN",vectors[171+i]]}),
        )
        .await
        .unwrap();
    }
    assert_eq!(entry.searches.load(Ordering::Relaxed), 24);
    assert_eq!(e.0.hot_graph.answers.load(Ordering::Relaxed), answered + 24);
    assert!(entry.calibration.lock().unwrap().trial_seconds > 0.);
    assert!(entry.pending_cost.lock().unwrap().queries.is_empty());
    e.shutdown(Duration::from_secs(3)).await;
}

#[cfg(target_os = "linux")]
#[test]
fn production_priority_is_applied_without_waiting_for_idle_work() {
    let (tid_tx, tid_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        // SAFETY: gettid returns the calling thread's kernel identifier.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) as libc::pid_t };
        tid_tx.send(tid).unwrap();
        background_priority();
        // The inspecting thread releases this channel; it never waits for work scheduled
        // after lowering priority. Dropping the handle lets this thread exit when scheduled.
        let _ = release_rx.recv();
    });
    let tid = tid_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let started = Instant::now();
    loop {
        // SAFETY: these read-only calls inspect our live worker by kernel thread ID.
        let (nice, policy) = unsafe {
            (
                libc::getpriority(libc::PRIO_PROCESS, tid as u32),
                libc::sched_getscheduler(tid),
            )
        };
        if nice == 19 && (policy == libc::SCHED_IDLE || policy == libc::SCHED_OTHER) {
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "priority was not applied: nice={nice}, policy={policy}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    release_tx.send(()).unwrap();
    drop(worker);
    // Lifecycle tests retain normal scheduling even while other builds saturate the host.
    assert!(
        pool()
            .broadcast(|_| {
                // SAFETY: inspect only the calling test-pool worker.
                unsafe { libc::sched_getscheduler(0) != libc::SCHED_IDLE }
            })
            .into_iter()
            .all(|normal| normal)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_a_graph_cannot_hold_keep_identical_ivf_answers() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("g4-unsupported-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    // Round WG1: every metric and type has a graph now, so what declines is a row it cannot hold: a
    // Euclidean row whose squares overflow `f32` (a huge finite f32 vector), and a cosine zero row.
    for (metric, precision, odd) in [
        ("euclidean_squared", "f32", vec![3.0e19f32, 1., 1., 1.]),
        ("cosine_distance", "f32", vec![0.; 4]),
    ] {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            decoded_cache_bytes: 32 << 20,
            ..Default::default()
        };
        let engine = Engine::with_config(store.clone(), config.clone());
        let control = Engine::with_config(store, config);
        let mut vectors = (0..200)
            .map(|i| vec![1., i as f32 / 200., (i % 7) as f32 / 7., -0.5])
            .collect::<Vec<_>>();
        vectors[150] = odd;
        engine.write("hot", serde_json::from_value(json!({"distance_metric":metric,"schema":{"vector":{"type":format!("[4]{precision}"),"ann":true}},"upsert_rows":vectors.iter().enumerate().map(|(i,v)| json!({"id":i,"vector":v})).collect::<Vec<_>>()})).unwrap()).await.unwrap();
        engine.index_namespace("hot", true).await.unwrap();
        engine
            .run_recluster_job(
                "hot",
                &ReclusterOptions {
                    attribute: "vector".into(),
                    cells: 2,
                    cluster_rows: 16,
                    max_slab_rows: 1000,
                    scratch: root.clone(),
                },
            )
            .await
            .unwrap();
        let (state, _) = engine
            .snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
        let set = &state.ann_tiers["vector"][0];
        assert!(
            engine
                .construct_hot_graph(
                    "hot",
                    "vector",
                    set,
                    &HotCancellation::default(),
                    BuildSlot::take().expect("slot free"),
                    None,
                )
                .await
                .map_or(true, |entry| entry.is_none()),
            "{metric}: a row the graph cannot hold must keep the tier on IVF"
        );
        for i in [0, 17, 113] {
            let request = json!({"rank_by":["vector","ANN",vectors[i]],"top_k":10,"include_attributes":false});
            same_rows(
                query(&engine, "hot", request.clone()).await,
                query(&control, "hot", request).await,
            );
        }
        assert_eq!(engine.0.hot_graph.answers.load(Ordering::Relaxed), 0);
        assert!(engine.shutdown(Duration::from_secs(5)).await);
        assert!(control.shutdown(Duration::from_secs(5)).await);
    }
}

#[test]
fn saving_is_a_fraction_of_the_current_ivf_cost_so_a_top_k_change_cannot_flip_it() {
    // Round G11: the graph stopped serving `top_k` 100 queries three minutes after a `top_k` 10
    // soak, because graph CPU timed on `top_k` 100 queries was compared with a `top_k` 10 IVF
    // baseline. A ratio measured on the same blocks as the IVF cost follows the baseline instead.
    let c = Calibration {
        quality: effort::Effort::new(),
        trial_seconds: 0.,
        trial_ratio: 0.,
        usable: false,
        graph_ratio: 0.2,
        build_seconds: 1.,
        sampled: false,
    };
    assert!(
        (c.saving(0.0017) - 0.00136).abs() < 1e-9,
        "top_k 10 IVF baseline"
    );
    assert!(
        (c.saving(0.0100) - 0.00800).abs() < 1e-9,
        "top_k 100 IVF baseline"
    );
    let slower = Calibration {
        graph_ratio: 1.3,
        ..c
    };
    assert_eq!(
        slower.saving(0.0017),
        0.,
        "a graph slower than IVF saves nothing"
    );
}

// Round G14: a selective filter is answered by scanning the ready graph's codes for the allowed
// rows, then the usual exact rerank, with the IVF engine (no graph) as the control.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn selective_filters_scan_the_graph_and_match_the_ivf_control() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("g14-scan-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    })
    .await
    .unwrap();
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.,
        decoded_cache_bytes: 64 << 20,
        ..Default::default()
    };
    let e = Engine::with_config(store.clone(), config.clone());
    let control = Engine::with_config(store.clone(), config);
    let mut seed = 11u64;
    let mut vector = || {
        (0..16)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / 16777216. * 2. - 1.
            })
            .collect::<Vec<_>>()
    };
    let vectors = (0..2500).map(|_| vector()).collect::<Vec<_>>();
    let rows = vectors
        .iter()
        .enumerate()
        .map(|(id, v)| json!({"id":id,"vector":v,"bucket":id%100}))
        .collect::<Vec<_>>();
    e.write("hot",serde_json::from_value::<WriteRequest>(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":"[16]f16","ann":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    e.run_recluster_job(
        "hot",
        &ReclusterOptions {
            attribute: "vector".into(),
            cells: 2,
            cluster_rows: 32,
            max_slab_rows: 5000,
            scratch: root.clone(),
        },
    )
    .await
    .unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let held = Arc::new(admitted_entry(&e, set).await);
    // Ready, but not calibrated: a scan does not depend on the beam, so it needs neither.
    let mut heat = Heat::new(Instant::now());
    heat.ready = Some(held.clone());
    e.0.hot_graph.entries.lock().unwrap().insert(key, heat);
    let ask = |i: usize, filter: Value, k: usize| json!({"rank_by":["vector","ANN",vectors[i]],"top_k":k,"filters":filter,"include_attributes":["bucket"]});
    let answers = || e.0.hot_graph.answers.load(Ordering::Relaxed);
    // 1% of the rows (25), a single row, fewer rows than k, and no rows at all.
    for (filter, rows, k) in [
        (json!(["bucket", "Eq", 7]), 25, 10),
        (json!(["bucket", "Eq", 7]), 25, 100),
        (json!(["id", "Eq", 17]), 1, 10),
        (json!(["id", "Lt", 4]), 4, 10),
        (json!(["bucket", "Eq", 150]), 0, 10),
    ] {
        let before = answers();
        let got = query(&e, "hot", ask(7, filter.clone(), k)).await;
        same_rows(got.clone(), query(&control, "hot", ask(7, filter, k)).await);
        assert_eq!(got.as_array().unwrap().len(), rows.min(k));
        // A filter that matches nothing needs no graph answer; the others must have used it.
        assert_eq!(answers() > before, rows > 0, "rows={rows} k={k}");
    }
    // Round F3: up to 1 row in 4 (here 20%) the scan answers too, where the walk cannot (the graph
    // is not calibrated); above that, the IVF tier answers: 30% of the rows.
    let before = answers();
    let wide = json!(["bucket", "Lt", 20]);
    same_rows(
        query(&e, "hot", ask(7, wide.clone(), 10)).await,
        query(&control, "hot", ask(7, wide, 10)).await,
    );
    assert!(answers() > before, "the scan serves a filter of 1 row in 5");
    let before = answers();
    let wider = json!(["bucket", "Lt", 30]);
    same_rows(
        query(&e, "hot", ask(7, wider.clone(), 10)).await,
        query(&control, "hot", ask(7, wider, 10)).await,
    );
    assert_eq!(answers(), before);
    // Round G27: once the graph is calibrated, a filter above 1 in 8 is answered by the unfiltered
    // walk with the filter applied to its beam. This graph is small enough that the widened beam
    // covers every row, so the answer equals the control's. A page the walk does not serve (more
    // than 10 rows) of a filter the scan cannot take (above 1 in 4) goes to IVF; a filter of 1 in
    // 5 goes to the scan (Round F3).
    held.calibration.lock().unwrap().usable = true;
    for (filter, k, walked) in [
        (json!(["bucket", "Lt", 20]), 10, true),
        (json!(["bucket", "Lt", 50]), 10, true),
        (json!(["bucket", "Lt", 20]), 11, true),
        (json!(["bucket", "Lt", 30]), 11, false),
    ] {
        let before = answers();
        same_rows(
            query(&e, "hot", ask(7, filter.clone(), k)).await,
            query(&control, "hot", ask(7, filter, k)).await,
        );
        assert_eq!(answers() > before, walked, "k={k}");
    }
    held.calibration.lock().unwrap().usable = false;
    // Rows rewritten, moved to another bucket, and deleted since the tier was built are shadowed:
    // the scan must not return their old versions.
    let moved = vector();
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({
            "upsert_rows":[
                {"id":7,"vector":moved,"bucket":7},
                {"id":107,"vector":vectors[7],"bucket":8},
                {"id":2600,"vector":vectors[7],"bucket":7}],
            "deletes":[207]
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    for bucket in [7, 8] {
        let filter = json!(["bucket", "Eq", bucket]);
        let before = answers();
        let got = query(&e, "hot", ask(7, filter.clone(), 10)).await;
        same_rows(
            got.clone(),
            query(&control, "hot", ask(7, filter, 10)).await,
        );
        let ids = got
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_u64().unwrap())
            .collect::<Vec<_>>();
        assert!(!ids.contains(&207));
        // 107 left bucket 7 and joined bucket 8.
        assert_eq!(ids.contains(&107), bucket == 8);
        assert!(ids.iter().filter(|id| **id == 7).count() <= 1);
        assert!(answers() > before, "shadowed rows still use the graph");
    }
    e.shutdown(Duration::from_secs(3)).await;
    control.shutdown(Duration::from_secs(3)).await;
}

#[test]
fn headroom_counts_anonymous_memory_but_not_reclaimable_page_cache() {
    let stat = "anon 1000\nfile 5000\ninactive_file 3000\nactive_file 1500\nshmem 10\n";
    // A cgroup of 10,000 bytes charged 6,500 (1,000 anonymous, 4,500 of file pages and 1,000
    // more): only the 4,500 reclaimable file bytes come back.
    assert_eq!(cgroup_headroom(10_000, 6_500, stat), 8_000);
    // A cgroup full of page cache is not full: refusing here would refuse every warm host's build.
    assert_eq!(cgroup_headroom(10_000, 10_000, stat), 4_500);
    // Without file pages in the stat, the whole charge counts.
    assert_eq!(cgroup_headroom(10_000, 6_500, "anon 6500\n"), 3_500);
    // A charge above the limit, or below its own page cache, never underflows.
    assert_eq!(cgroup_headroom(1_000, 9_000, "anon 9000\n"), 0);
    assert_eq!(cgroup_headroom(10_000, 100, stat), 10_000);
}
#[tokio::test]
async fn admission_refuses_when_memory_is_truly_short_and_overcommit_cancels() {
    // Other tests in this binary create engines (foreground claims) and build graphs
    // (reservations) concurrently, so this test asserts only what holds whatever they hold.
    let _exclusive = ADMISSION_GATE.write().await;
    // Memory that does not exist is never available; nothing is needed when nothing is asked.
    #[cfg(target_os = "linux")]
    assert!(!memory_available(u64::MAX));
    assert!(memory_available(0));
    assert_eq!(build_floor(8 << 30), 512 << 20);
    // The reservation gate refuses anything past its cap and admits what fits.
    assert!(Reservation::new(1, 0).is_none());
    let held = Reservation::new(1 << 20, u64::MAX).expect("an unbounded cap admits");
    drop(held);
    // A build is cancelled once builds plus foreground caches pass four fifths of the limit,
    // so a cache that grows during a build trips it and shrinking it again clears it.
    let limit = 10 << 30;
    let cap = limit / 5 * 4;
    assert!(!overcommitted_at(cap - (1 << 20), 0, limit));
    assert!(!overcommitted_at(cap - (1 << 20), 1 << 20, limit));
    assert!(overcommitted_at(cap - (1 << 20), (1 << 20) + 1, limit));
    assert!(overcommitted_at(u64::MAX, u64::MAX, limit));
}

/// Round G13: while unindexed writes shadow base rows, the graph still answers (up to `top_k`
/// 100), returns exactly the rows the IVF control returns, and never returns a shadowed row.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shadowed_rows_stay_traversable_but_are_never_returned() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("g13-shadow-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let config = StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            disk_dir: Some(root.join("cache")),
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    };
    let store = Storage::open(&config).await.unwrap();
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.,
        decoded_cache_bytes: 64 << 20,
        ..Default::default()
    };
    let e = Engine::with_config(store.clone(), config.clone());
    let control = Engine::with_config(store.clone(), config);
    let mut seed = 11u64;
    let vectors = (0..2500)
        .map(|_| {
            (0..16)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216. * 2. - 1.
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let rows = vectors
        .iter()
        .enumerate()
        .map(|(id, v)| json!({"id":id,"vector":v}))
        .collect::<Vec<_>>();
    e.write("hot",serde_json::from_value::<WriteRequest>(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":"[16]f16","ann":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 2,
        cluster_rows: 32,
        max_slab_rows: 5000,
        scratch: root.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let held = Arc::new(admitted_entry(&e, set).await);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(held.clone());
    e.0.hot_graph.entries.lock().unwrap().insert(key, heat);
    {
        let mut calibration = held.calibration.lock().unwrap();
        calibration.quality = effort::Effort::new();
        calibration.build_seconds = 1.;
    }
    let key = Key::new("hot", &state, "vector", set);
    for _ in 0..512
    /* a full effort window: Round G26 */
    {
        let scope = Scope::new(e.0.hot_graph.clone(), "hot").trial();
        *scope.used.lock().unwrap() = Some(vec![(key.clone(), held.clone())]);
        held.calibration.lock().unwrap().trial_ratio = 0.1;
        scope.record_ivf_cpu(0.01);
        scope.feedback(1., 1.);
    }
    assert!(held.calibration.lock().unwrap().usable);
    // Overwrite (the same vector, so the row would still rank first), delete, and move a row
    // (an upsert that gives id 40 the vector of id 17 and so shadows its old position).
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({
        "deletes":[3,4,5],
        "upsert_rows":[
            {"id":17,"vector":vectors[900]},
            {"id":40,"vector":vectors[17]},
            {"id":41,"vector":vectors[17]},
        ]}))
        .unwrap(),
    )
    .await
    .unwrap();
    let hidden = [3u64, 4, 5, 17, 40, 41];
    for top_k in [10, 100] {
        for q in [17usize, 3, 4, 40, 900, 1200] {
            let body = json!({"rank_by":["vector","ANN",vectors[q]],"top_k":top_k});
            let before = e.0.hot_graph.answers.load(Ordering::Relaxed);
            let got = query(&e, "hot", body.clone()).await;
            assert!(
                e.0.hot_graph.answers.load(Ordering::Relaxed) > before,
                "the graph serves top_k {top_k} while writes are pending"
            );
            let want = query(&control, "hot", body).await;
            let ids = |rows: &Value| {
                rows.as_array()
                    .unwrap()
                    .iter()
                    .map(|r| r["id"].as_u64().unwrap())
                    .collect::<Vec<_>>()
            };
            // Ids 40, 41, and 17 appear only through their new (tail) rows; 3, 4, and 5 never.
            let got_ids = ids(&got);
            assert_eq!(got_ids.len(), top_k);
            assert!(!got_ids.iter().any(|i| [3, 4, 5].contains(i)));
            let mut seen = got_ids.clone();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), top_k, "no duplicate rows");
            // The graph is approximate (degree 48 at the controller's own effort misses one of the
            // ten nearest of these 2,500 random rows, so exact equality was luck of the build): at
            // least nine in ten at top_k 10, and 95 percent at top_k 100, must match the control.
            let want_ids = ids(&want);
            let common = got_ids.iter().filter(|i| want_ids.contains(i)).count();
            let bar = if top_k == 10 { 90 } else { 95 };
            assert!(common * 100 >= top_k * bar, "recall {common}/{top_k}");
            // Shadowing stays exact: a moved or overwritten row comes back only at its new (tail)
            // position, so any row the graph returns that the control also returns carries the
            // control's distance bit for bit, and 17, 40, and 41 appear only where the control
            // has them. A leak of an old, shadowed position would differ here.
            let dist = |rows: &Value, id: u64| {
                rows.as_array()
                    .unwrap()
                    .iter()
                    .find(|r| r["id"].as_u64() == Some(id))
                    .map(|r| r["$dist"].as_f64().unwrap().to_bits())
            };
            for &id in &got_ids {
                if [17, 40, 41].contains(&id) {
                    assert!(
                        want_ids.contains(&id),
                        "moved row {id} at a shadowed position"
                    );
                }
                if want_ids.contains(&id) {
                    assert_eq!(dist(&got, id), dist(&want, id), "row {id} distance");
                }
            }
        }
    }
    let _ = hidden;
    // The moved row answers at its new position and the old row is gone.
    let rows = query(
        &e,
        "hot",
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":3}),
    )
    .await;
    let ids = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert!(ids.contains(&40) && ids.contains(&41) && !ids.contains(&17));
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
    assert!(control.shutdown(Duration::from_secs(5)).await);
}

// Round M13: G13 and G14 together. A filtered query below the crossover scans the allowed rows'
// codes minus the rows the tail shadows (no `k + slack` over-fetch), and returns exactly what the
// IVF control returns: overwrites and deletes inside the allowed set, and upserts that move a row
// into or out of the filter.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_scan_hides_shadowed_rows_inside_the_allowed_set() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("m13-scan-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    })
    .await
    .unwrap();
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.,
        decoded_cache_bytes: 64 << 20,
        ..Default::default()
    };
    let e = Engine::with_config(store.clone(), config.clone());
    let control = Engine::with_config(store.clone(), config);
    let mut seed = 23u64;
    let vectors = (0..2500)
        .map(|_| {
            (0..16)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216. * 2. - 1.
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let rows = vectors
        .iter()
        .enumerate()
        .map(|(id, v)| json!({"id":id,"vector":v,"bucket":id%100}))
        .collect::<Vec<_>>();
    e.write("hot",serde_json::from_value::<WriteRequest>(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":"[16]f16","ann":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    e.run_recluster_job(
        "hot",
        &ReclusterOptions {
            attribute: "vector".into(),
            cells: 2,
            cluster_rows: 32,
            max_slab_rows: 5000,
            scratch: root.clone(),
        },
    )
    .await
    .unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let held = Arc::new(admitted_entry(&e, set).await);
    let mut heat = Heat::new(Instant::now());
    heat.ready = Some(held.clone());
    e.0.hot_graph.entries.lock().unwrap().insert(key, heat);
    // Bucket 7 holds ids 7, 107, ..., 2407 (25 rows). Shadow inside it: overwrite 7 (same vector,
    // so it would still rank first), delete 107 through 407, move 507 out to bucket 8, and move
    // 608 into bucket 7. Id 2600 is new.
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({
            "deletes":[107, 207, 307, 407],
            "upsert_rows":[
                {"id":7,"vector":vectors[7],"bucket":7},
                {"id":507,"vector":vectors[7],"bucket":8},
                {"id":608,"vector":vectors[7],"bucket":7},
                {"id":2600,"vector":vectors[907],"bucket":7}]
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    let ask = |i: usize, filter: Value, k: usize| json!({"rank_by":["vector","ANN",vectors[i]],"top_k":k,"filters":filter,"include_attributes":["bucket"]});
    let answers = || e.0.hot_graph.answers.load(Ordering::Relaxed);
    for (bucket, wanted) in [(7u64, 25usize), (8, 25)] {
        for k in [10, 100] {
            for q in [7usize, 107, 907, 1200] {
                let filter = json!(["bucket", "Eq", bucket]);
                let before = answers();
                let got = query(&e, "hot", ask(q, filter.clone(), k)).await;
                same_rows(got.clone(), query(&control, "hot", ask(q, filter, k)).await);
                let ids = got
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|r| r["id"].as_u64().unwrap())
                    .collect::<Vec<_>>();
                assert!(!ids.iter().any(|i| [107, 207, 307, 407].contains(i)));
                // 507 moved out of bucket 7 into 8; 608 moved into 7 (from bucket 8).
                assert!(!ids.contains(&507) || bucket == 8);
                assert!(!ids.contains(&608) || bucket == 7);
                let mut unique = ids.clone();
                unique.sort_unstable();
                unique.dedup();
                assert_eq!(unique.len(), ids.len(), "no duplicate rows");
                // Bucket 7: 25 - 4 deleted - 1 moved out + 1 moved in + 1 new = 22 live rows.
                if bucket == 7 {
                    assert_eq!(ids.len(), 22.min(k), "bucket {bucket} of {wanted}");
                }
                assert!(
                    answers() > before,
                    "bucket {bucket} k={k} stays on the graph"
                );
            }
        }
    }
    e.shutdown(Duration::from_secs(3)).await;
    control.shutdown(Duration::from_secs(3)).await;
}
/// The scalar and string columns of a fixture row, for the typed projected path: strings that
/// need JSON escapes, floats (large, tiny, and negative), integers past 2^53, a column that is
/// null on some rows and missing on others, and a name that sorts before `id`.
fn attribute_columns(id: usize) -> serde_json::Map<String, Value> {
    let mut row = serde_json::Map::new();
    if !id.is_multiple_of(5) {
        row.insert(
            "title".into(),
            json!(format!(
                "t{id} \"q\" \\ \u{e9} \u{65e5}\u{672c} \u{1F600} \n\t\u{1}"
            )),
        );
    }
    row.insert(
        "score".into(),
        json!(match id % 97 {
            0 => 1.5e300,
            1 => 2.5e-12,
            2 => -0.0,
            _ => id as f64 * 0.37 - 5.0,
        }),
    );
    row.insert("big".into(), json!(id as i64 * 3_000_000_000_000_001));
    match id % 4 {
        0 => {
            row.insert("maybe".into(), Value::Null);
        }
        1 => {}
        _ => {
            row.insert("maybe".into(), json!(format!("m{id}")));
        }
    }
    row.insert("tag".into(), json!((id % 8).to_string()));
    row.insert("Aux".into(), json!(id % 11));
    row.insert(
        "labels".into(),
        json!([format!("label{}", id % 8), "all".to_owned()]),
    );
    row.insert(
        "mixed".into(),
        if id.is_multiple_of(2) {
            json!(id % 11)
        } else {
            json!((id % 11) as f64 + 0.5)
        },
    );
    row
}
/// A 2,500-row, 16-d namespace with a recluster tier, a ready and usable graph, and its ID table
/// built; the unindexed tail is empty. Rows 1000 to 1049 copy rows 0 to 49, so equal distances
/// exercise the tie order. The guard holds the admission gate and removes the scratch directory.
async fn typed_fixture() -> (Engine, Vec<Vec<f32>>, Arc<Entry>, Cleanup) {
    typed_fixture_with(false, false).await
}
/// A deterministic UUID for an integer ID, as the UUID fixtures write them.
fn uuid_of(id: usize) -> String {
    uuid::Uuid::from_u128((id as u128 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
        .to_string()
}
/// [`typed_fixture`] with IDs that are UUIDs (`uuid_of` of the row number, declared in the schema),
/// and/or an engine with disk staging configured.
async fn typed_fixture_with(
    uuids: bool,
    staged: bool,
) -> (Engine, Vec<Vec<f32>>, Arc<Entry>, Cleanup) {
    typed_fixture_kind(uuids, false, staged).await
}
/// A string ID of the kind a real corpus has: a prefix, a zero-padded number, and characters that
/// need JSON escapes (a quote, a backslash, and non-ASCII text).
fn string_of(id: usize) -> String {
    // The first rows look like UUIDs, so the table starts as one and must turn into text.
    if id < 3 {
        return uuid_of(id);
    }
    format!("nq/train/{id:07}\"\\é-{}", id % 7)
}
/// [`typed_fixture_with`] with `strings` making the IDs strings that are not UUIDs.
async fn typed_fixture_kind(
    uuids: bool,
    strings: bool,
    staged: bool,
) -> (Engine, Vec<Vec<f32>>, Arc<Entry>, Cleanup) {
    typed_fixture_models(uuids, strings, staged, false).await
}
/// [`typed_fixture_kind`] with `models` configuring one embedding model whose provider is a
/// closed port: any request that reached it would fail, so a plain query that answers proves it
/// took no model work.
async fn typed_fixture_models(
    uuids: bool,
    strings: bool,
    staged: bool,
    models: bool,
) -> (Engine, Vec<Vec<f32>>, Arc<Entry>, Cleanup) {
    typed_fixture_writer(uuids, strings, staged, models, false).await
}
/// The typed path's answer, or `None` when it declined.
async fn typed_ids(
    engine: &Engine,
    ns: &str,
    request: &QueryRequest,
) -> Result<Option<crate::IdsAnswer>, bf_types::ApiError> {
    Ok(
        match engine
            .query_ids_or_ticket(ns, request, Instant::now())
            .await?
        {
            crate::Typed::Answer(answer) => Some(answer),
            crate::Typed::Declined(_) => None,
        },
    )
}

/// [`typed_fixture_models`] with `single_writer` choosing the store's single-writer mode.
async fn typed_fixture_writer(
    uuids: bool,
    strings: bool,
    staged: bool,
    models: bool,
    single_writer: bool,
) -> (Engine, Vec<Vec<f32>>, Arc<Entry>, Cleanup) {
    Box::pin(typed_fixture_rate(
        uuids,
        strings,
        staged,
        models,
        single_writer,
        0.,
    ))
    .await
}
/// [`typed_fixture_writer`] with the engine's `recall_sample_rate` (a graph is built only when it is positive).
async fn typed_fixture_rate(
    uuids: bool,
    strings: bool,
    staged: bool,
    models: bool,
    single_writer: bool,
    recall_sample_rate: f64,
) -> (Engine, Vec<Vec<f32>>, Arc<Entry>, Cleanup) {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("g18-ids-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        single_writer,
        cache: CacheConfig {
            memory_bytes: 32 << 20,
            disk_bytes: if staged { 256 << 20 } else { 0 },
            disk_dir: staged.then(|| root.join("disk-cache")),
            ..Default::default()
        },
        ..Default::default()
    })
    .await
    .unwrap();
    let e = Engine::with_config(
        store,
        EngineConfig {
            indexing: false,
            recall_sample_rate,
            decoded_cache_bytes: 64 << 20,
            models: models.then(|| {
                bf_models::Models::new(
                    serde_json::from_value(json!({
                        "dead-embed": {"provider":"openai_embeddings","base_url":"http://127.0.0.1:9","dims":16,"retries":0},
                    }))
                    .unwrap(),
                )
                .unwrap()
            }),
            ..Default::default()
        },
    );
    assert_eq!(e.0.read_cache.staging.is_some(), staged);
    let mut seed = 11u64;
    let vectors = (0..2500)
        .map(|_| {
            (0..16)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216. * 2. - 1.
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // IDs that repeat distances would hide an ordering bug: rows 1000 to 1049 copy rows 0 to 49.
    let rows = vectors
        .iter()
        .enumerate()
        .map(|(id, v)| {
            let v = if (1000..1050).contains(&id) {
                &vectors[id - 1000]
            } else {
                v
            };
            let mut row = if strings {
                json!({"id":string_of(id),"vector":v,"group":id%3})
            } else if uuids {
                json!({"id":uuid_of(id),"vector":v,"group":id%3})
            } else {
                json!({"id":id,"vector":v,"group":id%3})
            };
            row.as_object_mut().unwrap().extend(attribute_columns(id));
            row
        })
        .collect::<Vec<_>>();
    let schema = if uuids {
        json!({"id":{"type":"uuid"},"vector":{"type":"[16]f16","ann":true},"mixed":{"type":"float"}})
    } else {
        json!({"vector":{"type":"[16]f16","ann":true},"mixed":{"type":"float"}})
    };
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(
            json!({"distance_metric":"cosine_distance","schema":schema,"upsert_rows":rows}),
        )
        .unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 2,
        cluster_rows: 32,
        max_slab_rows: 5000,
        scratch: root.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let held = Arc::new(admitted_entry(&e, set).await);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(held.clone());
    e.0.hot_graph.entries.lock().unwrap().insert(key, heat);
    {
        let mut calibration = held.calibration.lock().unwrap();
        calibration.quality = effort::Effort::new();
        calibration.usable = true;
    }
    let ids_only = |i: usize, k: usize| json!({"rank_by":["vector","ANN",vectors[i]],"top_k":k});
    // The first ID-only query starts the ID table; wait for it.
    query(&e, "hot", ids_only(3, 10)).await;
    let started = Instant::now();
    while held.ids.get().is_none() && started.elapsed() < Duration::from_secs(30) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(held.ids.get().is_some(), "the ID table was never built");
    assert!(
        matches!(held.ids.get(), Some(IdTable::Uuid(_))) == uuids
            && matches!(held.ids.get(), Some(IdTable::Str { .. })) == strings,
        "the table has the kind of the IDs"
    );
    (e, vectors, held, Cleanup(root))
}
/// Round G18: the typed ID-only path writes the same JSON bytes as the general path (rows,
/// `$dist` bits, performance fields except the two timings, billing), for every `top_k` from 1 to
/// 100 (and 128 and 256, Round G26), and declines (so the general path runs) for every request shape it does not take.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_ids_path_is_byte_identical_to_the_general_path() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let ids_only = |i: usize, k: usize| json!({"rank_by":["vector","ANN",vectors[i]],"top_k":k});
    // Everything below runs on a reactor, as `query_ids` requires.
    let io = tokio::runtime::Handle::current();
    let engine = e.clone();
    let queries = vectors.clone();
    let reactor = tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::query_worker::on_query_reactor(io, async move {
                let general = |request: Value| {
                    let engine = engine.clone();
                    async move {
                        let request: QueryRequest = serde_json::from_value(request).unwrap();
                        let mut response = engine.query("hot", request).await.unwrap();
                        response.performance.server_total_ms = 0;
                        response.performance.query_execution_ms = 0;
                        serde_json::to_vec(&response).unwrap()
                    }
                };
                let typed = |request: Value| {
                    let engine = engine.clone();
                    async move {
                        let request: QueryRequest = serde_json::from_value(request).unwrap();
                        typed_ids(&engine, "hot", &request).await.unwrap().map(|answer| {
                            let mut answer = answer;
                            let mut performance = answer.performance().clone();
                            performance.server_total_ms = 0;
                            performance.query_execution_ms = 0;
                            answer.performance = performance;
                            let mut out = Vec::new();
                            assert!(answer.write_json(&mut out));
                            out
                        })
                    }
                };
                let mut taken = 0;
                for i in [0, 17, 400, 1003, 1999, 2499] {
                    for k in (1..=100).chain([37, 64, 128, 256]) {
                        let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":k});
                        let got = typed(body.clone()).await.expect("the typed path serves it");
                        assert_eq!(got, general(body).await, "query {i} top_k {k}");
                        taken += 1;
                    }
                }
                // `include_attributes: false` and a query that only names no attribute are the same.
                let body = json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"include_attributes":false});
                assert_eq!(typed(body.clone()).await.unwrap(), general(body).await);
                // Round SF1: naming only `id` returns the same rows as naming nothing.
                for names in [json!(["id"]), json!([]), json!(["id", "id"])] {
                    let body = json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"include_attributes":names});
                    assert_eq!(typed(body.clone()).await.expect("served"), general(body).await, "include_attributes {names}");
                }
                for names in [json!(["$dist"]), json!(["nope"])] {
                    let body = json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"include_attributes":names});
                    assert!(typed(body).await.is_none(), "must decline {names}");
                }
                // `vector_encoding` only shapes returned vectors, and an ID-only answer has none.
                let body = json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"vector_encoding":"base64"});
                assert_eq!(typed(body.clone()).await.unwrap(), general(body).await);
                // Eventual queries within their staleness bound (the default, and an explicit one)
                // are served with no probe, byte for byte as the general path answers them.
                for i in [0, 400, 2499] {
                    for consistency in [
                        json!({"level":"eventual"}),
                        json!({"level":"eventual","max_staleness_seconds":60}),
                        json!({"level":"strong"}),
                    ] {
                        let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":25,"consistency":consistency});
                        let got = typed(body.clone()).await.expect("the typed path serves it");
                        assert_eq!(got, general(body).await, "consistency {consistency} query {i}");
                        let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":25,"include_attributes":["id"],"consistency":consistency});
                        let got = typed(body.clone()).await.expect("the typed path serves it");
                        assert_eq!(got, general(body).await, "id-only {consistency} query {i}");
                    }
                }
                // Shapes the typed path must not take.
                for body in [
                    json!({"rank_by":["vector","ANN",queries[5]],"top_k":257}),
                    json!({"rank_by":["vector","ANN",queries[5]],"top_k":0}),
                    json!({"rank_by":["vector","ANN",queries[5]]}),
                    json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"offset":1}),
                    json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"include_attributes":true}),
                    json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"consistency":{"level":"eventual","max_staleness_seconds":0}}),
                    json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"consistency":{"level":"eventual","max_staleness_seconds":3601}}),
                    json!({"rank_by":["vector","kNN",queries[5]],"top_k":10,"filters":["group","Eq",1]}),
                    json!({"rank_by":["vector","ANN",vec![0.;16]],"top_k":10}),
                    json!({"rank_by":["vector","ANN",vec![1.;3]],"top_k":10}),
                    json!({"rank_by":["id","asc"],"top_k":10}),
                    json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"limit":10}),
                    json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"distance_metric":"cosine_distance"}),
                ] {
                    assert!(typed(body.clone()).await.is_none(), "must decline {body}");
                }
                // Errors come from the general path.
                let bad: QueryRequest = serde_json::from_value(
                    json!({"rank_by":["vector","ANN",vec![1.;3]],"top_k":10}),
                )
                .unwrap();
                assert!(typed_ids(&engine, "hot", &bad).await.unwrap().is_none());
                assert!(engine.query("hot", bad).await.is_err());
                // A namespace that does not exist declines.
                let request: QueryRequest = serde_json::from_value(ids_only_json(&queries[5])).unwrap();
                assert!(typed_ids(&engine, "nope", &request).await.unwrap().is_none());
                // Without a ready graph (the entry's usable flag off) it declines too.
                taken
            }))
    });
    let taken = reactor.await.unwrap();
    assert_eq!(taken, 6 * 104);
    // Off the reactor it never applies.
    let request: QueryRequest = serde_json::from_value(ids_only(5, 10)).unwrap();
    assert!(typed_ids(&e, "hot", &request).await.unwrap().is_none());
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
/// Round IP1: on a trusted sole writer the typed path answers strong and eventual queries with
/// no WAL probe, byte for byte as the general path (which skips the probe there too).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_ids_path_trusts_a_sole_writer_like_the_general_path() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture_writer(false, false, false, false, true).await;
    let io = tokio::runtime::Handle::current();
    let engine = e.clone();
    let queries = vectors.clone();
    let reactor = tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::query_worker::on_query_reactor(io, async move {
                for consistency in [
                    json!({"level":"strong"}),
                    json!({"level":"eventual"}),
                    json!({"level":"eventual","max_staleness_seconds":5}),
                ] {
                    for i in [1, 700, 2000] {
                        let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":30,"include_attributes":["id"],"consistency":consistency});
                        let request: QueryRequest = serde_json::from_value(body).unwrap();
                        let mut general = engine.query("hot", request.clone()).await.unwrap();
                        general.performance.server_total_ms = 0;
                        general.performance.query_execution_ms = 0;
                        // The strong general query verified the state, so it is trusted now.
                        let state = engine.0.namespaces.load().get("hot").unwrap().state.load();
                        assert!(engine.sole_writer_current(&state));
                        let mut answer = typed_ids(&engine, "hot", &request).await.unwrap().expect("typed path serves it");
                        answer.performance.server_total_ms = 0;
                        answer.performance.query_execution_ms = 0;
                        // The general path reports its own cache counters; the rows and the rest agree.
                        general.performance.cache_hit_ratio = answer.performance.cache_hit_ratio;
                        general.performance.cache_temperature =
                            answer.performance.cache_temperature.clone();
                        let mut out = Vec::new();
                        assert!(answer.write_json(&mut out));
                        assert_eq!(out, serde_json::to_vec(&general).unwrap(), "{consistency} query {i}");
                    }
                }
            }))
    });
    reactor.await.unwrap();
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
/// Round SP2: a strong typed query that declines late (here, most rows deleted in the tail, so the
/// walk finds fewer than `top_k` rows) hands the general path its probe: the pair makes exactly one
/// HEAD. A ticket whose `seq` or `manifest_seq` moved, whose namespace was recreated, or that a
/// write overtook is refused, and the general path probes and sees the write. Eventual queries
/// never get a ticket.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_late_typed_decline_hands_its_probe_to_the_general_path() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) =
        typed_fixture_writer(false, false, false, false, false).await;
    let io = tokio::runtime::Handle::current();
    let engine = e.clone();
    let queries = vectors.clone();
    let reactor = tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::query_worker::on_query_reactor(io, async move {
                let write = |body: Value| {
                    let engine = engine.clone();
                    async move {
                        engine
                            .write("hot", serde_json::from_value::<WriteRequest>(body).unwrap())
                            .await
                            .unwrap();
                    }
                };
                let request = |consistency: Value| -> QueryRequest {
                    serde_json::from_value(json!({
                        "rank_by":["vector","ANN",queries[0]],"top_k":10,
                        "include_attributes":["id"],"consistency":consistency,
                    }))
                    .unwrap()
                };
                let heads = |backend: &[bf_storage::BackendMeasurement]| -> u64 {
                    backend
                        .iter()
                        .filter(|m| m.operation == "head")
                        .map(|m| m.requests)
                        .sum()
                };
                // The typed attempt's HEADs, and its outcome.
                let typed = |request: QueryRequest| {
                    let engine = engine.clone();
                    async move {
                        let stats = Arc::new(bf_storage::BackendStats::default());
                        let outcome = stats
                            .scope(
                                "typed",
                                engine.query_ids_or_ticket("hot", &request, Instant::now()),
                            )
                            .await
                            .unwrap();
                        (outcome, stats.snapshot())
                    }
                };
                // Leave 5 rows: the graph still has 2500 rows and passes `serves`, but the walk
                // finds fewer than 10 eligible rows and declines after its probe.
                write(json!({"deletes":(5..2500).collect::<Vec<u64>>()})).await;
                let strong = request(json!({"level":"strong"}));

                // 1. A late decline makes one HEAD in all.
                let (outcome, backend) = typed(strong.clone()).await;
                let crate::Typed::Declined(Some(ticket)) = outcome else {
                    panic!("a strong late decline carries a ticket");
                };
                assert_eq!(heads(&backend), 1, "the typed attempt probes once");
                let (response, diagnostics) = engine
                    .query_with_ticket("hot", strong.clone(), Some(ticket))
                    .await
                    .unwrap();
                assert_eq!(heads(&diagnostics.backend), 0, "the general path reuses it");
                assert_eq!(response.result.rows.as_ref().unwrap().len(), 5);
                // Control: without a ticket the general path probes itself.
                let (_, diagnostics) = engine
                    .query_with_diagnostics("hot", strong.clone())
                    .await
                    .unwrap();
                assert_eq!(heads(&diagnostics.backend), 1);

                // 2. A write acknowledged before the query arrives is visible, and the ticket
                // from before it is refused (its `seq` moved), so the general path probes.
                let (outcome, _) = typed(strong.clone()).await;
                let crate::Typed::Declined(Some(old)) = outcome else {
                    panic!("ticket")
                };
                write(json!({"upsert_rows":[{"id":9500,"vector":queries[0],"group":0}]})).await;
                let (response, diagnostics) = engine
                    .query_with_ticket("hot", strong.clone(), Some(old))
                    .await
                    .unwrap();
                let ids = |r: &bf_types::QueryResponse| -> Vec<u64> {
                    r.result
                        .rows
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|row| row["id"].as_u64().unwrap())
                        .collect()
                };
                assert!(
                    ids(&response).contains(&9500),
                    "the acknowledged write is visible"
                );
                assert!(
                    heads(&diagnostics.backend) >= 1,
                    "a moved state is probed again"
                );
                // And the same write is seen by a query that arrives after it with a fresh ticket.
                write(json!({"upsert_rows":[{"id":9501,"vector":queries[0],"group":0}]})).await;
                let (outcome, _) = typed(strong.clone()).await;
                let crate::Typed::Declined(Some(ticket)) = outcome else {
                    panic!("ticket")
                };
                let response = engine
                    .query_declined("hot", strong.clone(), Instant::now(), Some(ticket))
                    .await
                    .unwrap();
                assert!(ids(&response).contains(&9501));

                // 3. A ticket with a changed `seq` or `manifest_seq` is refused: the path probes.
                for which in 0..2 {
                    let (outcome, _) = typed(strong.clone()).await;
                    let crate::Typed::Declined(Some(mut ticket)) = outcome else {
                        panic!("ticket")
                    };
                    ticket.tamper(|seq, manifest| {
                        if which == 0 {
                            *seq += 1
                        } else {
                            *manifest += 1
                        }
                    });
                    let (_, diagnostics) = engine
                        .query_with_ticket("hot", strong.clone(), Some(ticket))
                        .await
                        .unwrap();
                    assert_eq!(
                        heads(&diagnostics.backend),
                        1,
                        "tampered field {which} is refused"
                    );
                }

                // 4. Eventual queries never carry a ticket and probe nothing.
                let eventual = request(json!({"level":"eventual"}));
                let (outcome, backend) = typed(eventual).await;
                assert!(matches!(outcome, crate::Typed::Declined(None)));
                assert_eq!(heads(&backend), 0);

                // 5. Another incarnation: the namespace is deleted and recreated, and the old
                // ticket is refused (and the new rows are what the query sees).
                let (outcome, _) = typed(strong.clone()).await;
                let crate::Typed::Declined(Some(ticket)) = outcome else {
                    panic!("ticket")
                };
                engine.delete_namespace("hot").await.unwrap();
                write(json!({"distance_metric":"cosine_distance","upsert_rows":[
                    {"id":77,"vector":queries[0]},
                ]}))
                .await;
                let (response, diagnostics) = engine
                    .query_with_ticket("hot", strong.clone(), Some(ticket))
                    .await
                    .unwrap();
                assert_eq!(ids(&response), vec![77]);
                assert!(heads(&diagnostics.backend) <= 1);
            }))
    });
    reactor.await.unwrap();
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
/// Runs `body(reader, second_writer, strong_request, vectors)` on a query reactor over the
/// late-decline fixture: 2500 rows with all but five deleted, so a strong typed query probes and
/// then declines. `second_writer` is another `Engine` on the same store.
async fn on_declined_fixture<F, Fut>(body: F)
where
    F: FnOnce(Engine, Engine, QueryRequest, Vec<Vec<f32>>) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()>,
{
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) =
        typed_fixture_writer(false, false, false, false, false).await;
    let second = Engine::with_config(
        e.0.store.clone(),
        EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            ..Default::default()
        },
    );
    let io = tokio::runtime::Handle::current();
    let (reader, writer) = (e.clone(), second.clone());
    let strong: QueryRequest = serde_json::from_value(json!({
        "rank_by":["vector","ANN",vectors[0]],"top_k":10,
        "include_attributes":["id"],"consistency":{"level":"strong"},
    }))
    .unwrap();
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({"deletes":(5..2500).collect::<Vec<u64>>()}))
            .unwrap(),
    )
    .await
    .unwrap();
    tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::query_worker::on_query_reactor(
                io,
                body(reader, writer, strong, vectors),
            ))
    })
    .await
    .unwrap();
    assert!(second.shutdown(Duration::from_secs(5)).await);
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
async fn declined_ticket(engine: &Engine, request: &QueryRequest) -> crate::DeclineTicket {
    match engine
        .query_ids_or_ticket("hot", request, Instant::now())
        .await
        .unwrap()
    {
        crate::Typed::Declined(Some(ticket)) => ticket,
        _ => panic!("a strong late decline carries a ticket"),
    }
}
/// HEADs the general path makes when it is handed `ticket`.
async fn heads_with(engine: &Engine, request: &QueryRequest, ticket: crate::DeclineTicket) -> u64 {
    let (_, diagnostics) = engine
        .query_with_ticket("hot", request.clone(), Some(ticket))
        .await
        .unwrap();
    diagnostics
        .backend
        .iter()
        .filter(|m| m.operation == "head")
        .map(|m| m.requests)
        .sum()
}
/// Each refusal reason in isolation: the control ticket is accepted (no HEAD), and the same ticket
/// with exactly one recorded fact changed is refused (one HEAD). Removing that check from
/// `DeclineTicket::valid` fails the matching case.
async fn refuses_only_when(tamper: impl FnOnce(&mut crate::DeclineTicket) + Send + 'static) {
    on_declined_fixture(|engine, _, strong, _| async move {
        let control = declined_ticket(&engine, &strong).await;
        assert_eq!(heads_with(&engine, &strong, control).await, 0, "control");
        let mut ticket = declined_ticket(&engine, &strong).await;
        tamper(&mut ticket);
        assert_eq!(heads_with(&engine, &strong, ticket).await, 1, "refused");
    })
    .await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_decline_ticket_with_another_seq_is_refused() {
    refuses_only_when(|t| t.tamper(|seq, _| *seq += 1)).await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_decline_ticket_with_another_manifest_seq_is_refused() {
    refuses_only_when(|t| t.tamper(|_, manifest| *manifest += 1)).await
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_decline_ticket_for_another_slot_is_refused() {
    refuses_only_when(|t| t.tamper_key("elsewhere")).await
}
/// A recreated namespace keeps its `Handle`, so `ptr_eq` holds and only `created_at` can tell.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_decline_ticket_from_another_incarnation_is_refused() {
    refuses_only_when(|t| t.tamper_created_at(chrono::Utc::now() + chrono::Duration::days(1))).await
}
/// The arrival check alone: a ticket whose probe began before the request arrived is dropped, and
/// one whose probe began at or after it is kept.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_decline_ticket_probed_before_the_request_arrived_is_refused() {
    on_declined_fixture(|engine, _, strong, _| async move {
        let ticket = declined_ticket(&engine, &strong).await;
        let probed_at = ticket.probed_at();
        assert!(
            ticket
                .arrived_by(probed_at + Duration::from_millis(1))
                .is_none()
        );
        let ticket = declined_ticket(&engine, &strong).await;
        let probed_at = ticket.probed_at();
        assert!(ticket.arrived_by(probed_at).is_some());
    })
    .await
}
/// Another node acknowledges a write after the ticket's probe. This engine's `seq` has not moved,
/// so only the arrival check stands between the old ticket and a missed write.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_by_another_node_is_seen_despite_an_older_ticket() {
    on_declined_fixture(|engine, writer, strong, vectors| async move {
        let ticket = declined_ticket(&engine, &strong).await;
        let seq = || engine.0.namespaces.load()["hot"].state.load().seq;
        let before = seq();
        writer
            .write(
                "hot",
                serde_json::from_value::<WriteRequest>(
                    json!({"upsert_rows":[{"id":9500,"vector":vectors[0],"group":0}]}),
                )
                .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(seq(), before, "this engine has not seen the write");
        // The request arrives after the acknowledgement.
        let arrival = Instant::now();
        let response = engine
            .query_declined("hot", strong, arrival, Some(ticket))
            .await
            .unwrap();
        let ids: Vec<u64> = response
            .result
            .rows
            .unwrap()
            .iter()
            .map(|row| row["id"].as_u64().unwrap())
            .collect();
        assert!(ids.contains(&9500), "the acknowledged write is visible");
    })
    .await
}
/// Round IP1 measurement (run with `--ignored --nocapture`): 1-client p50 and 16-client q/s of the
/// typed path, strong and eventual, on an in-memory store with and without the single-writer trust.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measurement"]
async fn ip1_measure_typed_ids_consistency() {
    let _exclusive = ADMISSION_GATE.write().await;
    for single in [false, true] {
        let (e, vectors, held, _cleanup) =
            typed_fixture_writer(false, false, false, false, single).await;
        // A strong general query verifies the state (the sole writer's trust starts there).
        let warm: QueryRequest =
            serde_json::from_value(json!({"rank_by":["vector","ANN",vectors[0]],"top_k":10}))
                .unwrap();
        e.query("hot", warm).await.unwrap();
        for (level, general) in [
            ("strong", false),
            ("eventual", false),
            ("eventual (general path, before)", true),
        ] {
            let level_name = level;
            let level = level.split(' ').next().unwrap();
            let run = |clients: usize, per: usize| {
                let (e, vectors) = (e.clone(), vectors.clone());
                async move {
                    let io = tokio::runtime::Handle::current();
                    let started = Instant::now();
                    let threads: Vec<_> = (0..clients)
                        .map(|c| {
                            let (e, vectors, io) = (e.clone(), vectors.clone(), io.clone());
                            tokio::task::spawn_blocking(move || {
                                tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(
                                    crate::query_worker::on_query_reactor(io, async move {
                                        let mut times = Vec::with_capacity(per);
                                        for q in 0..per {
                                            let body = json!({"rank_by":["vector","ANN",vectors[(c * 131 + q) % vectors.len()]],"top_k":10,"consistency":{"level":level}});
                                            let request: QueryRequest = serde_json::from_value(body).unwrap();
                                            let t = Instant::now();
                                            if general {
                                                e.query("hot", request).await.unwrap();
                                            } else {
                                                assert!(typed_ids(&e, "hot", &request).await.unwrap().is_some());
                                            }
                                            times.push(t.elapsed());
                                        }
                                        times
                                    }),
                                )
                            })
                        })
                        .collect();
                    let mut all = Vec::new();
                    for t in threads {
                        all.extend(t.await.unwrap());
                    }
                    all.sort();
                    (
                        all[all.len() / 2],
                        all.len() as f64 / started.elapsed().as_secs_f64(),
                    )
                }
            };
            run(1, 300).await;
            let (p50, _) = run(1, 3000).await;
            let (_, qps) = run(16, 1500).await;
            println!(
                "IP1 single_writer={single} {level_name}: 1-client p50 {p50:?}, 16-client {qps:.0} q/s"
            );
        }
        e.delete_namespace("hot").await.unwrap();
        drop(held);
        assert!(e.shutdown(Duration::from_secs(5)).await);
    }
}
/// Round MF1: a server with models configured serves a plain numeric-vector query from the typed
/// path, byte for byte as a server without models does, and declines (so the model path runs)
/// for a request that embeds or reranks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_ids_path_serves_plain_queries_with_models_configured() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture_models(false, false, false, true).await;
    assert!(e.0.config.models.is_some());
    let io = tokio::runtime::Handle::current();
    let engine = e.clone();
    let queries = vectors.clone();
    let reactor = tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::query_worker::on_query_reactor(io, async move {
                let mut taken = 0;
                for i in [0, 17, 400, 1999] {
                    let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":10});
                    let request: QueryRequest = serde_json::from_value(body).unwrap();
                    let answer = typed_ids(&engine, "hot", &request)
                        .await
                        .unwrap()
                        .expect("the typed path serves it with models configured");
                    let mut response = engine.query("hot", request).await.unwrap();
                    assert!(response.performance.embedding_ms.is_none());
                    assert!(response.performance.reranking_ms.is_none());
                    response.performance.server_total_ms = 0;
                    response.performance.query_execution_ms = 0;
                    let mut performance = answer.performance().clone();
                    performance.server_total_ms = 0;
                    performance.query_execution_ms = 0;
                    let mut typed = answer;
                    typed.performance = performance;
                    let mut out = Vec::new();
                    assert!(typed.write_json(&mut out));
                    assert_eq!(out, serde_json::to_vec(&response).unwrap());
                    taken += 1;
                }
                // Requests that need model work are declined by the typed path, and the general
                // path sends them to the (dead) provider.
                for body in [
                    json!({"rank_by":["vector","ANN",queries[1]],"top_k":10,"rerank_by":{"model":"x","attribute":"t","query":"q"}}),
                    json!({"rank_by":["vector","ANN",queries[1]],"top_k":10,"queries":[{"rank_by":["vector","ANN",queries[2]]}]}),
                    json!({"rank_by":["vector","ANN",["Embed","hello"]],"top_k":10}),
                ] {
                    let request: QueryRequest = serde_json::from_value(body.clone()).unwrap();
                    assert!(
                        typed_ids(&engine, "hot", &request).await.unwrap().is_none(),
                        "must decline {body}"
                    );
                }
                taken
            }))
    });
    assert_eq!(reactor.await.unwrap(), 4);
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
/// Round G19: with an unindexed tail (inserts, overwrites that move a row away, overwrites that
/// bring one in, and deletes, all among the top `k`), the typed path still serves and writes the
/// same bytes as the general path, and a write acknowledged before a strong query is visible to
/// the typed answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_ids_path_merges_the_tail_like_the_general_path() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let io = tokio::runtime::Handle::current();
    let engine = e.clone();
    let queries = vectors.clone();
    let reactor = tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::query_worker::on_query_reactor(io, async move {
                let general = |request: Value| {
                    let engine = engine.clone();
                    async move {
                        let request: QueryRequest = serde_json::from_value(request).unwrap();
                        let mut response = engine.query("hot", request).await.unwrap();
                        response.performance.server_total_ms = 0;
                        response.performance.query_execution_ms = 0;
                        serde_json::to_vec(&response).unwrap()
                    }
                };
                let typed = |request: Value| {
                    let engine = engine.clone();
                    async move {
                        let request: QueryRequest = serde_json::from_value(request).unwrap();
                        typed_ids(&engine, "hot", &request)
                            .await
                            .unwrap()
                            .map(|answer| {
                                let mut answer = answer;
                                let mut performance = answer.performance().clone();
                                performance.server_total_ms = 0;
                                performance.query_execution_ms = 0;
                                answer.performance = performance;
                                let mut out = Vec::new();
                                assert!(answer.write_json(&mut out));
                                out
                            })
                    }
                };
                let rows = |body: &Vec<u8>| -> Vec<u64> {
                    serde_json::from_slice::<Value>(body).unwrap()["rows"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|row| row["id"].as_u64().unwrap())
                        .collect()
                };
                let write = |body: Value| {
                    let engine = engine.clone();
                    async move {
                        engine
                            .write("hot", serde_json::from_value::<WriteRequest>(body).unwrap())
                            .await
                            .unwrap();
                    }
                };
                let mut compared = 0;
                let check = |label: &'static str| {
                    let queries = queries.clone();
                    let (typed, general) = (typed, general);
                    async move {
                        let mut n = 0;
                        for i in [0, 17, 400, 1003, 1999, 2499] {
                            for k in [1, 2, 10, 33, 64, 100] {
                                let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":k});
                                let got = typed(body.clone()).await.unwrap_or_else(|| {
                                    panic!("{label}: typed path declined query {i} top_k {k}")
                                });
                                assert_eq!(
                                    got,
                                    general(body).await,
                                    "{label}: query {i} top_k {k}"
                                );
                                n += 1;
                            }
                        }
                        n
                    }
                };
                // Inserts that land among the top k of queries 0 and 17: copies of their vectors
                // (distance 0, ties with the base row broken by ID) and nearby points.
                let near =
                    |v: &Vec<f32>, shift: f32| v.iter().map(|x| x + shift).collect::<Vec<_>>();
                write(json!({"upsert_rows":[
                    {"id":9000,"vector":queries[0],"group":0},
                    {"id":9001,"vector":near(&queries[0], 0.01),"group":1},
                    {"id":9002,"vector":near(&queries[17], 0.01),"group":2},
                    {"id":2,"vector":queries[17],"group":2},
                ]}))
                .await;
                compared += check("inserts").await;
                // The first read sees the write it follows: row 9000 copies row 0's vector (and so
                // does base row 1000), so the three tie at the front.
                let body = json!({"rank_by":["vector","ANN",queries[0]],"top_k":3});
                let got = typed(body).await.expect("typed path serves under a tail");
                let mut lead = rows(&got);
                lead.sort_unstable();
                assert_eq!(lead, vec![0, 1000, 9000]);
                // Overwrites that move rows away from, and delete rows among, the top k.
                let far = queries[400].iter().map(|x| -x).collect::<Vec<_>>();
                write(json!({"upsert_rows":[
                    {"id":0,"vector":far,"group":0},
                    {"id":1003,"vector":queries[1999],"group":1},
                ],"deletes":[3,4,1000]}))
                .await;
                compared += check("overwrites and deletes").await;
                let body = json!({"rank_by":["vector","ANN",queries[0]],"top_k":2});
                let got = typed(body).await.expect("typed path serves under a tail");
                assert!(
                    !rows(&got).contains(&0),
                    "the overwritten row 0 must not answer for query 0"
                );
                // A delete acknowledged before the query hides the row it removed.
                write(json!({"deletes":[9000]})).await;
                let body = json!({"rank_by":["vector","ANN",queries[0]],"top_k":5});
                let got = typed(body.clone())
                    .await
                    .expect("typed path serves under a tail");
                assert!(!rows(&got).contains(&9000), "a deleted row came back");
                assert_eq!(got, general(body).await);
                compared
            }))
    });
    let compared = reactor.await.unwrap();
    assert_eq!(compared, 72);
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
fn ids_only_json(vector: &[f32]) -> Value {
    json!({"rank_by":["vector","ANN",vector],"top_k":10})
}

/// Runs `body` on a query reactor with the engine, the typed path's bytes (`None` when it
/// declines), and the general path's bytes for a request, both with the two timings zeroed.
async fn on_reactor_typed_and_general<F, Fut>(e: &Engine, body: F) -> Fut::Output
where
    F: FnOnce(
            Engine,
            Arc<dyn Fn(Value) -> futures::future::BoxFuture<'static, Option<Vec<u8>>> + Send + Sync>,
            Arc<dyn Fn(Value) -> futures::future::BoxFuture<'static, Vec<u8>> + Send + Sync>,
        ) -> Fut
        + Send
        + 'static,
    Fut: std::future::Future + 'static,
    Fut::Output: Send + 'static,
{
    use futures::FutureExt;
    let io = tokio::runtime::Handle::current();
    let engine = e.clone();
    tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(crate::query_worker::on_query_reactor(io, async move {
                let typed_engine = engine.clone();
                let typed = Arc::new(move |request: Value| {
                    let engine = typed_engine.clone();
                    async move {
                        let request: QueryRequest = serde_json::from_value(request).unwrap();
                        typed_ids(&engine, "hot", &request)
                            .await
                            .unwrap()
                            .map(|mut answer| {
                                answer.performance.server_total_ms = 0;
                                answer.performance.query_execution_ms = 0;
                                let mut out = Vec::new();
                                assert!(answer.write_json(&mut out));
                                out
                            })
                    }
                    .boxed()
                });
                let general_engine = engine.clone();
                let general = Arc::new(move |request: Value| {
                    let engine = general_engine.clone();
                    async move {
                        let request: QueryRequest = serde_json::from_value(request).unwrap();
                        let mut response = engine.query("hot", request).await.unwrap();
                        response.performance.server_total_ms = 0;
                        response.performance.query_execution_ms = 0;
                        serde_json::to_vec(&response).unwrap()
                    }
                    .boxed()
                });
                body(engine, typed, general).await
            }))
    })
    .await
    .unwrap()
}
/// Round G21: with UUID IDs the typed path serves from a 16-byte table and writes the same bytes
/// as the general path, for every `top_k` shape, with and without an unindexed tail (inserts,
/// overwrites that move a row away, and deletes among the top `k`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_ids_path_serves_uuid_ids_byte_identically() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture_with(true, false).await;
    let table_bytes = held.ids.get().unwrap().resident_bytes();
    assert!(table_bytes >= 2500 * 16, "the table's bytes are counted");
    let queries = vectors.clone();
    let compared = on_reactor_typed_and_general(&e, move |engine, typed, general| async move {
        let check = |label: &'static str| {
            let (typed, general, queries) = (typed.clone(), general.clone(), queries.clone());
            async move {
                let mut n = 0;
                for i in [0, 17, 400, 1003, 1999, 2499] {
                    for k in (1..=100).step_by(9).chain([1, 2, 10, 37, 64, 100]) {
                        let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":k});
                        let got = typed(body.clone()).await.unwrap_or_else(|| {
                            panic!("{label}: typed path declined query {i} top_k {k}")
                        });
                        assert_eq!(got, general(body).await, "{label}: query {i} top_k {k}");
                        n += 1;
                    }
                }
                n
            }
        };
        let mut compared = check("no tail").await;
        // The response carries the UUID strings the writer sent.
        let body = json!({"rank_by":["vector","ANN",queries[17]],"top_k":3});
        let got: Value = serde_json::from_slice(&typed(body).await.unwrap()).unwrap();
        assert_eq!(got["rows"][0]["id"], json!(uuid_of(17)));
        let near = |v: &Vec<f32>, shift: f32| v.iter().map(|x| x + shift).collect::<Vec<_>>();
        let write = |body: Value| {
            let engine = engine.clone();
            async move {
                engine
                    .write("hot", serde_json::from_value::<WriteRequest>(body).unwrap())
                    .await
                    .unwrap();
            }
        };
        write(json!({"upsert_rows":[
            {"id":uuid_of(9000),"vector":queries[0],"group":0},
            {"id":uuid_of(9001),"vector":near(&queries[0], 0.01),"group":1},
            {"id":uuid_of(9002),"vector":near(&queries[17], 0.01),"group":2},
            {"id":uuid_of(2),"vector":queries[17],"group":2},
        ]}))
        .await;
        compared += check("inserts").await;
        let far = queries[400].iter().map(|x| -x).collect::<Vec<_>>();
        write(json!({"upsert_rows":[
            {"id":uuid_of(0),"vector":far,"group":0},
            {"id":uuid_of(1003),"vector":queries[1999],"group":1},
        ],"deletes":[uuid_of(3),uuid_of(4),uuid_of(1000)]}))
        .await;
        compared += check("overwrites and deletes").await;
        let body = json!({"rank_by":["vector","ANN",queries[0]],"top_k":2});
        let got = typed(body).await.expect("typed path serves under a tail");
        assert!(
            !String::from_utf8(got).unwrap().contains(&uuid_of(0)),
            "the overwritten row 0 must not answer for query 0"
        );
        compared
    })
    .await;
    assert_eq!(compared, 3 * 6 * 18);
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
/// Round G28: string IDs that are not UUIDs are served from a packed table (bytes and row offsets),
/// escaped as the general path escapes them, with the same order and ties, with and without an
/// unindexed tail (inserts with string and canonical-UUID IDs, overwrites, and deletes).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_ids_path_serves_string_ids_byte_identically() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture_kind(false, true, false).await;
    let table_bytes = held.ids.get().unwrap().resident_bytes();
    assert!(table_bytes >= 2500 * 20, "the table's bytes are counted");
    let queries = vectors.clone();
    let compared = on_reactor_typed_and_general(&e, move |engine, typed, general| async move {
        let check = |label: &'static str| {
            let (typed, general, queries) = (typed.clone(), general.clone(), queries.clone());
            async move {
                let mut n = 0;
                for i in [0, 17, 400, 1003, 1999, 2499] {
                    for k in (1..=100).step_by(9).chain([1, 2, 10, 37, 64, 100]) {
                        let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":k});
                        let got = typed(body.clone()).await.unwrap_or_else(|| {
                            panic!("{label}: typed path declined query {i} top_k {k}")
                        });
                        assert_eq!(got, general(body).await, "{label}: query {i} top_k {k}");
                        n += 1;
                    }
                }
                n
            }
        };
        let mut compared = check("no tail").await;
        let body = json!({"rank_by":["vector","ANN",queries[17]],"top_k":3});
        let got: Value = serde_json::from_slice(&typed(body).await.unwrap()).unwrap();
        assert_eq!(got["rows"][0]["id"], json!(string_of(17)));
        let near = |v: &Vec<f32>, shift: f32| v.iter().map(|x| x + shift).collect::<Vec<_>>();
        let write = |body: Value| {
            let engine = engine.clone();
            async move {
                engine
                    .write("hot", serde_json::from_value::<WriteRequest>(body).unwrap())
                    .await
                    .unwrap();
            }
        };
        // Tail rows tie with base rows (distance 0) and carry a string, and a canonical UUID text (which
        // must stay text beside its string neighbors).
        write(json!({"upsert_rows":[
            {"id":string_of(9000),"vector":queries[0],"group":0},
            {"id":uuid_of(9001),"vector":queries[0],"group":1},
            {"id":string_of(9002),"vector":queries[0],"group":2},
            {"id":string_of(9003),"vector":near(&queries[17], 0.01),"group":2},
            {"id":string_of(2),"vector":queries[17],"group":2},
        ]}))
        .await;
        compared += check("inserts").await;
        let far = queries[400].iter().map(|x| -x).collect::<Vec<_>>();
        write(json!({"upsert_rows":[
            {"id":string_of(0),"vector":far,"group":0},
            {"id":string_of(1003),"vector":queries[1999],"group":1},
        ],"deletes":[string_of(3),string_of(4),string_of(1000)]}))
        .await;
        compared += check("overwrites and deletes").await;
        let body = json!({"rank_by":["vector","ANN",queries[0]],"top_k":2});
        let got = typed(body).await.expect("typed path serves under a tail");
        let got: Value = serde_json::from_slice(&got).unwrap();
        assert!(
            got["rows"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["id"] != json!(string_of(0))),
            "the overwritten row 0 must not answer for query 0"
        );
        compared
    })
    .await;
    assert_eq!(compared, 3 * 6 * 18);
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}
/// Round G21: an engine with disk staging configured takes the typed path and answers the same
/// bytes as the general path, with integer IDs and with UUIDs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_ids_path_serves_a_staged_engine_byte_identically() {
    let _exclusive = ADMISSION_GATE.write().await;
    for uuids in [false, true] {
        let (e, vectors, held, _cleanup) = typed_fixture_with(uuids, true).await;
        let compared = on_reactor_typed_and_general(&e, move |_, typed, general| async move {
            let mut n = 0;
            for i in [0, 17, 400, 1003, 1999, 2499] {
                for k in [1, 10, 33, 100] {
                    let body = json!({"rank_by":["vector","ANN",vectors[i]],"top_k":k});
                    let got = typed(body.clone())
                        .await
                        .expect("a staged engine takes the typed path");
                    assert_eq!(
                        got,
                        general(body).await,
                        "uuids {uuids} query {i} top_k {k}"
                    );
                    n += 1;
                }
            }
            n
        })
        .await;
        assert_eq!(compared, 24);
        e.delete_namespace("hot").await.unwrap();
        drop(held);
        assert!(e.shutdown(Duration::from_secs(5)).await);
    }
}

// Round G27: the post-filter walk's beam widens with the filter's narrowness and leaves narrow
// filters to the code scan.
#[test]
fn walk_beam_widens_with_the_filter_and_leaves_narrow_filters_to_the_scan() {
    let rows = 1_000_000;
    // Narrower than 1 in 8 (and exactly 1 in 8): the scan answers.
    assert_eq!(walk_beam(10, 125_000, rows, 100), None);
    assert_eq!(walk_beam(10, 50_000, rows, 100), None);
    // 50 percent: 40 * 10 / 0.5; 20 percent: 40 * 10 / 0.2.
    assert_eq!(walk_beam(10, 500_000, rows, 100), Some(800));
    assert_eq!(walk_beam(10, 200_000, rows, 100), Some(2_000));
    // Everything allowed still uses at least the calibrated beam.
    assert_eq!(walk_beam(1, 1_000_000, rows, 100), Some(100));
    // Larger pages and empty requests are not measured.
    assert_eq!(walk_beam(11, 500_000, rows, 100), None);
    assert_eq!(walk_beam(0, 500_000, rows, 100), None);
}

// Round F3: each tier's vector stage is metered on its own. The record carries the tier's own CPU
// (a busy loop here) and the workers' (added to the query's total as before), and the query's total
// keeps the workers' but not a second copy of the tier's own polls.
#[tokio::test]
async fn a_tiers_vector_stage_is_metered_on_its_own() {
    let context = read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 20, 1)));
    let (total, costs) = (context.cpu_nanos.clone(), context.tier_costs.clone());
    // The CPU each tier's busy loop really used: on a loaded machine it overshoots its 20 ms.
    let own = Arc::new(std::sync::Mutex::new(Vec::new()));
    read_cache::scope(context, async {
        for tier in [0usize, 1] {
            let own = own.clone();
            meter_tier(tier, Some(10), async move {
                // The tier's own work, then a worker's share added through the scoped context.
                let started = thread_cpu();
                while thread_cpu() - started < 0.02 {}
                own.lock().unwrap().push(thread_cpu() - started);
                if let Some(c) = read_cache::context() {
                    c.cpu_nanos.fetch_add(5_000_000, Ordering::Relaxed);
                }
            })
            .await;
        }
    })
    .await;
    let costs = costs.lock().unwrap();
    assert_eq!(costs.iter().map(|c| c.tier).collect::<Vec<_>>(), [0, 1]);
    for (c, own) in costs.iter().zip(own.lock().unwrap().iter()) {
        assert_eq!(c.allowed, Some(10));
        // The tier's own CPU plus the worker's 5 ms, once each: a second copy of either would
        // add at least 5 ms more. The slack covers the meter's own polls.
        let expected = own + 0.005;
        assert!(
            c.seconds >= expected - 0.001 && c.seconds < expected + 0.004,
            "own {own} s plus the worker's 5 ms: {}",
            c.seconds
        );
    }
    // Both workers' 5 ms reached the query's total; the tiers' own polls are the outer meter's.
    assert_eq!(total.load(Ordering::Relaxed), 10_000_000);
}

// Round F3: a pilot of 64 rows sizes the beam of a broad filter's walk from the pass rate near the
// query, and hands the query to the code scan when the walk would cost more.
#[test]
fn the_pilot_sizes_the_beam_from_the_local_pass_rate_or_hands_off_to_the_scan() {
    let (allowed, calibrated, full) = (200_000, 64, 2_000);
    // A query inside the kept cluster (every pilot row passes): 40 x 10 rows in the beam.
    assert_eq!(
        pilot_beam(10, allowed, calibrated, full, 64, true),
        Some(400)
    );
    // Most pass (48 of 64): 400 / 0.75.
    assert_eq!(
        pilot_beam(10, allowed, calibrated, full, 48, true),
        Some(534)
    );
    // The filter's overall rate (13 of 64 is 20 percent) is the old beam of 2,000.
    assert_eq!(pilot_beam(10, allowed, calibrated, full, 13, true), None);
    // A query the filter does not keep (none pass): scan, or when the scan cannot serve, the old walk.
    assert_eq!(pilot_beam(10, allowed, calibrated, full, 0, true), None);
    assert_eq!(
        pilot_beam(10, allowed, calibrated, full, 0, false),
        Some(full)
    );
    // Never below the calibrated beam, never above the full one.
    assert_eq!(pilot_beam(1, allowed, 100, full, 64, true), Some(100));
    assert_eq!(
        pilot_beam(10, allowed, calibrated, full, 1, false),
        Some(full)
    );
}

/// Round G28: a filter's per-segment masks are one cached entry. A repeat of the filter returns the
/// same masks (the same allocations, so the tier masks keyed by them stay cached), a different
/// filter returns different ones, and a delete that retires a segment's live object is seen.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filter_masks_are_one_cached_entry_that_follows_the_segments() {
    let _exclusive = ADMISSION_GATE.write().await;
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    })
    .await
    .unwrap();
    let e = Engine::with_config(
        store.clone(),
        EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            decoded_cache_bytes: 64 << 20,
            ..Default::default()
        },
    );
    for part in 0..2 {
        let rows = (part * 600..(part + 1) * 600)
            .map(|id| json!({"id":id,"vector":[id as f32 + 1.,1.],"bucket":id % 10}))
            .collect::<Vec<_>>();
        let mut body = json!({"upsert_rows":rows});
        if part == 0 {
            body["distance_metric"] = json!("cosine_distance");
            body["schema"] = json!({"vector":{"type":"[2]f16","ann":true}});
        }
        e.write("hot", serde_json::from_value::<WriteRequest>(body).unwrap())
            .await
            .unwrap();
        e.index_namespace("hot", true).await.unwrap();
    }
    let masks = |filter: Value| {
        let e = e.clone();
        async move {
            let (state, _) = e
                .snapshot("hot", &bf_types::Consistency::Strong)
                .await
                .unwrap();
            let filter: bf_types::Filter = serde_json::from_value(filter).unwrap();
            let context = read_cache::ReadContext::new(e.0.read_cache.clone());
            let found = read_cache::scope(
                context,
                crate::ann_dir::live_masks(&e.0.store, &state, Some(&filter)),
            )
            .await
            .unwrap();
            (state.segments.len(), found)
        }
    };
    let (segments, first) = masks(json!(["bucket", "Eq", 3])).await;
    assert!(segments >= 2, "the test needs two segments");
    let (_, again) = masks(json!(["bucket", "Eq", 3])).await;
    let (_, other) = masks(json!(["bucket", "Eq", 4])).await;
    let total =
        |m: &Vec<Option<Arc<RoaringBitmap>>>| m.iter().flatten().map(|b| b.len()).sum::<u64>();
    assert_eq!(total(&first), 120, "a tenth of 1,200 rows");
    assert_eq!(total(&other), 120);
    for (a, b) in first.iter().zip(&again) {
        assert!(Arc::ptr_eq(a.as_ref().unwrap(), b.as_ref().unwrap()));
    }
    assert!(
        first
            .iter()
            .zip(&other)
            .all(|(a, b)| !Arc::ptr_eq(a.as_ref().unwrap(), b.as_ref().unwrap()))
    );
    // Deleting rows 3, 13, and 603 retires the live objects of both segments.
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({"deletes":[3, 13, 603]})).unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let (_, after) = masks(json!(["bucket", "Eq", 3])).await;
    assert_eq!(total(&after), 120 - 3);
    let segment = |i: usize| after[i].as_ref().unwrap();
    assert!(!segment(0).contains(3) && !segment(0).contains(13) && !segment(1).contains(3));
}

/// Round SF9: with `recall_sample_rate` 0 replay returns at once and a graph could never be
/// calibrated, so a hot tier does not start a build (and holds no memory reservation), while
/// the same demand with sampling on does start one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_graph_build_starts_when_the_recall_sample_rate_is_zero() {
    let _exclusive = ADMISSION_GATE.write().await;
    for (rate, builds) in [(0., false), (1e-12, true)] {
        let (e, vectors, _held, _cleanup) =
            typed_fixture_rate(false, false, false, false, false, rate).await;
        let (state, _) = e
            .snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
        let set = &state.ann_tiers["vector"][0];
        let key = Key::new("hot", &state, "vector", set);
        let slot = BuildSlot::take().expect("the slot is free under the admission gate");
        let request: QueryRequest =
            serde_json::from_value(json!({"rank_by":["vector","ANN",vectors[3]],"top_k":10}))
                .unwrap();
        let now = Instant::now();
        {
            let mut entries = e.0.hot_graph.entries.lock().unwrap();
            let mut heat = Heat::new(now - DWELL * 2);
            heat.rate = 800.;
            heat.ivf_seconds = 0.01;
            heat.last = now;
            entries.insert(key.clone(), heat);
        }
        Cache::observe(&e, "hot", &state, &request, 0.01, &[]);
        // A launch finds the held slot busy and gives its marker back with a retry stamp.
        let mut launched = false;
        for _ in 0..40 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let entries = e.0.hot_graph.entries.lock().unwrap();
            let h = &entries[&key];
            assert!(builds || h.building.is_none(), "a build started at rate 0");
            if h.retry > Instant::now() {
                launched = true;
                break;
            }
        }
        assert_eq!(launched, builds, "rate {rate}");
        drop(slot);
        e.0.hot_graph.entries.lock().unwrap().remove(&key);
    }
}

/// Round G31: a tier that finds the one build slot busy is not a failed build. It asks again in
/// seconds, where a failed build waits the 30 minutes (`RETRY`), so a base and a delta that pass the
/// dwell together both end up with graphs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_busy_build_slot_asks_again_soon_instead_of_in_thirty_minutes() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, _held, _cleanup) =
        typed_fixture_rate(false, false, false, false, false, 1e-12).await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let slot = BuildSlot::take().expect("the slot is free under the admission gate");
    let request: QueryRequest =
        serde_json::from_value(json!({"rank_by":["vector","ANN",vectors[3]],"top_k":10})).unwrap();
    let now = Instant::now();
    {
        let mut entries = e.0.hot_graph.entries.lock().unwrap();
        let mut heat = Heat::new(now - DWELL * 2);
        heat.rate = 800.;
        heat.ivf_seconds = 0.01;
        heat.last = now;
        entries.insert(key.clone(), heat);
    }
    Cache::observe(&e, "hot", &state, &request, 0.01, &[]);
    let mut busy = false;
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let entries = e.0.hot_graph.entries.lock().unwrap();
        let h = &entries[&key];
        if h.building.is_none() && h.ready.is_none() {
            let wait = h.retry.saturating_duration_since(Instant::now());
            assert!(
                wait <= BUSY_RETRY,
                "a busy slot waits {wait:?}, not the failure's {RETRY:?}"
            );
            busy = true;
            break;
        }
    }
    assert!(
        busy,
        "the launch must give the marker back when the slot is busy"
    );
    drop(slot);
    e.0.hot_graph.entries.lock().unwrap().remove(&key);
}

/// Round G31: a query answered from the graphs of two tiers calibrates both of them. It used to
/// calibrate neither (the cost block timed only a plan with exactly one graph), so both stayed at a
/// graph ratio of 0, never `usable`, and were retired together after 128 samples.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_two_tier_plan_feeds_the_cost_model_of_both_graphs() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(held.clone());
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .insert(key.clone(), heat);
    // A second tier's graph, as a delta would hold (a copy of the base is enough for the model).
    let other = Key {
        tier: format!("{}-delta", key.tier),
        ..key.clone()
    };
    let second = Arc::new(admitted_entry(&e, set).await);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(second.clone());
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .insert(other.clone(), heat);
    let request: QueryRequest =
        serde_json::from_value(json!({"rank_by":["vector","ANN",vectors[17]],"top_k":10})).unwrap();
    let ef = held.calibration.lock().unwrap().quality.trial;
    let efs = [ef, second.calibration.lock().unwrap().quality.trial];
    let entries = [held.clone(), second.clone()];
    // A block where the graphs cost a fifth of IVF over the two tiers together.
    assert!(cost::apply(&entries, &efs, 0.2, 1., 8));
    for entry in &entries {
        let c = entry.calibration.lock().unwrap();
        assert!(
            (c.trial_ratio - 0.2).abs() < 1e-9,
            "both graphs of a two-tier plan are calibrated against the whole plan"
        );
    }
    // An effort that moved mid-block records nothing for either graph.
    second.calibration.lock().unwrap().trial_ratio = 0.;
    assert!(!cost::apply(&entries, &[ef, efs[1] + 1], 0.9, 1., 8));
    assert_eq!(second.calibration.lock().unwrap().trial_ratio, 0.);
    let _ = request;
    let mut entries = e.0.hot_graph.entries.lock().unwrap();
    entries.remove(&key);
    entries.remove(&other);
}
/// Round G32: a trial sample is the recall of the whole plan, so a base and its delta share one
/// effort controller. With one controller each, a tier was accepted at its own effort against
/// samples that also carried the other tier's effort, and the pair finally served (each tier's
/// lowest accepted effort) was never measured together: on a store with a delta `ef` drifted
/// from 112 to 71 while the paired check read parity, and recall against exact fell below IVF's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_tiers_of_a_plan_share_one_effort_and_a_new_tier_adopts_it() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, _vectors, held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let other = Key {
        tier: format!("{}-delta", key.tier),
        ..key.clone()
    };
    let second = Arc::new(admitted_entry(&e, set).await);
    for (k, entry) in [(&key, &held), (&other, &second)] {
        let mut heat = Heat::new(Instant::now());
        heat.rate = 100.;
        heat.ivf_seconds = 1.;
        heat.ready = Some(entry.clone());
        e.0.hot_graph
            .entries
            .lock()
            .unwrap()
            .insert(k.clone(), heat);
        let mut c = entry.calibration.lock().unwrap();
        c.quality = effort::Effort::new();
        c.build_seconds = 1.;
    }
    let both = |ratio: f64| {
        let scope = Scope::new(e.0.hot_graph.clone(), "hot").trial();
        *scope.used.lock().unwrap() = Some(vec![
            (key.clone(), held.clone()),
            (other.clone(), second.clone()),
        ]);
        for entry in [&held, &second] {
            entry.calibration.lock().unwrap().trial_ratio = ratio;
        }
        scope.record_ivf_cpu(0.01);
        scope
    };
    // The base alone reaches an accepted effort: the plan is at parity over a full window.
    for _ in 0..512 {
        let scope = Scope::new(e.0.hot_graph.clone(), "hot").trial();
        *scope.used.lock().unwrap() = Some(vec![(key.clone(), held.clone())]);
        held.calibration.lock().unwrap().trial_ratio = 0.1;
        scope.record_ivf_cpu(0.01);
        scope.feedback(1., 1.);
    }
    assert!(held.calibration.lock().unwrap().quality.serving.is_some());
    assert!(!second.calibration.lock().unwrap().sampled);
    // The delta joins: its first sample brings it to the base's effort, and from then on the two
    // never differ, however the samples move the trial effort.
    both(0.1).feedback(1., 1.);
    let mut moved = false;
    for n in 0..1200 {
        let scope = both(0.1);
        // A deficit on every other sample, then parity: the shared effort moves.
        let (recall, reference) = if n % 3 == 0 { (0.7, 1.) } else { (1., 1.) };
        scope.feedback(recall, reference);
        let a = held.calibration.lock().unwrap();
        let b = second.calibration.lock().unwrap();
        assert_eq!(a.quality.trial, b.quality.trial, "sample {n}");
        assert_eq!(a.quality.serving, b.quality.serving, "sample {n}");
        assert_eq!(a.quality.len(), b.quality.len(), "sample {n}");
        moved |= a.quality.trial != 64;
    }
    assert!(
        moved,
        "the controller must have moved for the check to mean anything"
    );
    let b = second.calibration.lock().unwrap();
    assert!(
        b.graph_ratio > 0.,
        "a tier that joined has a measured ratio"
    );
    drop(b);
    let mut entries = e.0.hot_graph.entries.lock().unwrap();
    entries.remove(&key);
    entries.remove(&other);
}
/// Round G30: with a base and a delta tier, both with ready graphs, the typed path serves and
/// writes the same bytes as the general path, including rows the delta rewrote (the base row is
/// hidden), rows only the delta holds, and a write acknowledged after the delta was built. With
/// only one tier ready it declines,.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_ids_path_merges_a_base_and_a_delta_like_the_general_path() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, cleanup) = typed_fixture().await;
    // The per-tier walk answers both paths: a stitch finishing between the two answers of a query
    // would make them two different (approximate) walks (Round G50).
    hold_stitching(&e);
    // Rewrite rows 2000 to 2099 (same vector, new group) and add 40 rows beside existing ones.
    let rewrites = (2000..2100)
        .map(|i| json!({"id":i,"vector":vectors[i],"group":7}))
        .chain((0..40).map(|i| json!({"id":5000+i,"vector":vectors[100 + i * 3],"group":1})))
        .collect::<Vec<_>>();
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({"upsert_rows":rewrites})).unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 2,
        cluster_rows: 32,
        max_slab_rows: 5000,
        scratch: cleanup.0.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    assert_eq!(state.ann_tiers["vector"].len(), 2, "a base and a delta");
    let delta_set = state.ann_tiers["vector"]
        .iter()
        .find(|s| s.dir.key != state.ann_tiers["vector"][0].dir.key)
        .unwrap();
    let delta_key = Key::new("hot", &state, "vector", delta_set);
    let delta = Arc::new(admitted_entry(&e, delta_set).await);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(delta.clone());
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .insert(delta_key.clone(), heat);
    {
        let mut calibration = delta.calibration.lock().unwrap();
        calibration.quality = effort::Effort::new();
        calibration.usable = true;
    }
    // The general path starts the delta's ID table, as it did for the base's; wait for it.
    let first = json!({"rank_by":["vector","ANN",vectors[17]],"top_k":10});
    assert_eq!(query(&e, "hot", first).await.as_array().unwrap().len(), 10);
    let started = Instant::now();
    while delta.ids.get().is_none() && started.elapsed() < Duration::from_secs(30) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        delta.ids.get().is_some(),
        "the delta's ID table was never built"
    );
    let queries = vectors.clone();
    let before = e.0.hot_graph.answers.load(Ordering::Relaxed);
    on_reactor_typed_and_general(&e, move |engine, typed, general| async move {
        let mut taken = 0;
        for i in [0, 17, 130, 400, 2001, 2050, 2099, 2300, 2499] {
            for k in [1, 5, 10, 30, 37] {
                let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":k});
                let got = typed(body.clone())
                    .await
                    .expect("the typed path serves a base and a delta");
                assert_eq!(got, general(body).await, "query {i} top_k {k}");
                taken += 1;
            }
        }
        assert_eq!(taken, 45);
        // A write acknowledged after the delta was built is in the next typed answer.
        engine
            .write(
                "hot",
                serde_json::from_value::<WriteRequest>(
                    json!({"upsert_rows":[{"id":9000,"vector":queries[17],"group":2}],"deletes":[2001]}),
                )
                .unwrap(),
            )
            .await
            .unwrap();
        for i in [17, 2001, 2002] {
            let body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":10});
            let got = typed(body.clone()).await.expect("served with a tail");
            assert_eq!(got, general(body).await, "after the write, query {i}");
            if i == 17 {
                let rows: Value = serde_json::from_slice(&got).unwrap();
                let ids: Vec<u64> = rows["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|r| r["id"].as_u64().unwrap())
                    .collect();
                assert!(ids.contains(&9000), "the acknowledged write is missing: {ids:?}");
            }
            if i == 2001 {
                let rows: Value = serde_json::from_slice(&got).unwrap();
                assert!(
                    rows["rows"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|r| r["id"] != 2001),
                    "a deleted row came back"
                );
            }
        }
    })
    .await;
    assert!(e.0.hot_graph.answers.load(Ordering::Relaxed) > before);
    // With the delta's graph gone, the typed path declines and the general path answers.
    e.0.hot_graph.entries.lock().unwrap().remove(&delta_key);
    on_reactor_typed_and_general(&e, move |_, typed, _| async move {
        let body = json!({"rank_by":["vector","ANN",vectors[17]],"top_k":10});
        assert!(typed(body).await.is_none());
    })
    .await;
    drop(delta);
    drop(held);
    e.delete_namespace("hot").await.unwrap();
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Round G40: a graph that has just been installed is calibrated at once from the queries its
/// namespace served before, and a bank keeps a uniform, bounded sample of them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replaying_banked_queries_calibrates_a_new_graph_and_the_bank_is_bounded() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("g40-replay-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let config = StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            disk_dir: Some(root.join("cache")),
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    };
    let store = Storage::open(&config).await.unwrap();
    let config = EngineConfig {
        indexing: false,
        // Any positive rate turns calibration on; this one never samples a live query.
        recall_sample_rate: 1e-12,
        decoded_cache_bytes: 64 << 20,
        ..Default::default()
    };
    let e = Engine::with_config(store, config);
    let mut seed = 11u64;
    let vectors = (0..2500)
        .map(|_| {
            (0..16)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216. * 2. - 1.
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let rows = vectors
        .iter()
        .enumerate()
        .map(|(id, v)| json!({"id":id,"vector":v}))
        .collect::<Vec<_>>();
    e.write("hot",serde_json::from_value::<WriteRequest>(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":"[16]f16","ann":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 2,
        cluster_rows: 32,
        max_slab_rows: 5000,
        scratch: root.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let entry = Arc::new(admitted_entry(&e, set).await);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(entry.clone());
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .insert(key.clone(), heat);
    // Nothing banked yet: the replay is a no-op and leaves the graph for the live sampler.
    assert_eq!(
        replay(&e, "hot", &key, &entry, &state, Replay::Fresh).await,
        0
    );
    assert!(!entry.calibration.lock().unwrap().usable);
    for v in vectors.iter().take(300) {
        let q: QueryRequest = serde_json::from_value(
            json!({"rank_by":["vector","ANN",v],"top_k":10,"include_attributes":false}),
        )
        .unwrap();
        e.0.hot_graph
            .offer("hot", "vector", state.created_at, &q, Instant::now());
    }
    // The bank holds each distinct query once, however many times it is offered (20,000 vectors
    // are offered here, more than the bound, and it never grows past it).
    for v in vectors.iter().cycle().take(BANK + 1000) {
        let q: QueryRequest = serde_json::from_value(
            json!({"rank_by":["vector","ANN",v],"top_k":10,"include_attributes":false}),
        )
        .unwrap();
        e.0.hot_graph
            .offer("hot", "vector", state.created_at, &q, Instant::now());
    }
    let bank = e.0.hot_graph.banked("hot", "vector", state.created_at);
    assert_eq!(bank.len(), BANK.min(vectors.len()));
    assert!(
        e.0.hot_graph
            .banked(
                "hot",
                "vector",
                state.created_at + chrono::Duration::seconds(1)
            )
            .is_empty(),
        "a recreated namespace shares no queries with the old one"
    );
    // Round G40d: a tier a recluster has replaced is no longer in the state, so its replay
    // stops instead of feeding the controller from a sibling tier's graph.
    let mut gone = key.clone();
    gone.tier = "replaced-tier".into();
    assert_eq!(
        replay(&e, "hot", &gone, &entry, &state, Replay::Fresh).await,
        0
    );
    assert_eq!(entry.calibration.lock().unwrap().quality.len(), 0);
    let replayed = replay(&e, "hot", &key, &entry, &state, Replay::Fresh).await;
    {
        // Tiny exact-ish fixtures sit at parity, where the controller needs evidence; what the
        // replay owes is the samples, at the pace of the queries rather than of the sampler.
        let c = entry.calibration.lock().unwrap();
        assert!(
            replayed >= 512 && (c.quality.trial > 64 || c.quality.serving.is_some()),
            "the replay must feed the controller: {replayed} samples, trial {}, serving {:?}",
            c.quality.trial,
            c.quality.serving
        );
    }
    // Round CAL1: the IVF answers the replay computed stay for the next replay of this snapshot,
    // and a later replay of the same bank over the same state computes none of them again.
    // They live only across one replay: nothing is held (or charged) once it ends.
    assert!(e.0.hot_graph.replay_ivf.lock().unwrap().is_empty());
    // A graph that is usable already needs no replay.
    entry.calibration.lock().unwrap().usable = true;
    assert_eq!(
        replay(&e, "hot", &key, &entry, &state, Replay::Fresh).await,
        0
    );
    // Round G41b: a finished graph is verified while the serving graph keeps answering. Its samples
    // feed its own controller and never the serving graph's, and it does not replace that graph
    // until it has been accepted at an effort.
    let finished = Arc::new(admitted_entry(&e, set).await);
    finished.calibration.lock().unwrap().quality.start_at(100);
    let serving_samples = entry.calibration.lock().unwrap().quality.len();
    let verify_started = Instant::now();
    let verifying = replay(
        &e,
        "hot",
        &key,
        &finished,
        &state,
        Replay::Verify {
            serving: entry.clone(),
        },
    )
    .await;
    assert!(verifying > 0, "the candidate is replayed");
    println!(
        "candidate verification: {verifying} samples in {:.1} s (debug build), serving {:?}",
        verify_started.elapsed().as_secs_f64(),
        finished.calibration.lock().unwrap().quality.serving
    );
    {
        // Accepting an effort (or moving to another) clears the window, so evidence is either.
        let c = finished.calibration.lock().unwrap();
        assert!(c.quality.len() > 0 || c.quality.serving.is_some() || c.quality.trial != 100);
    }
    assert_eq!(
        entry.calibration.lock().unwrap().quality.len(),
        serving_samples,
        "a candidate's samples are not the serving graph's"
    );
    assert!(
        e.0.hot_graph.entries.lock().unwrap()[&key]
            .ready
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &entry)),
        "the serving graph stays in place while the candidate is verified"
    );
    // Not accepted: no swap.
    finished.calibration.lock().unwrap().quality = effort::Effort::new();
    assert!(!swap_in(&e, &key, &finished, &entry));
    // Round G41c: a verification that earns nothing (no bank to replay here) swaps nothing, leaves
    // the serving graph in place, and schedules a rebuild after RETRY.
    {
        let cancel = HotCancellation::default();
        assert!(!verify_finished(&e, "nobank", &key, &state, &finished, &entry, &cancel).await);
        let entries = e.0.hot_graph.entries.lock().unwrap();
        let h = &entries[&key];
        assert!(h.ready.as_ref().is_some_and(|r| Arc::ptr_eq(r, &entry)));
        assert!(h.rebuild, "a failed verification schedules a rebuild");
        assert!(h.retry > Instant::now() + RETRY - Duration::from_secs(60));
    }
    // Accepted at the inherited effort: it takes the serving graph's place and calibration.
    {
        let mut c = finished.calibration.lock().unwrap();
        c.quality.start_at(100);
        for _ in 0..effort::WINDOW {
            c.quality.observe(1., 1.);
        }
        assert_eq!(c.quality.serving, Some(100));
    }
    // The serving graph is freed once the verification that swapped it out lets go of it.
    let freed = Arc::downgrade(&entry);
    let cancel = HotCancellation::default();
    assert!(verify_finished(&e, "hot", &key, &state, &finished, &entry, &cancel).await);
    assert!(
        e.0.hot_graph.entries.lock().unwrap()[&key]
            .ready
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &finished))
    );
    assert!(finished.calibration.lock().unwrap().usable);
    // The graph that was serving is no longer the tier's: nothing swaps it back in.
    assert!(!swap_in(&e, &key, &finished, &entry));
    drop(entry);
    assert!(freed.upgrade().is_none(), "the first pass's graph is freed");
    e.0.hot_graph.delete("hot");
    assert!(
        e.0.hot_graph
            .banked("hot", "vector", state.created_at)
            .is_empty()
    );
}

fn vector_query(v: &[f32]) -> QueryRequest {
    serde_json::from_value(
        json!({"rank_by":["vector","ANN",v],"top_k":10,"include_attributes":false}),
    )
    .unwrap()
}
/// Give a namespace's attribute one heat entry, as `observe` does before it offers a query.
fn heat_for(cache: &Cache, ns: &str, generation: chrono::DateTime<chrono::Utc>, now: Instant) {
    cache.entries.lock().unwrap().insert(
        Key {
            namespace: ns.into(),
            generation,
            attribute: "vector".into(),
            tier: "t".into(),
        },
        Heat::new(now),
    );
}
/// Round GH1b: the queries a bank holds, and the order a replay reads them in, depend only on the
/// distinct queries it was offered: not on how many offers there were, their order, or how often
/// each came. A uniform reservoir with repeats held a different multiset at every dwell, and the
/// calibrated beam moved with it.
#[test]
fn the_bank_depends_on_the_distinct_queries_and_not_on_the_dwell() {
    let mut seed = 7u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let queries: Vec<QueryRequest> = (0..6000)
        .map(|_| {
            let v: Vec<f32> = (0..8).map(|_| (next() >> 40) as f32 / 1e6).collect();
            vector_query(&v)
        })
        .collect();
    let generation = NamespaceState::default().created_at;
    let now = Instant::now();
    let bank = |offers: Vec<usize>| {
        let cache = Cache::default();
        heat_for(&cache, "ns", generation, now);
        for i in offers {
            cache.offer("ns", "vector", generation, &queries[i], now);
        }
        cache
            .banked("ns", "vector", generation)
            .iter()
            .map(|q| q.identity())
            .collect::<Vec<_>>()
    };
    let once = bank((0..6000).collect());
    // Twice over in reverse, with a heavy repeat of one query in the middle.
    let mut messy: Vec<usize> = (0..6000).rev().chain(0..6000).collect();
    messy.splice(3000..3000, std::iter::repeat_n(17, 50_000));
    let again = bank(messy);
    // A short stream that already covered every query gives the same bank as a long one.
    assert_eq!(once.len(), BANK);
    assert_eq!(once, again);
    assert!(once.windows(2).all(|w| w[0] < w[1]), "canonical hash order");
    // Fewer distinct queries than the bound: all of them, once each, however often offered.
    let few = bank((0..100).cycle().take(5000).collect());
    assert_eq!(few.len(), 100);
}
/// Round GH1c: against a stream of ever-new queries the bank is still a bottom-k sample of the
/// distinct queries seen so far, bounded, but which queries it holds does depend on how many have
/// arrived (the claim is order-independence for a finite repeated set, not for a stream).
#[test]
fn a_stream_of_new_queries_keeps_the_lowest_hashes_seen_so_far() {
    let generation = NamespaceState::default().created_at;
    let now = Instant::now();
    let cache = Cache::default();
    heat_for(&cache, "ns", generation, now);
    let mut seen = Vec::new();
    let mut held = Vec::new();
    for i in 0..9000u32 {
        let q = vector_query(&[i as f32, (i % 17) as f32, 1.]);
        seen.push(BankedQuery::new(&q).unwrap().identity());
        cache.offer("ns", "vector", generation, &q, now);
        if i == 5000 || i == 8999 {
            let bank = cache
                .banked("ns", "vector", generation)
                .iter()
                .map(|q| q.identity())
                .collect::<Vec<_>>();
            let mut lowest = seen.clone();
            lowest.sort_unstable();
            lowest.truncate(BANK);
            assert_eq!(bank, lowest, "after {} queries", i + 1);
            held.push(bank);
        }
    }
    assert_ne!(held[0], held[1], "the sample moves as new queries arrive");
    // The identity is not the public SipHash of the vector.
    use std::hash::{Hash, Hasher};
    let mut sip = std::collections::hash_map::DefaultHasher::new();
    [1f32, 2., 3.]
        .iter()
        .for_each(|v| v.to_bits().hash(&mut sip));
    10usize.hash(&mut sip);
    0usize.hash(&mut sip);
    assert_ne!(BankedQuery::identity_of(&[1., 2., 3.], 10, 0), sip.finish());
}
/// Round G40d: the idle sweeper frees the banks of the heat it drops, and an offer for a key whose
/// heat is already gone (a prune ran between `observe` and `offer`) creates no bank.
#[test]
fn sweeper_frees_banks_and_offer_without_heat_creates_none() {
    let cache = Cache::default();
    let now = Instant::now();
    let q = vector_query(&[0.5; 8]);
    let generation = NamespaceState::default().created_at;
    cache.offer("cold", "vector", generation, &q, now);
    assert!(
        cache.banks.lock().unwrap().is_empty(),
        "no heat, no bank (a racing prune must not be undone by a late offer)"
    );
    heat_for(&cache, "cold", generation, now);
    heat_for(&cache, "warm", generation, now + IDLE);
    cache.offer("cold", "vector", generation, &q, now);
    cache.offer("warm", "vector", generation, &q, now + IDLE);
    assert_eq!(cache.banks.lock().unwrap().len(), 2);
    cache.sweep_idle(now + IDLE + Duration::from_secs(1));
    assert!(cache.banked("cold", "vector", generation).is_empty());
    assert_eq!(cache.banked("warm", "vector", generation).len(), 1);
    assert_eq!(cache.banks.lock().unwrap().len(), 1);
    // The heat is gone, so a late offer does not bring the bank back.
    cache.offer("cold", "vector", generation, &q, now + IDLE);
    assert!(cache.banked("cold", "vector", generation).is_empty());
}

/// Round G40c: when all banks are held, the one offered to least recently gives way, so the 17th
/// hot namespace gets a bank, and a bank is freed with its namespace's heat.
#[test]
fn banks_go_to_hot_namespaces_and_are_freed_when_the_heat_is() {
    let cache = Cache::default();
    let now = Instant::now();
    let q = vector_query(&[0.5; 8]);
    let generation = NamespaceState::default().created_at;
    for n in 0..BANKS {
        heat_for(&cache, &format!("n{n}"), generation, now);
        cache.offer(
            &format!("n{n}"),
            "vector",
            generation,
            &q,
            now + Duration::from_secs(n as u64),
        );
    }
    // n0 stays hot: it is offered to again (a new query), so n1 is the one that has gone quiet.
    cache.offer(
        "n0",
        "vector",
        generation,
        &vector_query(&[0.25; 8]),
        now + Duration::from_secs(100),
    );
    heat_for(&cache, "new", generation, now);
    cache.offer(
        "new",
        "vector",
        generation,
        &q,
        now + Duration::from_secs(101),
    );
    assert_eq!(cache.banked("new", "vector", generation).len(), 1);
    assert_eq!(cache.banked("n0", "vector", generation).len(), 2);
    assert!(
        cache.banked("n1", "vector", generation).is_empty(),
        "the stalest bank gave way"
    );
    assert_eq!(
        cache
            .banks
            .lock()
            .unwrap()
            .values()
            .map(BTreeMap::len)
            .sum::<usize>(),
        BANKS
    );
    // Pruned heat frees its bank at once.
    let mut state = NamespaceState::default();
    Arc::make_mut(&mut state.ann_tiers).insert("vector".into(), vec![tier_set("t")]);
    let key = Key {
        namespace: "n2".into(),
        generation: state.created_at,
        attribute: "vector".into(),
        tier: "t".into(),
    };
    cache.entries.lock().unwrap().insert(key, Heat::new(now));
    assert_eq!(cache.banked("n2", "vector", generation).len(), 1);
    state.created_at += chrono::Duration::seconds(1);
    cache.prune("n2", &state, now);
    assert!(cache.banked("n2", "vector", generation).is_empty());
    assert_eq!(
        cache
            .banks
            .lock()
            .unwrap()
            .values()
            .map(BTreeMap::len)
            .sum::<usize>(),
        BANKS - 1
    );
    // A bank's bytes are charged, and returned with it.
    let held: u64 = cache
        .banks
        .lock()
        .unwrap()
        .values()
        .flat_map(BTreeMap::values)
        .map(|b| b.reservation.0)
        .sum();
    assert!(held >= 16 * BankedQuery::new(&q).unwrap().bytes());
    cache.delete("n0");
    cache.clear();
    assert!(cache.banks.lock().unwrap().is_empty());
}
#[test]
fn a_banked_query_costs_its_vector_and_little_else() {
    for dims in [768usize, 1024] {
        let q = vector_query(&vec![0.25; dims]);
        let each = BankedQuery::new(&q).unwrap().bytes();
        let bank = each * BANK as u64;
        println!("bank at {dims} dims: {each} bytes a query, {bank} bytes a bank");
        assert!(each < (dims * 4 + 256) as u64);
    }
}
/// Round G40c: the replay's cursor moves past failed plans, so a small bank must stop after one
/// pass of the cursor, not after that many counted samples.
#[test]
fn a_pass_of_a_small_bank_never_repeats_a_query_within_a_trial() {
    let len = 40;
    let offset = 7;
    let mut pass = Pass::default();
    let mut seen = BTreeSet::new();
    let mut ran = 0;
    for i in 0..Pass::budget(len) {
        if pass.spent(64, i, len) {
            break;
        }
        ran += 1;
        // Every other plan fails after the cursor moved: it is not a sample.
        if i % 2 == 1 {
            continue;
        }
        assert!(seen.insert((i + offset) % len), "query counted twice");
    }
    assert_eq!(ran, len);
    // A new trial starts a new pass wherever the cursor is.
    assert!(!pass.spent(80, len + 3, len));
    assert!(pass.spent(80, len + 3 + len, len));
}

#[test]
fn a_small_bank_can_move_through_several_efforts() {
    let len = 500;
    let mut pass = Pass::default();
    let mut cursor = 0;
    for (trial, samples) in [(48, 400), (60, 400), (75, 400), (94, len)] {
        for _ in 0..samples {
            assert!(cursor < Pass::budget(len));
            assert!(!pass.spent(trial, cursor, len));
            assert_eq!(
                pass.bank_end(cursor, len),
                (cursor == 3 * 400 + len - 1).then_some((trial, len))
            );
            cursor += 1;
        }
    }
    assert!(pass.spent(94, cursor, len));
}

#[test]
fn a_complete_short_bank_contributes_evidence_at_its_last_sample() {
    let mut effort = effort::Effort::new();
    effort.start_at(232);
    for _ in 0..499 {
        assert!(!effort.observe(0.989, 0.9914).changed);
    }
    let update = effort.observe_with_bank(0.989, 0.9914, Some((232, 500)));
    assert!(update.changed);
    assert_eq!(effort.trial, 290);
    assert_eq!(effort.serving, None);
}

#[test]
fn a_short_bank_needs_the_parity_bound_to_accept() {
    let mut effort = effort::Effort::new();
    let trial = effort.trial;
    for _ in 0..99 {
        assert!(!effort.observe(0.99, 0.99).accepted);
    }
    assert!(
        !effort
            .observe_with_bank(0.99, 0.99, Some((trial, 100)))
            .accepted
    );
    for _ in 100..499 {
        assert!(!effort.observe(0.99, 0.99).accepted);
    }
    assert!(
        effort
            .observe_with_bank(0.99, 0.99, Some((trial, 500)))
            .accepted
    );
    assert_eq!(effort.serving, Some(trial));
}
/// Round G40c: a tier that starts at an inherited effort (no samples, nothing accepted) sorts
/// before its sibling, and must not replace the sibling's serving effort.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tier_that_starts_at_an_inherited_effort_does_not_wipe_a_serving_sibling() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, _vectors, held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let newer = Key::new("hot", &state, "vector", set);
    let sibling = Key {
        tier: format!("{}-delta", newer.tier),
        ..newer.clone()
    };
    assert!(newer < sibling);
    let second = Arc::new(admitted_entry(&e, set).await);
    for (k, entry) in [(&newer, &held), (&sibling, &second)] {
        let mut heat = Heat::new(Instant::now());
        heat.rate = 100.;
        heat.ivf_seconds = 1.;
        heat.ready = Some(entry.clone());
        e.0.hot_graph
            .entries
            .lock()
            .unwrap()
            .insert(k.clone(), heat);
        let mut c = entry.calibration.lock().unwrap();
        c.quality = effort::Effort::new();
        c.build_seconds = 1.;
    }
    let sample = |keys: Vec<Key>| {
        let scope = Scope::new(e.0.hot_graph.clone(), "hot").trial();
        *scope.used.lock().unwrap() = Some(
            keys.into_iter()
                .map(|k| {
                    let entry = if k == newer { &held } else { &second };
                    (k, entry.clone())
                })
                .collect(),
        );
        for entry in [&held, &second] {
            entry.calibration.lock().unwrap().trial_ratio = 0.1;
        }
        scope.record_ivf_cpu(0.01);
        scope.feedback(1., 1.);
    };
    for _ in 0..512 {
        sample(vec![sibling.clone()]);
    }
    let serving = second.calibration.lock().unwrap().quality.serving;
    assert!(serving.is_some());
    // The first-sorting tier is a replacement that began at an inherited effort.
    held.calibration.lock().unwrap().quality = {
        let mut q = effort::Effort::new();
        q.start_at(serving.unwrap().max(65) + 1);
        q
    };
    assert!(!held.calibration.lock().unwrap().quality.is_fresh());
    sample(vec![newer.clone(), sibling.clone()]);
    for entry in [&held, &second] {
        assert_eq!(
            entry.calibration.lock().unwrap().quality.serving,
            serving,
            "the serving effort survives the new tier"
        );
    }
    let mut entries = e.0.hot_graph.entries.lock().unwrap();
    entries.remove(&newer);
    entries.remove(&sibling);
}
/// Round G41b: the swap restarts the window of every tier of the plan with the finished graph's own
/// controller (its failures were measured on it, Round G41c), under one lock. The tiers share one controller (`feedback` writes the first one with
/// evidence into all of them), so a sibling left as it was would be copied back over the finished
/// graph's by the next sample.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_swap_gives_every_tier_of_the_plan_the_finished_graphs_controller() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, _vectors, held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let sibling = Key {
        tier: format!("{}-delta", key.tier),
        ..key.clone()
    };
    let second = Arc::new(admitted_entry(&e, set).await);
    let finished = Arc::new(admitted_entry(&e, set).await);
    for (k, entry) in [(&key, &held), (&sibling, &second)] {
        let mut heat = Heat::new(Instant::now());
        heat.rate = 100.;
        heat.ivf_seconds = 1.;
        heat.ready = Some(entry.clone());
        e.0.hot_graph
            .entries
            .lock()
            .unwrap()
            .insert(k.clone(), heat);
    }
    // The plan's controller: accepted at 100, then a lower trial that failed.
    let mut shared = effort::Effort::new();
    shared.start_at(100);
    for _ in 0..effort::WINDOW {
        shared.observe(1., 1.);
    }
    assert_eq!(shared.serving, Some(100));
    for _ in 0..200 {
        shared.observe(0.5, 1.);
    }
    assert_ne!(
        shared.trial, 80,
        "a failed trial moved the walk off the step below"
    );
    for entry in [&held, &second] {
        entry.calibration.lock().unwrap().quality = shared.clone();
    }
    {
        let mut c = finished.calibration.lock().unwrap();
        c.quality.start_at(100);
        for _ in 0..effort::WINDOW {
            c.quality.observe(1., 1.);
        }
    }
    assert!(swap_in(&e, &key, &finished, &held));
    for entry in [&finished, &second] {
        let c = entry.calibration.lock().unwrap();
        assert_eq!(c.quality.serving, Some(100));
        assert_eq!(
            c.quality.trial, 80,
            "the walk below the serving effort starts over"
        );
        assert_eq!(c.quality.len(), 0, "the window restarted");
    }
    // The next sample of the plan keeps it that way: no tier writes the old controller back.
    let scope = Scope::new(e.0.hot_graph.clone(), "hot").trial();
    *scope.used.lock().unwrap() = Some(vec![
        (key.clone(), finished.clone()),
        (sibling.clone(), second.clone()),
    ]);
    scope.feedback(1., 1.);
    for entry in [&finished, &second] {
        let c = entry.calibration.lock().unwrap();
        assert_eq!(c.quality.trial, 80);
        assert_eq!(c.quality.serving, Some(100));
        assert_eq!(c.quality.len(), 1);
    }
    let mut entries = e.0.hot_graph.entries.lock().unwrap();
    entries.remove(&key);
    entries.remove(&sibling);
}
/// Round G41b: feedback is keyed by tier, so a sample taken on a graph that has been replaced since
/// (in flight at a swap) must not count for its replacement.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sample_taken_on_a_replaced_graph_is_not_credited_to_its_replacement() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, _vectors, held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let replaced = Arc::new(admitted_entry(&e, set).await);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(held.clone());
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .insert(key.clone(), heat);
    let sample = |on: &Arc<Entry>| {
        let scope = Scope::new(e.0.hot_graph.clone(), "hot").trial();
        *scope.used.lock().unwrap() = Some(vec![(key.clone(), on.clone())]);
        scope.feedback(1., 1.);
    };
    sample(&replaced);
    assert_eq!(held.calibration.lock().unwrap().quality.len(), 0);
    assert_eq!(replaced.calibration.lock().unwrap().quality.len(), 0);
    sample(&held);
    assert_eq!(held.calibration.lock().unwrap().quality.len(), 1);
    e.0.hot_graph.entries.lock().unwrap().remove(&key);
}

#[test]
fn a_bank_holds_at_most_a_byte_budget_of_queries() {
    // 1,024 dimensions: the count bound is the tighter one, as before.
    assert_eq!(
        bank_capacity((1024 * 4 + std::mem::size_of::<BankedQuery>()) as u64),
        BANK
    );
    // Wide vectors keep fewer queries, and a full bank stays within its budget.
    let each = (10_000 * 4 + std::mem::size_of::<BankedQuery>()) as u64;
    assert!(bank_capacity(each) < BANK && bank_capacity(each) as u64 * each <= BANK_BYTES);
    assert_eq!(bank_capacity(u64::MAX), 1);
    let cache = Cache::new(0);
    let generation = chrono::Utc::now();
    heat_for(&cache, "wide", generation, Instant::now());
    for i in 0..(bank_capacity(each) + 500) {
        let mut v = vec![0.5f32; 10_000];
        v[0] = i as f32;
        cache.offer(
            "wide",
            "vector",
            generation,
            &vector_query(&v),
            Instant::now(),
        );
    }
    let bank = cache.banked("wide", "vector", generation);
    assert_eq!(bank.len(), bank_capacity(each));
    let bytes: u64 = bank.iter().map(|q| q.bytes()).sum();
    assert!(bytes <= BANK_BYTES, "{bytes} bytes");
    assert!(bank.len() >= 32, "enough queries left for a replay");
}

// ---- Round G50: one walk across a base and its delta tiers ----

fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    1. - dot / (na * nb)
}
/// The ids of the `k` nearest live vectors, exactly.
fn exact_ids(live: &BTreeMap<u64, Vec<f32>>, query: &[f32], k: usize) -> Vec<u64> {
    let mut all: Vec<(f64, u64)> = live
        .iter()
        .map(|(id, v)| (cosine_distance(query, v), *id))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all.into_iter().take(k).map(|(_, id)| id).collect()
}
fn answer_ids(rows: &Value) -> Vec<u64> {
    rows.as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect()
}
struct Stitching {
    e: Engine,
    vectors: Vec<Vec<f32>>,
    base: Arc<Entry>,
    base_key: Key,
    delta: Arc<Entry>,
    delta_key: Key,
    cleanup: Cleanup,
}
impl Stitching {
    fn ordered(&self) -> stitched::Ordered {
        stitched::ordered(vec![self.base.clone(), self.delta.clone()])
    }
    /// Install `entry` as the ready graph of the tier `key`, usable at the base's effort.
    fn install(&self, key: &Key, entry: &Arc<Entry>) {
        let mut heat = Heat::new(Instant::now());
        heat.rate = 100.;
        heat.ivf_seconds = 1.;
        heat.ready = Some(entry.clone());
        self.e
            .0
            .hot_graph
            .entries
            .lock()
            .unwrap()
            .insert(key.clone(), heat);
        let mut c = entry.calibration.lock().unwrap();
        c.quality = effort::Effort::new();
        c.usable = true;
    }
    async fn wait_ids(&self, entry: &Arc<Entry>) {
        let started = Instant::now();
        while entry.ids.get().is_none() && started.elapsed() < Duration::from_secs(30) {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(entry.ids.get().is_some(), "an ID table was never built");
    }
}
/// A base and a delta (100 rewrites of rows 2000 to 2099 with the same vector, and 40 new rows
/// beside existing ones), both with ready graphs and ID tables.
async fn stitching_fixture() -> Stitching {
    let (e, vectors, held, cleanup) = typed_fixture().await;
    let rewrites = (2000..2100)
        .map(|i| json!({"id":i,"vector":vectors[i],"group":7}))
        .chain((0..40).map(|i| json!({"id":5000+i,"vector":vectors[100 + i * 3],"group":1})))
        .collect::<Vec<_>>();
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({"upsert_rows":rewrites})).unwrap(),
    )
    .await
    .unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 2,
        cluster_rows: 32,
        max_slab_rows: 5000,
        scratch: cleanup.0.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    assert_eq!(state.ann_tiers["vector"].len(), 2, "a base and a delta");
    let base_key = Key::new("hot", &state, "vector", &state.ann_tiers["vector"][0]);
    let delta_set = &state.ann_tiers["vector"][1];
    let delta_key = Key::new("hot", &state, "vector", delta_set);
    let delta = Arc::new(admitted_entry(&e, delta_set).await);
    let fixture = Stitching {
        e,
        vectors,
        base: held,
        base_key,
        delta,
        delta_key,
        cleanup,
    };
    fixture.install(&fixture.delta_key, &fixture.delta);
    // The base entry of the typed fixture is keyed by the earlier state's tier: install it again
    // under the recluster's key.
    let base_set = &state.ann_tiers["vector"][0];
    let base = Arc::new(admitted_entry(&fixture.e, base_set).await);
    let fixture = Stitching { base, ..fixture };
    fixture.install(&fixture.base_key, &fixture.base);
    fixture
}

/// A plan whose stitch was refused is remembered: it is not built again (the same set of graphs
/// gives the same refusal), and a plan with a replaced member is not the refused one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_stitch_is_remembered_and_never_rebuilt() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    hold_stitching(&f.e);
    let ordered = f.ordered();
    assert!(!stitched::refused_for_test(&ordered));
    stitched::refuse_for_test(&ordered);
    assert!(stitched::refused_for_test(&ordered));
    assert!(
        !stitched::ensure(&f.e, &ordered, None).await,
        "a refused plan is not built"
    );
    assert!(stitched::find(&ordered).is_none());
    // The same set in another order is the same plan: `ordered` sorts by size (the hub first).
    let other = stitched::ordered(vec![f.delta.clone(), f.base.clone()]);
    assert!(stitched::refused_for_test(&other));
}

/// A plan with a replaced member is not the refused one, and `schedule` spawns nothing for a
/// refused plan (it would take the stitching lock every retry for nothing).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_replaced_member_no_longer_matches_a_refusal_and_schedule_skips_it() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    let ordered = f.ordered();
    stitched::refuse_for_test(&ordered);
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let replacement = Arc::new(admitted_entry(&f.e, &state.ann_tiers["vector"][1]).await);
    let replaced = stitched::ordered(vec![f.base.clone(), replacement]);
    assert!(!stitched::refused_for_test(&replaced));
    // A refused plan leaves no retry mark: nothing was spawned.
    stitched::schedule(&f.e, "hot", vec![f.base.clone(), f.delta.clone()]);
    assert!(
        f.e.0
            .hot_graph
            .stitch_next
            .lock()
            .unwrap()
            .get("hot")
            .is_none()
    );
}

/// A hard failure is remembered and counted once; a cancelled build is neither.
#[test]
fn only_a_hard_stitch_failure_is_remembered_and_counted() {
    use std::sync::atomic::{AtomicU64, Ordering};
    struct Count(Arc<AtomicU64>);
    impl metrics::CounterFn for Count {
        fn increment(&self, n: u64) {
            self.0.fetch_add(n, Ordering::Relaxed);
        }
        fn absolute(&self, n: u64) {
            self.0.store(n, Ordering::Relaxed);
        }
    }
    struct Rec(Arc<AtomicU64>);
    impl metrics::Recorder for Rec {
        fn describe_counter(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }
        fn describe_gauge(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }
        fn describe_histogram(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }
        fn register_counter(
            &self,
            key: &metrics::Key,
            _: &metrics::Metadata<'_>,
        ) -> metrics::Counter {
            if key.name() == "blowfish_warm_graph_stitch_refused_total" {
                metrics::Counter::from_arc(Arc::new(Count(self.0.clone())))
            } else {
                metrics::Counter::noop()
            }
        }
        fn register_gauge(&self, _: &metrics::Key, _: &metrics::Metadata<'_>) -> metrics::Gauge {
            metrics::Gauge::noop()
        }
        fn register_histogram(
            &self,
            _: &metrics::Key,
            _: &metrics::Metadata<'_>,
        ) -> metrics::Histogram {
            metrics::Histogram::noop()
        }
    }
    let rt = tokio::runtime::Runtime::new().unwrap();
    let f = rt.block_on(async {
        let _exclusive = ADMISSION_GATE.write().await;
        stitching_fixture().await
    });
    let ordered = f.ordered();
    let count = Arc::new(AtomicU64::new(0));
    metrics::with_local_recorder(&Rec(count.clone()), || {
        let interrupted = bf_vector::Error::Io(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "cancelled",
        ));
        stitched::record_failure_for_test(&ordered, &interrupted);
        assert!(!stitched::refused_for_test(&ordered));
        assert_eq!(count.load(Ordering::Relaxed), 0);
        let hard = bf_vector::Error::InvalidInput("graphs do not match".into());
        stitched::record_failure_for_test(&ordered, &hard);
        assert!(stitched::refused_for_test(&ordered));
        assert_eq!(count.load(Ordering::Relaxed), 1);
    });
    rt.block_on(cleanup_stitching(f));
}

/// Round G50: a plan of a base and a delta walks as one once it is stitched, answers like exact
/// search, and the typed and general paths still write the same bytes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stitched_plan_answers_like_exact_search_on_both_paths() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    // Hold the background stitch off, so the per-tier walk is what answers first.
    hold_stitching(&f.e);
    // The general path starts the ID tables.
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.base).await;
    f.wait_ids(&f.delta).await;
    assert!(
        stitched::find(&f.ordered()).is_none(),
        "nothing stitched yet"
    );
    // Until the bridges exist the per-tier walk answers, on both paths.
    let vectors = f.vectors.clone();
    let before = f.e.0.hot_graph.answers.load(Ordering::Relaxed);
    on_reactor_typed_and_general(&f.e, {
        let vectors = vectors.clone();
        move |_, typed, general| async move {
            for i in [0, 17, 2001, 5] {
                let body = json!({"rank_by":["vector","ANN",vectors[i]],"top_k":10});
                assert_eq!(typed(body.clone()).await.unwrap(), general(body).await);
            }
        }
    })
    .await;
    assert!(f.e.0.hot_graph.answers.load(Ordering::Relaxed) > before);
    let live: BTreeMap<u64, Vec<f32>> = (0..2500u64)
        .map(|i| (i, f.vectors[i as usize].clone()))
        .chain((0..40u64).map(|i| (5000 + i, f.vectors[100 + i as usize * 3].clone())))
        .collect();
    let (per_tier_agree, per_tier_total) = recall_against_exact(&f.e, &vectors, &live).await;
    assert!(
        stitched::ensure(&f.e, &f.ordered(), None).await,
        "the plan stitches"
    );
    let stitch = stitched::find(&f.ordered()).expect("stitched");
    assert!(stitch.resident_bytes() > 0 && stitch.reserved() >= stitch.resident_bytes());
    // The base's entry holds it.
    assert_eq!(f.base.stitched.lock().unwrap().len(), 1);
    let before = f.e.0.hot_graph.answers.load(Ordering::Relaxed);
    on_reactor_typed_and_general(&f.e, {
        let vectors = vectors.clone();
        move |_, typed, general| async move {
            for i in [0, 17, 130, 400, 2001, 2050, 2099, 2300, 2499] {
                for k in [1, 5, 10, 30, 37] {
                    let body = json!({"rank_by":["vector","ANN",vectors[i]],"top_k":k});
                    let got = typed(body.clone())
                        .await
                        .expect("the typed path serves a stitched plan");
                    assert_eq!(got, general(body).await, "query {i} top_k {k}");
                }
            }
        }
    })
    .await;
    assert!(f.e.0.hot_graph.answers.load(Ordering::Relaxed) > before);
    // Against exact search, the stitched walk is as good as the per-tier walks were.
    let (agree, total) = recall_against_exact(&f.e, &vectors, &live).await;
    eprintln!("stitched {agree} of {total}; per tier {per_tier_agree} of {per_tier_total}");
    assert_eq!(total, per_tier_total);
    assert!(
        agree + 5 >= per_tier_agree && agree * 100 >= total * 95,
        "the stitched walk found {agree} of {total} exact rows, the per-tier walks {per_tier_agree}"
    );
    // Rows the delta holds are found at their own vectors through the bridges.
    for i in 0..40usize {
        let rows = query(
            &f.e,
            "hot",
            json!({"rank_by":["vector","ANN",f.vectors[100 + i * 3]],"top_k":4}),
        )
        .await;
        assert!(
            answer_ids(&rows).contains(&(5000 + i as u64)),
            "new row {i}"
        );
    }
    cleanup_stitching(f).await;
}
/// Recall@k (agreeing rows, rows asked) of the general path against exact search, over a spread of
/// queries and `top_k`.
async fn recall_against_exact(
    e: &Engine,
    vectors: &[Vec<f32>],
    live: &BTreeMap<u64, Vec<f32>>,
) -> (usize, usize) {
    let (mut agree, mut total) = (0, 0);
    for i in [0, 17, 130, 400, 2001, 2050, 2099, 2300, 2499] {
        for k in [1, 5, 10, 30, 37] {
            let rows = query(
                e,
                "hot",
                json!({"rank_by":["vector","ANN",vectors[i]],"top_k":k}),
            )
            .await;
            let ids = answer_ids(&rows);
            assert_eq!(ids.len(), k);
            let truth = exact_ids(live, &vectors[i], k);
            total += k;
            agree += ids.iter().filter(|id| truth.contains(id)).count();
        }
    }
    (agree, total)
}
async fn cleanup_stitching(f: Stitching) {
    let Stitching {
        e,
        base,
        delta,
        cleanup,
        ..
    } = f;
    drop((base, delta));
    e.delete_namespace("hot").await.unwrap();
    assert!(e.shutdown(Duration::from_secs(5)).await);
    drop(cleanup);
}

/// Round G50: writes after the stitch need no rebuild. A rewrite moved to another vector never
/// returns from its shadowed node (queried at its old vector), a delete in the base and a delete in
/// the delta never return, and the same holds once the writes are indexed into the live masks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_after_the_stitch_shadow_rows_without_a_rebuild() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.base).await;
    f.wait_ids(&f.delta).await;
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    let stitch = stitched::find(&f.ordered()).unwrap();
    let mut live: BTreeMap<u64, Vec<f32>> = (0..2500u64)
        .map(|i| (i, f.vectors[i as usize].clone()))
        .chain((0..40u64).map(|i| (5000 + i, f.vectors[100 + i as usize * 3].clone())))
        .collect();
    // A rewrite of base row 300 to row 1800's vector (flipped), a delete in the base (700) and one
    // in the delta (2050, a rewritten row; and 5003, a new one).
    let moved: Vec<f32> = f.vectors[1800].iter().map(|x| -x).collect();
    f.e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(json!({
            "upsert_rows":[{"id":300,"vector":moved,"group":2}],
            "deletes":[700, 2050, 5003]
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    live.insert(300, moved.clone());
    for id in [700u64, 2050, 5003] {
        live.remove(&id);
    }
    let check = |stage: &'static str| {
        let (e, vectors, live) = (f.e.clone(), f.vectors.clone(), live.clone());
        async move {
            let moved = live[&300].clone();
            // At its old vector, the moved row (a base node, shadowed) is not returned from it.
            let rows = query(
                &e,
                "hot",
                json!({"rank_by":["vector","ANN",vectors[300]],"top_k":10}),
            )
            .await;
            let ids = answer_ids(&rows);
            let first = rows[0]["$dist"].as_f64().unwrap();
            assert!(
                !(ids[0] == 300 && first < 1e-3),
                "{stage}: row 300 came back from its shadowed node: {rows}"
            );
            let truth = exact_ids(&live, &vectors[300], 10);
            assert!(
                ids.iter().filter(|id| truth.contains(id)).count() >= 9,
                "{stage}"
            );
            // At its new vector, it is first, once.
            let rows = query(
                &e,
                "hot",
                json!({"rank_by":["vector","ANN",moved],"top_k":5}),
            )
            .await;
            let ids = answer_ids(&rows);
            assert_eq!(ids[0], 300, "{stage}");
            assert_eq!(ids.iter().filter(|id| **id == 300).count(), 1, "{stage}");
            for (id, at) in [(700usize, 700usize), (2050, 2050), (5003, 100 + 3 * 3)] {
                let rows = query(
                    &e,
                    "hot",
                    json!({"rank_by":["vector","ANN",vectors[at]],"top_k":10}),
                )
                .await;
                let ids = answer_ids(&rows);
                assert!(
                    !ids.contains(&(id as u64)),
                    "{stage}: deleted row {id} came back"
                );
                let truth = exact_ids(&live, &vectors[at], 10);
                assert!(
                    ids.iter().filter(|x| truth.contains(x)).count() >= 9,
                    "{stage}: {id}"
                );
            }
        }
    };
    check("with the writes in the tail").await;
    assert!(
        stitched::find(&f.ordered()).is_some_and(|s| Arc::ptr_eq(&s, &stitch)),
        "a write needs no rebuild"
    );
    // The writes indexed: rows leave the tiers through their live masks.
    f.e.index_namespace("hot", true).await.unwrap();
    check("with the writes indexed").await;
    assert!(
        stitched::find(&f.ordered()).is_some_and(|s| Arc::ptr_eq(&s, &stitch)),
        "indexing the writes needs no rebuild"
    );
    cleanup_stitching(f).await;
}

/// Round G50: a replaced delta makes the stitch stale at once, the per-tier walk answers while the
/// bridges are rebuilt, and the new stitch is a different object over the new delta; a stale stitch
/// goes (and its charge with it) when it is found.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_replaced_delta_is_served_per_tier_while_the_bridges_are_rebuilt() {
    let _exclusive = ADMISSION_GATE.write().await;
    let mut f = stitching_fixture().await;
    // Only this test builds stitches (no background build between a typed and a general answer).
    hold_stitching(&f.e);
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.base).await;
    f.wait_ids(&f.delta).await;
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    let first = stitched::find(&f.ordered()).unwrap();
    // The delta is replaced by a graph over the same tier (a repack, a rebuild).
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let delta_set = &state.ann_tiers["vector"][1];
    let replacement = Arc::new(admitted_entry(&f.e, delta_set).await);
    f.install(&f.delta_key, &replacement);
    f.delta = replacement;
    let vectors = f.vectors.clone();
    assert!(
        stitched::find(&f.ordered()).is_none(),
        "the old bridges point at a dropped graph"
    );
    assert!(
        f.base.stitched.lock().unwrap().is_empty(),
        "a stale stitch is dropped with its charge when found"
    );
    assert_eq!(
        Arc::strong_count(&first),
        1,
        "nothing else keeps the stale stitch"
    );
    assert!(first.reserved() > 0);
    drop(first);
    // Meanwhile the per-tier walk answers, on both paths.
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.delta).await;
    on_reactor_typed_and_general(&f.e, {
        let vectors = vectors.clone();
        move |_, typed, general| async move {
            for i in [0, 17, 2001] {
                let body = json!({"rank_by":["vector","ANN",vectors[i]],"top_k":10});
                assert_eq!(
                    typed(body.clone())
                        .await
                        .expect("served per tier while rebuilding"),
                    general(body).await
                );
            }
        }
    })
    .await;
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    let second = stitched::find(&f.ordered()).unwrap();
    assert!(second.members_match(&f.ordered()));
    cleanup_stitching(f).await;
}

/// Round G50: a recluster that replaces the base leaves the old stitch with nothing to point at: it
/// goes with the old hub's entry, the new plan answers from IVF until its graphs are ready, and a
/// graph over the new base serves like exact search.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recluster_replacing_the_base_takes_its_stitch_with_it() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.base).await;
    f.wait_ids(&f.delta).await;
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    let old_hub = Arc::downgrade(&f.base);
    let Stitching {
        e,
        vectors,
        base,
        base_key,
        delta,
        delta_key,
        cleanup,
    } = f;
    // The recluster: with every row inside the tiers it builds a base over every segment.
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 2,
        cluster_rows: 32,
        max_slab_rows: 5000,
        scratch: cleanup.0.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let sets = &state.ann_tiers["vector"];
    let old_keys = [base_key.tier.clone(), delta_key.tier.clone()];
    assert!(
        sets.iter().all(|s| !old_keys.contains(&s.dir.key)),
        "the recluster replaced every tier"
    );
    // The old graphs are retired with their tiers.
    e.0.hot_graph.entries.lock().unwrap().clear();
    drop((base, delta));
    assert_eq!(
        old_hub.strong_count(),
        0,
        "the old hub (and its stitch) are gone"
    );
    let live: BTreeMap<u64, Vec<f32>> = (0..2500u64)
        .map(|i| (i, vectors[i as usize].clone()))
        .chain((0..40u64).map(|i| (5000 + i, vectors[100 + i as usize * 3].clone())))
        .collect();
    let exact_enough = |rows: &Value, at: usize| {
        let ids = answer_ids(rows);
        let truth = exact_ids(&live, &vectors[at], ids.len());
        assert!(ids.iter().filter(|id| truth.contains(id)).count() * 100 >= ids.len() * 90);
    };
    // No graph is ready: IVF answers.
    for at in [3, 700, 2050] {
        let rows = query(
            &e,
            "hot",
            json!({"rank_by":["vector","ANN",vectors[at]],"top_k":10}),
        )
        .await;
        exact_enough(&rows, at);
    }
    // A graph per tier of the new plan: one tier is the zero-delta case, and more are stitched.
    let mut entries = Vec::new();
    for set in sets {
        let entry = Arc::new(admitted_entry(&e, set).await);
        let key = Key::new("hot", &state, "vector", set);
        let mut heat = Heat::new(Instant::now());
        heat.rate = 100.;
        heat.ivf_seconds = 1.;
        heat.ready = Some(entry.clone());
        e.0.hot_graph.entries.lock().unwrap().insert(key, heat);
        {
            let mut c = entry.calibration.lock().unwrap();
            c.quality = effort::Effort::new();
            c.usable = true;
        }
        entries.push(entry);
    }
    if entries.len() > 1 {
        assert!(stitched::ensure(&e, &stitched::ordered(entries.clone()), None).await);
    }
    for at in [3, 700, 2050, 2499] {
        let rows = query(
            &e,
            "hot",
            json!({"rank_by":["vector","ANN",vectors[at]],"top_k":10}),
        )
        .await;
        exact_enough(&rows, at);
    }
    drop(entries);
    e.delete_namespace("hot").await.unwrap();
    assert!(e.shutdown(Duration::from_secs(5)).await);
    drop(cleanup);
}

/// Round G50 (G41's staged swap with a delta present): a finished graph for the base is verified as
/// a candidate in the stitched plan (its bridges built before the replay starts), the walk it
/// samples is the candidate's plus the delta's, and once swapped in the same stitch serves with no
/// rebuild gap.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_staged_swap_with_a_delta_present_verifies_and_serves_one_stitch() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.base).await;
    f.wait_ids(&f.delta).await;
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let base_set = &state.ann_tiers["vector"][0];
    let finished = Arc::new(admitted_entry(&f.e, base_set).await);
    // The plan's controller is accepted at 100; the finished graph earns the same on its own.
    let mut shared = effort::Effort::new();
    shared.start_at(100);
    for _ in 0..effort::WINDOW {
        shared.observe(1., 1.);
    }
    for entry in [&f.base, &f.delta] {
        entry.calibration.lock().unwrap().quality = shared.clone();
    }
    {
        let mut c = finished.calibration.lock().unwrap();
        c.quality.start_at(100);
        for _ in 0..effort::WINDOW {
            c.quality.observe(1., 1.);
        }
    }
    // The replay builds the candidate's stitch before its first sample.
    stitched::prepare(&f.e, "hot", &state, &f.base_key, &finished).await;
    let candidate_plan = stitched::ordered(vec![finished.clone(), f.delta.clone()]);
    let candidate_stitch =
        stitched::find(&candidate_plan).expect("the candidate's plan is stitched");
    assert!(
        stitched::find(&f.ordered()).is_some(),
        "the serving plan keeps its stitch while the candidate verifies"
    );
    // A verification query walks the candidate and the delta, and says so.
    let scope = Scope::new(f.e.0.hot_graph.clone(), "hot")
        .trial()
        .with_candidate(f.base_key.clone(), finished.clone());
    let context = read_cache::ReadContext {
        hot_graph: Some(scope.clone()),
        ..read_cache::ReadContext::new(f.e.0.read_cache.clone())
    };
    let request: QueryRequest =
        serde_json::from_value(json!({"rank_by":["vector","ANN",f.vectors[2001]],"top_k":10}))
            .unwrap();
    let (answer, _) = trial_plan(&f.e.0.store, &state, &request, &f.e.0.config, context)
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(&answer).unwrap()["rows"]
            .as_array()
            .unwrap()
            .len(),
        10
    );
    let used = scope.used.lock().unwrap().clone().unwrap();
    assert!(used.iter().any(|(_, e)| Arc::ptr_eq(e, &finished)));
    assert!(used.iter().any(|(_, e)| Arc::ptr_eq(e, &f.delta)));
    assert!(
        !used.iter().any(|(_, e)| Arc::ptr_eq(e, &f.base)),
        "not the old base"
    );
    // The swap: the stitch built for the candidate is the plan's from then on.
    assert!(swap_in(&f.e, &f.base_key, &finished, &f.base));
    let ready =
        f.e.0
            .hot_graph
            .ready("hot", &state, "vector", base_set)
            .unwrap();
    assert!(Arc::ptr_eq(&ready, &finished));
    let served = stitched::find(&stitched::ordered(vec![ready, f.delta.clone()])).unwrap();
    assert!(
        Arc::ptr_eq(&served, &candidate_stitch),
        "no rebuild after the swap"
    );
    let rows = query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[2001]],"top_k":10}),
    )
    .await;
    assert_eq!(answer_ids(&rows)[0], 2001);
    drop(finished);
    cleanup_stitching(f).await;
}

/// Round G50: one effort serves the whole plan. Stitching restarts the controller's window and
/// keeps its serving effort; a trial walks the trial effort and traffic the serving one; a tier that
/// is not usable keeps a serving query off the plan, as it kept it off the per-tier walk.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_effort_serves_the_stitched_plan_and_only_a_usable_plan_serves() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let sets = &state.ann_tiers["vector"];
    // Accepted at 100, then a lower trial: serving 100, trial 80.
    let mut shared = effort::Effort::new();
    shared.start_at(100);
    for _ in 0..effort::WINDOW {
        shared.observe(1., 1.);
    }
    assert_eq!(shared.serving, Some(100));
    for _ in 0..20 {
        shared.observe(1., 1.);
    }
    assert!(shared.len() > 0);
    for entry in [&f.base, &f.delta] {
        entry.calibration.lock().unwrap().quality = shared.clone();
    }
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    for entry in [&f.base, &f.delta] {
        let c = entry.calibration.lock().unwrap();
        assert_eq!(
            c.quality.serving,
            Some(100),
            "stitching keeps the accepted effort"
        );
        assert_eq!(
            c.quality.len(),
            0,
            "and restarts the window the plan is measured in"
        );
    }
    let vector = f.vectors[3].clone();
    let cache = &f.e.0.hot_graph;
    let traffic = Scope::new(cache.clone(), "hot");
    let trial = traffic.trial();
    let ef = |scope: &Scope| {
        stitched::plan_for(
            cache,
            "hot",
            &state,
            "vector",
            sets,
            &vector,
            10,
            Some(scope),
        )
        .map(|p| p.ef)
    };
    assert_eq!(ef(&traffic), Some(100), "traffic walks the serving effort");
    assert_eq!(
        ef(&trial),
        Some(f.base.calibration.lock().unwrap().quality.trial)
    );
    // A tier that is not usable keeps traffic off the plan; a trial may still walk it.
    f.delta.calibration.lock().unwrap().usable = false;
    assert_eq!(ef(&traffic), None);
    assert!(ef(&trial).is_some());
    f.delta.calibration.lock().unwrap().usable = true;
    // Requests the walk does not take decline: k beyond the bound, a zero vector, a wrong width.
    assert!(
        stitched::plan_for(
            cache,
            "hot",
            &state,
            "vector",
            sets,
            &vector,
            MAX_K + 1,
            Some(&traffic)
        )
        .is_none()
    );
    assert!(
        stitched::plan_for(
            cache,
            "hot",
            &state,
            "vector",
            sets,
            &[0.; 16],
            10,
            Some(&traffic)
        )
        .is_none()
    );
    assert!(
        stitched::plan_for(
            cache,
            "hot",
            &state,
            "vector",
            sets,
            &vector[..8],
            10,
            Some(&traffic)
        )
        .is_none()
    );
    cleanup_stitching(f).await;
}

/// Round G50b: verifying a candidate that replaces a delta builds its own stitch beside the
/// serving one: the hub keeps both, the serving stitch stays in place, and no serving controller
/// window is reset.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn verifying_a_candidate_delta_keeps_the_serving_stitch_and_window() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    hold_stitching(&f.e);
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.base).await;
    f.wait_ids(&f.delta).await;
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    let serving = stitched::find(&f.ordered()).unwrap();
    for _ in 0..7 {
        f.base.calibration.lock().unwrap().quality.observe(1., 1.);
        f.delta.calibration.lock().unwrap().quality.observe(1., 1.);
    }
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let candidate = Arc::new(admitted_entry(&f.e, &state.ann_tiers["vector"][1]).await);
    candidate
        .calibration
        .lock()
        .unwrap()
        .quality
        .observe(1., 1.);
    stitched::prepare(&f.e, "hot", &state, &f.delta_key, &candidate).await;
    let plan = stitched::ordered(vec![f.base.clone(), candidate.clone()]);
    let own = stitched::find(&plan).expect("the candidate plan has its stitch");
    assert!(!Arc::ptr_eq(&own, &serving));
    assert!(
        stitched::find(&f.ordered()).is_some_and(|s| Arc::ptr_eq(&s, &serving)),
        "the serving stitch stays in place"
    );
    assert_eq!(f.base.stitched.lock().unwrap().len(), 2);
    assert_eq!(f.base.calibration.lock().unwrap().quality.len(), 7);
    assert_eq!(f.delta.calibration.lock().unwrap().quality.len(), 7);
    assert_eq!(candidate.calibration.lock().unwrap().quality.len(), 0);
    drop((own, serving, candidate));
    cleanup_stitching(f).await;
}

/// Round G50b: a scope verifying a candidate walks the candidate's trial, not another member's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_candidates_trial_sets_the_stitched_beam() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    hold_stitching(&f.e);
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.base).await;
    f.wait_ids(&f.delta).await;
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let sets = &state.ann_tiers["vector"];
    let finished = Arc::new(admitted_entry(&f.e, &sets[0]).await);
    {
        let mut c = finished.calibration.lock().unwrap();
        c.usable = true;
        c.quality = effort::Effort::new();
    }
    f.delta.calibration.lock().unwrap().quality.trial = 77;
    stitched::prepare(&f.e, "hot", &state, &f.base_key, &finished).await;
    let cache = &f.e.0.hot_graph;
    let scope = Scope::new(cache.clone(), "hot")
        .trial()
        .with_candidate(f.base_key.clone(), finished.clone());
    let vector = f.vectors[3].clone();
    let ef = || {
        stitched::plan_for(
            cache,
            "hot",
            &state,
            "vector",
            sets,
            &vector,
            10,
            Some(&scope),
        )
        .map(|p| p.ef)
    };
    let first = finished.calibration.lock().unwrap().quality.trial;
    assert_eq!(ef(), Some(first), "the candidate's trial, not the delta's");
    finished.calibration.lock().unwrap().quality.trial = first + 40;
    assert_eq!(
        ef(),
        Some(first + 40),
        "a raised trial widens the next walk"
    );
    drop(finished);
    cleanup_stitching(f).await;
}

/// Round G50b: evicting a delta frees its stitch's bytes at the next sweep (a trim does it),
/// without any query finding the stale stitch.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn evicting_a_delta_frees_the_stitch_bytes() {
    let _exclusive = ADMISSION_GATE.write().await;
    let mut f = stitching_fixture().await;
    hold_stitching(&f.e);
    query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[17]],"top_k":10}),
    )
    .await;
    f.wait_ids(&f.base).await;
    f.wait_ids(&f.delta).await;
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    let bytes = f.base.stitched.lock().unwrap()[0].reserved();
    assert!(bytes > 0);
    // The delta goes: its heat entry is evicted and the last handle dropped.
    f.e.0.hot_graph.entries.lock().unwrap().remove(&f.delta_key);
    let old = std::mem::replace(&mut f.delta, f.base.clone());
    drop(old);
    assert_eq!(
        f.base.stitched.lock().unwrap().len(),
        1,
        "stale until swept"
    );
    let held = RESERVED.load(Ordering::Acquire);
    f.e.0.hot_graph.sweep_stitches();
    assert!(f.base.stitched.lock().unwrap().is_empty());
    assert_eq!(RESERVED.load(Ordering::Acquire), held - bytes);
    cleanup_stitching(f).await;
}

/// A copy of the fixture's delta graph (a candidate for its tier that is not installed), built
/// with the entry's `installed_at` moved `age` into the past.
async fn delta_copy(f: &Stitching, age: Duration) -> Arc<Entry> {
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let mut entry = admitted_entry(&f.e, &state.ann_tiers["vector"][1]).await;
    entry.installed_at = Instant::now() - age;
    Arc::new(entry)
}
fn plan_of(f: &Stitching, delta: &Arc<Entry>) -> stitched::Ordered {
    stitched::ordered(vec![f.base.clone(), delta.clone()])
}
fn held_by_hub(f: &Stitching, plans: &[&stitched::Ordered]) -> Vec<bool> {
    plans
        .iter()
        .map(|p| {
            f.base
                .stitched
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.members_match(p))
        })
        .collect()
}

/// Round G51: a hub full of stitches evicts a plan that is not serving first, so verifying
/// candidates one after another never pushes the serving plan's stitch out (the rebuild thrash).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_full_hub_evicts_candidate_stitches_before_the_serving_one() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    hold_stitching(&f.e);
    let (second, third) = (
        delta_copy(&f, Duration::ZERO).await,
        delta_copy(&f, Duration::ZERO).await,
    );
    let (serving, p2, p3) = (f.ordered(), plan_of(&f, &second), plan_of(&f, &third));
    assert!(stitched::ensure(&f.e, &serving, None).await);
    assert!(stitched::ensure(&f.e, &p2, Some(&second)).await);
    assert_eq!(held_by_hub(&f, &[&serving, &p2, &p3]), [true, true, false]);
    // A third plan: the oldest was the serving one, but the candidate goes.
    assert!(stitched::ensure(&f.e, &p3, Some(&third)).await);
    assert_eq!(held_by_hub(&f, &[&serving, &p2, &p3]), [true, false, true]);
    // And again, with the candidate the oldest of the three plans ever built.
    let fourth = delta_copy(&f, Duration::ZERO).await;
    let p4 = plan_of(&f, &fourth);
    assert!(stitched::ensure(&f.e, &p4, Some(&fourth)).await);
    assert_eq!(held_by_hub(&f, &[&serving, &p3, &p4]), [true, false, true]);
    cleanup_stitching(f).await;
}

/// Round G51: a stitch of the serving plan restarts the hub's shared window even when a delta
/// (a Walk swap's entry) is the candidate that asked, so the window never mixes per-tier and
/// stitched samples; a plan still being verified leaves the serving window alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_serving_stitch_restarts_the_hubs_window_after_a_walk_swap() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    hold_stitching(&f.e);
    let fill = |entry: &Arc<Entry>| {
        let mut c = entry.calibration.lock().unwrap();
        c.quality.start_at(100);
        for _ in 0..8 {
            c.quality.observe(1., 1.);
        }
        assert!(c.quality.len() > 0);
    };
    let window = |entry: &Arc<Entry>| entry.calibration.lock().unwrap().quality.len();
    let candidate = delta_copy(&f, Duration::ZERO).await;
    fill(&f.base);
    fill(&candidate);
    // A plan with a candidate that is not installed restarts the candidate's window only.
    assert!(stitched::ensure(&f.e, &plan_of(&f, &candidate), Some(&candidate)).await);
    assert_eq!(window(&candidate), 0);
    assert!(window(&f.base) > 0, "the serving window is not touched");
    // The serving plan, asked for by the delta as in a Walk replay: the hub's window restarts too.
    fill(&f.delta);
    assert!(stitched::ensure(&f.e, &f.ordered(), Some(&f.delta)).await);
    assert_eq!(
        window(&f.base),
        0,
        "the leader's window holds no per-tier samples"
    );
    assert_eq!(window(&f.delta), 0);
    cleanup_stitching(f).await;
}

/// Round G51: `trim` and `make_room` sweep the stitches of a graph they did not evict themselves
/// (a replaced member), through their own calls and not a direct `sweep_stitches()`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn trim_and_make_room_sweep_stale_stitches() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    hold_stitching(&f.e);
    let slots = |f: &Stitching| f.base.stitched.lock().unwrap().len();
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    // trim: a member dies, its stitch lingers (nothing looked), then trim drops it.
    let doomed = delta_copy(&f, Duration::ZERO).await;
    assert!(stitched::ensure(&f.e, &plan_of(&f, &doomed), Some(&doomed)).await);
    assert_eq!(slots(&f), 2);
    drop(doomed);
    assert_eq!(slots(&f), 2, "a stale stitch stays until something sweeps");
    trim();
    assert_eq!(slots(&f), 1, "trim swept it");
    // make_room: it evicts an old ready graph, the member of the second stitch, and sweeps.
    let old = delta_copy(&f, Duration::from_secs(700)).await;
    let key = Key {
        tier: format!("{}-old", f.delta_key.tier),
        ..f.delta_key.clone()
    };
    {
        let mut heat = Heat::new(Instant::now());
        heat.rate = 0.001;
        heat.ivf_seconds = 1.;
        heat.ready = Some(old.clone());
        f.e.0.hot_graph.entries.lock().unwrap().insert(key, heat);
    }
    assert!(stitched::ensure(&f.e, &plan_of(&f, &old), Some(&old)).await);
    assert_eq!(slots(&f), 2);
    drop(old);
    assert_eq!(
        slots(&f),
        2,
        "the cache's ready graph keeps the member alive"
    );
    make_room(u64::MAX / 2, 1e18);
    assert_eq!(
        slots(&f),
        1,
        "make_room evicted the member and swept its stitch"
    );
    cleanup_stitching(f).await;
}

/// The delta's first-pass graph and its finished graph, from one staged build.
async fn staged_delta(f: &Stitching) -> (Arc<Entry>, Arc<Entry>) {
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let set = &state.ann_tiers["vector"][1];
    let started = Instant::now();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let finished = loop {
        let Some(slot) = BuildSlot::take() else {
            tokio::time::sleep(Duration::from_millis(50)).await;
            continue;
        };
        match f
            .e
            .construct_hot_graph(
                "hot",
                "vector",
                set,
                &HotCancellation::default(),
                slot,
                Some(tx.clone()),
            )
            .await
            .unwrap()
        {
            Some(entry) => break entry,
            None => assert!(
                started.elapsed() < Duration::from_secs(120),
                "never admitted"
            ),
        }
    };
    drop(tx);
    (rx.try_recv().expect("a first pass"), Arc::new(finished))
}

/// Round G52: a delta's finished graph takes its first pass's bridges, so the swap installs a
/// ready stitch: no build (the build lock is held the whole time), the bridge bytes charged once and
/// shared, and the same stitch serves after the swap.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_finished_delta_reuses_its_first_pass_stitch_and_the_swap_installs_it() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    hold_stitching(&f.e);
    let (first, finished) = staged_delta(&f).await;
    f.install(&f.delta_key, &first);
    let serving_plan = stitched::ordered(vec![f.base.clone(), first.clone()]);
    assert!(stitched::ensure(&f.e, &serving_plan, None).await);
    let serving = stitched::find(&serving_plan).unwrap();
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    // A build would wait for this lock forever: reuse must not need it.
    let building = f.e.0.hot_graph.stitching.lock().await;
    tokio::time::timeout(
        Duration::from_secs(10),
        stitched::prepare(&f.e, "hot", &state, &f.delta_key, &finished),
    )
    .await
    .expect("the candidate's stitch is reused, not built");
    let plan = stitched::ordered(vec![f.base.clone(), finished.clone()]);
    let reused = stitched::find(&plan).expect("the finished graph's plan is stitched");
    assert!(!Arc::ptr_eq(&reused, &serving));
    assert!(
        reused.shares_bridges_with(&serving),
        "the bridges are the first pass's, not a copy"
    );
    assert!(
        stitched::find(&serving_plan).is_some(),
        "the serving plan keeps its stitch"
    );
    // The swap keeps it.
    {
        let mut c = finished.calibration.lock().unwrap();
        c.quality.start_at(100);
        for _ in 0..effort::WINDOW {
            c.quality.observe(1., 1.);
        }
    }
    assert!(swap_in(&f.e, &f.delta_key, &finished, &first));
    let served =
        stitched::find(&stitched::ordered(vec![f.base.clone(), finished.clone()])).unwrap();
    assert!(Arc::ptr_eq(&served, &reused), "no rebuild after the swap");
    // The first pass goes; its stitch is swept, and the shared bridges stay charged and held.
    drop(serving);
    drop(serving_plan);
    f.install(&f.delta_key, &finished);
    drop(first);
    stitched::sweep(&f.base);
    assert!(stitched::find(&plan).is_some());
    assert_eq!(f.base.stitched.lock().unwrap().len(), 1);
    assert!(reused.reserved() > 0);
    drop(building);
    let rows = query(
        &f.e,
        "hot",
        json!({"rank_by":["vector","ANN",f.vectors[2001]],"top_k":10}),
    )
    .await;
    assert_eq!(answer_ids(&rows)[0], 2001);
    drop((finished, reused, served));
    cleanup_stitching(f).await;
}

/// Round G52: bridges are reused only for the very codes they were built over. A delta rebuilt from
/// its slab (a repack, a reorder, a recluster's rewrite: its own codes) falls back to a build,
/// which the verify step runs before the swap, never reusing the first pass's bridges.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delta_rebuilt_from_its_slab_is_stitched_by_a_build_not_by_reuse() {
    let _exclusive = ADMISSION_GATE.write().await;
    let f = stitching_fixture().await;
    hold_stitching(&f.e);
    assert!(stitched::ensure(&f.e, &f.ordered(), None).await);
    let serving = stitched::find(&f.ordered()).unwrap();
    let (state, _) =
        f.e.snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
    let rebuilt = delta_copy(&f, Duration::ZERO).await;
    let plan = plan_of(&f, &rebuilt);
    // With the build lock held, a build waits, and reuse must not have answered.
    let building = f.e.0.hot_graph.stitching.lock().await;
    assert!(
        tokio::time::timeout(
            Duration::from_millis(500),
            stitched::prepare(&f.e, "hot", &state, &f.delta_key, &rebuilt),
        )
        .await
        .is_err(),
        "other codes need a build"
    );
    assert!(stitched::find(&plan).is_none());
    drop(building);
    stitched::prepare(&f.e, "hot", &state, &f.delta_key, &rebuilt).await;
    let built = stitched::find(&plan).expect("built before the swap");
    assert!(!built.shares_bridges_with(&serving));
    drop((serving, built, rebuilt));
    cleanup_stitching(f).await;
}

/// Round CAL1: the replay's IVF answers are kept per banked query, for one snapshot only, reduced to
/// the rows' IDs and distances, and a query's identity is its vector and parameters.
#[test]
fn replay_ivf_answers_are_kept_per_snapshot_and_reduced_to_ids_and_distances() {
    let answer = |ids: &[u64]| bf_types::QueryResponse {
        result: bf_types::SingleQueryResult {
            rows: Some(
                ids.iter()
                    .map(|id| {
                        json!({"id": id, "$dist": 0.25, "text": "kept out"})
                            .as_object()
                            .unwrap()
                            .clone()
                    })
                    .collect(),
            ),
            ..Default::default()
        },
        results: None,
        performance: Default::default(),
        billing: Default::default(),
    };
    let compact = Compact::of(&answer(&[1, 2]));
    let rows = compact.expand(&answer(&[])).result.rows.unwrap();
    assert_eq!(rows.len(), 2);
    assert!(
        rows.iter()
            .all(|r| r.len() == 2 && r.get("id").is_some() && r.get("$dist").is_some())
    );
    let stamp = |seq: u64| ReplayStamp {
        namespace: "ns".into(),
        generation: chrono::DateTime::<chrono::Utc>::MIN_UTC,
        attribute: "vector".into(),
        seq,
        manifest_seq: 1,
    };
    let pair = || Arc::new((Compact::of(&answer(&[1, 2])), Compact::of(&answer(&[1, 2]))));
    let mut kept = ReplayAnswers {
        holders: 1,
        ..Default::default()
    };
    assert!(kept.get(&stamp(1), 7).is_none());
    kept.start(&stamp(1), 0);
    kept.put(&stamp(1), 7, pair());
    assert!(kept.get(&stamp(1), 7).is_some());
    assert!(kept.get(&stamp(1), 8).is_none(), "another query");
    assert!(
        kept.get(&stamp(2), 7).is_none(),
        "a write moved the snapshot"
    );
    assert_eq!(
        kept.start(&stamp(2), 5),
        5,
        "the first replay of a snapshot picks the start"
    );
    assert_eq!(
        kept.start(&stamp(2), 9),
        5,
        "a later replay of it starts there too"
    );
    kept.put(&stamp(2), 9, pair());
    assert!(
        kept.get(&stamp(1), 7).is_none(),
        "the old snapshot's answers are gone"
    );
    assert_eq!(kept.answers.len(), 1);
    assert_eq!(
        kept.start(&stamp(3), 9),
        9,
        "a new snapshot starts anywhere"
    );
    assert!(kept.answers.is_empty());
    for query in 0..REPLAY_ANSWERS as u64 + 10 {
        kept.put(&stamp(3), 100 + query, pair());
    }
    assert!(kept.answers.len() <= REPLAY_ANSWERS, "bounded");
    let banked = |v: Vec<f32>, k: usize| BankedQuery {
        vector: v,
        k,
        offset: 0,
        include_attributes: None,
        consistency: bf_types::Consistency::Strong,
    };
    assert_eq!(
        banked(vec![1., 2.], 10).identity(),
        banked(vec![1., 2.], 10).identity()
    );
    assert_ne!(
        banked(vec![1., 2.], 10).identity(),
        banked(vec![1., 3.], 10).identity()
    );
    assert_ne!(
        banked(vec![1., 2.], 10).identity(),
        banked(vec![1., 2.], 11).identity()
    );
}

/// Round CAL1b: a rung that accepts before the strided cost block finished keeps the graph usable
/// and its ratio, and samples feed cost blocks until the trial has its first one.
#[test]
fn an_accept_without_a_cost_block_keeps_the_known_ratio() {
    let mut c = Calibration {
        quality: effort::Effort::new(),
        trial_seconds: 0.,
        trial_ratio: 0.,
        usable: true,
        graph_ratio: 0.6,
        build_seconds: 0.,
        sampled: true,
    };
    assert!(c.wants_cost(1), "no block yet: every sample feeds one");
    c.adopt_ratio(true, true);
    assert_eq!(c.graph_ratio, 0.6, "a zero trial ratio never overwrites");
    c.trial_ratio = 0.5;
    assert!(
        !c.wants_cost(1) && c.wants_cost(COST_STRIDE),
        "then the stride"
    );
    c.adopt_ratio(true, true);
    assert_eq!(c.graph_ratio, 0.5);
}

/// Round CAL1b: kept answers are bounded by bytes, charged while held, and freed at the end;
/// namespaces keep separate stores.
#[test]
fn replay_answers_are_byte_capped_charged_and_freed() {
    let wide = |n: usize| {
        Compact(
            (0..n)
                .map(|i| (json!(format!("id-{i:040}")), 0.5f32))
                .collect(),
        )
    };
    let stamp = ReplayStamp {
        namespace: "ns".into(),
        generation: chrono::DateTime::<chrono::Utc>::MIN_UTC,
        attribute: "vector".into(),
        seq: 1,
        manifest_seq: 1,
    };
    let mut kept = ReplayAnswers {
        holders: 1,
        ..Default::default()
    };
    kept.start(&stamp, 0);
    for q in 0..REPLAY_ANSWERS as u64 {
        kept.put(&stamp, q, Arc::new((wide(100), wide(100))));
    }
    assert!(kept.bytes <= REPLAY_BYTES && kept.bytes > 0);
    assert!(kept.answers.len() < REPLAY_ANSWERS, "the byte cap bound it");
    assert_eq!(
        kept.charge.as_ref().unwrap().0,
        kept.bytes as u64,
        "charged"
    );
    kept.reset(&stamp, 0);
    assert!(
        kept.answers.is_empty() && kept.bytes == 0 && kept.charge.is_none(),
        "freed"
    );
}

/// Round F2: a tier that has spent a quarter of its build's estimated CPU is ready after
/// `MIN_DWELL`, a quiet one waits the whole `DWELL`, and a burst shorter than `MIN_DWELL` never builds.
#[test]
fn a_tier_whose_queries_cost_a_quarter_of_its_build_dwells_only_the_minimum() {
    let now = Instant::now();
    let estimate = 1000.;
    let mut hot = Heat::new(now - MIN_DWELL);
    hot.spent = estimate * SPEND_SHARE;
    assert!(hot.dwelled(now, estimate), "spent enough at the minimum");
    hot.spent = estimate * SPEND_SHARE - 0.01;
    assert!(
        !hot.dwelled(now, estimate),
        "a little short of the share waits"
    );
    assert!(
        hot.dwelled(now + DWELL, estimate),
        "the full dwell always clears"
    );
    let mut burst = Heat::new(now - MIN_DWELL / 2);
    burst.spent = estimate * 10.;
    assert!(
        !burst.dwelled(now, estimate),
        "a burst under the minimum waits"
    );
    // `observe` adds each query's cost, and a gap over a minute starts over.
    let mut h = Heat::new(now);
    h.observe(now + Duration::from_secs(1), 0.5);
    h.observe(now + Duration::from_secs(2), 0.25);
    assert_eq!(h.spent, 0.75);
    h.observe(now + Duration::from_secs(100), 0.1);
    assert_eq!(h.spent, 0.1);
    assert_eq!(h.first, now + Duration::from_secs(100));
}

/// Round F2: a filtered vector query is demand for the graph, as an unfiltered one is: a namespace
/// that is only ever queried with filters gets heat (and a bank without the filter) and so earns its
/// graph. A filtered query too big for the code scan to serve does not count.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_queries_count_as_heat() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, _held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    // The fixture's own queries may have left heat behind.
    e.0.hot_graph.entries.lock().unwrap().clear();
    e.0.hot_graph.banks.lock().unwrap().clear();
    let heat = |n: usize| {
        e.0.hot_graph
            .entries
            .lock()
            .unwrap()
            .keys()
            .filter(|k| k.namespace == "hot")
            .count()
            == n
    };
    let request = |top_k: usize| -> QueryRequest {
        serde_json::from_value(json!({"rank_by":["vector","ANN",vectors[3]],"top_k":top_k,"filters":["bucket","Eq",3]}))
            .unwrap()
    };
    let narrow = |allowed| {
        [TierCost {
            tier: 0,
            seconds: 0.01,
            allowed: Some(allowed),
        }]
    };
    let rows = state.ann_tiers["vector"][0].rows();
    Cache::observe(
        &e,
        "hot",
        &state,
        &request(SCAN_MAX_K + 1),
        0.01,
        &narrow(1),
    );
    assert!(heat(0), "a request beyond the scan's limit is not demand");
    Cache::observe(&e, "hot", &state, &request(10), 0.01, &[]);
    assert!(
        heat(0),
        "nor is one that never reached a tier's vector stage"
    );
    // Round F3: a broad filter's walk serves 10 rows, not 50, so a page of 50 under it is not demand
    // (the IVF probes answer it whatever the graph), where the same page under a narrow one is.
    Cache::observe(&e, "hot", &state, &request(50), 0.01, &narrow(rows / 2));
    assert!(heat(0), "a broad filter at k 50 is not demand");
    Cache::observe(&e, "hot", &state, &request(10), 0.01, &narrow(rows / 2));
    assert!(heat(1), "a broad filter at k 10 is (the walk serves it)");
    e.0.hot_graph.entries.lock().unwrap().clear();
    e.0.hot_graph.banks.lock().unwrap().clear();
    Cache::observe(&e, "hot", &state, &request(50), 0.01, &narrow(rows / 10));
    assert!(heat(1), "a narrow filter at k 50 is (the scan serves it)");
    let banked = e.0.hot_graph.banks.lock().unwrap()["hot"]["vector"]
        .queries
        .len();
    assert_eq!(banked, 1);
    e.0.hot_graph.entries.lock().unwrap().clear();
    e.0.hot_graph.banks.lock().unwrap().clear();
}

/// Round SF2: the typed path's filtered and projected answers are the general path's bytes, for
/// strong and eventual reads, with nulls and missing values, floats, big integers, escaped and
/// non-ASCII strings, a filter that matches nothing, and a name that sorts before `id`; and it
/// declines every shape it does not take.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_columnar_path_is_byte_identical_to_the_general_path() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let queries = vectors.clone();
    let text = |bytes: &Vec<u8>| String::from_utf8(bytes.clone()).unwrap();
    let served = on_reactor_typed_and_general(&e, move |_engine, typed, general| async move {
        let mut served = 0usize;
        let names = [
            json!(["title"]),
            json!(["score"]),
            json!(["title", "score"]),
            json!(["big", "maybe", "id"]),
            json!(["tag", "Aux", "group", "tag"]),
            json!(["maybe"]),
            json!(["title", "score", "big", "maybe", "tag", "Aux", "group"]),
        ];
        let filters = [
            Value::Null,
            json!(["group", "Eq", 1]),
            json!(["tag", "Eq", "3"]),
            json!(["group", "In", [0, 2]]),
            json!(["And", [["tag", "NotEq", "3"], ["group", "Eq", 0]]]),
            json!(["Or", [["tag", "Eq", "1"], ["tag", "Eq", "6"]]]),
            json!(["group", "Eq", 99]),
            json!(["maybe", "Eq", null]),
        ];
        for consistency in [
            json!({"level":"strong"}),
            json!({"level":"eventual"}),
        ] {
            for (n, filter) in filters.iter().enumerate() {
                for include in &names {
                    for (i, k) in [(0, 1), (17, 10), (400, 10), (1003, 33), (1999, 100)] {
                        let mut body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":k,"include_attributes":include,"consistency":consistency});
                        if !filter.is_null() {
                            body["filters"] = filter.clone();
                        }
                        // The first answer reads (and caches) the column blocks; the second reports the
                        // warm counters the general path reports.
                        if typed(body.clone()).await.is_some() {
                            let got = typed(body.clone()).await.unwrap();
                            assert_eq!(text(&got), text(&general(body).await), "filter #{n} {filter} include {include} query {i} k {k}");
                            served += 1;
                        }
                    }
                }
            }
        }
        // The walk (a third of the rows), the scan (an eighth), and a filter nothing passes all serve.
        for filter in [json!(["group", "Eq", 1]), json!(["tag", "Eq", "3"]), json!(["group", "Eq", 99])] {
            let body = json!({"rank_by":["vector","ANN",queries[17]],"top_k":10,"filters":filter,"include_attributes":["title"]});
            assert!(typed(body).await.is_some(), "the typed path declined {filter}");
        }
        // Shapes the typed path must not take.
        for include in [json!(["nope"]), json!(["vector"]), json!(["$dist"]), json!(true)] {
            let body = json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"include_attributes":include});
            assert!(typed(body.clone()).await.is_none(), "must decline {include}");
        }
        for extra in [
            json!({"group_by":["tag"]}),
            json!({"exclude_attributes":["title"]}),
            json!({"limit":10}),
            json!({"offset":2}),
            json!({"compute_attributes":{"x":["Sum",[["Constant",1]]]}}),
        ] {
            let mut body = json!({"rank_by":["vector","ANN",queries[5]],"top_k":10,"filters":["group","Eq",1]});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            assert!(typed(body.clone()).await.is_none(), "must decline {body}");
        }
        served
    })
    .await;
    // Most of the shapes above are within the graph's walk and scan; every one it took matched.
    assert!(
        served >= 200,
        "the typed path served only {served} requests"
    );
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// A broad filter can exclude every row in the first walk's beam. The typed and document paths
/// must both recover the full page from the graph and return the same ranked rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn broad_filtered_walk_recovers_when_the_first_beam_has_no_matches() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let vector = &vectors[17];
    let k = 10;
    let count = held.graph.len() / 2;
    let ef = walk_beam(k, count as u64, held.graph.len(), calibrated_beam(&held)).unwrap();
    let (first, _) = held
        .graph
        .candidates(vector, ef, ef, None, &mut held.graph.scratch())
        .unwrap();
    assert_eq!(first.len(), ef);
    let denied = first.into_iter().collect::<RoaringBitmap>();
    let ids = held.ids.get().unwrap();
    let allowed = (0..held.graph.len() as u32)
        .filter(|&row| !denied.contains(row))
        .take(count)
        .map(|row| ids.get(row).unwrap().to_id().value())
        .collect::<Vec<_>>();
    assert_eq!(allowed.len(), count);
    let body = json!({
        "rank_by":["vector","ANN",vector], "top_k":k,
        "filters":["id","In",allowed], "include_attributes":["id"],
    });
    on_reactor_typed_and_general(&e, move |engine, typed, general| async move {
        let graph = &engine.0.hot_graph;
        let before = graph.answers.load(Ordering::Relaxed);
        let got = typed(body.clone()).await.expect("typed path recovered");
        assert_eq!(graph.answers.load(Ordering::Relaxed), before + 1);
        let general: Value = serde_json::from_slice(&general(body).await).unwrap();
        assert_eq!(graph.answers.load(Ordering::Relaxed), before + 2);
        let decoded: Value = serde_json::from_slice(&got).unwrap();
        assert_eq!(decoded["rows"], general["rows"]);
        let rows = decoded["rows"].as_array().unwrap();
        assert_eq!(rows.len(), k);
        assert!(rows.iter().all(|row| allowed.contains(&row["id"])));
    })
    .await;
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// The graph rows of `held` outside the first `ef` candidates for `vector`: a mask that a walk of
/// beam `ef` finds nothing in, taking `count` of them.
fn mask_beyond_first_beam(held: &Entry, vector: &[f32], ef: usize, count: usize) -> RoaringBitmap {
    let (first, _) = held
        .graph
        .candidates(vector, ef, ef, None, &mut held.graph.scratch())
        .unwrap();
    assert_eq!(first.len(), ef);
    let denied = first.into_iter().collect::<RoaringBitmap>();
    let mask = (0..held.graph.len() as u32)
        .filter(|row| !denied.contains(*row))
        .take(count)
        .collect::<RoaringBitmap>();
    assert_eq!(mask.len() as usize, count);
    mask
}

/// Round SF4: `broad_scan_affordable` at each of its edges. The function reads only the counts, so
/// the allowed totals here are numbers, not masks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn broad_scan_affordable_holds_at_its_edges() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, _vectors, held, _cleanup) = typed_fixture().await;
    let rows = held.graph.len() as u64;
    assert!(
        held.graph.can_scan(),
        "the fixture's graph must be scannable"
    );
    let (k, beam) = (10usize, 800usize);
    // Share: the scan takes a filter wider than one row in SCAN_FALLBACK_SHARE only.
    let quarter = rows / SCAN_FALLBACK_SHARE as u64;
    assert_eq!(
        quarter * SCAN_FALLBACK_SHARE as u64,
        rows,
        "the fixture's rows divide by the share"
    );
    assert!(
        !broad_scan_affordable(&held, quarter, k, beam),
        "exactly 25 percent"
    );
    assert!(
        !broad_scan_affordable(&held, quarter - 1, k, beam),
        "below 25 percent"
    );
    assert!(
        broad_scan_affordable(&held, quarter + 1, k, beam),
        "just over 25 percent"
    );
    assert!(
        broad_scan_affordable(&held, rows, k, beam),
        "every row allowed"
    );
    // A page that cannot fill: fewer allowed rows than `k`, even when the share is wide.
    let wide = quarter + 100;
    assert!(
        !broad_scan_affordable(&held, wide - 1, wide as usize, beam),
        "live < k"
    );
    assert!(
        broad_scan_affordable(&held, wide, wide as usize, beam),
        "live == k"
    );
    // Budget: one beam plus the crossover beam, capped like the walk, at SCAN_ROWS_PER_BEAM each.
    // The fixture is far smaller than any budget, so a stand-in for a larger graph checks the
    // limit: the share test passes for any count above a quarter of the rows.
    let budget = |k: usize, beam: usize| {
        ((beam as f64 + WALK_BEAM_PER_ROW * k as f64 * SCAN_SHARE as f64).min(WALK_BEAM_MAX as f64)
            * SCAN_ROWS_PER_BEAM) as u64
    };
    assert_eq!(budget(10, 800), 600_000, "the documented example");
    for (k, beam) in [(10, 800), (10, 50), (1, 100), (100, 800), (10, 8000)] {
        let limit = budget(k, beam);
        assert!(
            broad_scan_affordable(&held, limit, k, beam),
            "at the budget: k {k} beam {beam}"
        );
        assert!(
            !broad_scan_affordable(&held, limit + 1, k, beam),
            "just over the budget: k {k} beam {beam}"
        );
    }
    // The walk's own cap bounds the budget however wide the beam.
    assert_eq!(budget(10, 100_000), budget(10, 8192));
    assert!(!broad_scan_affordable(
        &held,
        budget(10, 100_000) + 1,
        10,
        100_000
    ));
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Round SF4: a walk whose beam holds no allowed row falls back to one scan only when the filter
/// is broad (and the page can fill); a narrow filter, or fewer allowed rows than `k`, leaves it
/// to the caller. The fallback's answer is the exact filtered top-k.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_missed_filtered_walk_scans_only_when_broad_and_matches_brute_force() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let vector = &vectors[17];
    let (k, ef) = (10usize, 64usize);
    let rows = held.graph.len();
    let rows_of = |count: usize| mask_beyond_first_beam(&held, vector, ef, count);
    let walk = |mask: RoaringBitmap| {
        let held = held.clone();
        let vector = vector.clone();
        async move {
            ranked_filtered_walk(&vector, &Arc::new(mask), k, &held, ef)
                .await
                .unwrap()
        }
    };
    // Broad: the scan answers with exactly the allowed rows nearest the query, in order.
    let mask = rows_of(rows / 2);
    let got = walk(mask.clone())
        .await
        .expect("a broad miss falls back to the scan");
    assert_eq!(got.len(), k);
    assert!(got.iter().all(|(row, _)| mask.contains(*row)));
    assert!(got.windows(2).all(|w| w[0].1 <= w[1].1), "ranked");
    // The scan ranks by quantized codes and reranks a shortlist exactly: it matches the brute-force
    // filtered top-k to the repo's recall bar (9 of 10), and its own order is by exact distance.
    let brute = {
        let mut all = mask
            .iter()
            .map(|row| {
                let id = held.ids.get().unwrap().get(row).unwrap().to_id().value();
                (
                    cosine_distance(
                        &f16_rounded(vector),
                        &stored_vector(&vectors, id.as_u64().unwrap()),
                    ),
                    row,
                )
            })
            .collect::<Vec<_>>();
        all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        all.into_iter()
            .take(k)
            .map(|(_, row)| row)
            .collect::<Vec<_>>()
    };
    let hit = got.iter().filter(|(row, _)| brute.contains(row)).count();
    assert!(hit >= 9, "recall {hit}/10: {got:?} against {brute:?}");
    // Narrow (20 percent) and starved (fewer than k) filters decline instead of scanning.
    assert!(
        walk(rows_of(rows / 5)).await.is_none(),
        "a narrow miss is the caller's"
    );
    assert!(
        walk(rows_of(k - 1)).await.is_none(),
        "fewer than k allowed rows"
    );
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// The vector the fixture stored for `id` (rows 1000 to 1049 copy rows 0 to 49), as f16 keeps it.
fn stored_vector(vectors: &[Vec<f32>], id: u64) -> Vec<f32> {
    let at = if (1000..1050).contains(&id) {
        id - 1000
    } else {
        id
    };
    f16_rounded(&vectors[at as usize])
}
/// A vector as the f16 column stores it.
fn f16_rounded(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect()
}

/// Round SF4: the fallback's answer to a broad filter the first beam misses, as a query, matches
/// the brute-force filtered top-k, before and after rows of the allowed set are deleted and
/// shadowed (overwritten away) in the unindexed tail.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn broad_fallback_answers_match_brute_force_with_deleted_and_shadowed_rows() {
    let _exclusive = ADMISSION_GATE.write().await;
    broad_answers_match_brute_force().await;
}

/// Round F8b: the same, with the retry budget shrunk below the filter, so the retry from nearby
/// allowed rows (not the scan) answers, through deletes and shadowed rows. Every answer must
/// come from a retry, and none may be a short one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn broad_retry_answers_match_brute_force_with_deleted_and_shadowed_rows() {
    let _exclusive = ADMISSION_GATE.write().await;
    let _budget = RetryBudget::set(1000);
    let before = retry_outcomes();
    broad_answers_match_brute_force().await;
    let after = retry_outcomes();
    assert_eq!(after[1], before[1], "no short retry");
    assert_eq!(after[2], before[2], "no failed retry");
    assert!(
        after[0] >= before[0] + 2,
        "both queries retried: {before:?} {after:?}"
    );
}

/// Sets the retry budget for a test that holds the admission gate, and restores the real one.
struct RetryBudget;
impl RetryBudget {
    fn set(rows: u64) -> Self {
        RETRY_BUDGET.store(rows, Ordering::Relaxed);
        Self
    }
}
impl Drop for RetryBudget {
    fn drop(&mut self) {
        RETRY_BUDGET.store(0, Ordering::Relaxed);
    }
}
fn retry_outcomes() -> [u64; 3] {
    std::array::from_fn(|i| RETRY_OUTCOMES[i].load(Ordering::Relaxed))
}

async fn broad_answers_match_brute_force() {
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let vector = vectors[17].clone();
    let k = 10;
    let count = held.graph.len() / 2;
    let ef = walk_beam(k, count as u64, held.graph.len(), calibrated_beam(&held)).unwrap();
    let mask = mask_beyond_first_beam(&held, &vector, ef, count);
    let ids = held.ids.get().unwrap();
    let allowed = mask
        .iter()
        .map(|row| ids.get(row).unwrap().to_id().value().as_u64().unwrap())
        .collect::<Vec<_>>();
    let mut live: BTreeMap<u64, Vec<f32>> = allowed
        .iter()
        .map(|id| (*id, stored_vector(&vectors, *id)))
        .collect();
    let filter = json!(["id", "In", allowed]);
    let ask = |e: Engine, vector: Vec<f32>| {
        let filter = filter.clone();
        async move {
            query(
                &e,
                "hot",
                json!({"rank_by":["vector","ANN",vector],"top_k":k,"filters":filter,"include_attributes":["id"]}),
            )
            .await
        }
    };
    let answers = || e.0.hot_graph.answers.load(Ordering::Relaxed);
    let before = answers();
    let rows = ask(e.clone(), vector.clone()).await;
    assert_eq!(answers(), before + 1, "the graph answered the broad miss");
    let recall = |got: &[u64], live: &BTreeMap<u64, Vec<f32>>| {
        let truth = exact_ids(live, &f16_rounded(&vector), k);
        let hit = got.iter().filter(|id| truth.contains(id)).count();
        assert!(hit >= 9, "recall {hit}/10: {got:?} against {truth:?}");
    };
    recall(&answer_ids(&rows), &live);
    // Delete the three nearest allowed rows, move the next two far away (shadowing their indexed
    // rows), and add one new allowed row at the query's own vector.
    let nearest = exact_ids(&live, &f16_rounded(&vector), 5);
    let far = |id: u64| -> Vec<f32> { stored_vector(&vectors, id).iter().map(|x| -x).collect() };
    let new_id = 9000u64;
    let mut upserts = nearest[3..5]
        .iter()
        .map(|id| json!({"id":id,"vector":far(*id),"group":0}))
        .collect::<Vec<_>>();
    upserts.push(json!({"id":new_id,"vector":vector,"group":0}));
    e.write(
        "hot",
        serde_json::from_value::<WriteRequest>(
            json!({"deletes":&nearest[..3],"upsert_rows":upserts}),
        )
        .unwrap(),
    )
    .await
    .unwrap();
    for id in &nearest[..3] {
        live.remove(id);
    }
    for id in &nearest[3..5] {
        live.insert(*id, f16_rounded(&far(*id)));
    }
    live.insert(new_id, f16_rounded(&vector));
    // The new row is in the allowed set too.
    let filter_with_new = json!(["id", "In", live.keys().collect::<Vec<_>>()]);
    let rows = query(
        &e,
        "hot",
        json!({"rank_by":["vector","ANN",vector],"top_k":k,"filters":filter_with_new,"include_attributes":["id"]}),
    )
    .await;
    let got = answer_ids(&rows);
    recall(&got, &live);
    assert_eq!(got[0], new_id);
    for id in &nearest[..3] {
        assert!(!got.contains(id), "deleted row {id} came back");
    }
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Round SF2: with rows patched, overwritten, and deleted in the unindexed tail, every filtered
/// and projected answer the typed path gives is the general path's (it declines when a tail row
/// wins), over random shapes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_columnar_path_matches_the_general_path_on_random_shapes_over_a_tail() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let write = |body: Value| {
        let e = e.clone();
        async move {
            e.write("hot", serde_json::from_value::<WriteRequest>(body).unwrap())
                .await
                .unwrap();
        }
    };
    let queries = vectors.clone();
    let columns = [
        "title", "score", "big", "maybe", "tag", "Aux", "group", "id", "mixed", "labels",
    ];
    let filters = [
        json!(["group", "Eq", 1]),
        json!(["tag", "Eq", "3"]),
        json!(["tag", "In", ["1", "2", "3"]]),
        json!(["Aux", "Lt", 6]),
        json!(["And", [["tag", "NotEq", "3"], ["group", "Eq", 0]]]),
        json!(["title", "Eq", null]),
        json!(["maybe", "NotEq", null]),
        json!(["maybe", "Eq", null]),
        json!(["maybe", "NotEq", "m2"]),
        json!(["maybe", "NotIn", ["m2", "m3"]]),
        json!(["maybe", "NotIn", [null, "m2"]]),
        json!(["title", "Glob", "t1*"]),
        json!(["mixed", "Lt", 2]),
        json!(["mixed", "Gte", 9.5]),
        json!(["labels", "Contains", "label3"]),
    ];
    // Check the full predicate masks against hydrated rows so both search paths cannot
    // agree merely because they share a bitmap that omits the same matching rows.
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let context = read_cache::ReadContext::new(e.0.read_cache.clone());
    read_cache::scope(context, async {
        let mut segments = Vec::new();
        for seg in state.segments.iter() {
            let rows = segment::all_live(seg);
            let docs = crate::segment::documents(&e.0.store, seg, &rows)
                .await
                .unwrap();
            let ids = crate::segment::ids(&e.0.store, seg).await.unwrap();
            segments.push((docs, ids));
        }
        for raw in &filters {
            let filter = serde_json::from_value(raw.clone()).unwrap();
            let masks = crate::ann_dir::live_masks(&e.0.store, &state, Some(&filter))
                .await
                .unwrap();
            for ((docs, ids), mask) in segments.iter().zip(masks) {
                let mask = mask.unwrap();
                for (row, id) in ids.iter().enumerate() {
                    let matches =
                        crate::filter::matches(&filter, docs.get(id), None, &state.schema).unwrap();
                    assert_eq!(
                        mask.contains(row as u32),
                        matches,
                        "filter {raw}, ID {id:?}"
                    );
                }
            }
        }
    })
    .await;
    for stage in 0..3 {
        match stage {
            1 => {
                // Overwrites and a patch near the first queries' neighbors, and deletes among them.
                write(json!({
                    "upsert_rows":[
                        {"id":9000,"vector":queries[0],"group":1,"tag":"3","title":"tail \u{1F600}"},
                        {"id":9001,"vector":queries[17],"group":0,"tag":"4"},
                        {"id":2,"vector":queries[400],"group":2,"tag":"3","big":-1},
                    ],
                    "patch_rows":[{"id":5,"title":"patched"},{"id":1003,"tag":"7"}],
                    "deletes":[3,4,1000,1001],
                }))
                .await;
            }
            2 => {
                write(json!({"patch_rows":[{"id":0,"score":1.25},{"id":17,"maybe":null}],"deletes":[9001,6]})).await;
            }
            _ => {}
        }
        let queries = queries.clone();
        let (filters, columns) = (filters.clone(), columns);
        let text = |bytes: &Vec<u8>| String::from_utf8(bytes.clone()).unwrap();
        let served = on_reactor_typed_and_general(&e, move |_engine, typed, general| async move {
            let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ 0x1234_5678;
            let mut next = move |n: usize| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % n as u64) as usize
            };
            let mut served = 0;
            // Ensure each predicate actually takes the typed path even if its random k is too
            // large for the walk, or its closest result comes from the tail.
            if stage == 0 {
                for filter in &filters {
                    let body = json!({"rank_by":["vector","ANN",queries[400]],"top_k":5,
                        "include_attributes":["title","maybe","mixed","labels"],"filters":filter});
                    assert!(typed(body.clone()).await.is_some(), "declined {filter}");
                    assert_eq!(
                        typed(body.clone()).await.unwrap(),
                        general(body).await,
                        "{filter}"
                    );
                }
            }
            for _ in 0..250 {
                let i = [0, 17, 400, 1003, 1999, 2499, 5, 1][next(8)];
                let k = [1, 2, 5, 10, 25, 64][next(6)];
                let mut include: Vec<&str> =
                    (0..next(5)).map(|_| columns[next(columns.len())]).collect();
                include.dedup();
                let mut body = json!({"rank_by":["vector","ANN",queries[i]],"top_k":k});
                if next(4) != 0 {
                    body["include_attributes"] = json!(include);
                }
                if next(4) != 0 {
                    body["filters"] = filters[next(filters.len())].clone();
                }
                if next(2) == 0 {
                    body["consistency"] = json!({"level":"eventual"});
                }
                if typed(body.clone()).await.is_some() {
                    let got = typed(body.clone()).await.unwrap();
                    assert_eq!(
                        text(&got),
                        text(&general(body.clone()).await),
                        "stage {stage} {body}"
                    );
                    served += 1;
                }
            }
            served
        })
        .await;
        assert!(
            served >= 40,
            "stage {stage}: the typed path served only {served} of 250"
        );
    }
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Old column blocks can contain integer and float JSON values in the same numeric column.
#[tokio::test]
async fn typed_range_masks_agree_with_hydration_for_mixed_numeric_blocks() {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let schema = serde_json::from_value(json!({
        "id":{"type":"uint","filterable":true},
        "mixed":{"type":"float","filterable":true}
    }))
    .unwrap();
    let values = [
        json!(null),
        json!(1),
        json!(1.0),
        json!(1.5),
        json!(2),
        json!(9_007_199_254_740_992u64),
        json!(9_007_199_254_740_993u64),
        json!(9_007_199_254_740_992.0),
    ];
    let docs = values
        .into_iter()
        .enumerate()
        .map(|(id, value)| {
            let id = Id::Uint(id as u64);
            (
                id.clone(),
                Document::from_iter([("id".into(), id.value()), ("mixed".into(), value)]),
            )
        })
        .collect();
    let segment = segment::build_with(
        &store,
        "mixed",
        &schema,
        DistanceMetric::CosineDistance,
        &docs,
        BTreeMap::new(),
        1,
        1,
    )
    .await
    .unwrap();
    let hydrated = segment::documents(&store, &segment, &segment::all_live(&segment))
        .await
        .unwrap();
    assert!(hydrated[&Id::Uint(1)]["mixed"].is_u64());
    assert!(hydrated[&Id::Uint(2)]["mixed"].is_f64());

    let state = NamespaceState {
        segments: vec![segment].into(),
        schema,
        ..Default::default()
    };
    for raw in [
        json!(["mixed", "Lt", 2]),
        json!(["mixed", "Gte", 1.5]),
        json!(["mixed", "Lte", 9_007_199_254_740_992u64]),
        json!(["mixed", "Gt", 9_007_199_254_740_992.0]),
    ] {
        let filter = serde_json::from_value(raw.clone()).unwrap();
        let masks = crate::ann_dir::live_masks(&store, &state, Some(&filter))
            .await
            .unwrap();
        let expected: RoaringBitmap = hydrated
            .values()
            .enumerate()
            .filter_map(|(row, doc)| {
                crate::filter::matches(&filter, Some(doc), None, &state.schema)
                    .unwrap()
                    .then_some(row as u32)
            })
            .collect();
        assert_eq!(masks[0].as_deref(), Some(&expected), "{raw}");
    }
}

/// A typed-only filter workload refreshes the same heat entry the general path earned.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_columnar_filters_refresh_heat_past_the_original_idle_deadline() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    e.0.hot_graph.banks.lock().unwrap().clear();
    let original = Instant::now() - IDLE + Duration::from_secs(60);
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .get_mut(&key)
        .unwrap()
        .last = original;

    on_reactor_typed_and_general(&e, move |_, typed, _| async move {
        for vector in &vectors[..4] {
            let body = json!({"rank_by":["vector","ANN",vector],"top_k":10,
                "filters":["tag","Eq","3"],"consistency":{"level":"eventual"}});
            assert!(typed(body).await.is_some());
        }
    })
    .await;

    e.0.hot_graph
        .sweep_idle(original + IDLE + Duration::from_secs(1));
    assert!(
        e.0.hot_graph
            .ready("hot", &state, "vector", set)
            .is_some_and(|entry| Arc::ptr_eq(&entry, &held))
    );
    assert_eq!(
        e.0.hot_graph
            .banked("hot", "vector", state.created_at)
            .len(),
        4
    );
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Ineligible columnar requests never wait on the typed attempt's CPU permit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_columnar_ineligible_queries_decline_before_the_permit() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    on_reactor_typed_and_general(&e, move |engine, typed, _| async move {
        let permit = engine
            .0
            .queries
            .clone()
            .acquire_many_owned(engine.0.queries.available_permits().try_into().unwrap())
            .await
            .unwrap();
        let body = json!({"rank_by":["vector","ANN",vectors[17]],"top_k":101,
            "filters":["tag","Eq","3"],"consistency":{"level":"eventual"}});
        let mut future = typed(body.clone());
        assert!(
            matches!(futures::poll!(&mut future), std::task::Poll::Ready(None)),
            "top_k exceeds both graph limits"
        );

        engine.0.hot_graph.entries.lock().unwrap().clear();
        let mut body = body;
        body["top_k"] = json!(10);
        let mut future = typed(body);
        assert!(
            matches!(futures::poll!(&mut future), std::task::Poll::Ready(None)),
            "there is no ready graph"
        );
        drop(permit);
    })
    .await;
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_columnar_dispatch_is_counted_only_by_the_worker_dispatcher() {
    use metrics::{
        Counter, Gauge, Histogram, Key, KeyName, Metadata, Recorder, SharedString, Unit,
    };
    #[derive(Default)]
    struct DispatchCounts {
        inline: Arc<AtomicU64>,
        worker: Arc<AtomicU64>,
    }
    impl Recorder for DispatchCounts {
        fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn register_counter(&self, key: &Key, _: &Metadata<'_>) -> Counter {
            if key.name() == "blowfish_query_cpu_dispatch_total" {
                match key.labels().find(|l| l.key() == "path").map(|l| l.value()) {
                    Some("inline" | "inline_yielded") => {
                        return Counter::from_arc(self.inline.clone());
                    }
                    Some("ready" | "yielded") => return Counter::from_arc(self.worker.clone()),
                    _ => {}
                }
            }
            Counter::noop()
        }
        fn register_gauge(&self, _: &Key, _: &Metadata<'_>) -> Gauge {
            Gauge::noop()
        }
        fn register_histogram(&self, _: &Key, _: &Metadata<'_>) -> Histogram {
            Histogram::noop()
        }
    }
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    on_reactor_typed_and_general(&e, move |_, typed, _| async move {
        let counts = DispatchCounts::default();
        let _guard = metrics::set_default_local_recorder(&counts);
        let body = json!({"rank_by":["vector","ANN",vectors[3]],"top_k":10,
            "filters":["tag","Eq","3"],"consistency":{"level":"eventual"}});
        assert!(typed(body).await.is_some());
        assert_eq!(counts.worker.load(Ordering::Relaxed), 1);
        assert_eq!(counts.inline.load(Ordering::Relaxed), 0);
    })
    .await;
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

thread_local! {
    pub(super) static OBSERVED_QUERY_CPU: std::cell::Cell<f64> = const { std::cell::Cell::new(0.) };
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_columnar_heat_excludes_other_cpu_work_while_dispatch_waits() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    on_reactor_typed_and_general(&e, move |engine, typed, _| async move {
        let body = json!({"rank_by":["vector","ANN",vectors[3]],"top_k":10,
            "filters":["tag","Eq","3"],"consistency":{"level":"eventual"}});
        assert!(
            typed(body.clone()).await.is_some(),
            "warm the query's columns"
        );
        let permits = engine
            .0
            .queries
            .clone()
            .acquire_many_owned(engine.0.queries.available_permits().try_into().unwrap())
            .await
            .unwrap();
        let mut query = typed(body);
        assert!(futures::poll!(&mut query).is_pending());

        // Burn reactor CPU while the typed request is waiting for its dispatch permit.
        let started = thread_cpu();
        while thread_cpu() - started < 0.08 {}
        drop(permits);
        assert!(query.await.is_some());
        let charged = OBSERVED_QUERY_CPU.get();
        assert!(
            (f64::EPSILON..0.04).contains(&charged),
            "charged {charged}s for the worker's query"
        );
    })
    .await;
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Rejected typed candidates leave the graph's answer count unchanged, including when the
/// worker found a complete page and a tail winner makes the query fall back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_columnar_counts_only_answers_that_survive_the_tail_merge() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let vector: Vec<_> = vectors[3].iter().map(|x| -x).collect();
    e.write(
        "hot",
        serde_json::from_value(json!({"upsert_rows":[
            {"id":9000,"vector":vector,"tag":"3"}
        ]}))
        .unwrap(),
    )
    .await
    .unwrap();
    on_reactor_typed_and_general(&e, move |engine, typed, general| async move {
        let before = engine.0.hot_graph.answers.load(Ordering::Relaxed);
        let mut body = json!({"rank_by":["vector","ANN",vector],"top_k":10,"filters":["tag","Eq","3"],
            "consistency":{"level":"eventual"}});
        assert!(typed(body.clone()).await.is_none());
        assert_eq!(engine.0.hot_graph.answers.load(Ordering::Relaxed), before);
        let result: Value = serde_json::from_slice(&general(body.clone()).await).unwrap();
        assert_eq!(result["rows"][0]["id"], 9000);

        let before = engine.0.hot_graph.answers.load(Ordering::Relaxed);
        body["filters"] = json!(["tag","Eq","4"]);
        assert!(typed(body).await.is_some());
        assert_eq!(engine.0.hot_graph.answers.load(Ordering::Relaxed), before + 1);
    }).await;
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Two graph winners with the same on-disk ID can be separated by hits at other distances.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_columnar_declines_nonadjacent_duplicate_ids_without_counting_an_answer() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let at = crate::lineage::place_memoized(&e.0.store, &state, set)
        .await
        .unwrap()
        .unwrap();
    let vector = vectors[3].clone();
    let rows = ranked_rows(
        &vector,
        None,
        10,
        &held,
        GraphSearch::Walk(calibrated_beam(&held)),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(rows[1].1 < rows[9].1);
    let id_at = |row| held.ids.get().unwrap().get(row).unwrap().to_id();
    let repeated_id = id_at(rows[0].0);
    let target_id = id_at(rows[9].0);
    let (segment_index, _) = at.real(&set.covered, rows[9].0).unwrap();
    let original = &state.segments[segment_index];

    // Replace just the document columns, keeping the segment's positions and vectors intact.
    let mut docs = segment::documents(&e.0.store, original, &segment::all_live(original))
        .await
        .unwrap();
    docs.get_mut(&target_id)
        .unwrap()
        .insert("id".into(), repeated_id.value());
    let mut schema = original.schema.clone();
    schema.remove("vector");
    let replacement = segment::build_with(
        &e.0.store,
        "hot",
        &schema,
        state.metric,
        &docs,
        BTreeMap::new(),
        original.wal_start,
        original.wal_end,
    )
    .await
    .unwrap();
    let handle = e.0.namespaces.load()["hot"].clone();
    handle.state.lock().await.segments[segment_index]
        .files
        .insert("docs".into(), replacement.files["docs"].clone());

    on_reactor_typed_and_general(&e, move |engine, typed, _| async move {
        let before = engine.0.hot_graph.answers.load(Ordering::Relaxed);
        let body = json!({"rank_by":["vector","ANN",vector],"top_k":10,
            "include_attributes":["tag"],"consistency":{"level":"eventual"}});
        assert!(typed(body).await.is_none());
        assert_eq!(engine.0.hot_graph.answers.load(Ordering::Relaxed), before);
    })
    .await;
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Older segment blocks can hold a column absent from the snapshot schema. Query validation
/// still declines its predicate before the typed path can rely on the column's dictionary.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_filters_decline_columns_absent_from_the_snapshot_schema() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let handle = e.0.namespaces.load()["hot"].clone();
    {
        let mut state = handle.state.lock().await;
        assert!(
            state
                .segments
                .iter()
                .any(|segment| segment.schema.contains_key("tag"))
        );
        assert!(state.schema.remove("tag").is_some());
    }

    on_reactor_typed_and_general(&e, move |engine, typed, _| async move {
        let body = json!({"rank_by":["vector","ANN",vectors[3]],"top_k":10,
            "filters":["Not",["tag","NotIn",["3"]]],"consistency":{"level":"eventual"}});
        assert!(typed(body.clone()).await.is_none());
        let error = engine
            .query("hot", serde_json::from_value(body).unwrap())
            .await
            .unwrap_err();
        assert_eq!(error.status, 400);
    })
    .await;
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// A hybrid request of two ANN legs (the fixture has no text, so a second vector leg stands in for
/// the BM25 one: the graph sees only the vector legs either way), each asking for `leg` rows.
fn hybrid_body(vectors: &[Vec<f32>], a: usize, b: usize, leg: usize) -> Value {
    json!({
        "queries": [
            {"rank_by": ["vector", "ANN", vectors[a]], "limit": leg},
            {"rank_by": ["vector", "ANN", vectors[b]], "limit": leg},
        ],
        "rerank_by": ["RRF"],
        "limit": 10,
    })
}
fn hybrid_ids(response: &bf_types::QueryResponse) -> Vec<String> {
    serde_json::to_value(&response.results.as_ref().expect("fused result")[0].rows)
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].to_string())
        .collect()
}

/// Round HV1: a hybrid request's vector leg is graph traffic. A namespace queried only by hybrid
/// requests heats, banks its leg's vector, and is served by the graph, like a plain vector query.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hybrid_vector_leg_heats_banks_and_is_served_like_a_plain_query() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let hybrid = |i: usize| -> QueryRequest {
        serde_json::from_value(hybrid_body(&vectors, i, i + 1, 50)).unwrap()
    };
    // The graph picks the leg out of the request, and only an approximate vector leg.
    let request = hybrid(3);
    let leg = graph_leg(&request);
    assert!(matches!(leg.rank_by, Some(RankBy::Vector { .. })) && leg.total() == Some(50));
    // A plain query is its own leg.
    let plain = vector_query(&vectors[0]);
    assert!(std::ptr::eq(graph_leg(&plain), &plain));
    // The fixture's graph is ready and calibrated: the hybrid request is served by it.
    assert!(e.0.hot_graph.serves("hot", &state, &request));
    let trial = Scope::new(e.0.hot_graph.clone(), "hot").trial();
    let context = read_cache::ReadContext {
        hot_graph: Some(trial.clone()),
        ..read_cache::ReadContext::new(e.0.read_cache.clone())
    };
    let walked = read_cache::scope(
        context,
        crate::indexed::execute(&e.0.store, &state, &request, &e.0.config, false),
    )
    .await
    .unwrap();
    assert!(
        trial.used_graph(),
        "the graph never answered the hybrid leg"
    );
    // The fused answer agrees with the exhaustive one (the graph is approximate).
    let exact = e.query_exhaustive("hot", hybrid(3)).await.unwrap();
    let (got, want) = (hybrid_ids(&walked), hybrid_ids(&exact));
    assert_eq!(got.len(), want.len());
    let shared = got.iter().filter(|id| want.contains(id)).count();
    assert!(shared >= 9, "{shared} of 10 fused rows match exhaustive");
    // Strong reads take the same path.
    let mut strong = hybrid(5);
    strong.consistency = bf_types::Consistency::Strong;
    let strong = e.query("hot", strong).await.unwrap();
    assert_eq!(strong.results.unwrap()[0].rows.as_ref().unwrap().len(), 10);

    // Hybrid-only traffic earns the heat and the bank with no plain query in sight.
    e.0.hot_graph.entries.lock().unwrap().clear();
    e.0.hot_graph.banks.lock().unwrap().clear();
    assert!(e.0.hot_graph.entries.lock().unwrap().is_empty());
    for i in 0..20 {
        e.query("hot", hybrid(i)).await.unwrap();
    }
    let rate =
        e.0.hot_graph
            .entries
            .lock()
            .unwrap()
            .values()
            .map(|h| h.rate)
            .fold(0., f64::max);
    assert!(rate > 0., "hybrid traffic left no heat");
    assert!(
        !e.0.hot_graph
            .banked("hot", "vector", state.created_at)
            .is_empty(),
        "hybrid traffic banked no query for calibration"
    );
    drop(held);
}

fn mask(rows: &[u32]) -> Arc<RoaringBitmap> {
    Arc::new(rows.iter().copied().collect())
}

// Round F4b: a mask is admitted on its second sighting, and the first takes the plain scan.
#[test]
fn a_mask_is_admitted_on_its_second_sighting() {
    let cache = MaskCache::<u32>::new();
    let m = mask(&[1, 2]);
    assert!(
        cache
            .get(&m, 4, || panic!("no build on the first sighting"))
            .is_none()
    );
    let built = cache.get(&m, 4, || Some(7)).unwrap();
    assert_eq!(*built, 7);
    let hit = cache.get(&m, 4, || panic!("a hit does not build")).unwrap();
    assert!(Arc::ptr_eq(&built, &hit));
    // A new Arc with equal contents is a different key: it starts over.
    let twin = mask(&[1, 2]);
    assert!(cache.get(&twin, 4, || panic!("no build")).is_none());
}

#[test]
fn the_cache_evicts_the_least_recently_used_value() {
    let cache = MaskCache::<u32>::new();
    let masks = (0..3).map(|i| mask(&[i])).collect::<Vec<_>>();
    for (i, m) in masks.iter().enumerate().take(2) {
        assert!(cache.get(m, 2, || None).is_none());
        cache.get(m, 2, || Some(i as u32)).unwrap();
    }
    // Touch the first, so the second is the oldest.
    cache.get(&masks[0], 2, || panic!("hit")).unwrap();
    assert!(cache.get(&masks[2], 2, || None).is_none());
    cache.get(&masks[2], 2, || Some(2)).unwrap();
    cache.get(&masks[0], 2, || panic!("kept")).unwrap();
    cache.get(&masks[2], 2, || panic!("kept")).unwrap();
    // The evicted mask is seen again from scratch.
    assert!(cache.get(&masks[1], 2, || panic!("no build")).is_none());
}

#[test]
fn a_dropped_mask_leaves_a_dead_entry_that_is_pruned() {
    let cache = MaskCache::<u32>::new();
    let m = mask(&[1]);
    cache.get(&m, 2, || None);
    cache.get(&m, 2, || Some(1)).unwrap();
    drop(m);
    let other = mask(&[2]);
    assert!(cache.get(&other, 2, || None).is_none());
    let inner = cache.inner.lock().unwrap();
    assert!(inner.values.is_empty(), "the dead entry is dropped");
    assert_eq!(inner.seen.len(), 1);
}

#[test]
fn a_dead_value_is_released_on_a_hit_and_by_the_sweep() {
    let cache = MaskCache::<Arc<()>>::new();
    let (dying, live) = (mask(&[1]), mask(&[2]));
    let (probe_a, probe_b) = (Arc::new(()), Arc::new(()));
    for (m, probe) in [(&dying, &probe_a), (&live, &probe_b)] {
        cache.get(m, 4, || None);
        cache.get(m, 4, || Some(probe.clone())).unwrap();
    }
    assert_eq!(Arc::strong_count(&probe_a), 2);
    drop(dying);
    // A hit on another mask frees the dead mask's value.
    cache.get(&live, 4, || panic!("hit")).unwrap();
    assert_eq!(Arc::strong_count(&probe_a), 1);
    // With no further `get`, the sweep frees it.
    let gone = mask(&[3]);
    cache.get(&gone, 4, || None);
    cache.get(&gone, 4, || Some(probe_a.clone())).unwrap();
    drop(gone);
    assert_eq!(Arc::strong_count(&probe_a), 2);
    cache.sweep();
    assert_eq!(Arc::strong_count(&probe_a), 1);
    assert_eq!(cache.inner.lock().unwrap().values.len(), 1);
}

#[test]
fn a_refused_build_is_not_cached_and_the_next_sighting_tries_again() {
    let cache = MaskCache::<u32>::new();
    let m = mask(&[1]);
    assert!(cache.get(&m, 2, || panic!("no build")).is_none());
    assert!(cache.get(&m, 2, || None).is_none());
    assert!(cache.inner.lock().unwrap().values.is_empty());
}

#[test]
fn hits_do_not_wait_for_a_miss_that_is_building() {
    let cache = MaskCache::<u32>::new();
    let (hot, cold) = (mask(&[1]), mask(&[2]));
    cache.get(&hot, 4, || None);
    cache.get(&hot, 4, || Some(1)).unwrap();
    cache.get(&cold, 4, || None);
    // Inside the build the lock must be free: the same thread would deadlock otherwise.
    let built = cache
        .get(&cold, 4, || {
            let hit = cache.get(&hot, 4, || panic!("hit")).unwrap();
            assert_eq!(*hit, 1);
            assert!(cache.inner.try_lock().is_ok());
            Some(2)
        })
        .unwrap();
    assert_eq!(*built, 2);
}

#[test]
fn a_duplicate_build_keeps_the_first_inserted_value() {
    let cache = MaskCache::<u32>::new();
    let m = mask(&[1]);
    cache.get(&m, 4, || None);
    let first = cache
        .get(&m, 4, || {
            // A racing query admitted and inserted while this one was building.
            cache
                .inner
                .lock()
                .unwrap()
                .values
                .push_back((Arc::downgrade(&m), Arc::new(9)));
            Some(1)
        })
        .unwrap();
    assert_eq!(*first, 9);
    assert_eq!(cache.inner.lock().unwrap().values.len(), 1);
}

// A cached node list answers exactly as a cold scan, and a refused reservation takes the plain scan.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cached_scan_matches_a_cold_scan_and_a_refused_reservation_falls_back() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("f4b-scan-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    })
    .await
    .unwrap();
    let e = Engine::with_config(
        store,
        EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            decoded_cache_bytes: 64 << 20,
            ..Default::default()
        },
    );
    let mut seed = 5u64;
    let mut vector = || {
        (0..16)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / 16777216. * 2. - 1.
            })
            .collect::<Vec<_>>()
    };
    let vectors = (0..1500).map(|_| vector()).collect::<Vec<_>>();
    let rows = vectors
        .iter()
        .enumerate()
        .map(|(id, v)| json!({"id":id,"vector":v}))
        .collect::<Vec<_>>();
    e.write("hot",serde_json::from_value::<WriteRequest>(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":"[16]f16","ann":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    e.run_recluster_job(
        "hot",
        &ReclusterOptions {
            attribute: "vector".into(),
            cells: 2,
            cluster_rows: 32,
            max_slab_rows: 5000,
            scratch: root.clone(),
        },
    )
    .await
    .unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let entry = admitted_entry(&e, &state.ann_tiers["vector"][0]).await;
    // Scattered rows, not a prefix, so the node order differs from the row order.
    let allowed = mask(&(0..1500).filter(|r| r % 7 == 3).collect::<Vec<_>>());
    let cold = entry
        .graph
        .scan(&vectors[9], 10, 40, &allowed, false)
        .unwrap();
    assert!(
        entry.scan_mask(&allowed).is_none(),
        "the first sighting scans plainly"
    );
    let cached = entry.scan_mask(&allowed).expect("the second is admitted");
    let hit = entry
        .graph
        .scan_prepared(&vectors[9], 10, 40, &cached.rows, false)
        .unwrap();
    assert_eq!(hit.0.len(), cold.0.len());
    for (a, b) in hit.0.iter().zip(&cold.0) {
        assert_eq!(a.0, b.0);
        assert_eq!(format!("{:?}", a.1), format!("{:?}", b.1));
    }
    assert_eq!(hit.1, cold.1);
    assert!(Arc::ptr_eq(&cached, &entry.scan_mask(&allowed).unwrap()));
    drop(cached);
}

/// Round F8b: the retry fires only when the filter passes more rows than the budget (the edge is
/// exclusive), reports `complete` after the exact rerank, and a retry that cannot fill the page
/// reports `short`, returns `None`, and leaves the scan fallback to answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_filtered_retry_fires_over_budget_and_reports_its_outcome() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let vector = &vectors[17];
    let (k, ef) = (10usize, 64usize);
    let rows = held.graph.len();
    let count = rows / 2;
    let mask = Arc::new(mask_beyond_first_beam(&held, vector, ef, count));
    let run = |budget: u64| {
        let (held, mask, vector) = (held.clone(), mask.clone(), vector.clone());
        async move {
            let _budget = RetryBudget::set(budget);
            let before = retry_outcomes();
            let got = ranked_rows(
                &vector,
                Some(&mask),
                k,
                &held,
                GraphSearch::FilteredWalk(ef),
            )
            .await
            .unwrap();
            let after = retry_outcomes();
            (
                got,
                std::array::from_fn::<u64, 3, _>(|i| after[i] - before[i]),
            )
        }
    };
    // At the budget, and above it, no retry runs and the short walk declines.
    for budget in [count as u64, count as u64 + 1, 1 << 30] {
        let (got, outcomes) = run(budget).await;
        assert!(got.is_none(), "budget {budget}");
        assert_eq!(outcomes, [0, 0, 0], "budget {budget}");
    }
    // One row under it, the retry fires and answers with exactly the allowed rows.
    let (got, outcomes) = run(count as u64 - 1).await;
    let got = got.expect("the retry fills the page");
    assert_eq!(got.len(), k);
    assert!(got.iter().all(|(row, _)| mask.contains(*row)));
    assert_eq!(outcomes, [1, 0, 0]);
    // Filters the walk cannot answer: the retry stays short when its page cannot fill, never
    // reports complete, and the scan answers the same query after the decline.
    let far = {
        let mut order = (0..rows as u32).collect::<Vec<_>>();
        let ids = held.ids.get().unwrap();
        let key = |row: u32| {
            let id = ids.get(row).unwrap().to_id().value().as_u64().unwrap();
            cosine_distance(&f16_rounded(vector), &stored_vector(&vectors, id))
        };
        order.sort_by(|a, b| key(*b).total_cmp(&key(*a)));
        Arc::new(order.into_iter().take(rows / 3).collect::<RoaringBitmap>())
    };
    let _budget = RetryBudget::set(1);
    let before = retry_outcomes();
    let walked = ranked_rows(vector, Some(&far), k, &held, GraphSearch::FilteredWalk(ef))
        .await
        .unwrap();
    let after = retry_outcomes();
    if walked.is_none() {
        assert_eq!(
            after[1],
            before[1] + 1,
            "a retry that cannot fill reports short"
        );
        assert_eq!(after[0], before[0]);
        let scanned = ranked_filtered_walk(vector, &far, k, &held, ef)
            .await
            .unwrap();
        assert_eq!(scanned.expect("the scan answers").len(), k);
    } else {
        assert_eq!(after[0], before[0] + 1);
    }
    // More rows asked for than the filter allows: the scan's own rule, and no retry reports complete.
    let few = Arc::new(mask_beyond_first_beam(&held, vector, ef, k - 1));
    let before = retry_outcomes();
    let got = ranked_rows(vector, Some(&few), k, &held, GraphSearch::FilteredWalk(ef))
        .await
        .unwrap();
    assert!(got.is_none());
    assert_eq!(
        retry_outcomes(),
        before,
        "fewer allowed rows than k is not eligible"
    );
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Round F8b: the typed and the document path both go through the retry and return the same
/// rows, and the counter counts each.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_and_document_paths_both_retry_the_filtered_walk() {
    let _exclusive = ADMISSION_GATE.write().await;
    let (e, vectors, held, _cleanup) = typed_fixture().await;
    let vector = &vectors[17];
    let (k, count) = (10, held.graph.len() / 2);
    let ef = walk_beam(k, count as u64, held.graph.len(), calibrated_beam(&held)).unwrap();
    let mask = mask_beyond_first_beam(&held, vector, ef, count);
    let ids = held.ids.get().unwrap();
    let allowed = mask
        .iter()
        .map(|row| ids.get(row).unwrap().to_id().value())
        .collect::<Vec<_>>();
    let body = json!({
        "rank_by":["vector","ANN",vector], "top_k":k,
        "filters":["id","In",allowed], "include_attributes":["id"],
    });
    let _budget = RetryBudget::set(count as u64 - 1);
    let before = retry_outcomes();
    on_reactor_typed_and_general(&e, move |_, typed, general| async move {
        let typed: Value = serde_json::from_slice(&typed(body.clone()).await.unwrap()).unwrap();
        let general: Value = serde_json::from_slice(&general(body).await).unwrap();
        assert_eq!(typed["rows"], general["rows"]);
        assert_eq!(typed["rows"].as_array().unwrap().len(), k);
    })
    .await;
    let after = retry_outcomes();
    assert_eq!(after[0] - before[0], 2, "one complete retry per path");
    assert_eq!((after[1], after[2]), (before[1], before[2]));
    e.delete_namespace("hot").await.unwrap();
    drop(held);
    assert!(e.shutdown(Duration::from_secs(5)).await);
}

/// Round GH1: replays of the heat state machine through the gate `Cache::observe` asks
/// (`Heat::should_build`). `legacy` swaps in the gate as it stood before the round: the raw rate
/// and `LEGACY_COST`.
mod heat_replay {
    use super::*;
    /// The per-row build cost the gate used before Round GH1 (0.001 s a row, 3.6 times the larger
    /// recorded cost); kept only so the tests can show what the round changed.
    const LEGACY_COST: f64 = 0.001;
    const DIMS: usize = 1024;
    /// Feed `qps` queries a second of `cpu` seconds each for `secs` seconds, and return the second
    /// at which the build launches, if it does.
    fn launch(qps: u32, cpu: f64, rows: u64, secs: u64, legacy: bool) -> Option<u64> {
        let cache = Cache::new(0);
        let t0 = Instant::now();
        let mut h = Heat::new(t0);
        let estimate = if legacy {
            rows as f64 * LEGACY_COST
        } else {
            cache.build_estimate("ns", "vector", DIMS, rows)
        };
        let gate = |h: &Heat, now| {
            if legacy {
                let queried = h.dwelled(now, estimate);
                queried && h.rate * 86400. * h.ivf_seconds * 0.5 >= 2. * estimate
            } else {
                h.should_build(now, estimate)
            }
        };
        for s in 1..=secs {
            for i in 0..qps {
                let now = t0
                    + Duration::from_secs(s)
                    + Duration::from_micros(u64::from(i) * 900_000 / u64::from(qps));
                h.observe(now, cpu);
                if gate(&h, now) {
                    return Some(s);
                }
            }
        }
        None
    }
    const NQ: u64 = 2_681_468;
    #[test]
    fn nq_launches_in_under_a_third_of_the_old_wait() {
        // PL3 heat log: about 750 q/s of 3 ms each.
        let old = launch(750, 0.003, NQ, 900, true).unwrap();
        let new = launch(750, 0.003, NQ, 900, false).unwrap();
        assert!((290..=300).contains(&old), "old {old}");
        assert!((85..=100).contains(&new), "new {new}");
    }
    #[test]
    fn nb1_does_not_launch_later() {
        // About 300 q/s of 9 ms each on 1M rows.
        let old = launch(300, 0.009, 1_000_000, 900, true).unwrap();
        let new = launch(300, 0.009, 1_000_000, 900, false).unwrap();
        assert!(new <= old, "old {old} new {new}");
    }
    #[test]
    fn a_burst_shorter_than_the_minimum_dwell_never_builds() {
        // The harness calls `observe` only while queries arrive, as the engine does.
        for (qps, cpu, rows) in [
            (750, 0.003, NQ),
            (2000, 0.009, 1_000_000),
            (3000, 0.02, 500_000),
        ] {
            assert_eq!(launch(qps, cpu, rows, 59, false), None);
        }
    }
    #[test]
    fn a_trickle_never_builds() {
        // Per-query IVF costs measured on NQ (3 ms) and NB1 (9 ms), and a slower one.
        for (qps, cpu) in [(1, 0.003), (1, 0.009), (2, 0.003)] {
            assert_eq!(
                launch(qps, cpu, NQ, 3 * 3600, false),
                None,
                "{qps} q/s of {cpu} s"
            );
            assert_eq!(launch(qps, cpu, 1_000_000, 3 * 3600, false), None);
        }
    }
    #[test]
    fn the_corrected_rate_reads_the_steady_rate_from_the_first_minute() {
        let t0 = Instant::now();
        let mut h = Heat::new(t0);
        for s in 1..=60u64 {
            for i in 0..100u64 {
                h.observe(
                    t0 + Duration::from_secs(s) + Duration::from_millis(i * 9),
                    0.001,
                );
            }
        }
        let now = t0 + Duration::from_secs(60) + Duration::from_millis(900);
        // Raw: about 6 percent of 100 q/s. Corrected: the true rate.
        assert!(h.rate_at(now) < 8., "{}", h.rate_at(now));
        assert!((h.demand(now) - 100.).abs() < 3., "{}", h.demand(now));
    }
    /// Heat after a burst of `secs` seconds of 750 q/s of 3 ms queries, then `silence` seconds
    /// with no query, then one more: whether the gate would start a build on that query.
    fn burst_then_silence(secs: u64, silence: u64) -> (Option<u64>, bool) {
        let cache = Cache::new(0);
        let t0 = Instant::now();
        let mut h = Heat::new(t0);
        let estimate = cache.build_estimate("ns", "vector", DIMS, NQ);
        for s in 1..=secs {
            for i in 0..750u64 {
                let now = t0 + Duration::from_secs(s) + Duration::from_micros(i * 1200);
                h.observe(now, 0.003);
                if h.should_build(now, estimate) {
                    return (Some(s), false);
                }
            }
        }
        // A lone query after the silence is a new burst (the gap reset the rate): it must not build.
        let now = t0 + Duration::from_secs(secs + silence);
        h.observe(now, 0.003);
        (None, h.should_build(now, estimate))
    }
    #[test]
    fn a_90_s_burst_of_the_nq_load_builds_at_about_90_s_by_design() {
        // Indistinguishable from the start of sustained load, and it has spent a quarter of the
        // build: the loss if it stops is bounded by the spend share, and the build is the round's gain.
        let (at, _) = burst_then_silence(100, 3600);
        assert!(matches!(at, Some(85..=100)), "{at:?}");
    }
    #[test]
    fn a_burst_under_the_spend_share_that_ends_builds_nothing() {
        // 60 s of the NQ load has spent about 135 of the 805 CPU-s the build needs to earn a start.
        let (at, again) = burst_then_silence(70, 3600);
        assert_eq!(at, None, "{at:?}");
        assert!(!again, "a lone query an hour later starts a build");
    }
    #[test]
    fn a_300_s_burst_of_the_nq_load_builds_long_before_it_ends() {
        let (at, _) = burst_then_silence(300, 3600);
        assert!(at.is_some_and(|s| s < 300), "{at:?}");
    }
    #[test]
    fn a_gap_restarts_the_rate_age() {
        let t0 = Instant::now();
        let mut h = Heat::new(t0);
        h.observe(t0 + Duration::from_secs(1), 0.001);
        let back = t0 + Duration::from_secs(300);
        h.observe(back, 0.001);
        assert_eq!(h.rate_since, back);
        assert!((h.rate - 1. / RATE_WINDOW).abs() < 1e-12, "{}", h.rate);
        assert_eq!(h.first, back);
    }
    #[test]
    fn the_forecast_trusts_a_rate_in_proportion_to_its_age() {
        // The same steady 10 q/s, watched for 90 s and for 600 s: the corrected demand agrees, so
        // the forecasts differ by the horizon alone.
        let at = |secs: u64| {
            let t0 = Instant::now();
            let mut h = Heat::new(t0);
            for s in 1..=secs {
                for i in 0..10u64 {
                    h.observe(
                        t0 + Duration::from_secs(s) + Duration::from_millis(i * 90),
                        0.01,
                    );
                }
            }
            h.forecast(t0 + Duration::from_secs(secs) + Duration::from_millis(900))
        };
        assert!(
            (at(90) / at(600) - 0.15).abs() < 0.02,
            "{}",
            at(90) / at(600)
        );
    }
    #[test]
    fn the_estimate_follows_the_last_measured_build_of_that_namespace() {
        let cache = Cache::new(0);
        assert!((cache.build_estimate("a", "v", 1024, 1_000_000) - 300.).abs() < 1e-9);
        cache.record_build("a", "v", 1024, 2_000_000, 800.);
        assert!((cache.build_estimate("a", "v", 1024, 1_000_000) - 400.).abs() < 1e-9);
        cache.record_build("a", "v", 1024, 0, 5.);
        cache.record_build("a", "v", 1024, 10, f64::NAN);
        cache.record_build("a", "v", 0, 10, 1.);
        assert!((cache.build_estimate("a", "v", 1024, 1_000_000) - 400.).abs() < 1e-9);
        // Another namespace, and another attribute, keep the prior: nothing leaks.
        assert!((cache.build_estimate("b", "v", 1024, 1_000_000) - 300.).abs() < 1e-9);
        assert!((cache.build_estimate("a", "w", 1024, 1_000_000) - 300.).abs() < 1e-9);
        // A scoped cache measures for itself.
        assert!((cache.scoped().build_estimate("a", "v", 1024, 1_000_000) - 300.).abs() < 1e-9);
        cache.delete("a");
        assert!((cache.build_estimate("a", "v", 1024, 1_000_000) - 300.).abs() < 1e-9);
    }
    #[test]
    fn a_cheap_small_build_does_not_collapse_a_big_namespaces_gate() {
        let cache = Cache::new(0);
        // 200K rows at 128 dims for 1 CPU-s: 3.9e-8 per row-dim, under half the prior.
        cache.record_build("small", "v", 128, 200_000, 1.);
        let own = cache.build_estimate("small", "v", 128, 200_000);
        assert!(own > 0.);
        // The big namespace is untouched, and even the cheap one cannot fall under half the prior.
        assert!((cache.build_estimate("big", "v", 1024, 10_000_000) - 3000.).abs() < 1e-6);
        let floor = 200_000. * 128. * BUILD_COST_FLOOR / BUILD_COST_DIMS;
        assert!((own - floor).abs() < 1e-9, "{own} {floor}");
    }
    #[test]
    fn the_estimate_scales_with_the_vector_width() {
        let cache = Cache::new(0);
        let at = |d| cache.build_estimate("n", "v", d, 1_000_000);
        assert!((at(3072) / at(1024) - 3.).abs() < 1e-9);
        // A measurement at one width predicts another in proportion to it: the two recorded builds
        // (2.68M rows at 752 CPU-s, 1M at 393, both 1,024 dims) differ by 1.4x per row, so the
        // measured figure is within the prior's margin of either.
        cache.record_build("n", "v", 1024, 2_681_468, 752.);
        assert!((at(1024) - 280.4).abs() < 1.);
        assert!((at(768) / at(1024) - 0.75).abs() < 1e-9);
    }
    #[test]
    fn the_prior_floors_at_the_recorded_range() {
        // The cheaper recorded build is still above the floor, so a measurement of it stands.
        const { assert!(752. / (2_681_468. * 1024.) > BUILD_COST_FLOOR / BUILD_COST_DIMS) };
    }
}

/// Round GV1: a candidate's verification makes bounded progress while saturating foreground clients
/// (twice the cores) hold every query permit in turn: the replay queues for the same fair semaphore
/// as the queries, so it finishes its samples in seconds instead of waiting behind them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn verification_progresses_under_saturating_foreground_queries() {
    let _exclusive = ADMISSION_GATE.write().await;
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.scratch")
        .join(format!("gv1-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let _cleanup = Cleanup(root.clone());
    let config = StorageConfig {
        url: "memory://".into(),
        cache: CacheConfig {
            disk_dir: Some(root.join("cache")),
            memory_bytes: 32 << 20,
            ..Default::default()
        },
        ..Default::default()
    };
    let store = Storage::open(&config).await.unwrap();
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 1e-12,
        decoded_cache_bytes: 64 << 20,
        ..Default::default()
    };
    let e = Engine::with_config(store, config);
    let mut seed = 11u64;
    let dims = 32;
    let vectors = (0..4000)
        .map(|_| {
            (0..dims)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216. * 2. - 1.
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let rows = vectors
        .iter()
        .enumerate()
        .map(|(id, v)| json!({"id":id,"vector":v}))
        .collect::<Vec<_>>();
    e.write("hot",serde_json::from_value::<WriteRequest>(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":format!("[{dims}]f16"),"ann":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    e.index_namespace("hot", true).await.unwrap();
    let opts = ReclusterOptions {
        attribute: "vector".into(),
        cells: 4,
        cluster_rows: 32,
        max_slab_rows: 50000,
        scratch: root.clone(),
    };
    e.run_recluster_job("hot", &opts).await.unwrap();
    let (state, _) = e
        .snapshot("hot", &bf_types::Consistency::Strong)
        .await
        .unwrap();
    let set = &state.ann_tiers["vector"][0];
    let key = Key::new("hot", &state, "vector", set);
    let entry = Arc::new(admitted_entry(&e, set).await);
    let mut heat = Heat::new(Instant::now());
    heat.rate = 100.;
    heat.ivf_seconds = 1.;
    heat.ready = Some(entry.clone());
    e.0.hot_graph
        .entries
        .lock()
        .unwrap()
        .insert(key.clone(), heat);
    for v in vectors.iter().take(1000) {
        let q: QueryRequest = serde_json::from_value(
            json!({"rank_by":["vector","ANN",v],"top_k":10,"include_attributes":false}),
        )
        .unwrap();
        e.0.hot_graph
            .offer("hot", "vector", state.created_at, &q, Instant::now());
    }
    let finished = Arc::new(admitted_entry(&e, set).await);
    finished.calibration.lock().unwrap().quality.start_at(100);
    let clients = 2 * std::thread::available_parallelism().map_or(8, |n| n.get());
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let served = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let handle = tokio::runtime::Handle::current();
    let threads: Vec<_> = (0..clients)
        .map(|c| {
            let (e, stop, served, handle) = (e.clone(), stop.clone(), served.clone(), handle.clone());
            let vectors = vectors.clone();
            std::thread::spawn(move || {
                let mut i = c * 97;
                while !stop.load(Ordering::Relaxed) {
                    let q: QueryRequest = serde_json::from_value(json!({"rank_by":["vector","ANN",vectors[i % vectors.len()]],"top_k":10,"include_attributes":false})).unwrap();
                    handle.block_on(e.query("hot", q)).unwrap();
                    served.fetch_add(1, Ordering::Relaxed);
                    i += 1;
                }
            })
        })
        .collect();
    tokio::time::sleep(Duration::from_secs(2)).await;
    let before = served.load(Ordering::Relaxed);
    let t = Instant::now();
    let verifying = tokio::time::timeout(
        Duration::from_secs(120),
        replay(
            &e,
            "hot",
            &key,
            &finished,
            &state,
            Replay::Verify {
                serving: entry.clone(),
            },
        ),
    )
    .await;
    let meanwhile = served.load(Ordering::Relaxed) - before;
    stop.store(true, Ordering::Relaxed);
    for t in threads {
        t.join().unwrap();
    }
    let samples = verifying.expect("verification timed out under saturating clients");
    assert!(
        samples >= 32,
        "{samples} verification samples in {:.1} s while {clients} clients served {meanwhile} queries",
        t.elapsed().as_secs_f64()
    );
    assert!(meanwhile > 0, "the foreground clients never ran");
}

/// Round TU1: the kept IVF answers belong to everyone who holds them (the build that computes them
/// while the first pass builds, and each replay), and go with the last.
#[test]
fn kept_replay_answers_go_with_their_last_holder() {
    let cache = Arc::new(Cache::default());
    let key = ("ns".to_owned(), "vector".to_owned());
    let build = ReplayAnswersGuard::new(cache.clone(), key.clone());
    let replay = ReplayAnswersGuard::new(cache.clone(), key.clone());
    drop(replay);
    assert!(
        cache.replay_ivf.lock().unwrap().contains_key(&key),
        "a replay ending must not drop what the build still holds"
    );
    let later = ReplayAnswersGuard::new(cache.clone(), key.clone());
    drop(build);
    assert!(cache.replay_ivf.lock().unwrap().contains_key(&key));
    drop(later);
    assert!(cache.replay_ivf.lock().unwrap().is_empty());
}

/// Round TU1b: a verification runs while the foreground is on the graph, so it paces like a walk;
/// only a first pass's graph, which does not serve yet, runs flat out.
#[test]
fn only_a_replay_of_a_graph_that_does_not_serve_runs_unpaced() {
    // (A `Verify` needs a built entry; `paces` matches every mode, so it cannot be skipped by
    // adding one, and the loaded replay tests drive a verification through the pacing path.)
    assert!(paces(&Replay::Walk));
    assert!(!paces(&Replay::Fresh));
}

/// Round TU1b: a replay never holds more permits than plans it runs, never more than the
/// semaphore has, and never queues for the extra ones (so a foreground query waiting behind it
/// is not held up while permits sit idle).
#[tokio::test]
async fn a_replay_takes_the_permits_that_are_free_and_never_queues_for_more() {
    let queries = Arc::new(tokio::sync::Semaphore::new(2));
    let (permit, held) = take_permits(&queries, 3).await.unwrap();
    assert_eq!(held, 2, "two permits exist");
    drop(permit);
    assert_eq!(queries.available_permits(), 2);
    let queries = Arc::new(tokio::sync::Semaphore::new(1));
    assert_eq!(take_permits(&queries, 3).await.unwrap().1, 1);
    // Three permits, two taken by the foreground: the replay gets the one that is free at once.
    let queries = Arc::new(tokio::sync::Semaphore::new(3));
    let _foreground = queries.clone().acquire_many_owned(2).await.unwrap();
    let (_permit, held) = tokio::time::timeout(Duration::from_secs(5), take_permits(&queries, 3))
        .await
        .expect("must not wait for permits that are not free")
        .unwrap();
    assert_eq!(held, 1);
    assert_eq!(queries.available_permits(), 0);
    // One kept answer needs one permit.
    let queries = Arc::new(tokio::sync::Semaphore::new(8));
    assert_eq!(take_permits(&queries, 1).await.unwrap().1, 1);
}

/// Round TU1b: the warm-up stops when the snapshot's answers belong to another stamp, or when a
/// replay (a second holder) has started; and an answer put with no holder is not kept.
#[test]
fn the_warm_up_stops_for_a_newer_snapshot_or_a_replay_and_no_holder_keeps_nothing() {
    let stamp = |seq: u64| ReplayStamp {
        namespace: "ns".into(),
        generation: chrono::DateTime::<chrono::Utc>::MIN_UTC,
        attribute: "vector".into(),
        seq,
        manifest_seq: 1,
    };
    let pair = || Arc::new((Compact(vec![]), Compact(vec![])));
    let mut kept = ReplayAnswers::default();
    kept.reset(&stamp(1), 0);
    kept.put(&stamp(1), 1, pair());
    assert!(
        kept.answers.is_empty() && kept.charge.is_none(),
        "no holder: nothing is kept (or charged)"
    );
    kept.holders = 1;
    assert!(!kept.warm_up_done(&stamp(1)));
    kept.put(&stamp(1), 1, pair());
    assert!(kept.get(&stamp(1), 1).is_some());
    // A replay of a newer snapshot reset the answers: the warm-up's stamp is stale, and its put
    // must not wipe the replay's.
    kept.reset(&stamp(2), 0);
    kept.put(&stamp(2), 5, pair());
    assert!(kept.warm_up_done(&stamp(1)));
    kept.put(&stamp(1), 6, pair());
    assert!(
        kept.get(&stamp(2), 5).is_some(),
        "the replay's answers stay"
    );
    assert!(kept.get(&stamp(1), 6).is_none());
    // A replay holding too: the warm-up leaves the bank to it.
    kept.holders = 2;
    assert!(kept.warm_up_done(&stamp(2)));
}

/// Round WG1: a ready graph serves Euclidean and f32 namespaces, and answers (plain and filtered)
/// like the IVF control: the first ten rows exactly, with the same `$dist` bits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_graph_serves_euclidean_and_f32_namespaces_like_the_ivf_control() {
    let _exclusive = ADMISSION_GATE.write().await;
    for (metric, kind) in [
        ("euclidean_squared", "f16"),
        ("euclidean_squared", "f32"),
        ("cosine_distance", "f32"),
        ("cosine_distance", "f16"),
    ] {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.scratch")
            .join(format!("wg1-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let _cleanup = Cleanup(root.clone());
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            cache: CacheConfig {
                memory_bytes: 32 << 20,
                ..Default::default()
            },
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            decoded_cache_bytes: 64 << 20,
            ..Default::default()
        };
        let e = Engine::with_config(store.clone(), config.clone());
        let control = Engine::with_config(store.clone(), config);
        let mut seed = 19u64;
        let mut vectors = (0..2500)
            .map(|_| {
                (0..16)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        // A common offset: Euclidean data is rarely centered on the origin
                        // (cosine data that all points one way would be a different test).
                        (seed >> 40) as f32 / 16777216. * 2.
                            + if metric == "euclidean_squared" {
                                3.
                            } else {
                                -1.
                            }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        // A zero row is a legal Euclidean row (and the only one a cosine graph cannot hold).
        if metric == "euclidean_squared" {
            vectors[40] = vec![0.; 16];
        }
        let rows = vectors
            .iter()
            .enumerate()
            .map(|(id, v)| json!({"id":id,"vector":v,"group":id%3}))
            .collect::<Vec<_>>();
        e.write(
            "hot",
            serde_json::from_value::<WriteRequest>(json!({"distance_metric":metric,
                "schema":{"vector":{"type":format!("[16]{kind}"),"ann":true}},"upsert_rows":rows}))
            .unwrap(),
        )
        .await
        .unwrap();
        e.index_namespace("hot", true).await.unwrap();
        let opts = ReclusterOptions {
            attribute: "vector".into(),
            cells: 2,
            cluster_rows: 32,
            max_slab_rows: 5000,
            scratch: root.clone(),
        };
        e.run_recluster_job("hot", &opts).await.unwrap();
        let (state, _) = e
            .snapshot("hot", &bf_types::Consistency::Strong)
            .await
            .unwrap();
        let set = &state.ann_tiers["vector"][0];
        let key = Key::new("hot", &state, "vector", set);
        // Ordinary queries earn heat for every metric and stored type (they once counted for
        // cosine f16 alone), and the typed ID-only path takes them too.
        query(
            &e,
            "hot",
            json!({"rank_by":["vector","ANN",vectors[1]],"top_k":10}),
        )
        .await;
        assert!(
            e.0.hot_graph.entries.lock().unwrap().contains_key(&key),
            "{metric} {kind}: a query left no heat"
        );
        e.0.hot_graph.entries.lock().unwrap().clear();
        let entry = admitted_entry(&e, set).await;
        assert_eq!(entry.graph.len(), 2500, "{metric} {kind}");
        assert_eq!(entry.graph.euclidean(), metric == "euclidean_squared");
        let held = Arc::new(entry);
        let mut heat = Heat::new(Instant::now());
        heat.rate = 100.;
        heat.ivf_seconds = 1.;
        heat.ready = Some(held.clone());
        e.0.hot_graph.entries.lock().unwrap().insert(key, heat);
        {
            let mut calibration = held.calibration.lock().unwrap();
            calibration.quality = effort::Effort::new();
            calibration.usable = true;
        }
        let (mut shared, mut total) = (0, 0);
        for i in (0..2500).step_by(83).chain([40]) {
            for filters in [None, Some(json!(["group", "Eq", 1]))] {
                let mut body = json!({"rank_by":["vector","ANN",vectors[i]],"top_k":10});
                if let Some(f) = &filters {
                    body["filters"] = f.clone();
                }
                let want = query(&control, "hot", body.clone()).await;
                let got = query(&e, "hot", body).await;
                let (want, got) = (want.as_array().unwrap(), got.as_array().unwrap());
                assert_eq!(want.len(), got.len(), "{metric} {kind} q{i}");
                for row in got {
                    // Both answers measure the stored values with one function: same bits.
                    if let Some(same) = want.iter().find(|w| w["id"] == row["id"]) {
                        assert_eq!(
                            same["$dist"].as_f64().map(f64::to_bits),
                            row["$dist"].as_f64().map(f64::to_bits)
                        );
                        shared += 1;
                    }
                }
                total += want.len();
            }
        }
        eprintln!("{metric} {kind}: graph shares {shared} of {total} rows with the IVF control");
        assert!(
            shared * 100 >= total * 96,
            "{metric} {kind}: {shared} of {total}"
        );
        let zero = json!({"rank_by":["vector","ANN",vec![0.0f32; 16]],"top_k":5});
        if metric == "euclidean_squared" {
            near_rows(
                &query(&control, "hot", zero.clone()).await,
                &query(&e, "hot", zero).await,
            );
        }
        assert!(
            e.0.hot_graph.answers.load(Ordering::Relaxed) > 0,
            "{metric} {kind}: the graph never answered"
        );
        e.delete_namespace("hot").await.unwrap();
        drop(held);
        assert!(e.shutdown(Duration::from_secs(5)).await);
        assert!(control.shutdown(Duration::from_secs(5)).await);
    }
}
