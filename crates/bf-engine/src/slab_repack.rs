//! Slab repack (round RV1): a tier whose rows are partly deleted or overwritten rewrites its
//! slabs without the dead rows, keeping every leaf center, one-bit code, and live exact vector
//! exactly as they are.
//!
//! A recluster tier keeps a dead row's code and full-precision vector until the next rebuild,
//! and masks the row at query time. The rebuild only starts once a fifth of a tier is masked
//! (`MASKED_SHARE`), so below that the bytes of dead rows (mostly 2 KB vectors at 1,024 dimensions
//! in f16) stay forever. This job is the one way those bytes are reclaimed below the rebuild's
//! threshold: for each slab that holds dead rows it writes a new slab object with the same
//! leaves and the live rows only (`bf_vector::Fragment::repack_ann`), then a new directory over
//! the slabs, and the indexer swaps the tier in place in its next fenced publication.
//!
//! * **No format change.** A repacked slab is an ordinary current-format ANN object (same
//!   magic, version, and layout), so every reader, including older binaries, reads it unchanged.
//! * **Same geometry.** Centers, codes, and the section centroid are copied, and each leaf's
//!   rows keep their order: a query over the repacked tier returns the same ordered rows and
//!   distances as the old tier under the same mask.
//! * **Snapshot readers.** The old slabs, directories, and row maps are retired in the
//!   publication that installs the new tier, so a reader pinned to an older manifest (or a
//!   branch) keeps reading them until garbage collection, after the usual retention.
//! * **Crash safety.** The job's build record protects its uploads from GC while it runs. A
//!   crash before the publication leaves only unreferenced objects for GC.
//! * **Cover generations.** The new tier records each still-present covered segment's live
//!   generation as of its snapshot, so (with no later deletes) the tier needs no mask at all.
//!   That is why every slab with a dead row is rewritten, never a subset.
use crate::{
    Engine,
    auto_recluster::{self, INSTALL_TIMEOUT, Kind, REPACK_SHARE},
    lineage::{self, Place},
    recluster, segment, slab_rows,
};
use bf_types::ApiError;
use bf_vector::RoaringBitmap;
use bf_wal::{Manifest, Segment, SlabSet};
use futures::{StreamExt, TryStreamExt};
use std::sync::Arc;

/// What a repack did.
#[derive(Clone, Debug, Default)]
pub struct RepackReport {
    /// Slabs in the tier.
    pub slabs: usize,
    /// Slabs rewritten (the others had no dead row).
    pub rewritten: usize,
    /// Slabs left out of the new tier because none of their rows are live.
    pub emptied: usize,
    /// Rows the tier held, and rows it holds now.
    pub rows_before: u64,
    /// See `rows_before`.
    pub rows_after: u64,
    /// Bytes of the old slab objects read.
    pub bytes_read: u64,
    /// Bytes of the new slab objects written.
    pub bytes_written: u64,
    /// Wall time of the whole job, from snapshot to installed tier.
    pub seconds: f64,
}

/// What a tier holds, against its live mask.
struct Plan {
    at: lineage::Placement,
    mask: Arc<RoaringBitmap>,
    /// `(rows, live rows)` of each slab.
    slabs: Vec<(u64, u64)>,
}
impl Plan {
    fn rows(&self) -> u64 {
        self.slabs.iter().map(|s| s.0).sum()
    }
    fn dead(&self) -> u64 {
        self.slabs.iter().map(|s| s.0 - s.1).sum()
    }
}

/// The tier's dead rows, or `None` when it can't be repacked or has none.
async fn plan(
    store: &bf_storage::Storage,
    manifest: &Manifest,
    attr: &str,
    set: &SlabSet,
) -> Result<Option<Plan>, ApiError> {
    if set.format != bf_wal::TIER_FORMAT_VERSION
        || set.slabs.is_empty()
        || set
            .slabs
            .iter()
            .any(|s| !s.files.contains_key(&format!("annv2:{attr}")))
    {
        return Ok(None);
    }
    let Some(at) = lineage::place(store, &manifest.segments, &manifest.lineage, set).await? else {
        return Ok(None);
    };
    let Some(mask) = crate::ann::tier_mask_over(store, &manifest.segments, set, &at).await? else {
        return Ok(None);
    };
    let maps = futures::future::try_join_all(
        set.slabs
            .iter()
            .map(|slab| slab_rows::load(store, slab, attr)),
    )
    .await?;
    let mut slabs = Vec::with_capacity(set.slabs.len());
    for map in maps {
        let ids = map
            .as_ref()
            .and_then(|m| m.row_ids())
            .ok_or_else(segment::corrupt)?;
        let live = ids.iter().filter(|r| mask.contains(**r)).count() as u64;
        slabs.push((ids.len() as u64, live));
    }
    let plan = Plan { at, mask, slabs };
    Ok((plan.dead() > 0).then_some(plan))
}

/// One slab rewritten to its live rows: the new slab, or `None` when none of its rows are live
/// (it leaves the tier).
async fn rewrite(
    store: &bf_storage::Storage,
    ns: &str,
    attr: &str,
    id: String,
    slab: Segment,
    mask: Arc<RoaringBitmap>,
) -> Result<(Option<Segment>, u64, u64), ApiError> {
    let ann = slab
        .files
        .get(&format!("annv2:{attr}"))
        .ok_or_else(segment::corrupt)?;
    let bytes = segment::read_whole_uncached(store, ann).await?;
    let read = bytes.len() as u64;
    let meta = ann.metadata_len;
    let repacked =
        recluster::on_pool(move || bf_vector::Fragment::repack_ann(&bytes, meta, &mask)).await?;
    let Some(repacked) = repacked.map_err(segment::index_error)? else {
        // `plan` counted live rows in this slab, so `None` means its layout is not one this
        // job rewrites (or nothing is live, which `plan` rules out for a slab it rewrites).
        return Err(ApiError::new(
            409,
            "a slab of this tier cannot be repacked in place",
        ));
    };
    let written = repacked.object.len() as u64;
    let blob = bytes::Bytes::from(repacked.object);
    let member = bf_vector::Index::open_with_metadata_len(blob.clone(), repacked.metadata_len)
        .await
        .map_err(segment::index_error)?
        .membership()
        .map_err(segment::index_error)?;
    let key = format!("ns/{ns}/slabs/{id}/ann.{}.bfa", uuid::Uuid::new_v4());
    let new_ann = segment::put_bytes(store, key, blob, repacked.metadata_len).await?;
    let rows = slab_rows::write(store, ns, &new_ann, &member).await?;
    let mut out = slab;
    out.row_count = repacked.rows;
    out.files.insert(slab_rows::role(attr), rows);
    out.files.insert(format!("annv2:{attr}"), new_ann);
    Ok((Some(out), read, written))
}

impl Engine {
    /// Repack the first tier of `attr` that holds any dead row, now, whatever its share (a
    /// foreground run, for tests and benchmarks; a server does this by itself once a tier is
    /// [`REPACK_SHARE`] masked). Runs index passes until one installs the new tier.
    pub async fn repack(&self, ns: &str, attr: &str) -> Result<RepackReport, ApiError> {
        #[cfg(test)]
        let _shared = crate::warm_graph::ADMISSION_GATE.read().await;
        let _running = auto_recluster::acquire(Kind::Base).await;
        let wal = bf_wal::Wal::new(self.0.store.clone(), ns).map_err(crate::log_error)?;
        let (_, manifest) = wal
            .latest_manifest()
            .await
            .map_err(crate::log_error)?
            .ok_or_else(|| ApiError::new(404, "namespace has no checkpoint"))?;
        self.0
            .stop
            .clone()
            .run(self.repack_job(ns, attr, &manifest, true, true))
            .await
            .unwrap_or_else(|| Err(ApiError::new(503, "the server is shutting down")))?
            .ok_or_else(|| ApiError::new(409, "no tier of this attribute holds a dead row"))
    }

    /// The background form of the job (see `consider_recluster`).
    pub(crate) async fn background_repack(
        &self,
        ns: &str,
        attr: &str,
        manifest: &Manifest,
    ) -> Result<Option<recluster::ReclusterReport>, ApiError> {
        Ok(self
            .repack_job(ns, attr, manifest, false, false)
            .await?
            .map(|r| recluster::ReclusterReport {
                rows: r.rows_after,
                slabs: r.slabs,
                seconds: r.seconds,
                ..Default::default()
            }))
    }

    async fn repack_job(
        &self,
        ns: &str,
        attr: &str,
        manifest: &Manifest,
        force: bool,
        drive: bool,
    ) -> Result<Option<RepackReport>, ApiError> {
        let Some(built) = self.repack_build(ns, attr, manifest, force).await? else {
            return Ok(None);
        };
        self.repack_install(ns, attr, built, drive).await.map(Some)
    }

    /// Rewrite the slabs of the first tier with dead rows (at [`REPACK_SHARE`] of its rows, or any
    /// with `force`) and upload them and a directory over them. Nothing is published.
    async fn repack_build(
        &self,
        ns: &str,
        attr: &str,
        manifest: &Manifest,
        force: bool,
    ) -> Result<Option<Built>, ApiError> {
        let started = std::time::Instant::now();
        let store = &self.0.store;
        let tiers = manifest.ann_tiers.get(attr).cloned().unwrap_or_default();
        let mut chosen = None;
        for (index, set) in tiers.iter().enumerate() {
            let Some(plan) = plan(store, manifest, attr, set).await? else {
                continue;
            };
            if force || plan.dead() as f64 >= REPACK_SHARE * plan.rows() as f64 {
                chosen = Some((index, set.clone(), plan));
                break;
            }
        }
        let Some((index, set, plan)) = chosen else {
            return Ok(None);
        };
        if plan.slabs.iter().all(|s| s.1 == 0) {
            // Nothing live: a rebuild (or the tier's retirement) handles it, not this job.
            return Ok(None);
        }
        let job = self.start_job(ns, Kind::Base, &[], manifest).await?;
        let mut report = RepackReport {
            slabs: set.slabs.len(),
            rows_before: plan.rows(),
            ..Default::default()
        };
        tracing::info!(
            namespace = ns,
            dead_rows = plan.dead(),
            rows = plan.rows(),
            slabs = set.slabs.len(),
            "repack: rewriting slabs without their dead rows"
        );
        // Two slabs at a time: each is read whole and its replacement built in memory.
        let work: Vec<_> = set
            .slabs
            .iter()
            .enumerate()
            .map(|(n, slab)| {
                let id = format!("{}{n:05}", job.slab_prefix());
                let dead = plan.slabs[n].0 != plan.slabs[n].1;
                (id, slab.clone(), dead, plan.slabs[n].1)
            })
            .collect();
        let rewritten: Vec<(Option<Segment>, u64, u64)> = futures::stream::iter(work.clone())
            .map(|(id, slab, dead, live)| {
                let (mask, store) = (plan.mask.clone(), store.clone());
                async move {
                    if !dead {
                        return Ok::<_, ApiError>((Some(slab), 0, 0));
                    }
                    if live == 0 {
                        return Ok((None, 0, 0));
                    }
                    rewrite(&store, ns, attr, id, slab, mask).await
                }
            })
            .buffered(2)
            .try_collect()
            .await?;
        let mut slabs = Vec::with_capacity(rewritten.len());
        for ((_, _, dead, _), (slab, read, written)) in work.iter().zip(rewritten) {
            report.bytes_read += read;
            report.bytes_written += written;
            match slab {
                Some(s) => {
                    report.rewritten += usize::from(*dead);
                    slabs.push(s);
                }
                None => report.emptied += 1,
            }
        }
        report.rows_after = slabs.iter().map(|s| u64::from(s.row_count)).sum();
        // Each present covered segment's rows are all live as of this snapshot: record its
        // generation, so the tier needs no mask until another row is deleted.
        let mut covered = set.covered.clone();
        for (c, place) in covered.iter_mut().zip(&plan.at.places) {
            if let Place::Here(at) = place {
                c.live_generation = manifest.segments[*at].live_generation;
            }
        }
        let (dir, pages) = recluster::slab_directories(store, ns, attr, &slabs, index == 0).await?;
        report.seconds = started.elapsed().as_secs_f64();
        Ok(Some(Built {
            job,
            replaces: set.dir.key.clone(),
            set: SlabSet {
                covered,
                slabs,
                dir,
                pages,
                format: set.format,
                coarse: set.coarse.clone(),
                coarse_rows: set.coarse_rows,
            },
            report,
            started,
        }))
    }

    /// Stage a built tier for the indexer's next publication and wait for it (`drive` runs the
    /// index passes from here). A tier that is not installed leaves its objects to GC.
    async fn repack_install(
        &self,
        ns: &str,
        attr: &str,
        built: Built,
        drive: bool,
    ) -> Result<RepackReport, ApiError> {
        metrics::gauge!("blowfish_recluster_running").set(1.0);
        let _gauge = scopeguard(|| metrics::gauge!("blowfish_recluster_running").set(0.0));
        let Built {
            job,
            set,
            replaces,
            mut report,
            started,
        } = built;
        let rx = self.0.jobs.stage_replacing(
            ns,
            attr,
            set,
            Kind::Base,
            std::time::Duration::ZERO,
            Some(replaces),
        );
        let installed = self.wait_installed(ns, rx, drive, INSTALL_TIMEOUT).await?;
        job.finish_job(&self.0.store, ns).await;
        if !installed {
            metrics::counter!("blowfish_slab_repacks_total", "outcome" => "discarded").increment(1);
            return Err(ApiError::new(
                409,
                "the repacked tier was not installed: the tier changed meanwhile",
            ));
        }
        metrics::counter!("blowfish_slab_repacks_total", "outcome" => "installed").increment(1);
        metrics::counter!("blowfish_slab_repack_bytes_total", "direction" => "read")
            .increment(report.bytes_read);
        metrics::counter!("blowfish_slab_repack_bytes_total", "direction" => "written")
            .increment(report.bytes_written);
        report.seconds = started.elapsed().as_secs_f64();
        tracing::info!(
            namespace = ns,
            rewritten = report.rewritten,
            emptied = report.emptied,
            rows_before = report.rows_before,
            rows_after = report.rows_after,
            bytes_read = report.bytes_read,
            bytes_written = report.bytes_written,
            seconds = report.seconds,
            "repack: tier installed"
        );
        Ok(report)
    }
}

/// A repacked tier, uploaded and not yet published.
struct Built {
    job: auto_recluster::Job,
    set: SlabSet,
    replaces: String,
    report: RepackReport,
    started: std::time::Instant,
}

/// Run `f` on drop.
fn scopeguard(f: impl FnOnce()) -> impl Drop {
    struct Guard<F: FnOnce()>(Option<F>);
    impl<F: FnOnce()> Drop for Guard<F> {
        fn drop(&mut self) {
            if let Some(f) = self.0.take() {
                f();
            }
        }
    }
    Guard(Some(f))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EngineConfig, ReclusterOptions};
    use bf_storage::{Storage, StorageConfig};
    use bf_types::{QueryRequest, WriteRequest};
    use serde_json::json;
    use std::time::Duration;

    fn vector(id: usize) -> Vec<f32> {
        (0..64)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    }

    fn engine(store: &Storage) -> Engine {
        Engine::with_config(
            store.clone(),
            EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                retention: Duration::ZERO,
                ..Default::default()
            },
        )
    }

    async fn write(e: &Engine, ns: &str, body: serde_json::Value) {
        e.write(ns, serde_json::from_value::<WriteRequest>(body).unwrap())
            .await
            .unwrap();
        e.index_namespace(ns, true).await.unwrap();
    }

    /// 6,000 rows in two segments, reclustered into slabs of at most 3,000 rows.
    async fn tiered(store: &Storage) -> Engine {
        let e = engine(store);
        for batch in 0..2 {
            let docs: Vec<_> = (batch * 3000..(batch + 1) * 3000)
                .map(|id| json!({"id": id, "vector": vector(id)}))
                .collect();
            write(
                &e,
                "t",
                json!({"distance_metric": "euclidean_squared",
                    "schema": {"vector": {"type": "[64]f16", "ann": true}}, "upsert_rows": docs}),
            )
            .await;
        }
        let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch/rv1");
        std::fs::create_dir_all(&parent).unwrap();
        let scratch = tempfile::tempdir_in(parent).unwrap();
        e.recluster(
            "t",
            &ReclusterOptions {
                attribute: "vector".into(),
                cells: 4,
                cluster_rows: 60,
                max_slab_rows: 3000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
        e
    }

    async fn answers(e: &Engine, ns: &str) -> serde_json::Value {
        let mut all = Vec::new();
        for i in 0..40 {
            let request: QueryRequest = serde_json::from_value(json!({
                "rank_by": ["vector", "ANN", vector(i * 149 + 3)], "top_k": 10,
            }))
            .unwrap();
            all.push(
                serde_json::to_value(e.query(ns, request).await.unwrap().result.rows).unwrap(),
            );
        }
        json!(all)
    }

    async fn slab_bytes(store: &Storage, ns: &str) -> u64 {
        store
            .list(&format!("ns/{ns}/slabs/"))
            .await
            .unwrap()
            .iter()
            .map(|o| o.size)
            .sum()
    }

    async fn manifest(store: &Storage, ns: &str) -> Manifest {
        bf_wal::Wal::new(store.clone(), ns)
            .unwrap()
            .latest_manifest()
            .await
            .unwrap()
            .unwrap()
            .1
    }

    fn deleted(modulus: usize, dead: usize) -> serde_json::Value {
        let ids: Vec<usize> = (0..6000).filter(|i| i % modulus < dead).collect();
        json!({ "deletes": ids })
    }

    /// The repacked tier answers exactly as the masked tier did, holds fewer bytes, needs no mask
    /// until another row is deleted, and then agrees with a tier that was never repacked. A branch
    /// taken before the swap keeps reading the old slabs after garbage collection.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn repacked_tier_answers_as_the_masked_tier_and_frees_the_bytes() {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let control_store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = tiered(&store).await;
        let control = tiered(&control_store).await;
        for engine in [&e, &control] {
            write(engine, "t", deleted(10, 3)).await;
        }
        let masked = answers(&e, "t").await;
        assert_eq!(masked, answers(&control, "t").await);
        let before = slab_bytes(&store, "t").await;
        let tier = manifest(&store, "t").await.ann_tiers["vector"][0].clone();
        assert_eq!(tier.rows(), 6000);

        let report = e.repack("t", "vector").await.unwrap();
        assert_eq!(report.rows_before, 6000);
        assert_eq!(report.rows_after, 4200);
        assert_eq!(report.rewritten, report.slabs);
        assert!(
            report.bytes_written * 10 < report.bytes_read * 8,
            "{report:?}"
        );
        assert_eq!(
            answers(&e, "t").await,
            masked,
            "same ordered rows and distances"
        );

        let m = manifest(&store, "t").await;
        let repacked = &m.ann_tiers["vector"][0];
        assert_eq!(repacked.rows(), 4200);
        assert!(repacked.dir.key != tier.dir.key);
        for c in &repacked.covered {
            let seg = m.segments.iter().find(|s| s.id == c.segment).unwrap();
            assert_eq!(c.live_generation, seg.live_generation, "no mask needed");
        }
        // Nothing is left to repack, and the tier has no mask.
        assert!(matches!(
            e.repack("t", "vector").await,
            Err(ref error) if error.status == 409
        ));
        // Retired objects wait out the retention (zero here), then GC reclaims them.
        e.collect_garbage("t").await.unwrap();
        let after = slab_bytes(&store, "t").await;
        assert!(after < before * 8 / 10, "{before} -> {after}");
        assert_eq!(answers(&e, "t").await, masked);

        // Later deletes mask the repacked tier like the one never repacked.
        for engine in [&e, &control] {
            write(engine, "t", deleted(10, 5)).await;
        }
        let later = answers(&e, "t").await;
        assert_eq!(later, answers(&control, "t").await);
        assert_ne!(later, masked);
    }

    /// The trigger repacks a tier once a twentieth of its rows are masked (and below a fifth, where
    /// a rebuild would take over): the background job installs the same tier `repack` would.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_trigger_repacks_a_tier_a_tenth_masked() {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = tiered(&store).await;
        write(&e, "t", deleted(10, 1)).await;
        let masked = answers(&e, "t").await;
        let _shared = crate::warm_graph::ADMISSION_GATE.read().await;
        let mut rows = 6000;
        for _ in 0..400 {
            e.consider_recluster("t").await;
            e.index_namespace("t", true).await.unwrap();
            rows = manifest(&store, "t").await.ann_tiers["vector"][0].rows();
            if rows != 6000 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(rows, 5400, "the trigger repacked the tier");
        assert_eq!(answers(&e, "t").await, masked);
    }

    /// A branch taken before the swap pins the old tier: its slabs survive collection, and the
    /// branch keeps answering as it did, while the source's own tier is the repacked one.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_branch_pinned_before_the_swap_keeps_reading_the_old_slabs() {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = tiered(&store).await;
        write(&e, "t", deleted(10, 3)).await;
        let masked = answers(&e, "t").await;
        write(&e, "branch", json!({"branch_from_namespace": "t"})).await;
        assert_eq!(answers(&e, "branch").await, masked);
        let before = slab_bytes(&store, "t").await;
        e.repack("t", "vector").await.unwrap();
        e.collect_garbage("t").await.unwrap();
        let restarted = engine(&store);
        restarted.collect_garbage("t").await.unwrap();
        // The pin holds the old slabs: nothing was reclaimed, and the branch still answers.
        assert!(slab_bytes(&store, "t").await > before);
        assert_eq!(answers(&restarted, "branch").await, masked);
        assert_eq!(answers(&restarted, "t").await, masked);
        // The branch's own repack leaves the source and its pin alone.
        restarted.repack("branch", "vector").await.unwrap();
        restarted.collect_garbage("branch").await.unwrap();
        assert_eq!(answers(&restarted, "branch").await, masked);
        assert_eq!(answers(&restarted, "t").await, masked);
    }

    /// An upload that never publishes (a crash, or a tier replaced meanwhile) leaves objects only
    /// GC reclaims, and the installed tier is untouched.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_uninstalled_repack_leaves_the_tier_and_its_orphans_are_collected() {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = tiered(&store).await;
        write(&e, "t", deleted(10, 3)).await;
        let expected = answers(&e, "t").await;
        let m = manifest(&store, "t").await;
        let tier = m.ann_tiers["vector"][0].clone();
        let referenced = slab_bytes(&store, "t").await;
        // The repack's objects are uploaded, then the tier it replaces is no longer installed.
        let m = manifest(&store, "t").await;
        let mut built = e
            .repack_build("t", "vector", &m, true)
            .await
            .unwrap()
            .unwrap();
        assert!(slab_bytes(&store, "t").await > referenced);
        built.replaces = "ns/t/slabs/gone/dir".into();
        let result = e.repack_install("t", "vector", built, true).await;
        assert!(
            matches!(result, Err(ref error) if error.status == 409),
            "{result:?}"
        );
        assert_eq!(
            manifest(&store, "t").await.ann_tiers["vector"][0].dir.key,
            tier.dir.key
        );
        assert_eq!(answers(&e, "t").await, expected);
        // The orphans are unreferenced: GC (zero retention here) reclaims exactly them.
        e.collect_garbage("t").await.unwrap();
        assert_eq!(slab_bytes(&store, "t").await, referenced);
        assert_eq!(answers(&e, "t").await, expected);
        // And the repack still works afterwards.
        e.repack("t", "vector").await.unwrap();
        assert_eq!(answers(&e, "t").await, expected);
    }
}
