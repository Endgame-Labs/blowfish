//! Slab repack (rounds RV1 and RV2): a tier whose rows are partly deleted or overwritten rewrites
//! its slabs without the dead rows, keeping every leaf center, one-bit code, and live exact vector
//! exactly as they are.
//!
//! A recluster tier keeps a dead row's code and full-precision vector, and masks the row at
//! query time. This job is the one way those bytes are reclaimed (SPEC 25): the trigger starts it
//! once a fifth of a tier's rows are masked (`REPACK_SHARE`), and only when the base holds half
//! the rows its leaves were trained over (`RETRAIN_SHARE`: the leaves are getting too small) does
//! a rebuild of the base over the live rows run instead. For each slab that
//! holds dead rows the job writes a new slab object with the same leaves and the live rows only
//! (`bf_vector::Fragment::repack_ann`), then a new directory over the slabs, and the indexer
//! swaps the tier in place in its next fenced publication.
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
//! * **Rebased onto the current segments.** A tier whose covered segments were merged by
//!   compaction reaches its rows through lineage maps, and (since the rows deleted before the
//!   build are in no map) can never be mask-free again. The repack renumbers every live row to
//!   its place in the current segments (the same remap lineage gives, applied once), so the new
//!   tier covers those segments directly, records their live generations as of the snapshot,
//!   and needs no mask until another row is deleted. Every slab with a dead row, or a row
//!   whose number changes, is rewritten; the rest are carried over.
use crate::{
    Engine,
    auto_recluster::{self, INSTALL_TIMEOUT, Kind, REPACK_SHARE},
    lineage::{self, Place},
    recluster, segment, slab_rows,
};
use bf_types::ApiError;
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

/// What a tier holds, against its live mask, and where its live rows go.
struct Plan {
    /// Each old global row's new number, or `u32::MAX` for a dead row.
    renumber: Arc<Vec<u32>>,
    /// The segments the new tier covers, in manifest order, with their new bases.
    covered: Vec<bf_wal::SlabCover>,
    /// The manifest positions of those segments.
    targets: Vec<usize>,
    /// Per slab: `(rows, live rows, whether it must be rewritten)`.
    slabs: Vec<(u64, u64, bool)>,
    /// Whether a slab has a layout `repack_ann` does not rewrite: one holding rows numbered
    /// densely from zero carries a membership map. The tier is rebuilt over its live rows instead
    /// (a rebuild renumbers nothing, so it is never dense again once a row is dead).
    dense: bool,
}
impl Plan {
    fn rows(&self) -> u64 {
        self.slabs.iter().map(|s| s.0).sum()
    }
    fn dead(&self) -> u64 {
        self.slabs.iter().map(|s| s.0 - s.1).sum()
    }
}

/// The tier's dead rows and renumbering, or `None` when it can't be repacked or has none.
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
    // The segments now holding the tier's rows, in manifest order, with their new bases.
    let mut targets = std::collections::BTreeSet::new();
    for place in &at.places {
        match place {
            Place::Here(i) => {
                targets.insert(*i);
            }
            Place::Moved(parts) => targets.extend(parts.iter().map(|(i, _)| *i)),
        }
    }
    let targets: Vec<usize> = targets.into_iter().collect();
    let mut base = 0u64;
    let mut covered = Vec::with_capacity(targets.len());
    let mut bases = std::collections::HashMap::new();
    for &i in &targets {
        let seg = &manifest.segments[i];
        bases.insert(i, base as u32);
        covered.push(bf_wal::SlabCover {
            segment: seg.id.clone(),
            base: base as u32,
            rows: seg.row_count,
            live_generation: seg.live_generation,
        });
        base += u64::from(seg.row_count);
        if base >= u64::from(u32::MAX) {
            return Ok(None);
        }
    }
    let old_total = set
        .covered
        .last()
        .map_or(0, |c| c.base as usize + c.rows as usize);
    let mut renumber = vec![u32::MAX; old_total];
    for (p, c) in set.covered.iter().enumerate() {
        match &at.places[p] {
            Place::Here(i) => {
                for local in 0..c.rows {
                    if mask.contains(c.base + local) {
                        renumber[(c.base + local) as usize] = bases[i] + local;
                    }
                }
            }
            Place::Moved(parts) => {
                for (i, map) in parts {
                    for (from, to) in map.pairs() {
                        if mask.contains(c.base + from) {
                            renumber[(c.base + from) as usize] = bases[i] + to;
                        }
                    }
                }
            }
        }
    }
    let maps = futures::future::try_join_all(
        set.slabs
            .iter()
            .map(|slab| slab_rows::load(store, slab, attr)),
    )
    .await?;
    let mut slabs = Vec::with_capacity(set.slabs.len());
    let mut dense = false;
    for map in maps {
        let ids = map
            .as_ref()
            .and_then(|m| m.row_ids())
            .ok_or_else(segment::corrupt)?;
        let get = |r: u32| renumber.get(r as usize).copied().unwrap_or(u32::MAX);
        // Ascending and unique, so every row below the count means the rows are 0..count.
        dense |= ids.last().is_some_and(|last| (*last as usize) < ids.len());
        let live = ids.iter().filter(|r| get(**r) != u32::MAX).count() as u64;
        let moved = ids.iter().any(|r| get(*r) != *r);
        slabs.push((ids.len() as u64, live, live != ids.len() as u64 || moved));
    }
    let plan = Plan {
        renumber: Arc::new(renumber),
        covered,
        targets,
        slabs,
        dense,
    };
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
    renumber: Arc<Vec<u32>>,
) -> Result<Option<(Option<Segment>, u64, u64)>, ApiError> {
    let ann = slab
        .files
        .get(&format!("annv2:{attr}"))
        .ok_or_else(segment::corrupt)?;
    let bytes = segment::read_whole_uncached(store, ann).await?;
    let read = bytes.len() as u64;
    let meta = ann.metadata_len;
    let repacked = recluster::on_pool(move || {
        bf_vector::Fragment::repack_ann(&bytes, meta, &|row| {
            renumber
                .get(row as usize)
                .copied()
                .filter(|n| *n != u32::MAX)
        })
    })
    .await?;
    let Some(repacked) = repacked.map_err(segment::index_error)? else {
        // `plan` counted live rows in this slab, so `None` means its layout is not one this job
        // rewrites (a flat section, a membership map, or a vector that does not pad to a multiple
        // of eight): the tier is rebuilt instead.
        return Ok(None);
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
    let rows = slab_rows::write(store, ns, &new_ann, slab_rows::encode(&member)?).await?;
    let mut out = slab;
    out.row_count = repacked.rows;
    out.files.insert(slab_rows::role(attr), rows);
    out.files.insert(format!("annv2:{attr}"), new_ann);
    Ok(Some((Some(out), read, written)))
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
        let job = self
            .0
            .stop
            .clone()
            .run(self.repack_job(ns, attr, &manifest, true, true))
            .await
            .unwrap_or_else(|| Err(ApiError::new(503, "the server is shutting down")))?;
        match job {
            Job::Done(report) => report
                .ok_or_else(|| ApiError::new(409, "no tier of this attribute holds a dead row")),
            // The same base rebuild the trigger runs for such a tier.
            Job::Rebuild => {
                let report = self
                    .0
                    .stop
                    .clone()
                    .run(self.background_build(ns, attr, "shrunk", true))
                    .await
                    .unwrap_or_else(|| Err(ApiError::new(503, "the server is shutting down")))?
                    .ok_or_else(|| ApiError::new(409, "the base could not be rebuilt now"))?;
                Ok(RepackReport {
                    rows_after: report.rows,
                    slabs: report.slabs,
                    seconds: report.seconds,
                    ..Default::default()
                })
            }
        }
    }

    /// The background form of the job (see `consider_recluster`).
    pub(crate) async fn background_repack(
        &self,
        ns: &str,
        attr: &str,
        manifest: &Manifest,
    ) -> Result<Outcome, ApiError> {
        Ok(
            match self.repack_job(ns, attr, manifest, false, false).await? {
                Job::Done(r) => Outcome::Done(r.map(|r| recluster::ReclusterReport {
                    rows: r.rows_after,
                    slabs: r.slabs,
                    seconds: r.seconds,
                    ..Default::default()
                })),
                Job::Rebuild => Outcome::Rebuild,
            },
        )
    }

    async fn repack_job(
        &self,
        ns: &str,
        attr: &str,
        manifest: &Manifest,
        force: bool,
        drive: bool,
    ) -> Result<Job, ApiError> {
        match self.repack_build(ns, attr, manifest, force).await? {
            Step::Nothing => Ok(Job::Done(None)),
            Step::Rebuild => Ok(Job::Rebuild),
            Step::Built(built) => self
                .repack_install(ns, attr, *built, drive)
                .await
                .map(|r| Job::Done(Some(r))),
        }
    }

    /// Rewrite the slabs of the first tier with dead rows (at [`REPACK_SHARE`] of its rows, or any
    /// with `force`) and upload them and a directory over them. Nothing is published.
    async fn repack_build(
        &self,
        ns: &str,
        attr: &str,
        manifest: &Manifest,
        force: bool,
    ) -> Result<Step, ApiError> {
        let started = std::time::Instant::now();
        let store = &self.0.store;
        let tiers = manifest.ann_tiers.get(attr).cloned().unwrap_or_default();
        let mut chosen = None;
        for (index, set) in tiers.iter().enumerate() {
            let Some(plan) = plan(store, manifest, attr, set).await? else {
                continue;
            };
            // A tier with no live row has nothing to rewrite into: a later tier may still do.
            if plan.slabs.iter().all(|s| s.1 == 0) {
                continue;
            }
            if force || plan.dead() as f64 >= REPACK_SHARE * plan.rows() as f64 {
                chosen = Some((index, set.clone(), plan));
                break;
            }
        }
        let Some((index, set, plan)) = chosen else {
            // The trigger's estimate counts dead rows outside the tiers as well: not again for
            // this manifest generation.
            self.0
                .jobs
                .retry_at_least(ns, auto_recluster::RETRY_NO_REPACK);
            return Ok(Step::Nothing);
        };
        if plan.dense {
            return Ok(Step::Rebuild);
        }
        // A background job stays inside the memory a slab build may use: each slab in flight
        // holds its old object and its replacement (about 12 KB a row in the builder's budget).
        let largest = plan.slabs.iter().map(|s| s.0).max().unwrap_or(0);
        let in_flight = if force {
            2
        } else {
            match auto_recluster::slab_rows(self, false) {
                Some(rows) if rows as u64 >= 2 * largest => 2,
                Some(rows) if rows as u64 >= largest => 1,
                _ => {
                    auto_recluster::defer(ns, "memory", None);
                    return Ok(Step::Nothing);
                }
            }
        };
        // The segments the new tier covers are protected from compaction until it installs.
        let covered_segments: Vec<Segment> = plan
            .targets
            .iter()
            .map(|i| manifest.segments[*i].clone())
            .collect();
        let job = self
            .start_job(ns, Kind::Base, &covered_segments, manifest)
            .await?;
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
        // Each slab is read whole and its replacement built in memory.
        let work: Vec<_> = set
            .slabs
            .iter()
            .enumerate()
            .map(|(n, slab)| {
                let id = format!("{}{n:05}", job.slab_prefix());
                let (_, live, rewrite) = plan.slabs[n];
                (id, slab.clone(), rewrite, live)
            })
            .collect();
        let rewritten: Vec<Option<(Option<Segment>, u64, u64)>> =
            futures::stream::iter(work.clone())
                .map(|(id, slab, changed, live)| {
                    let (renumber, store, job) = (plan.renumber.clone(), store.clone(), &job);
                    async move {
                        if live == 0 {
                            return Ok::<_, ApiError>(Some((None, 0, 0)));
                        }
                        if !changed {
                            return Ok(Some((Some(slab), 0, 0)));
                        }
                        // Between slabs, let a queued flush or compaction run first.
                        job.pause().await;
                        rewrite(&store, ns, attr, id, slab, renumber).await
                    }
                })
                .buffered(in_flight)
                .try_collect()
                .await?;
        let Some(rewritten) = rewritten.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(Step::Rebuild);
        };
        let mut slabs = Vec::with_capacity(rewritten.len());
        for ((_, _, changed, _), (slab, read, written)) in work.iter().zip(rewritten) {
            report.bytes_read += read;
            report.bytes_written += written;
            match slab {
                Some(s) => {
                    report.rewritten += usize::from(*changed);
                    slabs.push(s);
                }
                None => report.emptied += 1,
            }
        }
        report.rows_after = slabs.iter().map(|s| u64::from(s.row_count)).sum();
        let covered = plan.covered.clone();
        let (dir, pages) = recluster::slab_directories(store, ns, attr, &slabs, index == 0).await?;
        report.seconds = started.elapsed().as_secs_f64();
        Ok(Step::Built(Box::new(Built {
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
                leaf_rows: set.leaf_rows,
            },
            report,
            started,
        })))
    }

    /// Stage a built tier for the indexer's next publication and wait for it (`drive` runs the
    /// index passes from here). A tier that is not installed is withdrawn and its objects are
    /// left to GC.
    async fn repack_install(
        &self,
        ns: &str,
        attr: &str,
        built: Built,
        drive: bool,
    ) -> Result<RepackReport, ApiError> {
        self.repack_stage(ns, attr, built)
            .await
            .repack_wait(drive)
            .await
    }

    /// Hold the new tier's objects (its directory and pages live outside the job's slab prefix,
    /// so the job's own record does not name them), then stage it. The hold keeps a build record
    /// naming every object fresh until the tier's outcome, as an adopted recluster tier's does,
    /// so a deferred install outlives GC.
    async fn repack_stage(&self, ns: &str, attr: &str, built: Built) -> Staged {
        let Built {
            job,
            set,
            replaces,
            report,
            started,
        } = built;
        let hold = crate::adopt::Hold::start(&self.0.store, ns, job.id(), &set).await;
        let dir = set.dir.key.clone();
        let rx = self.0.jobs.stage_replacing(
            ns,
            attr,
            set,
            Kind::Base,
            std::time::Duration::ZERO,
            Some(replaces),
        );
        Staged {
            engine: self.clone(),
            ns: ns.to_string(),
            dir,
            rx: Some(rx),
            job: Some(job),
            hold: Some(hold),
            report,
            started,
        }
    }
}

/// A repacked tier staged for installation, from staging until its outcome. Dropping it early (a
/// cancelled caller) withdraws the staged tier, so a tier is never left installable without a
/// hold on its objects.
struct Staged {
    engine: Engine,
    ns: String,
    dir: String,
    rx: Option<tokio::sync::watch::Receiver<Option<bool>>>,
    job: Option<auto_recluster::Job>,
    hold: Option<crate::adopt::Hold>,
    report: RepackReport,
    started: std::time::Instant,
}
impl Staged {
    fn withdraw(&mut self) {
        self.rx = None;
        self.engine
            .0
            .jobs
            .withdraw_unwatched(&self.ns, Kind::Base, &self.dir);
    }

    async fn repack_wait(mut self, drive: bool) -> Result<RepackReport, ApiError> {
        metrics::gauge!("blowfish_recluster_running").set(1.0);
        let _gauge = scopeguard(|| metrics::gauge!("blowfish_recluster_running").set(0.0));
        let rx = self.rx.take().expect("staged once");
        let outcome = self
            .engine
            .wait_installed(&self.ns, rx, drive, INSTALL_TIMEOUT)
            .await;
        let installed = outcome.as_ref().is_ok_and(|installed| *installed);
        if !installed {
            self.withdraw();
        }
        if let Some(hold) = self.hold.take() {
            hold.release().await;
        }
        if let Some(job) = self.job.take() {
            job.finish_job(&self.engine.0.store, &self.ns).await;
        }
        let ns = self.ns.as_str();
        let installed = match outcome {
            Ok(installed) => installed,
            Err(e) => {
                metrics::counter!("blowfish_slab_repacks_total", "outcome" => "discarded")
                    .increment(1);
                return Err(e);
            }
        };
        if !installed {
            metrics::counter!("blowfish_slab_repacks_total", "outcome" => "discarded").increment(1);
            return Err(ApiError::new(
                409,
                "the repacked tier was not installed: the tier changed meanwhile",
            ));
        }
        metrics::counter!("blowfish_slab_repacks_total", "outcome" => "installed").increment(1);
        let mut report = self.report.clone();
        metrics::counter!("blowfish_slab_repack_bytes_total", "direction" => "read")
            .increment(report.bytes_read);
        metrics::counter!("blowfish_slab_repack_bytes_total", "direction" => "written")
            .increment(report.bytes_written);
        report.seconds = self.started.elapsed().as_secs_f64();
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
impl Drop for Staged {
    fn drop(&mut self) {
        if self.rx.is_some() {
            self.withdraw();
        }
    }
}

/// What `repack_build` found.
enum Step {
    /// No tier to repack (or deferred).
    Nothing,
    /// A tier of a layout the repack does not rewrite: rebuild its base over the live rows.
    Rebuild,
    Built(Box<Built>),
}

impl Step {
    #[cfg(test)]
    fn built(self) -> Built {
        match self {
            Step::Built(b) => *b,
            _ => panic!("nothing was built"),
        }
    }
}

/// What a repack job did.
enum Job {
    Done(Option<RepackReport>),
    Rebuild,
}

/// The background form's result.
pub(crate) enum Outcome {
    Done(Option<recluster::ReclusterReport>),
    /// The tier is not one the repack rewrites: the caller rebuilds the base.
    Rebuild,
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
        let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
        std::fs::create_dir_all(&parent).unwrap();
        let scratch = tempfile::Builder::new()
            .prefix("slab-repack-")
            .tempdir_in(parent)
            .unwrap();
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

    /// A tier whose covered segments were merged is reached through lineage maps, and stays masked
    /// for good (rows deleted before the merge are in no map). The repack rebases it onto the
    /// merged segment: the new tier covers it directly, the lineage goes, and the answers stay.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_tier_reached_through_lineage_is_rebased_onto_the_current_segments() {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = tiered(&store).await;
        write(&e, "t", deleted(10, 3)).await;
        let merger = Engine::with_config(
            store.clone(),
            EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                retention: Duration::ZERO,
                compaction_segments: 2,
                max_segment_rows: 8192,
                ..Default::default()
            },
        );
        while merger.index_namespace("t", true).await.unwrap() {}
        let m = manifest(&store, "t").await;
        assert_eq!(m.segments.len(), 1, "the covered segments were merged");
        assert_eq!(m.lineage.len(), 2);
        assert!(
            m.ann_tiers["vector"][0]
                .covered
                .iter()
                .all(|c| c.segment != m.segments[0].id)
        );
        let masked = answers(&merger, "t").await;

        let report = merger.repack("t", "vector").await.unwrap();
        assert_eq!(report.rows_after, 4200);
        let m = manifest(&store, "t").await;
        let tier = &m.ann_tiers["vector"][0];
        assert_eq!(tier.covered.len(), 1);
        assert_eq!(tier.covered[0].segment, m.segments[0].id);
        assert_eq!(
            tier.covered[0].live_generation,
            m.segments[0].live_generation
        );
        assert!(
            m.lineage.is_empty(),
            "no tier reaches a merged segment any more"
        );
        assert_eq!(answers(&merger, "t").await, masked);
        // Deletes after the rebase mask the new numbering correctly.
        write(&merger, "t", deleted(10, 5)).await;
        let later = answers(&merger, "t").await;
        assert_ne!(later, masked);
        for rows in later.as_array().unwrap() {
            for row in rows.as_array().unwrap() {
                assert!(row["id"].as_u64().unwrap() % 10 >= 5, "{row}");
            }
        }
        merger.collect_garbage("t").await.unwrap();
        assert_eq!(answers(&merger, "t").await, later);
        // A second repack (the later deletes) keeps the answers too.
        merger.repack("t", "vector").await.unwrap();
        assert_eq!(answers(&merger, "t").await, later);
    }

    /// The trigger repacks a tier once a fifth of its rows are masked : the background job installs the same tier `repack` would.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_trigger_repacks_a_tier_a_fifth_masked() {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = tiered(&store).await;
        write(&e, "t", deleted(5, 1)).await;
        let masked = answers(&e, "t").await;
        let _shared = crate::warm_graph::ADMISSION_GATE.read().await;
        let mut rows = 6000;
        for _ in 0..2400 {
            e.consider_recluster("t").await;
            e.index_namespace("t", true).await.unwrap();
            rows = manifest(&store, "t").await.ann_tiers["vector"][0].rows();
            if rows != 6000 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(rows, 4800, "the trigger repacked the tier");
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
            .built();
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

    /// GC that runs while a repacked tier is staged (its install delayed past the retention) keeps
    /// every object the tier names, the directory and pages included, and the tier installs and
    /// answers afterwards. A staged tier that is dropped without an outcome is withdrawn.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn gc_while_a_repacked_tier_is_staged_keeps_its_objects() {
        let (store, control_store) = (memory_store().await, memory_store().await);
        let (e, control) = (tiered(&store).await, tiered(&control_store).await);
        for engine in [&e, &control] {
            write(engine, "t", deleted(10, 3)).await;
        }
        let m = manifest(&store, "t").await;
        let built = e
            .repack_build("t", "vector", &m, true)
            .await
            .unwrap()
            .built();
        let keys = auto_recluster::tier_keys(&built.set);
        let staged = e.repack_stage("t", "vector", built).await;
        e.collect_garbage("t").await.unwrap();
        for key in &keys {
            assert!(store.get(key).await.is_ok(), "GC deleted staged {key}");
        }
        staged.repack_wait(true).await.unwrap();
        assert_eq!(answers(&e, "t").await, answers(&control, "t").await);
        assert_eq!(
            answers(&engine(&store), "t").await,
            answers(&control, "t").await
        );

        // Dropped before an outcome: the tier is withdrawn, never left installable unheld.
        write(&e, "t", deleted(10, 6)).await;
        let m = manifest(&store, "t").await;
        let built = e
            .repack_build("t", "vector", &m, true)
            .await
            .unwrap()
            .built();
        let staged = e.repack_stage("t", "vector", built).await;
        drop(staged);
        assert!(!e.0.jobs.has_pending("t"));
    }

    /// Every layout a slab build makes is one the repack rewrites: a tier of one slab holding rows
    /// numbered densely from zero (which carries a membership map), and one of a vector too short
    /// to pad to a multiple of eight.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn every_layout_a_slab_build_makes_can_be_repacked() {
        for (dims, cells, max_slab_rows) in
            [(64usize, 1usize, 6000usize), (3, 4, 3000), (64, 1, 100_000)]
        {
            let store = memory_store().await;
            let e = engine(&store);
            let vec = |id: usize| -> Vec<f32> {
                (0..dims)
                    .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
                    .collect()
            };
            for batch in 0..2 {
                let docs: Vec<_> = (batch * 3000..(batch + 1) * 3000)
                    .map(|id| json!({"id": id, "vector": vec(id)}))
                    .collect();
                write(
                    &e,
                    "t",
                    json!({"distance_metric": "euclidean_squared",
                        "schema": {"vector": {"type": format!("[{dims}]f16"), "ann": true}},
                        "upsert_rows": docs}),
                )
                .await;
            }
            let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
            std::fs::create_dir_all(&parent).unwrap();
            let scratch = tempfile::Builder::new()
                .prefix("slab-repack-")
                .tempdir_in(parent)
                .unwrap();
            e.recluster(
                "t",
                &ReclusterOptions {
                    attribute: "vector".into(),
                    cells,
                    cluster_rows: 60,
                    max_slab_rows,
                    scratch: scratch.path().to_owned(),
                },
            )
            .await
            .unwrap();
            write(&e, "t", deleted(10, 3)).await;
            let report = e.repack("t", "vector").await;
            assert!(
                report.as_ref().is_ok_and(|r| r.rows_after == 4200),
                "dims {dims} cells {cells} slab {max_slab_rows}: {report:?}"
            );
        }
    }

    /// A foreground `repack` that falls back to a base rebuild still finishes when `slab_rows`
    /// has no background room (for example, while an index pass runs in the same process).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn foreground_repack_rebuild_runs_under_tight_background_budget() {
        let store = memory_store().await;
        let e = Engine::with_config(
            store.clone(),
            EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                retention: Duration::ZERO,
                decoded_cache_bytes: bf_alloc::memory_limit_bytes(),
                ..Default::default()
            },
        );
        for batch in 0..2 {
            let docs: Vec<_> = (batch * 3000..(batch + 1) * 3000)
                .map(|id| json!({"id": id, "vector": vector(id)}))
                .collect();
            write(
                &e,
                "t",
                json!({"distance_metric": "euclidean_squared",
                    "schema": {"vector": {"type": "[64]f16", "ann": true}},
                    "upsert_rows": docs}),
            )
            .await;
        }
        let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
        std::fs::create_dir_all(&parent).unwrap();
        let scratch = tempfile::Builder::new()
            .prefix("slab-repack-")
            .tempdir_in(parent)
            .unwrap();
        e.recluster(
            "t",
            &ReclusterOptions {
                attribute: "vector".into(),
                cells: 1,
                cluster_rows: 60,
                max_slab_rows: 6000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
        write(&e, "t", deleted(10, 3)).await;
        assert!(auto_recluster::slab_rows(&e, false).is_none());
        let report = e.repack("t", "vector").await.unwrap();
        assert_eq!(report.rows_after, 4200);
    }

    async fn memory_store() -> Storage {
        Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap()
    }

    /// A delete that lands after the repack took its snapshot and before it installs is not lost:
    /// the new tier records the live generations of its snapshot, so the later delete masks it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_delete_between_the_snapshot_and_the_install_still_masks() {
        let (store, control_store) = (memory_store().await, memory_store().await);
        let (e, control) = (tiered(&store).await, tiered(&control_store).await);
        for engine in [&e, &control] {
            write(engine, "t", deleted(10, 3)).await;
        }
        let m = manifest(&store, "t").await;
        let built = e
            .repack_build("t", "vector", &m, true)
            .await
            .unwrap()
            .built();
        // The later delete (and an upsert of rows the tier holds) arrive while the job is staged.
        let ups: Vec<_> = (3000..3040)
            .map(|id| json!({"id": id, "vector": vector(id + 100_000)}))
            .collect();
        for engine in [&e, &control] {
            write(engine, "t", deleted(10, 6)).await;
            write(engine, "t", json!({"upsert_rows": ups})).await;
        }
        e.repack_install("t", "vector", built, true).await.unwrap();
        let expected = answers(&control, "t").await;
        assert_eq!(answers(&e, "t").await, expected);
        for rows in expected.as_array().unwrap() {
            for row in rows.as_array().unwrap() {
                let id = row["id"].as_u64().unwrap();
                // The upserted ids are live again, whatever the earlier delete said.
                assert!(id % 10 >= 6 || (3000..3040).contains(&id), "{row}");
            }
        }
        // A fresh engine (no caches) and a collection pass agree too.
        e.collect_garbage("t").await.unwrap();
        assert_eq!(answers(&engine(&store), "t").await, expected);
        // The delete is masked, so the next repack removes those rows for good.
        e.repack("t", "vector").await.unwrap();
        assert_eq!(answers(&e, "t").await, expected);
    }

    /// Rows inserted and updated after a repack behave as on a tier never repacked, and the
    /// trigger's numbers follow the repacked tier's rows: a delta is due against the new base size.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn writes_after_a_repack_match_a_tier_never_repacked() {
        let (store, control_store) = (memory_store().await, memory_store().await);
        let (e, control) = (tiered(&store).await, tiered(&control_store).await);
        for engine in [&e, &control] {
            write(engine, "t", deleted(10, 4)).await;
        }
        e.repack("t", "vector").await.unwrap();
        let new: Vec<_> = (6000..6700)
            .map(|id| json!({"id": id, "vector": vector(id)}))
            .collect();
        let updated: Vec<_> = (100..160)
            .map(|id| json!({"id": id, "vector": vector(id + 50_000)}))
            .collect();
        for engine in [&e, &control] {
            write(engine, "t", json!({"upsert_rows": new})).await;
            write(engine, "t", json!({"upsert_rows": updated})).await;
        }
        assert_eq!(answers(&e, "t").await, answers(&control, "t").await);
        let m = manifest(&store, "t").await;
        let (decision, layout) = auto_recluster::decide(
            &m.segments,
            &m.ann_tiers,
            &m.lineage,
            Some(3600 + 700),
            false,
            false,
        );
        let layout = layout.expect("the trigger reads the layout");
        assert_eq!(layout.base_rows, 3600);
        assert!(
            matches!(decision, auto_recluster::Decision::Build(_, "delta")),
            "{decision:?} {layout:?}"
        );
    }

    /// A slab none of whose rows are live leaves the tier, and the repacked tier keeps answering
    /// as the masked one did.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_slab_with_no_live_row_leaves_the_tier() {
        let store = memory_store().await;
        let e = tiered(&store).await;
        let m = manifest(&store, "t").await;
        let set = &m.ann_tiers["vector"][0];
        assert!(set.slabs.len() >= 2);
        let rows = slab_rows::load(&store, &set.slabs[0], "vector")
            .await
            .unwrap()
            .unwrap();
        // Rows are numbered like the ids they were written with.
        let dead: Vec<u32> = rows.row_ids().unwrap().to_vec();
        write(&e, "t", json!({ "deletes": dead })).await;
        let masked = answers(&e, "t").await;
        let report = e.repack("t", "vector").await.unwrap();
        assert_eq!(report.emptied, 1, "{report:?}");
        assert_eq!(
            report.slabs - 1,
            manifest(&store, "t").await.ann_tiers["vector"][0]
                .slabs
                .len()
        );
        assert_eq!(report.rows_after, 6000 - dead.len() as u64);
        assert_eq!(answers(&e, "t").await, masked);
        e.collect_garbage("t").await.unwrap();
        assert_eq!(answers(&engine(&store), "t").await, masked);
    }

    /// Once the base would hold half the rows its leaves were trained over, the
    /// trigger rebuilds the tier instead: the new base is trained over the live rows (new coarse
    /// cells, so the next decision starts from them), and answers match a never-reclaimed tier's
    /// live rows.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_tier_that_lost_half_of_its_training_rows_is_rebuilt_not_repacked() {
        let store = memory_store().await;
        let e = tiered(&store).await;
        let trained = manifest(&store, "t").await.ann_tiers["vector"][0].coarse_rows;
        assert_eq!(trained, 6000);
        // Three fifths of the rows go: the leaves would be left with two fifths of their rows.
        write(&e, "t", deleted(5, 3)).await;
        let _shared = crate::warm_graph::ADMISSION_GATE.read().await;
        let mut tier = manifest(&store, "t").await.ann_tiers["vector"][0].clone();
        for _ in 0..2400 {
            e.consider_recluster("t").await;
            e.index_namespace("t", true).await.unwrap();
            tier = manifest(&store, "t").await.ann_tiers["vector"][0].clone();
            if tier.rows() != 6000 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(tier.rows(), 2400, "the tier holds the live rows");
        assert_eq!(tier.coarse_rows, 2400, "its cells were trained over them");
        for rows in answers(&e, "t").await.as_array().unwrap() {
            for row in rows.as_array().unwrap() {
                assert!(row["id"].as_u64().unwrap() % 5 >= 3, "{row}");
            }
        }
    }
}
