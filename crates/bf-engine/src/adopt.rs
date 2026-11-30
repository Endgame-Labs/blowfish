//! Adopting a finished recluster build after a restart.
//!
//! A build that dies after its last upload but before its tier is installed leaves every slab in
//! the bucket. When the job has uploaded the directory, it writes a create-only record,
//! `ns/<ns>/indexer/built-<id>.json`, holding the finished [`SlabSet`], a fingerprint of the
//! source it was built from, and a checksum of each object's edges. The next job for the same
//! namespace and kind, in this process or the next, reads the record and adopts the tier when:
//!
//! - the source is unchanged: the same WAL head (no row was written or deleted), the same
//!   checkpoint, segments (with their live generations), and installed tiers;
//! - no branch of the namespace was taken since the record was written;
//! - every object is present, with its recorded edges.
//!
//! The adopted tier then goes through the ordinary install (the coverage check, the fenced
//! publication), so adoption adds no way to install. Any failed check deletes the record, which
//! makes its objects ordinary orphans for GC. While a record is younger than [`WINDOW`], GC keeps
//! the objects it names ([`protected`]). From the moment a tier is staged for installation until
//! its outcome, a [`Hold`] keeps writing build records for it, as a live build does, so a
//! deferred install outlives the window. The record is deleted when its tier is installed or
//! dropped (unless another task has staged the same tier).
//!
//! Exclusion between nodes is the one builds already have: only the indexer lease holder builds,
//! and a duplicate install of the same tier is idempotent under the fenced publication.
use crate::{Engine, auto_recluster, recluster, storage_error};
use bf_storage::Storage;
use bf_types::ApiError;
use bf_wal::{Manifest, SegmentFile, SlabSet, Wal};
use std::time::Duration;
use tokio::task::JoinHandle;

/// The record format. A reader skips a record of another version, and GC treats it as stale
/// after [`WINDOW`].
const VERSION: u32 = 1;
/// How long a finished build stays adoptable, and GC keeps its objects.
pub(crate) const WINDOW: Duration = Duration::from_secs(3600);
/// Objects up to this size are checksummed whole; larger ones by their first and last [`EDGE`].
const WHOLE: u64 = 1 << 20;
const EDGE: u64 = 64 << 10;
/// Concurrent object checks.
const PARALLEL: usize = 16;

/// What the finished tier was built from, compared field by field when adopting.
#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Source {
    /// The newest WAL entry: any write or delete moves it.
    wal_head: u64,
    indexed_through: u64,
    /// Each segment's ID, rows, and live generation.
    segments: Vec<(String, u32, u64)>,
    /// The directory key of each tier installed for the attribute.
    tiers: Vec<String>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Checked {
    key: String,
    size: u64,
    crc: u32,
}

/// The settings a build ran with. A foreground recluster adopts only a build of exactly these.
#[derive(Debug, PartialEq, Eq, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct Options {
    pub cells: usize,
    pub cluster_rows: usize,
    pub max_slab_rows: usize,
}
impl From<&recluster::ReclusterOptions> for Options {
    fn from(o: &recluster::ReclusterOptions) -> Self {
        Options {
            cells: o.cells,
            cluster_rows: o.cluster_rows,
            max_slab_rows: o.max_slab_rows,
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Built {
    version: u32,
    /// The options of the build; absent in records written before they were kept.
    #[serde(default)]
    options: Option<Options>,
    /// The leaf population and cluster count the build reported.
    #[serde(default)]
    cluster_rows: usize,
    #[serde(default)]
    clusters: usize,
    created_at: chrono::DateTime<chrono::Utc>,
    attribute: String,
    delta: bool,
    source: Source,
    set: SlabSet,
    objects: Vec<Checked>,
}

fn record_key(ns: &str, id: &str) -> String {
    format!("ns/{ns}/indexer/built-{id}.json")
}
fn records_prefix(ns: &str) -> String {
    format!("ns/{ns}/indexer/built-")
}

/// Every file a tier references.
fn files(set: &SlabSet) -> Vec<&SegmentFile> {
    set.slabs
        .iter()
        .flat_map(|s| s.files.values())
        .chain([&set.dir])
        .chain(set.pages.iter())
        .chain(set.coarse.iter())
        .collect()
}

/// Why an object cannot be read as recorded.
#[derive(Debug)]
enum Bad {
    /// Gone, or not the recorded size: the build is unusable.
    Unusable,
    /// A storage error that says nothing about the object: try again later.
    Transient(ApiError),
}

fn bad(e: bf_storage::Error) -> Bad {
    match e {
        // A range past the end of a truncated object.
        bf_storage::Error::NotFound | bf_storage::Error::Config(_) => Bad::Unusable,
        e => Bad::Transient(storage_error(e)),
    }
}

/// The checksum of an object's recorded edges, or why it cannot be read as recorded.
async fn checksum(store: &Storage, file: &SegmentFile) -> Result<Checked, Bad> {
    let size = file.size;
    let bytes = if size <= WHOLE {
        let all = store.get(&file.key).await.map_err(bad)?;
        if all.len() as u64 != size {
            return Err(Bad::Unusable);
        }
        all
    } else {
        // A range past the object's end is an error (`Config`), so a truncated object fails here.
        // (`head` would count the storage header that `file.size` excludes.)
        let head = store.get_range(&file.key, 0..EDGE).await.map_err(bad)?;
        let tail = store
            .get_range(&file.key, size - EDGE..size)
            .await
            .map_err(bad)?;
        [head, tail].concat().into()
    };
    Ok(Checked {
        key: file.key.clone(),
        size,
        crc: crc32fast::hash(&bytes),
    })
}

async fn checksums(store: &Storage, set: &SlabSet) -> Result<Vec<Checked>, Bad> {
    let files = files(set);
    let mut out = Vec::with_capacity(files.len());
    for group in files.chunks(PARALLEL) {
        let mut checks = Vec::with_capacity(group.len());
        for file in group {
            checks.push(checksum(store, file));
        }
        out.extend(futures::future::try_join_all(checks).await?);
    }
    out.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(out)
}

/// Whether `manifest` and the WAL head are the source the record names.
fn source(manifest: &Manifest, attr: &str, wal_head: u64) -> Source {
    Source {
        wal_head,
        indexed_through: manifest.indexed_through,
        segments: manifest
            .segments
            .iter()
            .map(|s| (s.id.clone(), s.row_count, s.live_generation))
            .collect(),
        tiers: manifest
            .ann_tiers
            .get(attr)
            .into_iter()
            .flatten()
            .map(|t| t.dir.key.clone())
            .collect(),
    }
}

/// `Ok(None)` for an object that is gone, the error for any other failure.
fn present<T>(r: Result<T, bf_storage::Error>) -> Result<Option<T>, ApiError> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(bf_storage::Error::NotFound) => Ok(None),
        Err(e) => Err(storage_error(e)),
    }
}

/// `Ok(None)` when the WAL object is gone, the error for any other failure.
fn present_wal<T>(r: Result<T, bf_wal::Error>) -> Result<Option<T>, ApiError> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(bf_wal::Error::Storage(bf_storage::Error::NotFound)) => Ok(None),
        Err(e) => Err(crate::log_error(e)),
    }
}

/// Whether a branch of `ns` was pinned after `since`; `None` if a pin vanished while it was read
/// (the namespace is changing: do not adopt). A pin cannot make a tier wrong, but an adopted tier
/// should be one a branch taken meanwhile could not have seen the source change for.
async fn branched_since(
    store: &Storage,
    ns: &str,
    since: chrono::DateTime<chrono::Utc>,
) -> Result<Option<bool>, ApiError> {
    #[derive(serde::Deserialize)]
    struct Pin {
        source_namespace: String,
    }
    for object in store.list("ns/").await.map_err(storage_error)? {
        if !object.key.contains("/branch-pins/") || object.last_modified < since {
            continue;
        }
        let Some(bytes) = present(store.get(&object.key).await)? else {
            return Ok(None);
        };
        if serde_json::from_slice::<Pin>(&bytes).is_ok_and(|pin| pin.source_namespace == ns) {
            return Ok(Some(true));
        }
    }
    Ok(Some(false))
}

/// The keys of builds finished and still adoptable that GC must keep: each record, and every
/// object it names. A fresh record that cannot be read fails closed, as build records do; a
/// record of another version is stale after [`WINDOW`], like every record, and then neither
/// protects nor blocks anything.
pub(crate) async fn protected(store: &Storage, ns: &str) -> Result<Vec<String>, ApiError> {
    let fresh = chrono::Utc::now()
        - chrono::Duration::from_std(WINDOW).unwrap_or(chrono::Duration::hours(1));
    let mut out = Vec::new();
    let prefix = records_prefix(ns);
    for object in store
        .list(&format!("ns/{ns}/indexer/"))
        .await
        .map_err(storage_error)?
    {
        if !object.key.starts_with(&prefix) || object.last_modified <= fresh {
            continue;
        }
        // Deleted since the listing: nothing to protect.
        let Some(bytes) = present(store.get(&object.key).await)? else {
            continue;
        };
        let record: Built = serde_json::from_slice(&bytes).map_err(crate::segment::index_error)?;
        out.extend(auto_recluster::tier_keys(&record.set));
        out.push(object.key);
    }
    Ok(out)
}

/// Delete the record of build `id`.
pub(crate) async fn forget(store: &Storage, ns: &str, id: &str) {
    if let Err(e) = store.delete(&record_key(ns, id)).await {
        tracing::warn!(error = %e, "recluster: adoption record not deleted");
    }
}

fn reject(ns: &str, reason: &'static str) {
    tracing::info!(
        namespace = ns,
        reason,
        "recluster: finished build not adopted"
    );
    metrics::counter!("blowfish_recluster_adoptions_total", "outcome" => reason).increment(1);
}

/// Keeps an adopted tier's objects safe from GC until its install has an outcome, the way a live
/// build's refreshed record does: a build record naming every object, rewritten every
/// [`auto_recluster::RECORD_INTERVAL`]. Without it the record the tier was adopted from stops
/// protecting at [`WINDOW`], and an install deferred past that would leave the manifest pointing
/// at reclaimed objects.
pub(crate) struct Hold {
    store: Storage,
    ns: String,
    /// Names this hold's records, so two holds of one build never share or delete each other's.
    prefix: String,
    task: Option<JoinHandle<()>>,
}
impl Hold {
    pub(crate) async fn start(store: &Storage, ns: &str, id: &str, set: &SlabSet) -> Hold {
        let hold = uuid::Uuid::new_v4().simple();
        let prefix = format!("ns/{ns}/indexer/build-{id}-hold{hold}-");
        let record = auto_recluster::BuildRecord {
            prefix: format!("ns/{ns}/slabs/slab-{id}-"),
            started_at: chrono::Utc::now(),
            references: auto_recluster::tier_keys(set),
        };
        let body = serde_json::to_vec(&record).unwrap_or_default();
        // The first record before the caller stages the tier. If it cannot be written, the
        // record being adopted still protects the tier for the rest of its window.
        if let Err(e) = store
            .create(&format!("{prefix}000000.json"), body.clone())
            .await
        {
            tracing::warn!(error = %e, "recluster: adopted build record not written");
        }
        let task = tokio::spawn({
            let (store, prefix) = (store.clone(), prefix.clone());
            async move {
                for n in 1..=u64::MAX {
                    tokio::time::sleep(auto_recluster::RECORD_INTERVAL).await;
                    if let Err(e) = store
                        .create(&format!("{prefix}{n:06}.json"), body.clone())
                        .await
                    {
                        tracing::warn!(error = %e, "recluster: adopted build record not refreshed");
                    }
                }
            }
        });
        Hold {
            store: store.clone(),
            ns: ns.to_string(),
            prefix,
            task: Some(task),
        }
    }

    /// Stop refreshing and delete this hold's records.
    pub(crate) async fn release(mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
            let _ = task.await;
        }
        match self.store.list(&format!("ns/{}/indexer/", self.ns)).await {
            Ok(objects) => {
                for object in objects.iter().filter(|o| o.key.starts_with(&self.prefix)) {
                    if let Err(e) = self.store.delete(&object.key).await {
                        tracing::warn!(error = %e, "recluster: adopted build record not deleted");
                    }
                }
            }
            Err(e) => tracing::warn!(error = %e, "recluster: adopted build records not listed"),
        }
    }
}
impl Drop for Hold {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// A finished tier staged for installation, from staging until its outcome. Dropping it (a
/// cancelled caller) withdraws the staged tier if no other task waits on it, so a tier is never
/// left installable without a [`Hold`] or a waiter.
struct Adoption {
    engine: Engine,
    ns: String,
    id: String,
    kind: auto_recluster::Kind,
    dir: String,
    /// How long ago the record was written.
    age: Duration,
    hold: Option<Hold>,
}
impl Adoption {
    /// Hold the tier's objects, then stage it. The tier's wait is capped at what remains of its
    /// [`WINDOW`]: `Pending` counts its age from the record's creation.
    async fn begin(
        engine: &Engine,
        ns: &str,
        id: &str,
        record: Built,
    ) -> (Adoption, tokio::sync::watch::Receiver<Option<bool>>) {
        let kind = if record.delta {
            auto_recluster::Kind::Delta
        } else {
            auto_recluster::Kind::Base
        };
        let hold = Hold::start(&engine.0.store, ns, id, &record.set).await;
        let age = (chrono::Utc::now() - record.created_at)
            .to_std()
            .unwrap_or_default();
        let adoption = Adoption {
            engine: engine.clone(),
            ns: ns.to_string(),
            id: id.to_string(),
            kind,
            dir: record.set.dir.key.clone(),
            age,
            hold: Some(hold),
        };
        let rx = engine
            .0
            .jobs
            .stage(ns, &record.attribute, record.set, kind, age);
        (adoption, rx)
    }

    /// Wait for the outcome, then release the hold and the record. A tier another task staged
    /// meanwhile (a foreground recluster that found the same record) keeps its record.
    async fn wait(
        mut self,
        rx: tokio::sync::watch::Receiver<Option<bool>>,
        drive: bool,
    ) -> Result<bool, ApiError> {
        let limit = auto_recluster::INSTALL_TIMEOUT.saturating_sub(self.age);
        let result = self.engine.wait_installed(&self.ns, rx, drive, limit).await;
        let installed = result.as_ref().is_ok_and(|installed| *installed);
        let jobs = &self.engine.0.jobs;
        if !installed {
            jobs.withdraw_unwatched(&self.ns, self.kind, &self.dir);
        }
        if let Some(hold) = self.hold.take() {
            hold.release().await;
        }
        if installed || !jobs.is_staged(&self.ns, self.kind, &self.dir) {
            forget(&self.engine.0.store, &self.ns, &self.id).await;
        }
        result
    }
}
impl Drop for Adoption {
    fn drop(&mut self) {
        if self.hold.is_some() {
            // Cancelled before an outcome: the hold stops with it, so the tier must not outlive it.
            self.engine
                .0
                .jobs
                .withdraw_unwatched(&self.ns, self.kind, &self.dir);
        }
    }
}

impl Engine {
    /// Record the finished tier `set` (built by job `id` from `manifest`'s segments) so a restart
    /// can adopt it. Best effort: without a record, a restart rebuilds, as before.
    pub(crate) async fn record_built(
        &self,
        ns: &str,
        id: &str,
        target: &auto_recluster::Target,
        opts: &recluster::ReclusterOptions,
        report: &recluster::ReclusterReport,
        set: &SlabSet,
    ) {
        let result: Result<(), ApiError> = async {
            let store = &self.0.store;
            let attr = opts.attribute.as_str();
            let wal = Wal::new(store.clone(), ns).map_err(crate::log_error)?;
            // The head first: a write between the two reads only makes a restart reject.
            let wal_head = wal.head().await.map_err(crate::log_error)?;
            let (_, manifest) = wal
                .latest_manifest()
                .await
                .map_err(crate::log_error)?
                .ok_or_else(|| ApiError::new(404, "namespace has no checkpoint"))?;
            let objects = checksums(store, set).await.map_err(|bad| match bad {
                Bad::Transient(e) => e,
                Bad::Unusable => ApiError::new(409, "a built object is missing"),
            })?;
            let record = Built {
                version: VERSION,
                options: Some(opts.into()),
                cluster_rows: report.cluster_rows,
                clusters: report.clusters,
                created_at: chrono::Utc::now(),
                attribute: attr.to_string(),
                delta: target.kind == auto_recluster::Kind::Delta,
                source: source(&manifest, attr, wal_head),
                set: set.clone(),
                objects,
            };
            let body = serde_json::to_vec(&record).map_err(crate::segment::index_error)?;
            store
                .create(&record_key(ns, id), body)
                .await
                .map_err(storage_error)?;
            Ok(())
        }
        .await;
        if let Err(e) = result {
            tracing::warn!(error = %e, "recluster: adoption record not written");
        }
    }

    /// Adopt a finished build of `target`'s kind and `attr` left by an earlier run, if one is
    /// still valid, and install it. With `opts` (a foreground recluster), only a build with
    /// exactly those settings is adopted. `Ok(None)` means nothing was adopted: the caller builds.
    /// A storage failure while checking is not an error here: the check is skipped and the
    /// caller builds.
    // Boxed with an explicit `Send`, as `build_tier` is: rustc cannot infer it for the spawned job.
    pub(crate) fn adopt_built<'a>(
        &'a self,
        ns: &'a str,
        target: &'a auto_recluster::Target,
        attr: &'a str,
        opts: Option<&'a recluster::ReclusterOptions>,
        drive: bool,
    ) -> futures::future::BoxFuture<'a, Result<Option<recluster::ReclusterReport>, ApiError>> {
        Box::pin(async move {
            let started = std::time::Instant::now();
            let want = Want {
                attr,
                delta: target.kind == auto_recluster::Kind::Delta,
                options: opts.map(Options::from),
            };
            let found = match self.find_valid(ns, Some(want)).await {
                Ok(found) => found,
                Err(e) => {
                    tracing::warn!(error = %e, "recluster: finished builds not checked");
                    return Ok(None);
                }
            };
            let Some((id, record)) = found else {
                return Ok(None);
            };
            let report = recluster::ReclusterReport {
                rows: record.set.rows(),
                cluster_rows: record.cluster_rows,
                slabs: record.set.slabs.len(),
                clusters: record.clusters,
                directory_bytes: record.set.dir.size,
                seconds: 0.0,
            };
            let (adoption, rx) = Adoption::begin(self, ns, &id, record).await;
            let installed = adoption.wait(rx, drive).await?;
            if !installed {
                reject(ns, "not_installed");
                return Ok(None);
            }
            metrics::counter!("blowfish_recluster_adoptions_total", "outcome" => "adopted")
                .increment(1);
            metrics::counter!("blowfish_recluster_rows_total").increment(report.rows);
            Ok(Some(recluster::ReclusterReport {
                seconds: started.elapsed().as_secs_f64(),
                ..report
            }))
        })
    }

    /// Before a namespace's first index pass in this process, stage a valid finished build for the
    /// indexer to install. Staging protects its segments from the pass's compaction, which would
    /// otherwise change the source: a bulk load's last compaction is often still pending when a
    /// server dies, and a restart would run it before the recluster trigger could adopt.
    /// Returns whether to stop trying: `false` retries on the next pass.
    pub(crate) fn adopt_early<'a>(&'a self, ns: &'a str) -> futures::future::BoxFuture<'a, bool> {
        Box::pin(async move {
            let result: Result<bool, ApiError> = async {
                let wal = Wal::new(self.0.store.clone(), ns).map_err(crate::log_error)?;
                let Some((_, manifest)) = wal.latest_manifest().await.map_err(crate::log_error)?
                else {
                    return Ok(true);
                };
                // Only the lease holder builds, so only it adopts. A killed server's lease lasts
                // a little longer: try again on the next pass.
                if let Some(lease) = wal
                    .indexer_lease(manifest.indexer_epoch)
                    .await
                    .map_err(crate::log_error)?
                    && lease.owner != self.0.owner
                    && lease.expires_at > chrono::Utc::now()
                {
                    return Ok(false);
                }
                let Some((id, record)) = self.find_valid(ns, None).await? else {
                    return Ok(true);
                };
                let (adoption, rx) = Adoption::begin(self, ns, &id, record).await;
                // The record goes once the tier is installed or dropped.
                let ns = ns.to_string();
                tokio::spawn(async move {
                    if adoption.wait(rx, false).await.unwrap_or(false) {
                        tracing::info!(namespace = ns.as_str(), "recluster: tier installed (adopted)");
                        metrics::counter!("blowfish_recluster_adoptions_total", "outcome" => "adopted")
                            .increment(1);
                    }
                });
                Ok(true)
            }
            .await;
            result.unwrap_or_else(|e| {
                tracing::warn!(error = %e, "recluster: finished builds not checked");
                false
            })
        })
    }

    /// The newest record of a finished build that is still valid (and, with `want`, of that
    /// attribute, kind, and options). Records that fail a check are deleted. A record or object
    /// that vanishes while being checked is not adopted (the caller builds); a storage error that
    /// says nothing about the build is returned, and deletes nothing.
    async fn find_valid(
        &self,
        ns: &str,
        want: Option<Want<'_>>,
    ) -> Result<Option<(String, Built)>, ApiError> {
        let store = &self.0.store;
        let prefix = records_prefix(ns);
        let mut records: Vec<_> = store
            .list(&format!("ns/{ns}/indexer/"))
            .await
            .map_err(storage_error)?
            .into_iter()
            .filter(|o| o.key.starts_with(&prefix))
            .collect();
        if records.is_empty() {
            return Ok(None);
        }
        records.sort_by_key(|o| std::cmp::Reverse(o.last_modified));
        let wal = Wal::new(store.clone(), ns).map_err(crate::log_error)?;
        for object in records {
            let id = object
                .key
                .strip_prefix(&prefix)
                .and_then(|s| s.strip_suffix(".json"))
                .unwrap_or_default()
                .to_string();
            let age = chrono::Utc::now() - object.last_modified;
            if age.to_std().is_ok_and(|age| age > WINDOW) {
                forget(store, ns, &id).await;
                reject(ns, "stale");
                continue;
            }
            // Deleted since the listing (installed or dropped by another task): not adoptable.
            let Some(bytes) = present(store.get(&object.key).await)? else {
                continue;
            };
            let record: Built = match serde_json::from_slice(&bytes) {
                Ok(r) => r,
                Err(_) => {
                    forget(store, ns, &id).await;
                    reject(ns, "unreadable");
                    continue;
                }
            };
            if record.version != VERSION {
                // Another binary's record: leave it, and GC reclaims it once stale.
                continue;
            }
            // Read the source after the record, so a change since then is seen.
            let Some(wal_head) = present_wal(wal.head().await)? else {
                return Ok(None);
            };
            let Some(Some((_, manifest))) = present_wal(wal.latest_manifest().await)? else {
                return Ok(None);
            };
            if record.source != source(&manifest, &record.attribute, wal_head) {
                forget(store, ns, &id).await;
                reject(ns, "source_changed");
                continue;
            }
            if want.as_ref().is_some_and(|w| {
                record.attribute != w.attr
                    || record.delta != w.delta
                    || w.options.is_some_and(|o| record.options != Some(o))
            }) {
                continue;
            }
            match branched_since(store, ns, record.created_at).await? {
                Some(false) => {}
                Some(true) => {
                    forget(store, ns, &id).await;
                    reject(ns, "branched");
                    continue;
                }
                None => continue,
            }
            match checksums(store, &record.set).await {
                Ok(now) => {
                    let same = now.len() == record.objects.len()
                        && now
                            .iter()
                            .zip(&record.objects)
                            .all(|(a, b)| a.key == b.key && a.size == b.size && a.crc == b.crc);
                    if !same {
                        forget(store, ns, &id).await;
                        reject(ns, "corrupt");
                        continue;
                    }
                }
                Err(Bad::Unusable) => {
                    tracing::info!("recluster: a finished build's object is gone or changed");
                    forget(store, ns, &id).await;
                    reject(ns, "missing");
                    continue;
                }
                // Says nothing about the objects: the record stays for the next try.
                Err(Bad::Transient(e)) => return Err(e),
            }
            tracing::info!(
                namespace = ns,
                slabs = record.set.slabs.len(),
                "recluster: adopting a finished build"
            );
            return Ok(Some((id, record)));
        }
        Ok(None)
    }
}

/// What the caller needs of a record.
struct Want<'a> {
    attr: &'a str,
    delta: bool,
    /// Set by a foreground recluster: the settings the build must have run with.
    options: Option<Options>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    async fn engine() -> Engine {
        let store = Storage::from_backend(
            std::sync::Arc::new(object_store::memory::InMemory::new()),
            object_store::path::Path::default(),
            false,
            false,
        )
        .await
        .unwrap();
        Engine::with_config(
            store,
            crate::EngineConfig {
                indexing: false,
                ..Default::default()
            },
        )
    }

    fn set(dir: &str) -> SlabSet {
        serde_json::from_value(json!({
            "covered": [], "slabs": [],
            "dir": {"key": dir, "size": 0, "metadata_len": 0},
        }))
        .unwrap()
    }

    fn record(set: SlabSet) -> Built {
        Built {
            version: VERSION,
            options: None,
            cluster_rows: 0,
            clusters: 0,
            created_at: chrono::Utc::now(),
            attribute: "vector".into(),
            delta: false,
            source: Source {
                wal_head: 0,
                indexed_through: 0,
                segments: vec![],
                tiers: vec![],
            },
            set,
            objects: vec![],
        }
    }

    async fn keys(store: &Storage, needle: &str) -> Vec<String> {
        store
            .list("ns/t/indexer/")
            .await
            .unwrap()
            .into_iter()
            .map(|o| o.key)
            .filter(|k| k.contains(needle))
            .collect()
    }

    #[test]
    fn only_a_missing_object_makes_a_build_unusable() {
        assert!(matches!(bad(bf_storage::Error::NotFound), Bad::Unusable));
        assert!(matches!(
            bad(bf_storage::Error::Config("invalid object range")),
            Bad::Unusable
        ));
        let io = std::io::Error::other("reset");
        assert!(matches!(bad(bf_storage::Error::Io(io)), Bad::Transient(_)));
        assert!(
            present(Err::<(), _>(bf_storage::Error::NotFound))
                .unwrap()
                .is_none()
        );
        assert!(
            present(Err::<(), _>(bf_storage::Error::Io(std::io::Error::other(
                "x"
            ))))
            .is_err()
        );
        assert!(
            present_wal(Err::<(), _>(bf_wal::Error::Storage(
                bf_storage::Error::NotFound
            )))
            .unwrap()
            .is_none()
        );
    }

    /// Objects over [`WHOLE`] are checked by their edges, with sizes that exclude the storage
    /// header: the checksum must accept the recorded size and reject a truncated object.
    #[tokio::test]
    async fn a_large_object_is_checked_by_its_logical_size() {
        let engine = engine().await;
        let store = &engine.0.store;
        let body = vec![7u8; (2 << 20) + 5];
        store.create("ns/t/slabs/big", body.clone()).await.unwrap();
        let file = |size: u64| -> SegmentFile {
            serde_json::from_value(
                json!({"key": "ns/t/slabs/big", "size": size, "metadata_len": 0}),
            )
            .unwrap()
        };
        let checked = checksum(store, &file(body.len() as u64)).await.unwrap();
        assert_eq!(checked.size, body.len() as u64);
        let longer = checksum(store, &file(body.len() as u64 + 100)).await;
        assert!(matches!(longer, Err(Bad::Unusable)));
    }

    /// The same record adopted by two tasks (the background indexer's early adoption, then a
    /// foreground recluster that does not look at what is already staged): the first task's
    /// tier is superseded, and it must not delete the record or hold the second still needs.
    #[tokio::test]
    async fn a_superseded_adoption_leaves_the_record_and_hold_to_the_task_that_replaced_it() {
        let engine = engine().await;
        let store = engine.0.store.clone();
        store
            .create(&record_key("t", "r"), b"{}".to_vec())
            .await
            .unwrap();
        let (first, rx1) = Adoption::begin(&engine, "t", "r", record(set("d"))).await;
        let (second, rx2) = Adoption::begin(&engine, "t", "r", record(set("d"))).await;
        assert_eq!(keys(&store, "-hold").await.len(), 2);
        assert!(
            engine
                .0
                .jobs
                .is_staged("t", auto_recluster::Kind::Base, "d")
        );
        // The first task learns its tier was superseded.
        assert!(!first.wait(rx1, false).await.unwrap());
        assert!(
            engine
                .0
                .jobs
                .is_staged("t", auto_recluster::Kind::Base, "d")
        );
        assert_eq!(keys(&store, "/built-r").await.len(), 1, "the record stays");
        assert_eq!(
            keys(&store, "-hold").await.len(),
            1,
            "the second hold stays"
        );
        // The second is dropped by its waiter's cancellation: nothing is left installable.
        drop(rx2);
        drop(second);
        assert!(
            !engine
                .0
                .jobs
                .is_staged("t", auto_recluster::Kind::Base, "d")
        );
    }

    /// An adopted tier's wait ends when its record's window would, and the tier is withdrawn so a
    /// later pass cannot install it unprotected.
    #[tokio::test]
    async fn an_adopted_tier_is_withdrawn_when_its_window_runs_out() {
        let engine = engine().await;
        let store = engine.0.store.clone();
        let mut old = record(set("d"));
        old.created_at = chrono::Utc::now() - chrono::Duration::milliseconds(3_599_000);
        let (adoption, rx) = Adoption::begin(&engine, "t", "r", old).await;
        let waited = std::time::Instant::now();
        assert!(!adoption.wait(rx, false).await.unwrap());
        // About a second remained, not the full install timeout.
        assert!(
            waited.elapsed() < Duration::from_secs(30),
            "{:?}",
            waited.elapsed()
        );
        assert!(
            !engine
                .0
                .jobs
                .is_staged("t", auto_recluster::Kind::Base, "d")
        );
        assert!(keys(&store, "-hold").await.is_empty());
    }

    #[tokio::test]
    async fn gc_fails_closed_on_a_fresh_unreadable_record_and_protects_a_readable_one() {
        let engine = engine().await;
        let store = engine.0.store.clone();
        let body = serde_json::to_vec(&record(set("d"))).unwrap();
        store.create(&record_key("t", "ok"), body).await.unwrap();
        let kept = protected(&store, "t").await.unwrap();
        assert!(kept.contains(&"d".to_string()));
        store
            .create(&record_key("t", "bad"), b"{\"version\": 9}".to_vec())
            .await
            .unwrap();
        assert!(protected(&store, "t").await.is_err());
    }
}
