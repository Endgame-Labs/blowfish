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
//! the objects it names ([`protected`]). The record is deleted when its tier is installed or
//! dropped.
//!
//! Exclusion between nodes is the one builds already have: only the indexer lease holder builds,
//! and a duplicate install of the same tier is idempotent under the fenced publication.
use crate::{Engine, auto_recluster, recluster, storage_error};
use bf_storage::Storage;
use bf_types::ApiError;
use bf_wal::{Manifest, SegmentFile, SlabSet, Wal};
use std::time::Duration;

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

#[derive(serde::Serialize, serde::Deserialize)]
struct Built {
    version: u32,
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

/// The checksum of an object's recorded edges, or why it cannot be read as recorded.
async fn checksum(store: &Storage, file: &SegmentFile) -> Result<Checked, ApiError> {
    let size = file.size;
    let bytes = if size <= WHOLE {
        let all = store.get(&file.key).await.map_err(storage_error)?;
        if all.len() as u64 != size {
            return Err(ApiError::new(409, "object size changed"));
        }
        all
    } else {
        // A range past the end is an error, so a truncated object fails here.
        let head = store
            .get_range(&file.key, 0..EDGE)
            .await
            .map_err(storage_error)?;
        let tail = store
            .get_range(&file.key, size - EDGE..size)
            .await
            .map_err(storage_error)?;
        [head, tail].concat().into()
    };
    Ok(Checked {
        key: file.key.clone(),
        size,
        crc: crc32fast::hash(&bytes),
    })
}

async fn checksums(store: &Storage, set: &SlabSet) -> Result<Vec<Checked>, ApiError> {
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

/// Whether a branch of `ns` was pinned after `since`. A pin cannot make a tier wrong, but an
/// adopted tier should be one a branch taken meanwhile could not have seen the source change for.
async fn branched_since(
    store: &Storage,
    ns: &str,
    since: chrono::DateTime<chrono::Utc>,
) -> Result<bool, ApiError> {
    #[derive(serde::Deserialize)]
    struct Pin {
        source_namespace: String,
    }
    for object in store.list("ns/").await.map_err(storage_error)? {
        if !object.key.contains("/branch-pins/") || object.last_modified < since {
            continue;
        }
        let bytes = store.get(&object.key).await.map_err(storage_error)?;
        if serde_json::from_slice::<Pin>(&bytes).is_ok_and(|pin| pin.source_namespace == ns) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The keys of builds finished and still adoptable that GC must keep: each record, and every
/// object it names. A fresh record that cannot be read fails closed, as build records do.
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
        let bytes = store.get(&object.key).await.map_err(storage_error)?;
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

impl Engine {
    /// Record the finished tier `set` (built by job `id` from `manifest`'s segments) so a restart
    /// can adopt it. Best effort: without a record, a restart rebuilds, as before.
    pub(crate) async fn record_built(
        &self,
        ns: &str,
        id: &str,
        target: &auto_recluster::Target,
        attr: &str,
        set: &SlabSet,
    ) {
        let result: Result<(), ApiError> = async {
            let store = &self.0.store;
            let wal = Wal::new(store.clone(), ns).map_err(crate::log_error)?;
            // The head first: a write between the two reads only makes a restart reject.
            let wal_head = wal.head().await.map_err(crate::log_error)?;
            let (_, manifest) = wal
                .latest_manifest()
                .await
                .map_err(crate::log_error)?
                .ok_or_else(|| ApiError::new(404, "namespace has no checkpoint"))?;
            let record = Built {
                version: VERSION,
                created_at: chrono::Utc::now(),
                attribute: attr.to_string(),
                delta: target.kind == auto_recluster::Kind::Delta,
                source: source(&manifest, attr, wal_head),
                set: set.clone(),
                objects: checksums(store, set).await?,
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
    /// still valid, and install it. `Ok(None)` means nothing was adopted: the caller builds.
    // Boxed with an explicit `Send`, as `build_tier` is: rustc cannot infer it for the spawned job.
    pub(crate) fn adopt_built<'a>(
        &'a self,
        ns: &'a str,
        target: &'a auto_recluster::Target,
        attr: &'a str,
        drive: bool,
    ) -> futures::future::BoxFuture<'a, Result<Option<recluster::ReclusterReport>, ApiError>> {
        Box::pin(async move {
            let started = std::time::Instant::now();
            let want = (attr, target.kind == auto_recluster::Kind::Delta);
            let Some((id, record)) = self.find_valid(ns, Some(want)).await? else {
                return Ok(None);
            };
            let report = recluster::ReclusterReport {
                rows: record.set.rows(),
                cluster_rows: 0,
                slabs: record.set.slabs.len(),
                clusters: 0,
                directory_bytes: record.set.dir.size,
                seconds: 0.0,
            };
            let installed = self
                .install_adopted(ns, attr, record.set, target.kind, drive)
                .await?;
            forget(&self.0.store, ns, &id).await;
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
                let kind = if record.delta {
                    auto_recluster::Kind::Delta
                } else {
                    auto_recluster::Kind::Base
                };
                let rx = self.stage_adopted(ns, &record.attribute, record.set, kind);
                // The record goes once the tier is installed or dropped.
                let (engine, ns) = (self.clone(), ns.to_string());
                tokio::spawn(async move {
                    let installed = engine.wait_installed(&ns, rx, false).await;
                    forget(&engine.0.store, &ns, &id).await;
                    if installed.unwrap_or(false) {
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
    /// attribute and kind). Invalid records are deleted.
    async fn find_valid(
        &self,
        ns: &str,
        want: Option<(&str, bool)>,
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
            let record: Built =
                match serde_json::from_slice(&store.get(&object.key).await.map_err(storage_error)?)
                {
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
            let wal_head = wal.head().await.map_err(crate::log_error)?;
            let Some((_, manifest)) = wal.latest_manifest().await.map_err(crate::log_error)? else {
                return Ok(None);
            };
            if record.source != source(&manifest, &record.attribute, wal_head) {
                forget(store, ns, &id).await;
                reject(ns, "source_changed");
                continue;
            }
            if want.is_some_and(|(attr, delta)| record.attribute != attr || record.delta != delta) {
                continue;
            }
            if branched_since(store, ns, record.created_at).await? {
                forget(store, ns, &id).await;
                reject(ns, "branched");
                continue;
            }
            match checksums(store, &record.set).await {
                Ok(now) if now.len() == record.objects.len() => {
                    let same = now
                        .iter()
                        .zip(&record.objects)
                        .all(|(a, b)| a.key == b.key && a.size == b.size && a.crc == b.crc);
                    if !same {
                        forget(store, ns, &id).await;
                        reject(ns, "corrupt");
                        continue;
                    }
                }
                Ok(_) => {
                    forget(store, ns, &id).await;
                    reject(ns, "corrupt");
                    continue;
                }
                Err(e) => {
                    tracing::info!(error = %e, "recluster: a finished build's object is unreadable");
                    forget(store, ns, &id).await;
                    reject(ns, "missing");
                    continue;
                }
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
