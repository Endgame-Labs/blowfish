//! Engine-owned, disposable warm graphs. Stored IVF remains the fallback and source of truth.
use crate::{Engine, NamespaceState, lineage::Placement, read_cache, segment};
use bf_storage::Storage;
use bf_types::{ApiError, DistanceMetric, Document, Id, IdRef, QueryRequest, RankBy};
use bf_vector::{
    CosineQuery, Index, RoaringBitmap, VectorType,
    warm_graph::{HotCancellation, HotGraph, HotGraphBuilder, HotScanRows, HotScratch},
};
use bf_wal::{SlabSet, Wal};
use futures::StreamExt;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
/// How long a tier must have been queried before its graph is built, unless the work it has cost
/// already says to build sooner (see [`SPEND_SHARE`]).
const DWELL: Duration = Duration::from_secs(600);
/// The shortest dwell, however hot the tier: a burst shorter than this never starts a build.
const MIN_DWELL: Duration = Duration::from_secs(60);
/// A tier whose queries have already cost this share of its build's estimated CPU (see
/// [`BUILD_COST_PRIOR`]) has earned the graph without waiting out [`DWELL`] (Round F2). The wait protects against
/// building for a burst, and a burst that has spent a quarter of the build is already most of the way
/// to paying for it; the forecast gate still has to clear. A 1,000,000-row tier under 800 queries a
/// second of 2.4 ms each spends that in about 2 minutes instead of 10, and a quiet tier still waits the
/// full dwell.
const SPEND_SHARE: f64 = 0.25;
/// The memory of the demand rate, in seconds: [`Heat::rate`] is an exponentially weighted average over it.
const RATE_WINDOW: f64 = 900.;
/// CPU seconds one row costs a graph build at [`BUILD_COST_DIMS`] dimensions until this process has
/// measured a build of that namespace and attribute (Round GH1). The recorded builds, both at 1,024
/// dimensions, cost 0.00028 (2.68M rows, 752 CPU-s) and 0.00039 (1M rows, 393 CPU-s) per row, source
/// reads included; this is the lower one, rounded up. A build's cost is a distance count times the
/// vector's width, so the estimate scales with the dimensions (the prior at 3,072 dimensions is three
/// times this, where a flat figure was three times too low) and a measurement is kept per
/// namespace and attribute, not per process: a cheap 128-dimension build of one namespace must not
/// set the estimate of a 1,024-dimension one. Both figures are CPU per row per dimension inside.
const BUILD_COST_PRIOR: f64 = 0.0003;
/// The width [`BUILD_COST_PRIOR`] was measured at.
const BUILD_COST_DIMS: f64 = 1024.;
/// How far below the prior a measured per-row-per-dimension cost may be believed. The payback
/// forecast asks for twice the estimate (`FORECAST_MARGIN`), so an estimate at half the prior still
/// pays back about once at the prior's real cost and no lower; one cheap build (a small tier whose
/// graph is mostly cache hits) cannot take the gate under that.
const BUILD_COST_FLOOR: f64 = BUILD_COST_PRIOR / FORECAST_MARGIN;
/// How many times its estimated cost a build's forecast saving must be to start it.
const FORECAST_MARGIN: f64 = 2.;
const IDLE: Duration = Duration::from_secs(1800);
const RETRY: Duration = Duration::from_secs(1800);
/// How soon a tier that found the one build slot busy (or a recluster running) asks again. Not a
/// failure: another tier's build, or a recluster, holds the slot, and this one only waits its turn.
const BUSY_RETRY: Duration = Duration::from_secs(20);
/// Exact-rerank shortlist for the largest request the original graph path served.
const RERANK: usize = 30;
/// The largest `k + offset` the graph serves; larger requests use the IVF tier.
const MAX_K: usize = 256;
/// The largest `k` the filtered code scan serves (its shortlist and screen were measured to 100).
const SCAN_MAX_K: usize = 100;

/// Beam width and exact-rerank shortlist for a request of `k` rows, given the calibrated beam.
///
/// Up to [`RERANK`] rows nothing changes. Beyond that the shortlist is 1.5 x `k` and the beam
/// 2 x `k` (never below the calibrated beam). Round G8 measured on NQ at `k` 100 with degree 32:
/// beam 256 with shortlist 150 matches the IVF tier's recall@100 (0.9533 against 0.9523) at about
/// 1/17 of its cost, and a shortlist beyond 1.5 x `k` adds no recall because the beam bounds the
/// candidates. Round G46 moved the graph to degree 48, which reaches the same recall@100 at a beam
/// 0.8 times as wide: on the shipped builds R32 at beam 256 reads recall@100 0.9588 and 0.9570, and
/// R48 reads 0.9558 and 0.9564 at 175, 0.9628 and 0.9623 at 200, so the beam is 200 at `k` 100.
fn plan(k: usize, calibrated: usize) -> (usize, usize) {
    if k <= RERANK {
        return (calibrated, RERANK);
    }
    (calibrated.max(k * 2), (k * 3).div_ceil(2))
}
/// The query a graph would answer in `q`: `q` itself, or for a multi-query (hybrid) request its
/// first approximate vector leg. That leg is a plain vector query in every respect the graph
/// cares about (its own `limit`, filters, and attribute), so heat, banking, calibration, and
/// serving treat it as one (Round HV1). Any other request is returned unchanged.
pub(crate) fn graph_leg(q: &QueryRequest) -> &QueryRequest {
    q.queries
        .iter()
        .flatten()
        .find(|leg| {
            matches!(
                leg.rank_by,
                Some(RankBy::Vector { exact: false, .. }) if leg.queries.is_none()
            )
        })
        .unwrap_or(q)
}
pub(crate) mod cost;
mod effort;
#[cfg(all(test, target_os = "macos"))]
mod nav_probe;
mod stitched;
pub(crate) use stitched::{search_ids_plan, search_plan, serves_plan};
static RESERVED: AtomicU64 = AtomicU64::new(0);
/// What one unit-test engine charges against the process-wide foreground share.
#[cfg(test)]
const TEST_ENGINE_FOREGROUND: u64 = 256 << 20;
static FOREGROUND: AtomicU64 = AtomicU64::new(0);
static CACHES: std::sync::LazyLock<Mutex<Vec<std::sync::Weak<Cache>>>> =
    std::sync::LazyLock::new(Default::default);
/// Add (or, negative, release) memory a foreground cache holds beyond its nominal budget: the
/// decoded cache's view pool, charged by what is resident.
pub(crate) fn charge_foreground(delta: i64) {
    if delta >= 0 {
        FOREGROUND.fetch_add(delta as u64, Ordering::AcqRel);
    } else {
        FOREGROUND.fetch_sub(delta.unsigned_abs(), Ordering::AcqRel);
    }
}
/// Publish the memory the graph builds have reserved and the foreground charge they plan against
/// as `blowfish_graph_memory_bytes{kind}`.
pub(crate) fn publish_gauges() {
    for (kind, bytes) in [
        ("reserved", RESERVED.load(Ordering::Acquire)),
        ("foreground", FOREGROUND.load(Ordering::Acquire)),
    ] {
        metrics::gauge!("blowfish_graph_memory_bytes", "kind" => kind).set(bytes as f64);
    }
}
struct Foreground(u64);
impl Foreground {
    fn new(bytes: u64) -> Self {
        let bytes = bytes.min(bf_alloc::memory_limit_bytes());
        // Round T2. A server has one engine, so its caches' nominal budgets are what it can
        // really hold. The unit tests of one process each build their own engines, mostly with
        // the default budgets (a quarter of memory each), and under load many are alive at once:
        // the sum reached 47 to 59 GB against a 33.6 GB limit, so `cap - foreground` was zero and
        // no test graph could ever be admitted (`test graph was never admitted`). A test engine
        // holds a few megabytes, so charge it a small fixed share instead.
        #[cfg(test)]
        let bytes = bytes.min(TEST_ENGINE_FOREGROUND);
        FOREGROUND.fetch_add(bytes, Ordering::AcqRel);
        Self(bytes)
    }
}
impl Drop for Foreground {
    fn drop(&mut self) {
        FOREGROUND.fetch_sub(self.0, Ordering::AcqRel);
    }
}
fn overcommitted() -> bool {
    overcommitted_at(
        RESERVED.load(Ordering::Acquire),
        FOREGROUND.load(Ordering::Acquire),
        bf_alloc::memory_limit_bytes(),
    )
}
/// Whether builds plus foreground caches claim more than four fifths of the memory limit.
fn overcommitted_at(reserved: u64, foreground: u64, limit: u64) -> bool {
    reserved.saturating_add(foreground) > limit.saturating_mul(4) / 5
}

/// Unit tests that need the process-global build slot, automatic-recluster flags, or the memory
/// reservations to themselves hold this exclusively; every other recluster in a test holds it
/// shared (see `Engine::recluster`), so no other test's build can starve them of admission.
#[cfg(test)]
pub(crate) static ADMISSION_GATE: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());
static BUILDING: AtomicBool = AtomicBool::new(false);
#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct Key {
    namespace: String,
    generation: chrono::DateTime<chrono::Utc>,
    attribute: String,
    tier: String,
}
/// A cache key's four parts, borrowed. [`Key`] stays the owned map key; a lookup builds a
/// [`KeyRef`] on the stack and the map compares through this trait, so the per-query lookups
/// allocate nothing. Its order is [`Key`]'s derived order (namespace, generation, attribute,
/// tier), which `BTreeMap` needs for the two forms to agree.
trait KeyView {
    fn parts(&self) -> (&str, chrono::DateTime<chrono::Utc>, &str, &str);
}
impl KeyView for Key {
    fn parts(&self) -> (&str, chrono::DateTime<chrono::Utc>, &str, &str) {
        (
            &self.namespace,
            self.generation,
            &self.attribute,
            &self.tier,
        )
    }
}
#[derive(Clone, Copy)]
struct KeyRef<'a> {
    namespace: &'a str,
    generation: chrono::DateTime<chrono::Utc>,
    attribute: &'a str,
    tier: &'a str,
}
impl<'a> KeyRef<'a> {
    fn new(ns: &'a str, state: &NamespaceState, attribute: &'a str, set: &'a SlabSet) -> Self {
        Self {
            namespace: ns,
            generation: state.created_at,
            attribute,
            tier: &set.dir.key,
        }
    }
    fn owned(&self) -> Key {
        Key {
            namespace: self.namespace.into(),
            generation: self.generation,
            attribute: self.attribute.into(),
            tier: self.tier.into(),
        }
    }
}
impl KeyView for KeyRef<'_> {
    fn parts(&self) -> (&str, chrono::DateTime<chrono::Utc>, &str, &str) {
        (self.namespace, self.generation, self.attribute, self.tier)
    }
}
impl<'a> std::borrow::Borrow<dyn KeyView + 'a> for Key {
    fn borrow(&self) -> &(dyn KeyView + 'a) {
        self
    }
}
impl PartialEq for dyn KeyView + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}
impl Eq for dyn KeyView + '_ {}
impl PartialOrd for dyn KeyView + '_ {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for dyn KeyView + '_ {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.parts().cmp(&other.parts())
    }
}
impl Key {
    #[cfg(test)]
    fn new(ns: &str, state: &NamespaceState, attribute: &str, set: &SlabSet) -> Self {
        Self {
            namespace: ns.into(),
            generation: state.created_at,
            attribute: attribute.into(),
            tier: set.dir.key.clone(),
        }
    }
}
struct Reservation(u64);
impl Reservation {
    fn new(bytes: u64, cap: u64) -> Option<Self> {
        RESERVED
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |held| {
                held.checked_add(bytes).filter(|n| *n <= cap)
            })
            .ok()
            .map(|_| Self(bytes))
    }
    /// Charge `bytes` that are already allocated, even if that passes the cap (the next admission
    /// then sees the overcommit and trims).
    fn force(bytes: u64) -> Self {
        RESERVED.fetch_add(bytes, Ordering::AcqRel);
        Self(bytes)
    }
    /// Move `bytes` of this charge into a charge of their own: the total held does not change.
    fn split(&mut self, bytes: u64) -> Self {
        let bytes = bytes.min(self.0);
        self.0 -= bytes;
        Self(bytes)
    }
    /// Charge exactly `bytes` (already allocated, so even past the cap), up or down.
    fn set(&mut self, bytes: u64) {
        if bytes >= self.0 {
            RESERVED.fetch_add(bytes - self.0, Ordering::AcqRel);
            self.0 = bytes;
        } else {
            self.shrink(bytes);
        }
    }
    fn shrink(&mut self, bytes: u64) {
        if bytes < self.0 {
            RESERVED.fetch_sub(self.0 - bytes, Ordering::AcqRel);
            self.0 = bytes;
        }
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        RESERVED.fetch_sub(self.0, Ordering::AcqRel);
    }
}
pub(crate) fn reserved_bytes() -> u64 {
    RESERVED.load(Ordering::Acquire)
}
struct BuildSlot;
impl BuildSlot {
    fn take() -> Option<Self> {
        BUILDING
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .ok()
            .map(|_| Self)
    }
}
impl Drop for BuildSlot {
    fn drop(&mut self) {
        BUILDING.store(false, Ordering::Release);
    }
}
struct Calibration {
    quality: effort::Effort,
    trial_seconds: f64,
    /// Graph CPU as a fraction of warm IVF CPU over the same query blocks, at the trial effort.
    trial_ratio: f64,
    usable: bool,
    /// The same fraction for the serving effort (0 until one is accepted). A ratio, not seconds:
    /// graph CPU timed on ordinary queries (any `top_k`, under load) compared with IVF CPU timed on
    /// calibration blocks (the sampled `top_k`, one query at a time) made a `top_k` 100 workload look
    /// like a loss against a `top_k` 10 baseline, and the graph stopped serving.
    graph_ratio: f64,
    build_seconds: f64,
    /// Whether a trial sample has included this tier since it became ready (Round G32).
    sampled: bool,
}
impl Calibration {
    /// CPU seconds a graph query saves against IVF, given the warm IVF cost.
    fn saving(&self, ivf_seconds: f64) -> f64 {
        (ivf_seconds * (1. - self.graph_ratio)).max(0.)
    }
    /// Adopt the trial's measured ratio as the serving one, when the trial effort was just accepted
    /// or this tier joined an accepted effort. A trial with no cost block yet (ratio 0) never
    /// overwrites a known ratio: that would stop a serving graph until the next block.
    fn adopt_ratio(&mut self, accepted: bool, serving: bool) {
        if self.trial_ratio > 0. && (accepted || (self.graph_ratio == 0. && serving)) {
            self.graph_ratio = self.trial_ratio;
        }
    }
    /// Whether the replay's `n`th sample should feed a cost block: every one until the current
    /// trial has its first block, then one in `COST_STRIDE`.
    fn wants_cost(&self, n: usize) -> bool {
        self.trial_ratio == 0. || n.is_multiple_of(COST_STRIDE)
    }
}
enum Locations {
    Dense(Vec<[u32; 3]>),
    Sparse(Vec<(u32, [u32; 3])>),
}
impl Locations {
    fn new(mut rows: Vec<(u32, [u32; 3])>) -> Self {
        rows.sort_unstable_by_key(|row| row.0);
        if rows.iter().enumerate().all(|(i, row)| i == row.0 as usize) {
            // Dense immutable tiers already encode the row ID in the array position. Drop
            // its redundant copy, including capacity retained by an in-place collect.
            let mut dense = rows.into_iter().map(|(_, at)| at).collect::<Vec<_>>();
            dense.shrink_to_fit();
            Self::Dense(dense)
        } else {
            Self::Sparse(rows)
        }
    }
    fn get(&self, row: u32) -> Option<[u32; 3]> {
        match self {
            Self::Dense(rows) => rows.get(row as usize).copied(),
            Self::Sparse(rows) => rows
                .binary_search_by_key(&row, |entry| entry.0)
                .ok()
                .map(|i| rows[i].1),
        }
    }
    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Dense(rows) => (rows.capacity() * 12) as u64,
            Self::Sparse(rows) => (rows.capacity() * 16) as u64,
        }
    }
}
/// The resident row-to-ID table: unsigned integers (8 bytes a row), canonical UUIDs kept as their
/// 16 bytes, or any other strings packed in one byte array with a row's start offsets. A tier of
/// mixed integer and string IDs has no table.
pub(crate) enum IdTable {
    Uint(Vec<u64>),
    Uuid(Vec<u128>),
    /// `offsets[row]..offsets[row + 1]` bounds a row's bytes in `bytes`; an empty range is a row
    /// without an ID (an ID is never empty).
    Str {
        bytes: Vec<u8>,
        offsets: Vec<u32>,
    },
}
impl IdTable {
    /// Bytes a row costs in the table's larger fixed forms: what a graph's reservation sets aside.
    const MAX_ROW_BYTES: u64 = 16;
    /// The most a packed string table may average per row (bytes and offset together): a longer
    /// table is not built, and the tier's IDs come from its documents as before.
    const MAX_STR_ROW_BYTES: u64 = 48;
    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Uint(ids) => ids.capacity() as u64 * 8,
            Self::Uuid(ids) => ids.capacity() as u64 * 16,
            Self::Str { bytes, offsets } => bytes.capacity() as u64 + offsets.capacity() as u64 * 4,
        }
    }
    /// The ID of `row`, or `None` for a row without one. A string is copied out here, for the
    /// winners only.
    fn get(&self, row: u32) -> Option<IdRef> {
        match self {
            Self::Uint(ids) => ids
                .get(row as usize)
                .filter(|id| **id != u64::MAX)
                .map(|id| IdRef::Uint(*id)),
            Self::Uuid(ids) => ids
                .get(row as usize)
                .filter(|id| **id != u128::MAX)
                .map(|id| IdRef::Uuid(*id)),
            Self::Str { bytes, offsets } => {
                let row = row as usize;
                let (start, end) = (*offsets.get(row)? as usize, *offsets.get(row + 1)? as usize);
                (start < end)
                    .then(|| std::str::from_utf8(&bytes[start..end]).ok())
                    .flatten()
                    .map(|text| IdRef::Str(text.into()))
            }
        }
    }
}
/// A walk slot, or `None` (counted as `blowfish_warm_graph_shed_total` by `site`) when every slot is taken.
fn take_slot<'a>(entry: &'a Entry, site: &'static str) -> Option<tokio::sync::SemaphorePermit<'a>> {
    match entry.slots.try_acquire() {
        Ok(permit) => Some(permit),
        Err(_) => {
            metrics::counter!("blowfish_warm_graph_shed_total", "site" => site).increment(1);
            None
        }
    }
}
struct Entry {
    graph: HotGraph,
    /// Shared with the graph that replaces this one (Round G41): the source indexes and row
    /// locations are the same objects.
    sources: Arc<Vec<Index<segment::ObjectReader>>>,
    locations: Arc<Locations>,
    scratch: Mutex<Vec<HotScratch>>,
    mask_live: Mutex<Option<(std::sync::Weak<RoaringBitmap>, usize)>>,
    scan_masks: MaskCache<ScanMask>,
    slots: tokio::sync::Semaphore,
    calibration: Mutex<Calibration>,
    _reservation: Reservation,
    installed_at: Instant,
    build_wall_seconds: f64,
    measured_cpu_seconds: f64,
    build_reservation_bytes: u64,
    phase_cpu: [AtomicU64; 3],
    searches: AtomicU64,
    pending_cost: Mutex<cost::Pending>,
    /// The unsigned ID of every tier row (`u64::MAX` where a row has none now), built once in the
    /// background by the first ID-only query. Absent when any ID is a string, and until built,
    /// queries hydrate IDs from the documents.
    ids: Arc<std::sync::OnceLock<IdTable>>,
    ids_started: Arc<std::sync::atomic::AtomicBool>,
    /// The bytes of a string ID table beyond the 16 a row the graph's reservation already holds.
    ids_extra: Arc<std::sync::OnceLock<Reservation>>,
    /// The bridges that join this graph, when it is the hub of a plan, to its delta tiers (Round
    /// G50). Derived: it goes with this entry, and one for each live plan it serves in
    /// (at most two), and a stale one is dropped when it is found, swept, or trimmed.
    stitched: Mutex<Vec<Arc<stitched::Stitched>>>,
    /// Member sets (the hub first) whose stitch was refused for good, so they are never retried:
    /// weak, so a replaced member makes its set stale and it goes.
    stitch_refused: Mutex<Vec<Vec<std::sync::Weak<Entry>>>>,
}

/// Prepared nodes and optional packed sign codes for one filter mask's filtered scan.
///
/// The cache that holds these (`MaskCache`) keys on the mask's `Arc` pointer, so it relies on a
/// mask never being changed in place: every mask must be a new `Arc`, and a mask that may be cached
/// must never be `Arc::make_mut`ed or otherwise mutated.
struct ScanMask {
    rows: HotScanRows,
    _charge: Reservation,
}
/// The row-to-ID table of a tier, its build flag, and its extra charge: the same for every graph
/// built over one tier, so the finished graph that replaces a first-pass graph keeps them (Round G41).
type IdShare = (
    Arc<std::sync::OnceLock<IdTable>>,
    Arc<std::sync::atomic::AtomicBool>,
    Arc<std::sync::OnceLock<Reservation>>,
);
impl Entry {
    /// An entry over `graph`, uncalibrated. `build_cpu` and `source_cpu` are the CPU seconds spent so
    /// far, which the usefulness test weighs a graph's savings against.
    #[allow(clippy::too_many_arguments)]
    fn new(
        graph: HotGraph,
        sources: Arc<Vec<Index<segment::ObjectReader>>>,
        locations: Arc<Locations>,
        reservation: Reservation,
        workers: usize,
        build_cpu: f64,
        source_cpu: f64,
        build_wall_seconds: f64,
        build_reservation_bytes: u64,
        (ids, ids_started, ids_extra): IdShare,
    ) -> Self {
        Self {
            graph,
            sources,
            locations,
            scratch: Mutex::new(Vec::new()),
            mask_live: Mutex::new(None),
            scan_masks: MaskCache::new(),
            slots: tokio::sync::Semaphore::new(workers),
            calibration: Mutex::new(Calibration {
                quality: effort::Effort::new(),
                trial_seconds: 0.,
                trial_ratio: 0.,
                usable: false,
                graph_ratio: 0.,
                // Include a conservative allowance for source metadata and CRC decoding.
                build_seconds: (build_cpu + source_cpu) * 1.1,
                sampled: false,
            }),
            _reservation: reservation,
            installed_at: Instant::now(),
            build_wall_seconds,
            measured_cpu_seconds: build_cpu + source_cpu,
            build_reservation_bytes,
            phase_cpu: Default::default(),
            searches: AtomicU64::new(0),
            ids,
            ids_started,
            ids_extra,
            pending_cost: Mutex::default(),
            stitched: Mutex::new(Vec::new()),
            stitch_refused: Mutex::new(Vec::new()),
        }
    }

    fn scan_mask(&self, allowed: &Arc<RoaringBitmap>) -> Option<Arc<ScanMask>> {
        self.scan_masks.get(allowed, SCAN_FALLBACK_SHARE, || {
            let bytes = allowed.len() * size_of::<u32>() as u64 + size_of::<ScanMask>() as u64;
            let cap = (bf_alloc::memory_limit_bytes().saturating_mul(4) / 5)
                .saturating_sub(FOREGROUND.load(Ordering::Acquire));
            let code_bytes = self.graph.scan_code_bytes(allowed.len());
            let (charge, pack) = if code_bytes > 0
                && let Some(charge) = Reservation::new(bytes + code_bytes, cap)
            {
                (charge, true)
            } else {
                (Reservation::new(bytes, cap)?, false)
            };
            Some(ScanMask {
                rows: self.graph.scan_rows_with_codes(allowed, pack),
                _charge: charge,
            })
        })
    }
}
/// A small cache of values derived from a filter mask, keyed by the mask's `Arc` pointer.
///
/// The lock covers only list operations, never a build: a miss releases it, builds, and inserts
/// (a rare duplicate build is dropped). A mask is admitted only when it is seen a second time, so
/// the masks that never repeat (a write stream's shadowed masks, a speculative snapshot's) cost one
/// pointer and no sort.
struct MaskCache<V> {
    inner: Mutex<MaskCacheInner<V>>,
}
struct MaskCacheInner<V> {
    /// Admitted values, least recently used first.
    values: VecDeque<(Weak<RoaringBitmap>, Arc<V>)>,
    /// Masks seen once and not yet admitted, oldest first.
    seen: VecDeque<Weak<RoaringBitmap>>,
}
/// How many masks wait for a second sighting: twice the admitted capacity
/// (`SCAN_FALLBACK_SHARE`), so a repeating mask is still remembered when as many one-off masks
/// arrive between its sightings as the cache holds. Each costs one `Weak` pointer.
const MASK_SEEN: usize = 2 * SCAN_FALLBACK_SHARE;
impl<V> MaskCache<V> {
    fn new() -> Self {
        Self {
            inner: Mutex::new(MaskCacheInner {
                values: VecDeque::new(),
                seen: VecDeque::new(),
            }),
        }
    }
    /// Drop the values and sightings of masks that no longer exist, moving the values to `dead`
    /// so the caller frees them outside the lock. Pruning first also keeps a dead entry from
    /// matching a new mask allocated at the same address.
    fn prune(inner: &mut MaskCacheInner<V>, dead: &mut Vec<Arc<V>>) {
        let mut i = 0;
        while i < inner.values.len() {
            if inner.values[i].0.strong_count() == 0 {
                dead.extend(inner.values.remove(i).map(|(_, v)| v));
            } else {
                i += 1;
            }
        }
        inner.seen.retain(|w| w.strong_count() != 0);
    }
    /// Release the charge of values whose masks are gone, for the periodic sweep: a cache nobody
    /// asks any more would otherwise keep them until its next `get`.
    fn sweep(&self) {
        let mut dead = Vec::new();
        Self::prune(
            &mut self.inner.lock().unwrap_or_else(|e| e.into_inner()),
            &mut dead,
        );
    }
    /// The value for `allowed`, holding at most `capacity` values. `None` means the caller takes
    /// the plain path: the mask is new, or `build` refused.
    fn get(
        &self,
        allowed: &Arc<RoaringBitmap>,
        capacity: usize,
        build: impl FnOnce() -> Option<V>,
    ) -> Option<Arc<V>> {
        let key = Arc::as_ptr(allowed);
        // Values of dropped masks leave on the way in, hit or miss, and are freed after the lock.
        let mut dead = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            Self::prune(&mut inner, &mut dead);
            if let Some(pos) = inner.values.iter().position(|(w, _)| w.as_ptr() == key) {
                let entry = inner.values.remove(pos).unwrap();
                let value = entry.1.clone();
                inner.values.push_back(entry);
                return Some(value);
            }
            match inner.seen.iter().position(|w| w.as_ptr() == key) {
                Some(pos) => {
                    inner.seen.remove(pos);
                }
                None => {
                    if inner.seen.len() == MASK_SEEN {
                        inner.seen.pop_front();
                    }
                    inner.seen.push_back(Arc::downgrade(allowed));
                    return None;
                }
            }
        }
        let value = Arc::new(build()?);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, existing)) = inner.values.iter().find(|(w, _)| w.as_ptr() == key) {
            return Some(existing.clone());
        }
        if inner.values.len() >= capacity {
            inner.values.pop_front();
        }
        inner
            .values
            .push_back((Arc::downgrade(allowed), value.clone()));
        Some(value)
    }
}
struct Heat {
    first: Instant,
    last: Instant,
    /// Queries per second, averaged over [`RATE_WINDOW`] from zero at `rate_since`: see [`Heat::demand`].
    rate: f64,
    /// When `rate` started counting from zero.
    rate_since: Instant,
    ivf_seconds: f64,
    /// CPU seconds the tier's queries have cost since `first` (reset with it).
    spent: f64,
    /// The effort this tier's graph last served at, or its replaced tier's: the first effort a
    /// new graph for the same vectors tries (Round G40).
    effort: Option<usize>,
    retry: Instant,
    /// A verification failed (Round G41c): the first pass's graph keeps serving, and once `retry`
    /// has passed the tier builds again although a graph is ready.
    rebuild: bool,
    building: Option<HotCancellation>,
    ready: Option<Arc<Entry>>,
}
impl Heat {
    fn new(now: Instant) -> Self {
        Self {
            first: now,
            last: now,
            rate: 0.,
            rate_since: now,
            ivf_seconds: 0.,
            spent: 0.,
            effort: None,
            retry: now,
            rebuild: false,
            building: None,
            ready: None,
        }
    }
    /// Whether the tier has been queried long enough to build: the whole dwell, or at least
    /// [`MIN_DWELL`] and queries that have cost [`SPEND_SHARE`] of the build's `estimate` (CPU seconds).
    fn dwelled(&self, now: Instant, estimate: f64) -> bool {
        let age = now.duration_since(self.first);
        age >= DWELL || (age >= MIN_DWELL && self.spent >= estimate * SPEND_SHARE)
    }
    fn rate_at(&self, now: Instant) -> f64 {
        self.rate * (-now.saturating_duration_since(self.last).as_secs_f64() / RATE_WINDOW).exp()
    }
    /// The query rate with the average's start-up bias removed. An average that starts at zero has
    /// only seen `1 - e^(-age/window)` of a steady rate after `age` seconds (6 percent at 60 s), so
    /// the raw value starves the payback forecast for the first minutes of any traffic. Dividing by
    /// that share gives the steady rate exactly, and a tier that has been quiet reads low as before
    /// because its silence is in the average. The age is never under [`MIN_DWELL`], so a burst that
    /// has run only seconds is not extrapolated from a handful of samples.
    fn demand(&self, now: Instant) -> f64 {
        let age = now
            .saturating_duration_since(self.rate_since)
            .max(MIN_DWELL)
            .as_secs_f64();
        self.rate_at(now) / (1. - (-age / RATE_WINDOW).exp())
    }
    /// CPU seconds the graph is forecast to save over the day ahead: the demand, times the
    /// IVF cost per query, times half (what a graph saves of it), times the horizon. The horizon is a
    /// day only for a rate watched for a whole [`DWELL`]; before that it grows with the age of the
    /// observation (a rate seen for 90 s is trusted for 90/600 of a day), so a burst's rate, which
    /// the start-up correction in [`Self::demand`] makes look steady, is not extrapolated as far as
    /// a sustained one. It does not stop an intense burst from building: at 90 s a burst of the
    /// recorded NQ load has spent a quarter of its build and is indistinguishable from the start of
    /// sustained load, and starting then is the point of Round GH1. What bounds the loss to a
    /// burst that stops is [`SPEND_SHARE`]: the build costs at most four times what the burst spent.
    fn forecast(&self, now: Instant) -> f64 {
        let age = now.saturating_duration_since(self.rate_since);
        let trust = (age.as_secs_f64() / DWELL.as_secs_f64()).min(1.);
        self.demand(now) * 86400. * trust * self.ivf_seconds * 0.5
    }
    /// The gate: whether a build of `estimate` CPU seconds starts now. [`Cache::observe`] asks it
    /// after every query, and the replay tests ask it the same way.
    fn should_build(&self, now: Instant, estimate: f64) -> bool {
        !((self.ready.is_some() && !self.rebuild)
            || self.building.is_some()
            || now < self.retry
            || !self.dwelled(now, estimate))
            && self.forecast(now) >= FORECAST_MARGIN * estimate
    }
    fn observe(&mut self, now: Instant, seconds: f64) {
        // Concurrent completions can reach the cache lock out of timestamp order.
        let now = now.max(self.last);
        let dt = now.duration_since(self.last).as_secs_f64();
        if dt > 60. {
            // A gap ends the burst: the rate starts counting again from zero, with its age.
            self.first = now;
            self.spent = 0.;
            self.rate = 0.;
            self.rate_since = now;
        }
        self.spent += seconds;
        self.rate = self.rate_at(now) + 1. / RATE_WINDOW;
        self.ivf_seconds = if self.ivf_seconds == 0. {
            seconds
        } else {
            self.ivf_seconds * 0.99 + seconds * 0.01
        };
        self.last = now;
    }
}
/// The demand a replaced tier measured, handed to the tier that replaces it.
struct Inherited {
    first: Instant,
    last: Instant,
    rate: f64,
    rate_since: Instant,
    ivf_seconds: f64,
    spent: f64,
    effort: Option<usize>,
}
/// Engine/backend ownership is implicit in this private cache. Scoped engines get separate caches.
pub(crate) struct Cache {
    entries: Mutex<BTreeMap<Key, Heat>>,
    answers: AtomicU64,
    /// CPU seconds per row per dimension of the last graph built for each namespace and attribute
    /// (Round GH1): the estimate of its next build. Dropped with the namespace.
    build_cost: Mutex<BTreeMap<(String, String), f64>>,
    foreground: Arc<Foreground>,
    /// Past graph-eligible queries per namespace and attribute (Round G40), kept across tier
    /// replacements so that a new graph is calibrated at once by replaying them.
    banks: Mutex<BTreeMap<String, BTreeMap<String, Bank>>>,
    /// One stitch build at a time (Round G50), and the earliest the next background attempt may
    /// start per namespace (a failed attempt waits, so a plan that cannot be stitched costs no CPU per query).
    stitching: tokio::sync::Mutex<()>,
    stitch_next: Mutex<BTreeMap<String, Instant>>,
    /// The IVF answers a replay computed for banked queries, so the next replay over the same
    /// snapshot (the walk after a swap, a second pass over the bank) does not compute them again.
    replay_ivf: Mutex<BTreeMap<(String, String), ReplayAnswers>>,
}
/// The most distinct queries a bank keeps: eight full windows of the effort controller (Round G40b). A
/// window reads independent queries, and the same graph answers a repeated query the same way,
/// so each effort the walk tries needs 512 queries of its own: a bank of one window settled
/// the first look and left every climb after it to the live sampler (about 100 seconds an
/// effort). A banked query is its f32 vector and a few parameters (4,096 bytes of vector at
/// 1,024 dimensions), so a full bank is about 16 MB there and 12 MB at 768, and it is charged
/// against the warm memory budget.
const BANK: usize = 4096;
/// The most bytes one bank holds (Round G41c). The count bound alone let a bank of very wide
/// vectors (10,000 dimensions) hold 160 MB, and 16 banks 2.8 GB, all charged with `force`. A bank
/// stops at whichever comes first: 4,096 queries (about 17 MiB at 1,024 dimensions, so nothing
/// changes there) or this many bytes. Wide vectors keep fewer queries, and a bank that holds fewer
/// than the replay's minimum leaves the calibration to the live sampler.
const BANK_BYTES: u64 = 18 << 20;
/// How many queries of `each` bytes a bank keeps: at most [`BANK`], and at most what fits in
/// [`BANK_BYTES`] (never fewer than one).
fn bank_capacity(each: u64) -> usize {
    BANK.min((BANK_BYTES / each.max(1)) as usize).max(1)
}
/// Namespaces and attributes whose queries are banked at once. When all are held, the one offered
/// to least recently gives way to a newcomer.
const BANKS: usize = 16;
/// The largest total replay budget, in full banks.
const REPLAY_ROUNDS: usize = 2;
/// What a replay needs of a graph-eligible query: its vector and parameters, not the request
/// (its filters and extra fields, or the vector's wire string).
struct BankedQuery {
    vector: Vec<f32>,
    k: usize,
    offset: usize,
    include_attributes: Option<bf_types::IncludeAttributes>,
    consistency: bf_types::Consistency,
}
impl BankedQuery {
    fn new(query: &QueryRequest) -> Option<Self> {
        let Some(RankBy::Vector { vector, .. }) = &query.rank_by else {
            return None;
        };
        Some(Self {
            vector: vector.clone(),
            k: query.total().unwrap_or(10),
            offset: query.offset,
            include_attributes: query.include_attributes.clone(),
            consistency: query.consistency.clone(),
        })
    }
    fn bytes(&self) -> u64 {
        (std::mem::size_of::<Self>() + self.vector.len() * 4) as u64
    }
    /// What banking `query` would take, before it is copied: its identity (see [`Self::identity`])
    /// and its size in bytes. `None` when it is not a vector query.
    fn probe(query: &QueryRequest) -> Option<(u64, u64)> {
        let Some(RankBy::Vector { vector, .. }) = &query.rank_by else {
            return None;
        };
        Some((
            Self::identity_of(vector, query.total().unwrap_or(10), query.offset),
            (std::mem::size_of::<Self>() + vector.len() * 4) as u64,
        ))
    }
    /// The request the replay runs, for the attribute this bank belongs to.
    fn request(&self, attribute: &str) -> QueryRequest {
        QueryRequest {
            rank_by: Some(RankBy::Vector {
                attribute: attribute.to_owned(),
                exact: false,
                vector: self.vector.clone(),
                wire_vector: serde_json::Value::Null,
            }),
            top_k: Some(self.k),
            offset: self.offset,
            include_attributes: self.include_attributes.clone(),
            consistency: self.consistency.clone(),
            ..Default::default()
        }
    }
}
/// The distinct queries a namespace's attribute has served, as a bottom-k sample by identity: the
/// bank keeps the [`BANK`] queries whose identity hashes are lowest, in hash order. For a repeated
/// query set (a benchmark or a dashboard asking the same questions again) which queries it holds,
/// and the order a replay reads them in, depend only on that set, never on how many queries were
/// asked, in what order, or how long the server had been up when the replay ran (Round GH1b: a
/// uniform reservoir with repeats held a different multiset of the same queries at every dwell, and
/// the effort controller's early decisions on its windows of 512 moved the calibrated beam from 60
/// to 75). Against a stream of ever-new queries it is still a uniform sample of the distinct
/// queries seen so far, so what it holds depends on how many distinct queries have arrived by the
/// time the replay runs, as any sample does; it is just not skewed by repeats. A query asked a
/// million times counts once, which is what the controller needs (it reads independent queries, and
/// a repeat answers the same way), but it means calibration weights distinct queries, not traffic:
/// a head-heavy stream is calibrated on its tail as much as on its head. That does not matter
/// here: the beam is chosen for a recall target over the queries a graph will meet, a head query
/// is by definition one the stream repeats, and a repeat costs the graph what it cost the first
/// time, so the worst case is a beam a little wider than the head alone would need. It is not tied
/// to a tier, so a replacement tier (a repack or a recluster keeps every vector) replays the
/// queries the replaced one answered.
struct Bank {
    generation: chrono::DateTime<chrono::Utc>,
    touched: Instant,
    queries: BTreeMap<u64, Arc<BankedQuery>>,
    bytes: u64,
    /// The bank's bytes, charged against the warm memory budget.
    reservation: Reservation,
}
impl Bank {
    fn new(generation: chrono::DateTime<chrono::Utc>, now: Instant) -> Self {
        Self {
            generation,
            touched: now,
            queries: BTreeMap::new(),
            bytes: 0,
            reservation: Reservation::force(0),
        }
    }
    /// Whether the bank would keep a query of this `id` and `each` bytes: it is new, and the bank
    /// has room or the query's hash is below the highest it holds.
    fn admits(&mut self, id: u64, now: Instant, each: u64) -> bool {
        self.touched = now;
        !self.queries.contains_key(&id)
            && (self.queries.len() < bank_capacity(each)
                || self
                    .queries
                    .last_key_value()
                    .is_some_and(|(top, _)| id < *top))
    }
    /// Keep `item`, and drop the highest hashes while the bank is over its bound.
    fn place(&mut self, id: u64, item: Arc<BankedQuery>, each: u64) {
        self.bytes += item.bytes();
        if let Some(old) = self.queries.insert(id, item) {
            self.bytes -= old.bytes();
        }
        while self.queries.len() > bank_capacity(each) {
            let Some((_, dropped)) = self.queries.pop_last() else {
                break;
            };
            self.bytes -= dropped.bytes();
        }
        self.reservation.set(self.bytes);
    }
}
impl Default for Cache {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        for heat in self
            .entries
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .values()
        {
            if let Some(c) = &heat.building {
                c.cancel();
            }
        }
    }
}
/// Cancelling an async owner must also cancel its CPU worker and release the heat marker.
struct Job {
    cache: std::sync::Weak<Cache>,
    key: Key,
    cancel: HotCancellation,
}
impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Some(cache) = self.cache.upgrade()
            && let Some(h) = cache
                .entries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&self.key)
            && h.building.take().is_some()
        {
            h.retry = Instant::now() + RETRY;
        }
    }
}
/// The graphs a plan answered from (`None` once the plan is abandoned).
type Used = Arc<Mutex<Option<Vec<(Key, Arc<Entry>)>>>>;
#[derive(Clone)]
pub(crate) struct Scope {
    cache: Arc<Cache>,
    namespace: Arc<str>,
    trial: bool,
    /// The graph of each tier that answered, with the entry itself: feedback is keyed by tier, and
    /// a sample taken on one graph must not be credited to its replacement (Round G41b).
    used: Used,
    /// A finished graph that is being verified while the graph it will replace keeps serving
    /// (Round G41b): this scope's queries walk it in place of the tier's ready graph, and its
    /// samples feed its own controller only.
    candidate: Option<(Key, Arc<Entry>)>,
}
impl Scope {
    pub(crate) fn namespace(&self) -> &str {
        &self.namespace
    }
    pub(crate) fn new(cache: Arc<Cache>, namespace: &str) -> Self {
        Self {
            cache,
            namespace: namespace.into(),
            trial: false,
            used: Arc::new(Mutex::new(Some(Vec::new()))),
            candidate: None,
        }
    }
    /// The same scope, walking `entry` as the graph of tier `key`.
    fn with_candidate(mut self, key: Key, entry: Arc<Entry>) -> Self {
        self.candidate = Some((key, entry));
        self
    }
    pub(crate) fn trial(&self) -> Self {
        Self {
            trial: true,
            used: Arc::new(Mutex::new(Some(Vec::new()))),
            ..self.clone()
        }
    }
    /// A complete IVF retry must not calibrate any graph from its discarded partial plan.
    pub(crate) fn abandon(&self) {
        *self.used.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    pub(crate) fn used_graph(&self) -> bool {
        self.used
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|used| !used.is_empty())
    }
    /// Pair the trial with ordinary IVF under the same admission, snapshot, and worker conditions.
    pub(crate) fn record_ivf_cpu(&self, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0. {
            return;
        }
        let Some(used) = self.used.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
            return;
        };
        let mut used: Vec<Key> = used.into_iter().map(|(key, _)| key).collect();
        used.sort();
        used.dedup();
        let mut entries = self.cache.entries.lock().unwrap_or_else(|e| e.into_inner());
        for key in used {
            if let Some(heat) = entries.get_mut(&key) {
                heat.ivf_seconds = if heat.ivf_seconds == 0. {
                    seconds
                } else {
                    heat.ivf_seconds * 0.8 + seconds * 0.2
                };
            }
        }
    }
    pub(crate) fn feedback(&self, recall: f64, reference: f64) {
        self.feedback_with_bank(recall, reference, None);
    }
    fn feedback_with_bank(&self, recall: f64, reference: f64, bank_end: Option<(usize, usize)>) {
        let used = {
            let mut used = self.used.lock().unwrap_or_else(|e| e.into_inner());
            let Some(used) = used.as_mut() else {
                return;
            };
            std::mem::take(used)
        };
        if !recall.is_finite() || !reference.is_finite() {
            return;
        }
        let observe = |quality: &mut effort::Effort| {
            if bank_end.is_some() {
                quality.observe_with_bank(recall, reference, bank_end)
            } else {
                quality.observe(recall, reference)
            }
        };
        if let Some((key, candidate)) = &self.candidate {
            // A verification sample reaches the candidate's controller and nothing else.
            if used
                .iter()
                .any(|(k, e)| k == key && Arc::ptr_eq(e, candidate))
            {
                let mut c = candidate
                    .calibration
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                observe(&mut c.quality);
                c.sampled = true;
            }
            return;
        }
        let mut entries = self.cache.entries.lock().unwrap_or_else(|e| e.into_inner());
        // A sample taken on a graph that has been replaced since (the swap of a finished graph for
        // the first pass's, a retirement) says nothing about its replacement: drop it.
        if used.iter().any(|(k, e)| {
            !entries
                .get(k)
                .and_then(|h| h.ready.as_ref())
                .is_some_and(|ready| Arc::ptr_eq(ready, e))
        }) {
            return;
        }
        let mut used: Vec<Key> = used.into_iter().map(|(key, _)| key).collect();
        used.sort();
        used.dedup();
        let n_keys = used.len();
        let mut retired = Vec::new();
        // Round G32: a sample is the recall of the whole plan (every tier that answered, each at
        // its own effort), so the tiers of one namespace share one effort controller. Separate
        // controllers each accepted their own effort against samples that also carried the other
        // tier's effort, and the pair that was finally served (each tier's lowest accepted
        // effort) was never measured together.
        let Some(first) = used.first() else {
            return;
        };
        let group: Vec<Key> = entries
            .iter()
            .filter(|(k, h)| {
                k.namespace == first.namespace
                    && k.generation == first.generation
                    && k.attribute == first.attribute
                    && h.ready.is_some()
            })
            .map(|(k, _)| k.clone())
            .collect();
        let state = |entries: &BTreeMap<Key, Heat>, key: &Key| {
            entries.get(key).and_then(|h| h.ready.as_ref()).map(|e| {
                e.calibration
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .quality
                    .clone()
            })
        };
        let newcomer = used.iter().filter(|k| group.contains(k)).any(|k| {
            entries
                .get(k)
                .and_then(|h| h.ready.as_ref())
                .is_some_and(|e| {
                    !e.calibration
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .sampled
                })
        });
        // The controller with evidence leads (Round G40c): a tier that started at an inherited
        // effort (`start_at`) is not fresh either, but it holds no samples and no accepted effort,
        // and adopting it by key order would wipe the sibling tier's serving effort.
        let candidates: Vec<_> = used
            .iter()
            .chain(group.iter())
            .filter_map(|k| state(&entries, k))
            .collect();
        let Some(mut shared) = candidates
            .iter()
            .find(|q| q.has_evidence())
            .or_else(|| candidates.iter().find(|q| !q.is_fresh()))
            .or_else(|| candidates.first())
            .cloned()
        else {
            return;
        };
        // A tier that just became ready adopts the shared effort; the window restarts so that
        // the next samples measure the plan with that tier in it.
        if !shared.is_fresh() && newcomer {
            shared.restart_window();
        }
        let window = shared.statistics();
        let update = observe(&mut shared);
        if update.changed || update.accepted {
            tracing::info!(
                tiers = group.len(),
                trial = shared.trial,
                serving = ?shared.serving,
                accepted = update.accepted,
                window_graph = window.0,
                window_ivf = window.1,
                "warm graph effort moved"
            );
        }
        for key in group {
            if let Some(h) = entries.get_mut(&key)
                && let Some(entry) = h.ready.as_ref()
            {
                let mut c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
                c.quality = shared.clone();
                if !used.contains(&key) {
                    continue;
                }
                c.sampled = true;
                // A tier that joined an accepted effort adopts its first measured ratio until the
                // next acceptance replaces it.
                c.adopt_ratio(update.accepted, shared.serving.is_some());
                if update.changed {
                    c.trial_seconds = 0.;
                    c.trial_ratio = 0.;
                }
                let saving = c.saving(h.ivf_seconds);
                c.usable = c.quality.serving.is_some()
                    && c.graph_ratio > 0.
                    && h.rate_at(Instant::now()) * 86400. * saving >= 2. * c.build_seconds;
                let reject = update.exhausted
                    || (c.quality.settled() && c.quality.len() >= 128 && !c.usable);
                let (c_samples, c_serving, c_ratio, c_build) = (
                    c.quality.len(),
                    c.quality.serving,
                    c.graph_ratio,
                    c.build_seconds,
                );
                let rate_now = h.rate_at(Instant::now());
                drop(c);
                if c_serving.is_some() {
                    h.effort = c_serving;
                }
                if reject {
                    tracing::info!(
                        exhausted = update.exhausted,
                        samples = c_samples,
                        serving = ?c_serving,
                        graph_ratio = c_ratio,
                        rate = rate_now,
                        ivf_seconds = h.ivf_seconds,
                        saving,
                        build_seconds = c_build,
                        gain_per_day = rate_now * 86400. * saving,
                        need = 2. * c_build,
                        keys = n_keys,
                        tier = %key.tier,
                        "warm graph retired"
                    );
                    retired.push(h.ready.take());
                    h.effort = None;
                    h.first = Instant::now();
                    h.retry = Instant::now() + RETRY;
                }
            }
        }
        drop(entries);
        drop(retired);
        self.cache.sweep_stitches();
    }
}
fn current() -> Option<Scope> {
    read_cache::context()?.hot_graph
}
impl Cache {
    /// The ready graph for a tier, if any: one lock, no allocation.
    fn ready(
        &self,
        ns: &str,
        state: &NamespaceState,
        attribute: &str,
        set: &SlabSet,
    ) -> Option<Arc<Entry>> {
        let key = KeyRef::new(ns, state, attribute, set);
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key as &dyn KeyView)
            .and_then(|h| h.ready.clone())
    }
    /// CPU seconds a graph over `rows` rows of `dims` dimensions will cost to build: the cost per row
    /// per dimension of the last build of this namespace and attribute (never under
    /// [`BUILD_COST_FLOOR`]), or [`BUILD_COST_PRIOR`] before one has.
    fn build_estimate(&self, ns: &str, attribute: &str, dims: usize, rows: u64) -> f64 {
        let measured = self
            .build_cost
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(ns.to_owned(), attribute.to_owned()))
            .copied();
        let per = measured
            .unwrap_or(BUILD_COST_PRIOR / BUILD_COST_DIMS)
            .max(BUILD_COST_FLOOR / BUILD_COST_DIMS);
        rows as f64 * dims as f64 * per
    }
    /// Remember what a finished build cost per row per dimension (source reads included).
    fn record_build(&self, ns: &str, attribute: &str, dims: usize, rows: u64, cpu_seconds: f64) {
        if rows > 0 && dims > 0 && cpu_seconds.is_finite() && cpu_seconds > 0. {
            let mut costs = self.build_cost.lock().unwrap_or_else(|e| e.into_inner());
            // Bounded like the heat map: a namespace past the cap keeps the prior.
            if costs.len() < 256 || costs.contains_key(&(ns.to_owned(), attribute.to_owned())) {
                costs.insert(
                    (ns.to_owned(), attribute.to_owned()),
                    cpu_seconds / (rows as f64 * dims as f64),
                );
            }
        }
    }
    pub(crate) fn new(foreground: u64) -> Self {
        Self {
            entries: Default::default(),
            answers: AtomicU64::new(0),
            build_cost: Default::default(),
            foreground: Arc::new(Foreground::new(foreground)),
            banks: Default::default(),
            stitching: Default::default(),
            stitch_next: Mutex::new(BTreeMap::new()),
            replay_ivf: Default::default(),
        }
    }
    pub(crate) fn scoped(&self) -> Self {
        Self {
            entries: Default::default(),
            answers: AtomicU64::new(0),
            build_cost: Default::default(),
            foreground: self.foreground.clone(),
            banks: Default::default(),
            stitching: Default::default(),
            stitch_next: Mutex::new(BTreeMap::new()),
            replay_ivf: Default::default(),
        }
    }

    pub(crate) fn clear(&self) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        for h in entries.values() {
            if let Some(c) = &h.building {
                c.cancel();
            }
        }
        entries.clear();
        self.banks.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    pub(crate) fn delete(&self, ns: &str) {
        self.build_cost
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(n, _), _| n != ns);
        self.banks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(ns);
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, h| {
                if k.namespace == ns {
                    if let Some(c) = &h.building {
                        c.cancel();
                    }
                    false
                } else {
                    true
                }
            });
    }
    /// Drop the heat of idle tiers, and free the banks of attributes left with none: the same
    /// release path as [`Self::observe`], so a quiet server does not keep a cold bank charged.
    fn sweep_idle(&self, now: Instant) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut pruned = Vec::new();
        entries.retain(|k, h| {
            let idle = now.duration_since(h.last) > IDLE;
            if idle {
                if let Some(c) = &h.building {
                    c.cancel();
                }
                pruned.push((k.namespace.clone(), k.attribute.clone()));
            }
            !idle
        });
        let gone = Self::unheated(&entries, pruned);
        drop(entries);
        self.release_banks(gone);
    }
    #[cfg(test)]
    fn prune(&self, ns: &str, state: &NamespaceState, now: Instant) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let pruned = Self::prune_locked(&mut entries, ns, state, now);
        let gone = Self::unheated(&entries, pruned);
        drop(entries);
        self.release_banks(gone);
    }
    /// The measured demand of this namespace's replaced tiers, by attribute: the busiest one of each
    /// attribute, for a tier that has just replaced it to inherit. Read before [`Self::prune_locked`]
    /// drops them.
    fn heirs(
        entries: &BTreeMap<Key, Heat>,
        ns: &str,
        state: &NamespaceState,
        now: Instant,
    ) -> BTreeMap<String, Inherited> {
        let mut heirs: BTreeMap<String, (f64, Inherited)> = BTreeMap::new();
        for (k, h) in entries {
            let replaced = k.namespace == ns
                && k.generation == state.created_at
                && now.duration_since(h.last) <= IDLE
                && state
                    .ann_tiers
                    .get(&k.attribute)
                    .is_some_and(|sets| !sets.iter().any(|s| s.dir.key == k.tier));
            let rate = h.rate_at(now);
            if replaced && heirs.get(&k.attribute).is_none_or(|(best, _)| rate > *best) {
                heirs.insert(
                    k.attribute.clone(),
                    (
                        rate,
                        Inherited {
                            first: h.first,
                            last: h.last,
                            rate: h.rate,
                            rate_since: h.rate_since,
                            ivf_seconds: h.ivf_seconds,
                            spent: h.spent,
                            effort: h.effort,
                        },
                    ),
                );
            }
        }
        heirs.into_iter().map(|(k, (_, v))| (k, v)).collect()
    }
    /// The ready graphs, as pointers to compare with a stitch's members.
    fn ready_entries(&self) -> Vec<*const Entry> {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries
            .values()
            .filter_map(|h| h.ready.as_ref().map(Arc::as_ptr))
            .collect()
    }
    /// Drop the stitches whose member graph is gone from every ready hub, so their charge ends
    /// with the member's (Round G50b).
    fn sweep_stitches(&self) {
        let ready: Vec<Arc<Entry>> = {
            let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            entries.values().filter_map(|h| h.ready.clone()).collect()
        };
        for entry in ready {
            stitched::sweep(&entry);
            entry.scan_masks.sweep();
        }
    }
    fn prune_locked(
        entries: &mut BTreeMap<Key, Heat>,
        ns: &str,
        state: &NamespaceState,
        now: Instant,
    ) -> Vec<(String, String)> {
        let mut pruned = Vec::new();
        entries.retain(|k, h| {
            let stale = now.duration_since(h.last) > IDLE
                || (k.namespace == ns
                    && (k.generation != state.created_at
                        || !state
                            .ann_tiers
                            .get(&k.attribute)
                            .is_some_and(|sets| sets.iter().any(|s| s.dir.key == k.tier))));
            if stale && let Some(c) = &h.building {
                c.cancel();
            }
            if stale {
                pruned.push((k.namespace.clone(), k.attribute.clone()));
            }
            !stale
        });
        pruned
    }
    /// Whether a ready, usable graph would answer this plain vector query. Used to let a query
    /// larger than the usual inline limit stay on the HTTP reactor.
    pub(crate) fn serves(&self, ns: &str, state: &NamespaceState, q: &QueryRequest) -> bool {
        let q = graph_leg(q);
        let Some(RankBy::Vector {
            attribute, vector, ..
        }) = &q.rank_by
        else {
            return false;
        };
        let k = q.total().unwrap_or(10).saturating_add(q.offset);
        let Some(sets) = state
            .ann_tiers
            .get(attribute)
            .filter(|sets| !sets.is_empty())
        else {
            return false;
        };
        if overcommitted() {
            return false;
        }
        // A base and its deltas answer together only when every tier's graph is ready.
        sets.iter().all(|set| {
            self.ready(ns, state, attribute, set).is_some_and(|e| {
                k > 0
                    && k <= MAX_K
                    && e.graph.len() >= k
                    && vector.len() == e.graph.dims()
                    && e.calibration
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .usable
            })
        })
    }
    /// Check the mask-independent parts of the typed columnar plan before dispatch. A scan can
    /// serve as soon as a graph is built, even while its walk is still calibrating.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn columnar_ready(
        &self,
        ns: &str,
        state: &NamespaceState,
        set: &SlabSet,
        attribute: &str,
        vector: &[f32],
        k: usize,
        filtered: bool,
    ) -> bool {
        if overcommitted() {
            return false;
        }
        self.ready(ns, state, attribute, set).is_some_and(|entry| {
            vector.len() == entry.graph.dims()
                && vector.iter().any(|x| *x != 0.)
                && ((filtered && k <= SCAN_MAX_K && entry.graph.can_scan())
                    || (k <= if filtered { WALK_MAX_K } else { MAX_K }
                        && k <= entry.graph.len()
                        && entry
                            .calibration
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .usable))
        })
    }

    /// Count graph results only after the typed path accepts the full answer.
    pub(crate) fn record_answers(&self, count: u64) {
        self.answers.fetch_add(count, Ordering::Relaxed);
    }

    /// Keep a bottom-k sample (by identity hash) of the distinct graph-eligible queries a
    /// namespace's attribute serves. The locks are short and nothing is copied under them: the bank
    /// says whether it would keep the query, it is copied with no lock held, and then it is placed.
    fn offer(
        &self,
        ns: &str,
        attribute: &str,
        generation: chrono::DateTime<chrono::Utc>,
        query: &QueryRequest,
        now: Instant,
    ) {
        let Some((id, each)) = BankedQuery::probe(query) else {
            return;
        };
        let held = self
            .banks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(ns)
            .is_some_and(|m| m.contains_key(attribute));
        // Creating a bank needs heat behind it, checked under the `entries` lock (taken before
        // `banks`, as in `clear`) so a prune that just dropped the heat cannot be followed by a
        // bank nothing will ever release.
        let entries = (!held).then(|| self.entries.lock().unwrap_or_else(|e| e.into_inner()));
        let admitted = {
            let mut banks = self.banks.lock().unwrap_or_else(|e| e.into_inner());
            let held = banks.get(ns).is_some_and(|m| m.contains_key(attribute));
            if !held {
                let heated = entries.as_ref().is_some_and(|e| {
                    e.keys()
                        .any(|k| k.namespace == ns && k.attribute == attribute)
                });
                if !heated {
                    return;
                }
                if banks.values().map(BTreeMap::len).sum::<usize>() >= BANKS {
                    let oldest = banks
                        .iter()
                        .flat_map(|(n, m)| m.iter().map(move |(a, b)| (b.touched, n, a)))
                        .min()
                        .map(|(_, n, a)| (n.clone(), a.clone()));
                    if let Some((n, a)) = oldest
                        && let Some(m) = banks.get_mut(&n)
                    {
                        m.remove(&a);
                        if m.is_empty() {
                            banks.remove(&n);
                        }
                    }
                }
                banks
                    .entry(ns.to_owned())
                    .or_default()
                    .insert(attribute.to_owned(), Bank::new(generation, now));
            }
            let bank = banks
                .get_mut(ns)
                .and_then(|m| m.get_mut(attribute))
                .expect("bank present");
            if bank.generation != generation {
                // A recreated namespace shares nothing with the old one's queries.
                *bank = Bank::new(generation, now);
            }
            bank.admits(id, now, each)
        };
        drop(entries);
        if !admitted {
            return;
        }
        let Some(item) = BankedQuery::new(query).map(Arc::new) else {
            return;
        };
        let mut banks = self.banks.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bank) = banks.get_mut(ns).and_then(|m| m.get_mut(attribute))
            && bank.generation == generation
        {
            bank.place(id, item, each);
        }
    }
    fn banked(
        &self,
        ns: &str,
        attribute: &str,
        generation: chrono::DateTime<chrono::Utc>,
    ) -> Vec<Arc<BankedQuery>> {
        self.banks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(ns)
            .and_then(|m| m.get(attribute))
            .filter(|b| b.generation == generation)
            .map_or_else(Vec::new, |b| b.queries.values().cloned().collect())
    }
    /// Of the attributes whose heat was just pruned, those with none left: their banks go. Read
    /// under the `entries` lock (a replacement tier's heat is inserted before it is read).
    fn unheated(
        entries: &BTreeMap<Key, Heat>,
        pruned: Vec<(String, String)>,
    ) -> Vec<(String, String)> {
        pruned
            .into_iter()
            .filter(|(ns, attribute)| {
                !entries
                    .keys()
                    .any(|k| k.namespace == *ns && k.attribute == *attribute)
            })
            .collect()
    }
    /// Free these banks, so a namespace that has gone cold gives its bank to one that is hot.
    fn release_banks(&self, gone: Vec<(String, String)>) {
        if gone.is_empty() {
            return;
        }
        let mut banks = self.banks.lock().unwrap_or_else(|e| e.into_inner());
        for (ns, attribute) in gone {
            if let Some(m) = banks.get_mut(&ns) {
                m.remove(&attribute);
                if m.is_empty() {
                    banks.remove(&ns);
                }
            }
        }
    }
    pub(crate) fn observe(
        engine: &Engine,
        ns: &str,
        state: &NamespaceState,
        q: &QueryRequest,
        seconds: f64,
        tiers: &[TierCost],
    ) {
        // A priming query is the indexer's, not traffic: it must not make a namespace look hot.
        if crate::read_cache::is_priming() {
            return;
        }
        // A hybrid request's vector leg is demand like a plain vector query (Round HV1).
        let q = graph_leg(q);
        #[cfg(test)]
        tests::OBSERVED_QUERY_CPU.set(seconds);
        trim();
        let cache = &engine.0.hot_graph;
        let now = Instant::now();
        let eligible = 'eligible: {
            let Some(RankBy::Vector {
                attribute,
                vector,
                exact: false,
                ..
            }) = &q.rank_by
            else {
                break 'eligible None;
            };
            // A filtered query is demand too (Round F2): a ready graph answers it by the code scan
            // or the post-filtered walk, so a namespace that is only ever queried with filters
            // earns its graph like any other. The bank keeps its vector without the filter.
            let wanted = q.total().unwrap_or(10).saturating_add(q.offset);
            if q.total().unwrap_or(10) == 0
                || wanted
                    > if q.filters.is_some() {
                        SCAN_MAX_K
                    } else {
                        MAX_K
                    }
                || !HotGraph::accepts_query(
                    state.metric == DistanceMetric::EuclideanSquared,
                    vector,
                )
            {
                break 'eligible None;
            }
            if state
                .schema
                .get(attribute)
                .and_then(segment::dense_type)
                .is_none()
            {
                break 'eligible None;
            }
            state.ann_tiers.get(attribute).map(|sets| (attribute, sets))
        };
        // One lock for the whole query: prune, then record the heat of each tier. The keys are
        // borrowed, so nothing allocates under the lock unless a tier is new.
        let mut launches = Vec::new();
        let sampling = engine.0.config.recall_sample_rate > 0.0;
        let gone;
        let mut banking = false;
        let mut stitch_plan = None;
        {
            let mut entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
            let heirs = Self::heirs(&entries, ns, state, now);
            let pruned = Self::prune_locked(&mut entries, ns, state, now);
            let Some((attribute, sets)) = eligible else {
                let gone = Self::unheated(&entries, pruned);
                drop(entries);
                cache.release_banks(gone);
                return;
            };
            for (index, set) in sets.iter().enumerate() {
                // Heat is what the graph would save (Round F3): each tier's own vector stage, not
                // the filter's evaluation or the hydration the graph does not touch, and not the
                // whole query's CPU once per tier of a plan of several. A query with no tier record
                // (an inline answer) splits its total across the tiers.
                let cost = tiers.iter().find(|t| t.tier == index);
                // A filtered query counts only where a graph could answer it: a filter the code scan
                // or the post-filter walk serves, on a tier it narrows.
                if q.filters.is_some()
                    && !cost.is_some_and(|c| {
                        c.allowed.is_some_and(|a| {
                            servable(
                                q.total().unwrap_or(10).saturating_add(q.offset),
                                a,
                                set.rows(),
                            )
                        })
                    })
                {
                    continue;
                }
                let vector_seconds = match (cost, tiers.is_empty()) {
                    (Some(c), _) => c.seconds,
                    (None, true) => seconds / sets.len().max(1) as f64,
                    (None, false) => 0.,
                };
                let key = KeyRef::new(ns, state, attribute, set);
                let present = entries.contains_key(&key as &dyn KeyView);
                // A fixed metadata cap prevents one-query namespaces from growing an unbounded heat map.
                if entries.len() >= 256 && !present {
                    continue;
                }
                if !present {
                    let mut heat = Heat::new(now);
                    // A tier that replaces another (a recluster or a repack) serves the same
                    // namespace and query stream: it inherits the demand already measured instead
                    // of earning the dwell gate again (Round G38).
                    if let Some(old) = heirs.get(attribute.as_str()) {
                        heat.first = old.first;
                        heat.last = old.last;
                        heat.rate = old.rate;
                        heat.rate_since = old.rate_since;
                        heat.ivf_seconds = old.ivf_seconds;
                        heat.spent = old.spent;
                        heat.effort = old.effort;
                    }
                    entries.insert(key.owned(), heat);
                }
                let h = entries
                    .get_mut(&key as &dyn KeyView)
                    .expect("heat entry present");
                banking = true;
                let baseline = if h.ready.is_none() {
                    vector_seconds
                } else {
                    h.ivf_seconds
                };
                h.observe(now, baseline);
                // Initial scheduling is an estimate. Installation and calibration use the
                // actual measured construction cost and namespace query costs below.
                let dims = state
                    .schema
                    .get(attribute)
                    .and_then(segment::dense_type)
                    .map_or(0, |(d, _)| d);
                let estimate = cache.build_estimate(ns, attribute, dims, set.rows());
                // With no recall sampling, replay returns at once and the graph could never be
                // calibrated to serve, so it is not built and holds no memory reservation (SF9).
                if sampling && h.should_build(now, estimate) {
                    let c = HotCancellation::default();
                    h.building = Some(c.clone());
                    h.rebuild = false;
                    launches.push((key.owned(), set, c, h.ready.clone()));
                }
            }
            // A plan of several tiers whose graphs are all ready walks as one once they are stitched.
            if sets.len() > 1 {
                stitch_plan = sets
                    .iter()
                    .map(|set| {
                        let key = KeyRef::new(ns, state, attribute, set);
                        entries
                            .get(&key as &dyn KeyView)
                            .and_then(|h| h.ready.clone())
                    })
                    .collect::<Option<Vec<_>>>();
            }
            // After the replacement tier's heat is in: its bank survives the swap.
            gone = Self::unheated(&entries, pruned);
        }
        cache.release_banks(gone);
        if let Some(entries) = stitch_plan {
            stitched::schedule(engine, ns, entries);
        }
        // Only a namespace with heat (a tier on its way to a graph) is banked, and with no lock held.
        if banking && let Some((attribute, _)) = eligible {
            cache.offer(ns, attribute, state.created_at, q, now);
        }
        for (key, set, cancel, prior) in launches {
            let attribute = key.attribute.clone();
            let engine = engine.clone();
            let set = set.clone();
            let ns = ns.to_string();
            let state = state.clone();
            let running = engine.0.stop.track();
            tokio::spawn(async move {
                let _running = running;
                let _job = Job {
                    cache: Arc::downgrade(&engine.0.hot_graph),
                    key: key.clone(),
                    cancel: cancel.clone(),
                };
                // A busy slot (another tier's build) or a running recluster is not a failure: ask
                // again soon instead of waiting the 30 minutes a failed build earns.
                let slot = if crate::auto_recluster::building() {
                    None
                } else {
                    BuildSlot::take()
                };
                let Some(slot) = slot else {
                    if let Some(h) = engine
                        .0
                        .hot_graph
                        .entries
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_mut(&key)
                    {
                        h.building = None;
                        h.retry = Instant::now() + BUSY_RETRY;
                    }
                    return;
                };
                // The IVF answers the first replay would compute while the foreground waits on the
                // slow path are computed now, a plan at a time, while the first pass builds, and
                // kept until this build's last replay ends (Round TU1).
                let _answers = ReplayAnswersGuard::new(
                    engine.0.hot_graph.clone(),
                    (ns.clone(), attribute.clone()),
                );
                let warming = AbortOnDrop(tokio::spawn(warm_references(
                    engine.clone(),
                    ns.clone(),
                    key.clone(),
                    state.clone(),
                    cancel.clone(),
                )));
                let (first_tx, mut first_rx) = tokio::sync::mpsc::unbounded_channel::<Arc<Entry>>();
                let build = engine.construct_hot_graph(
                    &ns,
                    &attribute,
                    &set,
                    &cancel,
                    slot,
                    Some(first_tx),
                );
                tokio::pin!(build);
                let mut check_source = tokio::time::interval(Duration::from_secs(30));
                // The graph built by the first Vamana pass, once it serves (Round G41).
                let mut first: Option<Arc<Entry>> = None;
                let result = loop {
                    tokio::select! {
                        result = &mut build => break result,
                        Some(entry) = first_rx.recv() => {
                            first = install_first_pass(&engine, &ns, &key, &cancel, &state, entry).or(first);
                        }
                        _ = check_source.tick() => {
                            if engine.0.stop.stopping() { cancel.cancel(); }
                            if let Ok(wal) = Wal::new(engine.0.store.clone(), &ns)
                                && let Ok(Some((_, manifest))) = wal.latest_manifest().await
                                && (manifest.deleted || manifest.created_at != key.generation
                                    || !manifest.ann_tiers.get(&attribute).is_some_and(|sets| sets.iter().any(|s| s.dir.key == set.dir.key))) { cancel.cancel(); }
                        }
                    }
                };
                drop(warming);
                if let Ok(Some(entry)) = &result
                    && !cancel.cancelled()
                {
                    let dims = state
                        .schema
                        .get(&attribute)
                        .and_then(segment::dense_type)
                        .map_or(0, |(d, _)| d);
                    engine.0.hot_graph.record_build(
                        &ns,
                        &attribute,
                        dims,
                        set.rows(),
                        entry.measured_cpu_seconds,
                    );
                }
                while let Ok(entry) = first_rx.try_recv() {
                    first =
                        install_first_pass(&engine, &ns, &key, &cancel, &state, entry).or(first);
                }
                // What the build left to calibrate: a graph to replay as the tier's own, or (after
                // a first pass) a finished graph to verify while the first pass's keeps serving.
                enum Installed {
                    Fresh(Arc<Entry>),
                    Verify(Arc<Entry>, Arc<Entry>),
                }
                let installed = {
                    let mut entries = engine
                        .0
                        .hot_graph
                        .entries
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let mut installed = None;
                    if let Some(h) = entries.get_mut(&key) {
                        h.building = None;
                        h.retry = Instant::now() + RETRY;
                        // The graph answering for the tier while this build ran: its first pass's,
                        // or (a rebuild after a failed verification) the one serving before it.
                        let serving = first.clone().or_else(|| prior.clone());
                        let serving_first = serving
                            .as_ref()
                            .is_some_and(|f| h.ready.as_ref().is_some_and(|r| Arc::ptr_eq(r, f)));
                        // The first pass's graph was retired while the last pass ran: the finished
                        // graph is better than the one that failed, so it goes on to its own
                        // verdict like any new graph (Round G41b) instead of being discarded.
                        let retired = serving.is_some() && h.ready.is_none();
                        match (result, &serving) {
                            (Ok(Some(entry)), None) | (Ok(Some(entry)), Some(_))
                                if !cancel.cancelled() && (serving.is_none() || retired) =>
                            {
                                // A graph over the same vectors starts at the effort the last
                                // one served at; the controller still needs its own evidence
                                // to accept it, and walks up from there when it is not enough.
                                if let Some(effort) = h.effort {
                                    entry
                                        .calibration
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .quality
                                        .start_at(effort);
                                }
                                let entry = Arc::new(entry);
                                h.ready = Some(entry.clone());
                                installed = Some(Installed::Fresh(entry));
                            }
                            (Ok(Some(entry)), Some(first))
                                if !cancel.cancelled() && serving_first =>
                            {
                                // The finished graph does not replace the first pass's yet: it
                                // starts at the effort the first pass's graph serves at, and has
                                // to clear the recall bound there on its own samples (the lower
                                // confidence bound of `start_at`) before it is swapped in.
                                {
                                    let old =
                                        first.calibration.lock().unwrap_or_else(|e| e.into_inner());
                                    let effort = old.quality.serving.unwrap_or(old.quality.trial);
                                    entry
                                        .calibration
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .quality
                                        .start_at(effort);
                                }
                                installed = Some(Installed::Verify(Arc::new(entry), first.clone()));
                            }
                            (Ok(_), None) => {}
                            (result, Some(serving)) => {
                                // The last pass did not finish (cancelled, or the tier changed), or
                                // the first pass's graph was retired while it ran: the graph that is
                                // serving holds only its own charge, and the shared codes are the
                                // build's, so it goes with the build.
                                if let Err(error) = &result {
                                    tracing::debug!(%error, "warm graph build deferred");
                                }
                                if first.is_some()
                                    && h.ready.as_ref().is_some_and(|r| Arc::ptr_eq(r, serving))
                                {
                                    h.ready = None;
                                }
                            }
                            (Err(error), None) => {
                                tracing::debug!(%error,"warm graph build deferred")
                            }
                        }
                    }
                    installed
                };
                // The channel only carried first-pass graphs: nothing more arrives.
                drop(first_rx);
                match installed {
                    Some(Installed::Fresh(entry)) => {
                        drop(first);
                        let _ = replay(&engine, &ns, &key, &entry, &state, Replay::Fresh).await;
                    }
                    Some(Installed::Verify(finished, old)) => {
                        let swapped =
                            verify_finished(&engine, &ns, &key, &state, &finished, &old, &cancel)
                                .await;
                        // The first pass's graph (its links and its charge) goes as soon as the
                        // swap is done, not after the recalibration that follows.
                        drop(old);
                        drop(first);
                        if swapped {
                            tracing::info!(
                                "warm graph swapped for the finished graph; recalibrating"
                            );
                            let _ =
                                replay(&engine, &ns, &key, &finished, &state, Replay::Walk).await;
                        } else {
                            // Not earned (or the tier changed meanwhile): the first pass's graph
                            // keeps serving and the live sampler keeps calibrating it. The
                            // finished graph is dropped, and a rebuild waits for RETRY.
                            tracing::info!(
                                "warm graph: the finished graph did not earn its effort; the first pass's graph keeps serving"
                            );
                        }
                    }
                    None => drop(first),
                }
            });
        }
    }
}
/// Verify the finished graph while `old`, the first pass's graph, keeps serving (Round G41b): replay
/// it as a candidate at the effort `old` serves at, then swap it in if it earned an effort. `true`
/// when it was swapped in. When it was not (it fell short, and the tier still serves `old`), the tier
/// is marked for a rebuild after [`RETRY`], so a failed verification does not leave the first pass's
/// graph serving forever (Round G41c).
async fn verify_finished(
    engine: &Engine,
    ns: &str,
    key: &Key,
    state: &NamespaceState,
    finished: &Arc<Entry>,
    old: &Arc<Entry>,
    cancel: &HotCancellation,
) -> bool {
    // The overlap window: the first pass's graph keeps serving while the finished graph is
    // replayed at the inherited effort, which is seconds at replay speed (a window of 512
    // samples, climbing when it falls short).
    let _ = replay(
        engine,
        ns,
        key,
        finished,
        state,
        Replay::Verify {
            serving: old.clone(),
        },
    )
    .await;
    if cancel.cancelled() {
        return false;
    }
    // The swap installs the finished graph's stitch with it (Round G52): reused from the first
    // pass's at once, or built here while `old` still serves, never after the swap on the starved
    // background pool. A no-op when the replay's stitch is there, and skipped when the finished
    // graph earned no effort, since the swap below would refuse it.
    let accepted = finished
        .calibration
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .quality
        .serving
        .is_some();
    if accepted {
        stitched::prepare(engine, ns, state, key, finished).await;
    }
    if swap_in(engine, key, finished, old) {
        return true;
    }
    if !engine.0.stop.stopping()
        && let Some(h) = engine
            .0
            .hot_graph
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(key)
        && h.ready.as_ref().is_some_and(|r| Arc::ptr_eq(r, old))
    {
        h.rebuild = true;
        h.retry = Instant::now() + RETRY;
    }
    false
}
/// Put the verified `finished` graph in place of `old`, the first pass's graph that has been
/// serving (Round G41b). `false` when the finished graph has not been accepted at an effort, or the
/// tier no longer serves `old` (retired, replaced, or gone). The finished graph takes the
/// calibration of `old` (usable, cost ratio, sampled) and its own accepted effort. Every graph of
/// the namespace's plan shares one controller, so the restarted window applies to each tier under the same lock, or the next sample would write a sibling's old
/// controller back over the finished graph's.
fn swap_in(engine: &Engine, key: &Key, finished: &Arc<Entry>, old: &Arc<Entry>) -> bool {
    let mut entries = engine
        .0
        .hot_graph
        .entries
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !entries
        .get(key)
        .and_then(|h| h.ready.as_ref())
        .is_some_and(|r| Arc::ptr_eq(r, old))
    {
        return false;
    }
    let quality = {
        let before = old.calibration.lock().unwrap_or_else(|e| e.into_inner());
        let mut c = finished
            .calibration
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if c.quality.serving.is_none() {
            return false;
        }
        // The window restarts, but the failed efforts stay: the finished graph earned its effort
        // with its own controller (Round G41b), so any failure it holds was measured on this graph.
        c.quality.restart_window();
        c.usable = before.usable;
        c.graph_ratio = before.graph_ratio;
        c.sampled = before.sampled;
        c.quality.clone()
    };
    if let Some(h) = entries.get_mut(key) {
        h.ready = Some(finished.clone());
    }
    for (k, h) in entries.iter() {
        if k.namespace == key.namespace
            && k.generation == key.generation
            && k.attribute == key.attribute
            && let Some(entry) = h.ready.as_ref()
        {
            entry
                .calibration
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .quality = quality.clone();
        }
    }
    true
}
/// Install the graph the first Vamana pass built as the tier's graph and calibrate it by replay in
/// a task of its own, while the second pass keeps building (Round G41). `None` when the tier's heat
/// is gone or the build was cancelled.
fn install_first_pass(
    engine: &Engine,
    ns: &str,
    key: &Key,
    cancel: &HotCancellation,
    state: &NamespaceState,
    entry: Arc<Entry>,
) -> Option<Arc<Entry>> {
    {
        let mut entries = engine
            .0
            .hot_graph
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let h = entries.get_mut(key)?;
        // A rebuild after a failed verification has a graph serving already: its first pass is
        // no better than that, and the finished graph is verified against it instead.
        if cancel.cancelled() || h.ready.is_some() {
            return None;
        }
        if let Some(effort) = h.effort {
            entry
                .calibration
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .quality
                .start_at(effort);
        }
        h.ready = Some(entry.clone());
    }
    let (engine, ns, key, state, running, replayed) = (
        engine.clone(),
        ns.to_owned(),
        key.clone(),
        state.clone(),
        engine.0.stop.track(),
        entry.clone(),
    );
    tokio::spawn(async move {
        let _running = running;
        let _ = replay(&engine, &ns, &key, &replayed, &state, Replay::Fresh).await;
    });
    Some(entry)
}
/// Compute the replay's IVF answers (the IVF plan and the plan at twice the probes) for the banked
/// queries while a graph builds (Round TU1). They depend on the snapshot and the query alone, never
/// on a graph or an effort, so the first replay of the first pass's graph, which is the critical path
/// to a usable graph under a burst (86 s for 858 samples, 59 s of it these two plans, against 10 ms a
/// sample idle), finds them kept instead of computing them at the foreground's pace. The CPU is the
/// replay's own, moved earlier: one plan at a time under one query permit, and only while queries
/// are in flight. It ends with the bank, a replaced snapshot, or when the build task aborts it.
async fn warm_references(
    engine: Engine,
    ns: String,
    key: Key,
    state: NamespaceState,
    cancel: HotCancellation,
) {
    let config = engine.0.config.clone();
    if config.recall_sample_rate <= 0.0 {
        return;
    }
    let cache = engine.0.hot_graph.clone();
    let bank = cache.banked(&ns, &key.attribute, key.generation);
    if bank.len() < 32 {
        return;
    }
    let state = engine
        .snapshot(&ns, &bf_types::Consistency::Strong)
        .await
        .ok()
        .map_or(state, |(state, _)| state);
    if state.created_at != key.generation {
        return;
    }
    let stamp = ReplayStamp {
        namespace: ns.clone(),
        generation: key.generation,
        attribute: key.attribute.clone(),
        seq: state.seq,
        manifest_seq: state.manifest_seq,
    };
    let answers_key = (ns.clone(), key.attribute.clone());
    cache
        .replay_ivf
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(answers_key.clone())
        .or_default()
        .start(&stamp, 0);
    let mut wide_config = config.clone();
    wide_config.ann_nprobe = config.ann_nprobe.saturating_mul(2);
    let store = engine.0.store.clone();
    for (n, banked) in bank.iter().enumerate() {
        if cancel.cancelled() || engine.0.stop.stopping() {
            return;
        }
        let identity = banked.identity();
        let (done, kept) = {
            let answers = cache.replay_ivf.lock().unwrap_or_else(|e| e.into_inner());
            match answers.get(&answers_key) {
                // A replay is running (it computes the rest itself, and a second walk of the bank
                // would only repeat its plans), or it reset the answers for a newer snapshot.
                Some(kept) => (
                    kept.warm_up_done(&stamp),
                    kept.get(&stamp, identity).is_some(),
                ),
                None => (true, false),
            }
        };
        if done {
            return;
        }
        if kept {
            continue;
        }
        // A write moves the snapshot, and then no replay will use these answers: look again once
        // per `WARM_RECHECK` banked queries (the bank's own minimum, so the check costs a small
        // part of the plans between) and stop on a newer one.
        if n > 0
            && n % WARM_RECHECK == 0
            && let Ok((now, _)) = engine.snapshot(&ns, &bf_types::Consistency::Strong).await
            && (now.created_at != stamp.generation
                || now.seq != stamp.seq
                || now.manifest_seq != stamp.manifest_seq)
        {
            return;
        }
        // Only while queries are in flight: the replay is slow because the foreground holds the
        // cores, so on a server with none the replay computes these itself in a few seconds, and
        // doing it here would only slow the build (an idle build took 13 percent longer with it).
        while crate::QUERIES_IN_FLIGHT.load(Ordering::Relaxed) == 0 {
            if cancel.cancelled() || engine.0.stop.stopping() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        let request = banked.request(&key.attribute);
        let Ok(_permit) = engine.0.queries.clone().acquire_owned().await else {
            return;
        };
        let context = read_cache::ReadContext {
            hot_graph: Some(Scope::new(cache.clone(), &ns).trial()),
            ..read_cache::ReadContext::new(engine.0.read_cache.clone())
        }
        .ivf_reference();
        let Ok((ivf, ivf_cpu)) =
            trial_plan(&store, &state, &request, &config, context.clone()).await
        else {
            continue;
        };
        let Ok((wide, wide_cpu)) =
            trial_plan(&store, &state, &request, &wide_config, context).await
        else {
            continue;
        };
        calibration_cpu("ivf", ivf_cpu);
        calibration_cpu("wide", wide_cpu);
        if let Some(kept) = cache
            .replay_ivf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&answers_key)
        {
            kept.put(
                &stamp,
                identity,
                Arc::new((Compact::of(&ivf), Compact::of(&wide))),
            );
        }
    }
}
/// Whether a replay naps between samples: whenever the foreground is already on a graph.
fn paces(mode: &Replay) -> bool {
    match mode {
        Replay::Fresh => false,
        Replay::Walk | Replay::Verify { .. } => true,
    }
}
/// Take a query permit, waiting for one, then as many more (up to `wanted`) as are free right now,
/// without queueing for them: a waiter for several permits at once holds up every foreground query
/// behind it in the semaphore's FIFO queue while permits sit idle. Returns the permits and their count.
async fn take_permits(
    queries: &Arc<tokio::sync::Semaphore>,
    wanted: usize,
) -> Option<(tokio::sync::OwnedSemaphorePermit, usize)> {
    let mut permit = queries.clone().acquire_owned().await.ok()?;
    let mut held = 1;
    while held < wanted {
        let Ok(more) = queries.clone().try_acquire_owned() else {
            break;
        };
        permit.merge(more);
        held += 1;
    }
    Some((permit, held))
}
/// How many banked queries the warm-up computes between looks at the namespace's snapshot: the
/// smallest bank a replay accepts, so a look is a small part of the plans run between two.
const WARM_RECHECK: usize = 32;
/// Aborts a task when dropped, so a build task that panics or is dropped cannot leave its warm-up
/// running detached.
struct AbortOnDrop(tokio::task::JoinHandle<()>);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}
/// What a replay is for.
#[derive(Clone)]
enum Replay {
    /// A graph that was just installed and has no accepted effort: replay until it is usable.
    Fresh,
    /// A graph that serves already (the finished graph that replaced the first pass's): replay
    /// until its effort has settled, because the walk down from the effort the first pass's graph
    /// needed is what the replay is for.
    Walk,
    /// A finished graph that does not serve yet (Round G41b): replay it as a candidate, the
    /// ready graph `serving` answering meanwhile, until it has earned an effort.
    Verify { serving: Arc<Entry> },
}
/// Calibrate a graph that has just been installed from the queries its tier's namespace served
/// before (Round G40), at full speed instead of at the live sampler's pace (one sample at a time,
/// then a wait of several times what it cost).
///
/// Each replayed query is a live sample without the exhaustive audit: the graph's answer, the IVF
/// answer, and the IVF answer at twice the probes, whose union is the cheap truth, then the cost block and the
/// feedback that moves the shared effort controller. The vectors are those of the tier the
/// queries were served from (a repack or a recluster keeps every vector, and a delete only
/// removes rows), and the truth is computed against the new tier, so no old answer is reused and
/// deleted IDs cannot appear in it. The replay stops when its calibration goal is met, the
/// current effort has seen the whole bank, the total budget runs out, the entry is replaced, or
/// shutdown begins. The live sampler can continue the calibration.
async fn replay(
    engine: &Engine,
    ns: &str,
    key: &Key,
    entry: &Arc<Entry>,
    state: &NamespaceState,
    mode: Replay,
) -> usize {
    let config = &engine.0.config;
    if config.recall_sample_rate <= 0.0 {
        return 0;
    }
    let cache = &engine.0.hot_graph;
    let bank = cache.banked(ns, &key.attribute, key.generation);
    if bank.len() < 32 {
        return 0;
    }
    let started = Instant::now();
    // The namespace as it is now, as a live sample reads it: deletes and writes that landed
    // while the graph was built are in the truth (a failed read keeps the build's state).
    let current_state = engine
        .snapshot(ns, &bf_types::Consistency::Strong)
        .await
        .ok()
        .map(|(state, _)| state);
    let state = current_state.as_ref().unwrap_or(state);
    if state.created_at != key.generation
        || !state
            .ann_tiers
            .get(&key.attribute)
            .is_some_and(|sets| sets.iter().any(|s| s.dir.key == key.tier))
    {
        // Replaced by a recluster or a repack: another tier's controller is not ours to feed.
        return 0;
    }
    // The plan this graph serves in, walked as one: stitched before the first sample, so the
    // samples measure the walk that will serve (a candidate has its own, as the swap keeps it).
    stitched::prepare(engine, ns, state, key, entry).await;
    let mut replayed = 0usize;
    let mut wide_config = config.clone();
    wide_config.ann_nprobe = config.ann_nprobe.saturating_mul(2);
    let stamp = ReplayStamp {
        namespace: ns.to_owned(),
        generation: key.generation,
        attribute: key.attribute.clone(),
        seq: state.seq,
        manifest_seq: state.manifest_seq,
    };
    let answers_key = (ns.to_owned(), key.attribute.clone());
    let _answers_guard = ReplayAnswersGuard::new(cache.clone(), answers_key.clone());
    let offset = cache
        .replay_ivf
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(answers_key.clone())
        .or_default()
        .start(&stamp, 0);
    let mut pass = Pass::default();
    let mut permit_wait = Duration::ZERO;
    // Where a sample's wall time goes (the end-of-replay line reports the sums): the graph's plan,
    // the IVF and wide plans, the cost block, and the pacing sleep.
    let (mut graph_wall, mut ivf_wall, mut cost_wall, mut sleep_wall) = (
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
    );
    // Why the loop ended, and how long it queued for query permits: a replay that queues for long
    // is starved by foreground traffic, and the end-of-replay line says so.
    let mut why = "budget";
    for i in 0..Pass::budget(bank.len()) {
        if engine.0.stop.stopping() {
            break;
        }
        let current = cache
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .and_then(|h| h.ready.clone());
        let holder = match &mode {
            Replay::Verify { serving } => serving,
            _ => entry,
        };
        if !current.is_some_and(|c| Arc::ptr_eq(&c, holder)) {
            why = "holder changed";
            break;
        }
        {
            let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
            // Round G40b: the controller reads independent queries, and the same graph answers a
            // repeated query the same way, so stop after one pass of the bank within a trial (the
            // live sampler supplies fresh queries).
            let done = match mode {
                Replay::Fresh => c.usable,
                Replay::Walk => c.quality.settled(),
                Replay::Verify { .. } => c.quality.serving.is_some(),
            };
            if done || pass.spent(c.quality.trial, i, bank.len()) {
                why = if done { "done" } else { "pass spent" };
                break;
            }
        }
        let banked = &bank[(i + offset) % bank.len()];
        let request = banked.request(&key.attribute);
        let query = &request;
        let sample_started = Instant::now();
        let identity = banked.identity();
        let cached = cache
            .replay_ivf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&answers_key)
            .and_then(|kept| kept.get(&stamp, identity));
        // A sample with no kept IVF answers runs three plans that depend on nothing from one
        // another (Round TU1): the graph's, the IVF's, and the IVF's at twice the probes. Each
        // plan queues behind the foreground's in the one FIFO worker pool, so run one after
        // another a sample waited three times as long under a burst (117 ms against 10 idle).
        // They run together as far as permits allow, one permit a plan: the replay never has more
        // plans in flight than permits it holds, and never queues for more than one.
        let wanted = if cached.is_some() {
            1
        } else {
            engine.0.config.query_concurrency.clamp(1, 3)
        };
        let waited = Instant::now();
        let Some((permit, held)) = take_permits(&engine.0.queries, wanted).await else {
            break;
        };
        permit_wait += waited.elapsed();
        let scope = match &mode {
            Replay::Verify { .. } => Scope::new(cache.clone(), ns)
                .trial()
                .with_candidate(key.clone(), entry.clone()),
            _ => Scope::new(cache.clone(), ns).trial(),
        };
        let context = read_cache::ReadContext {
            hot_graph: Some(scope.clone()),
            ..read_cache::ReadContext::new(engine.0.read_cache.clone())
        };
        let store = engine.0.store.clone();
        let ivf_context = context.ivf_reference();
        let stage = Instant::now();
        let (ann, answers) = if cached.is_some() {
            (
                trial_plan(&store, state, query, config, context.clone()).await,
                None,
            )
        } else {
            let (graph, ivf_plan, wide_plan) = (
                trial_plan(&store, state, query, config, context.clone()),
                trial_plan(&store, state, query, config, ivf_context.clone()),
                trial_plan(&store, state, query, &wide_config, ivf_context.clone()),
            );
            let (ann, ivf, wide) = match held {
                1 => {
                    let ann = graph.await;
                    let ivf = ivf_plan.await;
                    (ann, ivf, wide_plan.await)
                }
                2 => {
                    let (ann, ivf) = tokio::join!(graph, ivf_plan);
                    (ann, ivf, wide_plan.await)
                }
                _ => tokio::join!(graph, ivf_plan, wide_plan),
            };
            (ann, Some((ivf, wide)))
        };
        graph_wall += stage.elapsed();
        let Ok((ann, ann_cpu)) = ann else {
            drop(permit);
            continue;
        };
        calibration_cpu("graph", ann_cpu);
        if !scope.used_graph() {
            // Another tier of the plan is not ready yet (its own install replays), or the plan
            // declined: nothing here calibrates this graph.
            why = "graph not used";
            break;
        }
        let stage = Instant::now();
        let (ivf, wide) = if let Some(pair) = cached {
            metrics::counter!("blowfish_ann_replay_ivf_total", "result" => "hit").increment(1);
            (pair.0.expand(&ann), pair.1.expand(&ann))
        } else {
            metrics::counter!("blowfish_ann_replay_ivf_total", "result" => "miss").increment(1);
            let Some((Ok((ivf, ivf_cpu)), Ok((wide, wide_cpu)))) = answers else {
                continue;
            };
            calibration_cpu("ivf", ivf_cpu);
            calibration_cpu("wide", wide_cpu);
            if let Some(kept) = cache
                .replay_ivf
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&answers_key)
            {
                kept.put(
                    &stamp,
                    identity,
                    Arc::new((Compact::of(&ivf), Compact::of(&wide))),
                );
            }
            (ivf, wide)
        };
        ivf_wall += stage.elapsed();
        let (ivf, wide) = (&ivf, &wide);
        let Some(truth) = crate::indexed::union_truth(&[&ann, ivf, wide]) else {
            continue;
        };
        // The cost block repeats each path eight times over, twice (Round CAL1): a replay asks for
        // one block in `COST_STRIDE` samples, since its ratio only needs the trial's average.
        // Until the current trial has its first cost block, every sample feeds one (a stride
        // alone could let a rung accept before any block finished, leaving no ratio).
        let wants_cost = entry
            .calibration
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wants_cost(replayed);
        if wants_cost {
            let stage = Instant::now();
            cost::measure(&scope, &store, state, query, config, context).await;
            cost_wall += stage.elapsed();
        }
        scope.feedback_with_bank(
            crate::indexed::recall(&ann, &truth),
            crate::indexed::recall(ivf, &truth),
            pass.bank_end(i, bank.len()),
        );
        metrics::counter!("blowfish_ann_calibration_samples_total", "truth" => "replay")
            .increment(1);
        replayed += 1;
        drop(permit);
        // A replay while a graph serves paces like the live sampler: the slot is free for foreground
        // queries, and the next sample waits half as long as this one took (never over 20 ms), so
        // replay holds a slot about two thirds of the time at most while it runs. Only a first
        // pass's graph, which does not serve yet, does not wait (Round TU1): every second it takes
        // is a second the foreground stays on the IVF path, which answers a third as many queries
        // as the graph. A verification runs while the foreground is on the graph, so it paces.
        if paces(&mode) {
            let nap = (sample_started.elapsed() / 2).min(Duration::from_millis(20));
            sleep_wall += nap;
            tokio::time::sleep(nap).await;
        }
    }
    tracing::info!(
        replayed,
        why,
        permit_wait_s = permit_wait.as_secs_f64(),
        graph_s = graph_wall.as_secs_f64(),
        ivf_s = ivf_wall.as_secs_f64(),
        cost_s = cost_wall.as_secs_f64(),
        sleep_s = sleep_wall.as_secs_f64(),
        mode = match mode {
            Replay::Fresh => "fresh",
            Replay::Walk => "walk",
            Replay::Verify { .. } => "verify",
        },
        bank = bank.len(),
        seconds = started.elapsed().as_secs_f64(),
        "warm graph calibration replayed"
    );
    replayed
}
/// A replay measures serving cost on one sample in this many (the live sampler measures every one).
const COST_STRIDE: usize = 8;
/// The most banked queries whose IVF answers a replay keeps: one bank.
const REPLAY_ANSWERS: usize = BANK;
/// The most bytes one replay's kept IVF answers hold. A row is a compact `(id, f32)` pair (about
/// 60 bytes), so a full bank at `top_k` 100 would be about 50 MB uncapped; this caps it well below.
/// The bytes are charged to the warm memory budget while held and freed when the replay ends.
const REPLAY_BYTES: usize = 8 << 20;
/// What an IVF answer depends on: the namespace's snapshot and its attribute. It does not depend on
/// any graph, on the trial effort, or on the tier: the replay's IVF plans never walk a graph.
#[derive(Clone, PartialEq, Eq)]
struct ReplayStamp {
    namespace: String,
    generation: chrono::DateTime<chrono::Utc>,
    attribute: String,
    seq: u64,
    manifest_seq: u64,
}
/// An answer reduced to what the controller reads: each row's ID and distance.
struct Compact(Vec<(serde_json::Value, f32)>);
impl Compact {
    fn of(answer: &bf_types::QueryResponse) -> Self {
        Self(
            answer
                .result
                .rows
                .iter()
                .flatten()
                .filter_map(|row| {
                    Some((row.get("id")?.clone(), row.get("$dist")?.as_f64()? as f32))
                })
                .collect(),
        )
    }
    fn bytes(&self) -> usize {
        self.0
            .iter()
            .map(|(id, _)| {
                std::mem::size_of::<(serde_json::Value, f32)>() + id.as_str().map_or(0, str::len)
            })
            .sum()
    }
    /// The answer as a response shaped like `template`, rows holding only `id` and `$dist`.
    fn expand(&self, template: &bf_types::QueryResponse) -> bf_types::QueryResponse {
        let mut out = template.clone();
        out.result.rows = Some(
            self.0
                .iter()
                .map(|(id, dist)| {
                    let mut row = serde_json::Map::new();
                    row.insert("id".into(), id.clone());
                    row.insert("$dist".into(), serde_json::json!(*dist as f64));
                    row
                })
                .collect(),
        );
        out
    }
}
/// The IVF answer and the answer at twice the probes, for one banked query.
type IvfPair = Arc<(Compact, Compact)>;
#[derive(Default)]
struct ReplayAnswers {
    stamp: Option<ReplayStamp>,
    /// Where in the bank the first replay of this snapshot began: a later replay begins there too,
    /// so it meets the queries whose IVF answers are kept before any it has not seen.
    offset: usize,
    answers: BTreeMap<u64, IvfPair>,
    bytes: usize,
    charge: Option<Reservation>,
    /// The replays and the build that hold these answers: they go when the last one lets go.
    holders: usize,
}
impl ReplayAnswers {
    fn reset(&mut self, stamp: &ReplayStamp, offset: usize) {
        self.stamp = Some(stamp.clone());
        self.offset = offset;
        self.answers.clear();
        self.bytes = 0;
        self.charge = None;
    }
    /// The bank position a replay of `stamp`'s snapshot starts at: the one the first replay of it
    /// chose, else `fresh`, which then becomes that one.
    fn start(&mut self, stamp: &ReplayStamp, fresh: usize) -> usize {
        if self.stamp.as_ref() != Some(stamp) {
            self.reset(stamp, fresh);
        }
        self.offset
    }
    /// Whether the warm-up has nothing more to do here: the answers belong to another snapshot, or a
    /// replay (a holder besides the build) has started and computes them itself.
    fn warm_up_done(&self, stamp: &ReplayStamp) -> bool {
        self.stamp.as_ref() != Some(stamp) || self.holders > 1
    }
    fn get(&self, stamp: &ReplayStamp, query: u64) -> Option<IvfPair> {
        if self.stamp.as_ref() != Some(stamp) {
            return None;
        }
        self.answers.get(&query).cloned()
    }
    /// Keep one answer. It is kept only while someone holds the answers (an answer put after the
    /// last holder let go would sit charged with no one to free it) and only for the snapshot the
    /// answers are for: a put for another one is dropped rather than wiping a running replay's.
    fn put(&mut self, stamp: &ReplayStamp, query: u64, pair: IvfPair) {
        if self.holders == 0 || self.stamp.as_ref() != Some(stamp) {
            return;
        }
        let bytes = pair.0.bytes() + pair.1.bytes() + 64;
        if self.answers.len() < REPLAY_ANSWERS
            && self.bytes + bytes <= REPLAY_BYTES
            && self.answers.insert(query, pair).is_none()
        {
            self.bytes += bytes;
            self.charge
                .get_or_insert_with(|| Reservation::force(0))
                .set(self.bytes as u64);
        }
    }
}
/// Holds a namespace attribute's kept IVF answers while a replay or a build needs them, and drops
/// them when the last holder ends, however it ends.
struct ReplayAnswersGuard {
    cache: Arc<Cache>,
    key: (String, String),
}
impl ReplayAnswersGuard {
    fn new(cache: Arc<Cache>, key: (String, String)) -> Self {
        cache
            .replay_ivf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key.clone())
            .or_default()
            .holders += 1;
        Self { cache, key }
    }
}
impl Drop for ReplayAnswersGuard {
    fn drop(&mut self) {
        let mut kept = self
            .cache
            .replay_ivf
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(answers) = kept.get_mut(&self.key) {
            answers.holders = answers.holders.saturating_sub(1);
            if answers.holders == 0 {
                kept.remove(&self.key);
            }
        }
    }
}
impl BankedQuery {
    /// A hash of what makes the query's answer: its vector and parameters.
    fn identity(&self) -> u64 {
        Self::identity_of(&self.vector, self.k, self.offset)
    }
    /// The hash is seeded once per process, so a client cannot choose vectors whose hashes are low
    /// and hold the bank for good, and the vector goes in as one write of its bytes: a graph-served
    /// query costs about a millisecond, and 1,024 separate SipHash writes were 1 percent of it.
    fn identity_of(vector: &[f32], k: usize, offset: usize) -> u64 {
        use std::hash::{BuildHasher, Hasher};
        static SEED: std::sync::LazyLock<foldhash::quality::RandomState> =
            std::sync::LazyLock::new(Default::default);
        let mut h = SEED.build_hasher();
        // SAFETY: an `f32` slice is `len * 4` initialized bytes with no padding, and `u8` has no alignment.
        let bytes =
            unsafe { std::slice::from_raw_parts(vector.as_ptr().cast::<u8>(), vector.len() * 4) };
        h.write(bytes);
        h.write_usize(k);
        h.write_usize(offset);
        h.finish()
    }
}
/// Count the worker CPU a calibration plan used, by plan: `graph`, `ivf`, and `wide` (twice the probes)
/// for a replay's samples, and `cost_graph` and `cost_ivf` for the cost blocks of replay and live samples.
pub(crate) fn calibration_cpu(plan: &'static str, seconds: f64) {
    metrics::counter!("blowfish_ann_calibration_cpu_nanos_total", "plan" => plan)
        .increment((seconds.max(0.) * 1e9) as u64);
}
/// Where the replay stands in its bank: a pass starts with each trial of the controller.
#[derive(Default)]
struct Pass {
    trial: usize,
    from: usize,
}
impl Pass {
    /// A short bank can still advance through several efforts. On NB1, a 500-query bank
    /// reached the old 1,000-sample cap at an effort that fell short of IVF. Budget at least
    /// one full bank of attempts across efforts, while `spent` prevents repeats within one effort.
    fn budget(bank_len: usize) -> usize {
        (bank_len * REPLAY_ROUNDS).max(BANK)
    }

    /// Whether the replay, at cursor `at`, has gone once around a bank of `len` queries since
    /// `trial` began. The cursor moves past a plan that failed too, so counting samples instead
    /// would let a small bank wrap and count a query twice in one window.
    fn spent(&mut self, trial: usize, at: usize, len: usize) -> bool {
        if self.trial != trial {
            *self = Self { trial, from: at };
        }
        at - self.from >= len
    }

    /// The effort and distinct-query count on the last attempt of a pass.
    fn bank_end(&self, at: usize, len: usize) -> Option<(usize, usize)> {
        (at - self.from + 1 == len).then_some((self.trial, len))
    }
}
struct Source {
    builder: HotGraphBuilder,
    sources: Vec<Index<segment::ObjectReader>>,
    locations: Vec<(u32, [u32; 3])>,
}
struct Built {
    graph: HotGraph,
    sources: Arc<Vec<Index<segment::ObjectReader>>>,
    locations: Arc<Locations>,
    source_cpu: f64,
    build_cpu: f64,
    source_wall: f64,
    finish_wall: f64,
    reservation: Reservation,
    ids: IdShare,
    _slot: BuildSlot,
    _running: crate::stop::Running,
}
/// The most leaf-cluster reads in flight while a graph's source is read, and the byte budget they
/// share (the window is the smaller of this count and the budget over the widest cluster, never
/// under 1). The budget bounds a window of two or more reads at 32 MiB; a window clamped to 1 holds
/// one cluster whole, which can be up to 64 MiB, so that is the most one read can hold.
const SOURCE_READ_AHEAD: usize = 16;
const SOURCE_READ_BYTES: usize = 32 << 20;
async fn read_source(
    engine: &Engine,
    set: &SlabSet,
    attribute: &str,
    dims: usize,
    count: usize,
    (metric, vector_type): (bf_vector::Metric, VectorType),
    cancel: &HotCancellation,
) -> Result<Source, ApiError> {
    let mut builder = HotGraphBuilder::for_source(dims, count, metric, vector_type)
        .map_err(segment::index_error)?;
    let mut sources = Vec::new();
    let mut locations = Vec::with_capacity(count);
    for (slab_id, slab) in set.slabs.iter().enumerate() {
        if cancel.cancelled() || engine.0.stop.stopping() {
            return Err(ApiError::new(
                503,
                "warm graph source unavailable or cancelled",
            ));
        }
        let Some((file, _)) = crate::upgrade::files(slab, attribute) else {
            return Err(ApiError::new(
                503,
                "warm graph source unavailable or cancelled",
            ));
        };
        let source = Index::open_with_metadata_len(
            segment::ObjectReader::new(&engine.0.store, file).bypass_cache(),
            file.metadata_len,
        )
        .await
        .map_err(segment::index_error)?;
        if source.vector_type() != vector_type || source.dims() != dims || source.metric() != metric
        {
            return Err(ApiError::new(
                503,
                "warm graph source unavailable or cancelled",
            ));
        }
        // One ranged read per leaf cluster (about 400 KB at 1,024 dimensions), and a tier has
        // thousands of them: read serially from object storage, each waited out its own round
        // trip (182 s of wall for 14 s of CPU on 1M rows, Round F2). A window of reads is in
        // flight at once instead, in order (`buffered`), so the builder still sees the clusters
        // in the same order; the window shrinks with the largest cluster to bound the bytes held.
        let clusters = source.cluster_count();
        let widest = (0..clusters)
            .map(|cluster| source.cluster_rows(cluster))
            .max()
            .unwrap_or(0);
        if widest.saturating_mul(dims * vector_type.width()) > 64 << 20 {
            return Err(ApiError::new(
                503,
                "warm graph source unavailable or cancelled",
            ));
        }
        let window = (SOURCE_READ_BYTES / widest.saturating_mul(dims * vector_type.width()).max(1))
            .clamp(1, SOURCE_READ_AHEAD);
        let mut reads = futures::stream::iter(0..clusters)
            .map(|cluster| source.read_cluster_rows(cluster))
            .buffered(window);
        let mut cluster = 0u32;
        while let Some(read) = reads.next().await {
            if cancel.cancelled() || engine.0.stop.stopping() {
                return Err(ApiError::new(
                    503,
                    "warm graph source unavailable or cancelled",
                ));
            }
            let (ids, packed) = read.map_err(segment::index_error)?;
            locations.extend(
                ids.iter()
                    .enumerate()
                    .map(|(ordinal, &row)| (row, [slab_id as u32, cluster, ordinal as u32])),
            );
            cluster += 1;
            builder
                .append(&ids, &packed, &|| {
                    cancel.cancelled() || engine.0.stop.stopping()
                })
                .map_err(segment::index_error)?;
        }
        drop(reads);
        let context = read_cache::ReadContext {
            admit: false,
            ..read_cache::ReadContext::new(engine.0.read_cache.clone())
        };
        sources.push(
            read_cache::scope(
                context,
                Index::open_with_metadata_len(
                    segment::ObjectReader::new(&engine.0.store, file),
                    file.metadata_len,
                ),
            )
            .await
            .map_err(segment::index_error)?,
        );
    }
    Ok(Source {
        builder,
        sources,
        locations,
    })
}
// Production priority is tested separately from constructor correctness. A SCHED_IDLE
// worker can be starved indefinitely by unrelated builds on a shared Linux test host.
fn background_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: both calls affect only this worker on Linux. Idle scheduling yields
    // to serving work; nice 19 remains a fallback when a sandbox denies it.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        let priority = libc::sched_param { sched_priority: 0 };
        libc::sched_setscheduler(0, libc::SCHED_IDLE, &priority);
    }
    #[cfg(target_os = "macos")]
    // SAFETY: the QoS call changes only the calling worker's scheduling class.
    unsafe {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(
                class: libc::c_uint,
                priority: libc::c_int,
            ) -> libc::c_int;
        }
        // QOS_CLASS_UTILITY from Apple's sys/qos.h (the libc enum is not reexported).
        pthread_set_qos_class_self_np(0x11, 0);
    }
}

/// Construction workers: a third of the cores, between two and six. The build is bound by random
/// reads of main memory, so each worker adds bandwidth pressure that idle scheduling cannot
/// remove. Round GB1 measured a 16-core host serving 16 IVF clients: up to six workers left
/// foreground p99 within 5% of the old two-worker build, and eight raised it by half.
fn build_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(2, |n| n.get() / 3)
        .clamp(2, 6)
}
/// The threads that build a stitch (Round G52), at normal priority. A stitch is seconds of work
/// (4 s idle on 10 threads) that a plan serves slower without, and on the background pool
/// under a saturating query load it took 139.6 s in process (Linux idle scheduling; 144 s on the
/// M4) against 1.3 s on two normal threads. Its peak memory is charged like any build's.
fn stitch_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(build_threads())
            .thread_name(|n| format!("warm-stitch-{n}"))
            .build()
            .expect("warm graph stitch pool")
    })
}
/// The graph build's crew: the build pool's guaranteed workers, plus the spare cores while no query,
/// write, or index pass runs (Round GB2). The helpers are the recluster's (`recluster::Phase`): they
/// claim batches through one cursor and park between batches whenever foreground work exists, so
/// they add no memory-bandwidth pressure while queries run, which is what capped Round GB1's pool.
/// A helper claims at most as many points as fit the recluster's latency budget (`ns_per_item` each,
/// at least one), so a query waits at most that long for its core. Helpers run at background
/// priority; the pool's workers run at normal priority and never rest (Round TU1): a graph that is
/// built pays back about three times the CPU of the IVF path it replaces, and the build only starts
/// when its forecast saving is twice its cost, so every second a rest adds is a second more on the
/// slower path. The kernel's fair share bounds the workers under saturation (two of the 16 runnable
/// threads on a six-core server). With no spare
/// core, or another phase holding them, the batches are the same size capped at [`GRAPH_BATCH`]
/// points, so the latency bound per batch holds in every regime.
#[derive(Default)]
struct BuildCrew {
    /// CPU nanoseconds the helper threads spent, added as each leaves. The build pool's own threads
    /// are not in it: their CPU is read from the pool (`pool().broadcast`), which the helpers, being
    /// scoped threads that end with every batch run, are not part of.
    helper_cpu_ns: AtomicU64,
}
/// Adds its thread's CPU time since creation to a counter when it drops.
struct CpuGuard<'a> {
    counter: &'a AtomicU64,
    started: f64,
}
impl<'a> CpuGuard<'a> {
    fn new(counter: &'a AtomicU64) -> Self {
        Self {
            counter,
            started: thread_cpu(),
        }
    }
}
impl Drop for CpuGuard<'_> {
    fn drop(&mut self) {
        let spent = (thread_cpu() - self.started).max(0.);
        self.counter
            .fetch_add((spent * 1e9) as u64, Ordering::Relaxed);
    }
}
impl BuildCrew {
    /// CPU seconds the helpers have spent so far.
    fn helper_cpu(&self) -> f64 {
        self.helper_cpu_ns.load(Ordering::Relaxed) as f64 / 1e9
    }
    /// CPU seconds of the build so far: the pool's threads, and the helpers that have finished.
    fn build_cpu(&self) -> f64 {
        pool().broadcast(|_| thread_cpu()).into_iter().sum::<f64>() + self.helper_cpu()
    }
}
/// The most points per batch, with or without helpers.
const GRAPH_BATCH: usize = 16;
#[allow(clippy::needless_lifetimes)]
impl bf_vector::warm_graph::Crew for BuildCrew {
    fn run<'a>(
        &self,
        items: usize,
        ns_per_item: u64,
        make: &'a (dyn Fn() -> Box<dyn FnMut(std::ops::Range<usize>) + 'a> + Sync),
    ) {
        let small = crate::recluster::items_within_budget(ns_per_item, 128);
        crate::recluster::Phase::new_yielding(items, small, small.min(GRAPH_BATCH)).for_chunks(
            items,
            || {
                // A thread outside the pool is a helper: it runs only on spare cores, so it
                // yields to everything else, and its CPU is counted when it leaves. The pool's
                // workers keep normal priority: at idle priority they got almost no CPU while
                // queries saturated the cores, and the build never finished. Fair share between
                // them and the query threads bounds their share instead.
                let guard = rayon::current_thread_index().is_none().then(|| {
                    #[cfg(not(all(test, target_os = "linux")))]
                    background_priority();
                    CpuGuard::new(&self.helper_cpu_ns)
                });
                (make(), guard)
            },
            |(work, _), batch| work(batch),
        );
    }
}
fn pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(build_threads())
            .thread_name(|n| format!("warm-graph-{n}"))
            .build()
            .expect("warm graph CPU pool")
    })
}
impl Engine {
    async fn construct_hot_graph(
        &self,
        ns: &str,
        attribute: &str,
        set: &SlabSet,
        cancel: &HotCancellation,
        _slot: BuildSlot,
        first: Option<tokio::sync::mpsc::UnboundedSender<Arc<Entry>>>,
    ) -> Result<Option<Entry>, ApiError> {
        let start = Instant::now();
        let wal = Wal::new(self.0.store.clone(), ns).map_err(segment::index_error)?;
        let Some((_, manifest)) = wal.latest_manifest().await.map_err(segment::index_error)? else {
            return Ok(None);
        };
        if manifest.deleted
            || !manifest
                .ann_tiers
                .get(attribute)
                .is_some_and(|sets| sets.iter().any(|s| s.dir.key == set.dir.key))
        {
            return Ok(None);
        }
        let Some((dims, vector_type)) =
            manifest.schema.get(attribute).and_then(segment::dense_type)
        else {
            return Ok(None);
        };
        let metric = match manifest.distance_metric {
            DistanceMetric::CosineDistance => bf_vector::Metric::CosineDistance,
            DistanceMetric::EuclideanSquared => bf_vector::Metric::EuclideanSquared,
        };
        let Some(count) = set
            .slabs
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.row_count as usize))
        else {
            return Ok(None);
        };
        let workers = self.0.config.query_concurrency.max(1);
        let Some(metadata) = set
            .slabs
            .iter()
            .filter_map(|s| crate::upgrade::files(s, attribute))
            .try_fold(0u64, |sum, (file, _)| sum.checked_add(file.metadata_len))
        else {
            return Ok(None);
        };
        let Some(estimate) = HotGraph::reservation(
            count,
            dims,
            workers,
            build_threads().max(crate::recluster::spare_cores()),
        )
        .and_then(|n| n.checked_add(metadata.saturating_mul(3)))
        .and_then(|n| n.checked_add(count as u64 * 20))
        // The first pass's graph (flat links, row tables) is built while the adjacency lives on.
        .and_then(|n| n.checked_add(count as u64 * HotGraph::OWN_BYTES_PER_ROW))
        .and_then(|n| n.checked_add(1 << 20)) else {
            return Ok(None);
        };
        let limit = bf_alloc::memory_limit_bytes();
        let foreground = FOREGROUND.load(Ordering::Acquire);
        let cap = limit.saturating_mul(4) / 5;
        // The build's own reservation is counted once, against the process budget (`cap` less the
        // caches' static `FOREGROUND` share), and once more against memory the cgroup can really
        // give: that excludes reclaimable page cache, which the kernel evicts before it would
        // kill anything. The only extra margin is `build_floor`, since the reservation already
        // carries its own stated 1/16 margin.
        if !memory_available(estimate.saturating_add(build_floor(limit))) {
            return Ok(None);
        }
        let mut reserved = Reservation::new(estimate, cap.saturating_sub(foreground));
        if reserved.is_none() {
            let key = Key {
                namespace: ns.into(),
                generation: manifest.created_at,
                attribute: attribute.into(),
                tier: set.dir.key.clone(),
            };
            let benefit = self
                .0
                .hot_graph
                .entries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
                .map_or(0., |h| h.rate_at(Instant::now()) * h.ivf_seconds * 0.5);
            make_room(estimate, benefit / estimate.max(1) as f64);
            reserved = Reservation::new(estimate, cap.saturating_sub(foreground));
        }
        let Some(reservation) = reserved else {
            return Ok(None);
        };
        let c = cancel.clone();
        let stop = self.0.stop.clone();
        let engine = self.clone();
        let source_set = set.clone();
        let source_attribute = attribute.to_owned();
        let runtime = tokio::runtime::Handle::current();
        // Source decoding and graph construction run on the same two-worker
        // pool, at normal priority (its crew batches rest while queries run). The worker owns its charge even if its waiter is aborted.
        let worker_running = self.0.stop.track();
        let mut built = tokio::task::spawn_blocking(move || {
            pool().install(|| {
                let _busy = bf_alloc::busy();
                let source_started = thread_cpu();
                let source_wall_started = Instant::now();
                let source = read_source(
                    &engine,
                    &source_set,
                    &source_attribute,
                    dims,
                    count,
                    (metric, vector_type),
                    &c,
                );
                let Source { builder, sources, locations } = {
                    let _counted = crate::query_worker::BlockingGuard::new();
                    runtime.block_on(async {
                    tokio::select! {
                        biased;
                        () = stop.stopped() => Err(ApiError::new(503, "warm graph build cancelled")),
                        source = source => source,
                    }
                    })?
                };
                let source_cpu = (thread_cpu() - source_started).max(0.);
                let source_wall = source_wall_started.elapsed().as_secs_f64();
                let finish_started = Instant::now();
                let crew = Arc::new(BuildCrew::default());
                let before = crew.build_cpu();
                let checks = AtomicU64::new(0);
                let cancelled = || c.cancelled() || stop.stopping() || overcommitted()
                    || (checks.fetch_add(1, Ordering::Relaxed).is_multiple_of(16384) && !memory_available(build_floor(limit) / 2));
                let sources = Arc::new(sources);
                let locations = Arc::new(Locations::new(locations));
                let mut reservation = reservation;
                let ids = IdShare::default();
                let graph = match &first {
                    // Round G41: the graph is servable after its first pass. Hand it over as an entry
                    // of its own (the codes and the source handles are shared) and carry on with the
                    // second pass; the caller swaps the finished graph in.
                    Some(tx) => builder
                        .with_crew(crew.clone())
                        .finish_staged(
                            &bf_vector::warm_graph::Plan::production(),
                            |graph| {
                                let cpu = crew.build_cpu();
                                let phases = graph.phases();
                                tracing::info!(
                                    rows = count,
                                    seconds = start.elapsed().as_secs_f64(),
                                    bits_wall = phases.bits,
                                    pass1_wall = phases.pass1,
                                    layout_wall = phases.layout,
                                    "warm graph first pass built; calibrating recall while the second pass builds"
                                );
                                let charge = reservation.split(graph.own_bytes());
                                let entry = Entry::new(
                                    graph,
                                    sources.clone(),
                                    locations.clone(),
                                    charge,
                                    workers,
                                    (cpu - before).max(0.),
                                    source_cpu,
                                    start.elapsed().as_secs_f64(),
                                    estimate,
                                    ids.clone(),
                                );
                                let _ = tx.send(Arc::new(entry));
                                Ok(())
                            },
                            &cancelled,
                        )
                        .map(|(graph, _)| graph),
                    None => builder.with_crew(crew.clone()).finish(&cancelled),
                }
                .map_err(segment::index_error)?;
                let after = crew.build_cpu();
                Ok::<_, ApiError>(Built { graph, sources, locations, source_cpu, build_cpu: (after-before).max(0.), source_wall, finish_wall: finish_started.elapsed().as_secs_f64(), reservation, ids, _slot, _running: worker_running })
            })
        }).await.map_err(segment::index_error)??;
        let current = wal.latest_manifest().await.map_err(segment::index_error)?;
        if cancel.cancelled()
            || self.0.stop.stopping()
            || !current.is_some_and(|(_, m)| {
                !m.deleted
                    && m.created_at == manifest.created_at
                    && m.ann_tiers
                        .get(attribute)
                        .is_some_and(|sets| sets.iter().any(|s| s.dir.key == set.dir.key))
            })
        {
            return Ok(None);
        }
        let resident = built.graph.resident_bytes()
            + built.sources.iter().map(Index::resident_bytes).sum::<u64>()
            + built.locations.resident_bytes();
        // The resident row-to-ID table (8 or 16 bytes per row, built lazily by the first ID-only query)
        // belongs to this graph's charge, so it is part of what the shrunken reservation keeps.
        let retained = HotGraph::with_margin(
            resident
                + count as u64 * IdTable::MAX_ROW_BYTES
                + (count as u64).div_ceil(32) * 8 * workers as u64
                + workers as u64 * (2 << 20),
        );
        if retained > built.reservation.0 {
            return Ok(None);
        }
        built.reservation.shrink(retained);
        tracing::info!(
            rows = count,
            seconds = start.elapsed().as_secs_f64(),
            resident_bytes = resident,
            reserved_bytes = retained,
            source_wall = built.source_wall,
            source_cpu = built.source_cpu,
            encode_wall = built.graph.phases().encode,
            finish_wall = built.finish_wall,
            finish_cpu = built.build_cpu,
            bits_wall = built.graph.phases().bits,
            pass1_wall = built.graph.phases().pass1,
            pass2_wall = built.graph.phases().pass2,
            layout_wall = built.graph.phases().layout,
            "warm graph constructed; calibrating recall"
        );
        Ok(Some(Entry::new(
            built.graph,
            built.sources,
            built.locations,
            built.reservation,
            workers,
            built.build_cpu,
            built.source_cpu,
            start.elapsed().as_secs_f64(),
            estimate,
            built.ids,
        )))
    }
}
pub(crate) fn available(
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    k: usize,
) -> bool {
    if overcommitted() {
        trim();
        return false;
    }
    let Some(scope) = current() else {
        return false;
    };
    scope
        .cache
        .ready(&scope.namespace, state, attribute, set)
        .is_some_and(|e| {
            k > 0
                && k <= MAX_K
                && e.graph.len() >= k
                && vector.len() == e.graph.dims()
                && vector.iter().any(|x| *x != 0.)
                && (scope.trial
                    || e.calibration
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .usable)
        })
}
/// Whether a usable graph serves this tier now, for any query: the graph is ready, calibrated
/// usable, and the memory is not overcommitted (the same conditions as [`available`] without a
/// query's `k` and vector). While it holds, the compiled tier's memory is dead weight.
pub(crate) fn serving(state: &NamespaceState, attribute: &str, set: &SlabSet) -> bool {
    if overcommitted() {
        return false;
    }
    let Some(scope) = current() else {
        return false;
    };
    scope
        .cache
        .ready(&scope.namespace, state, attribute, set)
        .is_some_and(|e| {
            e.calibration
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .usable
        })
}
pub(crate) fn mask_eligible(
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    mask: Option<&Arc<RoaringBitmap>>,
    k: usize,
) -> bool {
    if mask.is_none() {
        return true;
    }
    let Some(scope) = current() else {
        return false;
    };
    mask_eligible_in(
        &scope.cache,
        &scope.namespace,
        state,
        attribute,
        set,
        mask,
        k,
    )
}
fn mask_eligible_in(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    mask: Option<&Arc<RoaringBitmap>>,
    k: usize,
) -> bool {
    let Some(mask) = mask else {
        return true;
    };
    let entry = cache.ready(namespace, state, attribute, set);
    let Some(entry) = entry else {
        return false;
    };
    let live = {
        let mut cached = entry.mask_live.lock().unwrap_or_else(|e| e.into_inner());
        match cached.as_ref() {
            Some((old, live)) if old.upgrade().is_some_and(|m| Arc::ptr_eq(&m, mask)) => *live,
            _ => {
                let live = entry.graph.live_count(mask);
                *cached = Some((Arc::downgrade(mask), live));
                live
            }
        }
    };

    if live >= k && live.saturating_mul(10) >= entry.graph.len().saturating_mul(9) {
        return true;
    }
    let key = KeyRef::new(namespace, state, attribute, set);
    let mut entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = entries.get_mut(&key as &dyn KeyView) {
        // The demand is unchanged by the deletes, so `first` stays: the tier that replaces this one
        // (a repack) inherits it and does not earn the dwell gate again (Round G38). The retry
        // window alone holds this tier back, as the reset of `first` did.
        h.ready = None;
        h.retry = Instant::now() + RETRY;
    }
    false
}
struct ScratchLoan<'a> {
    entry: &'a Entry,
    scratch: Option<HotScratch>,
}
impl Drop for ScratchLoan<'_> {
    fn drop(&mut self) {
        if let Some(s) = self.scratch.take() {
            self.entry
                .scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(s);
        }
    }
}
/// Rows kept by SQ8 distance for the exact rerank of a filtered scan or walk, for `k` wanted rows: twice
/// `k`, and no fewer than that for the largest page the walk serves. The rule was three times `k` (at
/// least 30). Round QF1b measured 1.5 times `k` on NB1 (1,000,000 rows, 1,024 dimensions) with no recall
/// loss, but the brute-force fallback and retry tests of the broad filtered walk (a 1.7 thousand row
/// fixture whose mask lies beyond the first beam) read 8 of 10 at 15 and pass at 20, so 15 is the edge
/// and 20 the rule. The exact rerank (a cache lookup, a read, and a checksum per row) is a third fewer
/// rows than at 30.
fn filtered_shortlist(k: usize) -> usize {
    (k * 2).max(WALK_MAX_K * 2)
}
/// Rows the one-bit screen keeps for the SQ8 rescore of a filtered scan, beyond 100 per wanted row.
/// Round G15 measured full NQ (2.68M rows): for `k` 10 a screen of 5,000 rows keeps recall@10 at
/// 1.000 for filters from 0.5 to 20 percent of the rows, where 1,000 to 2,000 lose 0.002 to 0.003.
/// Round F3 measured NB1 (1M rows, 1,024 dimensions) at 1,000 (a screen of 2,000 at `k` 10): recall@10
/// 0.9998 to 1.000 on `bucket < 50`, `bucket < 10`, and `lang = de and bucket < 50` (1.000 at 5,000), and
/// 0.998 to 0.999 on `lang = de` (0.999). Round QF1b tried 100 rows per wanted row (1,000 at `k` 10) on
/// one graph: 1.15 times the q/s on the two bucket filters, but recall@10 fell 0.0004 and 0.0002 there
/// and 0.0020 on `lang = de` (0.9982 to 0.9962), so the screen stays at 2,000 for `k` 10.
const SCAN_SCREEN_BASE: usize = 1000;
fn scan_screen(k: usize) -> usize {
    SCAN_SCREEN_BASE + 100 * k
}
/// The most allowed rows a filtered query scans, as a share of the graph's rows (1 in
/// `SCAN_SHARE`, 12.5%). The scan screens each allowed row's 128-byte one-bit code, rescores the
/// best few thousand with SQ8, and reranks the best few exactly. While few queries are in flight
/// (`fan_out`, the IVF probes' rule) it splits across the query pool, so one client is not held to
/// one core. Round G15b measured it against the IVF tier on full NQ: one client is 1.9x to 2.4x
/// faster at 10% and ties at 20%, and 16 clients match the serial scan at every filter (3.4x to
/// 8x IVF up to 10%). Above the share the IVF tier answers.
const SCAN_SHARE: usize = 8;
/// The widest filter eligible for the regular scan after a walk declines (Round F3): 1 in 4. Below
/// `SCAN_SHARE` the scan is the answer. Between the two the post-filter walk answers a query whose
/// neighbors mostly pass the filter, and the scan answers one it would starve on (a filter
/// correlated with the vectors, `lang = de` for a query in another language), where the walk would
/// have run its whole beam, found fewer than `k` rows, and sent the query to the IVF probes.
/// A short walk above this share has a separate cost limit for using the same scan (Round F7).
const SCAN_FALLBACK_SHARE: usize = 4;
/// Whether a ready graph answers a filtered query by scanning the codes of its `allowed` rows.
pub(crate) fn scan_eligible(
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    k: usize,
    allowed: &RoaringBitmap,
) -> bool {
    let Some(scope) = current() else {
        return false;
    };
    scan_eligible_in(
        &scope.cache,
        &scope.namespace,
        state,
        attribute,
        set,
        vector,
        k,
        allowed,
    )
}
#[allow(clippy::too_many_arguments)]
fn scan_eligible_in(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    k: usize,
    allowed: &RoaringBitmap,
) -> bool {
    if overcommitted() {
        return false;
    }
    cache
        .ready(namespace, state, attribute, set)
        .is_some_and(|e| {
            k > 0
                && k <= SCAN_MAX_K
                && e.graph.can_scan()
                && vector.len() == e.graph.dims()
                && vector.iter().any(|x| *x != 0.)
                && !allowed.is_empty()
                && allowed.len().saturating_mul(SCAN_FALLBACK_SHARE as u64) <= e.graph.len() as u64
        })
}
/// The most allowed rows a post-filter walk's beam is asked to hold, per wanted row. Round G27
/// measured full NQ at degree 32 and `k` 10: 40 gives recall@10 0.988 (50 percent filter) and 0.993
/// (20 percent) against IVF's 0.983 and 0.994, and 80 gives 0.993 and 0.995, so 80 was the first
/// setting at or above IVF's recall on both. Round G46 moved the graph to degree 48, which at 40
/// holds the recall degree 32 had at 80 within 0.001 on the shipped builds (random masks of 50, 25,
/// and 12 percent, two builds each: 0.9960 to 0.9990 against 0.9964 to 0.9996; at 30 the 50 percent
/// mask falls 0.0012 to 0.0018 short). It is also what [`broad_scan_budget`] takes as the beam at the
/// walk and scan crossover. Round QF1 tried tying it to the calibrated beam and dropped that: a filtered
/// walk's recall must not depend on how easily the graph calibrated.
const WALK_BEAM_PER_ROW: f64 = 40.;
/// The widest beam of a post-filter walk (40 times `k` 10 at the 1-in-8 share is 3,200).
const WALK_BEAM_MAX: usize = 8192;
/// The most rows a post-filter walk is measured for.
const WALK_MAX_K: usize = 10;
/// The beam of a post-filter walk for `k` wanted rows when `allowed` of `rows` are allowed, or
/// `None` when the filter is narrow enough (under 1 in `SCAN_SHARE`) for the code scan to answer.
fn walk_beam(k: usize, allowed: u64, rows: usize, calibrated: usize) -> Option<usize> {
    if k == 0 || k > WALK_MAX_K || allowed.saturating_mul(SCAN_SHARE as u64) <= rows as u64 {
        return None;
    }
    let beam = (WALK_BEAM_PER_ROW * k as f64 * rows as f64 / allowed as f64).ceil() as usize;
    Some(beam.clamp(calibrated, WALK_BEAM_MAX.max(calibrated)))
}
/// Filters up to this share of the graph (1 in 3) get a pilot walk before the real one.
const PILOT_SHARE: usize = 3;
/// The beam of the pilot walk. It only has to estimate how many of a query's nearest rows pass.
const PILOT_BEAM: usize = 64;
/// One beam slot of a walk costs about as much as screening this many allowed rows by one-bit
/// code. Round F2's box (Graviton3) measured a post-filter walk at 3.1 ms for a beam of 800 (about
/// 4 us a slot) and the code scan at 29 ns a row (Round G48), so 4 us over 29 ns is 138; 150 keeps
/// the walk when it is close.
const SCAN_ROWS_PER_BEAM: f64 = 150.;
/// The beam a post-filter walk runs after a pilot of [`PILOT_BEAM`] slots found `passes` rows that
/// pass the filter, or `None` when the code scan is the cheaper answer (`scan_ok` says it can serve).
/// The unfiltered walk is sized so its beam holds [`WALK_BEAM_PER_ROW`] x `k` passing rows: the rule
/// `walk_beam` gives for a filter spread evenly (a beam of `40 x k / share`), applied to the pass
/// rate the query's own neighborhood shows. A query inside a cluster the filter keeps (a German
/// query under `lang = de`) passes about every row, so it needs a beam of about `40 x k`, not
/// `40 x k / share`. One outside it passes few, so its beam would be as wide as the cap or wider:
/// the scan costs less, and does not miss.
fn pilot_beam(
    k: usize,
    allowed: u64,
    calibrated: usize,
    beam_full: usize,
    passes: usize,
    scan_ok: bool,
) -> Option<usize> {
    let want = WALK_BEAM_PER_ROW * k as f64;
    let rate = passes as f64 / PILOT_BEAM as f64;
    let need = if rate > 0. {
        want / rate
    } else {
        f64::INFINITY
    };
    if scan_ok && need * SCAN_ROWS_PER_BEAM > allowed as f64 {
        return None;
    }
    Some((need.ceil().min(usize::MAX as f64) as usize).clamp(calibrated, beam_full.max(calibrated)))
}
/// Whether a ready graph over `rows` rows can answer a filtered query for `wanted` rows when the
/// filter allows `allowed` of them: the code scan serves up to `SCAN_MAX_K` rows of a filter under
/// `SCAN_FALLBACK_SHARE`, and the post-filter walk serves up to `WALK_MAX_K` rows of a broader one.
fn servable(wanted: usize, allowed: u64, rows: u64) -> bool {
    allowed > 0
        && ((wanted <= SCAN_MAX_K && allowed.saturating_mul(SCAN_FALLBACK_SHARE as u64) <= rows)
            || walk_beam(wanted, allowed, rows as usize, 0).is_some())
}
/// Whether a ready graph may answer a filtered query by the unfiltered walk, post-filtered.
pub(crate) fn walk_eligible(
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    k: usize,
    allowed: &RoaringBitmap,
) -> bool {
    let Some(scope) = current() else {
        return false;
    };
    walk_eligible_in(
        &scope.cache,
        &scope.namespace,
        state,
        attribute,
        set,
        vector,
        k,
        allowed,
    )
}
#[allow(clippy::too_many_arguments)]
fn walk_eligible_in(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    k: usize,
    allowed: &RoaringBitmap,
) -> bool {
    if overcommitted() || allowed.is_empty() {
        return false;
    }
    cache
        .ready(namespace, state, attribute, set)
        .is_some_and(|e| {
            let c = e.calibration.lock().unwrap_or_else(|e| e.into_inner());
            c.usable
                && k > 0
                && e.graph.len() >= k
                && vector.len() == e.graph.dims()
                && vector.iter().any(|x| *x != 0.)
                && walk_beam(
                    k,
                    allowed.len(),
                    e.graph.len(),
                    c.quality.serving.unwrap_or(c.quality.trial),
                )
                .is_some()
        })
}
/// The beam the calibration serves unfiltered queries at.
fn calibrated_beam(entry: &Entry) -> usize {
    let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
    c.quality.serving.unwrap_or(c.quality.trial)
}
/// How many of the `PILOT_BEAM` rows nearest the query pass the filter: one short unfiltered walk.
fn pilot_passes(entry: &Entry, vector: &[f32], mask: &RoaringBitmap) -> Result<usize, ApiError> {
    let started = thread_cpu();
    let scratch = entry
        .scratch
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_else(|| entry.graph.scratch());
    let mut loan = ScratchLoan {
        entry,
        scratch: Some(scratch),
    };
    let beam = PILOT_BEAM;
    let (hits, _) = entry
        .graph
        .candidates(
            vector,
            beam,
            beam,
            Some(mask),
            loan.scratch.as_mut().unwrap(),
        )
        .map_err(segment::index_error)?;
    drop(loan);
    entry.phase_cpu[0].fetch_add(
        ((thread_cpu() - started).max(0.) * 1e9) as u64,
        Ordering::Relaxed,
    );
    Ok(hits.len() * PILOT_BEAM / beam.max(1))
}
/// The beam of a filtered walk over `mask`, from the graph's calibration, the filter's share, and
/// (for a broad filter) a pilot walk; or `None` when the walk should not run (the code scan or the
/// IVF probes answer instead). Shared by the document path and the typed path. The caller holds
/// the entry's slot, which the pilot's search needs.
#[allow(clippy::too_many_arguments)]
fn walk_beam_for(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    mask: &RoaringBitmap,
    k: usize,
    entry: &Entry,
) -> Option<usize> {
    let ef = {
        let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
        if !c.usable {
            return None;
        }
        walk_beam(
            k,
            mask.len(),
            entry.graph.len(),
            c.quality.serving.unwrap_or(c.quality.trial),
        )?
    };
    let rows = entry.graph.len() as u64;
    if mask.len().saturating_mul(PILOT_SHARE as u64) <= rows {
        // Like the walk itself, a pilot that cannot run declines to the filtered path.
        let passes = pilot_passes(entry, vector, mask).ok()?;
        let scan_ok = scan_eligible_in(cache, namespace, state, attribute, set, vector, k, mask);
        pilot_beam(k, mask.len(), calibrated_beam(entry), ef, passes, scan_ok)
    } else {
        Some(ef)
    }
}
/// Answer a filtered query from the post-filter walk. A short broad walk can scan the graph's
/// filtered codes or retry from nearby allowed rows. Rerank the resulting shortlist exactly.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn walk(
    store: &Storage,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    at: &Placement,
    vector: &[f32],
    mask: Arc<RoaringBitmap>,
    k: usize,
    columns: &BTreeSet<String>,
) -> Result<Option<(BTreeMap<Id, f64>, BTreeMap<Id, Document>)>, ApiError> {
    let Some(scope) = current() else {
        return Ok(None);
    };
    let Some(entry) = scope.cache.ready(&scope.namespace, state, attribute, set) else {
        return Ok(None);
    };
    let Some(_permit) = take_slot(&entry, "search_filtered") else {
        return Ok(None);
    };
    let Some(ef) = walk_beam_for(
        &scope.cache,
        &scope.namespace,
        state,
        attribute,
        set,
        vector,
        &mask,
        k,
        &entry,
    ) else {
        return Ok(None);
    };
    match search_entry(
        store,
        state,
        set,
        at,
        vector,
        Some(mask),
        k,
        columns,
        &entry,
        GraphSearch::FilteredWalk(ef),
    )
    .await
    {
        Ok(found) => {
            if found.is_some() {
                scope.cache.answers.fetch_add(1, Ordering::Relaxed);
            }
            Ok(found)
        }
        Err(error) => {
            tracing::debug!(%error, "warm graph walk declined");
            Ok(None)
        }
    }
}
/// Answer a filtered query from the ready graph's codes: score only the `mask` rows, keep the
/// best few by SQ8 distance, and rerank them exactly. `None` when the graph cannot answer.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn scan(
    store: &Storage,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    at: &Placement,
    vector: &[f32],
    mask: Arc<RoaringBitmap>,
    k: usize,
    columns: &BTreeSet<String>,
) -> Result<Option<(BTreeMap<Id, f64>, BTreeMap<Id, Document>)>, ApiError> {
    if !scan_eligible(state, attribute, set, vector, k, &mask) {
        return Ok(None);
    }
    let Some(scope) = current() else {
        return Ok(None);
    };
    let entry = scope.cache.ready(&scope.namespace, state, attribute, set);
    let Some(entry) = entry else {
        return Ok(None);
    };
    match search_entry(
        store,
        state,
        set,
        at,
        vector,
        Some(mask),
        k,
        columns,
        &entry,
        GraphSearch::Scan,
    )
    .await
    {
        Ok(found) => {
            // A scan never feeds the beam calibration: its recall does not depend on the beam.
            if found.is_some() {
                scope.cache.answers.fetch_add(1, Ordering::Relaxed);
            }
            Ok(found)
        }
        Err(error) => {
            tracing::debug!(%error, "warm graph scan declined; using IVF");
            Ok(None)
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) async fn search(
    store: &Storage,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    at: &Placement,
    vector: &[f32],
    mask: Option<Arc<RoaringBitmap>>,
    navigate: Option<Arc<RoaringBitmap>>,
    k: usize,
    columns: &BTreeSet<String>,
) -> Result<Option<(BTreeMap<Id, f64>, BTreeMap<Id, Document>)>, ApiError> {
    let Some(scope) = current() else {
        return Ok(None);
    };
    let candidate = scope
        .candidate
        .as_ref()
        .filter(|(key, _)| *key == KeyRef::new(&scope.namespace, state, attribute, set).owned());
    let entry = match candidate {
        Some((_, entry)) => Some(entry.clone()),
        None => scope.cache.ready(&scope.namespace, state, attribute, set),
    };
    let Some(entry) = entry else {
        return Ok(None);
    };
    let ef = {
        let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
        if !scope.trial && !c.usable {
            return Ok(None);
        }
        if scope.trial {
            c.quality.trial
        } else {
            c.quality.serving.unwrap_or(c.quality.trial)
        }
    };
    if k == 0
        || k > MAX_K
        || entry.graph.len() < k
        || vector.len() != entry.graph.dims()
        || !HotGraph::accepts_query(entry.graph.euclidean(), vector)
    {
        return Ok(None);
    }
    if !mask_eligible(state, attribute, set, mask.as_ref(), k) {
        return Ok(None);
    }
    let Some(_permit) = take_slot(&entry, "search") else {
        return Ok(None);
    };
    if columns.is_empty()
        && entry.ids.get().is_none()
        && !entry.ids_started.swap(true, Ordering::AcqRel)
    {
        tokio::spawn(build_id_table(
            store.clone(),
            state.clone(),
            set.clone(),
            at.clone(),
            entry.clone(),
        ));
    }
    let result = search_entry(
        store,
        state,
        set,
        at,
        vector,
        navigate,
        k,
        columns,
        &entry,
        GraphSearch::Walk(ef),
    )
    .await;
    match result {
        Ok(Some(found)) => {
            if let Some(used) = scope
                .used
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
            {
                used.push((
                    KeyRef::new(&scope.namespace, state, attribute, set).owned(),
                    entry.clone(),
                ));
            }
            scope.cache.answers.fetch_add(1, Ordering::Relaxed);
            Ok(Some(found))
        }
        Ok(None) => Ok(None),
        Err(error) => {
            tracing::debug!(%error,"warm graph declined; using IVF");
            Ok(None)
        }
    }
}
/// The graph's exactly reranked top `k` as `(row, distance)`, nearest first, or `None` when the
/// graph cannot supply `k` rows. Shared by the document path and the typed ID-only path.
async fn ranked_rows(
    vector: &[f32],
    mask: Option<&Arc<RoaringBitmap>>,
    k: usize,
    entry: &Entry,
    search: GraphSearch,
) -> Result<Option<Vec<(u32, f32)>>, ApiError> {
    let mut retry = None;
    let ranked = ranked_rows_inner(vector, mask, k, entry, search, &mut retry).await;
    if let Some(outcome) = retry {
        metrics::counter!("blowfish_warm_filtered_walk_retry_total", "outcome" => outcome)
            .increment(1);
        #[cfg(test)]
        RETRY_OUTCOMES[["complete", "short", "error"]
            .iter()
            .position(|o| *o == outcome)
            .unwrap()]
        .fetch_add(1, Ordering::Relaxed);
    }
    ranked
}

/// Test hooks: how many retries ended complete, short, and in error, and the retry budget in rows
/// (0 leaves [`broad_scan_budget`]), because the real budget is hundreds of thousands of rows.
#[cfg(test)]
static RETRY_OUTCOMES: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
#[cfg(test)]
static RETRY_BUDGET: AtomicU64 = AtomicU64::new(0);

/// The row count above which a short filtered walk retries from nearby rows instead of an IVF.
fn retry_budget(k: usize, beam: usize) -> f64 {
    #[cfg(test)]
    if let rows @ 1.. = RETRY_BUDGET.load(Ordering::Relaxed) {
        return rows as f64;
    }
    broad_scan_budget(k, beam)
}

/// [`ranked_rows`], reporting the retry's outcome through `retry`: `None` when no retry ran,
/// else `"complete"` (the exactly reranked page holds `k` rows), `"short"`, or `"error"`.
async fn ranked_rows_inner(
    vector: &[f32],
    mask: Option<&Arc<RoaringBitmap>>,
    k: usize,
    entry: &Entry,
    search: GraphSearch,
    retry: &mut Option<&'static str>,
) -> Result<Option<Vec<(u32, f32)>>, ApiError> {
    entry.searches.fetch_add(1, Ordering::Relaxed);
    let navigation_started = thread_cpu();
    #[cfg(all(test, target_os = "macos"))]
    let counter_started = nav_probe::begin();
    let scratch = entry
        .scratch
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_else(|| entry.graph.scratch());
    let mut loan = ScratchLoan {
        entry,
        scratch: Some(scratch),
    };
    let (hits, evaluations) = match (search, mask) {
        (GraphSearch::Scan, Some(allowed)) => {
            let parallel = crate::fan_out();
            let (count, keep) = (filtered_shortlist(k), scan_screen(k));
            match entry.scan_mask(allowed) {
                Some(mask) => entry
                    .graph
                    .scan_prepared(vector, count, keep, &mask.rows, parallel),
                None => entry.graph.scan(vector, count, keep, allowed, parallel),
            }
            .map_err(segment::index_error)?
        }
        (GraphSearch::Scan, None) => return Ok(None),
        (GraphSearch::Walk(ef) | GraphSearch::FilteredWalk(ef), _) => {
            let (beam, mut shortlist) = plan(k, ef);
            if matches!(search, GraphSearch::FilteredWalk(_)) {
                shortlist = shortlist.min(filtered_shortlist(k));
            }
            let scratch = loan.scratch.as_mut().unwrap();
            let (hits, evaluations) = entry
                .graph
                .candidates_with_norms(vector, beam, shortlist, mask.map(Arc::as_ref), scratch)
                .map_err(segment::index_error)?;
            if hits.len() < k
                && let (GraphSearch::FilteredWalk(_), Some(live)) = (search, mask)
                && broad_recovery_eligible(entry, live.len(), k)
                && live.len() as f64 > retry_budget(k, ef)
            {
                let retried = entry.graph.retry_filtered(
                    vector,
                    live,
                    beam,
                    shortlist,
                    scan_screen(k),
                    scratch,
                );
                // Candidates are not the answer: "complete" is decided after the exact rerank.
                *retry = Some(if retried.is_err() { "error" } else { "short" });
                let (hits, scored) = retried.map_err(segment::index_error)?;
                (hits, evaluations + scored)
            } else {
                (hits, evaluations)
            }
        }
    };
    drop(loan);
    #[cfg(all(test, target_os = "macos"))]
    nav_probe::end(
        counter_started,
        evaluations,
        &hits.iter().map(|h| h.0).collect::<Vec<_>>(),
    );
    #[cfg(not(all(test, target_os = "macos")))]
    let _ = evaluations;
    entry.phase_cpu[0].fetch_add(
        ((thread_cpu() - navigation_started).max(0.) * 1e9) as u64,
        Ordering::Relaxed,
    );
    let mut by_source: BTreeMap<usize, Vec<(usize, usize, bf_vector::CosineNorm)>> =
        BTreeMap::new();
    for (row, norm) in hits {
        let [slab, cluster, ordinal] = entry.locations.get(row).ok_or_else(segment::corrupt)?;
        by_source.entry(slab as usize).or_default().push((
            cluster as usize,
            ordinal as usize,
            norm,
        ));
    }
    let prepared = CosineQuery::new(vector).map_err(segment::index_error)?;
    let mut exact = measure_phase(
        &entry.phase_cpu[1],
        futures::future::try_join_all(by_source.into_iter().map(|(slab, locations)| {
            let prepared = &prepared;
            async move {
                entry.sources[slab]
                    .rerank_graph_candidates(prepared, k, locations)
                    .await
                    .map_err(segment::index_error)
            }
        })),
    )
    .await?
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    exact.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    exact.truncate(k);
    if retry.is_some() && exact.len() >= k {
        *retry = Some("complete");
    }
    // A scan sees every allowed row, so fewer than `k` answers is the complete answer.
    let need = match (search, mask) {
        (GraphSearch::Scan, Some(allowed)) => k.min(allowed.len() as usize),
        _ => k,
    };
    if exact.len() < need {
        return Ok(None);
    }
    Ok(Some(exact))
}

/// Above the regular scan share, give an unsuccessful walk one scan if it costs at most a
/// wider walk. Allow one additional beam at the walk/scan crossover (one allowed row in
/// `SCAN_SHARE`), with the same absolute cap as the walk. At k=10 and half the rows allowed,
/// the first beam is 800, the crossover beam is 3,200, and the combined budget covers
/// 600,000 screened rows. A scan of a narrower filter is already the caller's fallback.
fn broad_scan_budget(k: usize, beam: usize) -> f64 {
    let crossover = WALK_BEAM_PER_ROW * k as f64 * SCAN_SHARE as f64;
    (beam as f64 + crossover).min(WALK_BEAM_MAX as f64) * SCAN_ROWS_PER_BEAM
}

fn broad_recovery_eligible(entry: &Entry, allowed: u64, k: usize) -> bool {
    allowed >= k as u64
        && allowed.saturating_mul(SCAN_FALLBACK_SHARE as u64) > entry.graph.len() as u64
        && entry.graph.can_scan()
}

fn broad_scan_affordable(entry: &Entry, allowed: u64, k: usize, beam: usize) -> bool {
    broad_recovery_eligible(entry, allowed, k) && allowed as f64 <= broad_scan_budget(k, beam)
}

/// Keep the first walk's answer when complete. A short beam can contain almost entirely
/// disallowed rows even though the walk scores hundreds of allowed ones (Round F7).
async fn ranked_filtered_walk(
    vector: &[f32],
    live: &Arc<RoaringBitmap>,
    k: usize,
    entry: &Entry,
    ef: usize,
) -> Result<Option<Vec<(u32, f32)>>, ApiError> {
    let found = ranked_rows(vector, Some(live), k, entry, GraphSearch::FilteredWalk(ef)).await?;
    if found.is_some() || !broad_scan_affordable(entry, live.len(), k, ef) {
        return Ok(found);
    }
    let scanned = ranked_rows(vector, Some(live), k, entry, GraphSearch::Scan).await;
    let outcome = match &scanned {
        Ok(Some(_)) => "answered",
        Ok(None) => "short",
        Err(_) => "error",
    };
    metrics::counter!("blowfish_warm_filtered_scan_fallback_total", "outcome" => outcome)
        .increment(1);
    scanned
}

#[derive(Clone, Copy)]
enum GraphSearch {
    Walk(usize),
    FilteredWalk(usize),
    Scan,
}

#[allow(clippy::too_many_arguments)]
async fn search_entry(
    store: &Storage,
    state: &NamespaceState,
    set: &SlabSet,
    at: &Placement,
    vector: &[f32],
    mask: Option<Arc<RoaringBitmap>>,
    k: usize,
    columns: &BTreeSet<String>,
    entry: &Entry,
    search: GraphSearch,
) -> Result<Option<(BTreeMap<Id, f64>, BTreeMap<Id, Document>)>, ApiError> {
    let result = match (search, mask.as_ref()) {
        (GraphSearch::FilteredWalk(ef), Some(live)) => {
            ranked_filtered_walk(vector, live, k, entry, ef).await
        }
        (GraphSearch::FilteredWalk(_), None) => return Ok(None),
        (search, mask) => ranked_rows(vector, mask, k, entry, search).await,
    }?;
    let Some(exact) = result else {
        return Ok(None);
    };
    let need = match (search, mask.as_deref()) {
        (GraphSearch::Scan, Some(allowed)) => k.min(allowed.len() as usize),
        _ => k,
    };
    hydrate(
        store,
        state,
        set,
        at,
        mask.as_deref(),
        columns,
        entry,
        &exact,
        need,
        k,
    )
    .await
}
/// The IDs (and, unless only IDs are wanted, the documents) of a tier's reranked rows `(row,
/// distance)`. `None` declines: a row has no live home, or fewer than `need` rows resulted (the
/// ID table, when it answers, wants `ids_need`).
#[allow(clippy::too_many_arguments)]
async fn hydrate(
    store: &Storage,
    state: &NamespaceState,
    set: &SlabSet,
    at: &Placement,
    mask: Option<&RoaringBitmap>,
    columns: &BTreeSet<String>,
    entry: &Entry,
    exact: &[(u32, f32)],
    need: usize,
    ids_need: usize,
) -> Result<Option<(BTreeMap<Id, f64>, BTreeMap<Id, Document>)>, ApiError> {
    if columns.is_empty()
        && let Some(table) = entry.ids.get()
        && let Some(found) = ids_from_table(table, exact, mask, set, at, ids_need)
    {
        return Ok(found);
    }
    let mut by_segment: BTreeMap<usize, RoaringBitmap> = BTreeMap::new();
    let mut distances = BTreeMap::new();
    for &(row, distance) in exact {
        if mask.is_some_and(|m| !m.contains(row)) {
            continue;
        }
        let Some((i, local)) = at.real(&set.covered, row) else {
            return Ok(None);
        };
        by_segment.entry(i).or_default().insert(local);
        distances.insert((i, local), distance);
    }
    let mut scores = BTreeMap::new();
    let mut documents = BTreeMap::new();
    for (i, rows) in by_segment {
        for (row, doc) in measure_phase(
            &entry.phase_cpu[2],
            segment::projected_rows(store, &state.segments[i], &rows, Some(columns)),
        )
        .await?
        {
            let id: Id =
                serde_json::from_value(doc.get("id").ok_or_else(segment::corrupt)?.clone())
                    .map_err(segment::index_error)?;
            scores.insert(
                id.clone(),
                *distances.get(&(i, row)).ok_or_else(segment::corrupt)? as f64,
            );
            documents.insert(id, doc);
        }
    }
    if scores.len() < need {
        return Ok(None);
    }
    Ok(Some((scores, documents)))
}
type Found = (BTreeMap<Id, f64>, BTreeMap<Id, Document>);
/// The answer for an ID-only query from the resident table, carrying `(row, distance)` to the end
/// and resolving each ID once, for the final rows only. `None` when the table cannot answer (a row
/// without an ID, say), so the caller takes the document path. `Some(None)` is the same decline the
/// document path gives when a row has no live home.
fn ids_from_table(
    table: &IdTable,
    exact: &[(u32, f32)],
    mask: Option<&RoaringBitmap>,
    set: &SlabSet,
    at: &Placement,
    k: usize,
) -> Option<Option<Found>> {
    let hits = match typed_ids(table, exact, mask, set, at) {
        Some(Some(hits)) => hits,
        Some(None) => return Some(None),
        None => return None,
    };
    let mut scores = BTreeMap::new();
    let mut documents = BTreeMap::new();
    for (id, distance) in hits {
        let id = id.to_id();
        let mut doc = Document::new();
        doc.insert("id".into(), id.value());
        scores.insert(id.clone(), f64::from(distance));
        documents.insert(id, doc);
    }
    Some((scores.len() >= k).then_some((scores, documents)))
}
/// The `(ID, distance)` of each reranked row that is live, from the resident table. The outer
/// `None` means the table cannot answer (a row without an ID); `Some(None)` means a row has no
/// live home, which declines the graph's answer.
fn typed_ids(
    table: &IdTable,
    exact: &[(u32, f32)],
    mask: Option<&RoaringBitmap>,
    set: &SlabSet,
    at: &Placement,
) -> Option<Option<Vec<(IdRef, f32)>>> {
    let mut hits = Vec::with_capacity(exact.len());
    for &(row, distance) in exact {
        if mask.is_some_and(|m| !m.contains(row)) {
            continue;
        }
        if at.real(&set.covered, row).is_none() {
            return Some(None);
        }
        let id = table.get(row)?;
        hits.push((id, distance));
    }
    Some(Some(hits))
}
/// The graph's reranked `(row, distance)` for an unfiltered typed query, nearest first: the
/// shared front of [`search_ids`] and the typed projected path. `None` when the graph does not
/// serve this query for any reason (no usable graph, a mask that disqualifies it, no slot, fewer
/// than `k` rows), or, with `need_ids`, when the entry has no resident ID table yet. `mask` is the
/// tier's live rows (it decides whether the graph may serve), and `navigate` those minus the rows
/// the unindexed tail shadows: the rows the walk may return, as in [`search`].
#[allow(clippy::too_many_arguments)]
async fn typed_rows(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    mask: Option<&Arc<RoaringBitmap>>,
    navigate: Option<&Arc<RoaringBitmap>>,
    k: usize,
    need_ids: bool,
) -> Option<(Arc<Entry>, Vec<(u32, f32)>)> {
    if overcommitted() {
        trim();
        return None;
    }
    let entry = cache.ready(namespace, state, attribute, set)?;
    let ef = {
        let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
        if !c.usable {
            return None;
        }
        c.quality.serving.unwrap_or(c.quality.trial)
    };
    if k == 0
        || k > MAX_K
        || entry.graph.len() < k
        || vector.len() != entry.graph.dims()
        || !HotGraph::accepts_query(entry.graph.euclidean(), vector)
        || !mask_eligible_in(cache, namespace, state, attribute, set, mask, k)
    {
        return None;
    }
    if need_ids {
        entry.ids.get()?;
    }
    let _permit = take_slot(&entry, "typed")?;
    let exact = ranked_rows(vector, navigate, k, &entry, GraphSearch::Walk(ef))
        .await
        .ok()??;
    drop(_permit);
    Some((entry, exact))
}
/// [`typed_rows`] without the entry: the rows of the typed projected path.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn search_rows(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    mask: Option<&Arc<RoaringBitmap>>,
    navigate: Option<&Arc<RoaringBitmap>>,
    k: usize,
) -> Option<Vec<(u32, f32)>> {
    typed_rows(
        cache, namespace, state, attribute, set, vector, mask, navigate, k, false,
    )
    .await
    .map(|(_, rows)| rows)
}
/// The typed answer of the warm graph for a filtered query: the reranked `(row, distance)` of a
/// filtered walk or code scan, chosen as the document path chooses, and how many rows the answer
/// needs to be complete (`k`, or fewer when a scan saw every allowed row). `allowed` is the
/// filter's rows of the tier and `live` those minus the rows the unindexed tail shadows. `None`
/// when neither serves (the caller takes the general path).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn filtered_rows(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    vector: &[f32],
    allowed: &RoaringBitmap,
    live: &Arc<RoaringBitmap>,
    k: usize,
) -> Option<(Vec<(u32, f32)>, usize)> {
    let walk = walk_eligible_in(cache, namespace, state, attribute, set, vector, k, allowed);
    let scan = scan_eligible_in(cache, namespace, state, attribute, set, vector, k, allowed);
    if !(walk || scan) {
        return filtered_declined("ineligible");
    }
    let Some(entry) = cache.ready(namespace, state, attribute, set) else {
        return filtered_declined("not_ready");
    };
    if walk && let Some(_permit) = take_slot(&entry, "filtered") {
        match walk_beam_for(
            cache, namespace, state, attribute, set, vector, live, k, &entry,
        ) {
            Some(ef) => match ranked_filtered_walk(vector, live, k, &entry, ef).await {
                Ok(Some(rows)) => return Some((rows, k)),
                Ok(None) => {
                    filtered_declined::<()>("walk_short");
                }
                Err(_) => {
                    filtered_declined::<()>("walk_error");
                }
            },
            None => {
                filtered_declined::<()>("no_beam");
            }
        }
    }
    if scan && scan_eligible_in(cache, namespace, state, attribute, set, vector, k, live) {
        let rows = ranked_rows(vector, Some(live), k, &entry, GraphSearch::Scan)
            .await
            .ok()??;
        // A scan never feeds the beam calibration: its recall does not depend on the beam.
        return Some((rows, k.min(live.len() as usize)));
    }
    filtered_declined("no_path")
}
/// Count a filtered query the warm graph declines (`blowfish_warm_filtered_declined_total`) and answer `None`.
fn filtered_declined<T>(reason: &'static str) -> Option<T> {
    metrics::counter!("blowfish_warm_filtered_declined_total", "reason" => reason).increment(1);
    None
}
/// The typed ID-only answer of the warm graph: `(ID, distance)` of the `k` nearest live rows,
/// from the resident ID table, with no `Document` or attribute map. `None` when the graph does
/// not serve this query for any reason (no usable graph, no ID table yet, a row without a live
/// home, fewer than `k` live rows), so the caller takes the general path, which also starts
/// anything this path waits for. The hits are ordered as the general path orders them: nearest
/// first, equal distances by ID. `mask` is the tier's live rows (it decides whether the graph
/// may serve), and `navigate` those minus the rows the unindexed tail shadows: the rows the
/// walk may return, as in [`search`].
#[allow(clippy::too_many_arguments)]
pub(crate) async fn search_ids(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    set: &SlabSet,
    at: &Placement,
    vector: &[f32],
    mask: Option<&Arc<RoaringBitmap>>,
    navigate: Option<&Arc<RoaringBitmap>>,
    k: usize,
) -> Option<Vec<(IdRef, f32)>> {
    let (entry, exact) = typed_rows(
        cache, namespace, state, attribute, set, vector, mask, navigate, k, true,
    )
    .await?;
    let table = entry.ids.get()?;
    let mut hits = typed_ids(table, &exact, navigate.map(|m| &**m), set, at)??;
    if hits.len() < k {
        return None;
    }
    // The general path keys its candidates by ID: an ID on two rows would collapse to one.
    hits.sort_unstable_by(|a, b| {
        f64::from(a.1)
            .total_cmp(&f64::from(b.1))
            .then(a.0.cmp(&b.0))
    });
    if crate::ids_path::duplicate_ids(hits.iter().map(|(id, _)| id)) {
        return None;
    }
    Some(hits)
}
/// Read every tier row's unsigned ID once, from the same documents the query path hydrates, and
/// publish the table on the entry. Any failure or non-numeric ID leaves the entry without one.
async fn build_id_table(
    store: Storage,
    state: NamespaceState,
    set: SlabSet,
    at: Placement,
    entry: Arc<Entry>,
) {
    let total = set
        .covered
        .iter()
        .map(|c| u64::from(c.base) + u64::from(c.rows))
        .max()
        .unwrap_or(0) as usize;
    let mut wanted: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
    for row in 0..total as u32 {
        if let Some((segment, local)) = at.real(&set.covered, row) {
            wanted.entry(segment).or_default().push((local, row));
        }
    }
    let mut uints: Vec<u64> = Vec::new();
    // String IDs are collected as UUIDs while every one is a canonical UUID, and as text from the
    // first that is not; text is packed once every row is known.
    let mut uuids: Vec<(u32, u128)> = Vec::new();
    let mut texts: Vec<(u32, Box<str>)> = Vec::new();
    let mut uuid_only = true;
    // The first row's ID decides the table's family (integer or string); a row of the other
    // family abandons the table.
    let mut strings: Option<bool> = None;
    let none = BTreeSet::new();
    for (segment, pairs) in wanted {
        let rows: RoaringBitmap = pairs.iter().map(|(local, _)| *local).collect();
        let Some(segment) = state.segments.get(segment) else {
            return;
        };
        let Ok(docs) =
            segment::projected_rows_with(&store, segment, &rows, Some(&none), true).await
        else {
            return;
        };
        for (local, row) in pairs {
            let Some(id) = docs.get(&local).and_then(|d| d.get("id")) else {
                return;
            };
            match (id, strings) {
                (serde_json::Value::Number(n), None | Some(false)) => {
                    let Some(id) = n.as_u64() else {
                        return;
                    };
                    if strings.is_none() {
                        strings = Some(false);
                        uints = vec![u64::MAX; total];
                    }
                    uints[row as usize] = id;
                }
                (serde_json::Value::String(text), None | Some(true)) if !text.is_empty() => {
                    strings = Some(true);
                    match IdRef::parse_uuid(text).filter(|_| uuid_only) {
                        Some(id) => uuids.push((row, id)),
                        None => {
                            if uuid_only {
                                uuid_only = false;
                                texts.extend(uuids.drain(..).map(|(row, id)| {
                                    let text = IdRef::uuid_text(id);
                                    (row, String::from_utf8_lossy(&text).into())
                                }));
                            }
                            texts.push((row, text.as_str().into()));
                        }
                    }
                }
                _ => return,
            }
        }
    }
    let table = if strings == Some(true) && uuid_only {
        let mut table = vec![u128::MAX; total];
        for (row, id) in uuids {
            table[row as usize] = id;
        }
        IdTable::Uuid(table)
    } else if strings == Some(true) {
        let bytes: usize = texts.iter().map(|(_, t)| t.len()).sum();
        if (bytes + total * 4) as u64 > total as u64 * IdTable::MAX_STR_ROW_BYTES
            || bytes >= u32::MAX as usize
        {
            return;
        }
        texts.sort_unstable_by_key(|(row, _)| *row);
        let mut packed = Vec::with_capacity(bytes);
        let mut offsets = Vec::with_capacity(total + 1);
        let mut next = texts.iter().peekable();
        for row in 0..total as u32 {
            offsets.push(packed.len() as u32);
            if let Some((_, text)) = next.next_if(|(r, _)| *r == row) {
                packed.extend_from_slice(text.as_bytes());
            }
        }
        offsets.push(packed.len() as u32);
        IdTable::Str {
            bytes: packed,
            offsets,
        }
    } else {
        IdTable::Uint(uints)
    };
    let extra = table
        .resident_bytes()
        .saturating_sub(total as u64 * IdTable::MAX_ROW_BYTES);
    if extra > 0 {
        let _ = entry.ids_extra.set(Reservation::force(extra));
    }
    let _ = entry.ids.set(table);
}
/// Run a calibration ANN plan through the same CPU dispatch as an ordinary warm query.
/// Exhaustive truth retains its separate blocking worker and nonadmitting context.
pub(crate) async fn trial_plan(
    store: &Storage,
    state: &NamespaceState,
    request: &QueryRequest,
    config: &crate::EngineConfig,
    mut context: read_cache::ReadContext,
) -> Result<(bf_types::QueryResponse, f64), ApiError> {
    let store = store.clone();
    let state = state.clone();
    let request = request.clone();
    let config = config.clone();
    context.cpu_nanos = Arc::new(AtomicU64::new(0));
    let cpu = context.cpu_nanos.clone();
    let query = Box::pin(async move {
        measure_cpu(
            context.cpu_nanos.clone(),
            read_cache::scope(
                context,
                crate::indexed::execute(&store, &state, &request, &config, false),
            ),
        )
        .await
    });
    let answer = crate::query_worker::run(query, false).await??;
    Ok((answer, cpu.load(Ordering::Relaxed) as f64 / 1e9))
}
fn measure_phase<F: std::future::Future>(
    cpu: &AtomicU64,
    future: F,
) -> impl std::future::Future<Output = F::Output> {
    let mut future = Box::pin(future);
    std::future::poll_fn(move |cx| {
        let started = thread_cpu();
        let result = future.as_mut().poll(cx);
        cpu.fetch_add(
            ((thread_cpu() - started).max(0.) * 1e9) as u64,
            Ordering::Relaxed,
        );
        result
    })
}
/// Charge each poll on its current thread, including Q2's resumed I/O continuation.
/// Async waiting and migration between worker threads do not become query CPU time.
pub(crate) fn measure_cpu<F: std::future::Future>(
    cpu: Arc<AtomicU64>,
    future: F,
) -> impl std::future::Future<Output = F::Output> {
    // Pin the large query plan on the heap before constructing the small poll wrapper. Keeping
    // both the input and a pin! local in an async fn doubles its debug-build stack footprint.
    let mut future = Box::pin(future);
    std::future::poll_fn(move |cx| {
        let started = thread_cpu();
        let result = future.as_mut().poll(cx);
        let elapsed = (thread_cpu() - started).max(0.);
        cpu.fetch_add((elapsed * 1e9) as u64, Ordering::Relaxed);
        result
    })
}

/// What one ANN tier's vector stage cost one query (Round F3): the CPU of that stage alone (its own
/// polls and the workers it used, not the filter's evaluation or the hydration around it), and for a
/// filtered query how many of the tier's rows the filter allows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TierCost {
    pub tier: usize,
    pub seconds: f64,
    pub allowed: Option<u64>,
}
/// Run one tier's vector stage and record its [`TierCost`] in the query's context. The workers' CPU
/// still reaches the query's total, as before; the tier's own polls are already in it (the query's
/// outermost meter counts them), so only the record carries them.
pub(crate) async fn meter_tier<T>(
    tier: usize,
    allowed: Option<u64>,
    stage: impl std::future::Future<Output = T>,
) -> T {
    let Some(context) = read_cache::context() else {
        return stage.await;
    };
    let (own, workers) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let inner = read_cache::ReadContext {
        cpu_nanos: workers.clone(),
        ..context.clone()
    };
    let out = measure_cpu(own.clone(), read_cache::scope(inner, stage)).await;
    let workers = workers.load(Ordering::Relaxed);
    context.cpu_nanos.fetch_add(workers, Ordering::Relaxed);
    context
        .tier_costs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(TierCost {
            tier,
            seconds: (own.load(Ordering::Relaxed) + workers) as f64 / 1e9,
            allowed,
        });
    out
}
pub(crate) fn thread_cpu() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the writable timespec is valid, and this clock has no process-global side effects.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } == 0 {
        ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9
    } else {
        0.
    }
}

fn scratch_dir(engine: &Engine) -> std::path::PathBuf {
    engine
        .0
        .store
        .cache_limits()
        .1
        .unwrap_or_else(std::env::temp_dir)
        .join("blowfish-warm-graph")
}
pub(crate) fn start(engine: &Engine) {
    if let Err(error) = crate::recluster::spill::sweep(&scratch_dir(engine)) {
        tracing::debug!(%error, "warm graph spill recovery deferred");
    }
    CACHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::downgrade(&engine.0.hot_graph));
    trim();
    let cache = Arc::downgrade(&engine.0.hot_graph);
    let stop = engine.0.stop.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {()=stop.stopped()=>break,()=tokio::time::sleep(Duration::from_secs(60))=>{}}
            let Some(cache) = cache.upgrade() else {
                break;
            };
            cache.sweep_idle(Instant::now());
        }
    });
}
impl Engine {
    /// Read-only diagnostics for the automatic, disposable warm path. This exposes no tuning controls.
    pub fn hot_graph_status(&self, namespace: &str) -> serde_json::Value {
        let entries = self
            .0
            .hot_graph
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let graphs=entries.iter().filter(|(k,_)|k.namespace==namespace).map(|(k,h)|{
            let calibration=h.ready.as_ref().map(|e|{let c=e.calibration.lock().unwrap_or_else(|e|e.into_inner());serde_json::json!({"ef":c.quality.serving.unwrap_or(c.quality.trial),"trial_ef":c.quality.trial,"usable":c.usable,"samples":c.quality.len(),"paired_quality":c.quality.statistics(),"trial_cpu_seconds":c.trial_seconds,"build_cpu_seconds":e.measured_cpu_seconds,"build_wall_seconds":e.build_wall_seconds,"build_reservation_bytes":e.build_reservation_bytes,"reserved_bytes":e._reservation.0,"promotion_cpu_cost_seconds":c.build_seconds,"graph_cost_ratio":c.graph_ratio,"resident_bytes":e.graph.resident_bytes()+e.ids.get().map_or(0,IdTable::resident_bytes),"id_table_bytes":e.ids.get().map_or(0,IdTable::resident_bytes),"phase_searches":e.searches.load(Ordering::Relaxed),"phase_cpu_seconds":e.phase_cpu.iter().map(|v|v.load(Ordering::Relaxed) as f64/1e9).collect::<Vec<_>>()})});
            serde_json::json!({"attribute":k.attribute,"building":h.building.is_some(),"calibration":calibration,"heat_seconds":h.first.elapsed().as_secs_f64(),"query_rate":h.rate_at(Instant::now()),"ivf_cpu_seconds":h.ivf_seconds,"retry_seconds":h.retry.saturating_duration_since(Instant::now()).as_secs_f64()})
        }).collect::<Vec<_>>();
        let stitched = entries
            .iter()
            .filter(|(k, _)| k.namespace == namespace)
            .flat_map(|(k, h)| {
                h.ready
                    .as_ref()
                    .map(|e| stitched::status(&k.attribute, e))
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>();
        serde_json::json!({"graphs":graphs,"stitched":stitched,"answered":self.0.hot_graph.answers.load(Ordering::Relaxed),"process_reserved_bytes":RESERVED.load(Ordering::Relaxed)})
    }
}

/// Memory a build must always leave unclaimed: a sixteenth of the limit.
fn build_floor(limit: u64) -> u64 {
    limit / 16
}
/// Bytes the cgroup can still give without killing anything: its limit less its charge, where
/// charged page cache (`inactive_file` and `active_file`, mapped file pages included) is
/// reclaimable and so not counted. `memory.current` alone counts that cache, so on a warm host it
/// sits near the limit and would refuse every build. Only Linux has cgroups.
#[cfg(any(target_os = "linux", test))]
fn cgroup_headroom(max: u64, current: u64, stat: &str) -> u64 {
    let reclaimable = stat
        .lines()
        .filter_map(|l| {
            let (key, value) = l.split_once(' ')?;
            matches!(key, "inactive_file" | "active_file")
                .then(|| value.trim().parse::<u64>().ok())
                .flatten()
        })
        .sum::<u64>();
    max.saturating_sub(current.saturating_sub(reclaimable))
}
/// Memory the host is pretended to have free in unit tests. Admission reads the real cgroup in
/// production, so a busy machine (another build, other workers) would refuse test graphs that
/// the tests did not size against it; a fixed headroom makes admission independent of the host.
#[cfg(test)]
const TEST_HOST_HEADROOM: u64 = 1 << 50;
/// Whether `bytes` more can be allocated without exhausting memory the kernel cannot reclaim.
#[cfg(test)]
fn memory_available(bytes: u64) -> bool {
    bytes <= TEST_HOST_HEADROOM
}
/// Whether `bytes` more can be allocated without exhausting memory the kernel cannot reclaim.
#[cfg(not(test))]
fn memory_available(bytes: u64) -> bool {
    #[cfg(target_os = "linux")]
    {
        let charged: Option<u64> = (|| {
            let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok()?;
            let path = cgroup.lines().find_map(|l| l.strip_prefix("0::"))?;
            let base = format!("/sys/fs/cgroup{}", path.trim_end_matches('/'));
            let read = |name: &str| std::fs::read_to_string(format!("{base}/{name}")).ok();
            let max = read("memory.max")?.trim().parse::<u64>().ok()?;
            let current = read("memory.current")?.trim().parse::<u64>().ok()?;
            Some(cgroup_headroom(max, current, &read("memory.stat")?))
        })();
        let available = charged.or_else(|| {
            let mem = std::fs::read_to_string("/proc/meminfo").ok()?;
            mem.lines().find_map(|l| {
                Some(
                    l.strip_prefix("MemAvailable:")?
                        .split_whitespace()
                        .next()?
                        .parse::<u64>()
                        .ok()?
                        .saturating_mul(1024),
                )
            })
        });
        if let Some(available) = available {
            return available >= bytes;
        }
    }
    let _ = bytes;
    // The process-wide reservation remains authoritative where charged-memory counters are absent.
    true
}

/// Whole-graph eviction under process pressure, lowest predicted CPU benefit first. A scoped
/// engine shares its parent's foreground budgets, but owns its graph identities independently.
fn trim() {
    let caches = {
        let mut registry = CACHES.lock().unwrap_or_else(|e| e.into_inner());
        registry.retain(|c| c.strong_count() > 0);
        registry
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .collect::<Vec<_>>()
    };
    // A stitch whose member was replaced or evicted holds charge for nothing.
    for cache in &caches {
        cache.sweep_stitches();
    }
    if !overcommitted() {
        return;
    }
    let mut choices = Vec::new();
    for cache in caches {
        let entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
        for (key, heat) in entries.iter() {
            let benefit = heat.ready.as_ref().map_or(0., |entry| {
                let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
                heat.rate_at(Instant::now()) * c.saving(heat.ivf_seconds)
                    / entry._reservation.0.max(1) as f64
            });
            choices.push((benefit, key.clone(), cache.clone()));
        }
    }
    choices.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, key, cache) in choices {
        if !overcommitted() {
            break;
        }
        let retired = {
            let mut entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
            entries.get_mut(&key).and_then(|h| {
                if let Some(cancel) = &h.building {
                    cancel.cancel();
                }
                h.retry = Instant::now() + RETRY;
                h.first = Instant::now();
                h.ready.take()
            })
        };
        drop(retired);
        cache.sweep_stitches();
    }
}

/// Prefer a substantially more beneficial tier only after the incumbent's minimum residence.
/// Ordinary pressure eviction remains immediate, and retired queries retain their own charge.
fn make_room(bytes: u64, benefit_per_byte: f64) {
    let cap = bf_alloc::memory_limit_bytes().saturating_mul(4) / 5;
    let fits = || {
        RESERVED
            .load(Ordering::Acquire)
            .saturating_add(FOREGROUND.load(Ordering::Acquire))
            .saturating_add(bytes)
            <= cap
    };
    if fits() || benefit_per_byte <= 0. {
        return;
    }
    let caches = CACHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .collect::<Vec<_>>();
    let mut choices = Vec::new();
    for cache in caches {
        let entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
        for (key, h) in entries.iter() {
            if let Some(e) = &h.ready
                && e.installed_at.elapsed() >= Duration::from_secs(600)
            {
                let c = e.calibration.lock().unwrap_or_else(|e| e.into_inner());
                let saving = if c.graph_ratio == 0. {
                    h.ivf_seconds * 0.5
                } else {
                    c.saving(h.ivf_seconds)
                };
                let old = h.rate_at(Instant::now()) * saving / e._reservation.0.max(1) as f64;
                if benefit_per_byte > old * 2. {
                    choices.push((old, key.clone(), cache.clone()));
                }
            }
        }
    }
    choices.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, key, cache) in choices {
        if fits() {
            break;
        }
        let retired = {
            let mut entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
            entries.get_mut(&key).and_then(|h| {
                h.first = Instant::now();
                h.retry = Instant::now() + RETRY;
                h.ready.take()
            })
        };
        drop(retired);
        cache.sweep_stitches();
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn small_requests_keep_the_calibrated_beam_and_shortlist() {
        for k in 1..=RERANK {
            assert_eq!(plan(k, 64), (64, RERANK));
            assert_eq!(plan(k, 48), (48, RERANK));
        }
    }

    #[test]
    fn large_requests_scale_with_k_and_never_narrow() {
        assert_eq!(plan(100, 64), (200, 150));
        assert_eq!(plan(31, 64), (64, 47));
        assert_eq!(plan(100, 400), (400, 150));
        assert_eq!(plan(256, 64), (512, 384));
        let mut last = plan(RERANK + 1, 64);
        for k in RERANK + 2..=MAX_K {
            let now = plan(k, 64);
            assert!(now.0 >= last.0 && now.1 >= last.1 && now.0 >= now.1);
            last = now;
        }
    }
}

#[cfg(test)]
mod crew_tests {
    use super::*;

    /// The CPU of a helper thread, which no pool broadcast sees, reaches the build's total.
    #[test]
    fn a_helper_thread_counts_its_cpu_when_it_leaves() {
        let crew = BuildCrew::default();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _guard = CpuGuard::new(&crew.helper_cpu_ns);
                let started = thread_cpu();
                let mut x = 1u64;
                while thread_cpu() - started < 0.05 {
                    x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                }
            });
        });
        let counted = crew.helper_cpu();
        assert!((0.05..0.5).contains(&counted), "counted {counted} s");
        assert!(crew.build_cpu() >= counted);
    }
}
