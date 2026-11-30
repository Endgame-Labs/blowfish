//! Engine-owned, disposable warm graphs. Stored IVF remains the fallback and source of truth.
use crate::{Engine, NamespaceState, lineage::Placement, read_cache, segment};
use bf_storage::Storage;
use bf_types::{ApiError, DistanceMetric, Document, Id, IdRef, QueryRequest, RankBy};
use bf_vector::{
    CosineQuery, Index, RoaringBitmap, VectorType,
    warm_graph::{HotCancellation, HotGraph, HotGraphBuilder, HotScratch},
};
use bf_wal::{SlabSet, Wal};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
const DWELL: Duration = Duration::from_secs(600);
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
/// 2.56 x `k` (never below the calibrated beam). Round G8 measured on NQ at `k` 100: beam 256 with
/// shortlist 150 matches the IVF tier's recall@100 (0.9533 against 0.9523) at about 1/17 of its cost,
/// and a shortlist beyond 1.5 x `k` adds no recall because the beam bounds the candidates.
fn plan(k: usize, calibrated: usize) -> (usize, usize) {
    if k <= RERANK {
        return (calibrated, RERANK);
    }
    (calibrated.max((k * 128).div_ceil(50)), (k * 3).div_ceil(2))
}
pub(crate) mod cost;
mod effort;
#[cfg(all(test, target_os = "macos"))]
mod nav_probe;
static RESERVED: AtomicU64 = AtomicU64::new(0);
/// What one unit-test engine charges against the process-wide foreground share.
#[cfg(test)]
const TEST_ENGINE_FOREGROUND: u64 = 256 << 20;
static FOREGROUND: AtomicU64 = AtomicU64::new(0);
static CACHES: std::sync::LazyLock<Mutex<Vec<std::sync::Weak<Cache>>>> =
    std::sync::LazyLock::new(Default::default);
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
struct Entry {
    graph: HotGraph,
    /// Shared with the graph that replaces this one (Round G41): the source indexes and row
    /// locations are the same objects.
    sources: Arc<Vec<Index<segment::ObjectReader>>>,
    locations: Arc<Locations>,
    scratch: Mutex<Vec<HotScratch>>,
    mask_live: Mutex<Option<(std::sync::Weak<RoaringBitmap>, usize)>>,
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
        }
    }
}
struct Heat {
    first: Instant,
    last: Instant,
    rate: f64,
    ivf_seconds: f64,
    /// The effort this tier's graph last served at, or its replaced tier's: the first effort a
    /// new graph for the same vectors tries (Round G40).
    effort: Option<usize>,
    retry: Instant,
    building: Option<HotCancellation>,
    ready: Option<Arc<Entry>>,
}
impl Heat {
    fn new(now: Instant) -> Self {
        Self {
            first: now,
            last: now,
            rate: 0.,
            ivf_seconds: 0.,
            effort: None,
            retry: now,
            building: None,
            ready: None,
        }
    }
    fn rate_at(&self, now: Instant) -> f64 {
        self.rate * (-now.saturating_duration_since(self.last).as_secs_f64() / 900.).exp()
    }
    fn observe(&mut self, now: Instant, seconds: f64) {
        // Concurrent completions can reach the cache lock out of timestamp order.
        let now = now.max(self.last);
        let dt = now.duration_since(self.last).as_secs_f64();
        if dt > 60. {
            self.first = now;
        }
        self.rate = self.rate_at(now) + 1. / 900.;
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
    ivf_seconds: f64,
    effort: Option<usize>,
}
/// Engine/backend ownership is implicit in this private cache. Scoped engines get separate caches.
pub(crate) struct Cache {
    entries: Mutex<BTreeMap<Key, Heat>>,
    answers: AtomicU64,
    foreground: Arc<Foreground>,
    /// Past graph-eligible queries per namespace and attribute (Round G40), kept across tier
    /// replacements so that a new graph is calibrated at once by replaying them.
    banks: Mutex<BTreeMap<(String, String), Bank>>,
}
/// The most queries a bank keeps: eight full windows of the effort controller (Round G40b). A
/// window reads independent queries, and the same graph answers a repeated query the same way,
/// so each effort the walk tries needs 512 queries of its own: a bank of one window settled
/// the first look and left every climb after it to the live sampler (about 100 seconds an
/// effort). A query is a few kilobytes, so a bank is about 16 MB at 1,024 dimensions.
const BANK: usize = 4096;
/// Namespaces and attributes whose queries are banked at once.
const BANKS: usize = 16;
/// How many times the replay may go around its bank before it leaves the rest to live samples.
const REPLAY_ROUNDS: usize = 2;
/// A uniform reservoir of the queries a namespace's attribute has served. It is not tied to a tier,
/// so a replacement tier (a repack or a recluster keeps every vector) replays the queries the
/// replaced one answered.
struct Bank {
    generation: chrono::DateTime<chrono::Utc>,
    seen: u64,
    rng: u64,
    queries: Vec<Arc<QueryRequest>>,
}
impl Bank {
    fn offer(&mut self, query: &QueryRequest) {
        self.seen += 1;
        if self.queries.len() < BANK {
            self.queries.push(Arc::new(query.clone()));
            return;
        }
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let slot = self.rng % self.seen;
        if (slot as usize) < BANK {
            self.queries[slot as usize] = Arc::new(query.clone());
        }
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
#[derive(Clone)]
pub(crate) struct Scope {
    cache: Arc<Cache>,
    namespace: Arc<str>,
    trial: bool,
    used: Arc<Mutex<Option<Vec<Key>>>>,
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
        }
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
        let Some(mut used) = self.used.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
            return;
        };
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
        let mut used = {
            let mut used = self.used.lock().unwrap_or_else(|e| e.into_inner());
            let Some(used) = used.as_mut() else {
                return;
            };
            std::mem::take(used)
        };
        used.sort();
        used.dedup();
        let n_keys = used.len();
        if !recall.is_finite() || !reference.is_finite() {
            return;
        }
        let mut entries = self.cache.entries.lock().unwrap_or_else(|e| e.into_inner());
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
        let Some(mut shared) = used
            .iter()
            .chain(group.iter())
            .filter_map(|k| state(&entries, k))
            .find(|q| !q.is_fresh())
            .or_else(|| group.iter().find_map(|k| state(&entries, k)))
        else {
            return;
        };
        // A tier that just became ready adopts the shared effort; the window restarts so that
        // the next samples measure the plan with that tier in it.
        if !shared.is_fresh() && newcomer {
            shared.restart_window();
        }
        let window = shared.statistics();
        let update = shared.observe(recall, reference);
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
                if update.accepted
                    || (c.graph_ratio == 0. && c.trial_ratio > 0. && shared.serving.is_some())
                {
                    // The second case is a tier that joined an accepted effort: its first
                    // measured ratio stands in until the next acceptance replaces it.
                    c.graph_ratio = c.trial_ratio;
                }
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
    pub(crate) fn new(foreground: u64) -> Self {
        Self {
            entries: Default::default(),
            answers: AtomicU64::new(0),
            foreground: Arc::new(Foreground::new(foreground)),
            banks: Default::default(),
        }
    }
    pub(crate) fn scoped(&self) -> Self {
        Self {
            entries: Default::default(),
            answers: AtomicU64::new(0),
            foreground: self.foreground.clone(),
            banks: Default::default(),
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
        self.banks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k, _| k.0 != ns);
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
    #[cfg(test)]
    fn prune(&self, ns: &str, state: &NamespaceState, now: Instant) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        Self::prune_locked(&mut entries, ns, state, now);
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
                            ivf_seconds: h.ivf_seconds,
                            effort: h.effort,
                        },
                    ),
                );
            }
        }
        heirs.into_iter().map(|(k, (_, v))| (k, v)).collect()
    }
    /// Drop the heat of idle tiers and of this namespace's replaced ones.
    fn prune_locked(
        entries: &mut BTreeMap<Key, Heat>,
        ns: &str,
        state: &NamespaceState,
        now: Instant,
    ) {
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
            !stale
        });
    }
    /// Whether a ready, usable graph would answer this plain vector query. Used to let a query
    /// larger than the usual inline limit stay on the HTTP reactor.
    pub(crate) fn serves(&self, ns: &str, state: &NamespaceState, q: &QueryRequest) -> bool {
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
    /// Keep a uniform sample of the graph-eligible queries a namespace's attribute serves.
    fn offer(
        &self,
        ns: &str,
        attribute: &str,
        generation: chrono::DateTime<chrono::Utc>,
        query: &QueryRequest,
    ) {
        let mut banks = self.banks.lock().unwrap_or_else(|e| e.into_inner());
        let key = (ns.to_owned(), attribute.to_owned());
        if !banks.contains_key(&key) && banks.len() >= BANKS {
            return;
        }
        let bank = banks.entry(key).or_insert_with(|| Bank {
            generation,
            seen: 0,
            rng: 0x9E37_79B9_7F4A_7C15,
            queries: Vec::new(),
        });
        if bank.generation != generation {
            // A recreated namespace shares nothing with the old one's queries.
            *bank = Bank {
                generation,
                seen: 0,
                rng: bank.rng,
                queries: Vec::new(),
            };
        }
        bank.offer(query);
    }
    fn banked(
        &self,
        ns: &str,
        attribute: &str,
        generation: chrono::DateTime<chrono::Utc>,
    ) -> Vec<Arc<QueryRequest>> {
        self.banks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(ns.to_owned(), attribute.to_owned()))
            .filter(|b| b.generation == generation)
            .map_or_else(Vec::new, |b| b.queries.clone())
    }
    pub(crate) fn observe(
        engine: &Engine,
        ns: &str,
        state: &NamespaceState,
        q: &QueryRequest,
        seconds: f64,
    ) {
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
            if q.filters.is_some()
                || q.total().unwrap_or(10) == 0
                || q.total().unwrap_or(10).saturating_add(q.offset) > MAX_K
                || vector.iter().all(|x| *x == 0.)
                || state.metric != DistanceMetric::CosineDistance
            {
                break 'eligible None;
            }
            let Some((_, VectorType::F16)) =
                state.schema.get(attribute).and_then(segment::dense_type)
            else {
                break 'eligible None;
            };
            state.ann_tiers.get(attribute).map(|sets| (attribute, sets))
        };
        // One lock for the whole query: prune, then record the heat of each tier. The keys are
        // borrowed, so nothing allocates under the lock unless a tier is new.
        let mut launches = Vec::new();
        {
            let mut entries = cache.entries.lock().unwrap_or_else(|e| e.into_inner());
            let heirs = Self::heirs(&entries, ns, state, now);
            Self::prune_locked(&mut entries, ns, state, now);
            let Some((attribute, sets)) = eligible else {
                return;
            };
            cache.offer(ns, attribute, state.created_at, q);
            for set in sets {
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
                        heat.ivf_seconds = old.ivf_seconds;
                        heat.effort = old.effort;
                    }
                    entries.insert(key.owned(), heat);
                }
                let h = entries
                    .get_mut(&key as &dyn KeyView)
                    .expect("heat entry present");
                let baseline = if h.ready.is_none() {
                    seconds
                } else {
                    h.ivf_seconds
                };
                h.observe(now, baseline);
                if h.ready.is_some()
                    || h.building.is_some()
                    || now < h.retry
                    || now.duration_since(h.first) < DWELL
                {
                    continue;
                }
                // Initial scheduling is an estimate. Installation and calibration use the
                // actual measured construction cost and namespace query costs below.
                let forecast = h.rate * 86400. * h.ivf_seconds * 0.5;
                let estimate = set.rows() as f64 * 0.001;
                if forecast >= 2. * estimate {
                    let c = HotCancellation::default();
                    h.building = Some(c.clone());
                    launches.push((key.owned(), set, c));
                }
            }
        }
        for (key, set, cancel) in launches {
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
                while let Ok(entry) = first_rx.try_recv() {
                    first =
                        install_first_pass(&engine, &ns, &key, &cancel, &state, entry).or(first);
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
                        match (result, &first) {
                            (Ok(Some(entry)), None) if !cancel.cancelled() => {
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
                                installed = Some((entry, false));
                            }
                            (Ok(Some(entry)), Some(first))
                                if !cancel.cancelled()
                                    && h.ready.as_ref().is_some_and(|r| Arc::ptr_eq(r, first)) =>
                            {
                                // The finished graph replaces the first pass's, which has been
                                // serving: the same vectors, so the calibration carries over (its
                                // window restarts) and the replay walks the effort down from there.
                                {
                                    let old =
                                        first.calibration.lock().unwrap_or_else(|e| e.into_inner());
                                    let mut new =
                                        entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
                                    new.quality = old.quality.clone();
                                    new.quality.restart_window();
                                    new.quality.forget_failures();
                                    new.usable = old.usable;
                                    new.graph_ratio = old.graph_ratio;
                                    new.sampled = old.sampled;
                                }
                                let entry = Arc::new(entry);
                                h.ready = Some(entry.clone());
                                installed = Some((entry, true));
                            }
                            (Ok(_), None) => {}
                            (result, Some(first)) => {
                                // The last pass did not finish (cancelled, or the tier changed), or
                                // the first pass's graph was retired while it ran: the graph that is
                                // serving holds only its own charge, and the shared codes are the
                                // build's, so it goes with the build.
                                if let Err(error) = &result {
                                    tracing::debug!(%error, "warm graph build deferred");
                                }
                                if h.ready.as_ref().is_some_and(|r| Arc::ptr_eq(r, first)) {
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
                if let Some((entry, swapped)) = installed {
                    if swapped {
                        tracing::info!("warm graph swapped for the finished graph; recalibrating");
                    }
                    let _ = replay(&engine, &ns, &key, &entry, &state, swapped).await;
                }
            });
        }
    }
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
        if cancel.cancelled() {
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
        let _ = replay(&engine, &ns, &key, &replayed, &state, false).await;
    });
    Some(entry)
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
/// deleted IDs cannot appear in it. The replay stops once the graph is usable, when the bank is
/// exhausted after [`REPLAY_ROUNDS`] passes, when the entry is replaced, or at shutdown; the live
/// sampler then carries on as before.
async fn replay(
    engine: &Engine,
    ns: &str,
    key: &Key,
    entry: &Arc<Entry>,
    state: &NamespaceState,
    walk: bool,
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
    let mut replayed = 0usize;
    let mut wide = config.clone();
    wide.ann_nprobe = config.ann_nprobe.saturating_mul(2);
    let offset = (started.elapsed().subsec_nanos() as usize) % bank.len();
    let (mut trial, mut at_trial) = (0usize, 0usize);
    for i in 0..bank.len() * REPLAY_ROUNDS {
        if engine.0.stop.stopping() {
            break;
        }
        let current = cache
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .and_then(|h| h.ready.clone());
        if !current.is_some_and(|c| Arc::ptr_eq(&c, entry)) {
            break;
        }
        {
            let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
            // Round G40b: the controller reads independent queries, and the same graph answers a
            // repeated query the same way. The cursor moves through the bank, so the samples one
            // trial reads are distinct until the cursor has gone all the way round: stop then
            // (the live sampler supplies fresh queries), and count afresh at each new trial.
            if c.quality.trial != trial {
                trial = c.quality.trial;
                at_trial = 0;
            }
            // A graph that serves already (`walk`: the finished graph replacing the first pass's)
            // is replayed until its effort has settled, because the walk down from the effort the
            // first pass's graph needed is what the replay is for.
            let done = if walk { c.quality.settled() } else { c.usable };
            if done || at_trial >= bank.len() {
                break;
            }
        }
        let query = &bank[(i + offset) % bank.len()];
        let Ok(permit) = engine.0.queries.clone().acquire_owned().await else {
            break;
        };
        let scope = Scope::new(cache.clone(), ns).trial();
        let context = read_cache::ReadContext {
            hot_graph: Some(scope.clone()),
            ..read_cache::ReadContext::new(engine.0.read_cache.clone())
        };
        let store = engine.0.store.clone();
        let ivf_context = context.ivf_reference();
        let ann = trial_plan(&store, state, query, config, context.clone()).await;
        let Ok((ann, _)) = ann else {
            drop(permit);
            continue;
        };
        if !scope.used_graph() {
            // Another tier of the plan is not ready yet (its own install replays), or the plan
            // declined: nothing here calibrates this graph.
            break;
        }
        let Ok((ivf, _)) = trial_plan(&store, state, query, config, ivf_context.clone()).await
        else {
            continue;
        };
        let Ok((wide, _)) = trial_plan(&store, state, query, &wide, ivf_context).await else {
            continue;
        };
        let Some(truth) = crate::indexed::union_truth(&[&ann, &ivf, &wide]) else {
            continue;
        };
        cost::measure(&scope, &store, state, query, config, context).await;
        scope.feedback(
            crate::indexed::recall(&ann, &truth),
            crate::indexed::recall(&ivf, &truth),
        );
        metrics::counter!("blowfish_ann_calibration_samples_total", "truth" => "replay")
            .increment(1);
        replayed += 1;
        at_trial += 1;
        drop(permit);
    }
    tracing::info!(
        replayed,
        bank = bank.len(),
        seconds = started.elapsed().as_secs_f64(),
        "warm graph calibration replayed"
    );
    replayed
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
async fn read_source(
    engine: &Engine,
    set: &SlabSet,
    attribute: &str,
    dims: usize,
    count: usize,
    cancel: &HotCancellation,
) -> Result<Source, ApiError> {
    let mut builder = HotGraphBuilder::new(dims, count).map_err(segment::index_error)?;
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
        if source.vector_type() != VectorType::F16
            || source.dims() != dims
            || source.metric() != bf_vector::Metric::CosineDistance
        {
            return Err(ApiError::new(
                503,
                "warm graph source unavailable or cancelled",
            ));
        }
        for cluster in 0..source.cluster_count() {
            if cancel.cancelled() || engine.0.stop.stopping() {
                return Err(ApiError::new(
                    503,
                    "warm graph source unavailable or cancelled",
                ));
            }
            if source.cluster_rows(cluster).saturating_mul(dims * 2) > 64 << 20 {
                return Err(ApiError::new(
                    503,
                    "warm graph source unavailable or cancelled",
                ));
            }
            let (ids, packed) = source
                .read_cluster_rows(cluster)
                .await
                .map_err(segment::index_error)?;
            locations.extend(
                ids.iter()
                    .enumerate()
                    .map(|(ordinal, &row)| (row, [slab_id as u32, cluster as u32, ordinal as u32])),
            );
            builder
                .append(&ids, &packed, &|| {
                    cancel.cancelled() || engine.0.stop.stopping()
                })
                .map_err(segment::index_error)?;
        }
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
/// The most workers the pool can run (Round G41): three fifths of the cores, between the base
/// count and six. Only the base ones always run; the rest borrow the cores the foreground is not
/// using (see [`pace`]).
fn pool_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(2, |n| n.get() * 3 / 5)
        .clamp(build_threads(), 6)
}
fn pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(pool_threads())
            .thread_name(|n| format!("warm-graph-{n}"))
            .start_handler(|_| {
                #[cfg(not(all(test, target_os = "linux")))]
                background_priority();
            })
            .build()
            .expect("warm graph CPU pool")
    })
}
/// CPU seconds each pool worker had used when it last asked [`pace`], in nanoseconds.
static POOL_CPU: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// The foreground's CPU use, in cores, from the last two samples (process CPU less the pool's).
static FOREGROUND_CORES: Mutex<Option<(Instant, f64, f64, f64)>> = Mutex::new(None);
fn process_cpu() -> f64 {
    let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: the writable rusage is valid and getrusage only fills it.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) } != 0 {
        return 0.;
    }
    // SAFETY: getrusage returned success, so the structure is initialized.
    let ru = unsafe { ru.assume_init() };
    let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    seconds(ru.ru_utime) + seconds(ru.ru_stime)
}
/// Whether pool worker `worker` may take its next block of points (Round G41). The first
/// [`build_threads`] always may. The others may while the foreground leaves cores idle: the cores
/// (four fifths of them) less what the foreground used over the last half second or so, less the
/// base workers, must cover this worker too. The foreground's use is the process's CPU time less
/// the pool's, sampled twice a second, so the build takes more cores while the graph's queries are
/// cheap (about 0.5 ms each) and falls back to its base workers while IVF queries (5 ms) need them.
fn pace(worker: usize) -> bool {
    if let Some(slot) = POOL_CPU.get(worker) {
        slot.store((thread_cpu() * 1e9) as u64, Ordering::Relaxed);
    }
    let base = build_threads();
    if worker < base {
        return true;
    }
    let now = Instant::now();
    let mut sample = FOREGROUND_CORES.lock().unwrap_or_else(|e| e.into_inner());
    let foreground = match *sample {
        Some((at, _, _, cores)) if now.duration_since(at) < Duration::from_millis(500) => cores,
        previous => {
            let proc = process_cpu();
            let pool = POOL_CPU
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .sum::<u64>() as f64
                / 1e9;
            let cores = previous.map_or(f64::MAX, |(at, p, q, _)| {
                let wall = now.duration_since(at).as_secs_f64().max(1e-3);
                (((proc - p) - (pool - q)) / wall).max(0.)
            });
            *sample = Some((now, proc, pool, cores));
            cores
        }
    };
    drop(sample);
    let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
    borrow_allowed(cores, foreground, base, worker)
}
/// Whether worker `worker` (at or beyond the `base` always-on ones) fits in the cores the foreground
/// leaves: four fifths of `cores`, less `foreground` cores in use and the `base` workers.
fn borrow_allowed(cores: usize, foreground: f64, base: usize, worker: usize) -> bool {
    cores as f64 * 0.8 - foreground - base as f64 >= (worker - base + 1) as f64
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
            || manifest.distance_metric != DistanceMetric::CosineDistance
            || !manifest
                .ann_tiers
                .get(attribute)
                .is_some_and(|sets| sets.iter().any(|s| s.dir.key == set.dir.key))
        {
            return Ok(None);
        }
        let Some((dims, VectorType::F16)) =
            manifest.schema.get(attribute).and_then(segment::dense_type)
        else {
            return Ok(None);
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
        let Some(estimate) = HotGraph::reservation(count, dims, workers)
            .and_then(|n| n.checked_add(metadata.saturating_mul(3)))
            .and_then(|n| n.checked_add(count as u64 * 20))
            // The first pass's graph (flat links, row tables) is built while the adjacency lives on.
            .and_then(|n| n.checked_add(count as u64 * HotGraph::OWN_BYTES_PER_ROW))
            .and_then(|n| n.checked_add(1 << 20))
        else {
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
        // low-priority pool. The worker owns its charge even if its waiter is aborted.
        let worker_running = self.0.stop.track();
        let mut built = tokio::task::spawn_blocking(move || {
            pool().install(|| {
                let _busy = bf_alloc::busy();
                let source_started = thread_cpu();
                let source_wall_started = Instant::now();
                let source = read_source(&engine, &source_set, &source_attribute, dims, count, &c);
                let Source { builder, sources, locations } = runtime.block_on(async {
                    tokio::select! {
                        biased;
                        () = stop.stopped() => Err(ApiError::new(503, "warm graph build cancelled")),
                        source = source => source,
                    }
                })?;
                let source_cpu = (thread_cpu() - source_started).max(0.);
                let source_wall = source_wall_started.elapsed().as_secs_f64();
                let finish_started = Instant::now();
                let before: f64 = pool().broadcast(|_| thread_cpu()).into_iter().sum();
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
                        .finish_staged(
                            &bf_vector::warm_graph::Plan::production(),
                            |graph| {
                                let cpu: f64 = pool().broadcast(|_| thread_cpu()).into_iter().sum();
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
                            &pace,
                            &cancelled,
                        )
                        .map(|(graph, _)| graph),
                    None => builder.finish(&cancelled),
                }
                .map_err(segment::index_error)?;
                let after: f64 = pool().broadcast(|_| thread_cpu()).into_iter().sum();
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
/// Rows kept by SQ8 distance for the exact rerank of a filtered scan, for `k` wanted rows.
fn scan_shortlist(k: usize) -> usize {
    (k * 3).max(30)
}
/// Rows the one-bit screen keeps for the SQ8 rescore of a filtered scan, for `k` wanted rows.
/// Round G15 measured full NQ (2.68M rows): for `k` 10 a screen of 5,000 rows keeps recall@10 at
/// 1.000 for filters from 0.5 to 20 percent of the rows, where 1,000 to 2,000 lose 0.002 to 0.003.
/// The rescore of the kept rows costs about a tenth of the screen at 10 percent.
fn scan_screen(k: usize) -> usize {
    5000 + 100 * k
}
/// The most allowed rows a filtered query scans, as a share of the graph's rows (1 in
/// `SCAN_SHARE`, 12.5%). The scan screens each allowed row's 128-byte one-bit code, rescores the
/// best few thousand with SQ8, and reranks the best few exactly. While few queries are in flight
/// (`fan_out`, the IVF probes' rule) it splits across the query pool, so one client is not held to
/// one core. Round G15b measured it against the IVF tier on full NQ: one client is 1.9x to 2.4x
/// faster at 10% and ties at 20%, and 16 clients match the serial scan at every filter (3.4x to
/// 8x IVF up to 10%). Above the share the IVF tier answers.
const SCAN_SHARE: usize = 8;
/// Whether a ready graph answers a filtered query by scanning the codes of its `allowed` rows.
pub(crate) fn scan_eligible(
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
    let Some(scope) = current() else {
        return false;
    };
    scope
        .cache
        .ready(&scope.namespace, state, attribute, set)
        .is_some_and(|e| {
            k > 0
                && k <= SCAN_MAX_K
                && e.graph.can_scan()
                && vector.len() == e.graph.dims()
                && vector.iter().any(|x| *x != 0.)
                && !allowed.is_empty()
                && allowed.len().saturating_mul(SCAN_SHARE as u64) <= e.graph.len() as u64
        })
}
/// The beam of a post-filter walk is this many times `k / share`, where `share` is the allowed rows'
/// share of the graph. Round G27 measured full NQ at `k` 10: 40 gives recall@10 0.988 (50 percent
/// filter) and 0.993 (20 percent) against IVF's 0.983 and 0.994, and 80 gives 0.993 and 0.995, so 80
/// is the first setting at or above IVF's recall on both, at 2.4 to 2.7 times IVF's rate.
const WALK_BEAM_PER_ROW: f64 = 80.;
/// The widest beam of a post-filter walk (80 times `k` 10 at the 1-in-8 share is 6,400).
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
/// Whether a ready graph may answer a filtered query by the unfiltered walk, post-filtered.
pub(crate) fn walk_eligible(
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
    let Some(scope) = current() else {
        return false;
    };
    scope
        .cache
        .ready(&scope.namespace, state, attribute, set)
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
/// Answer a filtered query from the unfiltered walk: a beam widened by the filter's share, the
/// filter applied to the beam, the survivors reranked exactly. `None` when fewer than `k`
/// survive, so the caller takes the filtered path.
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
    let ef = {
        let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
        if !c.usable {
            return Ok(None);
        }
        match walk_beam(
            k,
            mask.len(),
            entry.graph.len(),
            c.quality.serving.unwrap_or(c.quality.trial),
        ) {
            Some(ef) => ef,
            None => return Ok(None),
        }
    };
    let Ok(_permit) = entry.slots.try_acquire() else {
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
        ef,
        false,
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
        0,
        true,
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
    let entry = scope.cache.ready(&scope.namespace, state, attribute, set);
    let Some(entry) = entry else {
        return Ok(None);
    };
    let ef = {
        let c = entry.calibration.lock().unwrap_or_else(|e| e.into_inner());
        if !scope.trial && !c.usable {
            return Ok(None);
        }
        effort::tier_ef(
            entry.graph.len(),
            if scope.trial {
                c.quality.trial
            } else {
                c.quality.serving.unwrap_or(c.quality.trial)
            },
        )
    };
    if k == 0
        || k > MAX_K
        || entry.graph.len() < k
        || vector.len() != entry.graph.dims()
        || vector.iter().all(|x| *x == 0.)
    {
        return Ok(None);
    }
    if !mask_eligible(state, attribute, set, mask.as_ref(), k) {
        return Ok(None);
    }
    let Ok(_permit) = entry.slots.try_acquire() else {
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
        store, state, set, at, vector, navigate, k, columns, &entry, ef, false,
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
                used.push(KeyRef::new(&scope.namespace, state, attribute, set).owned());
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
    mask: Option<&RoaringBitmap>,
    k: usize,
    entry: &Entry,
    ef: usize,
    scan: bool,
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
    let (ef, shortlist) = plan(k, ef);
    let (hits, evaluations) = match (scan, mask) {
        (true, Some(allowed)) => entry
            .graph
            .scan(
                vector,
                scan_shortlist(k),
                scan_screen(k),
                allowed,
                crate::fan_out(),
            )
            .map_err(segment::index_error)?,
        (true, None) => return Ok(None),
        (false, _) => entry
            .graph
            .candidates_with_norms(vector, ef, shortlist, mask, loan.scratch.as_mut().unwrap())
            .map_err(segment::index_error)?,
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
                    .rerank_cosine_candidates(prepared, k, locations)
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
    // A scan sees every allowed row, so fewer than `k` answers is the complete answer.
    let need = match (scan, mask) {
        (true, Some(allowed)) => k.min(allowed.len() as usize),
        _ => k,
    };
    if exact.len() < need {
        return Ok(None);
    }
    Ok(Some(exact))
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
    ef: usize,
    scan: bool,
) -> Result<Option<(BTreeMap<Id, f64>, BTreeMap<Id, Document>)>, ApiError> {
    let Some(exact) = ranked_rows(vector, mask.as_deref(), k, entry, ef, scan).await? else {
        return Ok(None);
    };
    let need = match (scan, mask.as_deref()) {
        (true, Some(allowed)) => k.min(allowed.len() as usize),
        _ => k,
    };
    if columns.is_empty()
        && let Some(table) = entry.ids.get()
        && let Some(found) = ids_from_table(table, &exact, mask.as_deref(), set, at, k)
    {
        return Ok(found);
    }
    let mut by_segment: BTreeMap<usize, RoaringBitmap> = BTreeMap::new();
    let mut distances = BTreeMap::new();
    for (row, distance) in exact {
        if mask.as_ref().is_some_and(|m| !m.contains(row)) {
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
        effort::tier_ef(
            entry.graph.len(),
            c.quality.serving.unwrap_or(c.quality.trial),
        )
    };
    if k == 0
        || k > MAX_K
        || entry.graph.len() < k
        || vector.len() != entry.graph.dims()
        || vector.iter().all(|x| *x == 0.)
        || !mask_eligible_in(cache, namespace, state, attribute, set, mask, k)
    {
        return None;
    }
    let table = entry.ids.get()?;
    let _permit = entry.slots.try_acquire().ok()?;
    let exact = ranked_rows(vector, navigate.map(|m| &**m), k, &entry, ef, false)
        .await
        .ok()??;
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
    if hits.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }
    cache.answers.fetch_add(1, Ordering::Relaxed);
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
            let now = Instant::now();
            cache
                .entries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|_, h| {
                    if now.duration_since(h.last) <= IDLE {
                        true
                    } else {
                        if let Some(c) = &h.building {
                            c.cancel();
                        }
                        false
                    }
                });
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
        serde_json::json!({"graphs":graphs,"answered":self.0.hot_graph.answers.load(Ordering::Relaxed),"process_reserved_bytes":RESERVED.load(Ordering::Relaxed)})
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
    if !overcommitted() {
        return;
    }
    let caches = {
        let mut registry = CACHES.lock().unwrap_or_else(|e| e.into_inner());
        registry.retain(|c| c.strong_count() > 0);
        registry
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .collect::<Vec<_>>()
    };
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
        assert_eq!(plan(100, 64), (256, 150));
        assert_eq!(plan(31, 64), (80, 47));
        assert_eq!(plan(100, 400), (400, 150));
        assert_eq!(plan(256, 64), (656, 384));
        let mut last = plan(RERANK + 1, 64);
        for k in RERANK + 2..=MAX_K {
            let now = plan(k, 64);
            assert!(now.0 >= last.0 && now.1 >= last.1 && now.0 >= now.1);
            last = now;
        }
    }
}
