//! Epoch-fenced index publication, tiered compaction, and grace-period reclamation.
use crate::{Engine, NamespaceState, catch_up, log_error, segment, snapshot, storage_error};
use bf_types::ApiError;
use bf_vector::RoaringBitmap;
use bf_wal::{IndexerLease, Manifest, NamespaceStats, RetiredObject, Wal};
use chrono::Utc;
use std::{collections::BTreeMap, time::Duration};

/// Node-local indexing and query tuning. No option changes the durable write ordering.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// How a `Sum` of BM25 clauses over several segments runs each round. A test hook: only
    /// the `test-hooks` feature (this crate's own tests) can force a schedule; builds always run `Auto`.
    #[cfg(feature = "test-hooks")]
    pub sum_schedule: SumSchedule,
    /// Byte budget for decoded immutable metadata and resident WAL vectors (charged at resident size).
    /// Zero disables admission. In-flight queries can pin evicted entries until completion.
    pub decoded_cache_bytes: u64,
    /// Maximum concurrent segment scoring tasks across all queries on this engine.
    pub search_concurrency: usize,
    /// Maximum admitted query drivers, including plans waiting on I/O or a CPU worker.
    pub query_concurrency: usize,
    /// Run a cold strong ANN or BM25 query on the checkpoint while the WAL tail is read (see
    /// `snapshot::SearchSpec`). An internal test hook (SPEC 25): off only for tests that pin the
    /// exact read rounds of a query. It is not a server setting, a CLI flag, or an environment
    /// variable, and there is no reason to turn it off in production.
    #[doc(hidden)]
    pub search_speculation: bool,
    /// Disable indexing to keep a WAL-only differential reference node.
    pub indexing: bool,
    /// Minimum distinct tail mutations before a background flush.
    pub index_rows: usize,
    /// Minimum logical WAL bytes before a background flush.
    pub index_bytes: u64,
    /// Flush small tails after this age, and estimate the rate of arriving writes within it.
    pub index_age: Duration,
    /// While writes are still arriving, keep accumulating the tail up to this many distinct
    /// rows (or `bulk_flush_age`) before building a segment, so a bulk load builds a few large
    /// segments instead of many small ones that compaction would then rewrite. Ignored when
    /// `index_age` is under a second.
    pub bulk_flush_rows: usize,
    /// Longest a tail keeps accumulating under `bulk_flush_rows`.
    pub bulk_flush_age: Duration,
    /// Rows a second a tail must arrive at for its flush to count as a bulk load's (see
    /// `BULK_LOAD_ROWS_PER_SEC`; tests that load on a busy machine lower it).
    pub bulk_load_rows_per_sec: f64,
    /// Logical tail bytes at which a bulk load stops accumulating and flushes (`BF_BULK_FLUSH_BYTES`).
    /// Under `max_unindexed_bytes`, so writes keep arriving while the flush builds.
    pub bulk_flush_bytes: u64,
    /// While writes are arriving, compaction waits until a namespace holds this many segments
    /// (`BF_DEFER_COMPACTION_SEGMENTS`). Each row is then built once during a load instead of about
    /// twice, and the merges run when the writes pause.
    pub defer_compaction_segments: usize,
    /// Background poll interval.
    pub index_interval: Duration,
    /// Merge this many segments in one logarithmic size tier.
    pub compaction_segments: usize,
    /// Maximum rows in a newly built segment (a single document is indivisible).
    pub max_segment_rows: usize,
    /// Maximum source-document bytes per flush segment, and persisted input bytes
    /// per compaction. Index overhead can exceed this source budget.
    pub max_segment_bytes: u64,
    /// A retired object remains readable for at least this long.
    pub retention: Duration,
    /// Advisory lease duration; correctness relies solely on manifest fencing.
    pub lease_duration: Duration,
    /// Reject writes once unindexed logical WAL bytes reach this limit.
    pub max_unindexed_bytes: u64,
    /// WAL groups whose payloads upload concurrently before their slots commit in order
    /// (1 disables pipelining). `BF_WAL_PIPELINE`.
    pub wal_pipeline: usize,
    /// Eventual reads include at most this many logical WAL bytes.
    pub eventual_tail_bytes: u64,
    /// Segments built concurrently when one flush or compaction yields several. Up to two
    /// overwritten-row statistics scans share this limit and the existing aggregate row bound.
    pub build_concurrency: usize,
    /// IVF leaf probes for ANN queries.
    pub ann_nprobe: usize,
    /// Whether `ann_nprobe` was set by the operator (flag, TOML, or environment). An explicit
    /// probe count is used as given; the default one is scaled up for independently clustered
    /// segments (see `ann_dir::independent_spread`).
    pub ann_nprobe_explicit: bool,
    /// Exact rerank budget as a multiple of the requested k.
    pub ann_rerank_factor: usize,
    /// A filtered ANN query with at most this many allowed rows fetches and ranks exactly
    /// those rows' vectors instead of scanning quantized codes.
    pub exact_fetch_rows: usize,
    /// Fixed legacy behavior used only by the internal recall regression test.
    #[cfg(test)]
    pub(crate) legacy_three_filter_test: bool,
    /// Frozen inverse-selectivity planner, used only by per-query recall comparisons.
    #[cfg(test)]
    pub(crate) baseline_filter_test: bool,
    /// Fraction of ANN requests checked against exhaustive ground truth.
    pub recall_sample_rate: f64,
    /// Least time between two sampled recall comparisons (and only one runs at a time).
    /// `BF_RECALL_SAMPLE_INTERVAL_MS`.
    pub recall_sample_interval: Duration,
    /// Embedding and reranking models. Without them, `Embed` and model `rerank_by` return a 400.
    pub models: Option<std::sync::Arc<bf_models::Models>>,
}
fn memory_limit_bytes() -> u64 {
    bf_alloc::memory_limit_bytes()
}
/// A quarter of the memory this process may use, within 512 MiB to 4 GiB. Entries are charged at
/// their resident size, so this bounds real memory.
fn default_decoded_cache_bytes() -> u64 {
    (memory_limit_bytes() / 4).clamp(512 << 20, 4 << 30)
}
/// Rows in one built or compacted segment that a machine of this size can hold in memory. A
/// compaction of 1,024-dimension vectors needs about 30 KB per row while it runs (measured with the
/// jemalloc heap profiler), so the cap is memory / 80,000 rows within 25,000 to 200,000.
fn default_max_segment_rows() -> usize {
    ((memory_limit_bytes() / 80_000) as usize).clamp(25_000, 200_000)
}
/// Backpressure by bytes: an eighth of memory (448 MiB on a 3.5 GiB limit), within 128 MiB to 2 GB. A
/// bulk flush then builds segments as large as `max_segment_rows` allows instead of a trickle of
/// small ones.
fn default_max_unindexed_bytes() -> u64 {
    (memory_limit_bytes() / 8).clamp(128 << 20, 2_000_000_000)
}
/// A bulk load flushes at three quarters of the unindexed limit.
fn bulk_flush_bytes_for(max_unindexed: u64) -> u64 {
    max_unindexed / 4 * 3
}
/// How a multi-segment `Sum` runs each round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SumSchedule {
    /// Fan the segments out over threads when few queries are in flight, else drive them together.
    #[default]
    Auto,
    /// Always fan out (when the query has a read context).
    Parallel,
    /// Always drive every segment on the query's own thread.
    Sequential,
}
impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            #[cfg(feature = "test-hooks")]
            sum_schedule: SumSchedule::Auto,
            decoded_cache_bytes: default_decoded_cache_bytes(),
            search_concurrency: 8,
            // Queue another core's worth of work while drivers await I/O or HTTP progress.
            // Keep the existing minimum: one permit per core reduced four-core throughput.
            query_concurrency: std::thread::available_parallelism()
                .map_or(8, |n| n.get().saturating_mul(2).max(8)),
            search_speculation: true,
            indexing: true,
            index_rows: 1000,
            index_bytes: 8 * 1024 * 1024,
            index_age: Duration::from_secs(5),
            bulk_flush_rows: default_max_segment_rows().min(100_000),
            bulk_flush_age: Duration::from_secs(60),
            bulk_load_rows_per_sec: BULK_LOAD_ROWS_PER_SEC,
            bulk_flush_bytes: bulk_flush_bytes_for(default_max_unindexed_bytes()),
            defer_compaction_segments: 1024,
            index_interval: Duration::from_millis(250),
            compaction_segments: 4,
            max_segment_rows: default_max_segment_rows(),
            max_segment_bytes: 2 << 30,
            retention: Duration::from_secs(3600),
            lease_duration: Duration::from_secs(30),
            max_unindexed_bytes: default_max_unindexed_bytes(),
            wal_pipeline: 8,
            eventual_tail_bytes: 128 * 1024 * 1024,
            // Two builds at once only where memory allows (each holds a whole segment).
            build_concurrency: if memory_limit_bytes() < (8 << 30) {
                1
            } else {
                2
            },
            ann_nprobe: 64,
            ann_nprobe_explicit: false,
            ann_rerank_factor: 32,
            exact_fetch_rows: 8192,
            #[cfg(test)]
            legacy_three_filter_test: false,
            #[cfg(test)]
            baseline_filter_test: false,
            recall_sample_rate: 0.01,
            recall_sample_interval: Duration::from_secs(60),
            models: None,
        }
    }
}
impl EngineConfig {
    /// Environment overrides let existing HTTP entrypoints exercise indexing unchanged.
    /// Invalid or zero threshold values retain defaults.
    /// `BF_DECODED_CACHE_BYTES` accepts zero to disable decoded metadata admission.
    pub fn from_env() -> Self {
        let mut c = Self::default();
        if let Some(bytes) = std::env::var("BF_DECODED_CACHE_BYTES")
            .ok()
            .and_then(|value| value.parse().ok())
        {
            c.decoded_cache_bytes = bytes;
        }
        let number = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|v| *v > 0)
        };
        if let Some(v) = number("BF_INDEX_ROWS") {
            c.index_rows = v as usize;
        }
        if let Some(v) = number("BF_INDEX_BYTES") {
            c.index_bytes = v;
        }
        if let Some(v) = number("BF_MAX_SEGMENT_ROWS") {
            c.max_segment_rows = v as usize;
        }
        if let Some(v) = number("BF_MAX_SEGMENT_BYTES") {
            c.max_segment_bytes = v;
        }
        if let Some(v) = number("BF_INDEX_AGE_MS") {
            c.index_age = Duration::from_millis(v);
        }
        if let Some(v) = number("BF_BULK_FLUSH_ROWS") {
            c.bulk_flush_rows = v as usize;
        }
        if let Some(v) = number("BF_BULK_FLUSH_AGE_MS") {
            c.bulk_flush_age = Duration::from_millis(v);
        }
        if let Some(v) = number("BF_INDEX_INTERVAL_MS") {
            c.index_interval = Duration::from_millis(v);
        }
        if let Some(v) = number("BF_MAX_UNINDEXED_BYTES") {
            c.max_unindexed_bytes = v;
            c.bulk_flush_bytes = bulk_flush_bytes_for(v);
        }
        if let Some(v) = number("BF_BULK_FLUSH_BYTES") {
            c.bulk_flush_bytes = v;
        }
        if let Some(v) = number("BF_DEFER_COMPACTION_SEGMENTS") {
            c.defer_compaction_segments = v as usize;
        }
        if let Some(v) = number("BF_WAL_PIPELINE") {
            c.wal_pipeline = (v as usize).max(1);
        }
        if let Some(v) = number("BF_RETENTION_SECS") {
            c.retention = Duration::from_secs(v);
        }
        if let Some(v) = number("BF_QUERY_CONCURRENCY") {
            c.query_concurrency = v as usize;
        }
        if let Some(v) = number("BF_SEARCH_CONCURRENCY") {
            c.search_concurrency = v as usize;
        }
        if let Some(v) = number("BF_RECALL_SAMPLE_INTERVAL_MS") {
            c.recall_sample_interval = Duration::from_millis(v);
        }
        if let Some(v) = number("BF_ANN_NPROBE") {
            c.ann_nprobe = v as usize;
            c.ann_nprobe_explicit = true;
        }
        if let Some(v) = number("BF_BUILD_CONCURRENCY") {
            c.build_concurrency = v as usize;
        }
        if let Some(v) = number("BF_ANN_RERANK") {
            c.ann_rerank_factor = v as usize;
        }
        if let Some(v) = number("BF_EXACT_FETCH") {
            c.exact_fetch_rows = v as usize;
        }

        c
    }
}
pub(crate) fn start(engine: &Engine) {
    if !engine.0.config.indexing || engine.0.store.is_read_only() {
        return;
    }
    let weak = std::sync::Arc::downgrade(&engine.0);
    let interval = engine.0.config.index_interval.max(Duration::from_millis(1));
    let stop = engine.0.stop.clone();
    // Shutdown drops the loop at its next await, mid-pass if need be: a pass publishes only
    // through a fenced manifest write, so a dropped one leaves orphans for GC, as a crash does.
    // Counted before the task exists, so a shutdown that begins right now still waits for it.
    let running = stop.track();
    crate::query_worker::shared_runtime().spawn(async move {
        stop.clone()
            .run_registered(running, index_loop(weak, interval, stop))
            .await
    });
}
/// Requests one index pass has in flight at its busiest (the segment, ANN, and statistics uploads
/// run side by side; the rest of a pass is a chain of single round trips).
const PASS_PEAK_REQUESTS: usize = 8;
/// Index passes that run at once across namespaces: the object store's connection budget (the
/// cache's `fetch_concurrency`, 512 by default) divided by what a pass can have in flight, so a
/// full set of passes fills the pool and cannot exceed it. Most of a small namespace's pass is
/// waiting on round trips (the manifest claim, the lease, the uploads, and the publication are
/// each one), so passes for many namespaces overlap; CPU is bounded by the shared build pool, and
/// memory by [`pass_budget`].
fn pass_concurrency(store: &bf_storage::Storage) -> usize {
    (store.fetch_concurrency() / PASS_PEAK_REQUESTS).max(4)
}
/// Namespaces with nothing to index that are checked for another writer's changes per second, in
/// total. A check is one HEAD of the next WAL slot, so this is at most 100 requests a second (about
/// 15 cents an hour on S3), and a node with up to 500 namespaces still checks each one every
/// `index_age`, as it always did. The old sweep did a whole pass's worth of requests for each.
const IDLE_POLLS_PER_SEC: usize = 100;
/// Concurrent surveys for older-layout vector indexes (see `reindex`).
const UPGRADE_CONCURRENCY: usize = 4;
/// A namespace of at most this many rows is primed after its first pass (see `Engine::prime`).
const PRIME_ROWS: u64 = 1024;
/// Memory units are MiB of unindexed tail.
const BUDGET_UNIT: u64 = 1 << 20;

/// The bytes of unindexed tail that one engine's index passes may hold in memory at once (as a
/// count of [`BUDGET_UNIT`] permits): `max_unindexed_bytes`, the most one namespace's tail can
/// reach, so the passes together stay under the bound a lone pass always had (and the recluster
/// builds' memory arithmetic subtracts it once). A pass takes what its tail weighs, never more
/// than the whole budget: one big pass runs alone, and small ones run side by side. It counts the
/// build working set only: the block caches have their own budgets, and passes do not fill them
/// (they read without admitting).
pub(crate) struct PassBudget {
    permits: std::sync::Arc<tokio::sync::Semaphore>,
    total: u64,
}
impl PassBudget {
    pub(crate) fn new(config: &EngineConfig) -> Self {
        let total = (config.max_unindexed_bytes / BUDGET_UNIT).clamp(2, u32::MAX as u64 / 2);
        Self {
            permits: std::sync::Arc::new(tokio::sync::Semaphore::new(total as usize)),
            total,
        }
    }
    /// Units a pass over a tail of `tail_bytes` holds: its real weight, capped at the whole budget
    /// (so it can always run once the others finish: no deadlock).
    fn units(&self, tail_bytes: u64) -> u32 {
        (tail_bytes / BUDGET_UNIT + 1).min(self.total) as u32
    }
}

/// What the loop shares with the per-namespace tasks it starts.
struct Sweep {
    /// Namespaces whose task is running: a namespace is never indexed twice at once, which keeps
    /// its publications in order.
    inflight: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Namespaces whose older-layout vector indexes have been upgraded (or never had any) since
    /// start.
    upgraded: std::sync::Mutex<std::collections::BTreeSet<String>>,
    upgrading: std::sync::atomic::AtomicUsize,
    /// Namespaces (and processes' first look at each) `adopt_early` is done with.
    adopted: std::sync::Mutex<std::collections::BTreeSet<String>>,
    /// Namespaces already primed (see `Engine::prime`).
    primed: std::sync::Mutex<std::collections::BTreeSet<String>>,
    /// Namespaces this process has read from the store once (see `Engine::has_local_work`).
    looked: std::sync::Mutex<std::collections::BTreeSet<String>>,
    /// Namespaces still owed this round's garbage collection.
    gc_owed: std::sync::Mutex<std::collections::BTreeSet<String>>,
}

/// A namespace's place in `Sweep::inflight`, released when its task ends, however it ends (a
/// panic in a pass must not leave the namespace unvisitable for the rest of the process).
struct Inflight {
    sweep: std::sync::Arc<Sweep>,
    ns: String,
}
impl Drop for Inflight {
    fn drop(&mut self) {
        self.sweep
            .inflight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.ns);
    }
}

/// How often the indexer looks for namespaces other nodes created: every half retention, but at
/// least once a minute. It is its own clock: tying it to garbage collection made a node with the
/// default retention (an hour) take half an hour to see a namespace a peer had just created.
fn discovery_period(retention: Duration) -> Duration {
    gc_round(retention).min(Duration::from_secs(60))
}
/// One garbage-collection round: every half retention, so an object retired at one round is past
/// retention by the next and nothing waits longer than one and a half retentions to be reclaimed.
fn gc_round(retention: Duration) -> Duration {
    retention.div_f64(2.0).max(Duration::from_secs(1))
}
/// `names` (sorted) rotated to start just after `cursor`, so a visit order that is cut short by
/// the free slots resumes where it stopped instead of favoring the first names every time.
fn rotate_after(names: &mut [String], cursor: &str) {
    let split = names.partition_point(|n| n.as_str() <= cursor);
    names.rotate_left(split);
}
/// Slots kept for collections and polls when namespaces with work outnumber the free slots, as a
/// share of them (one in eight, at least one): the busy ones must not starve those visits.
fn others_reserve(free: usize, others: usize) -> usize {
    others.min((free / 8).max(1))
}
/// What to start this tick with `free` slots: namespaces with work first (in the order given,
/// which the caller has rotated), keeping a share of the slots for the other visits.
fn pick_visits(busy: &[String], others: &[(String, Visit)], free: usize) -> Vec<(String, Visit)> {
    let busy_n = busy
        .len()
        .min(free - others_reserve(free, others.len()).min(free));
    let others_n = others.len().min(free - busy_n);
    busy[..busy_n]
        .iter()
        .map(|n| (n.clone(), Visit::Index))
        .chain(others[..others_n].iter().cloned())
        .collect()
}

async fn index_loop(
    weak: std::sync::Weak<crate::Inner>,
    interval: Duration,
    stop: std::sync::Arc<crate::stop::Stop>,
) {
    let mut last_gc = std::time::Instant::now();
    let mut last_discovery: Option<std::time::Instant> = None;
    let sweep = std::sync::Arc::new(Sweep {
        inflight: Default::default(),
        upgraded: Default::default(),
        upgrading: Default::default(),
        adopted: Default::default(),
        looked: Default::default(),
        primed: Default::default(),
        gc_owed: Default::default(),
    });
    let passes = weak
        .upgrade()
        .map_or(PASS_PEAK_REQUESTS, |inner| pass_concurrency(&inner.store));
    let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(passes));
    // Where each rotation resumes (the last name started), and the polling allowance carried
    // between ticks.
    let mut busy_cursor = String::new();
    let mut idle_cursor = String::new();
    let mut idle_credit = 0.0f64;
    loop {
        tokio::time::sleep(interval).await;
        let Some(inner) = weak.upgrade() else { break };
        let engine = Engine(inner);
        let retention = engine.0.config.retention;
        let round = gc_round(retention);
        let gc_due = last_gc.elapsed() >= round;
        if last_discovery.is_none_or(|t| t.elapsed() >= discovery_period(retention)) {
            if let Ok(objects) = engine.0.store.list("ns/").await {
                let names: std::collections::BTreeSet<_> = objects
                    .iter()
                    .filter_map(|o| o.key.strip_prefix("ns/").and_then(|s| s.split('/').next()))
                    .collect();
                for name in names {
                    let _ = engine.handle(name).await;
                }
            }
            last_discovery = Some(std::time::Instant::now());
        }
        if gc_due {
            if let Ok(mut owed) = sweep.gc_owed.lock() {
                owed.extend(engine.0.namespaces.load().keys().cloned());
            }
            last_gc = std::time::Instant::now();
        }
        // Namespaces with work come first, and so does a namespace's first read from the store.
        // Collections are spread over the round, and the rest are checked for other writers'
        // changes, at a bounded rate. Locks are held only to copy the two sets: the scan below
        // (which looks at every namespace's state) runs without them.
        let inflight = sweep
            .inflight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let looked = sweep
            .looked
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let (mut busy, mut idle) = (Vec::new(), Vec::new());
        {
            let handles = engine.0.namespaces.load();
            for (ns, handle) in handles.iter() {
                if inflight.contains(ns) {
                    continue;
                }
                if engine.has_local_work(ns, handle) || !looked.contains(ns) {
                    busy.push(ns.clone());
                } else {
                    idle.push(ns.clone());
                }
            }
        }
        busy.sort();
        idle.sort();
        rotate_after(&mut busy, &busy_cursor);
        let busy_set: std::collections::HashSet<&String> = busy.iter().collect();
        let mut others: Vec<(String, Visit)> = Vec::new();
        // Collections: the namespaces still owed, a share per tick that finishes the round in time.
        let ticks = (round.as_secs_f64() / interval.as_secs_f64())
            .ceil()
            .max(1.0);
        let owed: Vec<String> = sweep
            .gc_owed
            .lock()
            .map(|o| o.iter().cloned().collect())
            .unwrap_or_default();
        let share = (owed.len() as f64 / ticks).ceil() as usize;
        for ns in owed {
            if others.len() >= share {
                break;
            }
            // A busy namespace's collection rides on its visit (see `namespace_tick`).
            if inflight.contains(&ns) || busy_set.contains(&ns) {
                continue;
            }
            others.push((ns, Visit::Collect));
        }
        idle_credit = (idle_credit + IDLE_POLLS_PER_SEC as f64 * interval.as_secs_f64())
            .min(IDLE_POLLS_PER_SEC as f64);
        rotate_after(&mut idle, &idle_cursor);
        for ns in idle.into_iter().take(idle_credit as usize) {
            if !others.iter().any(|(n, _)| *n == ns) {
                others.push((ns, Visit::Poll));
            }
        }
        let chosen = pick_visits(&busy, &others, slots.available_permits());
        drop(busy_set);
        for (ns, visit) in chosen {
            let Ok(permit) = slots.clone().try_acquire_owned() else {
                break;
            };
            match visit {
                Visit::Index => busy_cursor = ns.clone(),
                Visit::Poll => {
                    // The allowance and the rotation advance only for polls that start.
                    idle_credit -= 1.0;
                    idle_cursor = ns.clone();
                }
                Visit::Collect => {}
            }
            let Ok(mut set) = sweep.inflight.lock() else {
                continue;
            };
            if !set.insert(ns.clone()) {
                continue;
            }
            drop(set);
            metrics::counter!("blowfish_indexer_visits_total", "class" => visit.label())
                .increment(1);
            let guard = Inflight {
                sweep: sweep.clone(),
                ns: ns.clone(),
            };
            let (engine, sweep, stop) = (engine.clone(), sweep.clone(), stop.clone());
            let running = stop.track();
            crate::query_worker::shared_runtime().spawn(async move {
                let _permit = permit;
                let _guard = guard;
                let work = engine.namespace_tick(&ns, visit, &sweep, &stop);
                let _ = stop.run_registered(running, work).await;
            });
        }
    }
}
/// Why the indexer visits a namespace.
#[derive(Clone, Copy)]
enum Visit {
    /// Known work, or the first read of the namespace: a full pass.
    Index,
    /// Nothing known to do: one HEAD asks whether another writer appended, and only a yes runs a pass.
    Poll,
    /// Its turn in the garbage-collection round.
    Collect,
}
impl Visit {
    fn label(self) -> &'static str {
        match self {
            Visit::Index => "index",
            Visit::Poll => "poll",
            Visit::Collect => "collect",
        }
    }
}
impl Engine {
    /// Whether this node knows of work for a namespace without asking the object store: tail
    /// rows to index, a backlog, a compaction, an upgrade, or a build waiting to be installed.
    fn has_local_work(&self, ns: &str, handle: &crate::Handle) -> bool {
        let state = handle.state.load();
        if !state.exists || state.seq == 0 {
            // Deleted, or not yet read from the store: polling and the first look handle these.
            return false;
        }
        // A tail that is not due yet is not work: a visit would find nothing to do (it costs a
        // LIST), and counting it would put every namespace written to in the busy set, where
        // those first in line starve the rest. It joins the busy set once it is due, on the tick
        // that finds it so (this check reads local state only).
        if (state.seq != state.indexed_through
            && !tail_waits(ns, &state, &self.0.config, tail_age(&state)))
            || handle.backlog.load(std::sync::atomic::Ordering::Acquire)
            || self.0.jobs.has_pending(ns)
        {
            return true;
        }
        let protected = self.0.jobs.protected(ns);
        let bulk = crate::auto_recluster::loading_with_backpressure(
            &state,
            Utc::now(),
            std::time::Instant::now(),
            &handle.backpressure,
            self.0.config.max_unindexed_bytes,
        );
        !tier(&state, &self.0.config, false, &protected, bulk).is_empty()
            || needs_rebuild(&state)
            || needs_text_upgrade(&state)
            || crate::slab_rows::needs(&state.ann_tiers)
            || crate::vector_locator::needs_retirement(&state, &protected)
    }
    /// Whether the WAL has nothing after this node's last entry for a loaded, checkpointed
    /// namespace without recluster tiers: one HEAD of the next slot (the probe a strong query
    /// uses), so an idle namespace costs one request instead of a whole pass.
    async fn wal_unchanged(&self, ns: &str) -> bool {
        let Ok(handle) = self.handle(ns).await else {
            return false;
        };
        let state = handle.state.load();
        if !state.exists || state.seq == 0 || state.root_only || !state.ann_tiers.is_empty() {
            return false;
        }
        let Ok(key) = handle.wal_key(&self.0.store, ns, state.seq + 1) else {
            return false;
        };
        matches!(
            self.0.store.head(&key).await,
            Err(bf_storage::Error::NotFound)
        )
    }
    /// Run one nearest-neighbor query (and one text query, where the schema has full-text
    /// attributes) on a small namespace this node has just indexed for the first time, so a
    /// client's first query finds the blocks it reads on the disk cache. Without this, the first
    /// query of each of thousands of small namespaces pays the chain of dependent object-store
    /// reads (the ANN cluster, then the rerank vectors) cold, about three round trips more than
    /// a repeat. The queries run in a priming context: their reads write the disk cache only
    /// (nothing enters memory, and no decoded value is kept), so priming does not grow the
    /// process. It is bounded: only namespaces of at most [`PRIME_ROWS`] rows, only with a disk
    /// cache, and only while the primed objects' bytes stay within an eighth of its budget.
    /// Results are ignored; nothing is written.
    async fn prime(&self, ns: &str) {
        static PRIMED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Ok(handle) = self.handle(ns).await else {
            return;
        };
        let state = handle.state.load();
        let (rows, bytes) = state.segments.iter().fold((0u64, 0u64), |(r, b), seg| {
            let files = seg.files.values().map(|f| f.size).sum::<u64>();
            (r + u64::from(seg.row_count), b + files)
        });
        let budget = self.0.store.disk_cache_bytes() / 8;
        if !state.exists
            || rows == 0
            || rows > PRIME_ROWS
            || !state.ann_tiers.is_empty()
            || budget == 0
            || PRIMED_BYTES
                .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed)
                .saturating_add(bytes)
                > budget
        {
            return;
        }
        let mut requests = Vec::new();
        for (name, column) in state.schema.iter() {
            if let Some((dims, _)) = segment::dense_type(column) {
                let value = vec![1.0 / (dims.max(1) as f32).sqrt(); dims];
                requests.push(serde_json::json!({
                    "rank_by": [name, "ANN", value], "top_k": 10, "include_attributes": ["id"],
                    "consistency": {"level": "eventual"},
                }));
            } else if column.full_text_search.is_some() {
                requests.push(serde_json::json!({
                    "rank_by": [name, "BM25", "the"], "top_k": 10, "include_attributes": ["id"],
                    "consistency": {"level": "eventual"},
                }));
            }
        }
        for request in requests {
            if let Ok(request) = serde_json::from_value(request) {
                let _ = crate::read_cache::priming(self.query(ns, request)).await;
            }
        }
    }
    /// One visit to a namespace: what the sequential sweep did for each in turn.
    async fn namespace_tick(
        &self,
        ns: &str,
        visit: Visit,
        sweep: &std::sync::Arc<Sweep>,
        stop: &std::sync::Arc<crate::stop::Stop>,
    ) {
        if matches!(visit, Visit::Collect) {
            let owed = sweep.gc_owed.lock().is_ok_and(|mut o| o.remove(ns));
            if owed && let Err(e) = self.collect_garbage(ns).await {
                tracing::warn!(error=%e,"background garbage collection deferred");
            }
            return;
        }
        // Once per namespace and process, before an index pass can compact the sources of a
        // build that finished before the last shutdown.
        if !sweep.adopted.lock().is_ok_and(|a| a.contains(ns))
            && self.adopt_early(ns).await
            && let Ok(mut a) = sweep.adopted.lock()
        {
            a.insert(ns.to_string());
        }
        let quiet = matches!(visit, Visit::Poll) && self.wal_unchanged(ns).await;
        if let Ok(mut l) = sweep.looked.lock() {
            l.insert(ns.to_string());
        }
        let fresh = self
            .handle(ns)
            .await
            .map(|h| built_from_empty(&h.state.load()))
            .unwrap_or(false);
        let worked = if quiet {
            false
        } else {
            match self.index_namespace(ns, false).await {
                Ok(worked) => worked,
                Err(e) => {
                    tracing::warn!(error=%e, "background indexing deferred");
                    false
                }
            }
        };
        if worked {
            metrics::counter!("blowfish_indexer_passes_total").increment(1);
            if sweep.primed.lock().is_ok_and(|p| !p.contains(ns)) {
                if let Ok(mut p) = sweep.primed.lock() {
                    p.insert(ns.to_string());
                }
                self.prime(ns).await;
            }
        }
        // Local decisions only (a build starts or retries only when its own clock says so), and
        // a namespace with no tier yet looks idle to the WAL probe: its build still has to start.
        self.consider_recluster(ns).await;
        let pending = !sweep.upgraded.lock().is_ok_and(|u| u.contains(ns));
        // Segments this process built from an empty namespace are in the current layout.
        if pending && fresh && worked {
            if let Ok(mut u) = sweep.upgraded.lock() {
                u.insert(ns.to_string());
            }
        } else if pending
            && sweep
                .upgrading
                .try_update(
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                    |n| (n < UPGRADE_CONCURRENCY).then_some(n + 1),
                )
                .is_ok()
        {
            let (engine, ns, sweep, stop) =
                (self.clone(), ns.to_string(), sweep.clone(), stop.clone());
            let running = stop.track();
            tokio::spawn(async move {
                // The slot is released however the task ends: a panic or a cancelled upgrade must
                // not leak it, or upgrades stop for the life of the process.
                struct Slot(std::sync::Arc<Sweep>);
                impl Drop for Slot {
                    fn drop(&mut self) {
                        self.0
                            .upgrading
                            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                    }
                }
                let _slot = Slot(sweep.clone());
                // A namespace with no checkpoint yet has no old indexes: new ones are fast-scan.
                let Some(result) = stop
                    .run_registered(running, engine.reindex(&ns, &Default::default()))
                    .await
                else {
                    // Shutting down: a later start resumes the upgrade.
                    return;
                };
                match result {
                    Ok(_) => {
                        if let Ok(mut u) = sweep.upgraded.lock() {
                            u.insert(ns);
                        }
                    }
                    Err(e) if e.status == 404 => {
                        if let Ok(mut u) = sweep.upgraded.lock() {
                            u.insert(ns);
                        }
                    }
                    Err(e) => {
                        tracing::warn!(error=%e, "vector index upgrade deferred");
                        tokio::time::sleep(Duration::from_secs(30)).await;
                    }
                }
            });
        }
        // A namespace that is busy every tick would never reach a `Collect` visit (it is already
        // chosen), so its collection rides on this visit instead.
        let owed = sweep.gc_owed.lock().is_ok_and(|mut o| o.remove(ns));
        if owed && let Err(e) = self.collect_garbage(ns).await {
            tracing::warn!(error=%e,"background garbage collection deferred");
        }
    }
}
/// Whether every segment a pass publishes for this state is one this process builds: the
/// namespace has no segments, and its state has been read (`seq > 0`). A handle not yet loaded
/// after a restart also has no segments, but the store may hold older-layout ones.
fn built_from_empty(state: &NamespaceState) -> bool {
    state.segments.is_empty() && state.seq > 0
}
/// Segments holding rows some recluster tier covers, directly or through lineage. A flush keeps
/// them listed even once every row is deleted.
pub(crate) fn covered_segments(manifest: &Manifest) -> std::collections::BTreeSet<String> {
    crate::lineage::covered(&manifest.segments, &manifest.ann_tiers, &manifest.lineage)
}
/// A recluster tier holds rows of the segments it covers: once a covered segment is gone with no
/// lineage to where its rows went (a schema rebuild, or deletion of the namespace), it can never
/// answer again, so retire it. Lineage no remaining tier refers to is dropped too.
pub(crate) fn retire_stale_tiers(manifest: &mut Manifest) {
    let mut stale = Vec::new();
    for (attr, tiers) in &manifest.ann_tiers {
        for (n, set) in tiers.iter().enumerate() {
            if !crate::lineage::reachable(&manifest.segments, &manifest.lineage, set) {
                stale.push((attr.clone(), n));
            }
        }
        // A delta is built against its base's cells and never answers without it.
        if stale.iter().any(|(a, n)| a == attr && *n == 0) {
            stale.retain(|(a, _)| a != attr);
            stale.extend((0..tiers.len()).map(|n| (attr.clone(), n)));
        }
    }
    for (attr, n) in stale.into_iter().rev() {
        let tiers = manifest.ann_tiers.get_mut(&attr).expect("listed above");
        let set = tiers.remove(n);
        tracing::warn!(
            attribute = attr.as_str(),
            tier = n,
            "recluster: tier retired, its covered segments are gone"
        );
        metrics::counter!("blowfish_recluster_tiers_stale_total").increment(1);
        if tiers.is_empty() {
            manifest.ann_tiers.remove(&attr);
        }
        retire_slabs(manifest, &set);
    }
    crate::lineage::prune(manifest);
}
pub(crate) fn retire_slabs(manifest: &mut Manifest, set: &bf_wal::SlabSet) {
    // Objects another remaining tier still uses (a delta's base, or cells shared) stay.
    let kept: std::collections::BTreeSet<String> = manifest
        .ann_tiers
        .values()
        .flatten()
        .flat_map(crate::auto_recluster::tier_keys)
        .collect();
    for key in crate::auto_recluster::tier_keys(set) {
        if !kept.contains(&key) {
            retire(manifest, key);
        }
    }
}
pub(crate) fn retire(manifest: &mut Manifest, key: String) {
    if !manifest.retired.iter().any(|r| r.key == key) {
        manifest.retired.push(RetiredObject {
            key,
            retired_at: Utc::now(),
        });
    }
}
/// Move per-term text statistics out of the manifest into their own object, so only BM25 queries
/// (and the indexer) read them.
async fn externalize_text_stats(
    store: &bf_storage::Storage,
    ns: &str,
    manifest: &mut Manifest,
) -> Result<(), ApiError> {
    if manifest.stats.text.is_empty() {
        return Ok(());
    }
    let text = std::mem::take(&mut manifest.stats.text);
    let (bytes, index) = crate::text::encode_text_stats(&text)?;
    let mut file = segment::put_file(
        store,
        format!("ns/{ns}/segments/text-stats-{}.bfs", uuid::Uuid::new_v4()),
        bytes,
        0,
    )
    .await?;
    file.stats_index = Some(index);
    manifest.text_stats = Some(file);
    Ok(())
}
/// `adjust` without the text statistics: the rows and logical bytes of `docs`.
fn adjust_rows<D: std::borrow::Borrow<bf_types::Document>>(
    stats: &mut NamespaceStats,
    docs: &BTreeMap<bf_types::Id, D>,
    add: bool,
) {
    use rayon::prelude::*;
    let docs: Vec<&bf_types::Document> = docs.values().map(std::borrow::Borrow::borrow).collect();
    let rows = docs.len() as u64;
    let bytes: u64 = docs
        .par_iter()
        .map(|d| json_size(d).expect("document serializes"))
        .sum();
    if add {
        stats.rows += rows;
        stats.logical_bytes += bytes;
    } else {
        stats.rows = stats.rows.saturating_sub(rows);
        stats.logical_bytes = stats.logical_bytes.saturating_sub(bytes);
    }
}
fn adjust<D: std::borrow::Borrow<bf_types::Document>>(
    stats: &mut NamespaceStats,
    docs: &BTreeMap<bf_types::Id, D>,
    add: bool,
    schema: &bf_types::Schema,
) {
    use rayon::prelude::*;
    let docs: Vec<&bf_types::Document> = docs.values().map(std::borrow::Borrow::borrow).collect();
    crate::text::adjust_batch(stats, &docs, schema, add);
    let rows = docs.len() as u64;
    let bytes: u64 = docs
        .par_iter()
        .map(|d| serde_json::to_vec(d).expect("document serializes").len() as u64)
        .sum();
    if add {
        stats.rows += rows;
        stats.logical_bytes += bytes;
    } else {
        stats.rows = stats.rows.saturating_sub(rows);
        stats.logical_bytes = stats.logical_bytes.saturating_sub(bytes);
    }
}
impl Engine {
    /// Flush a namespace's current tail and compact one eligible tier.
    /// `force` bypasses local freshness, size, age, and advisory lease checks,
    /// but never epoch fencing.
    /// Returns false when there was no work or another indexer won the publication.
    /// One index pass, repeated while WAL entries remain beyond the prefix the pass replayed: a
    /// backlog is indexed and published in prefixes of about `max_unindexed_bytes`, each an
    /// ordinary fenced publication (a crash between two leaves the earlier ones installed and the
    /// rest in the WAL), so recovery never holds the whole backlog decoded at once.
    pub async fn index_namespace(&self, ns: &str, force: bool) -> Result<bool, ApiError> {
        let mut worked = false;
        loop {
            // A pass reads each segment once (to merge it, or to fold in its statistics) and
            // then retires or rewrites it: nothing it reads is worth a place in the block caches,
            // where across thousands of namespaces it would crowd out what queries reuse.
            let context = crate::read_cache::ReadContext {
                admit: false,
                ..crate::read_cache::ReadContext::new(self.0.read_cache.clone())
            };
            let did =
                crate::read_cache::scope(context, self.index_namespace_inner(ns, force)).await?;
            worked |= did;
            let more = self
                .handle(ns)
                .await?
                .backlog
                .load(std::sync::atomic::Ordering::Acquire);
            if !(did && more) {
                return Ok(worked);
            }
        }
    }
    /// Replay a bounded prefix of the WAL after this state (see `snapshot::catch_up_prefix`).
    /// Returns whether entries remain.
    async fn catch_up_prefix(
        &self,
        wal: &Wal,
        state: &mut NamespaceState,
    ) -> Result<bool, ApiError> {
        snapshot::catch_up_prefix(wal, state, self.0.config.max_unindexed_bytes, &self.0.store)
            .await
    }
    async fn index_namespace_inner(&self, ns: &str, force: bool) -> Result<bool, ApiError> {
        let t0 = std::time::Instant::now();
        let handle = self.handle(ns).await?;
        let bulk = |state: &NamespaceState| {
            crate::auto_recluster::loading_with_backpressure(
                state,
                Utc::now(),
                std::time::Instant::now(),
                &handle.backpressure,
                self.0.config.max_unindexed_bytes,
            )
        };
        let wal = Wal::new(self.0.store.clone(), ns).map_err(log_error)?;
        // A built recluster tier waiting to be installed is work too, as are the segments a build
        // covers (compaction leaves them alone).
        let protected = self.0.jobs.protected(ns);
        let installing = self.0.jobs.has_pending(ns);
        // Object existence is advisory until this pass claims its publication epoch. Probe
        // outside the namespace lock, so an idle survey never stalls queries or commits.
        let (tiers, probe_due) = {
            let state = handle.state.load();
            (
                state.ann_tiers.clone(),
                force || state.refreshed.elapsed() >= self.0.config.index_age,
            )
        };
        let missing_map = if probe_due {
            self.0.store.cached_bucket_format().map_err(storage_error)?;
            crate::slab_rows::missing(
                &self.0.store,
                &tiers,
                handle
                    .row_map_probe
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            )
            .await?
        } else {
            None
        };
        let (state, row_maps) = {
            let mut state = handle.state.lock().await;
            if state.root_only {
                // Queries keep the compact manifest copy; a build must publish the segments' text
                // headers, so take the full manifest first.
                self.catch_up_prefix(&wal, &mut state).await?;
            }
            // Local commits and queued compaction are already known. Poll remote
            // writers at the configured maximum tail age while idle, rather than
            // holding this lock across two object-store calls on every tick.
            if !force
                && missing_map.is_none()
                && state.seq > 0
                && state.seq == state.indexed_through
                && state.refreshed.elapsed() < self.0.config.index_age
                && tier(&state, &self.0.config, force, &protected, bulk(&state)).is_empty()
                && !(needs_text_upgrade(&state)
                    || (crate::slab_rows::needs(&state.ann_tiers)
                        || crate::vector_locator::needs_retirement(&state, &protected)))
                && !installing
                && !handle.backlog.load(std::sync::atomic::Ordering::Acquire)
            {
                return Ok(false);
            }
            self.0.store.cached_bucket_format().map_err(storage_error)?;
            // Only a prefix of a long backlog: this pass indexes it, and the next takes the rest.
            let truncated = self.catch_up_prefix(&wal, &mut state).await?;
            handle
                .backlog
                .store(truncated, std::sync::atomic::Ordering::Release);
            // Decide whether there is work before cloning: the tail can hold hundreds of MiB,
            // and a clone under this lock stalls every concurrent write.
            if !state.exists {
                return Ok(false);
            }
            let row_maps = crate::slab_rows::needs(&state.ann_tiers) || missing_map.is_some();
            let will_rebuild = needs_rebuild(&state);
            let will_compact = tier(&state, &self.0.config, force, &protected, bulk(&state));
            let upgrade = needs_text_upgrade(&state)
                || (row_maps || crate::vector_locator::needs_retirement(&state, &protected))
                || installing;
            if state.seq == state.indexed_through
                && will_compact.is_empty()
                && !will_rebuild
                && !upgrade
            {
                return Ok(false);
            }
            if !force
                && !will_rebuild
                && !upgrade
                && will_compact.is_empty()
                && tail_waits(ns, &state, &self.0.config, tail_age(&state))
            {
                return Ok(false);
            }
            (state.clone(), row_maps)
        };
        if !state.exists {
            return Ok(false);
        }
        crate::ann::stage(t0, "idx lock+clone");
        // Rejected writes wait for this pass to publish (see `drain::retry_after_ms`).
        let _pass = crate::drain::begin(ns, state.tail_bytes);
        // Hold this pass's share of the memory budget: what its tail weighs, at most all of it.
        let budget = &self.0.pass_budget;
        let _held = budget
            .permits
            .acquire_many(budget.units(state.tail_bytes))
            .await
            .ok();
        // Past every early return: this pass builds or compacts, so freed pages should leave quickly.
        let _busy = bf_alloc::busy();
        // A recluster build waits between slabs while this runs.
        let _indexing = crate::auto_recluster::indexing();
        let mut state = state;
        let rebuild = needs_rebuild(&state);
        // A chunked statistics object is updated by streaming it (see `text::merge_text_stats`),
        // so the per-term map never enters memory. A rebuild, which recomputes every statistic,
        // and the legacy whole-object format load it completely.
        let mut external = state
            .text_stats
            .as_ref()
            .is_some_and(|f| f.stats_index.is_some())
            && !rebuild;
        if !external {
            crate::text::hydrate(&self.0.store, &mut state).await?;
        }
        crate::ann::stage(t0, "idx hydrate");
        let compact = tier(&state, &self.0.config, force, &protected, bulk(&state));
        let upgrade = needs_text_upgrade(&state)
            || (row_maps || crate::vector_locator::needs_retirement(&state, &protected))
            || installing;
        if state.seq == state.indexed_through && compact.is_empty() && !rebuild && !upgrade {
            return Ok(false);
        }
        let old = wal.latest_manifest().await.map_err(log_error)?;
        let old_sequence = old.as_ref().map_or(0, |(s, _)| *s);
        if old_sequence != state.manifest_seq {
            return Ok(false);
        }
        let age = tail_age(&state);
        if !force
            && !rebuild
            && !upgrade
            && compact.is_empty()
            && tail_waits(ns, &state, &self.0.config, age)
        {
            return Ok(false);
        }
        let mut manifest = old.map(|(_, m)| m).unwrap_or_else(|| Manifest {
            format_version: bf_wal::MANIFEST_FORMAT_VERSION,
            schema: state.schema.clone(),
            distance_metric: state.metric,
            id_type: state.schema["id"].data_type.clone().expect("id schema"),
            created_at: state.created_at,
            indexed_through: 0,
            indexer_epoch: 0,
            deleted: false,
            segments: state.segments.to_vec(),
            stats: Default::default(),
            text_stats: None,
            ann_dirs: Default::default(),
            ann_tiers: (*state.ann_tiers).clone(),
            lineage: (*state.lineage).clone(),
            updated_at: None,
            retired: vec![],
            checkpoints: vec![],
            pruned_through: 0,
            bulk_load_at: None,
            root: false,
        });
        if !force
            && let Some(lease) = wal
                .indexer_lease(manifest.indexer_epoch)
                .await
                .map_err(log_error)?
            && lease.owner != self.0.owner
            && lease.expires_at > Utc::now()
        {
            return Ok(false);
        }
        let epoch = manifest.indexer_epoch;
        manifest.indexer_epoch += 1;
        let claim = match wal.publish_fenced(old_sequence, epoch, &manifest).await {
            Ok(s) => s,
            Err(bf_wal::Error::Fenced) => return Ok(false),
            Err(e) => return Err(log_error(e)),
        };
        wal.create_lease(
            manifest.indexer_epoch,
            &IndexerLease {
                owner: self.0.owner,
                expires_at: Utc::now()
                    + chrono::Duration::from_std(self.0.config.lease_duration)
                        .unwrap_or(chrono::Duration::seconds(30)),
            },
        )
        .await
        .map_err(log_error)?;
        // Include the claim's retirement records in the subsequent publication.
        manifest = wal
            .latest_manifest()
            .await
            .map_err(log_error)?
            .ok_or_else(|| ApiError::new(503, "manifest disappeared"))?
            .1;
        if manifest.indexer_epoch != epoch + 1 {
            return Ok(false);
        }
        crate::ann::stage(t0, "idx claim");
        let store = &self.0.store;
        manifest.stats = (*state.stats).clone();
        // The previous text statistics object is replaced by this publication.
        let previous_text = manifest.text_stats.take();
        // With `external` statistics, changes accumulate here and merge into the object at the end.
        let (mut added_stats, mut removed_stats) =
            (NamespaceStats::default(), NamespaceStats::default());
        // A tombstone followed by recreation discards every old segment and its statistics.
        if state.segments.is_empty() && !manifest.segments.is_empty() {
            for seg in manifest.segments.clone() {
                for file in seg.files.values().chain(std::iter::once(&seg.live)) {
                    retire(&mut manifest, file.key.clone());
                }
            }
            manifest.segments.clear();
            manifest.stats = NamespaceStats::default();
            external = false;
        }
        let mut merged_text: Option<bf_wal::SegmentFile> = None;
        let segments = if rebuild {
            let mut rebuilt = vec![];
            manifest.stats = NamespaceStats::default();
            for seg in &state.segments {
                let live = snapshot::allowed(store, &state, seg, None).await?;
                let mut docs =
                    crate::vector_locator::scope(&state, segment::documents(store, seg, &live))
                        .await?;
                for doc in docs.values_mut() {
                    doc.retain(|name, _| state.schema.contains_key(name));
                }
                adjust(&mut manifest.stats, &docs, true, &state.schema);
                if !docs.is_empty() {
                    rebuilt.extend(
                        build_segments(
                            store,
                            ns,
                            &state.schema,
                            state.metric,
                            &docs,
                            BTreeMap::new(),
                            seg.wal_start,
                            seg.wal_end,
                            &Default::default(),
                            &self.0.config,
                            None,
                        )
                        .await?,
                    );
                }
                for file in seg.files.values().chain(std::iter::once(&seg.live)) {
                    retire(&mut manifest, file.key.clone());
                }
            }
            if !state.docs.is_empty() {
                adjust(
                    &mut manifest.stats,
                    &state.docs_btree(),
                    true,
                    &state.schema,
                );
                rebuilt.extend(
                    build_segments(
                        store,
                        ns,
                        &state.schema,
                        state.metric,
                        &state.docs_btree(),
                        BTreeMap::new(),
                        state.indexed_through + 1,
                        state.seq,
                        &Default::default(),
                        &self.0.config,
                        None,
                    )
                    .await?,
                );
            }
            rebuilt
        } else {
            let mut segments = vec![];
            crate::ann::stage(t0, "idx pre-live");
            let mut covered = covered_segments(&manifest);
            covered.extend(protected.iter().cloned());
            let (masks, removed) = crate::vector_locator::scope(
                &state,
                crate::statistics::removals(store, &state, self.0.config.build_concurrency),
            )
            .await?;
            if external {
                removed_stats = removed;
            } else {
                crate::statistics::merge(&mut manifest.stats, removed, false);
            }
            for (mut seg, (live, keep)) in state.segments.iter().cloned().zip(masks) {
                let deleted = &live - &keep;
                if !deleted.is_empty() {
                    retire(&mut manifest, seg.live.key.clone());
                    // A covered segment stays listed, with no live rows, while its tier does:
                    // the tier still holds its rows, and queries mask them out.
                    if keep.is_empty() && !covered.contains(&seg.id) {
                        for file in seg.files.values() {
                            retire(&mut manifest, file.key.clone());
                        }
                        continue;
                    }
                    segment::set_live(store, ns, &mut seg, &keep).await?;
                }
                segments.push(seg);
            }
            crate::ann::stage(t0, "idx live");
            // Compaction only replaces selected disjoint live collections. New tail rows
            // are already masked out of old segments, so the merged result has unique IDs.
            let mut compact_docs: BTreeMap<bf_types::Id, std::sync::Arc<bf_types::Document>> =
                BTreeMap::new();
            // Vector attributes travel as packed stored-precision bytes, not documents.
            let strip: std::collections::BTreeSet<String> = state
                .schema
                .iter()
                .filter(|(_, c)| segment::dense_type(c).is_some() && c.filterable != Some(true))
                .map(|(name, _)| name.clone())
                .collect();
            // Delegate an attribute only when its tier owns every row of every input.
            // A partially covered merge still builds its own ANN.
            let sources = crate::vector_locator::Sources::new(&state);
            let delegated: std::collections::BTreeSet<String> = strip
                .iter()
                .filter(|attr| {
                    state
                        .segments
                        .iter()
                        .filter(|seg| compact.contains(&seg.id))
                        .all(|seg| sources.covers(seg, attr))
                })
                .cloned()
                .collect();
            let mut compact_vectors: BTreeMap<String, Vec<segment::PackedPart>> = BTreeMap::new();
            let mut start = u64::MAX;
            let mut end = 0;
            // Merged segments whose rows a tier covers: their surviving rows and IDs, for lineage.
            let lineage_sources = covered_segments(&manifest);
            let mut tracked: Vec<(String, RoaringBitmap, std::sync::Arc<segment::IdIndex>)> =
                Vec::new();
            if !compact.is_empty() {
                let mut remaining = vec![];
                for seg in segments {
                    if compact.contains(&seg.id) {
                        let live = segment::live(store, &seg).await?;
                        if lineage_sources.contains(&seg.id) {
                            tracked.push((
                                seg.id.clone(),
                                live.clone(),
                                segment::ids(store, &seg).await?,
                            ));
                        }
                        let (docs, vectors) = crate::vector_locator::scope(
                            &state,
                            segment::compaction_rows(store, &seg, &live, &strip, &delegated),
                        )
                        .await?;
                        compact_docs.extend(crate::shared(docs));
                        for (name, part) in vectors {
                            compact_vectors.entry(name).or_default().push(part);
                        }
                        start = start.min(seg.wal_start);
                        end = end.max(seg.wal_end);
                        for file in seg.files.values().chain(std::iter::once(&seg.live)) {
                            retire(&mut manifest, file.key.clone());
                        }
                    } else {
                        remaining.push(seg);
                    }
                }
                segments = remaining;
                crate::ann::stage(t0, "idx compact_read");
            }
            let flushing = state.seq > state.indexed_through && !state.docs.is_empty();
            // The flush segments, the compaction output, and the tail's text statistics are
            // independent: build them at the same time.
            let stats_job = flushing.then(|| {
                let docs = state.docs_btree();
                let mut stats = if external {
                    NamespaceStats::default()
                } else {
                    std::mem::take(&mut manifest.stats)
                };
                tokio::task::spawn_blocking(move || {
                    // The text statistics come from the segment builds' own tokens (`counts`).
                    adjust_rows(&mut stats, &docs, true);
                    stats
                })
            });
            let counts = std::sync::Arc::new(segment::TextCounts::default());
            let (flushed_tx, flushed_rx) = tokio::sync::oneshot::channel::<()>();
            let flush = async {
                if flushing {
                    let built = build_segments(
                        store,
                        ns,
                        &state.schema,
                        state.metric,
                        &state.docs_btree(),
                        BTreeMap::new(),
                        state.indexed_through + 1,
                        state.seq,
                        &Default::default(),
                        &self.0.config,
                        Some(&counts),
                    )
                    .await;
                    if built.is_ok() {
                        let _ = flushed_tx.send(());
                    }
                    built
                } else {
                    Ok(vec![])
                }
            };
            let compact_packed =
                segment::merge_packed(&state.schema, &compact_docs, compact_vectors)?;
            let merged_lineage: Vec<crate::lineage::Merged> = if tracked.is_empty() {
                Vec::new()
            } else {
                let order: Vec<&bf_types::Id> = compact_docs.keys().collect();
                tracked
                    .iter()
                    .map(|(id, live, ids)| {
                        let rows = live
                            .iter()
                            .map(|row| {
                                let id = ids.get(row as usize).ok_or_else(segment::corrupt)?;
                                let at =
                                    order.binary_search(&id).map_err(|_| segment::corrupt())?;
                                Ok((row, at as u32))
                            })
                            .collect::<Result<Vec<_>, ApiError>>()?;
                        Ok(crate::lineage::Merged {
                            segment: id.clone(),
                            rows,
                        })
                    })
                    .collect::<Result<_, ApiError>>()?
            };
            let compacted = async {
                if compact_docs.is_empty() {
                    Ok(vec![])
                } else {
                    build_segments(
                        store,
                        ns,
                        &state.schema,
                        state.metric,
                        &compact_docs,
                        compact_packed,
                        start,
                        end,
                        &delegated,
                        &self.0.config,
                        None,
                    )
                    .await
                }
            };
            // The statistics merge needs only the tail's statistics and the previous object, not
            // the built segments, so it runs beside the builds (it is mostly object-store
            // transfer, and the builds leave cores idle while they wait on uploads).
            let removed_text = std::mem::take(&mut removed_stats.text);
            let previous_for_merge = previous_text.clone();
            let text_merge = async {
                // The previous statistics object is read while the flush builds, not after it.
                let prefetch = async {
                    match previous_for_merge.as_ref().filter(|_| external) {
                        Some(previous) => Some(segment::read_whole_uncached(store, previous).await),
                        None => None,
                    }
                };
                let counted = async {
                    match stats_job {
                        Some(job) => {
                            let mut stats = job.await.map_err(segment::index_error)?;
                            // The text counts are complete once every flush segment is built.
                            flushed_rx
                                .await
                                .map_err(|_| ApiError::new(500, "flush did not finish"))?;
                            counts.apply(&mut stats);
                            Ok::<_, ApiError>(Some(stats))
                        }
                        None => Ok(None),
                    }
                };
                let (tail_stats, old) = futures::future::join(counted, prefetch).await;
                let mut tail_stats = tail_stats?;
                if !external {
                    return Ok::<_, ApiError>((tail_stats, None));
                }
                let added_text = tail_stats
                    .as_mut()
                    .map(|s| std::mem::take(&mut s.text))
                    .unwrap_or_default();
                if crate::text::unchanged_stats(&added_text, &removed_text) {
                    return Ok((tail_stats, None));
                }
                let previous = previous_for_merge
                    .as_ref()
                    .expect("external statistics object");
                let old = old.expect("external statistics object")?;
                let index = previous.stats_index.clone().expect("chunked statistics");
                let (bytes, index) = tokio::task::spawn_blocking(move || {
                    crate::text::merge_text_stats(&old, &index, &added_text, &removed_text)
                })
                .await
                .map_err(segment::index_error)??;
                let mut file = segment::put_file(
                    store,
                    format!("ns/{ns}/segments/text-stats-{}.bfs", uuid::Uuid::new_v4()),
                    bytes,
                    0,
                )
                .await?;
                file.stats_index = Some(index);
                Ok((tail_stats, Some(file)))
            };
            let (flushed, compacted, (tail_stats, merged)) =
                futures::future::try_join3(flush, compacted, text_merge).await?;
            crate::ann::stage(t0, "idx builds");
            if let Some(stats) = tail_stats {
                if external {
                    added_stats = stats;
                } else {
                    manifest.stats = stats;
                }
            }
            merged_text = merged;
            if !tracked.is_empty() {
                crate::lineage::record(store, ns, &mut manifest, &merged_lineage, &compacted)
                    .await?;
            }
            segments.extend(flushed);
            segments.extend(compacted);
            segments
        };
        manifest.deleted = false;
        manifest.segments = segments;
        let old_vectors = crate::vector_locator::Sources::new(&state);
        retire_stale_tiers(&mut manifest);
        crate::vector_locator::restore_uncovered(store, ns, &mut manifest, &old_vectors).await?;
        // Rewrite bounded batches under this publication's epoch claim. A failed or fenced
        // pass leaves only unreferenced objects for GC; it never deletes uncertain uploads.
        let old = crate::text_upgrade::upgrade(store, ns, &mut manifest.segments).await?;
        for key in old {
            retire(&mut manifest, key);
        }
        // A finished recluster tier joins this publication if its segments are still here.
        let installed = self.0.jobs.install(ns, &mut manifest);
        if installed.is_some() {
            // A new base covers the merged segments' targets itself: their lineage goes.
            crate::lineage::prune(&mut manifest);
        }
        crate::vector_locator::restore_uncovered(store, ns, &mut manifest, &old_vectors).await?;
        crate::slab_rows::ensure(store, ns, &mut manifest, 1, missing_map.as_deref()).await?;
        crate::vector_locator::retire_covered(&mut manifest, &protected);
        // Rebuild each vector attribute's ANN directories only when their segment list changed.
        let attributes: std::collections::BTreeSet<String> = manifest
            .segments
            .iter()
            .flat_map(|s| s.files.keys())
            .filter_map(|k| k.strip_prefix("annv2:").map(str::to_string))
            .collect();
        let previous_dirs = std::mem::take(&mut manifest.ann_dirs);
        for attr in attributes {
            // The two layouts are independent objects: write them at the same time.
            let sources = manifest
                .segments
                .iter()
                .filter(|s| crate::upgrade::files(s, &attr).is_some())
                .cloned()
                .collect::<Vec<_>>();
            let layouts = [crate::ann_dir::Layout::Segments];
            let built = futures::future::try_join_all(layouts.iter().map(|layout| {
                crate::ann_dir::build(
                    store,
                    ns,
                    &sources,
                    &attr,
                    *layout,
                    previous_dirs.get(&layout.dir_key(&attr)),
                )
            }))
            .await?;
            for (layout, file) in layouts.iter().zip(built) {
                if let Some(file) = file {
                    manifest.ann_dirs.insert(layout.dir_key(&attr), file);
                }
            }
        }
        for (role, old) in &previous_dirs {
            if !manifest.ann_dirs.contains_key(role) {
                retire(&mut manifest, crate::ann_dir::hint_key(ns, role));
            }
            if !manifest.ann_dirs.values().any(|f| f.key == old.key) {
                retire(&mut manifest, old.key.clone());
            }
        }
        crate::ann::stage(t0, "idx dirs");
        manifest.schema = state.schema.clone();
        manifest.distance_metric = state.metric;
        manifest.id_type = state.schema["id"].data_type.clone().expect("id schema");
        manifest.created_at = state.created_at;
        manifest.updated_at = Some(state.updated_at);
        manifest.indexed_through = state.seq;
        if external && merged_text.is_none() {
            // Nothing changed in the text statistics (a compaction, say): keep the object.
            manifest.stats.rows = manifest
                .stats
                .rows
                .saturating_add(added_stats.rows)
                .saturating_sub(removed_stats.rows);
            manifest.stats.logical_bytes = manifest
                .stats
                .logical_bytes
                .saturating_add(added_stats.logical_bytes)
                .saturating_sub(removed_stats.logical_bytes);
            manifest.text_stats = previous_text.clone();
        } else if external {
            manifest.stats.rows = manifest
                .stats
                .rows
                .saturating_add(added_stats.rows)
                .saturating_sub(removed_stats.rows);
            manifest.stats.logical_bytes = manifest
                .stats
                .logical_bytes
                .saturating_add(added_stats.logical_bytes)
                .saturating_sub(removed_stats.logical_bytes);
            manifest.text_stats = Some(merged_text.take().expect("merged statistics object"));
        } else {
            externalize_text_stats(store, ns, &mut manifest).await?;
        }
        if let Some(previous) = previous_text
            && manifest
                .text_stats
                .as_ref()
                .is_none_or(|f| f.key != previous.key)
        {
            retire(&mut manifest, previous.key);
        }
        crate::ann::stage(t0, "idx text_stats");
        // A load-sized flush, written at a load's rate: the recluster trigger holds builds while
        // loads continue, across restarts too. A steady stream of writes is not a load: its rows
        // go into delta tiers as they come.
        if state.docs.len() >= self.0.config.bulk_flush_rows.max(4) / 4
            && state.docs.len() as f64 / age.as_secs_f64().max(1.0)
                >= self.0.config.bulk_load_rows_per_sec
        {
            manifest.bulk_load_at = Some(Utc::now());
        }
        let generation = match wal
            .publish_fenced(claim, manifest.indexer_epoch, &manifest)
            .await
        {
            Ok(generation) => generation,
            Err(bf_wal::Error::Fenced) => return Ok(false),
            Err(e) => return Err(log_error(e)),
        };
        if let Some(installed) = installed {
            installed.published();
        }
        crate::ann::stage(t0, "idx publish");
        crate::drain::record(state.tail_bytes, t0.elapsed());
        let mut current = handle.state.lock().await;
        // This node wrote the manifest and holds the tail in memory, so adopt the checkpoint
        // directly. Re-reading the tail from the object store would download every unindexed
        // document again on every publication, with the state locked against writes.
        let retired = current.fast_forward_retiring(&manifest, generation, state.seq);
        if retired.is_none() {
            let truncated = self.catch_up_prefix(&wal, &mut current).await?;
            handle
                .backlog
                .store(truncated, std::sync::atomic::Ordering::Release);
        }
        drop(current);
        drop(retired);
        self.retire_capped_view(&wal, &handle.state.load());
        crate::ann::stage(t0, "idx done");
        Ok(true)
    }
    /// Reclaim retired files, checkpointed WAL payloads, and abandoned uploads after retention.
    /// Permanent WAL slot records continue to fence every stale writer.
    pub async fn collect_garbage(&self, ns: &str) -> Result<usize, ApiError> {
        self.0
            .store
            .check_bucket_format()
            .await
            .map_err(storage_error)?;
        let wal = Wal::new(self.0.store.clone(), ns).map_err(log_error)?;
        let grace = chrono::Duration::from_std(self.0.config.retention)
            .unwrap_or(chrono::Duration::hours(1));
        let cutoff = Utc::now() - grace;
        // This also runs before the first checkpoint, including after a process crashed while
        // uploading its first groups. Slot fences make it independent of the manifest epoch.
        let orphans = wal
            .collect_orphan_payloads(cutoff)
            .await
            .map_err(log_error)?;
        let Some((sequence, mut manifest)) = wal.latest_manifest().await.map_err(log_error)? else {
            return Ok(orphans);
        };
        // Start from the resident state when this node has one: a fresh replay would download
        // every unindexed WAL payload again on each collection.
        let mut checkpoint = match self.0.namespaces.lock().await.get(ns).cloned() {
            Some(handle) => handle.state.lock().await.clone(),
            None => NamespaceState::default(),
        };
        catch_up(&wal, &mut checkpoint, &self.0.store).await?;
        if checkpoint.manifest_seq != sequence {
            return Ok(orphans);
        }
        let deleting = !checkpoint.exists && !manifest.deleted;
        if deleting {
            for seg in manifest.segments.clone() {
                for file in seg.files.values().chain(std::iter::once(&seg.live)) {
                    retire(&mut manifest, file.key.clone());
                }
            }
            manifest.segments.clear();
            manifest.stats = NamespaceStats::default();
            if let Some(file) = manifest.text_stats.take() {
                retire(&mut manifest, file.key);
            }
            for file in std::mem::take(&mut manifest.ann_dirs).into_values() {
                retire(&mut manifest, file.key);
            }
            for set in std::mem::take(&mut manifest.ann_tiers)
                .into_values()
                .flatten()
            {
                retire_slabs(&mut manifest, &set);
            }
            crate::lineage::prune(&mut manifest);
            manifest.deleted = true;
            manifest.indexed_through = checkpoint.seq;
        }
        let mut protected = std::collections::BTreeSet::new();
        protected.extend(manifest.text_stats.iter().map(|f| f.key.clone()));
        protected.extend(manifest.ann_dirs.values().map(|f| f.key.clone()));
        protected.extend(
            manifest
                .ann_dirs
                .keys()
                .map(|k| crate::ann_dir::hint_key(ns, k.trim_start_matches("ann:"))),
        );
        for (attr, set) in manifest
            .ann_tiers
            .iter()
            .flat_map(|(attr, tiers)| tiers.iter().map(move |set| (attr, set)))
        {
            protected.extend(crate::auto_recluster::tier_keys(set));
            protected.insert(crate::ann_dir::hint_key(ns, &format!("ann3:{attr}")));
            protected.insert(crate::ann_dir::hint_key(
                ns,
                &crate::ann_dir::paged_hint_name(attr),
            ));
        }
        protected.extend(crate::lineage::keys(&manifest).cloned());
        // Objects of recluster builds still running (their records are fresh).
        let building = crate::auto_recluster::building_prefixes(&self.0.store, ns).await?;
        for seg in &manifest.segments {
            protected.extend(
                seg.files
                    .values()
                    .chain(std::iter::once(&seg.live))
                    .map(|f| f.key.clone()),
            );
        }
        for retired in &manifest.retired {
            if retired.retired_at > cutoff {
                protected.insert(retired.key.clone());
            }
        }
        let slot = self
            .0
            .store
            .get(&format!("ns/{ns}/manifest/{sequence:020}.json"))
            .await
            .map_err(storage_error)?;
        if let Some(key) = bf_wal::slot_payload_key(&slot) {
            protected.insert(key);
        }
        // Take the candidate inventory BEFORE claiming a newer epoch. This fences
        // paused builders of these files, without sweeping a newer builder's files.
        let mut candidates = std::collections::BTreeSet::new();
        for prefix in [
            format!("ns/{ns}/segments/"),
            format!("ns/{ns}/slabs/"),
            format!("ns/{ns}/manifest-data/"),
            format!("ns/{ns}/indexer/"),
        ] {
            for object in self.0.store.list(&prefix).await.map_err(storage_error)? {
                if object.last_modified <= cutoff
                    && !protected.contains(&object.key)
                    && !building.iter().any(|p| object.key.starts_with(p.as_str()))
                {
                    candidates.insert(object.key);
                }
            }
        }
        let through = manifest
            .checkpoints
            .iter()
            .filter(|(_, at)| *at <= cutoff)
            .map(|(seq, _)| *seq)
            .max()
            .unwrap_or(0);
        if candidates.is_empty() && through == 0 && !deleting {
            return Ok(orphans);
        }
        let epoch = manifest.indexer_epoch;
        manifest.indexer_epoch += 1;
        let claim = match wal.publish_fenced(sequence, epoch, &manifest).await {
            Ok(s) => s,
            Err(bf_wal::Error::Fenced) => return Ok(orphans),
            Err(e) => return Err(log_error(e)),
        };
        // Reread durable pins AFTER the epoch claim. A new copier either pinned
        // before this read, or observes the new epoch and retries its snapshot.
        let shared = crate::branch::protected(&self.0.store).await?;
        let fresh_builds = crate::auto_recluster::building_prefixes(&self.0.store, ns).await?;
        candidates.retain(|key| {
            !shared.contains(key) && !fresh_builds.iter().any(|p| key.starts_with(p))
        });
        // The winner owns no reusable file names. Repeating deletes after a crash is safe.
        // Deletes are independent round trips; run them concurrently so reclaiming
        // thousands of retired objects does not stall indexing for minutes.
        let keys: Vec<&String> = candidates.iter().collect();
        for group in keys.chunks(32) {
            let mut deletes = Vec::with_capacity(group.len());
            for key in group {
                deletes.push(self.0.store.delete(key));
            }
            futures::future::try_join_all(deletes)
                .await
                .map_err(storage_error)?;
        }
        if through > 0 {
            wal.prune_payloads_from(manifest.pruned_through.min(through), through)
                .await
                .map_err(log_error)?;
        }
        let Some((latest, mut manifest)) = wal.latest_manifest().await.map_err(log_error)? else {
            return Ok(candidates.len() + orphans);
        };
        if latest != claim {
            return Ok(candidates.len() + orphans);
        }
        manifest
            .retired
            .retain(|file| !candidates.contains(&file.key));
        manifest.checkpoints.retain(|(seq, _)| *seq > through);
        manifest.pruned_through = manifest.pruned_through.max(through);
        match wal
            .publish_fenced(claim, manifest.indexer_epoch, &manifest)
            .await
        {
            Ok(_) | Err(bf_wal::Error::Fenced) => {}
            Err(e) => return Err(log_error(e)),
        }
        Ok(candidates.len() + orphans)
    }
}
/// A flush of a tail written at least this fast is a bulk load's (NQ loads at about 10,000 rows a
/// second; the continuous-write test writes 1,000).
const BULK_LOAD_ROWS_PER_SEC: f64 = 2_000.0;
/// Give arriving writes one normal flush-age window to establish their rate, then accumulate
/// only bulk loads. A steady stream below the bulk rate must not leave a minute of exact scans.
/// How long a namespace's unindexed tail has been waiting.
fn tail_age(state: &NamespaceState) -> Duration {
    Utc::now()
        .signed_duration_since(state.tail_since.unwrap_or(state.updated_at))
        .to_std()
        .unwrap_or_default()
}
/// Whether a tail is not yet worth a pass: small and young, or part of a bulk load that keeps
/// accumulating.
fn tail_waits(ns: &str, state: &NamespaceState, config: &EngineConfig, tail_age: Duration) -> bool {
    (state.shadowed.len() < config.index_rows
        && state.tail_bytes < config.index_bytes
        && tail_age < config.index_age)
        || bulk_wait(ns, state, config, tail_age)
}
fn bulk_wait(ns: &str, state: &NamespaceState, config: &EngineConfig, tail_age: Duration) -> bool {
    config.index_age >= Duration::from_secs(1)
        && (tail_age < config.index_age
            || state.docs.len() as f64 / tail_age.as_secs_f64().max(1.0)
                >= config.bulk_load_rows_per_sec)
        && state.shadowed.len() < config.bulk_flush_rows
        && tail_age < config.bulk_flush_age
        && state.tail_bytes
            < config.bulk_flush_bytes.min(
                crate::drain::tail_limit(config.max_unindexed_bytes, ns, state.tail_bytes) / 4 * 3,
            )
        && Utc::now()
            .signed_duration_since(state.updated_at)
            .to_std()
            .is_ok_and(|since| since < Duration::from_secs(1))
}
/// Whether a segment's indexes no longer match the namespace schema (a text or filter setting
/// changed, or an index format moved on), so a pass rebuilds its segments.
fn needs_rebuild(state: &NamespaceState) -> bool {
    state.segments.iter().any(|seg| {
        state
            .schema
            .keys()
            .chain(seg.schema.keys())
            .any(|name| !segment::seg_text_matches(seg, &state.schema, name))
            || seg.schema.iter().any(|(name, old)| {
                state.schema.get(name).is_none_or(|new| {
                    old.filterable != new.filterable
                        || old.fuzzy != new.fuzzy
                        || old.regex != new.regex
                        || old.glob != new.glob
                })
            })
    })
}
fn needs_text_upgrade(state: &NamespaceState) -> bool {
    state.segments.iter().any(|seg| {
        crate::text_keys::needs(seg)
            || seg
                .files
                .iter()
                .any(|(key, file)| key.starts_with("fts:") && segment::text_needs_upgrade(file))
    })
}

/// The segments to merge next, if any. Segments in `protected` (a recluster build covering them is
/// running or waiting to be installed) are left alone. A merge never mixes coverage classes (the
/// tiers covering a segment's rows): a tier-covered segment merges only with segments covered by
/// the same tiers, and lineage records where its rows went (see `lineage.rs`).
pub(crate) fn tier(
    state: &NamespaceState,
    config: &EngineConfig,
    force: bool,
    protected: &std::collections::BTreeSet<String>,
    bulk: bool,
) -> Vec<String> {
    if !force
        && (bulk || state.shadowed.len() >= config.index_rows)
        && state.segments.len() < config.defer_compaction_segments
    {
        return vec![];
    }
    let classes = crate::lineage::classes(&state.segments, &state.ann_tiers, &state.lineage);
    let mut by_class: BTreeMap<Vec<&str>, Vec<&bf_wal::Segment>> = BTreeMap::new();
    for seg in state.segments.iter().filter(|s| !protected.contains(&s.id)) {
        let class = classes
            .get(&seg.id)
            .map(|c| c.iter().map(String::as_str).collect())
            .unwrap_or_default();
        by_class.entry(class).or_default().push(seg);
    }
    by_class
        .into_values()
        .map(|candidates| pick(&candidates, config))
        .find(|ids| !ids.is_empty())
        .unwrap_or_default()
}

/// The merge [`tier`] picks among `candidates` (all of one coverage class).
fn pick(candidates: &[&bf_wal::Segment], config: &EngineConfig) -> Vec<String> {
    let count = config.compaction_segments.max(2);
    let mut tiers: BTreeMap<u32, (Vec<String>, u64, u64)> = BTreeMap::new();
    for seg in candidates.iter().copied() {
        let bucket = seg.row_count.max(1).ilog2();
        let group = tiers.entry(bucket).or_default();
        let bytes = seg.files.values().map(|file| file.size).sum::<u64>();
        if group.1.saturating_add(seg.row_count as u64) > config.max_segment_rows.max(1) as u64
            || group.2.saturating_add(bytes) > config.max_segment_bytes.max(1)
        {
            // The group cannot grow to `count` members without passing the caps: merge what it
            // holds (two or more) rather than leave a tier of half-full segments forever, so a
            // bulk load ends with a few evenly sized segments.
            if group.0.len() >= 2 {
                return group.0.clone();
            }
            continue;
        }
        group.0.push(seg.id.clone());
        group.1 += seg.row_count as u64;
        group.2 += bytes;
        if group.0.len() == count {
            return group.0.clone();
        }
    }
    // No tier is full. Merge the smallest sizeable segments (at least an eighth of the row cap,
    // so trickles of small writes do not rewrite big segments) that fit under the caps together,
    // whatever their tier: the odd-sized tail of a bulk load still ends up in a few large
    // segments. Segments past half the cap never qualify, so this stops by itself.
    let floor = (config.max_segment_rows.max(1) / 8) as u32;
    let mut by_size: Vec<_> = candidates
        .iter()
        .copied()
        .filter(|seg| seg.row_count >= floor)
        .collect();
    by_size.sort_by_key(|seg| (seg.row_count, seg.id.clone()));
    let (mut ids, mut rows, mut bytes) = (Vec::new(), 0u64, 0u64);
    for seg in by_size {
        let size = seg.files.values().map(|file| file.size).sum::<u64>();
        if rows.saturating_add(seg.row_count as u64) > config.max_segment_rows.max(1) as u64
            || bytes.saturating_add(size) > config.max_segment_bytes.max(1)
            || ids.len() == count
        {
            break;
        }
        ids.push(seg.id.clone());
        rows += seg.row_count as u64;
        bytes += size;
    }
    if ids.len() >= 2 { ids } else { vec![] }
}

/// The length of compact JSON, counted without allocating it.
pub(crate) fn json_size(value: &impl serde::Serialize) -> Result<u64, ApiError> {
    struct Count(u64);
    impl std::io::Write for Count {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 += buf.len() as u64;
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    serde_json::to_writer(&mut count, value).map_err(segment::index_error)?;
    Ok(count.0)
}

// A segment build owns only one bounded document batch at a time. The WAL overlay
// is separately bounded by ingest backpressure. One oversized document stays atomic.
#[allow(clippy::too_many_arguments)]
async fn build_segments<D: std::borrow::Borrow<bf_types::Document> + Clone + Sync>(
    store: &bf_storage::Storage,
    ns: &str,
    schema: &bf_types::Schema,
    metric: bf_types::DistanceMetric,
    docs: &BTreeMap<bf_types::Id, D>,
    mut vectors: BTreeMap<String, segment::PackedColumn>,
    start: u64,
    end: u64,
    delegated: &std::collections::BTreeSet<String>,
    config: &EngineConfig,
    counts: Option<&std::sync::Arc<segment::TextCounts>>,
) -> Result<Vec<bf_wal::Segment>, ApiError> {
    let bs0 = std::time::Instant::now();
    // Each document's JSON size (counted, not built) decides where a segment ends. Sizes are
    // counted a chunk of documents at a time (a chunk fans out across the pool), and a segment's
    // build starts the moment its last row is sized: sizing the rest of the flush overlaps with
    // the builds instead of delaying all of them. The chunk is a sixteenth of a segment, so the
    // first build starts after about a sixteenth of the sizing and the builds are polled often.
    let chunk = (config.max_segment_rows / 16).max(1024);
    let mut remaining = docs.iter();
    let mut batch = BTreeMap::new();
    let mut bytes = 0u64;
    let mut base = 0u32;
    let mut sized_all = false;
    let started = std::time::Instant::now();
    let feed = || -> Result<Option<Vec<_>>, ApiError> {
        if sized_all {
            return Ok(None);
        }
        let part: Vec<_> = remaining.by_ref().take(chunk).collect();
        let sizes = segment::parallel(|| {
            use rayon::prelude::*;
            part.par_iter()
                .map(|(_, doc)| {
                    let doc: &bf_types::Document = (*doc).borrow();
                    json_size(doc)
                })
                .collect::<Result<Vec<u64>, ApiError>>()
        })?;
        let mut cut = Vec::new();
        let finished = part.len() < chunk;
        for ((id, doc), size) in part.into_iter().zip(sizes) {
            if !batch.is_empty()
                && (batch.len() >= config.max_segment_rows.max(1)
                    || bytes.saturating_add(size) > config.max_segment_bytes.max(1))
            {
                cut.push(std::mem::take(&mut batch));
                bytes = 0;
            }
            batch.insert(id.clone(), doc.clone());
            bytes = bytes.saturating_add(size);
        }
        if finished {
            sized_all = true;
            if !batch.is_empty() {
                cut.push(std::mem::take(&mut batch));
            }
        }
        // Hand each segment its share of the packed vectors (they cover `docs` in order).
        let builds = cut
            .into_iter()
            .map(|batch| {
                let rows = batch.len() as u32;
                let mut mine = BTreeMap::new();
                for (name, column) in &mut vectors {
                    let width = column.dims * column.dtype.width();
                    let n = column.rows.partition_point(|r| *r < base + rows);
                    let rest_rows = column.rows.split_off(n);
                    let rest_data = column.data.split_off(n * width);
                    let rows_here = std::mem::replace(&mut column.rows, rest_rows)
                        .into_iter()
                        .map(|r| r - base)
                        .collect();
                    let data_here = std::mem::replace(&mut column.data, rest_data);
                    mine.insert(
                        name.clone(),
                        segment::PackedColumn {
                            dims: column.dims,
                            dtype: column.dtype,
                            rows: rows_here,
                            data: data_here,
                        },
                    );
                }
                base += rows;
                async move {
                    segment::build_with_delegation(
                        store, ns, schema, metric, &batch, mine, start, end, delegated, counts,
                    )
                    .await
                }
            })
            .collect();
        Ok(Some(builds))
    };
    let out: Vec<bf_wal::Segment> = run_windowed(feed, config.build_concurrency).await?;
    crate::ann::stage(bs0, "bs done");
    let rows: u32 = out.iter().map(|s| s.row_count).sum();
    metrics::counter!("blowfish_segment_build_millis_total")
        .increment((started.elapsed().as_secs_f64() * 1000.0) as u64);
    metrics::counter!("blowfish_segment_build_rows_total").increment(rows as u64);
    Ok(out)
}

/// Run builds with at most `window` in flight, keeping the order of results. `feed` produces the
/// next builds (a short, blocking step, such as sizing a chunk of documents) and returns `None`
/// when there are no more. Between feeds, finished builds are collected so the in-flight ones keep
/// making progress. As one finishes the next starts, even while an earlier, slower build is
/// still running: the set is unordered (`buffered` would count finished results waiting on an
/// earlier one against the window), and results are sorted by index afterwards. Results are
/// small, and at most `window` builds hold memory. A failure is reported as soon as it happens,
/// and dropping the rest cancels the builds still in flight.
async fn run_windowed<T, E, F: std::future::Future<Output = Result<T, E>>>(
    mut feed: impl FnMut() -> Result<Option<Vec<F>>, E>,
    window: usize,
) -> Result<Vec<T>, E> {
    use futures::{FutureExt, StreamExt, stream::FuturesUnordered};
    let window = window.max(1);
    let mut queue = std::collections::VecDeque::new();
    let mut running = FuturesUnordered::new();
    let mut out: Vec<(usize, T)> = Vec::new();
    let (mut next, mut fed) = (0usize, false);
    loop {
        if !fed {
            match feed()? {
                Some(builds) => {
                    for f in builds {
                        queue.push_back((next, f));
                        next += 1;
                    }
                }
                None => fed = true,
            }
        }
        while running.len() < window {
            let Some((i, f)) = queue.pop_front() else {
                break;
            };
            running.push(async move { f.await.map(|v| (i, v)) });
        }
        if fed {
            if running.is_empty() {
                break;
            }
            out.push(running.next().await.expect("a build is running")?);
        } else {
            while let Some(Some(done)) = running.next().now_or_never() {
                out.push(done?);
            }
        }
    }
    out.sort_by_key(|(i, _)| *i);
    Ok(out.into_iter().map(|(_, v)| v).collect())
}

#[cfg(test)]
mod tests {
    /// The window never holds more than `window` builds in flight, keeps the order of results,
    /// and starts the next build as soon as one finishes: build 0 is held until builds 1 to 6
    /// are done, so a build beyond the window must start while build 0 still runs (both a
    /// barrier and `buffered` would deadlock or fail this).
    #[tokio::test]
    async fn windowed_builds_stay_within_the_window_and_in_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let finished_others = AtomicUsize::new(0);
        let (active, peak, others) = (&active, &peak, &finished_others);
        let (release, gate) = tokio::sync::oneshot::channel::<()>();
        let mut gate = Some(gate);
        let mut builds = Vec::new();
        for i in 0..12usize {
            let gate = if i == 0 { gate.take() } else { None };
            builds.push(async move {
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                if let Some(g) = gate {
                    // Build 0 waits until builds 1..=6 finished (window is 3, so 3..=6 are
                    // beyond it); the timeout turns a stuck window into a failure.
                    tokio::time::timeout(std::time::Duration::from_secs(5), g)
                        .await
                        .expect("build 0 was never released: the window did not slide")
                        .unwrap();
                } else {
                    tokio::time::sleep(std::time::Duration::from_millis(1 + (i as u64 % 3))).await;
                }
                active.fetch_sub(1, Ordering::SeqCst);
                Ok::<usize, ()>(i)
            });
        }
        // The releaser is itself a future driven alongside: it waits for builds 1..=6.
        let releaser = async {
            while others.load(Ordering::SeqCst) < 6 {
                tokio::task::yield_now().await;
            }
            let _ = release.send(());
        };
        let counted: Vec<_> = builds
            .into_iter()
            .enumerate()
            .map(|(i, b)| async move {
                let r = b.await;
                if i > 0 {
                    others.fetch_add(1, Ordering::SeqCst);
                }
                r
            })
            .collect();
        let mut once = Some(counted);
        let (out, ()) = tokio::join!(run_windowed(|| Ok(once.take()), 3), releaser);
        assert_eq!(out.unwrap(), (0..12).collect::<Vec<_>>());
        assert!(peak.load(Ordering::SeqCst) <= 3, "peak {:?}", peak);
        assert_eq!(peak.load(Ordering::SeqCst), 3);
        let mut once = Some(vec![async { Err::<u8, _>("x") }]);
        assert!(run_windowed(|| Ok(once.take()), 0).await.is_err());
    }

    /// Builds start while the feed is still producing: build 0 finishes only after the feed has
    /// been called five more times, so a driver that fed everything before starting would hang.
    /// Results keep their order.
    #[tokio::test]
    async fn builds_start_while_the_feed_is_still_sizing() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let feeds = AtomicUsize::new(0);
        let feeds = &feeds;
        let mut next = 0usize;
        let out = run_windowed(
            || {
                let calls = feeds.fetch_add(1, Ordering::SeqCst);
                // Each call is a blocking step, as sizing a chunk is.
                std::thread::sleep(std::time::Duration::from_millis(2));
                if calls >= 8 {
                    return Ok::<_, ()>(None);
                }
                let i = next;
                next += 1;
                Ok(Some(vec![async move {
                    if i == 0 {
                        let start = std::time::Instant::now();
                        while feeds.load(Ordering::SeqCst) < 6 {
                            assert!(start.elapsed().as_secs() < 5, "the feed never advanced");
                            tokio::task::yield_now().await;
                        }
                    }
                    Ok::<usize, ()>(i)
                }]))
            },
            2,
        )
        .await;
        assert_eq!(out.unwrap(), (0..8).collect::<Vec<_>>());
    }

    use super::*;

    fn names(n: usize) -> Vec<String> {
        let mut v: Vec<String> = (0..n).map(|i| format!("tenant-{i}")).collect();
        v.sort();
        v
    }

    #[test]
    fn busy_namespaces_beyond_the_free_slots_are_all_visited_in_rotation() {
        let busy = names(200);
        let others = vec![("gc-1".to_string(), Visit::Collect)];
        let mut cursor = String::new();
        let mut seen = std::collections::BTreeSet::new();
        // 64 slots, one kept for the others: 200 names take four ticks, not forever.
        for _ in 0..4 {
            let mut order = busy.clone();
            rotate_after(&mut order, &cursor);
            let chosen = pick_visits(&order, &others, 64);
            assert!(chosen.iter().any(|(_, v)| matches!(v, Visit::Collect)));
            for (n, v) in chosen {
                if matches!(v, Visit::Index) {
                    cursor = n.clone();
                    seen.insert(n);
                }
            }
        }
        assert_eq!(seen.len(), 200);
    }

    #[test]
    fn polls_and_collections_keep_a_share_of_the_slots_and_free_slots_all_go_to_work() {
        let busy = names(100);
        let others: Vec<_> = names(30).into_iter().map(|n| (n, Visit::Poll)).collect();
        let chosen = pick_visits(&busy, &others, 64);
        assert_eq!(chosen.len(), 64);
        assert_eq!(
            chosen
                .iter()
                .filter(|(_, v)| matches!(v, Visit::Poll))
                .count(),
            8
        );
        // With few namespaces busy, the rest of the slots go to the others.
        let chosen = pick_visits(&busy[..10], &others, 64);
        assert_eq!(chosen.len(), 40);
        assert_eq!(pick_visits(&[], &[], 0).len(), 0);
    }

    #[test]
    fn the_rotation_resumes_after_the_cursor_and_wraps() {
        let mut v = names(5);
        let sorted = v.clone();
        rotate_after(&mut v, &sorted[1]);
        assert_eq!(v[0], sorted[2]);
        assert_eq!(v[4], sorted[1]);
        let mut v = sorted.clone();
        rotate_after(&mut v, "");
        assert_eq!(v, sorted);
        rotate_after(&mut v, "zzz");
        assert_eq!(v, sorted);
    }

    #[test]
    fn passes_never_hold_more_than_one_bound_between_them() {
        let config = EngineConfig {
            max_unindexed_bytes: 100 << 20,
            ..Default::default()
        };
        let budget = PassBudget::new(&config);
        // Two namespaces near the bound cannot build at once (half the budget each used to let
        // them, holding twice the bound).
        let big = 60 << 20;
        assert!(budget.units(big) as u64 + budget.units(big) as u64 > budget.total);
        // A tail past the whole budget still runs, alone.
        assert_eq!(budget.units(u64::MAX / 2) as u64, budget.total);
        // Small ones share it.
        assert!(budget.units(1 << 20) as u64 * 40 <= budget.total);
        // Each engine has its own budget.
        let other = PassBudget::new(&EngineConfig {
            max_unindexed_bytes: 10 << 20,
            ..Default::default()
        });
        assert_eq!((budget.total, other.total), (100, 10));
    }

    #[test]
    fn discovery_runs_every_minute_whatever_the_retention() {
        assert_eq!(
            discovery_period(Duration::from_secs(3600)),
            Duration::from_secs(60)
        );
        assert_eq!(
            discovery_period(Duration::from_secs(40)),
            Duration::from_secs(20)
        );
        assert_eq!(discovery_period(Duration::ZERO), Duration::from_secs(1));
        // Garbage collection keeps its half-retention round.
        assert_eq!(
            gc_round(Duration::from_secs(3600)),
            Duration::from_secs(1800)
        );
    }

    #[test]
    fn a_state_not_yet_read_after_a_restart_is_not_built_from_empty() {
        let mut state = NamespaceState::default();
        assert!(!built_from_empty(&state), "unloaded: seq is 0");
        state.seq = 3;
        assert!(
            built_from_empty(&state),
            "read, and no segments: this process builds them all"
        );
    }

    #[tokio::test]
    async fn an_inflight_name_is_released_when_its_task_panics() {
        let sweep = std::sync::Arc::new(Sweep {
            inflight: Default::default(),
            upgraded: Default::default(),
            upgrading: Default::default(),
            adopted: Default::default(),
            looked: Default::default(),
            primed: Default::default(),
            gc_owed: Default::default(),
        });
        sweep.inflight.lock().unwrap().insert("a".into());
        let guard = Inflight {
            sweep: sweep.clone(),
            ns: "a".into(),
        };
        let task = tokio::spawn(async move {
            let _guard = guard;
            panic!("a pass panicked");
        });
        assert!(task.await.unwrap_err().is_panic());
        assert!(sweep.inflight.lock().unwrap().is_empty());
    }

    async fn memory_engine(config: EngineConfig) -> Engine {
        let store = bf_storage::Storage::from_backend(
            std::sync::Arc::new(object_store::memory::InMemory::new()),
            object_store::path::Path::default(),
            false,
            false,
        )
        .await
        .unwrap();
        Engine::with_config(store, config)
    }

    #[tokio::test]
    async fn a_tail_that_is_not_due_is_not_local_work_until_it_is() {
        let engine = memory_engine(EngineConfig {
            indexing: false,
            index_bytes: 20_000,
            bulk_flush_bytes: 20_000,
            index_age: Duration::from_secs(3600),
            ..Default::default()
        })
        .await;
        let write = |n: usize| {
            serde_json::from_value(serde_json::json!({
                "upsert_rows": (0..n).map(|i| serde_json::json!({"id": i, "x": 1})).collect::<Vec<_>>(),
            }))
            .unwrap()
        };
        engine.write("t", write(2)).await.unwrap();
        let handle = engine.handle("t").await.unwrap();
        assert!(handle.state.load().seq > 0);
        assert!(
            !engine.has_local_work("t", &handle),
            "two rows, an hour young: a visit would find nothing"
        );
        engine.write("t", write(2000)).await.unwrap();
        assert!(engine.has_local_work("t", &handle), "past index_bytes");
    }

    #[tokio::test]
    async fn priming_is_marked_so_it_skips_heat_and_recall_sampling() {
        assert!(!crate::read_cache::is_priming());
        assert!(crate::read_cache::priming(async { crate::read_cache::is_priming() }).await);
    }

    #[test]
    fn steady_writes_flush_at_normal_age_but_bulk_loads_keep_accumulating() {
        let config = EngineConfig {
            bulk_flush_rows: 100_000,
            bulk_flush_bytes: 1_000_000_000,
            ..Default::default()
        };
        for rate in [100, 300, 1000, 3000] {
            let mut state = NamespaceState {
                updated_at: Utc::now(),
                ..Default::default()
            };
            for id in 0..rate * 6 {
                state
                    .docs
                    .insert(bf_types::Id::Uint(id), std::sync::Arc::default());
                state.shadowed.insert(bf_types::Id::Uint(id));
            }
            assert_eq!(
                bulk_wait("t", &state, &config, Duration::from_secs(6)),
                rate >= 2000,
                "rate={rate}"
            );
            assert!(bulk_wait("t", &state, &config, Duration::from_secs(1)));
            assert!(!bulk_wait("t", &state, &config, config.bulk_flush_age));
            state.updated_at = Utc::now() - chrono::Duration::seconds(2);
            assert!(!bulk_wait("t", &state, &config, Duration::from_secs(6)));
            state.updated_at = Utc::now();
            state.tail_bytes = config.bulk_flush_bytes;
            assert!(!bulk_wait("t", &state, &config, Duration::from_secs(6)));
        }
    }

    fn state_with(rows: &[u32]) -> NamespaceState {
        let mut state = NamespaceState::default();
        for (i, row_count) in rows.iter().enumerate() {
            state.segments.push(
                serde_json::from_value(serde_json::json!({
                    "id": format!("s{i}"), "wal_start": 0, "wal_end": 0, "row_count": row_count,
                    "files": {}, "live": {"key": "k", "size": 0, "metadata_len": 0},
                    "live_generation": 0
                }))
                .unwrap(),
            );
        }
        state
    }

    #[test]
    fn compaction_waits_through_advertised_retries_but_honors_force_and_segment_cap() {
        let config = EngineConfig {
            max_segment_rows: 200_000,
            defer_compaction_segments: 8,
            ..Default::default()
        };
        let mut state = state_with(&[1000; 4]);
        let now = Utc::now();
        let clock = std::time::Instant::now();
        state.updated_at = now - chrono::Duration::seconds(30);
        state.bulk_load_at = Some(state.updated_at);
        state.seq = 9;
        state.indexed_through = 9;
        let pressure = crate::auto_recluster::LoadBackpressure::default();
        pressure.record(state.created_at, 20_001);
        let active = |state: &NamespaceState, seconds| {
            crate::auto_recluster::loading_with_backpressure(
                state,
                now + chrono::Duration::seconds(seconds),
                clock + Duration::from_secs(seconds as u64),
                &pressure,
                u64::MAX,
            )
        };
        // Indexing has caught up, but clients obeying Retry-After have not resumed yet.
        assert!(active(&state, 10));
        assert!(
            tier(
                &state,
                &config,
                false,
                &Default::default(),
                active(&state, 10)
            )
            .is_empty()
        );
        assert_eq!(
            tier(&state, &config, true, &Default::default(), true).len(),
            4
        );
        assert!(!active(&state, 24));
        assert_eq!(
            tier(
                &state,
                &config,
                false,
                &Default::default(),
                active(&state, 24)
            )
            .len(),
            4
        );
        // The existing cap prevents a long load from growing the segment list without bound.
        let capped = state_with(&[1000; 8]);
        let protected = (0..4).map(|i| format!("s{i}")).collect();
        assert_eq!(
            tier(&capped, &config, false, &protected, true),
            vec!["s4", "s5", "s6", "s7"]
        );
    }

    #[test]
    fn compaction_merges_pairs_that_cannot_grow_to_a_full_group() {
        // The default cap is sized from host memory; pin it so the test doesn't depend on the machine.
        let config = EngineConfig {
            max_segment_rows: 200_000,
            ..EngineConfig::default()
        };
        // Four segments of 100K rows would pass the 200K row cap as a group of four, so the
        // first two merge instead of staying as four half-full segments forever.
        let state = state_with(&[100_000, 100_000, 100_000, 100_000]);
        assert_eq!(
            tier(&state, &config, false, &Default::default(), false),
            vec!["s0", "s1"]
        );
        // A lone segment, or segments already at the cap, stay as they are.
        assert!(
            tier(
                &state_with(&[100_000]),
                &config,
                false,
                &Default::default(),
                false
            )
            .is_empty()
        );
        assert!(
            tier(
                &state_with(&[190_000, 190_000]),
                &config,
                false,
                &Default::default(),
                false,
            )
            .is_empty()
        );
        // Small segments still merge four at a time.
        let small = state_with(&[1000, 1100, 1200, 1300, 1400]);
        assert_eq!(
            tier(&small, &config, false, &Default::default(), false).len(),
            4
        );
        // Odd sizes in different tiers merge while their total fits under the cap.
        let odd = state_with(&[70_000, 90_000, 150_000]);
        assert_eq!(
            tier(&odd, &config, false, &Default::default(), false),
            vec!["s0", "s1"]
        );
        // Small ones are left to their own tiers.
        assert!(
            tier(
                &state_with(&[300, 50_000]),
                &config,
                false,
                &Default::default(),
                false,
            )
            .is_empty()
        );
        assert!(
            tier(
                &state_with(&[110_000, 150_000]),
                &config,
                false,
                &Default::default(),
                false,
            )
            .is_empty()
        );
    }

    /// The indexer's futures live on a worker's finite stack (and in debug builds, recluster
    /// tests run several levels deep): the catch-up replay is boxed so its large state machine
    /// does not swell them. Round RM1 unboxed it and overflowed the default test stack.
    #[tokio::test]
    async fn the_indexer_futures_stay_small() {
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let engine = Engine::with_config(store.clone(), EngineConfig::default());
        let inner = std::mem::size_of_val(&engine.index_namespace_inner("n", false));
        let outer = std::mem::size_of_val(&engine.index_namespace("n", false));
        eprintln!("index_namespace_inner {inner} bytes, index_namespace {outer} bytes");
        assert!(
            inner <= 32 * 1024,
            "index_namespace_inner future is {inner} bytes"
        );
        assert!(
            outer <= 32 * 1024,
            "index_namespace future is {outer} bytes"
        );
    }

    /// A backlog of unindexed WAL entries (a restart after an outage, or a lagging indexer) is
    /// indexed in prefixes of about `max_unindexed_bytes`, each its own publication, never decoded
    /// whole; and a crash between prefixes loses nothing.
    /// A cold replay (entries decoded and sized on the blocking pool, documents moved into the
    /// state) leaves the same state as the writer's own: the same sequence, tail size, entry
    /// sizes, and rows.
    #[tokio::test]
    async fn a_cold_replay_matches_the_writers_state() {
        use serde_json::json;
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            ..Default::default()
        };
        let writer = Engine::with_config(store.clone(), config.clone());
        let pad = "y".repeat(4000);
        for entry in 0..12u64 {
            let rows: Vec<_> = (0..10u64)
                .map(|i| json!({"id": (entry * 7 + i) % 90, "pad": format!("{pad}{entry}-{i}")}))
                .collect();
            let mut request = json!({"upsert_rows": rows});
            if entry == 0 {
                request["schema"] = json!({"pad": {"type": "string", "filterable": false}});
            }
            if entry == 5 {
                request["deletes"] = json!([1, 2, 3]);
            }
            writer
                .write("n", serde_json::from_value(request).unwrap())
                .await
                .unwrap();
        }
        let (seq, bytes, sizes, rows) = {
            let handle = writer.handle("n").await.unwrap();
            let state = handle.state.lock().await;
            let mut docs: Vec<_> = state
                .docs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            docs.sort_by(|a, b| format!("{:?}", a.0).cmp(&format!("{:?}", b.0)));
            (
                state.seq,
                state.tail_bytes,
                state.entries.iter().map(|e| e.bytes).collect::<Vec<_>>(),
                docs,
            )
        };
        assert_eq!(seq, 12);
        let reader = Engine::with_config(store.clone(), config);
        reader
            .query(
                "n",
                serde_json::from_value(json!({"limit": 1, "rank_by": ["id", "asc"]})).unwrap(),
            )
            .await
            .unwrap();
        let handle = reader.handle("n").await.unwrap();
        let state = handle.state.lock().await;
        assert_eq!(state.seq, seq);
        assert_eq!(state.tail_bytes, bytes);
        assert_eq!(
            state.entries.iter().map(|e| e.bytes).collect::<Vec<_>>(),
            sizes
        );
        let mut docs: Vec<_> = state
            .docs
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        docs.sort_by(|a, b| format!("{:?}", a.0).cmp(&format!("{:?}", b.0)));
        assert_eq!(docs, rows);
    }

    #[tokio::test]
    async fn a_wal_backlog_is_indexed_in_bounded_prefixes() {
        use serde_json::json;
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = |max_unindexed_bytes| EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            index_rows: 1,
            index_bytes: 1,
            bulk_flush_bytes: 1,
            lease_duration: Duration::from_millis(1),
            max_unindexed_bytes,
            ..Default::default()
        };
        let writer = Engine::with_config(store.clone(), config(u64::MAX / 4));
        let pad = "x".repeat(2000);
        for entry in 0..30u64 {
            let rows: Vec<_> = (0..20u64)
                .map(|i| json!({"id": entry * 20 + i, "pad": format!("{pad}{i}")}))
                .collect();
            writer
                .write(
                    "n",
                    serde_json::from_value(json!({
                        "schema": {"pad": {"type": "string", "filterable": false}},
                        "upsert_rows": rows
                    }))
                    .unwrap(),
                )
                .await
                .unwrap();
        }
        let entry_bytes = {
            let handle = writer.handle("n").await.unwrap();
            let state = handle.state.lock().await;
            assert_eq!(state.seq, 30);
            state.tail_bytes / 30
        };
        let cap = entry_bytes * 5;
        drop(writer);

        let restarted = Engine::with_config(store.clone(), config(cap));
        // The indexer takes the backlog a prefix at a time, then a crash between two prefixes
        // (a new engine on the same store) finds the earlier ones installed.
        let wal = Wal::new(store.clone(), "n").unwrap();
        let mut through = 0;
        let mut passes = 0;
        for _ in 0..2 {
            assert!(restarted.index_namespace_inner("n", false).await.unwrap());
            passes += 1;
            let now = wal
                .latest_manifest()
                .await
                .unwrap()
                .unwrap()
                .1
                .indexed_through;
            assert!(
                now > through && now - through <= cap / entry_bytes + 1,
                "{through} -> {now}"
            );
            through = now;
            let handle = restarted.handle("n").await.unwrap();
            assert!(handle.backlog.load(std::sync::atomic::Ordering::Acquire));
            assert!(handle.state.lock().await.tail_bytes <= cap);
        }
        // A strong read between prefixes sees every acknowledged row exactly once.
        let between = restarted
            .query(
                "n",
                serde_json::from_value(json!({"rank_by": ["id", "asc"], "limit": 1000})).unwrap(),
            )
            .await
            .unwrap()
            .result
            .rows
            .unwrap();
        assert_eq!(between.len(), 600);
        drop(restarted);
        let survivor = Engine::with_config(store.clone(), config(cap));
        tokio::time::sleep(Duration::from_millis(20)).await;
        while survivor.index_namespace_inner("n", false).await.unwrap() {
            passes += 1;
            let now = wal
                .latest_manifest()
                .await
                .unwrap()
                .unwrap()
                .1
                .indexed_through;
            assert!(now - through <= cap / entry_bytes + 1, "{through} -> {now}");
            through = now;
        }
        assert_eq!(through, 30);
        assert!(
            passes >= 6,
            "{passes} passes for 30 entries of {entry_bytes} bytes at cap {cap}"
        );
        let rows = survivor
            .query(
                "n",
                serde_json::from_value(json!({"rank_by": ["id", "asc"], "limit": 1000})).unwrap(),
            )
            .await
            .unwrap()
            .result
            .rows
            .unwrap();
        assert_eq!(rows.len(), 600);
    }
}
