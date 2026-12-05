//! A generation-scoped compiled tier, populated entirely by ordinary query reads.
use crate::read_cache;
use bf_vector::{CompiledTier, Directory, ResidentQueryScratch, ValidatedVector, VectorRecorder};
use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU32, AtomicUsize, Ordering},
    },
};

/// Counter and gauge handles for one tier's exact-vector cache, resolved once so the hot path
/// pays an atomic add, never a registry lookup.
struct Stats {
    hit: metrics::Counter,
    miss: metrics::Counter,
    inserted: metrics::Counter,
    evicted: metrics::Counter,
    decline_not_ready: metrics::Counter,
    decline_leaf: metrics::Counter,
    decline_exact_row: metrics::Counter,
    decline_gated: metrics::Counter,
    entries: metrics::Gauge,
    bytes: metrics::Gauge,
}
impl Stats {
    fn new(capacity: u64) -> Self {
        metrics::gauge!("blowfish_warm_exact_capacity_bytes").set(capacity as f64);
        Self {
            hit: metrics::counter!("blowfish_warm_exact_lookups_total", "result" => "hit"),
            miss: metrics::counter!("blowfish_warm_exact_lookups_total", "result" => "miss"),
            inserted: metrics::counter!("blowfish_warm_exact_inserted_total"),
            evicted: metrics::counter!("blowfish_warm_exact_evicted_total"),
            decline_not_ready: metrics::counter!("blowfish_warm_declined_total", "reason" => "not_ready"),
            decline_leaf: metrics::counter!("blowfish_warm_declined_total", "reason" => "leaf_missing"),
            decline_exact_row: metrics::counter!("blowfish_warm_declined_total", "reason" => "exact_row_missing"),
            decline_gated: metrics::counter!("blowfish_warm_declined_total", "reason" => "gated"),
            entries: metrics::gauge!("blowfish_warm_exact_entries"),
            bytes: metrics::gauge!("blowfish_warm_exact_bytes"),
        }
    }
}

/// A query is a bulk reader when it asks for at least this many times the results that the
/// tier's recent queries typically ask for.
const BULK_MEDIAN_MULTIPLE: usize = 4;
/// A query is also a bulk reader when its shortlist (about `k * SHORTLIST_FACTOR` exact rows)
/// would fill more than one part in this many of the exact-vector budget.
const BULK_SHARE_DENOMINATOR: u64 = 512;
/// Rows reranked per requested result, as a planning estimate for the share rule.
const SHORTLIST_FACTOR: u64 = 8;
/// A compiled attempt that finds a leaf or an exact row missing has already done the plan, the
/// scan, and the prune (most of a query) and then runs the ordinary path from the
/// start, so it costs about two plain queries; one that completes saves a fifth of one. The
/// break-even is three attempts in four completing, so attempts stop while this many of the
/// last [`GATE_WINDOW`] attempts declined.
const GATE_DECLINES: u32 = 8;
/// Attempts remembered by the decline gate (one bit each, in a `u32`).
const GATE_WINDOW: u32 = 32;
/// While the gate is closed, every this-many-th query still attempts, to notice recovery.
const GATE_PROBE_EVERY: u32 = 8;
/// This many attempts in a row that complete reopen the gate at once: the cache holds what the
/// queries reach, so the declines in the window are history.
const GATE_REOPEN_STREAK: u32 = 4;
/// Recent `k` values kept per tier for the running median.
const RECENT_K: usize = 64;

/// The exact-vector cache of a sparse tier: one byte budget, two classes of reader.
///
/// Ordinary queries record into `vectors` and may take any of the budget. Bulk queries (see
/// [`WarmTier::recorder`]) record into `bulk` only while the two together are under the budget,
/// so a pass of large queries fills free space and never evicts what ordinary queries keep
/// resident; when an ordinary insert needs room, it is taken from `bulk` first. The ordinary and
/// bulk caches share their allowance. A medium-depth workload can claim a separate wide allowance
/// when its shortlist is too large for ordinary admission and the view pool has room.
pub(crate) struct WarmTier {
    pub codes: CompiledTier,
    vectors: moka::sync::Cache<u32, ValidatedVector>,
    /// `None` when every row fits, where one cache serves both kinds of query.
    bulk: Option<Bulk>,
    stats: Arc<Stats>,
    ready: AtomicBool,
    gate: Gate,
    pub rows: usize,
    /// The tier's memory stays charged to the cache until the last query using it is done.
    _charge: read_cache::ViewReservation,
    #[cfg(test)]
    hits: std::sync::atomic::AtomicUsize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Admission {
    Ordinary,
    Wide,
    Bulk,
}
struct Bulk {
    cache: moka::sync::Cache<u32, ValidatedVector>,
    /// The wide working set evicts its own rows within its separately reserved allowance.
    wide: Option<moka::sync::Cache<u32, ValidatedVector>>,
    /// Weighted bytes resident in each cache, kept from inserts and the eviction listeners.
    ordinary_bytes: Arc<AtomicI64>,
    bulk_bytes: Arc<AtomicI64>,
    budget: i64,
    /// Average bytes of one cache entry, for the share rule.
    entry_bytes: u64,
    recent: [AtomicU32; RECENT_K],
    seq: AtomicUsize,
    /// One thread at a time frees bulk rows.
    trimming: AtomicBool,
}
pub(crate) struct Found {
    pub winners: Vec<(f32, usize, u32)>,
    pub scanned_rows: usize,
}
struct Seen(AtomicU8);
thread_local! {
    static SCRATCH: RefCell<ResidentQueryScratch> = RefCell::new(ResidentQueryScratch::default());
}
/// Only a bounded, unfiltered, already compiled ANN tier may spend CPU on an HTTP reactor.
/// The normal planner still proves masks, coverage, and exact-vector residency; a miss yields
/// its existing future to shared I/O, and unsupported plans retain the fixed worker pool.
pub(crate) fn inline_plan(
    cache: &read_cache::DecodedCache,
    state: &crate::NamespaceState,
    request: &bf_types::QueryRequest,
    config: &crate::EngineConfig,
    max_rows: usize,
) -> bool {
    let Some(bf_types::RankBy::Vector {
        attribute,
        exact: false,
        vector,
        ..
    }) = &request.rank_by
    else {
        return false;
    };
    if vector.len() > 1024
        || config.ann_nprobe > 64
        || config.ann_rerank_factor > 32
        || request.compute_attributes.is_some()
        || request.limit.is_some()
        || request.filters.is_some()
        || request.queries.is_some()
        || request.aggregate_by.is_some()
        || request.group_by.is_some()
        || request.rerank_by.is_some()
        || request.total().unwrap_or(10).saturating_add(request.offset) > max_rows
        || state.tail_bytes != 0
        || !state.docs.is_empty()
        || state
            .segments
            .iter()
            .any(|segment| segment.live_generation != 0)
    {
        return false;
    }
    let Some(tiers) = state.ann_tiers.get(attribute) else {
        return false;
    };
    tiers.len() == 1
        && cache
            .view::<WarmTier>(&tiers[0].dir.key)
            .is_some_and(|warm| {
                warm.ready.load(Ordering::Acquire)
                    && warm.rows as u64
                        == state
                            .segments
                            .iter()
                            .map(|segment| u64::from(segment.row_count))
                            .sum::<u64>()
            })
}

impl WarmTier {
    /// `for_tier` for a query's own run. A speculative run (see `snapshot::SearchSpec`) may use a
    /// tier that already exists, but is never a sighting: it leaves the admission count alone.
    pub fn for_query(
        attribute: &str,
        key: &str,
        directory: Arc<Directory>,
        speculative: bool,
    ) -> Option<Arc<Self>> {
        if speculative {
            read_cache::get_view::<Self>(key)
        } else {
            Self::for_tier(attribute, key, directory)
        }
    }
    /// A first query uses only the normal cold path. A second query can reserve a compiled
    /// view if its complete code working set and exact-vector cache fit the decoded budget.
    pub fn for_tier(attribute: &str, key: &str, directory: Arc<Directory>) -> Option<Arc<Self>> {
        if let Some(warm) = read_cache::get_view::<Self>(key) {
            return Some(warm);
        }
        // Eligibility can race eviction. Rebuilding metadata for a large tier belongs
        // to shared I/O; a reactor miss reaches the planner's existing yield instead.
        if crate::query_worker::is_reactor() {
            return None;
        }
        // `capacity` is what the cache can ever give a view; `room` is what it can give now,
        // beside the general entries in use. Only capacity makes a refusal final.
        let capacity = read_cache::view_capacity();
        if capacity == 0 {
            return None;
        }
        let seen = read_cache::get::<Seen>(key, 0)
            .or_else(|| read_cache::insert_once(key, 64, Seen(AtomicU8::new(0))))?;
        if seen.0.load(Ordering::Relaxed) == 2
            || seen
                .0
                .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            return None;
        }
        // Paged directories list a query-specific subset of leaves, so they retain their
        // normal reader. A compiled view always describes the complete immutable tier.
        let listed: usize = directory.entries().iter().map(|e| e.rows as usize).sum();
        let total: usize = directory.segment_totals().iter().map(|(n, _)| n).sum();
        let code_reservation = CompiledTier::reservation(&directory);
        // ValidatedVector::resident_bytes charges its payload, descriptor, and 128 bytes
        // per cache entry. Physical vector ranges conservatively cover every row payload.
        let all_vectors = directory.entries().iter().fold(0u64, |bytes, entry| {
            let range = entry.vectors_range();
            bytes
                .saturating_add(range.end - range.start)
                .saturating_add(
                    u64::from(entry.rows)
                        .saturating_mul((std::mem::size_of::<ValidatedVector>() + 128) as u64),
                )
        });
        // A code-sized sparse cache can thrash even on a fully memory-resident small
        // namespace. Retain every validated row when the entire tier fits the budget;
        // large tiers keep the bounded sparse policy and ordinary miss fallback. When even a
        // code-sized cache does not fit beside the codes (a small cgroup), the cache takes
        // what is left of the view budget instead of the whole tier being refused: the codes
        // alone are what make a query fast, and a miss only falls back to the ordinary reader.
        let code_bytes = CompiledTier::code_bytes(&directory);
        // Preserve one code-sized allowance for the narrow and bulk readers. A wide working
        // set gets two more when there is room beside the full general-cache share.
        let expanded = code_bytes.saturating_mul(3);
        let general = read_cache::context().map_or(0, |c| c.cache.general_budget());
        let spare = capacity
            .saturating_sub(general)
            .saturating_sub(code_reservation);
        let fit = |room: u64| {
            let remaining = room.saturating_sub(code_reservation);
            if all_vectors <= remaining {
                all_vectors.max(code_bytes).min(remaining)
            } else if expanded <= spare && expanded <= remaining {
                expanded
            } else {
                code_bytes.min(remaining)
            }
        };
        if listed != total || total <= 2048 || fit(capacity) == 0 {
            seen.0.store(2, Ordering::Relaxed);
            return None;
        }
        // Not now: hot general entries (a hybrid query's text readers) leave no room. Retried
        // on a later query, once they are no longer in use.
        let family = read_cache::view_family(attribute, key);
        let vector_budget = fit(read_cache::view_room(&family, key));
        let sparse = vector_budget < all_vectors;
        let reservation = code_reservation.saturating_add(vector_budget);
        if vector_budget == 0 {
            return None;
        }
        // The compiled view is expensive to build: build it only if the cache would keep it
        // (hot entries that do not leave room, such as a hybrid query's text readers, win). The
        // reservation charges the build as it runs, and allows one build per namespace attribute.
        let charge = read_cache::reserve_view(&family, key, reservation)?;
        let codes = match CompiledTier::new(directory) {
            Ok(codes) => codes,
            Err(_) => {
                seen.0.store(2, Ordering::Relaxed);
                return None;
            }
        };
        metrics::counter!("blowfish_warm_tier_builds_total").increment(1);
        let stats = Arc::new(Stats::new(vector_budget));
        let (ordinary_bytes, bulk_bytes) =
            (Arc::new(AtomicI64::new(0)), Arc::new(AtomicI64::new(0)));
        let cache = |capacity, resident: Option<Arc<AtomicI64>>| {
            let evicted = stats.evicted.clone();
            moka::sync::Cache::builder()
                .max_capacity(capacity)
                .weigher(|_: &u32, v: &ValidatedVector| weight(v))
                .eviction_listener(move |_, v: ValidatedVector, cause| {
                    if let Some(gone) = &resident {
                        gone.fetch_sub(i64::from(weight(&v)), Ordering::Relaxed);
                    }
                    if matches!(cause, moka::notification::RemovalCause::Size) {
                        evicted.increment(1);
                    }
                })
                .build()
        };
        let ordinary_budget = if sparse {
            vector_budget.min(code_bytes)
        } else {
            vector_budget
        };
        let wide_budget = vector_budget - ordinary_budget;
        let vectors = cache(ordinary_budget, Some(ordinary_bytes.clone()));
        let bulk = sparse.then(|| Bulk {
            cache: cache(ordinary_budget, Some(bulk_bytes.clone())),
            wide: (wide_budget > 0).then(|| cache(wide_budget, None)),
            ordinary_bytes,
            bulk_bytes,
            budget: ordinary_budget.min(i64::MAX as u64) as i64,
            entry_bytes: (all_vectors / total.max(1) as u64).max(1),
            recent: std::array::from_fn(|_| AtomicU32::new(0)),
            seq: AtomicUsize::new(0),
            trimming: AtomicBool::new(false),
        });
        read_cache::insert_view(
            &charge.clone(),
            key,
            Arc::new(Self {
                _charge: charge,
                codes,
                vectors,
                bulk,
                stats,
                ready: AtomicBool::new(false),
                gate: Gate::default(),
                rows: total,
                #[cfg(test)]
                hits: std::sync::atomic::AtomicUsize::new(0),
            }),
        )
    }

    /// The complete scoring pipeline runs on the query's compute worker. Scratch is released
    /// before hydration can yield; in-flight queries retain this generation's immutable Arc.
    pub fn search(
        &self,
        vector: &[f32],
        nprobe: usize,
        rerank_factor: usize,
        k: usize,
    ) -> bf_vector::Result<Option<Found>> {
        if !self.ready.load(Ordering::Acquire) {
            self.stats.decline_not_ready.increment(1);
            return Ok(None);
        }
        if !self.gate.attempt() {
            self.stats.decline_gated.increment(1);
            return Ok(None);
        }
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let (hit, miss) = (std::cell::Cell::new(0u64), std::cell::Cell::new(0u64));
            let found = self.codes.try_search(
                vector,
                nprobe,
                rerank_factor,
                k,
                |row| {
                    let found = self.get(row);
                    if found.is_some() {
                        hit.set(hit.get() + 1);
                    } else {
                        miss.set(miss.get() + 1);
                    }
                    found
                },
                &mut scratch,
            )?;
            let (hit, miss) = (hit.get(), miss.get());
            self.stats.hit.increment(hit);
            self.stats.miss.increment(miss);
            let bulk = self
                .bulk
                .iter()
                .flat_map(|b| std::iter::once(&b.cache).chain(b.wide.iter()));
            let (entries, bytes) = std::iter::once(&self.vectors)
                .chain(bulk)
                .fold((0, 0), |(n, b), c| {
                    (n + c.entry_count(), b + c.weighted_size())
                });
            self.stats.entries.set(entries as f64);
            self.stats.bytes.set(bytes as f64);
            self.gate.note(found.is_some());
            Ok(match found {
                Some(found) => {
                    #[cfg(test)]
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    Some(Found {
                        winners: found.hits.to_vec(),
                        scanned_rows: found.scanned_rows,
                    })
                }
                None => {
                    // The exact lookup is the only step that counts misses, and it ends the
                    // search at the first one.
                    if miss > 0 {
                        self.stats.decline_exact_row.increment(1);
                    } else {
                        self.stats.decline_leaf.increment(1);
                    }
                    None
                }
            })
        })
    }
}
/// Decides which queries try the compiled path (see [`GATE_DECLINES`]).
#[derive(Default)]
struct Gate {
    /// One bit per recent attempt, newest lowest: set when the attempt declined.
    declined: std::sync::atomic::AtomicU32,
    /// Queries seen while the gate was closed.
    closed: AtomicU32,
    /// Attempts in a row that completed.
    streak: AtomicU32,
}
impl Gate {
    /// Whether this query should try the compiled path: yes unless a quarter of the recent
    /// attempts declined (the cache is still filling, or the queries keep reaching rows it
    /// does not hold), with every [`GATE_PROBE_EVERY`]th query still trying.
    fn attempt(&self) -> bool {
        self.declined.load(Ordering::Relaxed).count_ones() < GATE_DECLINES
            || self
                .closed
                .fetch_add(1, Ordering::Relaxed)
                .is_multiple_of(GATE_PROBE_EVERY)
    }
    /// Records whether an attempt completed.
    fn note(&self, completed: bool) {
        if completed && self.streak.fetch_add(1, Ordering::Relaxed) + 1 >= GATE_REOPEN_STREAK {
            self.streak.store(0, Ordering::Relaxed);
            self.declined.store(0, Ordering::Relaxed);
            return;
        }
        if !completed {
            self.streak.store(0, Ordering::Relaxed);
        }
        let mut bits = self.declined.load(Ordering::Relaxed);
        while let Err(now) = self.declined.compare_exchange_weak(
            bits,
            bits << 1 | u32::from(!completed),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            bits = now;
        }
    }
}
const _: () = assert!(GATE_WINDOW == u32::BITS);
fn weight(v: &ValidatedVector) -> u32 {
    v.resident_bytes().min(u64::from(u32::MAX)) as u32
}
impl Bulk {
    /// Note `k` among recent queries. A typical request can populate its own wider working
    /// set when its shortlist fits that allowance. An unusually large request only fills
    /// free space in the bulk cache.
    fn classify(&self, k: usize) -> Admission {
        let slot = self.seq.fetch_add(1, Ordering::Relaxed) % RECENT_K;
        self.recent[slot].store(k.min(u32::MAX as usize) as u32, Ordering::Relaxed);
        let mut seen: Vec<u32> = self
            .recent
            .iter()
            .map(|k| k.load(Ordering::Relaxed))
            .filter(|&k| k > 0)
            .collect();
        let median = if seen.is_empty() {
            k
        } else {
            let mid = seen.len() / 2;
            *seen.select_nth_unstable(mid).1 as usize
        };
        let shortlist = (k as u64)
            .saturating_mul(SHORTLIST_FACTOR)
            .saturating_mul(self.entry_bytes);
        if k >= median.saturating_mul(BULK_MEDIAN_MULTIPLE).max(2) {
            Admission::Bulk
        } else if shortlist <= self.budget as u64 / BULK_SHARE_DENOMINATOR {
            Admission::Ordinary
        } else if self.wide.is_some()
            && shortlist <= self.budget as u64 * 2 / BULK_SHARE_DENOMINATOR
        {
            Admission::Wide
        } else {
            Admission::Bulk
        }
    }
    fn used(&self) -> i64 {
        self.ordinary_bytes.load(Ordering::Relaxed) + self.bulk_bytes.load(Ordering::Relaxed)
    }
    /// Frees bulk rows until the two caches fit the budget again, with a little slack so that
    /// the next ordinary inserts do not each pay for a pass.
    fn trim(&self) {
        if self.used() <= self.budget
            || self
                .trimming
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        // The listeners settle the counters when the cache next runs its maintenance, so
        // count what this pass frees locally and run that maintenance once at the end.
        let mut need = self.used() - (self.budget - self.budget / 64);
        for (row, v) in self.cache.iter() {
            if need <= 0 {
                break;
            }
            self.cache.invalidate(&*row);
            need -= i64::from(weight(&v));
        }
        self.cache.run_pending_tasks();
        self.trimming.store(false, Ordering::Release);
    }
}
impl WarmTier {
    fn get(&self, row: u32) -> Option<ValidatedVector> {
        self.vectors.get(&row).or_else(|| {
            let b = self.bulk.as_ref()?;
            b.cache.get(&row).or_else(|| b.wide.as_ref()?.get(&row))
        })
    }
    /// Choose the exact-row admission policy for a query that asked for `k` results.
    pub fn recorder(&self, k: usize) -> Recorder<'_> {
        Recorder {
            tier: self,
            admission: self
                .bulk
                .as_ref()
                .map_or(Admission::Ordinary, |b| b.classify(k)),
        }
    }
}
/// Records one query's validated exact rows into its tier. See [`WarmTier::recorder`].
pub(crate) struct Recorder<'a> {
    tier: &'a WarmTier,
    admission: Admission,
}
impl VectorRecorder for Recorder<'_> {
    fn record(&self, vector: ValidatedVector) {
        let tier = self.tier;
        match (self.admission, tier.bulk.as_ref()) {
            (Admission::Bulk, Some(b)) => {
                if b.used() + i64::from(weight(&vector)) <= b.budget {
                    b.bulk_bytes
                        .fetch_add(i64::from(weight(&vector)), Ordering::Relaxed);
                    tier.stats.inserted.increment(1);
                    b.cache.insert(vector.row(), vector);
                }
            }
            (Admission::Wide, Some(b)) => {
                let wide = b.wide.as_ref().expect("reserved wide cache");
                let row = vector.row();
                if !tier.vectors.contains_key(&row) && !b.cache.contains_key(&row) {
                    tier.stats.inserted.increment(1);
                    wide.insert(row, vector);
                }
            }
            (_, other) => {
                tier.stats.inserted.increment(1);
                if let Some(b) = other {
                    b.ordinary_bytes
                        .fetch_add(i64::from(weight(&vector)), Ordering::Relaxed);
                }
                tier.vectors.insert(vector.row(), vector);
                if let Some(b) = other {
                    b.trim();
                }
            }
        }
        tier.ready.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_gate_closes_while_a_quarter_of_attempts_decline_and_reopens_on_recovery() {
        let gate = Gate::default();
        // A fresh tier attempts until enough attempts have declined.
        for _ in 0..GATE_DECLINES {
            assert!(gate.attempt());
            gate.note(false);
        }
        // Closed: only every GATE_PROBE_EVERY-th query attempts.
        let tried = (0..64).filter(|_| gate.attempt()).count();
        assert_eq!(tried, 64 / GATE_PROBE_EVERY as usize);
        // A few probes in a row that complete reopen the gate at once.
        for _ in 0..GATE_REOPEN_STREAK {
            gate.note(true);
        }
        assert!((0..100).all(|_| gate.attempt()));
        // An interrupted streak does not.
        let gate = Gate::default();
        for _ in 0..GATE_DECLINES {
            gate.note(false);
        }
        for _ in 0..GATE_REOPEN_STREAK - 1 {
            gate.note(true);
        }
        gate.note(false);
        gate.note(true);
        assert!(!(0..8).all(|_| gate.attempt()));
        // A completing stream with one decline in four stays open at the break-even.
        let gate = Gate::default();
        for i in 0..400 {
            assert!(gate.attempt(), "attempt {i}");
            gate.note(i % 5 != 0);
        }
    }

    fn bulk_state(budget: i64, entry_bytes: u64) -> Bulk {
        let cache = || moka::sync::Cache::builder().build();
        Bulk {
            cache: cache(),
            wide: None,
            ordinary_bytes: Arc::new(AtomicI64::new(0)),
            bulk_bytes: Arc::new(AtomicI64::new(0)),
            budget,
            entry_bytes,
            recent: std::array::from_fn(|_| AtomicU32::new(0)),
            seq: AtomicUsize::new(0),
            trimming: AtomicBool::new(false),
        }
    }

    #[test]
    fn a_uniform_workload_at_any_k_is_never_bulk() {
        for k in [1, 10, 20, 40] {
            let state = bulk_state(400 << 20, 2200);
            assert!(
                (0..200).all(|_| state.classify(k) == Admission::Ordinary),
                "k = {k}"
            );
        }
    }

    #[test]
    fn a_pass_of_very_large_queries_is_bulk_by_share_alone() {
        // 100 results is a 800-row shortlist, 1.7 MB of a 400 MB budget.
        let state = bulk_state(400 << 20, 2200);
        assert!((0..50).all(|_| state.classify(100) == Admission::Bulk));
    }

    #[test]
    fn a_rare_large_query_in_an_ordinary_stream_is_bulk() {
        // A budget so large that the share rule never fires leaves the median rule alone.
        let state = bulk_state(i64::MAX, 1);
        let bulk: Vec<bool> = (0..100)
            .map(|i| state.classify(if i % 10 == 9 { 100 } else { 10 }) == Admission::Bulk)
            .collect();
        assert!(
            bulk.iter()
                .enumerate()
                .all(|(i, &b)| b == (i % 10 == 9 && i > 0))
        );
    }

    #[test]
    fn sustained_wide_queries_leave_narrow_and_bulk_admission_separate() {
        let mut state = bulk_state(400 << 20, 2200);
        state.wide = Some(moka::sync::Cache::builder().max_capacity(800 << 20).build());

        assert!((0..RECENT_K).all(|_| state.classify(10) == Admission::Ordinary));
        assert_eq!(state.classify(50), Admission::Bulk);
        for _ in 0..RECENT_K {
            state.classify(50);
        }
        assert_eq!(state.classify(50), Admission::Wide);
        assert_eq!(state.classify(10), Admission::Ordinary);
        assert_eq!(state.classify(100), Admission::Bulk);
    }

    use crate::{Engine, EngineConfig, ReclusterOptions};
    use bf_storage::{Storage, StorageConfig};
    use bf_types::{Document, QueryRequest, WriteRequest};
    use serde_json::{Value, json};

    fn vector(id: usize) -> Vec<f32> {
        (0..32)
            .map(|d| {
                if id.is_multiple_of(200) {
                    0.
                } else {
                    ((id * 7919 + d * 104729) as f64).sin() as f32
                }
            })
            .collect()
    }
    fn engine(store: &Storage, decoded_cache_bytes: u64) -> Engine {
        Engine::with_config(
            store.clone(),
            EngineConfig {
                indexing: false,
                recall_sample_rate: 0.,
                decoded_cache_bytes,
                ann_nprobe: 8,
                ..Default::default()
            },
        )
    }
    async fn query(engine: &Engine, body: Value) -> Vec<Document> {
        // Keep the combined residency and eviction fixture's debug future off the test stack.
        Box::pin(engine.query(
            "compiled",
            serde_json::from_value::<QueryRequest>(body).unwrap(),
        ))
        .await
        .unwrap()
        .result
        .rows
        .unwrap()
    }
    async fn current(engine: &Engine, key: &str) -> Option<Arc<WarmTier>> {
        read_cache::scope(
            read_cache::ReadContext::new(engine.0.read_cache.clone()),
            async { read_cache::get_view(key) },
        )
        .await
    }

    async fn reactor_miss_never_rebuilds(key: String, directory: Arc<Directory>) {
        let cache = Arc::new(read_cache::DecodedCache::new(64 << 20, 2));
        let context = read_cache::ReadContext::new(cache.clone());
        let shared = tokio::runtime::Handle::current();
        let (reactor_key, reactor_directory) = (key.clone(), directory.clone());
        tokio::task::spawn_blocking(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(crate::on_query_reactor(
                    shared,
                    read_cache::scope(context, async move {
                        // Model eviction of the large tier while its small admission marker stays.
                        read_cache::insert_once(&reactor_key, 64, Seen(AtomicU8::new(1))).unwrap();
                        assert!(
                            WarmTier::for_tier("vector", &reactor_key, reactor_directory).is_none()
                        );
                        assert!(read_cache::get_view::<WarmTier>(&reactor_key).is_none());
                    }),
                ));
        })
        .await
        .unwrap();
        read_cache::scope(read_cache::ReadContext::new(cache), async move {
            // The shared path can still rebuild that same admissible generation.
            assert!(WarmTier::for_tier("vector", &key, directory).is_some());
        })
        .await;
    }

    // Keep the build future on the heap so the driver has room for compaction and queries.
    fn fixture(
        cluster_rows: usize,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = (Storage, Engine)>>> {
        Box::pin(async move {
            let store = Storage::open(&StorageConfig {
                url: "memory://".into(),
                ..Default::default()
            })
            .await
            .unwrap();
            let writer = engine(&store, 64 << 20);
            for batch in 0..2 {
                let docs: Vec<_> = (batch * 3000..(batch + 1) * 3000)
                    .map(|id| {
                        json!({
                            "id":format!("row-{:05}", 6000-id), "vector":vector(id), "tag":id % 4,
                        })
                    })
                    .collect();
                writer.write("compiled", serde_json::from_value::<WriteRequest>(json!({
                "distance_metric":"cosine_distance", "schema":{"vector":{"type":"[32]f16"}}, "upsert_rows":docs,
            })).unwrap()).await.unwrap();
                writer.index_namespace("compiled", true).await.unwrap();
            }
            let scratch = tempfile::tempdir().unwrap();
            writer
                .recluster(
                    "compiled",
                    &ReclusterOptions {
                        attribute: "vector".into(),
                        cells: 1,
                        cluster_rows,
                        max_slab_rows: 10000,
                        scratch: scratch.path().to_owned(),
                    },
                )
                .await
                .unwrap();
            (store, writer)
        })
    }

    #[test]
    fn compiled_queries_preserve_snapshots_masks_projections_and_cache_eviction() {
        // The synthetic write, build, and compaction futures share one test driver. Keep
        // their stack separate from the runtime workers, which retain their normal stacks.
        std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(async {
                        for cluster_rows in [60, 640] {
                            compiled_case(cluster_rows).await;
                        }
                    });
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn compiled_case(cluster_rows: usize) {
        let (store, writer) = fixture(cluster_rows).await;
        let wal = bf_wal::Wal::new(store.clone(), "compiled").unwrap();
        let (_, manifest) = wal.latest_manifest().await.unwrap().unwrap();
        let key = &manifest.ann_tiers["vector"][0].dir.key;
        let normal = engine(&store, 0);
        let warm = engine(&store, 64 << 20);
        let request = |id| json!({"rank_by":["vector","ANN",vector(id)],"top_k":10,"include_attributes":["id","tag"]});
        let first = query(&warm, request(17)).await;
        assert_eq!(first, query(&normal, request(17)).await);
        assert!(
            current(&warm, key).await.is_none(),
            "a first cold query must not reserve a tier"
        );
        for id in [17, 2111, 5999, 0] {
            let want = query(&normal, request(id)).await;
            for _ in 0..4 {
                assert_eq!(query(&warm, request(id)).await, want);
            }
        }
        let compiled = current(&warm, key).await.expect("hot tier admitted");
        let state = warm.handle("compiled").await.unwrap().state.load();
        let mut eligible: QueryRequest = serde_json::from_value(request(17)).unwrap();
        assert!(inline_plan(
            &warm.0.read_cache,
            &state,
            &eligible,
            &warm.0.config,
            10
        ));
        eligible.top_k = Some(11);
        assert!(!inline_plan(
            &warm.0.read_cache,
            &state,
            &eligible,
            &warm.0.config,
            10
        ));
        eligible.top_k = Some(10);
        let mut expensive = warm.0.config.clone();
        expensive.ann_nprobe = 65;
        assert!(!inline_plan(
            &warm.0.read_cache,
            &state,
            &eligible,
            &expensive,
            10
        ));
        eligible.filters = Some(serde_json::from_value(json!(["tag", "Eq", 0])).unwrap());
        assert!(!inline_plan(
            &warm.0.read_cache,
            &state,
            &eligible,
            &warm.0.config,
            10
        ));
        assert!(
            compiled.hits.load(Ordering::Relaxed) > 0,
            "exercise the real compiled branch"
        );
        reactor_miss_never_rebuilds(
            key.clone(),
            crate::ann_dir::load(&store, &manifest.ann_tiers["vector"][0].dir, None)
                .await
                .unwrap(),
        )
        .await;
        // Large enough for the rejection marker in the general pool, far too small for the tier.
        let tiny = engine(&store, 256);
        // A speculative run is never a sighting: it creates no admission marker, so the first
        // real query is still the first sighting.
        let directory = crate::ann_dir::load(&store, &manifest.ann_tiers["vector"][0].dir, None)
            .await
            .unwrap();
        let spec_key = key.clone();
        read_cache::scope(
            read_cache::ReadContext::new(tiny.0.read_cache.clone()).speculative(),
            async move {
                for _ in 0..3 {
                    assert!(
                        WarmTier::for_query("vector", &spec_key, directory.clone(), true).is_none()
                    );
                }
                assert!(read_cache::get::<Seen>(&spec_key, 0).is_none());
            },
        )
        .await;
        for _ in 0..3 {
            assert_eq!(
                query(&tiny, request(2111)).await,
                query(&normal, request(2111)).await
            );
        }
        assert!(
            current(&tiny, key).await.is_none(),
            "oversized tiers are never retained"
        );
        let rejected = read_cache::scope(
            read_cache::ReadContext::new(tiny.0.read_cache.clone()),
            async { read_cache::get::<Seen>(key, 0).expect("rejection marker retained") },
        )
        .await;
        assert_eq!(rejected.0.load(Ordering::Relaxed), 2);
        for _ in 0..8 {
            assert_eq!(
                query(&tiny, request(2111)).await,
                query(&normal, request(2111)).await
            );
            let marker = read_cache::scope(
                read_cache::ReadContext::new(tiny.0.read_cache.clone()),
                async { read_cache::get::<Seen>(key, 0).expect("rejection marker retained") },
            )
            .await;
            assert!(Arc::ptr_eq(&rejected, &marker));
            assert_eq!(marker.0.load(Ordering::Relaxed), 2);
            assert!(current(&tiny, key).await.is_none());
        }
        // A decoded cache whose general pool (three eighths) is smaller than the tier's
        // reservation, but whose view pool (all of the budget) is not, still admits the tier: it was
        // refused here before, which cost every query the compiled path in a cgroup under 12 GiB.
        // The exact-vector cache takes what the view pool has left (never more than that), and
        // answers stay identical.
        let sized = crate::ann_dir::load(&store, &manifest.ann_tiers["vector"][0].dir, None)
            .await
            .unwrap();
        let reservation = CompiledTier::reservation(&sized);
        let squeezed = engine(&store, reservation * 2);
        assert!(
            squeezed.0.read_cache.general_budget() < reservation,
            "the general pool must be too small for the tier"
        );
        for id in [17, 2111, 5999] {
            let want = query(&normal, request(id)).await;
            for _ in 0..4 {
                assert_eq!(query(&squeezed, request(id)).await, want);
            }
        }
        let admitted = current(&squeezed, key)
            .await
            .expect("the view pool admits a tier larger than the general pool");
        assert!(
            reservation + admitted.vectors.policy().max_capacity().unwrap() <= reservation * 2,
            "the exact-vector cache must fit in the view pool beside the codes"
        );
        let code_bytes = CompiledTier::code_bytes(&sized);
        assert!(admitted.bulk.as_ref().is_some_and(|b| b.wide.is_none()));
        let roomy = engine(&store, 2 * (reservation + 3 * code_bytes));
        let isolated = read_cache::scope(
            read_cache::ReadContext::new(roomy.0.read_cache.clone()),
            async {
                assert!(WarmTier::for_tier("vector", key, sized.clone()).is_none());
                WarmTier::for_tier("vector", key, sized.clone()).expect("wide tier admitted")
            },
        )
        .await;
        let bulk = isolated.bulk.as_ref().expect("the tier remains sparse");
        let wide = bulk
            .wide
            .as_ref()
            .expect("the view has room for wide queries");
        assert_eq!(isolated.vectors.policy().max_capacity(), Some(code_bytes));
        assert_eq!(bulk.cache.policy().max_capacity(), Some(code_bytes));
        assert_eq!(wide.policy().max_capacity(), Some(2 * code_bytes));
        assert_eq!(
            roomy.0.read_cache.view_bytes(),
            reservation + 3 * code_bytes
        );
        // A varied small working set must stay compiled when all exact rows fit. A
        // code-sized vector cache loses these rows between queries, despite ample budget.
        // Keep zero-vector/all-tie queries in the correctness checks above: their
        // deliberately oversized winner set uses the ordinary path, even when resident.
        let requests: Vec<_> = (1..=32).map(|i| request(i * 193 % 6000)).collect();
        for body in &requests {
            assert_eq!(
                query(&warm, body.clone()).await,
                query(&normal, body.clone()).await
            );
        }
        // The decline gate closed while those first-seen queries filled the cache. Repeats
        // reopen it: one query in eight probes, and four completed probes in a row reopen it.
        for _ in 0..2 {
            for body in &requests {
                query(&warm, body.clone()).await;
            }
        }
        compiled.vectors.run_pending_tasks();
        let before = compiled.hits.load(Ordering::Relaxed);
        for body in requests {
            query(&warm, body).await;
        }
        assert_eq!(
            compiled.hits.load(Ordering::Relaxed) - before,
            32,
            "a resident exact working set must not fall back after warming"
        );
        // Pure compaction changes placement, but leaves every tier row live. Reuse the
        // compiled generation through lineage, including after caching its full-mask proof.
        let merger = Engine::with_config(
            store.clone(),
            EngineConfig {
                indexing: false,
                recall_sample_rate: 0.,
                compaction_segments: 2,
                max_segment_rows: 10_000,
                ..Default::default()
            },
        );
        assert!(
            Box::pin(merger.index_namespace("compiled", true))
                .await
                .unwrap()
        );
        let (_, merged) = wal.latest_manifest().await.unwrap().unwrap();
        assert!(!merged.lineage.is_empty());
        assert_eq!(merged.ann_tiers["vector"][0].dir.key, *key);
        warm.0.namespaces.lock().await.clear();
        normal.0.namespaces.lock().await.clear();
        let before_merge = compiled.hits.load(Ordering::Relaxed);
        for id in [17, 2111, 5999, 17] {
            assert_eq!(
                query(&warm, request(id)).await,
                query(&normal, request(id)).await
            );
        }
        // Each query opens the cleared namespace cold, so it may also run a speculative search
        // (see `snapshot::SearchSpec`), which uses the resident compiled tier too: 4 to 8 hits.
        let merged_hits = compiled.hits.load(Ordering::Relaxed) - before_merge;
        assert!(
            (4..=8).contains(&merged_hits),
            "full live masks must retain the compiled tier after compaction: {merged_hits} hits"
        );
        // A concurrent reader cannot return an old speculative result over an unindexed write.
        writer.write("compiled", serde_json::from_value::<WriteRequest>(json!({
            "deletes":["row-05983"], "upsert_rows":[{"id":"new","vector":vector(17),"tag":1}],
        })).unwrap()).await.unwrap();
        let got = query(&warm, request(17)).await;
        assert_eq!(got, query(&normal, request(17)).await);
        assert!(got.iter().all(|row| row["id"] != "row-05983"));
        assert!(got.iter().any(|row| row["id"] == "new"));
        // Indexed masks and uncovered segments use the existing query plan.
        writer.index_namespace("compiled", true).await.unwrap();
        warm.0.namespaces.lock().await.clear();
        normal.0.namespaces.lock().await.clear();
        let before_mask = compiled.hits.load(Ordering::Relaxed);
        assert_eq!(
            query(&warm, request(17)).await,
            query(&normal, request(17)).await
        );
        assert_eq!(
            compiled.hits.load(Ordering::Relaxed),
            before_mask,
            "masked tier bypasses the fully live compiled plan"
        );
        let filtered = json!({"rank_by":["vector","ANN",vector(17)],"top_k":20,"filters":["tag","Eq",1],"include_attributes":["tag"]});
        assert_eq!(
            query(&warm, filtered.clone()).await,
            query(&normal, filtered).await
        );
        let large = json!({"rank_by":["vector","ANN",vector(0)],"top_k":1000});
        assert_eq!(
            query(&warm, large.clone()).await,
            query(&normal, large).await
        );
        warm.0.read_cache.clear();
        assert!(current(&warm, key).await.is_none());
        assert_eq!(
            query(&warm, request(17)).await,
            query(&normal, request(17)).await
        );
    }
}

#[cfg(test)]
#[path = "compiled_benchmark.rs"]
mod benchmark;
