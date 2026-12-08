//! Give spare cores whole, independent recluster batches while foreground work is absent.

use Ordering::Relaxed;
use rayon::prelude::*;
use std::{
    sync::{
        Condvar, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
};

/// The warm eventual ANN query's p50 on a c7a.2xlarge (1M rows of 1,024 f16 dimensions).
const QUERY_P50_NS: u64 = 2_100_000;

/// The longest a helper may keep a core once foreground work arrives, since it parks only
/// between batches: one eighth of a query's p50, so a query waits for a fraction of its own
/// runtime at most (262,500 ns).
const BATCH_BUDGET_NS: u64 = QUERY_P50_NS / 8;

/// How long a guaranteed worker of a yielding phase (the graph build) rests after a batch while
/// the cores are contended (see [`contended`]), in multiples of that batch's CPU time: the ratio of a query's p50 to
/// the batch budget (8). A worker that shares a core with a query therefore takes at most a ninth
/// of it (about 11%), so that query slows by at most an eighth, the same ratio as the helper wait
/// budget. Every batch is also bounded by the budget (an eighth of a query's p50, or one item if
/// an item costs more), with or without helpers, so a burst never holds a core for longer than a
/// helper's would. The floor keeps a build moving when the cores never go quiet, since a build
/// that only ran in the gaps would wait forever under steady load. With cores to spare nobody
/// rests, so a light foreground load costs the build nothing.
const REST_FACTOR: u32 = (QUERY_P50_NS / BATCH_BUDGET_NS) as u32;

/// Cores kept clear of recluster helpers so a query's own thread and its fan-out tasks find an
/// idle core. A core is the least a lone query needs. The guaranteed workers never use it either,
/// since they are at most half the cores.
const FOREGROUND_CORES: usize = 1;

/// Rows per batch for a phase that costs `ns_per_row` per row: as many as fit the latency budget,
/// in whole scoring blocks of four rows (the lanes of the four-row kernels), between one block
/// and 128 rows.
pub(super) const fn rows_within_budget(ns_per_row: u64) -> usize {
    let rows = (BATCH_BUDGET_NS / ns_per_row) as usize / 4 * 4;
    if rows < 4 {
        4
    } else if rows > 128 {
        128
    } else {
        rows
    }
}

/// Writes being received, parsed, or committed. Queries and index passes are counted by their
/// own counters (`QUERIES_IN_FLIGHT`, `auto_recluster::indexing`).
static WRITES_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Held while a write is received, parsed, and committed, so recluster helpers leave its cores
/// to it. Parked helpers wake when the last foreground work ends.
pub struct WriteWork(());

/// Mark a write as foreground work until the returned guard drops.
pub fn write_work() -> WriteWork {
    WRITES_IN_FLIGHT.fetch_add(1, Relaxed);
    WriteWork(())
}

impl Drop for WriteWork {
    fn drop(&mut self) {
        if WRITES_IN_FLIGHT.fetch_sub(1, Relaxed) == 1 {
            wake_elastic_workers();
        }
    }
}

/// Items per batch for work that costs `ns_per_item` an item: as many as fit the latency budget,
/// at least one, at most `cap`. For work with no scoring lanes (a graph insertion), where
/// [`rows_within_budget`]'s four-row blocks would overshoot the budget.
pub(crate) fn items_within_budget(ns_per_item: u64, cap: usize) -> usize {
    ((BATCH_BUDGET_NS / ns_per_item.max(1)) as usize).clamp(1, cap)
}

/// Whether queries, writes, or index passes need cores now.
fn foreground() -> bool {
    crate::QUERIES_IN_FLIGHT.load(Relaxed) > 0
        || WRITES_IN_FLIGHT.load(Relaxed) > 0
        || crate::auto_recluster::indexing_now()
}

/// Whether the foreground work and a phase's `workers` guaranteed workers together need more cores
/// than the process has: the one predicate for when those workers rest. Each query, write, or index
/// pass in flight is counted as one core (the least it needs, as in [`FOREGROUND_CORES`] and
/// [`spare_cores`]), so while it is false every one of them has a core to itself next to the
/// workers, and resting would only idle cores. Helpers are not counted: they park whenever any
/// foreground work exists (see [`foreground`]).
fn contended(workers: usize) -> bool {
    needs_more_than(foreground_units(), workers, cores())
}

/// Whether `units` foreground cores and `workers` workers do not fit in `cores`.
const fn needs_more_than(units: usize, workers: usize, cores: usize) -> bool {
    units + workers > cores
}

/// Queries, writes, and index passes running now, each as one unit.
fn foreground_units() -> usize {
    crate::QUERIES_IN_FLIGHT.load(Relaxed)
        + WRITES_IN_FLIGHT.load(Relaxed)
        + usize::from(crate::auto_recluster::indexing_now())
}

static QUIET: Condvar = Condvar::new();
static WAIT: Mutex<()> = Mutex::new(());

/// Wake idle helpers when the final foreground work leaves or a phase exhausts its work.
pub(crate) fn wake_elastic_workers() {
    // The mutex guards no data, so a panic elsewhere cannot leave it inconsistent.
    let _guard = WAIT.lock().unwrap_or_else(PoisonError::into_inner);
    QUIET.notify_all();
}

/// Whether this phase's batches go to helpers, and so how big they are. Only one phase at a time
/// can borrow the spare cores (a base and a delta can build at the same time, sharing the
/// guaranteed pool), and a machine with none to spare has no helpers at all. A phase without
/// helpers keeps the large batches that suit the guaranteed workers, and the latency-bounded
/// ones are only for work a helper can claim. Rows score the same in any batch.
pub(crate) struct Phase {
    rows: usize,
    helpers: usize,
    lease: Option<Lease>,
    /// Whether the guaranteed workers rest after each batch while the cores are contended (a
    /// yielding phase): see [`REST_FACTOR`] and [`contended`].
    rests: bool,
}

/// Who holds the spare cores: zero if nobody, else a phase's token shifted left once, with the low
/// bit set if that phase gives way (a graph build, see [`Phase::new_yielding`]).
static LEASED: AtomicU64 = AtomicU64::new(0);
static TOKENS: AtomicU64 = AtomicU64::new(1);
/// The spare cores, borrowed until dropped or taken over by a recluster phase.
struct Lease {
    slot: &'static AtomicU64,
    held: u64,
}
impl Lease {
    /// Take the spare cores if nobody holds them. A phase that does not give way also takes them
    /// from one that does: the recluster's automatic phases come first, so a graph build's helpers
    /// leave at their next batch (within the latency budget) and the recluster's own start at once.
    fn acquire(slot: &'static AtomicU64, yields: bool) -> Option<Self> {
        let held = (TOKENS.fetch_add(1, Ordering::Relaxed) << 1) | u64::from(yields);
        let taken = slot
            .compare_exchange(0, held, Ordering::Acquire, Ordering::Relaxed)
            .or_else(|current| {
                if !yields && current & 1 == 1 {
                    slot.compare_exchange(current, held, Ordering::Acquire, Ordering::Relaxed)
                } else {
                    Err(current)
                }
            })
            .ok()?;
        if taken != 0 {
            // Parked helpers of the phase that lost the cores must see it.
            wake_elastic_workers();
        }
        Some(Self { slot, held })
    }
    fn held(&self) -> bool {
        self.slot.load(Ordering::Acquire) == self.held
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        // A no-op if another phase took the cores over.
        let _ = self
            .slot
            .compare_exchange(self.held, 0, Ordering::Release, Ordering::Relaxed);
    }
}

/// Cores that helpers and the guaranteed workers may use together: all but [`FOREGROUND_CORES`].
pub(crate) fn spare_cores() -> usize {
    cores().saturating_sub(FOREGROUND_CORES)
}

/// The slot a phase takes its lease from: the process-wide one, or in a test the slot (and core
/// count) the calling thread isolated itself with, so it never contends with other tests' phases.
fn lease_slot() -> &'static AtomicU64 {
    #[cfg(test)]
    if let Some((slot, _)) = tests::ISOLATED.with(std::cell::Cell::get) {
        return slot;
    }
    &LEASED
}

/// Cores the process may use. Tests can fix it to exercise the helper path on any machine.
fn cores() -> usize {
    #[cfg(test)]
    if let Some((_, n)) = tests::ISOLATED.with(std::cell::Cell::get) {
        return n;
    }
    #[cfg(test)]
    if let n @ 1.. = tests::CORES.load(Relaxed) {
        return n;
    }
    thread::available_parallelism().map_or(2, |n| n.get())
}

impl Phase {
    /// Plan a phase over `len` rows. `small` rows per batch if helpers run, `large` if not.
    pub(crate) fn new(len: usize, small: usize, large: usize) -> Self {
        Self::plan(len, small, large, cores(), lease_slot(), false)
    }

    /// Like [`Phase::new`], for work that gives the cores to a recluster phase that wants them
    /// (the graph build): its helpers leave within one batch of that phase starting.
    pub(crate) fn new_yielding(len: usize, small: usize, large: usize) -> Self {
        Self::plan(len, small, large, cores(), lease_slot(), true)
    }

    fn plan(
        len: usize,
        small: usize,
        large: usize,
        cores: usize,
        leased: &'static AtomicU64,
        yields: bool,
    ) -> Self {
        let guaranteed = rayon::current_num_threads();
        let helpers = cores
            .saturating_sub(FOREGROUND_CORES)
            .min(len.div_ceil(small))
            .saturating_sub(guaranteed);
        if helpers > 0
            && let Some(lease) = Lease::acquire(leased, yields)
        {
            // Only phases that borrow the process-wide cores count: a test that isolated itself
            // (or planned against its own slot) must not look like a helper run to `compare`.
            #[cfg(test)]
            if std::ptr::eq(leased, &LEASED) {
                tests::PLANNED.fetch_add(helpers, Relaxed);
            }
            return Self {
                rows: small,
                helpers,
                lease: Some(lease),
                rests: yields,
            };
        }
        Self {
            rows: large,
            helpers: 0,
            lease: None,
            rests: yields,
        }
    }

    /// Map batches in input order. The closure gets each batch's first row index. Scratch state
    /// belongs to the worker, and each batch owns its output.
    pub(super) fn map_chunks<T: Sync, S, R: Send + Sync>(
        &self,
        rows: &[T],
        init: impl Fn() -> S + Sync,
        map: impl Fn(&mut S, usize, &[T]) -> Option<R> + Sync,
    ) -> Option<Vec<R>> {
        let batch = self.rows;
        self.map_batches(rows.len().div_ceil(batch), init, |state, index| {
            let start = index * batch;
            let end = start.saturating_add(batch).min(rows.len());
            map(state, start, &rows[start..end])
        })
    }

    /// Run `work` over consecutive ranges of `0..len`, each item once. Each thread that joins calls
    /// `init` once, and gets its own state.
    pub(crate) fn for_chunks<S>(
        &self,
        len: usize,
        init: impl Fn() -> S + Sync,
        work: impl Fn(&mut S, std::ops::Range<usize>) + Sync,
    ) {
        let batch = self.rows;
        self.for_batches(len.div_ceil(batch), init, |state, index| {
            let start = index * batch;
            work(state, start..start.saturating_add(batch).min(len));
            true
        });
    }

    pub(super) fn map_items<T: Sync, S, R: Send + Sync>(
        &self,
        items: &[T],
        init: impl Fn() -> S + Sync,
        map: impl Fn(&mut S, &T) -> Option<R> + Sync,
    ) -> Option<Vec<R>> {
        self.map_batches(items.len(), init, |state, index| map(state, &items[index]))
    }

    /// Rows per batch.
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    fn map_batches<S, R: Send + Sync>(
        &self,
        len: usize,
        init: impl Fn() -> S + Sync,
        map: impl Fn(&mut S, usize) -> Option<R> + Sync,
    ) -> Option<Vec<R>> {
        if self.helpers > 0 {
            let output: Vec<_> = (0..len).map(|_| OnceLock::new()).collect();
            let finished = self.for_batches(len, init, |state, index| {
                map(state, index).is_some_and(|result| output[index].set(result).is_ok())
            });
            if !finished {
                return None;
            }
            return output.into_iter().map(OnceLock::into_inner).collect();
        }
        (0..len).into_par_iter().map_init(&init, &map).collect()
    }

    /// Run `work` over batch indices `0..len`, each once, until one returns `false`. It keeps no
    /// output, so it costs no memory per batch. Returns whether every batch ran.
    fn for_batches<S>(
        &self,
        len: usize,
        init: impl Fn() -> S + Sync,
        work: impl Fn(&mut S, usize) -> bool + Sync,
    ) -> bool {
        let keep = || self.lease.as_ref().is_none_or(Lease::held);
        let workers = rayon::current_num_threads();
        let contended = || contended(workers);
        let rests: Option<&RestWhile<'_>> = self.rests.then_some(&contended);
        if self.helpers > 0 {
            return run(
                len,
                init,
                work,
                rayon::current_num_threads(),
                self.helpers.min(len),
                foreground,
                keep,
                rests,
            );
        }
        run_on_pool(len, init, work, rests)
    }
}

/// The condition a resting worker rests while: the cores are contended.
type RestWhile<'a> = dyn Fn() -> bool + Sync + 'a;

/// Run `work` over `0..len` on the pool's workers alone. With `rests`, each rests after a batch
/// while it holds (see [`REST_FACTOR`]). Returns whether every batch ran.
fn run_on_pool<S>(
    len: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize) -> bool + Sync,
    rests: Option<&RestWhile<'_>>,
) -> bool {
    let ok = AtomicBool::new(true);
    (0..len)
        .into_par_iter()
        .for_each_init(&init, |state, index| {
            let began = rests.map(|_| crate::warm_graph::thread_cpu());
            if !work(state, index) {
                ok.store(false, Relaxed);
            } else if let Some((began, rests)) = began.zip(rests) {
                rest_after(began, rests);
            }
        });
    ok.load(Relaxed)
}

/// Rest after a batch that began at thread CPU time `began` (seconds), for [`REST_FACTOR`] times its
/// CPU time, ending early when the last foreground work ends (or at the timeout, which is at most
/// that long, once contention eases). No rest unless `contended()` holds.
fn rest_after(began: f64, contended: &RestWhile<'_>) {
    if !contended() {
        return;
    }
    let spent = (crate::warm_graph::thread_cpu() - began).max(0.);
    drop(
        QUIET
            .wait_timeout_while(
                WAIT.lock().unwrap_or_else(PoisonError::into_inner),
                std::time::Duration::from_secs_f64(spent * f64::from(REST_FACTOR)),
                |()| contended(),
            )
            .unwrap_or_else(PoisonError::into_inner),
    );
}

/// Run `work` over `0..len` on `guaranteed` pool workers and up to `helpers` extra threads. A
/// helper parks while `foreground()` and leaves for good once `keep()` is false, only ever between
/// batches. With `rests`, a guaranteed worker rests after each batch while it holds (see
/// [`REST_FACTOR`]). Returns whether every batch ran (`work` returned `true` each time).
#[allow(clippy::too_many_arguments)]
fn run<S>(
    len: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize) -> bool + Sync,
    guaranteed: usize,
    helpers: usize,
    foreground: impl Fn() -> bool + Sync,
    keep: impl Fn() -> bool + Sync,
    rests: Option<&RestWhile<'_>>,
) -> bool {
    let next = AtomicUsize::new(0);
    let complete = AtomicBool::new(true);
    let work = |state: &mut S, elastic: bool| {
        while next.load(Relaxed) < len {
            if elastic && !keep() {
                break;
            }
            if elastic && foreground() {
                // Check again under the same mutex used to wake helpers. While parked, this
                // worker owns no work, so the guaranteed workers can claim every remaining batch.
                drop(
                    QUIET
                        .wait_while(WAIT.lock().unwrap_or_else(PoisonError::into_inner), |()| {
                            next.load(Relaxed) < len && foreground() && keep()
                        })
                        .unwrap_or_else(PoisonError::into_inner),
                );
                if next.load(Relaxed) >= len || !keep() {
                    break;
                }
            }
            let index = next.fetch_add(1, Relaxed);
            if index >= len {
                break;
            }
            let began = rests
                .filter(|_| !elastic)
                .map(|rests| (rests, crate::warm_graph::thread_cpu()));
            if !work(state, index) {
                complete.store(false, Relaxed);
                next.store(len, Relaxed);
                break;
            }
            if let Some((rests, began)) = began {
                rest_after(began, rests);
            }
        }
    };
    thread::scope(|scope| {
        for i in 0..helpers {
            if thread::Builder::new()
                .name(format!("bf-recluster-elastic-{i}"))
                .spawn_scoped(scope, || {
                    // A panicking helper must stop the others and wake the parked ones, or the
                    // scope would wait for them forever.
                    let _stop = crate::auto_recluster::scopeguard(|| {
                        if thread::panicking() {
                            next.store(len, Relaxed);
                            wake_elastic_workers();
                        }
                    });
                    work(&mut init(), true)
                })
                .is_err()
            {
                break;
            }
        }
        // Also release parked helpers if a guaranteed worker panics.
        let _wake = crate::auto_recluster::scopeguard(|| {
            next.store(len, Relaxed);
            wake_elastic_workers();
        });
        (0..guaranteed)
            .into_par_iter()
            .for_each_init(&init, |state, _| work(state, false));
    });
    complete.load(Relaxed)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

    /// A core count for `Phase::new` (zero: the machine's), so any machine plans helpers.
    pub(crate) static CORES: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        /// A private lease slot and core count for phases planned on this thread.
        pub(crate) static ISOLATED: std::cell::Cell<Option<(&'static AtomicU64, usize)>> =
            const { std::cell::Cell::new(None) };
    }

    /// Plan this thread's phases against a private lease slot and `cores` cores until the guard
    /// drops. Returns the slot, which reads zero once every phase has given its lease back.
    pub(crate) fn isolate(cores: usize) -> (&'static AtomicU64, Isolation) {
        let slot: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        ISOLATED.with(|cell| cell.set(Some((slot, cores))));
        (slot, Isolation(()))
    }

    /// Ends the thread's isolation on drop.
    pub(crate) struct Isolation(());
    impl Drop for Isolation {
        fn drop(&mut self) {
            ISOLATED.with(|cell| cell.set(None));
        }
    }

    /// Helpers planned by phases on the process-wide lease slot (not an isolated or private one).
    pub(crate) static PLANNED: AtomicUsize = AtomicUsize::new(0);

    /// [`run`] with one output slot per batch, as `map_batches` keeps them.
    fn run_map<R: Send + Sync>(
        len: usize,
        init: impl Fn() + Sync,
        map: impl Fn(&mut (), usize) -> Option<R> + Sync,
        guaranteed: usize,
        helpers: usize,
        foreground: impl Fn() -> bool + Sync,
    ) -> Option<Vec<R>> {
        let output: Vec<_> = (0..len).map(|_| OnceLock::new()).collect();
        let complete = run(
            len,
            init,
            |state, index| map(state, index).is_some_and(|r| output[index].set(r).is_ok()),
            guaranteed,
            helpers,
            foreground,
            || true,
            None,
        );
        complete.then(|| output.into_iter().map(OnceLock::into_inner).collect())?
    }

    #[test]
    fn a_recluster_phase_takes_the_cores_from_a_yielding_one_and_its_helpers_leave() {
        static OWN: AtomicU64 = AtomicU64::new(0);
        let guaranteed = rayon::current_num_threads();
        let graph = Phase::plan(1000, 1, 16, guaranteed + 2, &OWN, true);
        assert!(graph.helpers > 0 && graph.lease.as_ref().unwrap().held());
        // Another yielding phase cannot take them, but a recluster phase can, at once.
        let other_graph = Phase::plan(1000, 1, 16, guaranteed + 2, &OWN, true);
        assert_eq!(other_graph.helpers, 0);
        let recluster = Phase::plan(1000, 1, 16, guaranteed + 2, &OWN, false);
        assert!(recluster.helpers > 0 && recluster.lease.as_ref().unwrap().held());
        assert!(!graph.lease.as_ref().unwrap().held());
        // The graph's helpers do no batch once they have lost the cores: only the pool runs it.
        let ran_on_helper = AtomicBool::new(false);
        let finished = graph.for_batches(
            200,
            || (),
            |(), _| {
                if thread::current()
                    .name()
                    .is_some_and(|n| n.starts_with("bf-recluster-elastic"))
                {
                    ran_on_helper.store(true, Relaxed);
                }
                true
            },
        );
        assert!(finished && !ran_on_helper.load(Relaxed));
        // The graph's end does not release the cores the recluster now holds.
        drop(graph);
        assert!(OWN.load(Ordering::Acquire) != 0);
        // A recluster phase never gives way to another.
        let second = Phase::plan(1000, 1, 16, guaranteed + 2, &OWN, false);
        assert_eq!(second.helpers, 0);
        drop((recluster, second));
        assert_eq!(OWN.load(Ordering::Acquire), 0);
    }

    /// The rest condition of a phase that `rests` or not, with `contended` as its answer.
    fn rest_if(rests: bool, contended: bool) -> Option<&'static RestWhile<'static>> {
        match (rests, contended) {
            (true, true) => Some(&|| true),
            (true, false) => Some(&|| false),
            _ => None,
        }
    }

    #[test]
    fn the_cores_are_contended_only_when_foreground_and_workers_do_not_fit() {
        // 8 cores, 2 workers: six foreground units fit beside them, a seventh does not.
        assert!(!needs_more_than(1, 2, 8) && !needs_more_than(6, 2, 8));
        assert!(needs_more_than(7, 2, 8) && needs_more_than(16, 2, 8));
        assert!(!needs_more_than(0, 2, 2) && needs_more_than(1, 2, 2));
    }

    /// A batch that burns `ms` milliseconds of its thread's CPU.
    fn burn(ms: u64) -> impl Fn(&mut (), usize) -> bool + Sync {
        move |_, _| {
            let began = crate::warm_graph::thread_cpu();
            while crate::warm_graph::thread_cpu() - began < ms as f64 / 1e3 {
                std::hint::spin_loop();
            }
            true
        }
    }

    /// How long `f` takes.
    fn timed(f: impl FnOnce() -> bool) -> Duration {
        let started = std::time::Instant::now();
        assert!(f());
        started.elapsed()
    }

    #[test]
    fn guaranteed_workers_rest_between_batches_while_foreground_work_exists() {
        // One guaranteed worker, 4 batches of 10 ms CPU. Under foreground work it rests
        // REST_FACTOR times that CPU after each, however loaded the machine is, so the run cannot
        // finish sooner than that (a lower bound: load only makes it longer).
        let floor = Duration::from_millis(4 * 10 * u64::from(REST_FACTOR));
        let rested = timed(|| run(4, || (), burn(10), 1, 0, || true, || true, Some(&|| true)));
        assert!(rested >= floor, "rested only {rested:?}");
        // With no foreground work nobody rests: the run takes about 40 ms, so a rest would show
        // as the floor (the bound is eight times the work, for a loaded machine).
        let quiet = timed(|| run(4, || (), burn(10), 1, 0, || true, || true, Some(&|| false)));
        assert!(quiet < floor / 2, "a quiet run took {quiet:?}");
        // A phase that does not rest does not, whatever the foreground.
        let plain = timed(|| run(4, || (), burn(10), 1, 0, || true, || true, None));
        assert!(plain < floor / 2, "a non-resting run took {plain:?}");
    }

    #[test]
    fn the_no_lease_path_rests_when_yielding_and_a_plain_phase_does_not() {
        static OWN: AtomicU64 = AtomicU64::new(0);
        // One core: no helpers, so no lease, and the pool's workers take every batch.
        let yielding = Phase::plan(8, 1, 1, 1, &OWN, true);
        let plain = Phase::plan(8, 1, 1, 1, &OWN, false);
        assert!(yielding.lease.is_none() && plain.lease.is_none());
        assert!(yielding.rests && !plain.rests);
        // Twice as many batches as pool threads, so some thread runs two of them, and rests after
        // each: the pigeonhole lower bound on the run.
        let len = 2 * rayon::current_num_threads();
        let floor = Duration::from_millis(2 * 10 * u64::from(REST_FACTOR));
        let rested = timed(|| run_on_pool(len, || (), burn(10), rest_if(yielding.rests, true)));
        assert!(
            rested >= floor,
            "no-lease yielding phase rested only {rested:?}"
        );
        let plain_took = timed(|| run_on_pool(len, || (), burn(10), rest_if(plain.rests, true)));
        assert!(plain_took < floor, "a plain phase took {plain_took:?}");
        let quiet = timed(|| run_on_pool(len, || (), burn(10), rest_if(yielding.rests, false)));
        assert!(quiet < floor, "a quiet yielding phase took {quiet:?}");
    }

    #[test]
    fn a_parked_helper_leaves_when_the_cores_are_taken() {
        let keep = AtomicBool::new(true);
        let (parked, wait_for_park) = mpsc::sync_channel(1);
        let wait_for_park = Mutex::new(wait_for_park);
        let finished = thread::scope(|scope| {
            let runner = scope.spawn(|| {
                run(
                    4,
                    || (),
                    |(), _| {
                        // The pool's workers wait until the helper has parked and then left.
                        wait_for_park
                            .lock()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(5))
                            .unwrap();
                        true
                    },
                    1,
                    1,
                    || true,
                    || keep.load(Relaxed),
                    None,
                )
            });
            thread::sleep(Duration::from_millis(100));
            keep.store(false, Relaxed);
            wake_elastic_workers();
            for _ in 0..4 {
                parked.send(()).unwrap();
            }
            runner.join().unwrap()
        });
        assert!(finished);
    }

    #[test]
    fn a_panicking_helper_propagates_and_releases_the_lease() {
        static OWN: AtomicU64 = AtomicU64::new(0);
        let (claimed, wait_for_claim) = mpsc::channel();
        let wait_for_claim = Mutex::new(wait_for_claim);
        let guaranteed = rayon::current_num_threads();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let phase = Phase::plan(2, 1, 8, guaranteed + 2, &OWN, false);
            assert!((OWN.load(Ordering::Acquire) != 0) && phase.helpers > 0);
            // The guaranteed workers hold their batches until the helper has claimed the other,
            // so the helper always runs one, and its panic is the only one.
            run_map(
                2,
                || (),
                |(), _| {
                    if thread::current()
                        .name()
                        .is_some_and(|n| n.starts_with("bf-recluster-elastic"))
                    {
                        claimed.send(()).unwrap();
                        panic!("helper failed");
                    }
                    wait_for_claim
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap();
                    Some(())
                },
                1,
                1,
                || false,
            )
        }));
        assert!(outcome.is_err(), "a helper's panic must reach the caller");
        assert!(
            OWN.load(Ordering::Acquire) == 0,
            "the lease must be released"
        );
    }

    #[test]
    fn chunks_cover_every_item_once_with_and_without_helpers() {
        static OWN: AtomicU64 = AtomicU64::new(0);
        let guaranteed = rayon::current_num_threads();
        for (cores, helpers) in [(1, false), (guaranteed + 3, true)] {
            let phase = Phase::plan(1000, 3, 16, cores, &OWN, false);
            assert_eq!(phase.helpers > 0, helpers);
            let seen: Vec<_> = (0..1000).map(|_| AtomicUsize::new(0)).collect();
            phase.for_chunks(
                seen.len(),
                || (),
                |(), range| {
                    assert!(range.len() <= phase.rows());
                    for i in range {
                        seen[i].fetch_add(1, Relaxed);
                    }
                },
            );
            assert!(seen.iter().all(|n| n.load(Relaxed) == 1));
        }
    }

    #[test]
    fn items_within_budget_is_at_least_one_and_at_most_the_cap() {
        assert_eq!(items_within_budget(BATCH_BUDGET_NS * 4, 128), 1);
        assert_eq!(items_within_budget(BATCH_BUDGET_NS / 3, 128), 3);
        assert_eq!(items_within_budget(1, 128), 128);
    }

    #[test]
    fn a_phase_without_helpers_keeps_the_large_batches() {
        static OWN: AtomicU64 = AtomicU64::new(0);
        let guaranteed = rayon::current_num_threads();
        let off = Phase::plan(100_000, 12, 2048, 1, &OWN, false);
        let on = Phase::plan(100_000, 12, 2048, guaranteed + 4, &OWN, false);
        // A second phase cannot borrow the cores while the first holds them.
        let second = Phase::plan(100_000, 12, 2048, guaranteed + 4, &OWN, false);
        assert_eq!((off.rows(), off.helpers), (2048, 0));
        assert_eq!((on.rows(), on.helpers > 0), (12, true));
        assert_eq!((second.rows(), second.helpers), (2048, 0));
        drop((off, on, second));
        assert!(OWN.load(Ordering::Acquire) == 0);
    }

    #[test]
    fn foreground_parks_helpers_without_holding_any_batch() {
        let (parked, wait_for_park) = mpsc::sync_channel(1);
        let wait_for_park = Mutex::new(wait_for_park);
        let checked = AtomicBool::new(false);
        let items: Vec<_> = (0..64).collect();
        let output = run_map(
            items.len(),
            || (),
            |(), index| {
                let item = items[index];
                assert_ne!(thread::current().name(), Some("bf-recluster-elastic-0"));
                if item == 0 {
                    wait_for_park
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap();
                }
                Some(item * 2)
            },
            1,
            1,
            || {
                if !checked.swap(true, Relaxed) {
                    parked.send(()).unwrap();
                }
                true
            },
        )
        .unwrap();
        assert_eq!(output, items.iter().map(|i| i * 2).collect::<Vec<_>>());
    }

    #[test]
    fn a_helper_resumes_and_output_keeps_input_order() {
        let (claimed, wait_for_claim) = mpsc::channel();
        let wait_for_claim = Mutex::new(wait_for_claim);
        let foreground = AtomicBool::new(true);
        let items = [7, 4];
        let output = run_map(
            items.len(),
            || (),
            |(), index| {
                let item = items[index];
                let current = thread::current();
                if item == 7 {
                    assert_ne!(current.name(), Some("bf-recluster-elastic-0"));
                    foreground.store(false, Relaxed);
                    wake_elastic_workers();
                    wait_for_claim
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap();
                } else {
                    assert_eq!(current.name(), Some("bf-recluster-elastic-0"));
                    claimed.send(()).unwrap();
                }
                Some(item * 2)
            },
            1,
            1,
            || foreground.load(Relaxed),
        )
        .unwrap();
        assert_eq!(output, [14, 8]);
    }
}
