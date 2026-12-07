//! Give spare cores whole, independent recluster batches while foreground work is absent.

use Ordering::Relaxed;
use rayon::prelude::*;
use std::{
    sync::{
        Condvar, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};

/// The warm eventual ANN query's p50 on a c7a.2xlarge (1M rows of 1,024 f16 dimensions).
const QUERY_P50_NS: u64 = 2_100_000;

/// The longest a helper may keep a core once foreground work arrives, since it parks only
/// between batches: one eighth of a query's p50, so a query waits for a fraction of its own
/// runtime at most (262,500 ns).
const BATCH_BUDGET_NS: u64 = QUERY_P50_NS / 8;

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
    _lease: Option<Lease>,
}

static LEASED: AtomicBool = AtomicBool::new(false);
/// The spare cores, borrowed until dropped.
struct Lease(&'static AtomicBool);
impl Drop for Lease {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Whether a phase holds the spare cores.
#[cfg(test)]
pub(super) fn leased() -> bool {
    LEASED.load(Ordering::Acquire)
}

/// Cores the process may use. Tests can fix it to exercise the helper path on any machine.
fn cores() -> usize {
    #[cfg(test)]
    if let n @ 1.. = tests::CORES.load(Relaxed) {
        return n;
    }
    thread::available_parallelism().map_or(2, |n| n.get())
}

impl Phase {
    /// Plan a phase over `len` rows. `small` rows per batch if helpers run, `large` if not.
    pub(crate) fn new(len: usize, small: usize, large: usize) -> Self {
        Self::plan(len, small, large, cores(), &LEASED)
    }

    fn plan(
        len: usize,
        small: usize,
        large: usize,
        cores: usize,
        leased: &'static AtomicBool,
    ) -> Self {
        let guaranteed = rayon::current_num_threads();
        let helpers = cores
            .saturating_sub(FOREGROUND_CORES)
            .min(len.div_ceil(small))
            .saturating_sub(guaranteed);
        if helpers > 0 && !leased.swap(true, Ordering::Acquire) {
            #[cfg(test)]
            tests::PLANNED.fetch_add(helpers, Relaxed);
            return Self {
                rows: small,
                helpers,
                _lease: Some(Lease(leased)),
            };
        }
        Self {
            rows: large,
            helpers: 0,
            _lease: None,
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
        self.map_batches(len.div_ceil(batch), init, |state, index| {
            let start = index * batch;
            work(state, start..start.saturating_add(batch).min(len));
            Some(())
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
            return run(
                len,
                init,
                map,
                rayon::current_num_threads(),
                self.helpers.min(len),
                foreground,
            );
        }
        (0..len).into_par_iter().map_init(&init, &map).collect()
    }
}

fn run<S, R: Send + Sync>(
    len: usize,
    init: impl Fn() -> S + Sync,
    map: impl Fn(&mut S, usize) -> Option<R> + Sync,
    guaranteed: usize,
    helpers: usize,
    foreground: impl Fn() -> bool + Sync,
) -> Option<Vec<R>> {
    let next = AtomicUsize::new(0);
    let output: Vec<_> = (0..len).map(|_| OnceLock::new()).collect();
    let work = |state: &mut S, elastic: bool| {
        while next.load(Relaxed) < len {
            if elastic && foreground() {
                // Check again under the same mutex used to wake helpers. While parked, this
                // worker owns no work, so the guaranteed workers can claim every remaining batch.
                drop(
                    QUIET
                        .wait_while(WAIT.lock().unwrap_or_else(PoisonError::into_inner), |()| {
                            next.load(Relaxed) < len && foreground()
                        })
                        .unwrap_or_else(PoisonError::into_inner),
                );
                if next.load(Relaxed) >= len {
                    break;
                }
            }
            let index = next.fetch_add(1, Relaxed);
            let Some(slot) = output.get(index) else {
                break;
            };
            let Some(result) = map(state, index) else {
                next.store(len, Relaxed);
                break;
            };
            assert!(slot.set(result).is_ok());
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
    output.into_iter().map(OnceLock::into_inner).collect()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

    /// A core count for `Phase::new` (zero: the machine's), so any machine plans helpers.
    pub(crate) static CORES: AtomicUsize = AtomicUsize::new(0);
    /// Helpers planned across every phase.
    pub(crate) static PLANNED: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn a_panicking_helper_propagates_and_releases_the_lease() {
        static OWN: AtomicBool = AtomicBool::new(false);
        let (claimed, wait_for_claim) = mpsc::channel();
        let wait_for_claim = Mutex::new(wait_for_claim);
        let guaranteed = rayon::current_num_threads();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let phase = Phase::plan(2, 1, 8, guaranteed + 2, &OWN);
            assert!(OWN.load(Ordering::Acquire) && phase.helpers > 0);
            // The guaranteed workers hold their batches until the helper has claimed the other,
            // so the helper always runs one, and its panic is the only one.
            run(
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
        assert!(!OWN.load(Ordering::Acquire), "the lease must be released");
    }

    #[test]
    fn chunks_cover_every_item_once_with_and_without_helpers() {
        static OWN: AtomicBool = AtomicBool::new(false);
        let guaranteed = rayon::current_num_threads();
        for (cores, helpers) in [(1, false), (guaranteed + 3, true)] {
            let phase = Phase::plan(1000, 3, 16, cores, &OWN);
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
        static OWN: AtomicBool = AtomicBool::new(false);
        let guaranteed = rayon::current_num_threads();
        let off = Phase::plan(100_000, 12, 2048, 1, &OWN);
        let on = Phase::plan(100_000, 12, 2048, guaranteed + 4, &OWN);
        // A second phase cannot borrow the cores while the first holds them.
        let second = Phase::plan(100_000, 12, 2048, guaranteed + 4, &OWN);
        assert_eq!((off.rows(), off.helpers), (2048, 0));
        assert_eq!((on.rows(), on.helpers > 0), (12, true));
        assert_eq!((second.rows(), second.helpers), (2048, 0));
        drop((off, on, second));
        assert!(!OWN.load(Ordering::Acquire));
    }

    #[test]
    fn foreground_parks_helpers_without_holding_any_batch() {
        let (parked, wait_for_park) = mpsc::sync_channel(1);
        let wait_for_park = Mutex::new(wait_for_park);
        let checked = AtomicBool::new(false);
        let items: Vec<_> = (0..64).collect();
        let output = run(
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
        let output = run(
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
