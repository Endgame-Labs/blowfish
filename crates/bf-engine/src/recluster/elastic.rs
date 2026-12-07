//! Give spare cores whole, independent recluster batches while queries are absent.

use Ordering::Relaxed;
use rayon::prelude::*;
use std::{
    sync::{
        Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};

/// The longest a helper may keep a core once a query arrives, since it parks only between
/// batches. It is one eighth of the warm eventual ANN query's p50 (2.1 ms on a c7a.2xlarge, 1M
/// rows of 1,024 f16 dimensions), so a query waits for a fraction of its own runtime at most.
const BATCH_BUDGET_NS: u64 = 250_000;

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

static QUIET: Condvar = Condvar::new();
static WAIT: Mutex<()> = Mutex::new(());

/// Wake idle helpers when the final foreground query leaves or a phase exhausts its work.
pub(crate) fn wake_elastic_workers() {
    let _guard = WAIT.lock().unwrap();
    QUIET.notify_all();
}

/// Map batches in input order. The caller chooses boundaries that preserve the scoring
/// kernels' grouping. Scratch state belongs to the worker, and each batch owns its output.
pub(super) fn map_chunks<T: Sync, S, R: Send + Sync>(
    rows: &[T],
    batch_rows: usize,
    init: impl Fn() -> S + Sync,
    map: impl Fn(&mut S, usize, &[T]) -> Option<R> + Sync,
) -> Option<Vec<R>> {
    map_batches(rows.len().div_ceil(batch_rows), init, |state, index| {
        let start = index * batch_rows;
        let end = start.saturating_add(batch_rows).min(rows.len());
        map(state, index, &rows[start..end])
    })
}

pub(super) fn map_items<T: Sync, S, R: Send + Sync>(
    items: &[T],
    init: impl Fn() -> S + Sync,
    map: impl Fn(&mut S, &T) -> Option<R> + Sync,
) -> Option<Vec<R>> {
    map_batches(items.len(), init, |state, index| map(state, &items[index]))
}

fn map_batches<S, R: Send + Sync>(
    len: usize,
    init: impl Fn() -> S + Sync,
    map: impl Fn(&mut S, usize) -> Option<R> + Sync,
) -> Option<Vec<R>> {
    // A base and a delta can build at the same time. They share the guaranteed pool, and
    // only one phase at a time can borrow the remaining workers.
    static LEASED: AtomicBool = AtomicBool::new(false);
    let guaranteed = rayon::current_num_threads();
    let cores = thread::available_parallelism().map_or(2, |n| n.get());
    let helpers = cores
        .saturating_sub(FOREGROUND_CORES)
        .min(len)
        .saturating_sub(guaranteed);
    if helpers > 0 && !LEASED.swap(true, Ordering::Acquire) {
        let _lease = crate::auto_recluster::scopeguard(|| LEASED.store(false, Ordering::Release));
        return run(len, init, map, guaranteed, helpers, || {
            crate::QUERIES_IN_FLIGHT.load(Relaxed) > 0
        });
    }
    (0..len).into_par_iter().map_init(&init, &map).collect()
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
                        .wait_while(WAIT.lock().unwrap(), |()| {
                            next.load(Relaxed) < len && foreground()
                        })
                        .unwrap(),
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
                .spawn_scoped(scope, || work(&mut init(), true))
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
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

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
