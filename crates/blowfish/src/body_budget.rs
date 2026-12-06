//! A byte budget for write bodies that are in flight (received or being parsed, not yet
//! committed). Without it, many simultaneous large bodies each buffer in full before the engine
//! sees them, and memory grows with the number of clients instead of with the server's size.
//!
//! The total is the engine's `max_unindexed_bytes` (an eighth of the process's memory unless
//! configured): the bound the unindexed WAL already keeps, so no new setting exists. A write whose
//! charge does not fit waits, first come first served, for earlier ones to finish. A body larger
//! than the whole budget is charged the whole budget and runs alone, which is what happened before
//! (the body limit alone rejects it).

use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// The accounting granule. A permit is one KiB, so a 2 GB budget is two million permits.
const UNIT: u64 = 1024;

/// What a parsed write holds, per body byte, beyond the buffered body itself. Measured with
/// vector rows (see `docs/benchmarks.md`, "In-flight write bodies"): the buffered body plus the
/// parsed rows peak at about this many times the wire bytes (3.5 to 3.8 measured).
const MEMORY_PER_BODY_BYTE: u64 = 4;

/// A gzip body expands by about this much once decompressed (JSON of floats compresses poorly:
/// this is the conservative end of what the SDKs send).
const EXPANSION_PER_ENCODED_BYTE: u64 = 4;

/// A body with no declared length (chunked transfer) is charged this fraction of the budget, since
/// its size is unknown until it ends.
const UNDECLARED_FRACTION: u64 = 8;

/// A body whose charge is at most this fraction of the budget is small. Small bodies have a pool
/// of their own (an eighth of the budget), so a queue of large bodies waiting for room never holds
/// up a small write: it waits only for other small ones.
const SMALL_FRACTION: u32 = 64;

/// Bytes of write bodies that may be in flight at once.
#[derive(Clone)]
pub(crate) struct BodyBudget {
    small: Arc<Semaphore>,
    large: Arc<Semaphore>,
    /// The whole budget, in permits.
    total: u32,
    /// The large pool's size, in permits.
    large_total: u32,
}

/// A charge held until the write is answered or abandoned.
pub(crate) struct Charge {
    _permit: OwnedSemaphorePermit,
}

impl BodyBudget {
    /// A budget of `bytes`.
    pub(crate) fn new(bytes: u64) -> Self {
        let total = (bytes / UNIT).clamp(8, u32::MAX as u64 / 2) as u32;
        let small = total / 8;
        Self {
            small: Arc::new(Semaphore::new(small as usize)),
            large: Arc::new(Semaphore::new((total - small) as usize)),
            total,
            large_total: total - small,
        }
    }

    /// Permits a body costs: `declared` wire bytes (`None` when the length is unknown), encoded or
    /// not, as a share of the whole budget.
    fn units(&self, declared: Option<u64>, encoded: bool) -> u64 {
        let bytes = match declared {
            Some(len) if encoded => len.saturating_mul(EXPANSION_PER_ENCODED_BYTE),
            Some(len) => len,
            None => return (self.total as u64 / UNDECLARED_FRACTION).max(1),
        };
        bytes.saturating_mul(MEMORY_PER_BODY_BYTE) / UNIT + 1
    }

    /// Wait until a body of this size fits, and hold its charge. Returns the charge and whether it
    /// had to wait. A charge never exceeds its pool, so every body can run once the others finish.
    pub(crate) async fn charge(&self, declared: Option<u64>, encoded: bool) -> (Charge, bool) {
        let units = self.units(declared, encoded);
        let (pool, units) = if units <= (self.total / SMALL_FRACTION) as u64 {
            (&self.small, units as u32)
        } else {
            (&self.large, units.min(self.large_total as u64) as u32)
        };
        // Taking it at once when free keeps the common write off the wait path.
        if let Ok(permit) = pool.clone().try_acquire_many_owned(units) {
            return (Charge { _permit: permit }, false);
        }
        let permit = pool
            .clone()
            .acquire_many_owned(units)
            .await
            .expect("the body budget is never closed");
        (Charge { _permit: permit }, true)
    }

    /// Bytes not charged right now.
    #[cfg(test)]
    pub(crate) fn available_bytes(&self) -> u64 {
        (self.small.available_permits() + self.large.available_permits()) as u64 * UNIT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn a_body_that_does_not_fit_waits_for_the_others_to_finish() {
        let budget = BodyBudget::new(300 * UNIT);
        // Each charges 400 permits, clamped to the large pool (263): only one fits at a time.
        let (first, waited) = budget.charge(Some(100 * UNIT), false).await;
        assert!(!waited);
        let second = tokio::spawn({
            let budget = budget.clone();
            async move { budget.charge(Some(100 * UNIT), false).await.1 }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!second.is_finished(), "the second body must wait");
        drop(first);
        assert!(second.await.unwrap(), "it waited, then ran");
        assert_eq!(budget.available_bytes(), 300 * UNIT);
    }

    #[tokio::test]
    async fn a_body_larger_than_the_budget_runs_alone_and_does_not_deadlock() {
        let budget = BodyBudget::new(100 * UNIT);
        let (big, _) = budget.charge(Some(10_000 * UNIT), false).await;
        assert_eq!(budget.large.available_permits(), 0);
        let small = tokio::spawn({
            let budget = budget.clone();
            async move { budget.charge(Some(UNIT), false).await.1 }
        });
        tokio::task::yield_now().await;
        assert!(!small.is_finished());
        drop(big);
        small.await.unwrap();
        // And with nothing else in flight it is admitted at once.
        let (_big, waited) = budget.charge(Some(10_000 * UNIT), false).await;
        assert!(!waited);
    }

    #[tokio::test]
    async fn small_writes_never_wait_while_there_is_room() {
        let budget = BodyBudget::new(64 << 20);
        let mut held = Vec::new();
        for _ in 0..100 {
            let (charge, waited) = budget.charge(Some(10 * UNIT), false).await;
            assert!(!waited);
            held.push(charge);
        }
    }

    #[tokio::test]
    async fn encoded_and_undeclared_bodies_cost_more_than_their_wire_bytes() {
        let budget = BodyBudget::new(1 << 30);
        assert!(budget.units(Some(UNIT * 10), true) > budget.units(Some(UNIT * 10), false));
        assert_eq!(budget.units(None, false), (1 << 30) / UNIT / 8);
    }

    #[tokio::test]
    async fn a_queue_of_large_bodies_never_holds_up_a_small_write() {
        let budget = BodyBudget::new(64 << 20);
        let (_running, _) = budget.charge(Some(30 << 20), false).await;
        let waiting: Vec<_> = (0..4)
            .map(|_| {
                let budget = budget.clone();
                tokio::spawn(async move { budget.charge(Some(30 << 20), false).await.1 })
            })
            .collect();
        tokio::task::yield_now().await;
        assert!(
            waiting.iter().all(|w| !w.is_finished()),
            "large bodies queue"
        );
        let (_small, waited) = budget.charge(Some(8 * UNIT), false).await;
        assert!(!waited, "a small write passes the queue of large ones");
        for w in waiting {
            w.abort();
        }
    }
}
