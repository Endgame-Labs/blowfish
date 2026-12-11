//! How fast the indexer drains the unindexed WAL, so a backpressure 429 can say when to retry.
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Smoothed indexing throughput in bytes per second (0 before the first publish).
static RATE: Mutex<f64> = Mutex::new(0.0);
const MIN_RETRY_MS: u64 = 500;
const MAX_RETRY_MS: u64 = 30_000;
const UNKNOWN_RETRY_MS: u64 = 1_000;

/// Index passes in progress by namespace: when each began and how many tail bytes it covers.
/// The tail only shrinks when a pass publishes, so a rejected write's wait ends when the pass
/// that is running now finishes, not when the whole tail has been indexed.
static PASSES: Mutex<BTreeMap<String, (Instant, u64)>> = Mutex::new(BTreeMap::new());

/// A running index pass over `bytes` of tail; dropping it ends the pass.
pub(crate) struct Pass(String);

/// Note that an index pass over `bytes` of `ns`'s tail has begun.
pub(crate) fn begin(ns: &str, bytes: u64) -> Pass {
    PASSES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ns.to_owned(), (Instant::now(), bytes));
    Pass(ns.to_owned())
}

impl Drop for Pass {
    fn drop(&mut self) {
        PASSES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.0);
    }
}

/// Record one publish: the indexer cleared `bytes` of tail in `elapsed`.
pub(crate) fn record(bytes: u64, elapsed: Duration) {
    let secs = elapsed.as_secs_f64();
    if bytes == 0 || secs <= 0.0 {
        return;
    }
    let sample = bytes as f64 / secs;
    let mut rate = RATE.lock().unwrap_or_else(|e| e.into_inner());
    *rate = if *rate == 0.0 {
        sample
    } else {
        *rate * 0.7 + sample * 0.3
    };
}

/// The process may use this share of its memory limit before writers wait: the rest is for the
/// allocator's fragmentation, a segment build that starts after the check, and the page cache.
const CEILING_PERCENT: u64 = 80;
/// Bytes of memory one logical byte of unindexed tail costs while it waits for its flush: the
/// resident rows and their analysis, plus the snapshot and build working set of the pass that
/// flushes them. Measured on a 10 GiB cgroup (FM2): a tail capped at 1.25 GiB logical grew the
/// process by 4.3 GiB, 3.4 times, and a margin of one byte in a thousand is not needed.
const TAIL_AMPLIFICATION: u64 = 4;

/// The unindexed-tail limit writers are held to: `max_unindexed`, lowered when the process is
/// close to its memory limit. A tail of `tail_bytes` may grow by what the room under the ceiling
/// holds at [`TAIL_AMPLIFICATION`]. It never drops below an eighth of `max_unindexed` (so a
/// process full of caches still makes progress and the indexer has a tail to flush), and it is
/// `max_unindexed` whenever the allocator keeps no statistics. Every user of the limit (the
/// 429, the pacing, and the flush trigger) reads this one function.
pub(crate) fn tail_limit(max_unindexed: u64, tail_bytes: u64) -> u64 {
    let Some(used) = bf_alloc::committed_bytes() else {
        return max_unindexed;
    };
    limit_at(
        max_unindexed,
        tail_bytes,
        used,
        bf_alloc::memory_limit_bytes(),
    )
}

fn limit_at(max_unindexed: u64, tail_bytes: u64, used: u64, memory_limit: u64) -> u64 {
    let ceiling = memory_limit / 100 * CEILING_PERCENT;
    let room = ceiling.saturating_sub(used);
    tail_bytes
        .saturating_add(room / TAIL_AMPLIFICATION)
        .clamp(max_unindexed / 8, max_unindexed)
}

/// Retry delay for a write rejected with `tail_bytes` unindexed: the time the indexer needs to
/// clear that backlog at its recent rate, clamped to 0.5 to 30 s (1 s before any measurement).
pub(crate) fn retry_after_ms(ns: &str, tail_bytes: u64) -> u64 {
    let rate = *RATE.lock().unwrap_or_else(|e| e.into_inner());
    let pass = PASSES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(ns)
        .copied();
    match pass {
        Some((started, bytes)) => remaining(bytes, started.elapsed(), rate),
        None => estimate(tail_bytes, rate),
    }
}

/// The time until a pass over `bytes`, begun `elapsed` ago, finishes at `rate`. A pass that has
/// outrun its estimate is checked again after a second.
fn remaining(bytes: u64, elapsed: Duration, rate: f64) -> u64 {
    if rate <= 0.0 {
        return UNKNOWN_RETRY_MS;
    }
    let left = Duration::from_secs_f64(bytes as f64 / rate).saturating_sub(elapsed);
    if left.is_zero() {
        return UNKNOWN_RETRY_MS;
    }
    (left.as_millis() as u64).clamp(MIN_RETRY_MS, MAX_RETRY_MS)
}

/// How long to delay a commit group of `group_bytes` so a load arrives no faster than the indexer
/// drains it, instead of running the tail into the limit and then stalling every writer for a pass.
///
/// Below `soft` (half the limit, where the room a running pass needs to finish begins) there is no delay. Above it the delay grows with
/// how far the tail is into the room between `soft` and `limit`, from none to the time the indexer
/// needs to drain a group of this size at its recent rate. In a closed loop the tail then settles
/// where the delay equals the writers' excess over the indexer: for writers 1.3 times as fast as
/// the indexer, a quarter of the way into the room. Zero until a publish has measured a rate.
pub(crate) fn pace_ms(group_bytes: u64, tail_bytes: u64, soft: u64, limit: u64) -> u64 {
    let rate = *RATE.lock().unwrap_or_else(|e| e.into_inner());
    pace_at(rate, group_bytes, tail_bytes, soft, limit)
}

fn pace_at(rate: f64, group_bytes: u64, tail_bytes: u64, soft: u64, limit: u64) -> u64 {
    if rate <= 0.0 || tail_bytes <= soft || limit <= soft {
        return 0;
    }
    let into = ((tail_bytes - soft) as f64 / (limit - soft) as f64).min(1.0);
    ((group_bytes as f64 / rate * 1000.0 * into) as u64).min(MAX_PACE_MS)
}
/// No single group is delayed longer than this.
const MAX_PACE_MS: u64 = 2_000;

fn estimate(tail_bytes: u64, rate: f64) -> u64 {
    if rate <= 0.0 {
        return UNKNOWN_RETRY_MS;
    }
    ((tail_bytes as f64 / rate * 1000.0) as u64).clamp(MIN_RETRY_MS, MAX_RETRY_MS)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tail_limit_follows_the_room_under_the_ceiling() {
        const M: u64 = 1 << 20;
        // A 10,000 MiB limit has an 8,000 MiB ceiling; the configured tail limit is 1,280 MiB.
        let (max, mem) = (1280 * M, 10_000 * M);
        // Plenty of room: the configured limit.
        assert_eq!(limit_at(max, 0, 2_000 * M, mem), max);
        // 6,000 MiB used leaves 2,000 MiB, which holds 500 MiB more tail.
        assert_eq!(limit_at(max, 100 * M, 6_000 * M, mem), 600 * M);
        // At the ceiling the limit is the tail itself (writers are refused), never below the floor.
        assert_eq!(limit_at(max, 400 * M, 9_000 * M, mem), 400 * M);
        assert_eq!(limit_at(max, 0, 9_000 * M, mem), max / 8);
        // The limit never exceeds the configured one.
        assert_eq!(limit_at(max, 1280 * M, 0, mem), max);
    }

    #[test]
    fn estimates_are_clamped() {
        assert_eq!(estimate(100, 0.0), 1_000);
        assert_eq!(estimate(1, 1e9), 500);
        assert_eq!(estimate(1 << 30, 1e6), 30_000);
        assert_eq!(estimate(10_000_000, 5_000_000.0), 2_000);
    }
    #[test]
    fn pacing_grows_with_the_tail_between_the_flush_mark_and_the_limit() {
        // Below the mark, or with no room above it: no delay.
        assert_eq!(pace_at(100e6, 30_000_000, 1_000, 1_500, 2_000), 0);
        assert_eq!(pace_at(100e6, 30_000_000, 1_500, 1_500, 2_000), 0);
        assert_eq!(pace_at(100e6, 30_000_000, 5_000, 2_000, 2_000), 0);
        // A 30 MB group drains in 300 ms at 100 MB/s: a quarter of the way in, 75 ms; at the limit, all of it.
        assert_eq!(
            pace_at(
                100e6,
                30_000_000,
                1_625_000_000,
                1_500_000_000,
                2_000_000_000
            ),
            75
        );
        assert_eq!(
            pace_at(
                100e6,
                30_000_000,
                2_000_000_000,
                1_500_000_000,
                2_000_000_000
            ),
            300
        );
        assert_eq!(
            pace_at(
                100e6,
                30_000_000,
                3_000_000_000,
                1_500_000_000,
                2_000_000_000
            ),
            300
        );
        // Bounded, and none before a rate is known.
        assert_eq!(pace_at(100e6, 1 << 40, 2_000, 1_000, 2_000), MAX_PACE_MS);
        assert_eq!(pace_at(0.0, 30_000_000, 2_000, 1_000, 2_000), 0);
    }
    #[test]
    fn a_running_pass_sets_the_wait_to_its_remaining_time() {
        // A 1.5 GB pass at 150 MB/s takes 10 s: 3 s in, 7 s are left.
        assert_eq!(
            remaining(1_500_000_000, Duration::from_secs(3), 150e6),
            7_000
        );
        // Nearly done: never below the minimum.
        assert_eq!(
            remaining(1_500_000_000, Duration::from_millis(9_900), 150e6),
            500
        );
        // Slower than estimated, or no rate yet: look again soon.
        assert_eq!(
            remaining(1_500_000_000, Duration::from_secs(12), 150e6),
            1_000
        );
        assert_eq!(remaining(1_500_000_000, Duration::from_secs(1), 0.0), 1_000);
        assert_eq!(remaining(1 << 40, Duration::ZERO, 1e3), 30_000);
    }
    #[test]
    fn passes_are_tracked_per_namespace_until_dropped() {
        let pass = begin("drain-test-a", 1_000_000);
        assert!(PASSES.lock().unwrap().contains_key("drain-test-a"));
        assert!(!PASSES.lock().unwrap().contains_key("drain-test-b"));
        drop(pass);
        assert!(!PASSES.lock().unwrap().contains_key("drain-test-a"));
    }
}
