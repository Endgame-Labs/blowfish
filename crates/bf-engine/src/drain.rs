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
        // The pass flushed the tail it covers; the next write reports what is left.
        TAILS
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
/// allocator's fragmentation, the page cache, and what the build of one pass holds beyond the
/// estimate below.
const CEILING_PERCENT: u64 = 80;
/// Bytes of memory the whole life of one logical byte of unindexed tail costs, from the row
/// arriving to its flush finishing: the resident rows and their analysis, plus the snapshot and
/// build working set of the pass that flushes them. Measured on a 10 GiB cgroup (FM2): a tail
/// capped at 1.25 GiB logical grew the process by 4.3 GiB, 3.4 times, rounded up to 4.
const TAIL_AMPLIFICATION: u64 = 4;
/// Tails reported by namespaces that have not written or flushed for this long are forgotten.
const TAIL_TTL: Duration = Duration::from_secs(60);

/// The unindexed tail each namespace last reported, so the limit is shared by all of them.
static TAILS: Mutex<BTreeMap<String, (Instant, u64)>> = Mutex::new(BTreeMap::new());

/// Record `ns`'s tail and return the total of the other namespaces' tails and how many
/// namespaces (this one included) hold a tail.
fn report_tail(ns: &str, tail_bytes: u64) -> (u64, u64) {
    let mut tails = TAILS.lock().unwrap_or_else(|e| e.into_inner());
    tails.retain(|_, (at, _)| at.elapsed() < TAIL_TTL);
    if tail_bytes == 0 {
        tails.remove(ns);
    } else {
        tails.insert(ns.to_owned(), (Instant::now(), tail_bytes));
    }
    let others = tails
        .iter()
        .filter(|(k, _)| k.as_str() != ns)
        .map(|(_, (_, b))| *b)
        .fold(0u64, u64::saturating_add);
    let active = tails.len() as u64 + u64::from(tail_bytes == 0);
    (others, active)
}

/// The unindexed-tail limit writers to namespace `ns` are held to: `max_unindexed`, lowered when
/// the process is close to its memory limit. Every user of the limit (the 429, the pacing, and the
/// flush trigger) reads this one function.
///
/// Memory in use already holds every tail's resident rows, so the base the tails sit on is
/// `used` minus the tails, and it does not move as a tail grows. The total tail the process may
/// carry is what the room between that base and the ceiling holds at [`TAIL_AMPLIFICATION`]:
/// the reservation is real, because a tail that fills it still has its flush's working set
/// inside the ceiling. This namespace may hold that total less the other namespaces' tails.
/// The total never drops below an eighth of `max_unindexed` (so a process full of caches still
/// makes progress and the indexer has a tail to flush), split among the namespaces with a tail,
/// and it is `max_unindexed` whenever memory use is not known.
pub(crate) fn tail_limit(max_unindexed: u64, ns: &str, tail_bytes: u64) -> u64 {
    let (others, active) = report_tail(ns, tail_bytes);
    limit_at(
        max_unindexed,
        tail_bytes,
        others,
        active,
        bf_alloc::committed_bytes(),
        bf_alloc::memory_limit_bytes(),
    )
}

fn limit_at(
    max_unindexed: u64,
    tail_bytes: u64,
    others: u64,
    active: u64,
    used: Option<u64>,
    memory_limit: u64,
) -> u64 {
    let Some(used) = used else {
        return max_unindexed;
    };
    let ceiling = memory_limit / 100 * CEILING_PERCENT;
    let base = used.saturating_sub(tail_bytes.saturating_add(others));
    let total = (ceiling.saturating_sub(base) / TAIL_AMPLIFICATION).min(max_unindexed);
    // At least one byte: a limit of zero would refuse a write onto an empty tail forever.
    let floor = (max_unindexed / 8 / active.max(1)).max(1);
    total.saturating_sub(others).max(floor).min(max_unindexed)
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
    const M: u64 = 1 << 20;
    // A 10,000 MiB limit has an 8,000 MiB ceiling; the configured tail limit is 1,280 MiB.
    const MAX: u64 = 1280 * M;
    const MEM: u64 = 10_000 * M;

    #[test]
    fn tail_limit_follows_the_room_under_the_ceiling() {
        // Plenty of room: the configured limit.
        assert_eq!(limit_at(MAX, 0, 0, 1, Some(2_000 * M), MEM), MAX);
        // 3,000 MiB used with a 400 MiB tail: the base is 2,600, the room 5,400, so 1,350 MiB of
        // tail, capped at the configured limit.
        assert_eq!(limit_at(MAX, 400 * M, 0, 1, Some(3_000 * M), MEM), MAX);
        // Base 6,000 MiB leaves 2,000 MiB, which holds 500 MiB of tail in all.
        assert_eq!(limit_at(MAX, 100 * M, 0, 1, Some(6_100 * M), MEM), 500 * M);
        // Past the ceiling the limit is the floor, so the indexer still has a tail to flush.
        assert_eq!(limit_at(MAX, 0, 0, 1, Some(9_000 * M), MEM), MAX / 8);
        // Memory use unknown (or a shared cgroup): the configured limit.
        assert_eq!(limit_at(MAX, 100 * M, 0, 1, None, MEM), MAX);
    }

    #[test]
    fn the_reservation_leaves_room_for_the_build() {
        // A writer admitted up to the limit must fit its whole amplified tail under the ceiling.
        for base in [500u64, 2_000, 4_000, 6_000] {
            let tail = limit_at(MAX, 0, 0, 1, Some(base * M), MEM);
            let tail = tail.max(MAX / 8);
            assert!(
                base * M + tail * TAIL_AMPLIFICATION <= MEM / 100 * CEILING_PERCENT
                    || tail == MAX / 8,
                "base {base} MiB admits a {} MiB tail",
                tail / M
            );
        }
        // The limit does not climb as the tail grows (the base is used minus the tail).
        let at = |tail: u64| limit_at(MAX, tail, 0, 1, Some((4_000 + tail / M) * M), MEM);
        assert_eq!(at(0), at(300 * M));
    }

    #[test]
    fn namespaces_share_the_limit() {
        // Base 6,000 MiB: 500 MiB of tail for the process, 300 MiB held by another namespace.
        assert_eq!(
            limit_at(MAX, 100 * M, 300 * M, 2, Some(6_400 * M), MEM),
            200 * M
        );
        // Nothing left: each of four namespaces gets a quarter of the floor, not the whole.
        assert_eq!(
            limit_at(MAX, 0, 900 * M, 4, Some(9_900 * M), MEM),
            MAX / 8 / 4
        );
    }

    #[test]
    fn reported_tails_sum_across_namespaces_until_a_pass_ends() {
        // Other tests report tails too, so compare against what is already there.
        let (base, _) = report_tail("sum-a", 0);
        let (others, active) = report_tail("sum-b", 50);
        assert_eq!(others, base);
        report_tail("sum-a", 100);
        let (others, active_with_a) = report_tail("sum-b", 50);
        assert_eq!(others, base + 100);
        assert_eq!(active_with_a, active + 1);
        // A flushed namespace stops counting.
        drop(begin("sum-a", 100));
        let (others, _) = report_tail("sum-b", 50);
        assert_eq!(others, base);
        report_tail("sum-b", 0);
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
