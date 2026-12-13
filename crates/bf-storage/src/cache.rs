//! Immutable object range caching and per-query accounting.
use crate::{
    Error, HEADER, MAGIC, Storage,
    disk::{Disk, digest, read_block},
};
use bytes::{Bytes, BytesMut};
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture, stream};
use moka::sync::Cache;
use object_store::ObjectStoreExt;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    path::PathBuf,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio::sync::{Mutex as AsyncMutex, Semaphore};

/// Cache budgets and I/O limits. Disk storage is disabled unless `disk_dir` is set.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    /// Resident block payload budget in bytes. Zero disables memory admission.
    pub memory_bytes: u64,
    /// Disk budget in bytes. Each block is charged the filesystem blocks its file occupies (header
    /// included) plus the index's RAM for its entry, so small blocks cost more than their length.
    pub disk_bytes: u64,
    /// Parent directory for exclusively locked, store-specific disk caches.
    pub disk_dir: Option<PathBuf>,
    /// Stable identity of the bucket/backend. `Storage::open` supplies one automatically.
    /// Custom backends must supply a distinct identity when disk caching is enabled.
    pub namespace: Option<String>,
    /// Logical block size in bytes (default 256 KiB). A miss fetches whole blocks, so a smaller
    /// block wastes fewer bytes around scattered reads; coalescing keeps dense reads in large GETs.
    pub block_size: usize,
    /// Maximum blocks coalesced into one backend GET (default 32, which is 8 MiB of default blocks).
    pub max_coalesce_blocks: usize,
    /// Missing blocks separated by at most this many unrequested blocks share one GET; the
    /// gap bytes are fetched and discarded. Trades bytes for fewer requests (default 0).
    pub coalesce_gap_blocks: usize,
    /// Maximum simultaneous cache-fill GETs across all readers (default 64).
    pub fetch_concurrency: usize,
    /// Maximum background warming tasks; excess hints are rejected (default 4).
    pub prefetch_concurrency: usize,
    /// Extra-request budget for hedged ranged reads, as a fraction of primary requests
    /// (0 disables hedging; default 0.15). `BF_HEDGE_BUDGET` overrides it.
    pub hedge_budget: f64,
}
impl Default for CacheConfig {
    fn default() -> Self {
        // The host or cgroup limit, the same reading the engine uses.
        let limit = bf_alloc::memory_limit_bytes();
        Self {
            memory_bytes: (limit / 4).min(8 << 30),
            disk_bytes: 64 << 30,
            disk_dir: None,
            namespace: None,
            block_size: 256 << 10,
            max_coalesce_blocks: 32,
            coalesce_gap_blocks: 0,
            fetch_concurrency: 512,
            prefetch_concurrency: 4,
            hedge_budget: 0.15,
        }
    }
}

/// Share one accumulator across the parallel reads belonging to a query.
/// Counts requested logical bytes, including repeated and overlapping ranges.
#[derive(Debug, Default)]
pub struct CacheStats {
    memory: AtomicU64,
    disk: AtomicU64,
    misses: AtomicU64,
}
/// A consistent-enough snapshot for query performance reporting after reads finish.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStatsSnapshot {
    /// Requested bytes served from memory.
    pub memory_bytes: u64,
    /// Requested bytes served from disk.
    pub disk_bytes: u64,
    /// Requested bytes requiring an object-store fetch, including single-flight waiters.
    pub missed_bytes: u64,
}
impl CacheStats {
    /// Snapshot the counters. Call after all query reads finish for final statistics.
    pub fn snapshot(&self) -> CacheStatsSnapshot {
        CacheStatsSnapshot {
            memory_bytes: self.memory.load(Ordering::Relaxed),
            disk_bytes: self.disk.load(Ordering::Relaxed),
            missed_bytes: self.misses.load(Ordering::Relaxed),
        }
    }
    /// Fraction of requested bytes supplied by either cache tier; no reads means 1.0.
    pub fn cache_hit_ratio(&self) -> f64 {
        self.snapshot().cache_hit_ratio()
    }
    /// `hot` for all-memory reads, `warm` for disk or mixed hits, and `cold` for all misses.
    pub fn temperature(&self) -> &'static str {
        self.snapshot().temperature()
    }
    /// Account for logical bytes supplied by a caller's decoded in-memory cache.
    /// Use the encoded size of the cached metadata, not its resident allocation size.
    pub fn record_memory_hit(&self, bytes: u64) {
        self.record(Tier::Memory, bytes);
    }
    fn record(&self, tier: Tier, bytes: u64) {
        self.record_many(tier, bytes, 1);
    }
    fn record_many(&self, tier: Tier, bytes: u64, blocks: u64) {
        if blocks == 0 {
            return;
        }
        let counter = match tier {
            Tier::Memory => &self.memory,
            Tier::Disk => &self.disk,
            Tier::Miss => &self.misses,
        };
        counter.fetch_add(bytes, Ordering::Relaxed);
        static HANDLES: [std::sync::OnceLock<metrics::Counter>; 3] =
            [const { std::sync::OnceLock::new() }; 3];
        let (cell, name, tier_label) = match tier {
            Tier::Memory => (&HANDLES[0], "blowfish_cache_hits_total", Some("memory")),
            Tier::Disk => (&HANDLES[1], "blowfish_cache_hits_total", Some("disk")),
            Tier::Miss => (&HANDLES[2], "blowfish_cache_misses_total", None),
        };
        cell.get_or_init(|| match tier_label {
            Some(label) => metrics::counter!(name, "tier" => label),
            None => metrics::counter!(name),
        })
        .increment(blocks);
    }
}
impl CacheStatsSnapshot {
    /// Byte-weighted hit ratio across memory and disk.
    pub fn cache_hit_ratio(self) -> f64 {
        let hit = self.memory_bytes as f64 + self.disk_bytes as f64;
        let total = hit + self.missed_bytes as f64;
        if total == 0.0 { 1.0 } else { hit / total }
    }
    /// Wire-compatible cache temperature. These thresholds are blowfish's policy.
    pub fn temperature(self) -> &'static str {
        if self.missed_bytes == 0 && self.disk_bytes == 0 {
            "hot"
        } else if self.memory_bytes == 0 && self.disk_bytes == 0 {
            "cold"
        } else {
            "warm"
        }
    }
}
#[derive(Clone, Copy)]
enum Tier {
    Memory,
    Disk,
    Miss,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BlockKey {
    path: Arc<str>,
    index: u64,
    offset: u64,
    len: u64,
    /// Block size of a sparse reader's small blocks, or 0 for the configured block size.
    small: u32,
    /// Length of an exact range cached whole (its start is `index`), or 0 for a block.
    span: u64,
}
/// RAM an entry of the memory tier holds beyond its payload: the key, the `Bytes` handle, and
/// moka's per-entry bookkeeping (about six words: the table slot, the entry's reference count,
/// and the links of the access and write-order queues). At 2 KiB blocks this is about 7 percent.
const MEMORY_ENTRY_OVERHEAD: u64 = (std::mem::size_of::<BlockKey>()
    + std::mem::size_of::<Bytes>()
    + 6 * std::mem::size_of::<usize>()) as u64;
/// The block size of a sparse reader that has no better one: scattered reads of document column
/// blocks, and the span a coalesced GET covers however small its blocks are.
pub const SPARSE_BLOCK_BYTES: usize = 16 << 10;
#[derive(Debug, Clone, Copy)]
pub(crate) struct Layout {
    len: u64,
    offset: u64,
}
type Pieces = Arc<Vec<Bytes>>;
type Fetch = BoxFuture<'static, Result<Pieces, Arc<Error>>>;

#[cfg(test)]
type Hook = Arc<dyn Fn(&str) + Send + Sync>;

/// One coalesced fetch, shared by every reader that waits on one of its pieces.
///
/// This replaces `futures::future::Shared`, which loses a wakeup when a waiter registers while
/// another clone is polling and that clone is then dropped before it polls again (a cancelled
/// or timed-out reader): the inner future's one wake went to the dropped clone, and the waiter
/// that registered during the poll is never woken. Here every waiter, each time it is polled,
/// registers its waker and then polls the inner future itself (polls are serialized by a
/// mutex), so a wake always leads to a poll by some live waiter, and a waiter that arrives after
/// a dropped one simply takes over the polling.
struct Group {
    fut: Mutex<Option<Fetch>>,
    out: std::sync::OnceLock<Result<Pieces, Arc<Error>>>,
    wakers: Arc<Wakers>,
    /// Test hook run at named points of the poll, to land a wake exactly there.
    #[cfg(test)]
    hook: Mutex<Option<Hook>>,
}
#[derive(Default)]
struct Wakers {
    next: AtomicU64,
    /// Set by every wake of the inner future; the poller clears it before each poll.
    notified: std::sync::atomic::AtomicBool,
    waiting: Mutex<HashMap<u64, std::task::Waker>>,
}
impl Wakers {
    fn wake_all(&self) {
        let woken: Vec<_> = self
            .waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .map(|(_, waker)| waker)
            .collect();
        for waker in woken {
            waker.wake();
        }
    }
}
impl std::task::Wake for Wakers {
    fn wake(self: Arc<Self>) {
        self.notified.store(true, Ordering::SeqCst);
        self.wake_all();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.notified.store(true, Ordering::SeqCst);
        self.wake_all();
    }
}
impl Group {
    fn new(fut: Fetch) -> Arc<Self> {
        Arc::new(Self {
            fut: Mutex::new(Some(fut)),
            out: std::sync::OnceLock::new(),
            wakers: Arc::default(),
            #[cfg(test)]
            hook: Mutex::new(None),
        })
    }
    #[cfg(test)]
    fn hit(&self, point: &str) {
        let hook = self.hook.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook(point);
        }
    }
    #[cfg(not(test))]
    #[inline(always)]
    fn hit(&self, _point: &str) {}
}
/// A waiter on a [`Group`]: ready with the group's pieces.
struct Waiting {
    group: Arc<Group>,
    key: Option<u64>,
}
impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some(key) = self.key {
            self.group
                .wakers
                .waiting
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
            // A wake the inner future got while this waiter held the poll lock may have been
            // consumed by a waiter that then failed `try_lock` and went to sleep, with this
            // waiter's own re-poll request as the only thing left to run it. If this waiter is
            // cancelled before that re-poll, hand the wake on: every registered waiter wakes and
            // one takes over the polling. A spurious wake costs only a re-poll. Handing off from
            // `Drop` covers both the flag-set return and the yield return with one rule, and
            // needs no extra state: `notified` is only cleared by a poller right before it polls.
            std::sync::atomic::fence(Ordering::SeqCst);
            if self.group.out.get().is_none() && self.group.wakers.notified.load(Ordering::SeqCst) {
                self.group.wakers.wake_all();
            }
        }
    }
}
impl Waiting {
    fn register(&mut self, cx: &std::task::Context<'_>) {
        let group = &self.group;
        let key = *self
            .key
            .get_or_insert_with(|| group.wakers.next.fetch_add(1, Ordering::Relaxed));
        group
            .wakers
            .waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, cx.waker().clone());
    }
}
impl std::future::Future for Waiting {
    type Output = Result<Pieces, Arc<Error>>;
    /// Registers this waiter's waker, then polls the inner future if no one else is. The poll
    /// never blocks: a waiter that finds another one polling returns `Pending` (it is registered,
    /// so the poller's wake or completion reaches it), and the poller re-polls while a wake
    /// landed during its poll, checking again after it releases the lock.
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        use std::task::Poll;
        let this = &mut *self;
        if let Some(out) = this.group.out.get() {
            return Poll::Ready(out.clone());
        }
        this.register(cx);
        let group = this.group.clone();
        // Registered before this check: a result stored after it also wakes this waiter.
        if let Some(out) = group.out.get() {
            return Poll::Ready(out.clone());
        }
        let waker = std::task::Waker::from(group.wakers.clone());
        {
            let mut slot = match group.fut.try_lock() {
                Ok(slot) => slot,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    // Order the failed lock attempt before the re-check (store buffering with
                    // the poller's unlock and its final `notified` load).
                    std::sync::atomic::fence(Ordering::SeqCst);
                    // Another waiter is polling. The result is stored under the lock, before
                    // the wake, so look once more now that this waiter is registered.
                    return match group.out.get() {
                        Some(out) => Poll::Ready(out.clone()),
                        None => Poll::Pending,
                    };
                }
            };
            if let Some(out) = group.out.get() {
                return Poll::Ready(out.clone());
            }
            let Some(fut) = slot.as_mut() else {
                return Poll::Ready(Err(Arc::new(Error::Config("shared fetch panicked"))));
            };
            let mut repolls = 0;
            loop {
                // A wake drains every registered waker, this one included: register again
                // before each poll, then clear the flag, so a wake during the poll is seen.
                this.register(cx);
                group.wakers.notified.store(false, Ordering::SeqCst);
                let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    fut.as_mut()
                        .poll(&mut std::task::Context::from_waker(&waker))
                }));
                group.hit("after_poll");
                match polled {
                    Ok(Poll::Ready(out)) => {
                        let _ = group.out.set(out.clone());
                        *slot = None;
                        drop(slot);
                        group.wakers.wake_all();
                        return Poll::Ready(out);
                    }
                    Ok(Poll::Pending) => {
                        if group.wakers.notified.load(Ordering::SeqCst) {
                            repolls += 1;
                            // A future that wakes itself on every poll (an exhausted tokio
                            // budget does) must not spin here: yield to the executor instead.
                            if repolls < 8 {
                                continue;
                            }
                            drop(slot);
                            std::sync::atomic::fence(Ordering::SeqCst);
                            cx.waker().wake_by_ref();
                            return Poll::Pending;
                        }
                        group.hit("before_unlock");
                        break;
                    }
                    Err(panic) => {
                        // The future is unusable: fail every waiter instead of leaving them
                        // pending (or re-polling a panicked async block), then propagate.
                        let _ = group
                            .out
                            .set(Err(Arc::new(Error::Config("shared fetch panicked"))));
                        let dead = slot.take();
                        drop(slot);
                        group.wakers.wake_all();
                        drop(dead);
                        std::panic::resume_unwind(panic);
                    }
                }
            }
            drop(slot);
            // Pairs with the fence after a failed `try_lock`: either that waiter sees the
            // result (or the unlocked mutex), or this load sees the wake.
            std::sync::atomic::fence(Ordering::SeqCst);
            // A wake that landed after the check above, while the lock was still held, may have
            // reached a waiter that failed `try_lock`: take over the polling for it.
            if group.wakers.notified.load(Ordering::SeqCst) {
                // Poll again on the executor's next turn, as this task or another takes over.
                cx.waker().wake_by_ref();
            }
            Poll::Pending
        }
    }
}
/// One piece (a block or an exact range) of a [`Group`].
struct Flight {
    group: Arc<Group>,
    position: usize,
}
impl Flight {
    async fn wait(&self) -> Result<Bytes, Error> {
        let pieces = Waiting {
            group: self.group.clone(),
            key: None,
        }
        .await
        .map_err(Error::from_shared)?;
        Ok(pieces[self.position].clone())
    }
}
#[derive(Default)]
struct Planning {
    flights: HashMap<BlockKey, Weak<Flight>>,
}

pub(crate) struct RangeCache {
    pub(crate) config: CacheConfig,
    pub(crate) mapped: std::sync::OnceLock<Arc<crate::mapped::Mapped>>,
    memory: Cache<BlockKey, Bytes>,
    disk: Option<Arc<Mutex<Disk>>>,
    layouts: Cache<String, Layout>,
    layout_locks: Mutex<HashMap<String, Weak<AsyncMutex<()>>>>,
    planning: AsyncMutex<Planning>,
    fetches: Semaphore,
    /// Foreground cold reads in flight, which background provisioning yields to.
    foreground: Foreground,
    /// One slot for background provisioning reads while a foreground read is active.
    background: Arc<Semaphore>,
    prefetches: Arc<Semaphore>,
    pub(crate) hedge: crate::hedge::Hedger,
    /// Disk writes started behind reads and not yet finished.
    spills: Arc<Spills>,
    /// Blocks fetched once so far, so that only a second fetch spills.
    seen: Mutex<SeenBlocks>,
}
/// Remembers which blocks were fetched recently, in two Bloom filters that swap when the newer
/// one fills: a fixed 2 MiB per filter, with about 1 percent false positives each (about 2 percent across both) (a false positive
/// only spills a block one fetch early). A restart forgets it, which costs nothing: the blocks
/// already on disk stay there.
struct SeenBlocks {
    newer: Vec<u64>,
    older: Vec<u64>,
    inserted: usize,
}
impl SeenBlocks {
    const WORDS: usize = 1 << 18;
    const BITS: u64 = (Self::WORDS as u64) * 64;
    /// Keys per filter before the filters swap (about 10 bits per key).
    const CAPACITY: usize = 1_600_000;
    fn new() -> Self {
        Self {
            newer: vec![0; Self::WORDS],
            older: vec![0; Self::WORDS],
            inserted: 0,
        }
    }
    fn bits(name: &str) -> [u64; 4] {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        name.hash(&mut hasher);
        let h = hasher.finish();
        let (a, b) = (h & 0xffff_ffff, (h >> 32) | 1);
        [0, 1, 2, 3].map(|i| a.wrapping_add(b.wrapping_mul(i)) % Self::BITS)
    }
    fn has(words: &[u64], bits: &[u64; 4]) -> bool {
        bits.iter()
            .all(|&b| words[(b / 64) as usize] >> (b % 64) & 1 == 1)
    }
    /// Whether `name` was fetched before; records this fetch either way.
    fn touch(&mut self, name: &str) -> bool {
        let bits = Self::bits(name);
        let seen = Self::has(&self.newer, &bits) || Self::has(&self.older, &bits);
        if !seen {
            if self.inserted >= Self::CAPACITY {
                std::mem::swap(&mut self.newer, &mut self.older);
                self.newer.fill(0);
                self.inserted = 0;
            }
            for b in bits {
                self.newer[(b / 64) as usize] |= 1 << (b % 64);
            }
            self.inserted += 1;
        }
        seen
    }
}
/// How long after its last read finishes the foreground still counts as busy. A cold query
/// pauses between its waves of reads to decode and score, and that gap must not look idle.
const FOREGROUND_GRACE: std::time::Duration = std::time::Duration::from_millis(250);

/// Tracks foreground (query) object-store reads, so background provisioning can yield to them.
struct Foreground {
    inflight: std::sync::atomic::AtomicUsize,
    /// Milliseconds after `origin` at which the last foreground read finished.
    last_end_ms: AtomicU64,
    origin: std::time::Instant,
}
impl Default for Foreground {
    fn default() -> Self {
        Self {
            inflight: std::sync::atomic::AtomicUsize::new(0),
            last_end_ms: AtomicU64::new(0),
            origin: std::time::Instant::now(),
        }
    }
}
impl Foreground {
    fn now_ms(&self) -> u64 {
        // One extra millisecond keeps "finished at time zero" distinct from "never".
        self.origin.elapsed().as_millis() as u64 + 1
    }
    fn begin(&self) {
        self.inflight.fetch_add(1, Ordering::SeqCst);
    }
    fn end(&self) {
        self.last_end_ms.store(self.now_ms(), Ordering::SeqCst);
        self.inflight.fetch_sub(1, Ordering::SeqCst);
    }
    /// Whether a foreground read is in flight or finished within [`FOREGROUND_GRACE`].
    fn busy(&self) -> bool {
        if self.inflight.load(Ordering::SeqCst) > 0 {
            return true;
        }
        let last = self.last_end_ms.load(Ordering::SeqCst);
        last != 0 && self.now_ms().saturating_sub(last) < FOREGROUND_GRACE.as_millis() as u64
    }
}
/// A foreground fetch slot: the mark that a query read is active, plus the shared fetch
/// permit. The mark is made first and undone on drop, so a cancelled wait cannot leave it set.
struct ForegroundSlot<'a> {
    foreground: &'a Foreground,
    _permit: Option<tokio::sync::SemaphorePermit<'a>>,
}
impl Drop for ForegroundSlot<'_> {
    fn drop(&mut self) {
        self._permit = None;
        self.foreground.end();
    }
}
#[derive(Default)]
struct Spills {
    pending: std::sync::atomic::AtomicUsize,
    idle: tokio::sync::Notify,
}
impl RangeCache {
    /// Wait for a foreground fetch slot and mark the foreground busy until it is dropped.
    async fn foreground_slot(&self) -> ForegroundSlot<'_> {
        // Marked busy before the wait: a read queued behind others is still a query waiting.
        self.foreground.begin();
        let mut slot = ForegroundSlot {
            foreground: &self.foreground,
            _permit: None,
        };
        slot._permit = Some(
            self.fetches
                .acquire()
                .await
                .expect("cache semaphore stays open"),
        );
        slot
    }
    /// Empty the memory and disk tiers and the object-length cache (bench cold-cache runs).
    /// The filter of fetched blocks is kept, so after a drop a block fetched before it spills on
    /// its next fetch: a bench cold run writes more to the disk tier than a real cold start.
    pub(crate) fn drop_all(&self) {
        if let Some(mapped) = self.mapped.get() {
            mapped.clear();
        }
        self.memory.invalidate_all();
        self.memory.run_pending_tasks();
        self.layouts.invalidate_all();
        if let Some(disk) = &self.disk {
            disk.lock().expect("disk cache lock").clear();
        }
    }
    /// Drop the memory-tier blocks and exact ranges that lie wholly inside one of `spans`
    /// (object path, logical byte range). Returns the bytes freed. Disk-tier copies stay.
    pub(crate) fn forget(&self, spans: &HashMap<String, Vec<Range<u64>>>) -> u64 {
        let mut doomed = Vec::new();
        for (key, _) in self.memory.iter() {
            let Some(ranges) = spans.get(&*key.path) else {
                continue;
            };
            let (start, end) = if key.span > 0 {
                (key.index, key.index.saturating_add(key.span))
            } else {
                let size = if key.small > 0 {
                    key.small as u64
                } else {
                    self.config.block_size as u64
                };
                let start = key.index.saturating_mul(size);
                (start, start.saturating_add(size).min(key.len))
            };
            if ranges.iter().any(|r| r.start <= start && end <= r.end) {
                doomed.push(key);
            }
        }
        let mut freed = 0;
        for key in doomed {
            if let Some(bytes) = self.memory.remove(&*key) {
                freed += bytes.len() as u64;
            }
        }
        self.memory.run_pending_tasks();
        freed
    }
    pub(crate) fn memory_weighted_bytes(&self) -> u64 {
        self.memory.run_pending_tasks();
        self.memory.weighted_size()
    }
    pub(crate) async fn open(config: CacheConfig) -> Result<Self, Error> {
        if config.block_size == 0
            || config.block_size > u32::MAX as usize
            || config.fetch_concurrency == 0
            || config.prefetch_concurrency == 0
            || config.fetch_concurrency > Semaphore::MAX_PERMITS
            || config.prefetch_concurrency > Semaphore::MAX_PERMITS
            || config.max_coalesce_blocks == 0
            || config
                .block_size
                .checked_mul(config.max_coalesce_blocks)
                .is_none()
        {
            return Err(Error::Config("invalid cache block size or concurrency"));
        }
        let disk = if let Some(dir) = config.disk_dir.clone().filter(|_| config.disk_bytes > 0) {
            let namespace = config.namespace.clone().ok_or(Error::Config(
                "disk cache requires a stable backend namespace",
            ))?;
            let budget = config.disk_bytes;
            Some(Arc::new(Mutex::new(
                tokio::task::spawn_blocking(move || Disk::open(&dir, &namespace, budget))
                    .await
                    .map_err(|_| Error::Config("disk cache initialization task failed"))??,
            )))
        } else {
            None
        };
        let memory = Cache::builder()
            .max_capacity(config.memory_bytes)
            .weigher(|_: &BlockKey, value: &Bytes| {
                (value.len() as u64 + MEMORY_ENTRY_OVERHEAD).min(u32::MAX as u64) as u32
            })
            .eviction_listener(|_, value: Bytes, cause| {
                metrics::gauge!("blowfish_cache_bytes", "tier" => "memory")
                    .decrement(value.len() as f64);
                if cause == moka::notification::RemovalCause::Size {
                    metrics::counter!("blowfish_cache_evictions_total", "tier" => "memory")
                        .increment(1);
                }
            })
            .build();
        Ok(Self {
            fetches: Semaphore::new(config.fetch_concurrency),
            foreground: Foreground::default(),
            background: Arc::new(Semaphore::new(1)),
            prefetches: Arc::new(Semaphore::new(config.prefetch_concurrency)),
            hedge: crate::hedge::Hedger::new(
                std::env::var("BF_HEDGE_BUDGET")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(config.hedge_budget),
            ),
            spills: Arc::default(),
            seen: Mutex::new(SeenBlocks::new()),
            mapped: std::sync::OnceLock::new(),
            config,
            memory,
            disk,
            layouts: Cache::new(16_384),
            layout_locks: Mutex::new(HashMap::new()),
            planning: AsyncMutex::new(Planning::default()),
        })
    }
    fn disk_key(&self, key: &BlockKey) -> String {
        digest(format!(
            "{}:{}:{}:{}:{}:{}{}",
            if key.small > 0 {
                key.small as usize
            } else {
                self.config.block_size
            },
            key.offset,
            key.len,
            key.index,
            key.path.len(),
            key.path,
            // Blocks keep their original names, so existing disk caches stay valid.
            if key.span > 0 {
                format!(":x{}", key.span)
            } else {
                String::new()
            }
        ))
    }
    /// Look up blocks in memory, then on disk, with no cache-wide lock held. Disk reads are
    /// split across blocking workers and run outside the disk index lock.
    async fn lookup_many(
        &self,
        wanted: &[(BlockKey, usize)],
        admit: bool,
    ) -> Vec<Option<(Bytes, Tier)>> {
        let mut found: Vec<Option<(Bytes, Tier)>> = wanted
            .iter()
            .map(|(key, _)| self.memory.get(key).map(|b| (b, Tier::Memory)))
            .collect();
        let Some(disk) = self.disk.clone() else {
            return found;
        };
        let missing: Vec<usize> = (0..found.len()).filter(|i| found[*i].is_none()).collect();
        if missing.is_empty() {
            return found;
        }
        let jobs: Vec<_> = missing
            .iter()
            .map(|&i| (i, self.disk_key(&wanted[i].0), wanted[i].1))
            .collect();
        let chunk = jobs.len().div_ceil(8).max(64);
        let mut tasks = Vec::new();
        for part in jobs.chunks(chunk) {
            let part = part.to_vec();
            let disk = disk.clone();
            tasks.push(tokio::task::spawn_blocking(move || {
                let paths: Vec<_> = {
                    let disk = disk.lock().unwrap();
                    part.iter().map(|(_, name, _)| disk.locate(name)).collect()
                };
                let mut out = Vec::with_capacity(part.len());
                let mut verdicts = Vec::new();
                for ((i, name, expected), path) in part.into_iter().zip(paths) {
                    let Some(path) = path else { continue };
                    let bytes = read_block(&path, expected);
                    verdicts.push((name, bytes.is_some()));
                    if let Some(bytes) = bytes {
                        out.push((i, bytes));
                    }
                }
                let mut disk = disk.lock().unwrap();
                for (name, ok) in verdicts {
                    disk.finish_read(&name, ok);
                }
                out
            }));
        }
        for task in tasks {
            for (i, bytes) in task.await.unwrap_or_default() {
                if admit {
                    self.insert_memory(wanted[i].0.clone(), bytes.clone());
                }
                found[i] = Some((bytes, Tier::Disk));
            }
        }
        found
    }
    /// Wait until every disk write started behind a read has finished.
    pub(crate) async fn flush(&self) {
        loop {
            let idle = self.spills.idle.notified();
            tokio::pin!(idle);
            idle.as_mut().enable();
            if self
                .spills
                .pending
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                return;
            }
            idle.await;
        }
    }
    /// Whether another disk write may start behind a read. On a cold cache the disk is slower
    /// than the network, and an unbounded backlog would hold every fetched block in memory. A
    /// skipped write only means that block is fetched again later.
    fn spill_has_room(&self) -> bool {
        const MAX_SPILLS: usize = 16;
        self.disk.is_some()
            && self
                .spills
                .pending
                .load(std::sync::atomic::Ordering::SeqCst)
                < MAX_SPILLS
    }
    /// Write fetched values to the disk tier behind the read: a block-by-block write that the
    /// read awaited cost about a millisecond per 4 KB block, which made a cold 2 MB read take
    /// half a second after the network transfer had finished.
    fn spill_to_disk(&self, mut spill: Vec<(String, Bytes)>, warming: bool) {
        // A block earns its disk write on its second fetch: a cold pass that never reads a
        // block again writes nothing for it. A warming read is asked for to be read later.
        if !warming {
            let mut seen = self.seen.lock().expect("seen-block filter lock");
            spill.retain(|(name, _)| seen.touch(name));
        }
        let Some(disk) = self.disk.clone().filter(|_| !spill.is_empty()) else {
            return;
        };
        let spills = self.spills.clone();
        spills
            .pending
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Counts the spill as finished however the task ends, a panic included.
        struct Pending(Arc<Spills>);
        impl Drop for Pending {
            fn drop(&mut self) {
                self.0
                    .pending
                    .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                self.0.idle.notify_waiters();
            }
        }
        let _pending = Pending(spills);
        tokio::task::spawn_blocking(move || {
            // Declared first, so it drops last: `flush` must not return while this task still
            // holds the disk index, or a dropped cache's gauge would lag behind `flush`.
            let _pending = _pending;
            let disk = disk;
            // Hold the index lock only to reserve and to publish, one block at a time: file
            // creation and writes run outside it, so the next read wave's lookups never
            // queue behind a fill, and in-flight bytes never pass the budget. A full or damaged
            // cache never makes source-of-truth reads fail.
            for (name, value) in spill {
                let Some(r) = disk.lock().unwrap().reserve(&name, value.len()) else {
                    continue;
                };
                let ok = r.write(&value).is_ok();
                disk.lock().unwrap().commit(r, ok);
            }
        });
    }
    fn insert_memory(&self, key: BlockKey, value: Bytes) {
        if value.len() as u64 > self.config.memory_bytes || self.config.memory_bytes == 0 {
            return;
        }
        // The planner and single-flight reservations guarantee one insertion per block.
        metrics::gauge!("blowfish_cache_bytes", "tier" => "memory").increment(value.len() as f64);
        self.memory.insert(key, value);
    }
}
impl Drop for RangeCache {
    fn drop(&mut self) {
        self.memory.invalidate_all();
        self.memory.run_pending_tasks();
    }
}

/// A reader over one immutable object's logical bytes (portable retry headers are hidden).
#[derive(Clone)]
pub struct RangeReader {
    storage: Storage,
    key: String,
    path: Arc<str>,
    layout: Layout,
    /// Whether blocks this reader fetches (or promotes from disk) enter the memory and disk caches.
    admit: bool,
    /// Blocks this reader fetches go to the disk cache only, whether or not they were fetched
    /// before, and never enter memory (see [`RangeReader::warm_disk`]).
    warm: bool,
    /// Small-block size for sparse reads (see [`RangeReader::sparse`]), or 0.
    small: u32,
    /// Scattered access, independent of the block size used by non-mapped backends.
    random: bool,
}
impl RangeReader {
    /// A reader that still uses cached blocks but admits none of its own: for one-pass scans
    /// (compaction, recluster) that would otherwise evict the working set of queries.
    pub fn bypass_cache(mut self) -> Self {
        self.admit = false;
        self
    }
    /// A reader that writes what it fetches to the disk cache, and only there: it admits nothing
    /// to memory, promotes nothing from disk, and skips the second-fetch rule (a block earns its
    /// disk write on its second fetch otherwise). For warming the disk tier ahead of the queries
    /// that will read these blocks, without growing the process. With no disk tier it is a
    /// reader that bypasses the caches.
    pub fn warm_disk(mut self) -> Self {
        self.admit = false;
        self.warm = true;
        self
    }
    /// A reader that caches in small blocks of `block_size` bytes (rounded up to a power of
    /// two, at most the configured block size) instead of the configured block size. For
    /// scattered small reads, such as a rerank's few dozen 2 KB vectors spread over a
    /// gigabyte: a miss then fetches and caches 16 KB instead of 1 MB. Small blocks are cached
    /// apart from full ones, so use it only for reads that are sparse in their object.
    pub fn sparse(mut self, block_size: usize) -> Self {
        self.random = true;
        let full = self.storage.0.cache.config.block_size;
        let size = block_size.max(512).next_power_of_two();
        self.small = if size >= full { 0 } else { size as u32 };
        self
    }
    /// A reader for scattered rows of `unit` bytes (a rerank's vectors): blocks of `unit` rounded
    /// up to a power of two, so a row spans at most two of them and the cache holds a row, not the
    /// kilobytes around it. A cache configured with blocks no larger than a sparse block keeps
    /// them, as [`RangeReader::sparse`] does.
    pub fn rows(self, unit: usize) -> Self {
        if self.storage.0.cache.config.block_size <= SPARSE_BLOCK_BYTES {
            return self.sparse(SPARSE_BLOCK_BYTES);
        }
        self.sparse(unit.next_power_of_two())
    }
    /// A reader for a text index file (`.bft`): blocks four times the configured size (1 MiB by
    /// default). A cold BM25 query reads each query term's dictionary entry and posting list,
    /// a few KiB each, scattered over the file, and its latency is the count of round trips,
    /// not the bytes: a bigger block puts more of the next queries' terms (lexicographic
    /// neighbors share blocks) in a GET already paid for. On the 1M MS MARCO fixture in-region,
    /// 1 MiB blocks cut the GETs of 100 cold queries from 650 to 266 for 8 percent more cached
    /// bytes, and the cold p50 went from 30 to 11 ms. Four times, not a fixed size, so a cache
    /// configured with small blocks keeps its ratio. One GET still covers at most the bytes it
    /// would at the configured size, and these blocks are cached apart from the configured ones.
    pub fn text_blocks(mut self) -> Self {
        let full = self.storage.0.cache.config.block_size;
        let size = (full * 4).next_power_of_two().min(1 << 30);
        self.small = if size == full { 0 } else { size as u32 };
        self
    }
    fn block_size(&self) -> u64 {
        if self.small > 0 {
            self.small as u64
        } else {
            self.storage.0.cache.config.block_size as u64
        }
    }
    /// Blocks one GET may cover. A sparse reader's blocks smaller than [`SPARSE_BLOCK_BYTES`]
    /// cover the bytes that many sparse blocks do, so a read in row-sized blocks makes as many
    /// requests as the same read did in sparse blocks. The configured block size is never scaled.
    fn max_coalesce_blocks(&self) -> u64 {
        let blocks = self.storage.0.cache.config.max_coalesce_blocks as u64;
        let full = self.storage.0.cache.config.block_size as u64;
        match self.small {
            0 => blocks,
            small if u64::from(small) > full => (blocks * full / u64::from(small)).max(1),
            small => blocks * (SPARSE_BLOCK_BYTES as u64 / u64::from(small)).max(1),
        }
    }
    /// Logical object length, excluding the retry header.
    pub fn len(&self) -> u64 {
        self.layout.len
    }
    /// Whether the object has no logical bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Whether a valid logical range is already in the memory tier: cached whole by an exact
    /// read, or covered by cached blocks.
    /// This advisory check performs no I/O, and concurrent eviction may change the answer.
    pub fn is_memory_resident(&self, range: Range<u64>) -> bool {
        if range.start > range.end || range.end > self.len() {
            return false;
        }
        range.is_empty()
            || self
                .storage
                .0
                .cache
                .memory
                .contains_key(&self.exact_key(&range))
            || self.is_blocks_resident(range)
    }
    /// Whether every block of a valid, nonempty-or-empty logical range is in the memory tier.
    fn is_blocks_resident(&self, range: Range<u64>) -> bool {
        if range.is_empty() {
            return true;
        }
        let size = self.block_size();
        (range.start / size..=(range.end - 1) / size).all(|index| {
            self.storage
                .0
                .cache
                .memory
                .contains_key(&self.block_key(index))
        })
    }
    /// Read one exact half-open range.
    pub async fn read(&self, range: Range<u64>) -> Result<Bytes, Error> {
        self.read_with_stats(range, &CacheStats::default()).await
    }
    /// Copy one exact range directly from object storage for background provisioning.
    /// This uses the shared fetch limit, hides portable headers, checks response length,
    /// and neither consults nor fills the block caches. It issues no hedge requests.
    /// Callers copying several objects must also bound their own buffered payloads.
    pub async fn read_direct(&self, range: Range<u64>) -> Result<Bytes, Error> {
        if range.is_empty() && range.start <= range.end && range.end <= self.len() {
            return Ok(Bytes::new());
        }
        Ok(self.read_direct_identified(range).await?.0)
    }
    /// [`RangeReader::read_direct`] that also returns the identity of the object the same
    /// response was served from (its `ETag` or version, and physical length), with no HEAD.
    /// A single response is served from one object generation, so the returned identity
    /// covers every returned byte. The range must be nonempty.
    pub async fn read_direct_identified(
        &self,
        range: Range<u64>,
    ) -> Result<(Bytes, crate::ObjectIdentity), Error> {
        self.read_direct_inner(range, true).await
    }
    /// [`RangeReader::read_direct`] that never yields to queries: for provisioning the bytes
    /// a query is about to need (an ANN tier's routing and codes), where the copy is the
    /// foreground's own fastest path. It still shares the store-wide fetch limit.
    pub async fn read_direct_urgent(&self, range: Range<u64>) -> Result<Bytes, Error> {
        if range.is_empty() && range.start <= range.end && range.end <= self.len() {
            return Ok(Bytes::new());
        }
        Ok(self.read_direct_inner(range, false).await?.0)
    }
    async fn read_direct_inner(
        &self,
        range: Range<u64>,
        paced: bool,
    ) -> Result<(Bytes, crate::ObjectIdentity), Error> {
        use object_store::{GetOptions, GetRange, ObjectStore};
        if range.start >= range.end || range.end > self.len() {
            return Err(Error::Config("invalid object range"));
        }
        let cache = &self.storage.0.cache;
        // Yield to queries: while a foreground read is active, background provisioning reads
        // go one at a time (a quarter of its usual four), so it still finishes under steady
        // load. With no query reading, it runs at full speed.
        let _paced = if paced && cache.foreground.busy() {
            Some(
                cache
                    .background
                    .clone()
                    .acquire_owned()
                    .await
                    .expect("cache semaphore stays open"),
            )
        } else {
            None
        };
        let _permit = cache
            .fetches
            .acquire()
            .await
            .expect("cache semaphore stays open");
        let result = self
            .storage
            .0
            .backend
            .get_opts(
                &self.storage.path(&self.key),
                GetOptions::new().with_range(Some(GetRange::Bounded(
                    range.start + self.layout.offset..range.end + self.layout.offset,
                ))),
            )
            .await?;
        let identity = crate::ObjectIdentity {
            size: result.meta.size,
            etag: result.meta.e_tag.clone(),
            version: result.meta.version.clone(),
        };
        let bytes = result.bytes().await?;
        if bytes.len() as u64 != range.end - range.start {
            return Err(Error::Config("short object-store range response"));
        }
        Ok((bytes, identity))
    }
    /// Read one range and charge the provided query accumulator.
    pub async fn read_with_stats(
        &self,
        range: Range<u64>,
        stats: &CacheStats,
    ) -> Result<Bytes, Error> {
        Ok(self.read_batch_with_stats(&[range], stats).await?.remove(0))
    }
    /// Read ranges in input order, coalescing missing blocks across the entire batch.
    pub async fn read_batch(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>, Error> {
        self.read_batch_with_stats(ranges, &CacheStats::default())
            .await
    }
    /// Read a batch with query accounting and a shared, store-wide I/O concurrency limit.
    pub async fn read_batch_with_stats(
        &self,
        ranges: &[Range<u64>],
        stats: &CacheStats,
    ) -> Result<Vec<Bytes>, Error> {
        self.read_batch_inner(ranges, stats, None).await
    }
    /// Read ranges that are cached and fetched exactly as asked, not in whole blocks.
    ///
    /// For a scan whose ranges are known and scattered (a cold leaf scan: thousands of 70 KB
    /// ranges over a multi-gigabyte object), whole-block fetches read about a third more bytes
    /// than the ranges hold. Each missing range is fetched alone, or merged with its neighbors
    /// when the gap between them is at most `gap` bytes and the merged read stays within `max`
    /// bytes (the gap bytes are dropped). Every range is cached under its own exact span, in
    /// memory and on disk like a block, so a repeat of the same read is a hit however the ranges
    /// merged, and concurrent reads of one range share one request. A range whose blocks are
    /// all in memory (read earlier by block readers) is served from them.
    pub async fn read_exact_batch_with_stats(
        &self,
        ranges: &[Range<u64>],
        gap: u64,
        max: u64,
        stats: &CacheStats,
    ) -> Result<Vec<Bytes>, Error> {
        self.read_exact_batch_inner(ranges, gap, max, stats, None)
            .await
    }
    /// [`RangeReader::read_exact_batch_with_stats`], signaling once its misses are reserved, so
    /// that readers started after the signal share those requests (see
    /// [`RangeReader::read_batch_notifying`]). Keep this future alive until the reads finish.
    pub async fn read_exact_batch_notifying(
        &self,
        ranges: &[Range<u64>],
        gap: u64,
        max: u64,
        stats: &CacheStats,
        ready: tokio::sync::oneshot::Sender<()>,
    ) -> Result<Vec<Bytes>, Error> {
        self.read_exact_batch_inner(ranges, gap, max, stats, Some(ready))
            .await
    }
    async fn read_exact_batch_inner(
        &self,
        ranges: &[Range<u64>],
        gap: u64,
        max: u64,
        stats: &CacheStats,
        mut ready: Option<tokio::sync::oneshot::Sender<()>>,
    ) -> Result<Vec<Bytes>, Error> {
        let cache = &self.storage.0.cache;
        if cache.mapped.get().is_some() {
            return self.read_batch_inner(ranges, stats, ready).await;
        }
        let mut distinct = BTreeMap::<(u64, u64), usize>::new();
        for range in ranges {
            if range.start > range.end || range.end > self.len() {
                return Err(Error::Config("invalid object range"));
            }
            if !range.is_empty() {
                distinct.insert((range.start, range.end), 0);
            }
        }
        for (position, slot) in distinct.values_mut().enumerate() {
            *slot = position;
        }
        let spans: Vec<Range<u64>> = distinct.keys().map(|&(s, e)| s..e).collect();
        let wanted: Vec<_> = spans
            .iter()
            .map(|r| (self.exact_key(r), (r.end - r.start) as usize))
            .collect();
        let looked_up = cache.lookup_many(&wanted, self.admit).await;
        let mut pieces: Vec<Option<Bytes>> = vec![None; spans.len()];
        let (mut memory, mut disk, mut memory_pieces, mut disk_pieces) = (0, 0, 0, 0);
        let mut unresolved = Vec::new();
        for (i, found) in looked_up.into_iter().enumerate() {
            let weight = spans[i].end - spans[i].start;
            match found {
                Some((bytes, Tier::Memory)) => {
                    memory += weight;
                    memory_pieces += 1;
                    pieces[i] = Some(bytes);
                }
                Some((bytes, _)) => {
                    disk += weight;
                    disk_pieces += 1;
                    pieces[i] = Some(bytes);
                }
                None => unresolved.push(i),
            }
        }
        stats.record_many(Tier::Memory, memory, memory_pieces);
        stats.record_many(Tier::Disk, disk, disk_pieces);
        // Ranges that block readers already hold in memory cost nothing to serve from there.
        let (resident, unresolved): (Vec<usize>, Vec<usize>) = unresolved
            .into_iter()
            .partition(|&i| self.is_blocks_resident(spans[i].clone()));
        let mut pending = Vec::<(usize, Arc<Flight>)>::new();
        if !unresolved.is_empty() {
            // Serialize only the reservation of missing ranges, as block reads do: the re-check
            // under the lock closes races with fetches that finished since the lookup.
            let mut planning = cache.planning.lock().await;
            planning.flights.retain(|_, weak| weak.strong_count() > 0);
            let mut missing = Vec::new();
            for i in unresolved {
                let key = self.exact_key(&spans[i]);
                let weight = spans[i].end - spans[i].start;
                if let Some(bytes) = cache.memory.get(&key) {
                    stats.record(Tier::Memory, weight);
                    pieces[i] = Some(bytes);
                    continue;
                }
                stats.record(Tier::Miss, weight);
                if let Some(flight) = planning.flights.get(&key).and_then(Weak::upgrade) {
                    pending.push((i, flight));
                } else {
                    missing.push(i);
                }
            }
            // `missing` is in start order (the map's key order). Merge, then fetch each group.
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for i in missing {
                match groups.last_mut() {
                    Some(group)
                        if {
                            let first = spans[group[0]].start;
                            let end = group.iter().map(|&j| spans[j].end).max().unwrap_or(0);
                            spans[i].start <= end.saturating_add(gap)
                                && spans[i].end.max(end) - first <= max
                        } =>
                    {
                        group.push(i);
                    }
                    _ => groups.push(vec![i]),
                }
            }
            for group in groups {
                let reader = self.clone();
                let group_spans: Vec<Range<u64>> =
                    group.iter().map(|&i| spans[i].clone()).collect();
                let fetch =
                    Group::new(async move { reader.fetch_exact_group(group_spans).await }.boxed());
                for (position, &i) in group.iter().enumerate() {
                    let flight = Arc::new(Flight {
                        group: fetch.clone(),
                        position,
                    });
                    planning
                        .flights
                        .insert(self.exact_key(&spans[i]), Arc::downgrade(&flight));
                    pending.push((i, flight));
                }
            }
            drop(planning);
        }
        if let Some(ready) = ready.take() {
            let _ = ready.send(());
        }
        // Resident reads and flights are awaited together: a flight left unpolled while this
        // reader waits on the block path could be the only thing driving a group that holds a
        // fetch permit (see `read_batch_inner`).
        let from_blocks: Vec<_> = resident.iter().map(|&i| spans[i].clone()).collect();
        let (resident_bytes, fetched) = futures::future::try_join(
            async {
                if from_blocks.is_empty() {
                    Ok(Vec::new())
                } else {
                    self.read_batch_with_stats(&from_blocks, stats).await
                }
            },
            futures::future::try_join_all(pending.into_iter().map(|(i, flight)| async move {
                let bytes = flight.wait().await?;
                Ok::<_, Error>((i, bytes))
            })),
        )
        .await?;
        for (i, bytes) in resident.into_iter().zip(resident_bytes) {
            pieces[i] = Some(bytes);
        }
        for (i, bytes) in fetched {
            pieces[i] = Some(bytes);
        }
        Ok(ranges
            .iter()
            .map(|range| {
                if range.is_empty() {
                    Bytes::new()
                } else {
                    pieces[distinct[&(range.start, range.end)]]
                        .clone()
                        .expect("every distinct range was read")
                }
            })
            .collect())
    }
    /// One merged read covering `spans` (sorted by start), cut into the pieces it was asked
    /// for, which are cached and spilled like blocks.
    async fn fetch_exact_group(
        &self,
        spans: Vec<Range<u64>>,
    ) -> Result<Arc<Vec<Bytes>>, Arc<Error>> {
        let cache = &self.storage.0.cache;
        let from = spans[0].start;
        let to = spans.iter().map(|r| r.end).max().unwrap_or(from);
        let _permit = cache.foreground_slot().await;
        let bytes = cache
            .hedge
            .get_range(
                &self.storage.0.backend,
                &self.storage.path(&self.key),
                from + self.layout.offset..to + self.layout.offset,
            )
            .await
            .map_err(|e| Arc::new(Error::from(e)))?;
        if bytes.len() as u64 != to - from {
            return Err(Arc::new(Error::Config("short object-store range response")));
        }
        // A piece that the cache keeps must not pin the rest of its read, so it is copied out;
        // a piece that is the whole read, or that no cache keeps, shares the response buffer.
        let keep_apart = self.admit && spans.len() > 1;
        let spilling = (self.admit || self.warm) && cache.spill_has_room();
        let mut spill = Vec::new();
        let mut out = Vec::with_capacity(spans.len());
        for span in &spans {
            let (begin, end) = ((span.start - from) as usize, (span.end - from) as usize);
            let value = if keep_apart {
                Bytes::copy_from_slice(&bytes[begin..end])
            } else {
                bytes.slice(begin..end)
            };
            let key = self.exact_key(span);
            if spilling {
                spill.push((cache.disk_key(&key), value.clone()));
            }
            if self.admit {
                cache.insert_memory(key, value.clone());
            }
            out.push(value);
        }
        cache.spill_to_disk(spill, self.warm);
        cache.memory.run_pending_tasks();
        Ok(Arc::new(out))
    }
    /// Read a coalesced batch, signaling once its misses are reserved. Readers started after
    /// the signal share those requests and may finish before the whole batch does. Input
    /// range order prioritizes newly reserved reads. Keep this future alive until they finish.
    pub async fn read_batch_notifying(
        &self,
        ranges: &[Range<u64>],
        stats: &CacheStats,
        ready: tokio::sync::oneshot::Sender<()>,
    ) -> Result<Vec<Bytes>, Error> {
        self.read_batch_inner(ranges, stats, Some(ready)).await
    }
    async fn read_batch_inner(
        &self,
        ranges: &[Range<u64>],
        stats: &CacheStats,
        mut ready: Option<tokio::sync::oneshot::Sender<()>>,
    ) -> Result<Vec<Bytes>, Error> {
        if let Some(mapped) = self.storage.0.cache.mapped.get() {
            for range in ranges {
                if range.start > range.end || range.end > self.len() {
                    return Err(Error::Config("invalid object range"));
                }
            }
            let bytes = ranges.iter().map(|range| range.end - range.start).sum();
            stats.record_many(
                Tier::Miss,
                bytes,
                ranges.iter().filter(|range| !range.is_empty()).count() as u64,
            );
            let result = mapped.read(
                &self.storage.path(&self.key),
                self.len() + self.layout.offset,
                self.layout.offset,
                ranges,
                self.admit,
                self.random,
            );
            if let Some(ready) = ready.take() {
                let _ = ready.send(());
            }
            return result;
        }
        let prioritized = ready.is_some();
        let mut priorities = BTreeMap::new();
        let cache = &self.storage.0.cache;
        let size = self.block_size();
        let mut requested = BTreeMap::<u64, u64>::new();
        for (priority, range) in ranges.iter().enumerate() {
            if range.start > range.end || range.end > self.len() {
                return Err(Error::Config("invalid object range"));
            }
            if range.is_empty() {
                continue;
            }
            for index in range.start / size..=(range.end - 1) / size {
                if prioritized {
                    priorities.entry(index).or_insert(priority);
                }
                *requested.entry(index).or_default() +=
                    range.end.min((index * size).saturating_add(size))
                        - range.start.max(index * size);
            }
        }
        // Cache lookups (memory, then disk) run without the planning lock.
        let wanted: Vec<_> = requested
            .keys()
            .map(|&index| {
                let expected = (self.len() - index * size).min(size) as usize;
                (self.block_key(index), expected)
            })
            .collect();
        let lookup_start = crate::observed::trace_reads().then(std::time::Instant::now);
        let looked_up = cache.lookup_many(&wanted, self.admit).await;
        if let Some(start) = lookup_start {
            eprintln!(
                "TRACE_CACHE lookup_us={} blocks={} end_us={}",
                start.elapsed().as_micros(),
                wanted.len(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_micros())
            );
        }
        let mut blocks = BTreeMap::<u64, Bytes>::new();
        let mut unresolved = Vec::new();
        let (mut memory, mut disk, mut memory_blocks, mut disk_blocks) = (0, 0, 0, 0);
        for ((index, weight), found) in requested.iter().zip(looked_up) {
            match found {
                Some((bytes, Tier::Memory)) => {
                    memory += weight;
                    memory_blocks += 1;
                    blocks.insert(*index, bytes);
                }
                Some((bytes, _)) => {
                    disk += weight;
                    disk_blocks += 1;
                    blocks.insert(*index, bytes);
                }
                None => unresolved.push((*index, *weight)),
            }
        }
        stats.record_many(Tier::Memory, memory, memory_blocks);
        stats.record_many(Tier::Disk, disk, disk_blocks);
        // Serialize only the reservation of missing blocks, not network or disk I/O. The
        // re-check under the lock closes races with fetches that finished since the lookup.
        // A batch that the caches answered whole never takes the lock: it is one lock for the
        // whole store, and warm queries issue dozens of batches each.
        if !unresolved.is_empty() {
            let mut planning = cache.planning.lock().await;
            planning.flights.retain(|_, weak| weak.strong_count() > 0);
            let mut pending = Vec::<(u64, Arc<Flight>)>::new();
            let mut missing = Vec::new();
            for (index, weight) in unresolved {
                let key = self.block_key(index);
                if let Some(bytes) = cache.memory.get(&key) {
                    stats.record(Tier::Memory, weight);
                    blocks.insert(index, bytes);
                    continue;
                }
                stats.record(Tier::Miss, weight);
                if let Some(flight) = planning.flights.get(&key).and_then(Weak::upgrade) {
                    pending.push((index, flight));
                } else {
                    missing.push(index);
                }
            }
            let mut start = 0;
            while start < missing.len() {
                let mut end = start + 1;
                let gap = cache.config.coalesce_gap_blocks as u64;
                while end < missing.len()
                    && (missing[end] - missing[start]) < self.max_coalesce_blocks()
                    && missing[end] <= missing[end - 1] + 1 + gap
                {
                    end += 1;
                }
                let indices = missing[start..end].to_vec();
                let reader = self.clone();
                let admit = self.admit;
                let warm = self.warm;
                let first = indices[0];
                let last = *indices.last().unwrap();
                let group = async move {
                    let cache = &reader.storage.0.cache;
                    let queued = std::time::Instant::now();
                    let _permit = cache.foreground_slot().await;
                    if crate::observed::trace_reads() {
                        eprintln!(
                            "TRACE_SLOT wait_us={} end_us={}",
                            queued.elapsed().as_micros(),
                            std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .map_or(0, |d| d.as_micros())
                        );
                    }
                    let from = first * size;
                    let to = (last * size).saturating_add(size).min(reader.len());
                    let bytes = cache
                        .hedge
                        .get_range(
                            &reader.storage.0.backend,
                            &reader.storage.path(&reader.key),
                            from + reader.layout.offset..to + reader.layout.offset,
                        )
                        .await
                        .map_err(|e| Arc::new(Error::from(e)))?;
                    if bytes.len() as u64 != to - from {
                        return Err(Arc::new(Error::Config("short object-store range response")));
                    }
                    let mut values = Vec::with_capacity(indices.len());
                    // At most MAX_SPILLS disk writes wait at once (see `spill_has_room`).
                    let spilling = (admit || warm) && cache.spill_has_room();
                    let mut spill = Vec::new();
                    let keep_apart = (admit || warm) && indices.len() > 1;
                    for index in indices {
                        let begin = ((index - first) * size) as usize;
                        let end = bytes.len().min(begin + size as usize);
                        // A block that the cache keeps must not pin the other blocks of its GET, so
                        // it is copied out; a block that is the whole response, or that no cache
                        // keeps, shares the response buffer instead.
                        let value = if keep_apart {
                            Bytes::copy_from_slice(&bytes[begin..end])
                        } else {
                            bytes.slice(begin..end)
                        };
                        let key = reader.block_key(index);
                        if spilling {
                            spill.push((cache.disk_key(&key), value.clone()));
                        }
                        if admit {
                            cache.insert_memory(key, value.clone());
                        }
                        values.push(value);
                    }
                    cache.spill_to_disk(spill, warm);
                    // Apply pending evictions once per coalesced fetch, so memory stays within
                    // budget without paying for maintenance on every block.
                    cache.memory.run_pending_tasks();
                    Ok::<_, Arc<Error>>(Arc::new(values))
                }
                .boxed();
                let group = Group::new(group);
                for (position, index) in missing[start..end].iter().copied().enumerate() {
                    let flight = Arc::new(Flight {
                        group: group.clone(),
                        position,
                    });
                    planning
                        .flights
                        .insert(self.block_key(index), Arc::downgrade(&flight));
                    pending.push((index, flight));
                }
                start = end;
            }
            drop(planning);
            if prioritized {
                pending.sort_unstable_by_key(|(index, _)| priorities[index]);
            }
            if let Some(ready) = ready.take() {
                let _ = ready.send(());
            }
            // Poll every waiter, in priority order. A group fetch runs only while a holder polls
            // one of its flights, and it holds a fetch permit once started: a holder that left a
            // waiter unpolled (a bounded buffer) could be the only one able to finish a group
            // whose first reader was dropped, and the permit it holds would starve the waiters
            // that are polled. The semaphore still limits the GETs actually in flight.
            let waiters = pending.len().max(1);
            let fetched: Vec<_> = stream::iter(pending)
                .map(|(index, flight)| async move {
                    let bytes = flight.wait().await?;
                    Ok::<_, Error>((index, bytes))
                })
                .buffer_unordered(waiters)
                .try_collect()
                .await?;
            blocks.extend(fetched);
        }
        if let Some(ready) = ready.take() {
            let _ = ready.send(());
        }
        ranges
            .iter()
            .map(|range| {
                if range.is_empty() {
                    return Ok(Bytes::new());
                }
                let first = range.start / size;
                let last = (range.end - 1) / size;
                if first == last {
                    return Ok(blocks[&first].slice(
                        (range.start % size) as usize..((range.end - first * size) as usize),
                    ));
                }
                let len = usize::try_from(range.end - range.start)
                    .map_err(|_| Error::Config("range exceeds address space"))?;
                let mut out = BytesMut::with_capacity(len);
                for index in first..=last {
                    let begin = range.start.saturating_sub(index * size) as usize;
                    let end = (range.end - index * size).min(blocks[&index].len() as u64) as usize;
                    out.extend_from_slice(&blocks[&index][begin..end]);
                }
                Ok(out.freeze())
            })
            .collect()
    }
    fn block_key(&self, index: u64) -> BlockKey {
        BlockKey {
            path: self.path.clone(),
            index,
            offset: self.layout.offset,
            len: self.layout.len,
            small: self.small,
            span: 0,
        }
    }
    fn exact_key(&self, range: &Range<u64>) -> BlockKey {
        BlockKey {
            index: range.start,
            span: range.end - range.start,
            small: 0,
            ..self.block_key(0)
        }
    }
}
impl Storage {
    /// Open an immutable object, caching positive HEAD and header-layout results.
    /// Missing objects are never cached, so new WAL slots become visible immediately.
    pub async fn range_reader(&self, key: &str) -> Result<RangeReader, Error> {
        let cache = &self.0.cache;
        let ckey = self.cache_key(key);
        let lock = {
            let mut locks = cache.layout_locks.lock().unwrap();
            locks.retain(|_, weak| weak.strong_count() > 0);
            match locks.get(&ckey).and_then(Weak::upgrade) {
                Some(lock) => lock,
                None => {
                    let lock = Arc::new(AsyncMutex::new(()));
                    locks.insert(ckey.clone(), Arc::downgrade(&lock));
                    lock
                }
            }
        };
        let _guard = lock.lock().await;
        let layout = if let Some(layout) = cache.layouts.get(&ckey) {
            layout
        } else {
            let path = self.path(key);
            let _permit = cache.foreground_slot().await;
            let meta = self.0.backend.head(&path).await?;
            let offset = if meta.size >= HEADER as u64 {
                let prefix = self.0.backend.get_range(&path, 0..HEADER as u64).await?;
                if prefix.len() != HEADER {
                    return Err(Error::Config("short object-store header response"));
                }
                if prefix.starts_with(MAGIC) {
                    HEADER as u64
                } else {
                    0
                }
            } else {
                0
            };
            let layout = Layout {
                len: meta.size - offset,
                offset,
            };
            cache.layouts.insert(ckey.clone(), layout);
            layout
        };
        Ok(RangeReader {
            storage: self.clone(),
            key: key.to_owned(),
            path: self.path(key).to_string().into(),
            layout,
            admit: true,
            warm: false,
            small: 0,
            random: false,
        })
    }
    /// Open an immutable object without HEAD or header probing. The caller supplies the
    /// logical length and whether the physical object has blowfish's portable retry header.
    pub fn range_reader_with_length(
        &self,
        key: &str,
        len: u64,
        has_header: bool,
    ) -> Result<RangeReader, Error> {
        let offset = if has_header { HEADER as u64 } else { 0 };
        len.checked_add(offset)
            .ok_or(Error::Config("object length overflow"))?;
        Ok(RangeReader {
            storage: self.clone(),
            key: key.to_owned(),
            path: self.path(key).to_string().into(),
            layout: Layout { len, offset },
            admit: true,
            warm: false,
            small: 0,
            random: false,
        })
    }
    /// Cached whole-object read for immutable objects, sharing the range cache and single-flight.
    /// Use `get` for mutable system objects. Prefer range reads for large index objects.
    pub async fn get_cached(&self, key: &str) -> Result<Bytes, Error> {
        self.get_cached_with_stats(key, &CacheStats::default())
            .await
    }
    /// Cached whole-object read charged to a query accumulator.
    pub async fn get_cached_with_stats(
        &self,
        key: &str,
        stats: &CacheStats,
    ) -> Result<Bytes, Error> {
        let reader = self.range_reader(key).await?;
        reader.read_with_stats(0..reader.len(), stats).await
    }
    /// Schedule a background warming hint. Excess concurrent hints return `PrefetchBusy`.
    /// The returned handle reports errors; dropping it leaves the warming task running.
    pub fn prefetch(
        &self,
        key: &str,
        ranges: Vec<Range<u64>>,
    ) -> Result<tokio::task::JoinHandle<Result<(), Error>>, Error> {
        let permit = self
            .0
            .cache
            .prefetches
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::PrefetchBusy)?;
        let storage = self.clone();
        let key = key.to_owned();
        Ok(tokio::spawn(async move {
            let _permit = permit;
            let reader = storage.range_reader(&key).await?;
            // Process bounded chunks without retaining the whole warmed object in memory.
            let size = storage.0.cache.config.block_size as u64;
            let chunk = size * storage.0.cache.config.max_coalesce_blocks as u64;
            for range in &ranges {
                if range.start > range.end || range.end > reader.len() {
                    return Err(Error::Config("invalid object range"));
                }
            }
            for range in ranges {
                let mut pos = range.start;
                while pos < range.end {
                    let end = pos.saturating_add(chunk).min(range.end);
                    reader.read(pos..end).await?;
                    pos = end;
                }
            }
            Ok(())
        }))
    }
}

#[cfg(test)]
mod group_tests {
    use super::*;
    use std::{future::Future, sync::atomic::AtomicUsize, task::Poll, time::Duration};

    /// The race that `futures::future::Shared` loses: a waiter registers while another waiter
    /// is polling the inner future, the inner future's only wake goes to the poller, and the
    /// poller is dropped before it polls again. The registered waiter must still finish.
    #[test]
    fn a_waiter_that_registers_during_a_poll_survives_the_poller_being_dropped() {
        let polls = Arc::new(AtomicUsize::new(0));
        let (started, registered) = std::sync::mpsc::channel::<()>();
        let (go, proceed) = std::sync::mpsc::channel::<()>();
        let seen = polls.clone();
        let kept: Arc<Mutex<Option<std::task::Waker>>> = Arc::default();
        let kept_inner = kept.clone();
        let proceed = Mutex::new(proceed);
        let started = Mutex::new(Some(started));
        let inner: Fetch = std::future::poll_fn(move |cx| {
            if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                // The second waiter arrives and registers while this poll is still running;
                // the Notifier waker is kept to wake the inner future after the poller is gone.
                *kept_inner.lock().unwrap() = Some(cx.waker().clone());
                started.lock().unwrap().take().unwrap().send(()).unwrap();
                proceed
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
                Poll::Pending
            } else {
                Poll::Ready(Ok(Arc::new(vec![Bytes::from_static(b"done")])))
            }
        })
        .boxed();
        let group = Group::new(inner);
        let poller = std::thread::spawn({
            let group = group.clone();
            move || {
                let mut first = Box::pin(Waiting { group, key: None });
                let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                assert!(first.as_mut().poll(&mut cx).is_pending());
                // Dropped here without a second poll: the cancelled reader.
            }
        });
        registered.recv_timeout(Duration::from_secs(5)).unwrap();
        let waiter = std::thread::spawn({
            let group = group.clone();
            move || futures::executor::block_on(Waiting { group, key: None })
        });
        // Let the second waiter register and block behind the poll in progress.
        std::thread::sleep(Duration::from_millis(100));
        go.send(()).unwrap();
        poller.join().unwrap();
        // The inner future's wake (it was polled with the Notifier waker, which the dropped
        // poller never held) must reach the surviving waiter.
        kept.lock().unwrap().take().unwrap().wake();
        let (done, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(waiter.join().unwrap());
        });
        let pieces = result
            .recv_timeout(Duration::from_secs(5))
            .expect("the surviving waiter hung")
            .unwrap();
        assert_eq!(pieces[0], Bytes::from_static(b"done"));
    }

    /// An inner future that stores the Notifier waker it was polled with and is `Pending` for
    /// its first `pending` polls.
    fn scripted(
        pending: usize,
        stored: Arc<Mutex<Option<std::task::Waker>>>,
        polls: Arc<AtomicU64>,
    ) -> Fetch {
        std::future::poll_fn(move |cx| {
            *stored.lock().unwrap() = Some(cx.waker().clone());
            if (polls.fetch_add(1, Ordering::SeqCst) as usize) < pending {
                Poll::Pending
            } else {
                Poll::Ready(Ok(Arc::new(vec![Bytes::from_static(b"done")])))
            }
        })
        .boxed()
    }

    fn hook_wakes_at(
        group: &Group,
        at: &'static str,
        stored: Arc<Mutex<Option<std::task::Waker>>>,
    ) {
        let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        *group.hook.lock().unwrap() = Some(Arc::new(move |point: &str| {
            if point == at && !fired.swap(true, Ordering::SeqCst) {
                stored.lock().unwrap().clone().unwrap().wake_by_ref();
            }
        }));
    }

    /// A wake that lands between the poller's poll returning and its flag check, or after the
    /// check but before it unlocks, is not lost: the poller (whose own waker is a no-op here)
    /// polls again and finishes in the same call.
    #[test]
    fn a_wake_between_the_poll_and_the_flag_check_is_not_lost() {
        for at in ["after_poll", "before_unlock"] {
            let stored = Arc::new(Mutex::new(None));
            let polls = Arc::new(AtomicU64::new(0));
            let group = Group::new(scripted(1, stored.clone(), polls.clone()));
            hook_wakes_at(&group, at, stored);
            let mut waiting = Box::pin(Waiting { group, key: None });
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            // Before the unlock the wake is seen at once; after it, the poller asks to be
            // polled again (its waker is a no-op here, so poll by hand).
            let mut done = None;
            for _ in 0..3 {
                if let Poll::Ready(out) = waiting.as_mut().poll(&mut cx) {
                    done = Some(out);
                    break;
                }
            }
            match done {
                Some(Ok(pieces)) => assert_eq!(pieces[0], Bytes::from_static(b"done")),
                _ => panic!("{at}: lost the wake"),
            }
            assert_eq!(polls.load(Ordering::SeqCst), 2, "{at}");
        }
    }

    struct Counting(AtomicU64);
    impl std::task::Wake for Counting {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// While one waiter polls, a second returns `Pending` at once (it does not block) and is
    /// woken by the completion.
    #[test]
    fn a_second_waiter_does_not_block_behind_a_poll() {
        let stored = Arc::new(Mutex::new(None));
        let polls = Arc::new(AtomicU64::new(0));
        let group = Group::new(scripted(1, stored, polls));
        let counted = Arc::new(Counting(AtomicU64::new(0)));
        let waker = std::task::Waker::from(counted.clone());
        let second = Arc::new(Mutex::new(None));
        let (taken, observed) = (second.clone(), counted.clone());
        let inner_group = group.clone();
        // Poll the second waiter from inside the first one's poll (the lock is held).
        *group.hook.lock().unwrap() = Some(Arc::new(move |point: &str| {
            if point == "after_poll" && taken.lock().unwrap().is_none() {
                let mut other = Box::pin(Waiting {
                    group: inner_group.clone(),
                    key: None,
                });
                let mut cx = std::task::Context::from_waker(&waker);
                assert!(other.as_mut().poll(&mut cx).is_pending());
                assert_eq!(observed.0.load(Ordering::SeqCst), 0);
                *taken.lock().unwrap() = Some(other);
            }
        }));
        let mut first = Box::pin(Waiting {
            group: group.clone(),
            key: None,
        });
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(first.as_mut().poll(&mut cx).is_pending());
        *group.hook.lock().unwrap() = None;
        assert!(first.as_mut().poll(&mut cx).is_ready());
        assert!(
            counted.0.load(Ordering::SeqCst) >= 1,
            "the completion woke the second waiter"
        );
        let mut other = second.lock().unwrap().take().unwrap();
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(other.as_mut().poll(&mut cx).is_ready());
    }

    /// Polls `other` once with `waker` and keeps it in `keep`.
    fn poll_once(
        group: &Arc<Group>,
        waker: &std::task::Waker,
        keep: &Mutex<Option<std::pin::Pin<Box<Waiting>>>>,
    ) {
        let mut slot = keep.lock().unwrap();
        let other = slot.get_or_insert_with(|| {
            Box::pin(Waiting {
                group: group.clone(),
                key: None,
            })
        });
        assert!(
            other
                .as_mut()
                .poll(&mut std::task::Context::from_waker(waker))
                .is_pending()
        );
    }

    /// Lost-wakeup regression: the poller's wake is consumed by a waiter that fails `try_lock`,
    /// and the poller is cancelled before its re-poll. Dropping it must wake the other waiter.
    #[test]
    fn a_dropped_poller_hands_its_wake_to_the_waiter() {
        let stored = Arc::new(Mutex::new(None));
        let polls = Arc::new(AtomicU64::new(0));
        let group = Group::new(scripted(1, stored.clone(), polls));
        let counted = Arc::new(Counting(AtomicU64::new(0)));
        let waker = std::task::Waker::from(counted.clone());
        let late: Arc<Mutex<Option<std::pin::Pin<Box<Waiting>>>>> = Arc::default();
        let (inner_group, inner_late, inner_waker) = (group.clone(), late.clone(), waker.clone());
        let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        *group.hook.lock().unwrap() = Some(Arc::new(move |point: &str| {
            if point == "before_unlock" && !fired.swap(true, Ordering::SeqCst) {
                // L registers and fails try_lock, W wakes the inner future (draining L),
                // L is polled again, registers, fails try_lock, and sleeps.
                poll_once(&inner_group, &inner_waker, &inner_late);
                stored.lock().unwrap().clone().unwrap().wake_by_ref();
                poll_once(&inner_group, &inner_waker, &inner_late);
            }
        }));
        let mut first = Box::pin(Waiting {
            group: group.clone(),
            key: None,
        });
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(first.as_mut().poll(&mut cx).is_pending());
        let before = counted.0.load(Ordering::SeqCst);
        assert_eq!(before, 1, "only W's wake so far");
        drop(first); // cancelled before its re-poll
        assert!(
            counted.0.load(Ordering::SeqCst) > before,
            "the waiter was never woken: lost wakeup"
        );
        let mut late = late.lock().unwrap().take().unwrap();
        assert!(late.as_mut().poll(&mut cx).is_ready());
    }

    /// The same hole on the yield-after-8-re-polls return.
    #[test]
    fn a_dropped_yielding_poller_hands_its_wake_to_the_waiter() {
        let inner: Fetch = std::future::poll_fn(|cx| {
            cx.waker().wake_by_ref();
            Poll::<Result<Pieces, Arc<Error>>>::Pending
        })
        .boxed();
        let group = Group::new(inner);
        let counted = Arc::new(Counting(AtomicU64::new(0)));
        let waker = std::task::Waker::from(counted.clone());
        let late: Arc<Mutex<Option<std::pin::Pin<Box<Waiting>>>>> = Arc::default();
        let (inner_group, inner_late, inner_waker) = (group.clone(), late.clone(), waker.clone());
        let calls = Arc::new(AtomicU64::new(0));
        *group.hook.lock().unwrap() = Some(Arc::new(move |point: &str| {
            // On the last re-poll's return, after the self-wake drained the waiters.
            if point == "after_poll" && calls.fetch_add(1, Ordering::SeqCst) == 7 {
                poll_once(&inner_group, &inner_waker, &inner_late);
            }
        }));
        let mut first = Box::pin(Waiting {
            group: group.clone(),
            key: None,
        });
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(first.as_mut().poll(&mut cx).is_pending());
        let before = counted.0.load(Ordering::SeqCst);
        drop(first);
        assert!(
            counted.0.load(Ordering::SeqCst) > before,
            "the waiter was never woken: lost wakeup"
        );
    }

    /// A panic inside the inner future fails every waiter (the pending one is woken), never
    /// re-polls the dead future, and drops it (so its permit is released).
    #[test]
    fn a_panicking_fetch_fails_every_waiter() {
        struct Dropped(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let guard = Dropped(dropped.clone());
        let polls = Arc::new(AtomicU64::new(0));
        let seen = polls.clone();
        let inner: Fetch = std::future::poll_fn(move |_cx| {
            let _held = &guard;
            if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                Poll::Pending
            } else {
                panic!("boom");
            }
        })
        .boxed();
        let group = Group::new(inner);
        let counted = Arc::new(Counting(AtomicU64::new(0)));
        let waker = std::task::Waker::from(counted.clone());
        let mut pending = Box::pin(Waiting {
            group: group.clone(),
            key: None,
        });
        assert!(
            pending
                .as_mut()
                .poll(&mut std::task::Context::from_waker(&waker))
                .is_pending()
        );
        // Another waiter's poll panics: the panic propagates to it.
        let mut poller = Box::pin(Waiting {
            group: group.clone(),
            key: None,
        });
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            poller
                .as_mut()
                .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        }));
        assert!(caught.is_err());
        assert!(
            dropped.load(Ordering::SeqCst),
            "the panicked future was dropped"
        );
        assert!(
            counted.0.load(Ordering::SeqCst) >= 1,
            "the pending waiter was woken"
        );
        let polled = pending
            .as_mut()
            .poll(&mut std::task::Context::from_waker(&waker));
        assert!(matches!(polled, Poll::Ready(Err(_))));
        assert_eq!(polls.load(Ordering::SeqCst), 2, "never polled again");
    }
}

#[cfg(test)]
mod foreground_tests {
    use super::*;

    #[test]
    fn busy_while_a_read_is_in_flight_and_for_the_grace_after_it() {
        let fg = Foreground::default();
        assert!(!fg.busy(), "no read has ever run");
        fg.begin();
        assert!(fg.busy());
        fg.end();
        assert!(fg.busy(), "a query pauses between waves of reads");
        std::thread::sleep(FOREGROUND_GRACE + std::time::Duration::from_millis(50));
        assert!(!fg.busy());
    }

    #[tokio::test]
    async fn a_cancelled_slot_wait_leaves_the_foreground_idle() {
        let cache = std::sync::Arc::new(
            RangeCache::open(CacheConfig {
                fetch_concurrency: 1,
                ..CacheConfig::default()
            })
            .await
            .expect("cache"),
        );
        let held = cache.foreground_slot().await;
        let waiter = {
            let cache = cache.clone();
            tokio::spawn(async move {
                let _slot = cache.foreground_slot().await;
            })
        };
        tokio::task::yield_now().await;
        waiter.abort();
        let _ = waiter.await;
        drop(held);
        assert_eq!(cache.foreground.inflight.load(Ordering::SeqCst), 0);
    }
}

#[cfg(test)]
mod seen_tests {
    use super::SeenBlocks;

    #[test]
    fn a_block_is_new_once_and_seen_after() {
        let mut seen = SeenBlocks::new();
        assert!(!seen.touch("a"));
        assert!(seen.touch("a"));
        assert!(!seen.touch("b"));
        assert!(seen.touch("b"));
    }

    #[test]
    fn a_block_is_forgotten_after_two_swaps_and_the_false_positive_rate_is_low() {
        let mut seen = SeenBlocks::new();
        assert!(!seen.touch("first"));
        let false_positives = (0..SeenBlocks::CAPACITY)
            .filter(|i| seen.touch(&format!("fill-{i}")))
            .count();
        assert!(
            false_positives < SeenBlocks::CAPACITY / 25,
            "{false_positives}"
        );
        // One swap: the older filter still remembers it.
        assert!(seen.touch("first"));
        for i in 0..2 * SeenBlocks::CAPACITY {
            seen.touch(&format!("later-{i}"));
        }
        assert!(!seen.touch("first"));
    }
}

#[cfg(test)]
mod weigher_tests {
    use super::*;

    /// A 2 KiB row block's weight counts its key and node: the old payload-only weight undercounted
    /// it by 8 to 10 percent.
    #[test]
    fn a_row_block_is_weighed_with_its_entry_overhead() {
        let payload = 2048u64;
        let overhead = MEMORY_ENTRY_OVERHEAD as f64 / payload as f64;
        assert!((0.05..=0.12).contains(&overhead), "{overhead}");
    }
}
