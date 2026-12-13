//! Engine-owned decoded metadata LRU and query-local range accounting. Complete views borrow
//! space from the general LRU. When that leaves too little room for hot general entries, the
//! least recently used views give it back. A dropped family leaves the general LRU its full
//! share until requests for the keys it displaced go quiet.
use bf_storage::CacheStats;
use std::{
    any::{Any, TypeId},
    collections::{HashMap, HashSet},
    future::Future,
    hash::{BuildHasher, Hash, Hasher},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio::sync::Semaphore;

type Key = (TypeId, String);
struct Entry {
    value: Arc<dyn Any + Send + Sync>,
    bytes: u64,
    used: u64,
}
#[derive(Default)]
struct GeneralEntries {
    values: HashMap<Key, Entry>,
    bytes: u64,
    clock: u64,
    /// Pressure evidence for each family that lost a resident view.
    drops: HashMap<String, PressureDrop>,
    pressed: Pressure,
}
#[derive(Default)]
struct Pressure {
    since: u64,
    /// Recently used general entries denied by the reduced cap since `since`.
    keys: HashSet<PressureKey, FastHash>,
    bytes: u64,
}
impl GeneralEntries {
    fn record_use(&mut self, key: Key) -> Key {
        self.clock += 1;
        if self.drops.is_empty() {
            return key;
        }
        let key = PressureKey::new(key);
        let clock = self.clock;
        self.drops.retain(|_, record| {
            if !record.is_active(clock) {
                return false;
            }
            if record.keys.contains(&key) {
                record.last_used = clock;
            }
            true
        });
        key.key
    }
    fn active_drop(&self, family: &str) -> Option<&PressureDrop> {
        self.drops
            .get(family)
            .filter(|record| record.is_active(self.clock))
    }
    fn recent_bytes(&self) -> u64 {
        self.values
            .values()
            .filter(|v| self.clock - v.used <= RECENT_ACCESSES)
            .map(|v| v.bytes)
            .sum()
    }
}
/// Hash the scoped key once for all pressure records, and still compare exact keys on lookup.
#[derive(Eq, PartialEq)]
struct PressureKey {
    hash: u64,
    key: Key,
}
impl PressureKey {
    fn new(key: Key) -> Self {
        static HASHER: std::sync::OnceLock<FastHash> = std::sync::OnceLock::new();
        Self {
            hash: HASHER.get_or_init(Default::default).hash_one(&key),
            key,
        }
    }
}
impl Hash for PressureKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}
#[derive(Clone)]
struct PressureDrop {
    since: u64,
    last_used: u64,
    /// Only keys denied because of the views can extend this record. We still observe a request
    /// for such a key after the drop (even on a cache hit), when the new cap no longer denies it.
    /// Once the record has gone quiet for a full window, no request can revive it.
    keys: Arc<HashSet<PressureKey, FastHash>>,
}
impl PressureDrop {
    fn is_active(&self, clock: u64) -> bool {
        clock - self.last_used < RECENT_ACCESSES
    }
}
struct ViewEntry {
    value: Arc<dyn Any + Send + Sync>,
    bytes: u64,
    reservation_id: u64,
    used: u64,
    /// Namespace and attribute, including the storage scope. A new version replaces this family.
    family: String,
}
impl ViewEntry {
    fn is_stale(&self, clock: u64) -> bool {
        clock - self.used > RECENT_ACCESSES
    }
}
#[derive(Default)]
struct Views {
    values: HashMap<Key, ViewEntry>,
    bytes: u64,
    clock: u64,
    /// Reservation ID of the build in progress, by family.
    pending: HashMap<String, u64>,
    next_reservation: u64,
    /// Bytes of every live reservation: builds, resident views, and retired views still held.
    held: u64,
}
impl Views {
    /// Adjust both the pool and the foreground charge that graph and slab builds plan against.
    fn charge(&mut self, delta: i64) {
        self.held = self.held.checked_add_signed(delta).expect("view charge");
        crate::warm_graph::charge_foreground(delta);
    }
}
impl Drop for Views {
    fn drop(&mut self) {
        crate::warm_graph::charge_foreground(-(self.held as i64));
    }
}
/// The memory of a complete resident view, charged from before it is built until the last
/// reference to it drops. A build in progress, a view a newer version replaced, and one dropped
/// from the pool that a query still holds all use memory, so the charge outlives the pool's
/// entry. The view embeds its reservation (a clone) so that it lives exactly as long.
#[derive(Clone)]
pub(crate) struct ViewReservation(Arc<Held>);
struct Held {
    pool: std::sync::Weak<Mutex<Views>>,
    family: String,
    id: u64,
    /// Updated only while holding the view pool lock.
    bytes: AtomicU64,
    admitted_at: u64,
}
impl Drop for Held {
    fn drop(&mut self) {
        let Some(pool) = self.pool.upgrade() else {
            return;
        };
        let mut pool = pool.lock().expect("decoded view lock");
        if pool.pending.get(&self.family) == Some(&self.id) {
            pool.pending.remove(&self.family);
        }
        pool.charge(-(self.bytes.load(Ordering::Relaxed) as i64));
    }
}
/// What a view of `attribute` under the tier object `key` is a version of: the namespace
/// (`ns/<name>/...` in an object key) and the attribute. Two namespaces that both index
/// `"vector"` are different families; a reindex of one (a new object key) is the same family.
pub(crate) fn view_family(attribute: &str, key: &str) -> String {
    let namespace = key
        .strip_prefix("ns/")
        .and_then(|rest| rest.split('/').next())
        .unwrap_or(key);
    format!("{namespace}\0{attribute}")
}
/// Makes `clear` a fence. Every clear advances the generation, a request's context records the
/// generation it was created under, and an insert from a context of an older generation is
/// dropped (checked under the cache's own lock, so it is ordered against the clear). A task that
/// decoded a block before the clear and finishes after it cannot fill the cleared cache again,
/// whether it is speculative or not.
#[derive(Clone, Default)]
pub(crate) struct Fence(Arc<std::sync::atomic::AtomicU64>);
impl Fence {
    fn current(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn advance(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    /// Whether the current request began before the latest clear. Work outside any request is
    /// never stale.
    pub(crate) fn stale(&self) -> bool {
        CURRENT
            .try_with(|c| c.generation != self.current())
            .unwrap_or(false)
    }
}
/// Immutable keys include the object generation. In-flight users retain their own Arc.
pub(crate) struct DecodedCache {
    fence: Fence,
    budget: u64,
    entries: Arc<Mutex<GeneralEntries>>,
    /// Complete resident views (a compiled ANN tier is hundreds of megabytes): their own pool, so
    /// a view is not refused for being larger than the general LRU's share. See [`Self::new`].
    /// Its bytes are charged to the process's foreground memory (see [`Views::charge`]).
    view_budget: u64,
    views: Arc<Mutex<Views>>,
    /// Keys are relative to a storage view, so each view prefixes its own scope.
    scope: String,
    pub workers: Arc<Semaphore>,
    /// Decoded directory cluster blobs (center, row set, checksums), by ANN object and cluster.
    /// A warm query probes hundreds of clusters; decoding each blob again cost about as much
    /// CPU as scanning its codes. Its own concurrent LRU, because these entries are small and
    /// many (the general LRU's eviction scans every entry).
    clusters: ClusterCache,
    /// Decoded document column blocks (256 rows each), for hydrating results.
    columns: Arc<PredicateColumns>,
    /// Tail screens and decoded vectors, charged to the same budget as immutable metadata.
    pub(crate) tail_vectors: crate::tail::VectorCache,
    /// Immutable WAL term counts, charged to this cache's total budget.
    pub(crate) text_terms: Arc<ClockCache<Arc<crate::text_tail::Analysis>, crate::text_tail::Key>>,
    pub(crate) staging: Option<Arc<crate::local_ann::Manager>>,
}
/// foldhash, seeded per process (the keys are object keys and cluster numbers).
type FastHash = foldhash::fast::RandomState;
/// An ANN object's key and a cluster number in it.
type ClusterKey = (Arc<str>, u32);
pub(crate) type ClusterCache = Arc<ClockCache<bf_vector::DecodedCluster>>;

/// A byte-bounded cache of small, many, immutable values for hot paths: sharded mutexes over
/// hash maps with CLOCK (second-chance) eviction. A lookup is one uncontended lock, a hash
/// probe, and a clone; moka's per-read bookkeeping cost several times that under load.
pub(crate) struct ClockCache<V, K = ClusterKey> {
    shards: Vec<Mutex<ClockShard<V, K>>>,
    weigh: fn(&V) -> u64,
    fence: Option<Fence>,
}
struct ClockShard<V, K> {
    map: HashMap<K, (V, u64, bool), FastHash>,
    ring: std::collections::VecDeque<K>,
    bytes: u64,
    cap: u64,
}
impl<V: Clone, K: Clone + std::hash::Hash + Eq> ClockCache<V, K> {
    const SHARDS: usize = 64;
    pub fn new(capacity: u64, weigh: fn(&V) -> u64) -> Self {
        let cap = capacity / Self::SHARDS as u64;
        Self {
            shards: (0..Self::SHARDS)
                .map(|_| {
                    Mutex::new(ClockShard {
                        map: HashMap::default(),
                        ring: Default::default(),
                        bytes: 0,
                        cap,
                    })
                })
                .collect(),
            weigh,
            fence: None,
        }
    }
    /// Drop inserts from requests that began before the latest clear (see [`Fence`]).
    pub(crate) fn fenced(mut self, fence: Fence) -> Self {
        self.fence = Some(fence);
        self
    }
    fn shard(&self, key: &K) -> &Mutex<ClockShard<V, K>> {
        // foldhash, seeded per process: SipHash on each of a warm query's hundreds of cluster
        // lookups cost about 2% of CPU.
        static SEED: std::sync::OnceLock<foldhash::fast::RandomState> = std::sync::OnceLock::new();
        let h = SEED.get_or_init(Default::default).hash_one(key);
        &self.shards[h as usize % Self::SHARDS]
    }
    pub fn get(&self, key: &K) -> Option<V> {
        let mut shard = self.shard(key).lock().expect("clock cache lock");
        let (value, _, hot) = shard.map.get_mut(key)?;
        *hot = true;
        Some(value.clone())
    }
    pub fn insert(&self, key: K, value: V) {
        let mut shard = self.shard(&key).lock().expect("clock cache lock");
        let retired = self.insert_locked(&mut shard, key, value);
        drop(shard);
        drop(retired);
    }
    /// Admit `value` unless the key is held already, and return what the cache holds for it (the
    /// existing value when there is one, so nothing already handed out is retired). A value the
    /// cache has no room for (too big, or a stale fence) is returned unadmitted.
    pub fn get_or_insert(&self, key: K, value: V) -> V {
        let mut shard = self.shard(&key).lock().expect("clock cache lock");
        if let Some((held, _, hot)) = shard.map.get_mut(&key) {
            *hot = true;
            return held.clone();
        }
        let retired = self.insert_locked(&mut shard, key, value.clone());
        drop(shard);
        drop(retired);
        value
    }
    /// Initialize a missing immutable value once, under its shard lock. Initializers must
    /// be short, and must not call this cache recursively. Retired values drop after unlock.
    pub fn get_or_try_insert<E>(
        &self,
        key: K,
        init: impl FnOnce() -> Result<V, E>,
    ) -> Result<V, E> {
        let mut shard = self.shard(&key).lock().expect("clock cache lock");
        if let Some((value, _, hot)) = shard.map.get_mut(&key) {
            *hot = true;
            return Ok(value.clone());
        }
        let value = init()?;
        let retired = self.insert_locked(&mut shard, key, value.clone());
        drop(shard);
        drop(retired);
        Ok(value)
    }
    fn insert_locked(&self, shard: &mut ClockShard<V, K>, key: K, value: V) -> Vec<V> {
        let bytes = (self.weigh)(&value);
        let mut retired = Vec::new();
        if bytes > shard.cap || self.fence.as_ref().is_some_and(Fence::stale) {
            retired.push(value);
            return retired;
        }
        if let Some((old, b, _)) = shard.map.insert(key.clone(), (value, bytes, false)) {
            shard.bytes -= b;
            retired.push(old);
        } else {
            shard.ring.push_back(key);
        }
        shard.bytes += bytes;
        // Second chance: a value read since the hand last passed it goes round once more.
        while shard.bytes > shard.cap {
            let Some(k) = shard.ring.pop_front() else {
                break;
            };
            match shard.map.get_mut(&k) {
                Some((_, _, hot)) if *hot => {
                    *hot = false;
                    shard.ring.push_back(k);
                }
                Some(_) => {
                    let (old, b, _) = shard.map.remove(&k).expect("present");
                    shard.bytes -= b;
                    retired.push(old);
                }
                None => {}
            }
        }
        retired
    }
    pub fn clear(&self) {
        for shard in &self.shards {
            let mut shard = shard.lock().expect("clock cache lock");
            shard.map.clear();
            shard.ring.clear();
            shard.bytes = 0;
        }
    }
    pub fn resident_bytes(&self) -> u64 {
        self.shards
            .iter()
            .map(|shard| shard.lock().expect("clock cache lock").bytes)
            .sum()
    }
}
type Column = Arc<Vec<Option<serde_json::Value>>>;
/// One cached value of a document column: a whole decoded block (the small numeric columns, and
/// the ID column's binary searches), or one row of a compressed JSON column (the strings
/// hydration returns, one or two rows of a 256-row block, so decoding and keeping the whole
/// block would hold about 140 KB to serve a 500-byte value). `None` records a row with no value.
#[derive(Clone)]
enum Cached {
    Block(Column),
    Row(Arc<Option<serde_json::Value>>),
}
/// Heap bytes a JSON value owns beyond its own 32-byte slot: string capacity, and the slots,
/// keys, and map nodes of arrays and objects.
/// What a cached row costs beyond the heap under its value: the key twice, the entry's
/// bookkeeping, the `Arc` header, and the value's slot (the same terms `charge` adds up).
pub(crate) fn row_entry_overhead(key_len: usize) -> u64 {
    let slot = std::mem::size_of::<Option<serde_json::Value>>() as u64;
    (key_len as u64)
        .saturating_mul(2)
        .saturating_add(64 + 16 + slot)
}

fn value_heap_bytes(value: &serde_json::Value) -> u64 {
    use serde_json::Value;
    match value {
        Value::String(text) => text.capacity() as u64,
        Value::Array(items) => {
            (items.capacity() * std::mem::size_of::<Value>()) as u64
                + items.iter().map(value_heap_bytes).sum::<u64>()
        }
        // A map node holds its key (24 bytes), the value slot, and about 24 bytes of links.
        Value::Object(fields) => fields
            .iter()
            .map(|(key, v)| {
                (key.capacity() + std::mem::size_of::<Value>() + 48) as u64 + value_heap_bytes(v)
            })
            .sum(),
        _ => 0,
    }
}
type Predicate = Arc<bf_vector::RoaringBitmap>;

/// One bounded pool, with protected predicate admission and columns borrowing every unused byte.
/// Only column/predicate lookups take this lock; the hot cluster cache stays independently sharded.
struct PredicateColumns {
    fence: Fence,
    budget: u64,
    protected: u64,
    entries: Mutex<PredicateColumnEntries>,
}
struct PredicateColumnEntries {
    columns: ClockShard<Cached, String>,
    predicates: ClockShard<Predicate, String>,
}
impl<V: Clone> ClockShard<V, String> {
    fn empty(cap: u64) -> Self {
        Self {
            map: HashMap::default(),
            ring: Default::default(),
            bytes: 0,
            cap,
        }
    }
    fn lookup(&mut self, key: &str) -> Option<V> {
        let (value, _, hot) = self.map.get_mut(key)?;
        *hot = true;
        Some(value.clone())
    }
    fn trim(&mut self, capacity: u64) -> Vec<V> {
        self.cap = capacity;
        let mut retired = Vec::new();
        while self.bytes > self.cap {
            let key = self
                .ring
                .pop_front()
                .expect("resident entries have clock slots");
            match self.map.get_mut(&key) {
                Some((_, _, hot)) if *hot => {
                    *hot = false;
                    self.ring.push_back(key);
                }
                Some(_) => {
                    let (value, bytes, _) = self.map.remove(&key).expect("present");
                    self.bytes -= bytes;
                    retired.push(value);
                }
                None => {}
            }
        }
        retired
    }
    fn put(&mut self, key: String, value: V, bytes: u64) -> Vec<V> {
        if bytes > self.cap {
            return vec![value];
        }
        let mut retired = Vec::new();
        if let Some((old, bytes, _)) = self.map.insert(key.clone(), (value, bytes, false)) {
            self.bytes -= bytes;
            retired.push(old);
        } else {
            self.ring.push_back(key);
        }
        self.bytes += bytes;
        retired.extend(self.trim(self.cap));
        retired
    }
}
impl PredicateColumns {
    fn new(budget: u64, protected: u64, fence: Fence) -> Self {
        Self {
            fence,
            budget,
            protected,
            entries: Mutex::new(PredicateColumnEntries {
                columns: ClockShard::empty(budget),
                predicates: ClockShard::empty(protected),
            }),
        }
    }
    fn column(&self, key: &str) -> Option<Column> {
        match self
            .entries
            .lock()
            .expect("column cache lock")
            .columns
            .lookup(key)?
        {
            Cached::Block(block) => Some(block),
            Cached::Row(_) => None,
        }
    }
    /// The cached rows for `keys`, in order, under one lock.
    fn rows(&self, keys: &[String]) -> Vec<Option<Arc<Option<serde_json::Value>>>> {
        let mut entries = self.entries.lock().expect("column cache lock");
        keys.iter()
            .map(|key| match entries.columns.lookup(key) {
                Some(Cached::Row(row)) => Some(row),
                _ => None,
            })
            .collect()
    }
    /// The key is charged twice (the hash map and the clock ring each own a copy), and the value
    /// at what it really holds: its slots plus the heap under them, plus the entry's bookkeeping.
    fn charge(key: &str, value: &Cached) -> u64 {
        let slot = std::mem::size_of::<Option<serde_json::Value>>() as u64;
        let held = match value {
            Cached::Block(block) => block
                .iter()
                .map(|v| slot + v.as_ref().map_or(0, value_heap_bytes))
                .sum::<u64>(),
            // The `Arc` header is two counters.
            Cached::Row(row) => 16 + slot + row.as_ref().as_ref().map_or(0, value_heap_bytes),
        };
        (key.len() as u64)
            .saturating_mul(2)
            .saturating_add(64)
            .saturating_add(held)
    }
    fn insert_column(&self, key: String, value: Column) {
        self.insert_cached(vec![(key, Cached::Block(value))]);
    }
    fn insert_rows(&self, rows: Vec<(String, Arc<Option<serde_json::Value>>)>) {
        self.insert_cached(
            rows.into_iter()
                .map(|(key, row)| (key, Cached::Row(row)))
                .collect(),
        );
    }
    fn insert_cached(&self, values: Vec<(String, Cached)>) {
        let mut entries = self.entries.lock().expect("column cache lock");
        if self.fence.stale() {
            return;
        }
        let mut retired = Vec::new();
        for (key, value) in values {
            let bytes = Self::charge(&key, &value);
            // Predicate insertion/eviction updates this ceiling while holding the same lock.
            retired.extend(entries.columns.put(key, value, bytes));
        }
        drop(entries);
        drop(retired);
    }
    fn predicate(&self, key: &str) -> Option<Predicate> {
        self.entries
            .lock()
            .expect("column cache lock")
            .predicates
            .lookup(key)
    }
    fn insert_predicate(&self, key: String, value: Predicate) {
        let bytes = (key.len() as u64)
            .saturating_mul(2)
            .saturating_add(128)
            .saturating_add((value.serialized_size() as u64).saturating_mul(2));
        let mut entries = self.entries.lock().expect("column cache lock");
        if self.fence.stale() {
            return;
        }
        let predicates = entries.predicates.put(key, value, bytes);
        let capacity = self.budget - entries.predicates.bytes;
        let columns = entries.columns.trim(capacity);
        drop(entries);
        // Large value destructors run outside the admission lock.
        drop((predicates, columns));
    }
    fn clear(&self) {
        let mut entries = self.entries.lock().expect("column cache lock");
        let previous = std::mem::replace(
            &mut *entries,
            PredicateColumnEntries {
                columns: ClockShard::empty(self.budget),
                predicates: ClockShard::empty(self.protected),
            },
        );
        drop(entries);
        drop(previous);
    }
}
/// A large complete view (a warm ANN tier, say) may displace only entries that were not used in
/// this many cache accesses. A hot working set that does not fit beside it (the text readers of
/// a hybrid query) would otherwise evict it and be evicted by it on every query, losing both.
const RECENT_ACCESSES: u64 = 1024;
impl DecodedCache {
    /// `budget` bytes in all: three eighths for the general LRU, a quarter for clusters,
    /// a sixth for resident WAL vectors, an eighth for text counts, and a twelfth shared by columns and predicates.
    /// Predicates protect up to a quarter of that pool; columns borrow unused bytes.
    ///
    /// Complete resident views get their own pool of the whole `budget`, because a resident
    /// view answers a query without decoding clusters or keeping general entries, and one for a
    /// 2.7 million row namespace needs about 0.9 GB: more than the general LRU's three eighths in
    /// a cgroup under 12 GiB. The pool fills only while a view exists.
    pub fn new(budget: u64, workers: usize) -> Self {
        let (clusters, columns, vectors, text) = (budget / 4, budget / 12, budget / 6, budget / 8);
        let fence = Fence::default();
        Self {
            fence: fence.clone(),
            budget: budget - clusters - columns - vectors - text,
            entries: Arc::new(Mutex::new(GeneralEntries::default())),
            view_budget: budget,
            views: Arc::new(Mutex::new(Views::default())),
            scope: String::new(),
            workers: Arc::new(Semaphore::new(workers.max(1))),
            clusters: Arc::new(
                ClockCache::new(clusters, |v: &bf_vector::DecodedCluster| v.resident_bytes())
                    .fenced(fence.clone()),
            ),
            columns: Arc::new(PredicateColumns::new(columns, budget / 48, fence.clone())),
            tail_vectors: crate::tail::VectorCache::new(vectors, fence.clone()),
            text_terms: Arc::new(
                ClockCache::new(text, |value: &Arc<crate::text_tail::Analysis>| {
                    value.bytes()
                })
                .fenced(fence),
            ),
            staging: None,
        }
    }
    pub(crate) fn with_store(
        mut self,
        store: &bf_storage::Storage,
        stop: Arc<crate::stop::Stop>,
    ) -> Self {
        self.staging = crate::local_ann::Manager::for_store(store, stop);
        self
    }
    /// A decoded column block (`key` is relative to this view, like every other key).
    pub fn column(&self, key: &str) -> Option<Arc<Vec<Option<serde_json::Value>>>> {
        self.columns.column(&self.key(key))
    }
    /// The cached rows of a compressed column, in the order of `keys` (each scoped like every
    /// other key); the inner `None` is a row known to have no value.
    pub(crate) fn rows(&self, keys: &[String]) -> Vec<Option<Arc<Option<serde_json::Value>>>> {
        let keys: Vec<String> = keys.iter().map(|key| self.key(key)).collect();
        self.columns.rows(&keys)
    }
    /// Keep rows of a compressed column, each charged at what it holds.
    pub(crate) fn insert_rows(&self, rows: Vec<(String, Arc<Option<serde_json::Value>>)>) {
        self.columns.insert_rows(
            rows.into_iter()
                .map(|(key, row)| (self.key(&key), row))
                .collect(),
        );
    }
    /// Keep a decoded column block.
    pub fn insert_column(&self, key: &str, value: Arc<Vec<Option<serde_json::Value>>>) {
        self.columns.insert_column(self.key(key), value);
    }
    fn predicate(&self, key: &str) -> Option<Arc<bf_vector::RoaringBitmap>> {
        self.columns.predicate(&self.key(key))
    }
    fn insert_predicate(&self, key: &str, value: Arc<bf_vector::RoaringBitmap>) {
        self.columns.insert_predicate(self.key(key), value);
    }
    /// Decoded clusters of the ANN object `object` (keys are scoped like every other entry).
    pub fn clusters(&self, object: &str) -> (ClusterCache, Arc<str>) {
        (self.clusters.clone(), self.key(object).into())
    }
    /// A view sharing this cache's byte budget and workers, with keys kept separate.
    pub fn scoped(&self, scope: &str) -> Self {
        Self {
            fence: self.fence.clone(),
            budget: self.budget,
            entries: self.entries.clone(),
            view_budget: self.view_budget,
            views: self.views.clone(),
            scope: scope.to_owned(),
            workers: self.workers.clone(),
            clusters: self.clusters.clone(),
            columns: self.columns.clone(),
            // Document allocation identities are process-wide, independent of storage scope.
            tail_vectors: self.tail_vectors.clone(),
            text_terms: self.text_terms.clone(),
            staging: self.staging.clone(),
        }
    }
    /// Forget every decoded entry (bench cold-cache runs).
    pub fn clear(&self) {
        // First, so an insert that took its cache's lock before the clear did is cleared with
        // the rest, and one that takes it after sees the new generation.
        self.fence.advance();
        let mut e = self.entries.lock().expect("decoded cache lock");
        e.values.clear();
        e.bytes = 0;
        e.drops.clear();
        e.pressed = Default::default();
        let mut v = self.views.lock().expect("decoded view lock");
        let views = std::mem::take(&mut v.values);
        v.bytes = 0;
        drop(v);
        drop(e);
        // Each view's reservation releases its charge when the last query holding it is done.
        drop(views);
        self.clusters.clear();
        self.columns.clear();
        self.tail_vectors.clear();
        self.text_terms.clear();
    }
    pub(crate) fn key(&self, key: &str) -> String {
        if self.scope.is_empty() {
            key.to_owned()
        } else {
            format!("{}\0{key}", self.scope)
        }
    }
    pub(crate) fn get<T: Any + Send + Sync>(&self, key: &str) -> Option<Arc<T>> {
        let key = self.key(key);
        let mut entries = self.entries.lock().expect("decoded cache lock");
        let key = entries.record_use((TypeId::of::<T>(), key));
        let used = entries.clock;
        let entry = entries.values.get_mut(&key)?;
        entry.used = used;
        entry.value.clone().downcast().ok()
    }
    /// Like [`Self::get`], but a look: it neither refreshes the entry's place in the LRU nor
    /// counts as a use, for a decision that must not keep what it asks about alive.
    pub(crate) fn peek<T: Any + Send + Sync>(&self, key: &str) -> Option<Arc<T>> {
        let key = (TypeId::of::<T>(), self.key(key));
        let entries = self.entries.lock().expect("decoded cache lock");
        entries.values.get(&key)?.value.clone().downcast().ok()
    }
    /// What the general LRU may hold now: at most its own share, after charged views take their
    /// room. The general LRU and the view pool share one allowance of `view_budget` bytes,
    /// so a compiled tier and a hot set of text readers cannot both claim a small cgroup (a
    /// tier beside 50 readers held 4.2 GiB of anonymous memory in 4 GiB, and the kernel killed
    /// the server), which restores the mutual exclusion H1 had when the tier lived in the general
    /// LRU.
    fn general_cap(&self) -> u64 {
        self.budget
            .min(self.view_budget.saturating_sub(self.view_bytes()))
    }
    /// Bytes of general entries used within the last `RECENT_ACCESSES` accesses.
    #[cfg(test)]
    fn recent_general_bytes(&self) -> u64 {
        self.entries
            .lock()
            .expect("decoded cache lock")
            .recent_bytes()
            .min(self.budget)
    }
    /// Room for a new view of this family and key, accounting for the other views and readers.
    fn view_room(&self, family: &str, key: &str) -> u64 {
        let family = self.key(family);
        let key = self.key(key);
        let entries = self.entries.lock().expect("decoded cache lock");
        let views = self.views.lock().expect("decoded view lock");
        self.available_view_room(&entries, &views, &family, &key)
    }
    /// Sizing and reservation use the same admission rules under the same locks.
    fn available_view_room(
        &self,
        entries: &GeneralEntries,
        views: &Views,
        family: &str,
        key: &str,
    ) -> u64 {
        if self.fence.stale() || views.pending.contains_key(family) {
            return 0;
        }
        // A reindex can replace its predecessor. Other stale views make room only if the pool
        // has the last reference. Retired views held by a query and pending builds stay charged.
        let releasable: u64 = views
            .values
            .iter()
            .filter(|(k, v)| {
                (v.family == family && k.1 != key)
                    || (v.is_stale(views.clock) && Arc::strong_count(&v.value) == 1)
            })
            .map(|(_, v)| v.bytes)
            .sum();
        let room = self.view_budget.saturating_sub(views.held - releasable);
        if room == 0 {
            return 0;
        }
        // Keep the full general share for a family with active pressure evidence. Its sizing
        // and admission can both skip the general-entry scan.
        let general = if entries.active_drop(family).is_some() {
            self.budget
        } else {
            entries.recent_bytes().min(self.budget)
        };
        room.saturating_sub(general)
    }
    /// Evict the general LRU's least recently used entries down to its current cap (after a view
    /// reservation took part of the shared allowance). The cap is read under the entries lock.
    /// No recency rule is needed here: `reserve_view` admitted the view beside the entries in
    /// use, and the reservation holds its room from then on, so entries used since are limited
    /// by the cap as they are inserted, not evicted by an install seconds later.
    fn trim_general(&self) {
        let mut retired = Vec::new();
        let mut entries = self.entries.lock().expect("decoded cache lock");
        let cap = self.general_cap();
        while entries.bytes > cap {
            let Some(oldest) = entries
                .values
                .iter()
                .min_by_key(|(_, v)| v.used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            let old = entries.values.remove(&oldest).expect("LRU entry");
            entries.bytes -= old.bytes;
            retired.push(old);
        }
        drop(entries);
        drop(retired);
    }
    /// Bytes of the general LRU (the part of the decoded budget that is not a named pool).
    #[cfg(test)]
    pub(crate) fn general_budget(&self) -> u64 {
        self.budget
    }
    /// Publish each pool's resident bytes as `blowfish_decoded_cache_bytes{pool}`, so memory
    /// accounting can be compared with the process's resident set.
    pub(crate) fn publish_gauges(&self) {
        let general = self.entries.lock().expect("decoded general lock").bytes;
        let (columns, predicates) = {
            let entries = self.columns.entries.lock().expect("decoded columns lock");
            (entries.columns.bytes, entries.predicates.bytes)
        };
        for (pool, bytes) in [
            ("general", general),
            ("views", self.view_bytes()),
            ("clusters", self.clusters.resident_bytes()),
            ("columns", columns),
            ("predicates", predicates),
            ("tail_vectors", self.tail_vectors.resident_bytes()),
            ("text_terms", self.text_terms.resident_bytes()),
        ] {
            metrics::gauge!("blowfish_decoded_cache_bytes", "pool" => pool).set(bytes as f64);
        }
    }
    /// Bytes charged to the view pool across every scope: views being built, resident, and
    /// dropped but still held by a query.
    pub(crate) fn view_bytes(&self) -> u64 {
        self.views.lock().expect("decoded view lock").held
    }
    /// A resident view of the current scope, or `None`.
    pub(crate) fn view<T: Any + Send + Sync>(&self, key: &str) -> Option<Arc<T>> {
        let key = self.key(key);
        let mut views = self.views.lock().expect("decoded view lock");
        views.clock += 1;
        let used = views.clock;
        let entry = views.values.get_mut(&(TypeId::of::<T>(), key))?;
        entry.used = used;
        entry.value.clone().downcast().ok()
    }
    /// Keep a complete resident view (the value embeds `reservation`, made by
    /// [`Self::reserve_view`], so its memory stays charged while anything holds it). Concurrent
    /// callers share one winner. Installing drops the family's other versions from the pool.
    /// If pressure dropped the family after reservation, the active record keeps the built
    /// value local to its caller.
    pub(crate) fn install_view<T: Any + Send + Sync>(
        &self,
        reservation: &ViewReservation,
        key: &str,
        value: Arc<T>,
    ) -> Arc<T> {
        let held = &reservation.0;
        let entries = self.entries.lock().expect("decoded cache lock");
        let mut views = self.views.lock().expect("decoded view lock");
        if self.fence.stale()
            || entries
                .active_drop(&held.family)
                .is_some_and(|record| record.since > held.admitted_at)
        {
            return value;
        }
        if views.pending.get(&held.family) == Some(&held.id) {
            views.pending.remove(&held.family);
        }
        views.clock += 1;
        let used = views.clock;
        let key = (TypeId::of::<T>(), self.key(key));
        if let Some(entry) = views.values.get_mut(&key) {
            entry.used = used;
            return entry.value.clone().downcast().expect("cache type key");
        }
        let retired: Vec<_> = views
            .values
            .extract_if(|_, v| v.family == held.family)
            .map(|(_, v)| v)
            .collect();
        views.bytes -= retired.iter().map(|v| v.bytes).sum::<u64>();
        let bytes = held.bytes.load(Ordering::Relaxed);
        views.bytes += bytes;
        views.values.insert(
            key,
            ViewEntry {
                value: value.clone(),
                bytes,
                reservation_id: held.id,
                used,
                family: held.family.clone(),
            },
        );
        drop(views);
        drop(entries);
        drop(retired);
        value
    }
    pub(crate) fn insert<T: Any + Send + Sync>(&self, key: &str, bytes: u64, value: Arc<T>) {
        self.install(key, bytes, value, false);
    }
    /// Retire an obsolete decoded value without removing a concurrent replacement.
    pub(crate) fn remove_if<T: Any + Send + Sync>(
        &self,
        key: &str,
        obsolete: impl FnOnce(&T) -> bool,
    ) {
        let key = (TypeId::of::<T>(), self.key(key));
        let mut entries = self.entries.lock().expect("decoded cache lock");
        let Some(value) = entries
            .values
            .get(&key)
            .and_then(|entry| entry.value.downcast_ref::<T>())
        else {
            return;
        };
        if obsolete(value) {
            let retired = entries.values.remove(&key).expect("cache entry");
            entries.bytes -= retired.bytes;
            drop(entries);
            drop(retired);
        }
    }
    /// Drop a resident view whose tier no longer needs it. Its reservation releases the charge
    /// when the last query holding it is done. Returns whether a view was resident.
    pub(crate) fn remove_view<T: Any + Send + Sync>(&self, key: &str) -> bool {
        let key = (TypeId::of::<T>(), self.key(key));
        let mut views = self.views.lock().expect("decoded view lock");
        let Some(entry) = views.values.remove(&key) else {
            return false;
        };
        views.bytes -= entry.bytes;
        drop(views);
        drop(entry);
        true
    }
    /// Change the charge of the cached value `ptr` (the address `Arc::as_ptr` gave when it was
    /// admitted) under `key` to `bytes`, evicting the least recently used other entries if the
    /// total now exceeds the budget. Does nothing if the key holds a different value or none, and
    /// leaves the charge alone if `bytes` alone cannot fit. Returns whether the new charge was
    /// taken: a caller whose value grows keeps the growth only when it is.
    pub(crate) fn recharge<T: Any + Send + Sync>(&self, key: &str, ptr: usize, bytes: u64) -> bool {
        let key = (TypeId::of::<T>(), self.key(key));
        let mut retired = Vec::new();
        let mut entries = self.entries.lock().expect("decoded cache lock");
        if self.fence.stale()
            || entries
                .values
                .get(&key)
                .is_none_or(|entry| Arc::as_ptr(&entry.value) as *const () as usize != ptr)
        {
            return false;
        }
        let key = entries.record_use(key);
        let used = entries.clock;
        let cap = self.general_cap();
        if bytes > cap {
            return false;
        }
        let entry = entries.values.get_mut(&key).expect("present cache entry");
        let old = std::mem::replace(&mut entry.bytes, bytes);
        entry.used = used;
        entries.bytes = entries.bytes - old + bytes;
        let denied = self.evict_general(&mut entries, cap, &mut retired);
        let dropped = self.pressure(&mut entries, denied);
        drop(entries);
        drop((retired, dropped));
        true
    }
    /// Reserve room for a complete view of `bytes` (a version of `family`, to be installed under
    /// `key`) before building it, or `None` when it would not be kept. It is kept when it fits
    /// beside the other views, the other builds in progress, and the general entries used within
    /// the last `RECENT_ACCESSES` accesses, once the family's other versions (which its install
    /// replaces) are gone. The reservation is charged at once, so a build in progress counts
    /// against foreground memory, and the general LRU shrinks to leave its room. One build per
    /// family at a time, and none while a slab build runs (it sized its slabs against the views
    /// resident when it began, so a view admitted since would overshoot its memory).
    pub(crate) fn reserve_view(
        &self,
        family: &str,
        key: &str,
        bytes: u64,
    ) -> Option<ViewReservation> {
        if bytes == 0 || bytes > self.view_budget {
            return None;
        }
        let family = self.key(family);
        let key = self.key(key);
        // When both pools are needed, lock the general entries first. A pressure drop and its
        // admission record are then one operation from the point of view of a reservation.
        let entries = self.entries.lock().expect("decoded cache lock");
        let mut views = self.views.lock().expect("decoded view lock");
        if bytes > self.available_view_room(&entries, &views, &family, &key) {
            return None;
        }

        let admitted_at = entries.clock;
        let id = views.next_reservation;
        views.next_reservation += 1;
        views.pending.insert(family.clone(), id);
        views.charge(bytes as i64);
        // After the charge and inside the lock, so a slab build that began meanwhile sees it (and
        // one that begins later is seen here): one of the two always backs off.
        if crate::auto_recluster::blocks_views() {
            views.pending.remove(&family);
            views.charge(-(bytes as i64));
            return None;
        }
        // Remove the same stale views that admission considered. Waiting for install would let
        // them become hot again during the build, or keep them beside it and squeeze the LRU.
        let clock = views.clock;
        let retired: Vec<_> = views
            .values
            .extract_if(|_, v| v.is_stale(clock))
            .map(|(_, v)| v)
            .collect();
        views.bytes -= retired.iter().map(|v| v.bytes).sum::<u64>();
        drop(views);
        drop(entries);
        drop(retired);
        let reservation = ViewReservation(Arc::new(Held {
            pool: Arc::downgrade(&self.views),
            family,
            id,
            bytes: AtomicU64::new(bytes),
            admitted_at,
        }));
        self.trim_general();
        Some(reservation)
    }
    /// Grow an installed view only within the spare room beside all outstanding reservations
    /// and the full general share. Optional growth never evicts a view or trims the general LRU.
    fn grow_view(&self, reservation: &ViewReservation, bytes: u64) -> bool {
        let held = &reservation.0;
        let mut views = self.views.lock().expect("decoded view lock");
        let spare = self
            .view_budget
            .saturating_sub(views.held)
            .saturating_sub(self.budget);
        if bytes > spare || self.fence.stale() || !held.pool.ptr_eq(&Arc::downgrade(&self.views)) {
            return false;
        }
        views.charge(bytes as i64);
        // As in reserve_view, charge before checking whether a slab build has started.
        if !crate::auto_recluster::blocks_views()
            && let Some(entry) = views
                .values
                .values_mut()
                .find(|v| v.reservation_id == held.id)
        {
            entry.bytes += bytes;
            views.bytes += bytes;
            held.bytes.fetch_add(bytes, Ordering::Relaxed);
            return true;
        }
        views.charge(-(bytes as i64));
        false
    }
    fn install<T: Any + Send + Sync>(
        &self,
        key: &str,
        bytes: u64,
        value: Arc<T>,
        once: bool,
    ) -> Arc<T> {
        let key = (TypeId::of::<T>(), self.key(key));
        let mut entries = self.entries.lock().expect("decoded cache lock");
        if self.fence.stale() {
            return value;
        }
        let key = entries.record_use(key);
        let used = entries.clock;
        let cap = self.general_cap();
        if bytes > cap || cap == 0 {
            if cap < self.budget && bytes <= self.budget {
                let dropped = self.pressure(&mut entries, vec![(key, bytes)]);
                drop(entries);
                drop(dropped);
            }
            return value;
        }
        if once && let Some(entry) = entries.values.get_mut(&key) {
            entry.used = used;
            return entry.value.clone().downcast().expect("cache type key");
        }
        let mut retired = Vec::new();
        if let Some(old) = entries.values.insert(
            key,
            Entry {
                value: value.clone(),
                bytes,
                used,
            },
        ) {
            entries.bytes -= old.bytes;
            retired.push(old);
        }
        entries.bytes += bytes;
        let denied = self.evict_general(&mut entries, cap, &mut retired);
        let dropped = self.pressure(&mut entries, denied);
        drop(entries);
        // Large values and view reservations drop outside both pool locks.
        drop((retired, dropped));
        value
    }
    /// Evict the oldest entries until the LRU fits. The evictions it would have made even at
    /// its full share are ordinary LRU churn. Only additional hot victims indicate pressure.
    fn evict_general(
        &self,
        entries: &mut GeneralEntries,
        cap: u64,
        retired: &mut Vec<Entry>,
    ) -> Vec<(Key, u64)> {
        let mut ordinary_excess = entries.bytes.saturating_sub(self.budget);
        let mut denied = Vec::new();
        while entries.bytes > cap {
            let oldest = entries
                .values
                .iter()
                .min_by_key(|(_, v)| v.used)
                .map(|(k, _)| k.clone())
                .expect("LRU entry");
            let old = entries.values.remove(&oldest).expect("LRU entry");
            if ordinary_excess == 0 && entries.clock - old.used <= RECENT_ACCESSES {
                denied.push((oldest, old.bytes));
            }
            ordinary_excess = ordinary_excess.saturating_sub(old.bytes);
            entries.bytes -= old.bytes;
            retired.push(old);
        }
        denied
    }
    /// Count distinct hot keys denied by the views over one recency window. The general LRU
    /// gets its space back when the denied bytes reach half its own share or the views' size,
    /// whichever is smaller. This keeps a tier beside smaller working sets that churn.
    fn pressure(&self, entries: &mut GeneralEntries, denied: Vec<(Key, u64)>) -> Vec<ViewEntry> {
        if denied.is_empty() {
            return Vec::new();
        }
        let mut views = self.views.lock().expect("decoded view lock");
        let target = self.view_budget - self.budget;
        // Builds and retired views still held by queries can temporarily shrink the general cap.
        // Retiring any more resident views will not be necessary once those charges clear.
        if views.bytes <= target {
            return Vec::new();
        }
        let clock = entries.clock;
        if clock - entries.pressed.since >= RECENT_ACCESSES {
            entries.pressed = Pressure {
                since: clock,
                ..Pressure::default()
            };
        }
        for (key, bytes) in denied {
            if entries.pressed.keys.insert(PressureKey::new(key)) {
                entries.pressed.bytes += bytes;
            }
        }
        if entries.pressed.bytes < views.bytes.min(self.budget / 2) {
            return Vec::new();
        }
        let record = PressureDrop {
            since: clock,
            last_used: clock,
            keys: Arc::new(std::mem::take(&mut entries.pressed).keys),
        };
        let mut dropped = Vec::new();
        while views.bytes > target {
            let oldest = views
                .values
                .iter()
                .min_by_key(|(_, view)| view.used)
                .map(|(key, _)| key.clone())
                .expect("resident view");
            let view = views.values.remove(&oldest).expect("resident view");
            views.bytes -= view.bytes;
            entries.drops.insert(view.family.clone(), record.clone());
            dropped.push(view);
        }
        dropped
    }
}
/// Aborts its task when dropped.
pub(crate) struct AbortOnDrop(pub(crate) futures::future::AbortHandle);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}
#[derive(Clone)]
pub(crate) struct ReadContext {
    pub cache: Arc<DecodedCache>,
    pub vectors: Option<Arc<crate::vector_locator::Sources>>,
    pub(crate) hot_graph: Option<crate::warm_graph::Scope>,
    pub(crate) cpu_nanos: Arc<std::sync::atomic::AtomicU64>,
    /// What each ANN tier's vector stage cost this query (Round F3), for the warm graph's heat.
    pub(crate) tier_costs: Arc<Mutex<Vec<crate::warm_graph::TierCost>>>,
    pub stats: Arc<CacheStats>,
    pub backend: Arc<bf_storage::BackendStats>,
    /// Whether segment reads in this context admit what they fetch into the block caches.
    /// Background one-pass scans (the recall sampler's exhaustive search) set it to false, so
    /// they cannot evict the blocks that queries reuse.
    pub admit: bool,
    /// Reads write to the disk block cache only, and decoded values are not kept (see
    /// `Engine::prime`).
    pub warm_disk: bool,
    pub ann_rows: Arc<std::sync::atomic::AtomicU64>,
    pub document_scan_rows: Arc<std::sync::atomic::AtomicU64>,
    /// Logical bytes served by the engine's provisioned ANN files.
    pub local_ann_bytes: Arc<std::sync::atomic::AtomicU64>,
    /// First search after opening a namespace; cold staged reranks can submit local I/O together.
    pub cold: bool,
    /// A discarded run that only warms caches (see `snapshot::SearchSpec`): it takes no part in
    /// warm-tier admission.
    pub(crate) speculative: bool,
    /// A cost or recall reference run (see [`ReadContext::ivf_reference`]): it reads through
    /// existing caches but is not a real touch of a namespace.
    pub(crate) reference: bool,
    /// Holds a speculative run that outlives the snapshot wave: dropped (and so aborted) when the
    /// request's last context clone goes.
    pub(crate) spec_guard: Arc<Mutex<Option<AbortOnDrop>>>,
    /// Released when the last clone of this context drops (see [`ReadContext::holding`]).
    pub(crate) hold: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// The cache generation this request began under (see [`Fence`]).
    pub(crate) generation: u64,
    /// Snapshot-local BM25 shadow masks, shared with segment search workers.
    /// Never retained in the decoded cache or reused by a later query.
    pub text_shadowed: Option<Arc<std::collections::BTreeMap<String, roaring::RoaringBitmap>>>,
    /// WAL summaries gathered for this query's immutable snapshot and schema.
    pub text_tail: Option<Arc<crate::text_tail::PreparedTail>>,
    /// The terms of that tail, by hash (see `tail_text_stats::TailRegistry`).
    pub(crate) text_registry: Option<Arc<crate::tail_text_stats::TailRegistry>>,
    /// Parsed tier maps handed from snapshot warming to this request's ANN plans. General
    /// cache eviction must not make the same request decode these large maps a second time.
    pub(crate) ann_memberships: Arc<Mutex<HashMap<String, Memberships>>>,
    /// Text work shared by the boosted subqueries of one multi-query (see `boosted::TextShare`).
    pub(crate) boost_share: Option<Arc<crate::boosted::TextShare>>,
}
pub(crate) type Memberships = Vec<Option<Arc<bf_vector::Membership>>>;
impl ReadContext {
    /// Exhaustive reference work reads through existing caches without admitting its scan.
    /// It cannot select an approximate graph or contribute graph CPU measurements.
    pub(crate) fn exhaustive(&self) -> Self {
        Self {
            admit: false,
            hot_graph: None,
            ..self.clone()
        }
    }
    /// A normal ANN cost reference with the optional graph disabled, on the same snapshot.
    pub(crate) fn ivf_reference(&self) -> Self {
        Self {
            hot_graph: None,
            reference: true,
            ..self.clone()
        }
    }
    /// A speculative run's context: the same caches, but fresh counters, no hot-graph scope, and
    /// no warm-tier admission, so the discarded run cannot touch the real request's accounting.
    pub(crate) fn speculative(&self) -> Self {
        Self {
            cpu_nanos: Arc::default(),
            tier_costs: Arc::default(),
            stats: Arc::default(),
            backend: Arc::default(),
            ann_rows: Arc::default(),
            document_scan_rows: Arc::default(),
            local_ann_bytes: Arc::default(),
            hot_graph: None,
            cold: true,
            speculative: true,
            spec_guard: Arc::default(),
            hold: None,
            ..self.clone()
        }
    }
    /// Keep `guard` alive until the last clone of this context is dropped, which is when every
    /// task that carries it has finished. A speculative run holds its query permit and its engine
    /// slot this way. Its advisory tasks are spawned, and aborting a spawned task cannot stop a
    /// poll that is already running, so a task can outlive the run that spawned it: if the slot
    /// were released with the run, such a task could insert decoded blocks after the next
    /// `drop_caches`, and a second speculation could start while it still worked.
    pub(crate) fn holding(mut self, guard: impl std::any::Any + Send + Sync) -> Self {
        self.hold = Some(Arc::new(guard));
        self
    }
    /// A context with fresh statistics that admits its reads.
    pub fn new(cache: Arc<DecodedCache>) -> Self {
        Self {
            generation: cache.fence.current(),
            cache,
            hot_graph: None,
            vectors: None,
            cpu_nanos: Arc::default(),
            tier_costs: Arc::default(),
            stats: Arc::default(),
            backend: Arc::default(),
            admit: true,
            warm_disk: PRIMING.try_with(|on| *on).unwrap_or(false),
            ann_rows: Arc::default(),
            document_scan_rows: Arc::default(),
            local_ann_bytes: Arc::default(),
            cold: false,
            speculative: false,
            reference: false,
            spec_guard: Arc::default(),
            hold: None,
            text_shadowed: None,
            text_tail: None,
            text_registry: None,
            ann_memberships: Arc::default(),
            boost_share: None,
        }
    }
}
tokio::task_local! {
    static CURRENT: ReadContext;
    /// Set while a query primes a namespace: contexts made inside it warm the disk cache only.
    static PRIMING: bool;
}
/// Run `future` so that the read contexts it makes warm the disk block cache and keep nothing
/// decoded in memory.
pub(crate) async fn priming<T>(future: impl Future<Output = T>) -> T {
    PRIMING.scope(true, future).await
}
/// True inside [`priming`]: the running query is the indexer's, not a client's, so it must feed
/// neither the warm graph's heat nor the recall sampler.
pub(crate) fn is_priming() -> bool {
    PRIMING.try_with(|on| *on).unwrap_or(false)
}
/// True in a context that only warms the disk block cache.
pub(crate) fn warming_disk() -> bool {
    CURRENT.try_with(|c| c.warm_disk).unwrap_or(false)
}
pub(crate) fn context() -> Option<ReadContext> {
    CURRENT.try_with(Clone::clone).ok()
}

/// Keep validated, immutable tier memberships for the current request, including subqueries.
pub(crate) fn retain_memberships(key: &str, members: Memberships) {
    if let Some(context) = context() {
        let old = context
            .ann_memberships
            .lock()
            .expect("request memberships lock")
            .insert(context.cache.key(key), members);
        drop(old);
    }
}

/// Reuse snapshot warming's maps even if filter dictionaries evicted their shared cache entries.
pub(crate) fn query_memberships(key: &str) -> Option<Memberships> {
    let context = context()?;
    context
        .ann_memberships
        .lock()
        .expect("request memberships lock")
        .get(&context.cache.key(key))
        .cloned()
}
/// Skip context cloning when this storage view has no ANN staging manager.
pub(crate) fn staging_context() -> Option<ReadContext> {
    CURRENT
        .try_with(|context| context.cache.staging.is_some().then(|| context.clone()))
        .ok()
        .flatten()
}
pub(crate) async fn scope<T>(context: ReadContext, future: impl Future<Output = T>) -> T {
    let backend = context.backend.clone();
    backend
        .scope("search", CURRENT.scope(context, future))
        .await
}
/// Let snapshot hints use the query cache without changing the caller's backend stage.
pub(crate) async fn scope_hints<T>(context: ReadContext, future: impl Future<Output = T>) -> T {
    CURRENT.scope(context, future).await
}
/// False inside a context whose reads must not fill the block caches.
pub(crate) fn admitting() -> bool {
    CURRENT.try_with(|c| c.admit).unwrap_or(true)
}
/// True only for a real, admitting query: speculative, reference, and non-admitting runs must
/// neither count as a touch of a namespace nor build and insert blocks on its behalf.
pub(crate) fn real_touch() -> bool {
    CURRENT
        .try_with(|c| c.admit && !c.speculative && !c.reference)
        .unwrap_or(true)
}
/// Whether the current run is a sighting for a compiled tier's admission: a real query is, but a
/// speculative run and a reference run (the graph's calibration replay and the recall sampler's
/// plain IVF comparison) are not, because neither is a touch of the namespace by traffic.
pub(crate) fn tier_sighting() -> bool {
    CURRENT
        .try_with(|c| !c.speculative && !c.reference)
        .unwrap_or(true)
}
pub(crate) fn stats() -> Arc<CacheStats> {
    CURRENT.try_with(|c| c.stats.clone()).unwrap_or_default()
}
pub(crate) fn get<T: Any + Send + Sync>(key: &str, logical_bytes: u64) -> Option<Arc<T>> {
    let context = context()?;
    let value = context.cache.get(key)?;
    context.stats.record_memory_hit(logical_bytes);
    Some(value)
}
/// A look at a cached value that does not refresh its place in the LRU (see [`DecodedCache::peek`]).
pub(crate) fn peek<T: Any + Send + Sync>(key: &str) -> Option<Arc<T>> {
    context()?.cache.peek(key)
}
/// Whether an entry of `bytes` would be admitted to the general LRU now: there is a cache that
/// keeps entries (not a disk warm), and the entry fits what the cache may hold.
pub(crate) fn can_hold(bytes: u64) -> bool {
    context().is_some_and(|c| !c.warm_disk && bytes <= c.cache.general_cap())
}
/// A small counter shared by every query that asks for `key`, or `None` when none can be shared
/// (no cache, a disk warm, or a cache that refused it): a counter that each query got fresh would
/// stay at zero, so a caller must decide without one.
pub(crate) fn shared<T: Any + Send + Sync>(key: &str, make: impl FnOnce() -> T) -> Option<Arc<T>> {
    let context = context()?;
    if context.warm_disk {
        return None;
    }
    if let Some(found) = context.cache.get(key) {
        return Some(found);
    }
    let made = context.cache.install(key, 64, Arc::new(make()), true);
    context
        .cache
        .peek::<T>(key)
        .filter(|held| Arc::ptr_eq(held, &made))
}
pub(crate) fn insert<T: Any + Send + Sync>(key: &str, bytes: u64, value: T) -> Arc<T> {
    let value = Arc::new(value);
    if let Some(context) = context()
        && !context.warm_disk
    {
        context.cache.insert(key, bytes, value.clone());
    }
    value
}

/// The current query's general decoded-cache budget (zero outside a query context).
pub(crate) fn capacity() -> u64 {
    context().map_or(0, |c| c.cache.budget)
}
/// Keep `value` unless the key is already held; concurrent callers share one winner, and the
/// rejected candidate is dropped after releasing the cache lock. For small markers: a complete
/// view goes through [`insert_view`].
pub(crate) fn insert_once<T: Any + Send + Sync>(key: &str, bytes: u64, value: T) -> Option<Arc<T>> {
    let context = context()?;
    if context.warm_disk {
        return None;
    }
    Some(context.cache.install(key, bytes, Arc::new(value), true))
}

/// Bytes the current query's cache keeps for complete resident views at most (zero outside a
/// query).
pub(crate) fn view_capacity() -> u64 {
    context().map_or(0, |c| c.cache.view_budget)
}
/// Bytes a complete view of this family and key may take now (zero outside a query).
pub(crate) fn view_room(family: &str, key: &str) -> u64 {
    context().map_or(0, |c| c.cache.view_room(family, key))
}
/// The resident view `key`, if one is held.
pub(crate) fn get_view<T: Any + Send + Sync>(key: &str) -> Option<Arc<T>> {
    let context = context()?;
    let value = context.cache.view(key)?;
    context.stats.record_memory_hit(0);
    Some(value)
}
/// Drop the resident view `key` and, with it, the admission sightings that built it, so a later
/// tier needs its own two queries. Returns whether a view was resident; `false` outside a query.
pub(crate) fn remove_view<T: Any + Send + Sync, S: Any + Send + Sync>(key: &str) -> bool {
    let Some(context) = context() else {
        return false;
    };
    let removed = context.cache.remove_view::<T>(key);
    if removed {
        context.cache.remove_if::<S>(key, |_| true);
    }
    removed
}
/// Reserve room for a complete resident view before building it (see
/// `DecodedCache::reserve_view`); `None` outside a query or when it would not be kept.
pub(crate) fn reserve_view(family: &str, key: &str, bytes: u64) -> Option<ViewReservation> {
    context()?.cache.reserve_view(family, key, bytes)
}
/// Grow an installed reservation for an admitting query, keeping the full general share.
pub(crate) fn grow_view(reservation: &ViewReservation, bytes: u64) -> bool {
    real_touch() && context().is_some_and(|c| c.cache.grow_view(reservation, bytes))
}
/// Keep a view built under `reservation`, replacing the other versions of its family; `None`
/// outside a query. The view must embed (a clone of) the reservation.
pub(crate) fn insert_view<T: Any + Send + Sync>(
    reservation: &ViewReservation,
    key: &str,
    value: Arc<T>,
) -> Option<Arc<T>> {
    Some(context()?.cache.install_view(reservation, key, value))
}

/// A generation-fenced predicate, isolated from large dictionary admission in the general LRU.
pub(crate) fn predicate(key: &str) -> Option<Arc<bf_vector::RoaringBitmap>> {
    let context = context()?;
    let value = context.cache.predicate(key)?;
    context
        .stats
        .record_memory_hit(value.serialized_size() as u64);
    Some(value)
}
pub(crate) fn insert_predicate(
    key: &str,
    value: bf_vector::RoaringBitmap,
) -> Arc<bf_vector::RoaringBitmap> {
    let value = Arc::new(value);
    if let Some(context) = context() {
        context.cache.insert_predicate(key, value.clone());
    }
    value
}

#[cfg(test)]
mod tests {
    /// Round TC1: only a real query is a sighting for a compiled tier. The graph's calibration
    /// replay and the recall sampler run a reference (plain IVF) query per sample, and each one
    /// used to count: it built a tier the next graph-served query released, 2,125 times in one
    /// replay on the NQ store.
    #[test]
    fn only_a_real_query_is_a_tier_sighting() {
        let cache = Arc::new(DecodedCache::new(1 << 20, 1));
        let real = ReadContext::new(cache);
        assert!(tier_sighting(), "no context: a plain call counts");
        assert!(CURRENT.sync_scope(real.clone(), tier_sighting));
        assert!(!CURRENT.sync_scope(real.ivf_reference(), tier_sighting));
        assert!(!CURRENT.sync_scope(real.speculative(), tier_sighting));
    }
    /// FL2 forced interleaving: a request that began before `clear` finishes its decode after it.
    /// Its inserts must not land, in any cache the clear emptied, and a request that began after
    /// the clear must still fill them.
    #[test]
    fn a_clear_fences_inserts_from_requests_that_began_before_it() {
        let cache = Arc::new(DecodedCache::new(1 << 20, 2));
        let scoped = Arc::new(cache.scoped("view"));
        let clock = ClockCache::<u32, u32>::new(1 << 20, |_| 8).fenced(cache.fence.clone());
        let old = ReadContext::new(cache.clone());
        let old_scoped = ReadContext::new(scoped.clone());
        cache.clear();
        let fresh = ReadContext::new(cache.clone());
        let column: Column = Arc::new(vec![Some(serde_json::json!(1))]);
        let fill = |context: ReadContext| {
            CURRENT.sync_scope(context, || {
                cache.insert_column("c", column.clone());
                cache.insert_predicate("p", Arc::new(bf_vector::RoaringBitmap::new()));
                insert("v", 8, 7u32);
                clock.insert(1, 1);
            });
        };
        let filled = || {
            (
                cache.column("c").is_some(),
                cache.predicate("p").is_some(),
                cache.get::<u32>("v").is_some(),
                clock.get(&1).is_some(),
            )
        };
        fill(old);
        assert_eq!(
            filled(),
            (false, false, false, false),
            "stale inserts landed"
        );
        // A scoped view shares the fence.
        CURRENT.sync_scope(old_scoped, || scoped.insert_column("c", column.clone()));
        assert!(scoped.column("c").is_none());
        // Outside any request nothing is stale.
        cache.insert_column("outside", column.clone());
        assert!(cache.column("outside").is_some());
        fill(fresh);
        assert_eq!(
            filled(),
            (true, true, true, true),
            "fresh inserts were dropped"
        );
    }
    #[test]
    fn a_speculative_context_shares_caches_but_not_counters_or_graph_scope() {
        use std::sync::atomic::Ordering::Relaxed;
        let real = ReadContext::new(Arc::new(DecodedCache::new(1 << 20, 2)));
        let spec = real.speculative();
        assert!(spec.speculative && spec.cold && spec.hot_graph.is_none() && !real.speculative);
        spec.cpu_nanos.fetch_add(5, Relaxed);
        spec.ann_rows.fetch_add(5, Relaxed);
        spec.local_ann_bytes.fetch_add(5, Relaxed);
        spec.document_scan_rows.fetch_add(5, Relaxed);
        assert_eq!(real.cpu_nanos.load(Relaxed), 0);
        assert_eq!(real.ann_rows.load(Relaxed), 0);
        assert_eq!(real.local_ann_bytes.load(Relaxed), 0);
        assert_eq!(real.document_scan_rows.load(Relaxed), 0);
        assert!(!Arc::ptr_eq(&real.stats, &spec.stats));
        assert!(!Arc::ptr_eq(&real.backend, &spec.backend));
        assert!(Arc::ptr_eq(&real.cache, &spec.cache));
    }
    use super::*;

    #[tokio::test]
    async fn warmed_memberships_belong_to_one_request_and_storage_scope() {
        let cache = Arc::new(DecodedCache::new(1024, 1));
        let first = ReadContext::new(cache.clone());
        let member =
            Arc::new(bf_vector::Membership::from_sparse_rows([(1, 0), (7, 1)], 2).unwrap());
        let weak = Arc::downgrade(&member);
        scope(first.clone(), async {
            retain_memberships("tier", vec![Some(member.clone())]);
            cache.clear();
            let reused = query_memberships("tier").unwrap();
            assert!(Arc::ptr_eq(reused[0].as_ref().unwrap(), &member));
        })
        .await;
        let another_scope = ReadContext {
            cache: Arc::new(cache.scoped("other")),
            ..first.clone()
        };
        scope(another_scope, async {
            assert!(query_memberships("tier").is_none());
        })
        .await;
        scope(ReadContext::new(cache), async {
            assert!(query_memberships("tier").is_none());
        })
        .await;
        drop(member);
        assert!(weak.upgrade().is_some());
        drop(first);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn recharge_resizes_one_entry_and_evicts_the_oldest_others() {
        // The general pool is a little over a third of 800 bytes.
        let cache = DecodedCache::new(800, 1);
        let budget = cache.budget;
        assert!((300..310).contains(&budget));
        let old = cache.install("old", 100, Arc::new(1u64), false);
        let grown = cache.install("grown", 100, Arc::new(2u64), false);
        let ptr = Arc::as_ptr(&grown) as *const () as usize;
        // A stale pointer changes nothing.
        cache.recharge::<u64>("grown", ptr + 8, 250);
        assert_eq!(cache.entries.lock().unwrap().bytes, 200);
        // Growing to 250 bytes evicts the older entry but never the grown one.
        cache.recharge::<u64>("grown", ptr, 250);
        assert!(cache.get::<u64>("old").is_none());
        assert_eq!(*cache.get::<u64>("grown").unwrap(), 2);
        assert_eq!(cache.entries.lock().unwrap().bytes, 250);
        // Shrinking releases the charge; a charge that cannot fit at all is ignored.
        cache.recharge::<u64>("grown", ptr, 40);
        assert_eq!(cache.entries.lock().unwrap().bytes, 40);
        assert!(!cache.recharge::<u64>("grown", ptr, budget + 1));
        assert_eq!(cache.entries.lock().unwrap().bytes, 40);
        drop(old);
    }
    fn views(cache: &DecodedCache) -> (u64, usize) {
        let v = cache.views.lock().unwrap();
        (v.bytes, v.values.len())
    }
    /// A test view: embeds its reservation, as a real tier does.
    struct Tier(u64, #[allow(dead_code)] ViewReservation);
    fn put(cache: &DecodedCache, family: &str, key: &str, bytes: u64, n: u64) -> Option<Arc<Tier>> {
        let reservation = cache.reserve_view(family, key, bytes)?;
        let tier = Arc::new(Tier(n, reservation.clone()));
        Some(cache.install_view(&reservation, key, tier))
    }
    fn has(cache: &DecodedCache, key: &str) -> bool {
        cache.view::<Tier>(key).is_some()
    }
    /// Whether a view would be admitted now (the reservation is released at once).
    fn admits(cache: &DecodedCache, family: &str, key: &str, bytes: u64) -> bool {
        cache.reserve_view(family, key, bytes).is_some()
    }
    #[test]
    fn growing_a_view_accounts_for_other_views_and_keeps_the_full_general_share() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (budget, general) = (cache.view_budget, cache.general_budget());
        for key in ["a", "b"] {
            put(&cache, key, key, budget / 4, 0).unwrap();
        }
        let wide = put(&cache, "wide", "wide", budget / 16, 0).unwrap();
        let growth = budget - general - cache.view_bytes();
        let pending = cache
            .reserve_view("pending", "pending", budget / 32)
            .unwrap();
        // Age the general entry past the recency window. Ordinary admission could take its space.
        cache.insert("general", general - 1, Arc::new(7u64));
        for _ in 0..=RECENT_ACCESSES {
            cache.get::<u64>("absent");
        }
        assert_eq!(cache.recent_general_bytes(), 0);
        assert!(!cache.grow_view(&wide.1, growth));
        assert_eq!(cache.general_cap(), general);
        assert_eq!(cache.get::<u64>("general").as_deref(), Some(&7));

        drop(pending);
        assert!(cache.grow_view(&wide.1, growth));
        assert_eq!(cache.general_cap(), general);
        assert_eq!(views(&cache), (budget - general, 3));
        assert_eq!(cache.get::<u64>("general").as_deref(), Some(&7));
        cache.clear();
        assert_eq!(cache.view_bytes(), budget / 16 + growth);
        assert!(!cache.grow_view(&wide.1, growth));
        drop(wide);
        assert_eq!(cache.view_bytes(), 0);
    }
    #[test]
    fn a_large_view_displaces_only_views_nobody_used_lately() {
        let cache = DecodedCache::new(1 << 20, 1);
        let budget = cache.view_budget;
        put(&cache, "a", "a1", budget / 4, 1).unwrap();
        put(&cache, "b", "b1", budget / 4, 2).unwrap();
        let _hot = put(&cache, "h", "h1", 10, 3).unwrap();
        let big = budget / 2;
        // `a` and `b` were used a moment ago, so the large view does not fit beside them: it is
        // refused up front, and nothing is evicted.
        assert!(!admits(&cache, "c", "c1", big));
        assert!(put(&cache, "c", "c1", big, 4).is_none());
        assert!(!has(&cache, "c1"));
        assert!(has(&cache, "a1") && has(&cache, "b1"));
        // After a long run of other accesses, `a` and `b` are stale and the view displaces them.
        for _ in 0..2 * RECENT_ACCESSES {
            assert!(has(&cache, "h1"));
        }
        // Both stale views were discounted. Even though removing just one would fit the view
        // pool's nominal budget, neither can stay and take room from the general entries.
        let charge = cache.reserve_view("c", "c1", big).unwrap();
        assert!(!has(&cache, "a1") && !has(&cache, "b1"));
        let kept = cache.install_view(&charge, "c1", Arc::new(Tier(4, charge.clone())));
        assert_eq!(kept.0, 4);
        assert!(has(&cache, "c1"));
        assert!(has(&cache, "h1"), "a recently used view stays");
        assert!(views(&cache).0 <= budget);
    }
    #[test]
    fn two_tiers_larger_than_half_the_pool_do_not_thrash() {
        let cache = DecodedCache::new(1 << 20, 1);
        let budget = cache.view_budget;
        let tier = budget / 2 + budget / 8;
        put(&cache, "a", "a1", tier, 1).unwrap();
        // Queries alternate between the two namespaces. B's tier is never built, and A's
        // stays resident.
        let mut built = 0;
        for _ in 0..4 * RECENT_ACCESSES {
            assert!(has(&cache, "a1"));
            if !has(&cache, "b1") && put(&cache, "b", "b1", tier, 2).is_some() {
                built += 1;
            }
        }
        assert_eq!(built, 0, "B must not displace the tier A is serving");
        assert!(has(&cache, "a1"));
        // Once A is no longer used, B takes the pool (A's own misses move the clock, not its use).
        let mut took = false;
        for _ in 0..2 * RECENT_ACCESSES {
            if !has(&cache, "b1") && put(&cache, "b", "b1", tier, 2).is_some() {
                took = true;
            }
        }
        assert!(took && has(&cache, "b1"));
        assert_eq!(views(&cache).1, 1);
    }
    #[test]
    fn the_same_attribute_in_two_namespaces_is_two_families() {
        // Both namespaces index "vector"; each tier's object key carries its namespace.
        let (a1, a2) = ("ns/a/segments/x/ann.1.bfa", "ns/a/segments/y/ann.2.bfa");
        let b1 = "ns/b/segments/z/ann.3.bfa";
        let (fa, fb) = (view_family("vector", a1), view_family("vector", b1));
        assert_ne!(fa, fb);
        assert_eq!(
            fa,
            view_family("vector", a2),
            "a reindex is the same family"
        );
        assert_ne!(fa, view_family("text", a1));
        // Both tiers fit the pool, so alternating queries find both resident and never rebuild:
        // before, one family held both, and each install dropped the other.
        let cache = DecodedCache::new(1 << 20, 1);
        let tier = cache.view_budget * 3 / 10;
        // A previously used namespace has gone quiet. If this stale view stays resident,
        // all three fit the nominal view budget, but they squeeze the general pool.
        put(&cache, "other", "old", cache.view_budget * 3 / 20, 0).unwrap();
        for _ in 0..=RECENT_ACCESSES {
            has(&cache, "nothing");
        }
        let mut builds = 0;
        let (mut held_a, mut held_b) = (None, None);
        for round in 0..64 {
            for (key, family, slot) in [(a1, &fa, &mut held_a), (b1, &fb, &mut held_b)] {
                if !has(&cache, key) {
                    builds += 1;
                    *slot = put(&cache, family, key, tier, round);
                    assert!(slot.is_some());
                }
            }
            load_readers(&cache);
        }
        assert_eq!(builds, 2);
        assert_eq!(views(&cache), (2 * tier, 2));
    }
    #[test]
    fn a_new_tier_version_replaces_its_predecessor_at_once() {
        let cache = DecodedCache::new(1 << 20, 1);
        let budget = cache.view_budget;
        let tier = budget / 2 + budget / 8;
        let old = put(&cache, "vector", "v1", tier, 1).unwrap();
        // The old version was used a moment ago, and the pool could not hold both, but a new
        // version of the same attribute replaces it: admitted up front and installed.
        assert!(has(&cache, "v1"));
        let new = put(&cache, "vector", "v2", tier, 2).unwrap();
        assert_eq!(new.0, 2);
        assert!(!has(&cache, "v1"), "the predecessor is gone");
        assert!(has(&cache, "v2"));
        assert_eq!(views(&cache), (tier, 1));
        // A concurrent query still holds the old version, which stays valid and stays charged
        // until it lets go.
        assert_eq!(old.0, 1);
        assert_eq!(cache.view_bytes(), 2 * tier);
        drop(old);
        assert_eq!(cache.view_bytes(), tier);
        // Another family's tier is not a version of it.
        assert!(!admits(&cache, "other", "v1", tier));
        // The pool empties with the cache; the charge follows the last holder.
        cache.clear();
        assert_eq!(views(&cache), (0, 0));
        assert_eq!(cache.view_bytes(), tier);
        drop(new);
        assert_eq!(cache.view_bytes(), 0);
    }
    #[test]
    fn a_build_is_charged_from_its_reservation_and_one_runs_per_family() {
        let cache = DecodedCache::new(1 << 20, 1);
        let tier = cache.view_budget / 2;
        let reservation = cache.reserve_view("f", "f1", tier).unwrap();
        assert_eq!(cache.view_bytes(), tier, "the build is charged");
        assert_eq!(cache.view_room("g", "g1"), tier);
        assert_eq!(cache.view_room("f", "f2"), 0);
        assert!(
            cache.reserve_view("f", "f2", 10).is_none(),
            "one build per family"
        );
        assert!(cache.reserve_view("g", "g1", 10).is_some());
        // Another large build is judged beside the one in progress.
        assert!(!admits(&cache, "g", "g1", tier + 1));
        // A build that fails gives the charge back.
        drop(reservation);
        assert_eq!(cache.view_bytes(), 0);
        assert!(cache.reserve_view("f", "f2", tier).is_some());
    }
    #[test]
    fn a_reservation_holds_its_room_against_entries_that_arrive_during_the_build() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let tier = budget - general / 2;
        // Admitted while the entries are quiet; the build then takes a while.
        let reservation = cache.reserve_view("t", "t1", tier).unwrap();
        let cap = cache.general_cap();
        assert_eq!(cap, budget - tier);
        // Hot entries arrive meanwhile. They are held to the cap as they come, so the install
        // seconds later evicts none of them: it used to trim the hot set and lose the tier.
        for i in 0..8 {
            cache.install(&format!("r{i}"), general / 8, Arc::new(i as u64), false);
        }
        let before = cache.entries.lock().unwrap().bytes;
        assert!(before <= cap);
        let tier = Arc::new(Tier(1, reservation.clone()));
        cache.install_view(&reservation, "t1", tier);
        assert_eq!(cache.entries.lock().unwrap().bytes, before);
        assert!(has(&cache, "t1"), "no hot entry was denied by a late trim");
    }
    #[test]
    fn removing_a_view_frees_its_charge_once_the_last_holder_is_done_and_admits_again() {
        let cache = DecodedCache::new(1 << 20, 1);
        let held = put(&cache, "t", "t1", 1000, 1).expect("admitted");
        assert_eq!(cache.view_bytes(), 1000);
        assert!(cache.remove_view::<Tier>("t1"));
        assert!(!has(&cache, "t1"));
        assert!(!cache.remove_view::<Tier>("t1"), "nothing left to remove");
        assert_eq!(views(&cache), (0, 0));
        // A query holding the view keeps the memory charged until it is done.
        assert_eq!(cache.view_bytes(), 1000);
        drop(held);
        assert_eq!(cache.view_bytes(), 0);
        assert!(
            put(&cache, "t", "t1", 1000, 2).is_some(),
            "the tier admits again"
        );
    }
    #[test]
    fn a_slab_build_keeps_new_views_out() {
        let cache = DecodedCache::new(1 << 20, 1);
        crate::auto_recluster::force_building(true);
        assert!(cache.reserve_view("t", "t1", 10).is_none());
        assert_eq!(
            cache.view_bytes(),
            0,
            "the refused reservation is not left charged"
        );
        crate::auto_recluster::force_building(false);
        assert!(cache.reserve_view("t", "t1", 10).is_some());
    }
    #[test]
    fn the_view_pool_is_charged_to_foreground_memory_and_the_general_pool_never_holds_a_view() {
        let cache = DecodedCache::new(1 << 20, 1);
        let budget = cache.view_budget;
        let kept = put(&cache, "a", "a1", budget / 2, 1).unwrap();
        assert_eq!(cache.view_bytes(), budget / 2);
        // A view larger than the general pool still fits the view pool, and the general pool
        // keeps its own bytes untouched.
        assert!(budget / 2 > cache.general_budget());
        assert_eq!(cache.entries.lock().unwrap().bytes, 0);
        drop(kept);
    }
    #[test]
    fn the_general_pool_and_the_view_pool_share_one_allowance() {
        // At 1 MiB the general pool is 393,216 bytes and the view pool 1,048,576.
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        // A hot set of readers fills the general pool. A tier that fits the view pool alone is
        // refused beside it (the 4 GiB hybrid case: both together was 4.2 GiB of anonymous
        // memory in a 4 GiB cgroup), and one that leaves them room is admitted.
        for i in 0..4 {
            cache.install(&format!("r{i}"), general / 4, Arc::new(i as u64), false);
        }
        assert!(cache.recent_general_bytes() >= general - 4);
        let tier = budget - general / 2;
        assert!(!admits(&cache, "t", "t1", tier));
        assert!(cache.view_room("t", "t1") < tier);
        assert!(admits(&cache, "t", "t1", budget - general));
        // Readers that nobody has used for the whole window no longer count against a tier.
        let quiet = DecodedCache::new(1 << 20, 1);
        quiet.install("old", general, Arc::new(1u64), false);
        quiet.install("hot", 10, Arc::new(2u64), false);
        for _ in 0..2 * RECENT_ACCESSES {
            quiet.get::<u64>("hot");
        }
        assert!(admits(&quiet, "t", "t1", tier));
        // A tier admitted while the pool is cold takes part of the shared allowance, so the
        // general pool is held to what is left.
        let cache = DecodedCache::new(1 << 20, 1);
        let kept = put(&cache, "t", "t1", tier, 9).unwrap();
        assert_eq!(cache.general_cap(), budget - tier);
        assert_eq!(cache.view_bytes(), tier);
        // Readers that then arrive and need more than that deny it room, and once the bytes they
        // are denied within a window reach the tier's own size, it is dropped.
        for i in 0..16 {
            cache.install(&format!("s{i}"), general / 4, Arc::new(i as u64), false);
        }
        assert_eq!(views(&cache), (0, 0), "the tier gives way to hot entries");
        assert!(!has(&cache, "t1"));
        // A query still holds it, so it stays charged until that query ends.
        assert_eq!(cache.view_bytes(), tier);
        drop(kept);
        assert_eq!(cache.general_cap(), general);
        for i in 16..24 {
            cache.install(&format!("s{i}"), general / 4, Arc::new(i as u64), false);
        }
        assert!(cache.entries.lock().unwrap().bytes > budget - tier);
        // It is not rebuilt while those entries are in use.
        assert!(!admits(&cache, "t", "t1", tier));
        cache.clear();
        assert!(admits(&cache, "t", "t1", tier));
    }
    /// Drop a tier that leaves the LRU room for two of these readers. The first two readers
    /// are denied by the tier, but the full general share can hold three.
    fn pressure_drop(cache: &DecodedCache, family: &str, key: &str, tier: u64) -> Arc<Tier> {
        let held = put(cache, family, key, tier, 0).unwrap();
        load_readers(cache);
        assert_eq!(views(cache), (0, 0), "the tier was dropped");
        held
    }

    fn load_readers(cache: &DecodedCache) {
        for i in 0..4 {
            load_reader(cache, i);
        }
    }

    fn load_reader(cache: &DecodedCache, i: u64) {
        let key = format!("h{i}");
        if cache.get::<u64>(&key).is_none() {
            cache.install(&key, cache.general_budget() * 3 / 10, Arc::new(i), false);
        }
    }

    #[test]
    fn a_dropped_tier_a_query_still_holds_still_counts_against_admission() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let tier = budget - general * 5 / 8;
        let held = pressure_drop(&cache, "a", "a1", tier);
        for _ in 0..=RECENT_ACCESSES {
            cache.get::<u64>("nothing");
        }
        assert_eq!(cache.recent_general_bytes(), 0);
        // With no general pressure left, only the dropped tier stands in the way. This
        // includes a small view, which used to bypass admission entirely.
        assert!(!admits(&cache, "b", "b1", budget / 4));
        assert_eq!(cache.view_bytes(), tier, "nothing was left charged");
        drop(held);
        assert!(admits(&cache, "b", "b1", budget / 4));
    }

    #[test]
    fn a_tier_dropped_for_hot_entries_is_not_rebuilt_while_they_stay_hot() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let tier = budget - general * 5 / 8;
        drop(pressure_drop(&cache, "a", "a1", tier));
        // The resident readers fit beside the tier. In this replay, queries also keep
        // requesting the denied readers, but try the view before their decodes complete.
        // Ordinary LRU eviction does not have to happen to preserve that pressure evidence.
        assert!(cache.entries.lock().unwrap().bytes + tier <= budget);
        let mut rebuilds = 0;
        for round in 0..8 * RECENT_ACCESSES {
            for reader in ["h0", "h1", "h2", "h3"] {
                cache.get::<u64>(reader);
            }
            if !has(&cache, "a1") && put(&cache, "a", "a1", tier, round).is_some() {
                rebuilds += 1;
                // After a second drop, the decodes beyond it are still pending. Let the
                // next retry see the same gap between resident readers and requested readers.
                for i in 0..4 {
                    load_reader(&cache, i);
                    if !has(&cache, "a1") {
                        break;
                    }
                }
            }
        }
        assert!(rebuilds <= 1, "the tier was rebuilt {rebuilds} times");
    }

    #[test]
    fn expired_pressure_cannot_be_revived_by_general_lru_churn() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let tier = budget - general * 5 / 8;
        drop(pressure_drop(&cache, "a", "a1", tier));
        assert!(!admits(&cache, "a", "a1", tier));
        for _ in 0..=RECENT_ACCESSES {
            cache.get::<u64>("nothing");
            has(&cache, "nothing");
        }
        // This churn evicts hot entries even with the LRU's full share. Do it before the
        // first reservation since the lapse, so a retry cannot be what clears the record.
        for i in 0..8 {
            cache.install("large", general * 3 / 5, Arc::new(i as u64), false);
            cache.install("other", general * 3 / 5, Arc::new(i as u64), false);
        }
        assert!(admits(&cache, "a", "a1", tier));
        assert!(cache.entries.lock().unwrap().drops.is_empty());
    }

    #[test]
    fn hybrid_pressure_in_one_family_leaves_room_for_another_namespace() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let a = cache.scoped("a");
        let b = cache.scoped("b");
        let (a_key, b_key) = ("ns/a/ann.bfa", "ns/b/ann.bfa");
        let a_family = view_family("vector", a_key);
        let b_family = view_family("vector", b_key);
        let tier = budget - general * 5 / 8;
        drop(pressure_drop(&a, &a_family, a_key, tier));
        assert_eq!(
            b.view_room(&b_family, b_key),
            budget - a.recent_general_bytes()
        );
        assert!(put(&b, &b_family, b_key, budget - general, 1).is_some());
        for _ in 0..2 * RECENT_ACCESSES {
            load_readers(&a);
            assert!(has(&b, b_key));
            assert!(!admits(&a, &a_family, a_key, tier));
        }
        assert_eq!(views(&cache), (budget - general, 1));
    }

    #[test]
    fn hybrid_pressure_keeps_other_resident_tiers_once_the_general_share_fits() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let a = cache.scoped("a");
        let b = cache.scoped("b");
        let total = budget - general * 5 / 8;
        let b_tier = total / 2;
        // B was installed first but used most recently. Only A needs to go.
        put(&b, "vector", "b1", b_tier, 1).unwrap();
        let held = put(&a, "vector", "a1", total - b_tier, 0).unwrap();
        assert!(has(&b, "b1"));
        load_readers(&a);
        assert!(!has(&a, "a1"));
        assert!(has(&b, "b1"));
        assert_eq!(
            cache.view_bytes(),
            total,
            "an in-flight query still holds A"
        );
        // A's in-flight charge still squeezes the LRU. Repeated denials must not evict B.
        for i in 4..12 {
            load_reader(&a, i);
        }
        drop(held);
        assert_eq!(cache.general_cap(), general);
        assert_eq!(views(&cache), (b_tier, 1));
        let entries = cache.entries.lock().unwrap();
        assert!(entries.active_drop(&a.key("vector")).is_some());
        assert!(entries.active_drop(&b.key("vector")).is_none());
    }

    #[test]
    fn a_replacement_reserved_before_a_pressure_drop_cannot_install() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let tier = budget - general * 5 / 8;
        put(&cache, "a", "a1", tier, 0).unwrap();
        let charge = cache.reserve_view("a", "a2", tier).unwrap();
        load_readers(&cache);
        assert!(!has(&cache, "a1"));
        let replacement = Arc::new(Tier(1, charge.clone()));
        let built = cache.install_view(&charge, "a2", replacement);
        assert_eq!(built.0, 1);
        assert!(!has(&cache, "a2"));
        drop((built, charge));
        assert_eq!(cache.view_bytes(), 0);
    }

    #[test]
    fn pressure_sizes_an_admissible_smaller_tier_even_when_victims_return() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let tier = budget - general * 5 / 8;
        drop(pressure_drop(&cache, "a", "a1", tier));
        // Two denied and two resident readers total more than the LRU could ever keep.
        assert!(admits(&cache, "a", "a1", budget - general));
        for reader in ["h0", "h1"] {
            cache.install(reader, general * 3 / 10, Arc::new(0u64), false);
        }
        // Returning victims are now resident. Sizing leaves exactly one full share, even
        // though fewer readers remain hot.
        for _ in 0..RECENT_ACCESSES {
            cache.get::<u64>("h0");
            cache.get::<u64>("h1");
        }
        assert!(cache.view_room("other", "o1") >= tier);
        let room = cache.view_room("a", "a1");
        assert_eq!(room, budget - general);
        assert!(!admits(&cache, "a", "a1", tier));
        assert!(put(&cache, "a", "a1", room, 1).is_some());
        assert!(has(&cache, "a1"));
    }

    #[test]
    fn ordinary_vector_lru_churn_does_not_drop_its_tier() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        let tier = budget - general * 5 / 8;
        put(&cache, "vector", "tier", tier, 0).unwrap();
        // Only one of these two buffers can fit even at the full general share. They evict
        // each other with or without the vector tier, which therefore stays resident.
        for i in 0..8 {
            cache.install("left", general * 3 / 5, Arc::new(i as u64), false);
            cache.install("right", general * 3 / 5, Arc::new(i as u64), false);
            assert!(has(&cache, "tier"));
        }
    }

    #[test]
    fn a_vector_only_workload_does_not_drop_its_own_tier() {
        let cache = DecodedCache::new(1 << 20, 1);
        let (general, budget) = (cache.general_budget(), cache.view_budget);
        // The tier leaves the general pool a quarter of its share, and the workload's own
        // general entries (small directory blocks) are a little larger than that: they evict
        // each other every pass, entries used lately among them.
        let tier = budget - general / 4;
        let kept = put(&cache, "t", "t1", tier, 1).unwrap();
        let cap = cache.general_cap();
        let (size, count) = (cap / 32, 34);
        for round in 0..8 * RECENT_ACCESSES {
            let i = round % count;
            if cache.get::<u64>(&format!("w{i}")).is_none() {
                cache.install(&format!("w{i}"), size, Arc::new(i), false);
            }
            assert!(has(&cache, "t1"), "round {round}: the tier dropped itself");
        }
        drop(kept);
    }
    #[test]
    fn atomic_resident_admission_shares_one_bounded_generation() {
        let cache = Arc::new(DecodedCache::new(192, 1));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8u64)
            .map(|i| {
                let (cache, barrier) = (cache.clone(), barrier.clone());
                std::thread::spawn(move || {
                    barrier.wait();
                    cache.install("generation", 64, Arc::new(i), true)
                })
            })
            .collect();
        let pinned: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(pinned.iter().all(|value| Arc::ptr_eq(value, &pinned[0])));
        assert_eq!(cache.entries.lock().unwrap().bytes, 64);
        assert_eq!(cache.entries.lock().unwrap().values.len(), 1);
        let other = cache
            .scoped("other")
            .install("generation", 64, Arc::new(99u64), true);
        assert_eq!(*other, 99);
        assert!(!Arc::ptr_eq(&other, &pinned[0]));
        cache.clear();
        assert!(cache.get::<u64>("generation").is_none());
        assert!(pinned.iter().all(|value| Arc::ptr_eq(value, &pinned[0])));
    }

    #[test]
    fn clock_initializes_once_across_threads_and_retries_errors() {
        let cache = Arc::new(ClockCache::<u64, u64>::new(64 * 1024, |_| 8));
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut threads = Vec::new();
        for _ in 0..8 {
            let cache = cache.clone();
            let calls = calls.clone();
            threads.push(std::thread::spawn(move || {
                assert_eq!(
                    cache.get_or_try_insert(42, || {
                        calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        Ok::<_, ()>(7)
                    }),
                    Ok(7)
                );
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(
            cache.get_or_try_insert(43, || Err::<u64, _>("retry")),
            Err("retry")
        );
        assert_eq!(cache.get(&43), None);
        assert_eq!(cache.get_or_try_insert(43, || Ok::<_, ()>(9)), Ok(9));
    }
    #[test]
    fn byte_budget_lru_type_separation_and_pinned_users() {
        let cache = DecodedCache::new(24, 1);
        let pinned = Arc::new(1u64);
        cache.insert("a", 4, pinned.clone());
        cache.insert("b", 4, Arc::new(2u64));
        assert_eq!(*cache.get::<u64>("a").unwrap(), 1);
        assert!(cache.get::<u32>("a").is_none());
        cache.insert("c", 4, Arc::new(3u64));
        assert!(cache.get::<u64>("b").is_none());
        cache.insert("oversize", 11, Arc::new(4u64));
        assert!(cache.get::<u64>("oversize").is_none());
        cache.insert("a", 8, Arc::new(5u64));
        assert!(cache.get::<u64>("c").is_none());
        assert_eq!(*pinned, 1);
        assert_eq!(cache.entries.lock().unwrap().bytes, 8);
    }

    #[test]
    fn clock_cache_bounds_bytes_and_gives_read_entries_a_second_chance() {
        // 64 shards of 100 bytes; every key below lands in one shard or another, so test the
        // invariants per shard through the public API: bytes stay bounded, and an entry read
        // since the last sweep survives the next eviction in its shard.
        let cache = ClockCache::<u64>::new(64 * 100, |_| 40);
        let key = |i: u32| (Arc::<str>::from("obj"), i);
        for i in 0..1000 {
            cache.insert(key(i), i as u64);
        }
        for shard in &cache.shards {
            let s = shard.lock().unwrap();
            assert!(s.bytes <= 100 && s.map.len() <= 2 && s.ring.len() == s.map.len());
        }
        // Find two keys in one shard, read the older, insert a third: the read one stays.
        let survivors: Vec<u32> = (0..1000)
            .filter(|i| cache.get(&key(*i)).is_some())
            .collect();
        let same = |a: u32, b: u32| std::ptr::eq(cache.shard(&key(a)), cache.shard(&key(b)));
        let (a, b) = survivors
            .iter()
            .flat_map(|&a| survivors.iter().map(move |&b| (a, b)))
            .find(|&(a, b)| a != b && same(a, b))
            .expect("a shard with two entries");
        let shard = cache.shard(&key(a));
        let older = *shard.lock().unwrap().ring.front().map(|(_, i)| i).unwrap();
        let newer = if older == a { b } else { a };
        for (_, _, hot) in shard.lock().unwrap().map.values_mut() {
            *hot = false;
        }
        assert_eq!(cache.get(&key(older)), Some(older as u64));
        let third = (1000..).find(|i| same(*i, a)).unwrap();
        cache.insert(key(third), 7);
        assert!(cache.get(&key(older)).is_some());
        assert!(cache.get(&key(newer)).is_none());
        assert_eq!(cache.get(&key(third)), Some(7));
        cache.clear();
        assert!(cache.get(&key(third)).is_none());
    }

    #[test]
    fn retired_metadata_drops_do_not_block_cache_hits() {
        use std::{sync::mpsc, thread, time::Duration};

        struct SlowDrop {
            entered: mpsc::Sender<()>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        impl Drop for SlowDrop {
            fn drop(&mut self) {
                let _ = self.entered.send(());
                let _ = self.release.lock().unwrap().recv();
            }
        }

        let cache = Arc::new(DecodedCache::new(1, 1));
        let (entered, dropping) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        cache.insert(
            "old",
            1,
            Arc::new(SlowDrop {
                entered,
                release: Mutex::new(resume),
            }),
        );
        let writer = cache.clone();
        let writer = thread::spawn(move || writer.insert("new", 1, Arc::new(9u64)));
        dropping.recv_timeout(Duration::from_secs(5)).unwrap();
        let (done, result) = mpsc::channel();
        let reader = thread::spawn(move || {
            done.send(cache.get::<u64>("new").map(|value| *value))
                .unwrap();
        });
        let observed = result.recv_timeout(Duration::from_secs(5));
        // Release the destructor before asserting, so a regression cannot leave
        // either thread stuck while the test unwinds.
        release.send(()).unwrap();
        writer.join().unwrap();
        reader.join().unwrap();
        assert!(matches!(observed, Ok(Some(9))));
    }
}

#[cfg(test)]
mod predicate_tests {
    use super::*;
    #[test]
    fn columns_borrow_unused_predicate_bytes_and_return_them_under_pressure() {
        let pool = PredicateColumns::new(16_384, 4096, Fence::default());
        let column = Arc::new(vec![None; 150]);
        for i in 0..3 {
            pool.insert_column(format!("column-{i}"), column.clone());
        }
        // All three fit the shared pool, although they exceed its old fixed column portion.
        assert!((0..3).all(|i| pool.column(&format!("column-{i}")).is_some()));
        let predicate: Predicate = Arc::new((0..100).map(|i| i * 65_537).collect());
        pool.insert_predicate("predicate".into(), predicate.clone());
        assert_eq!(pool.predicate("predicate"), Some(predicate));
        {
            let entries = pool.entries.lock().unwrap();
            assert_eq!(entries.columns.map.len(), 2);
            assert!(entries.columns.bytes + entries.predicates.bytes <= pool.budget);
        }
        // Replacing a large predicate with a small one immediately returns its unused bytes.
        pool.insert_predicate("predicate".into(), Arc::new((1..5).collect()));
        pool.insert_column("new-column".into(), column.clone());
        assert_eq!(pool.entries.lock().unwrap().columns.map.len(), 3);
        pool.insert_predicate(
            "oversized".into(),
            Arc::new((0..1000).map(|i| i * 65_537).collect()),
        );
        assert!(pool.predicate("oversized").is_none());
        assert_eq!(pool.entries.lock().unwrap().columns.map.len(), 3);
        pool.clear();
        let entries = pool.entries.lock().unwrap();
        assert_eq!(entries.columns.cap, pool.budget);
        assert_eq!(entries.columns.bytes + entries.predicates.bytes, 0);
    }

    #[test]
    fn columns_are_charged_for_their_string_heap_within_a_third_of_what_they_hold() {
        let text = "x".repeat(530);
        let block: Column = Arc::new(
            (0..256)
                .map(|i| (i % 7 != 0).then(|| serde_json::Value::String(text.clone())))
                .collect(),
        );
        let held: u64 = block
            .iter()
            .map(|v| match v {
                Some(serde_json::Value::String(s)) => s.capacity() as u64 + 32,
                _ => 32,
            })
            .sum();
        let charged = PredicateColumns::charge("docs#text#3", &Cached::Block(block));
        assert!(charged >= held, "{charged} < {held}");
        assert!(charged * 10 <= held * 13, "{charged} against {held}");
        let row = Cached::Row(Arc::new(Some(serde_json::Value::String(text))));
        let charged = PredicateColumns::charge("docs#text\x00300", &row);
        assert!((530 + 32..=(530 + 32) * 13 / 10 + 128).contains(&(charged as usize)));
    }

    /// The charge against jemalloc's own count of live bytes, for NQ-like text (a few hundred to a
    /// couple of thousand bytes per row); the two agree within 1.3 times either way (the charge counts
    /// string capacity, and jemalloc rounds up to a size class). Run alone, because every thread's allocations count:
    /// `cargo test -p bf-engine --release --lib charge_against_jemalloc -- --ignored --test-threads=1`.
    #[test]
    #[ignore]
    fn charge_against_jemalloc_allocated_bytes() {
        let live = || bf_alloc::stats().expect("jemalloc stats").allocated;
        let text = |i: usize| {
            let n = 150 + (i * 7919) % 1900;
            serde_json::Value::String("y".repeat(n))
        };
        let pool = PredicateColumns::new(1 << 40, 1024, Fence::default());
        let before = live();
        for b in 0..200usize {
            let block: Vec<_> = (0..256).map(|r| Some(text(b * 256 + r))).collect();
            pool.insert_column(format!("docs#text#{b}"), Arc::new(block));
        }
        let blocks = live() - before;
        let charged = pool.entries.lock().unwrap().columns.bytes;
        eprintln!(
            "blocks: charged {charged} against allocated {blocks} ({:.2}x)",
            charged as f64 / blocks as f64
        );
        assert!(charged * 13 >= blocks * 10 && blocks * 13 >= charged * 10);
        let pool = PredicateColumns::new(1 << 40, 1024, Fence::default());
        let before = live();
        let rows: Vec<_> = (0..50_000usize)
            .map(|r| (format!("docs#text\0{r}"), Arc::new(Some(text(r)))))
            .collect();
        pool.insert_rows(rows);
        let rows = live() - before;
        let charged = pool.entries.lock().unwrap().columns.bytes;
        eprintln!(
            "rows: charged {charged} against allocated {rows} ({:.2}x)",
            charged as f64 / rows as f64
        );
        assert!(charged * 13 >= rows * 10 && rows * 13 >= charged * 10);
    }

    #[test]
    fn rows_cache_values_and_known_nulls_and_never_answer_a_block_lookup() {
        let pool = PredicateColumns::new(1 << 20, 1024, Fence::default());
        let keys = [
            "a\0 1".to_string(),
            "a\0 2".to_string(),
            "a\0 3".to_string(),
        ];
        pool.insert_rows(vec![
            (keys[0].clone(), Arc::new(Some(serde_json::json!("hello")))),
            (keys[1].clone(), Arc::new(None)),
        ]);
        let got = pool.rows(&keys);
        assert_eq!(got[0].as_deref(), Some(&Some(serde_json::json!("hello"))));
        assert_eq!(got[1].as_deref(), Some(&None));
        assert!(got[2].is_none());
        assert!(pool.column(&keys[0]).is_none());
    }

    #[test]
    fn both_clock_and_hash_map_key_copies_are_charged_before_admission() {
        let pool = PredicateColumns::new(4096, 1024, Fence::default());
        let key = "key".repeat(200);
        pool.insert_predicate(key.clone(), Arc::new((0..1).collect()));
        assert!(pool.predicate(&key).is_none());
        pool.insert_column(key.clone(), Arc::new(vec![None; 96]));
        assert!(pool.column(&key).is_none());
    }

    #[test]
    fn concurrent_predicate_and_column_admission_obeys_the_shared_byte_limit() {
        let pool = Arc::new(PredicateColumns::new(65_536, 16_384, Fence::default()));
        std::thread::scope(|scope| {
            for thread in 0..8 {
                let pool = pool.clone();
                scope.spawn(move || {
                    for i in 0..100 {
                        let key = format!("{thread}-{i}");
                        pool.insert_column(key.clone(), Arc::new(vec![None; 100]));
                        pool.insert_predicate(key.clone(), Arc::new((0..100).collect()));
                        let _ = (pool.column(&key), pool.predicate(&key));
                        let entries = pool.entries.lock().unwrap();
                        assert!(entries.columns.bytes + entries.predicates.bytes <= pool.budget);
                        assert!(entries.predicates.bytes <= pool.protected);
                    }
                });
            }
        });
    }

    #[test]
    fn predicate_budget_survives_dictionary_churn_and_obeys_scope_and_clear() {
        let cache = DecodedCache::new(48 * 64 * 1024, 1);
        let rows = Arc::new((0..100).collect::<bf_vector::RoaringBitmap>());
        cache.insert_predicate("generation", rows.clone());
        for i in 0..4 {
            cache.insert(&format!("dictionary-{i}"), cache.budget, Arc::new(i));
        }
        assert_eq!(cache.predicate("generation").unwrap(), rows);
        let other = cache.scoped("other");
        assert!(other.predicate("generation").is_none());
        other.insert_predicate("generation", Arc::new((200..300).collect()));
        assert_ne!(other.predicate("generation").unwrap(), rows);
        let oversized = Arc::new((0..10_000).map(|r| r * 65_537).collect());
        cache.insert_predicate("oversized", oversized);
        assert!(cache.predicate("oversized").is_none());
        assert!(cache.columns.entries.lock().unwrap().predicates.bytes <= cache.columns.protected);
        cache.clear();
        assert!(cache.predicate("generation").is_none());
        assert!(other.predicate("generation").is_none());
        assert_eq!(rows.len(), 100);
    }
}
