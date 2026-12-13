//! BM25 statistics of the unindexed tail, kept between queries instead of recounted by each one.
//!
//! A query needs the tail's document count, total length, and document frequency of its few
//! terms, per text field. Walking every tail row and binary-searching each query term in it cost
//! rows times terms per query (about 360 ms of a 600 to 990 ms query on a 300,000-row tail). The
//! counts depend only on the tail, so this keeps them: per field, the document count, the total
//! length, and a term-to-document-frequency map over the whole tail. A query looks up its terms.
//!
//! The index remembers the tail it counted (a structurally shared clone of the row map). The
//! next query diffs its own tail against that one, which visits only what changed (`imbl` skips
//! shared nodes), and applies the changes as signed deltas: replaced and deleted rows subtract
//! their old analysis, new and replaced rows add theirs. The counts are integers, so the result is
//! exactly what a fresh walk gives. When the changes outnumber the tail's rows (a publication
//! drained it, or the schema changed), the index is rebuilt from the current rows instead.
//!
//! One index per namespace, shared by all its snapshots through [`crate::NamespaceState`]. The
//! index is immutable once published (its maps are persistent, so copying one is constant
//! time): a query copies the published one out under the lock, brings its copy up to its own
//! tail with no lock held, and publishes the copy, so the lock never spans parallel work.
//!
//! **One query does a given sync.** Without care, every query that starts before the first one
//! publishes would copy the base and count the same changes itself (on a 300,000-row tail after
//! a drain, eight queries tokenized it eight times). A query that finds the index it needs
//! missing registers a flight for its snapshot ([`TailTextStats::single_flight`]); queries on
//! that very snapshot wait for it and then read its published index. A query on another snapshot
//! counts its own change, as before (the later publication wins), and none falls back to walking
//! the rows. A flight ends when its guard drops, so a builder that is cancelled or panics hands
//! the work to the next query, and the counting runs on a pool of its own (so that a waiter can
//! never sit on a thread the builder needs).
//!
//! **Each new row is tokenized once.** The sync tokenizes a row to count it, and from those same
//! tokens makes the row's analysis and puts it in the analysis cache, so the prepared tail that
//! follows finds it there. A removed row is tokenized (its terms must leave the registry as
//! strings; its old analysis holds hashes only), and the prepared tail never tokenizes a removed
//! row. Writes use `try_lock` and skip on contention. A poisoned lock resets the slot, since a
//! panic may have left counts half-applied.
//!
//! The index holds one entry per distinct term in the tail, twice over: a hash map (what an
//! analysis is matched through) and a sorted set of the terms (so a prefix is a range scan).
//! Measured with the allocator on a 300,000-row tail of 316,957 distinct terms (`tw2b_memory`,
//! synthetic text with NQ's term count; the NQ passages themselves are not kept on the build
//! machine), the index is 47.9 MB: 151 bytes a term and 160 a row. The hash map is 27.3 MB (86
//! bytes a term), the sorted set 10.1 MB (32), and the term strings, which the two share, 10.1 MB
//! (32). That is 8.8 percent of the 543 MB the rows' analyses are charged (1,810 bytes a row), and
//! on NQ's 153.6 MB of logical tail bytes (the figure `drain::tail_limit` counts) about 0.31 of
//! them, not the 0.09 an earlier estimate gave. The analyses shrank by 705 bytes a row
//! (1.38 logical bytes per tail byte) when they became hashes, more than this adds, so the
//! headroom `drain::TAIL_AMPLIFICATION` keeps still holds.
//!
//! The index retains the previous tail's row map only until the next sync, and drops itself once
//! writes since the last sync outnumber the tail's rows ([`TailTextStats::note_writes`]), so a
//! flushed or churned tail is not kept alive by an idle index.
use crate::text::QueryTerms;
use crate::text_tail::{Analyzer, PreparedTail};
use bf_types::{Document, Id};
use bf_wal::NamespaceStats;
use std::collections::HashMap;
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicU64, Ordering},
};

#[derive(Default)]
pub(crate) struct TailTextStats {
    slot: Mutex<Slot>,
    writes: AtomicU64,
    /// Rows tokenized by index syncs, for the tests that count them (a row counted once is one).
    #[cfg(test)]
    tokenized: AtomicU64,
}

/// What the lock guards. The index is taken out while a sync counts, so the lock is never held
/// across the (parallel) counting.
#[derive(Default)]
struct Slot {
    index: Option<Arc<Index>>,
    /// Bumped by [`TailTextStats::clear`], so a sync that began before a drain does not put its
    /// stale index back.
    epoch: u64,
    /// The prepared tail of the latest snapshot a query asked about, for the next to extend.
    rows: Option<Rows>,
    /// The sync or rebuild under way, if any (see [`TailTextStats::single_flight`]).
    flight: Option<Flight>,
}

/// The sync or rebuild one query is doing for the rest: the thread doing it, for which snapshot
/// of the tail, and what the others wait on.
#[derive(Clone)]
struct Flight {
    owner: std::thread::ThreadId,
    target: imbl::OrdMap<Id, Arc<Document>>,
    done: Arc<Done>,
}

/// Set when a flight ends, whichever way.
#[derive(Default)]
struct Done {
    finished: Mutex<bool>,
    ended: Condvar,
}

impl Done {
    fn wait(&self) {
        let mut finished = self.finished.lock().unwrap_or_else(|p| p.into_inner());
        while !*finished {
            finished = self.ended.wait(finished).unwrap_or_else(|p| p.into_inner());
        }
    }
    fn finish(&self) {
        *self.finished.lock().unwrap_or_else(|p| p.into_inner()) = true;
        self.ended.notify_all();
    }
}

/// The right to do a piece of shared work. Dropping it (the work is done, or the query building
/// it panicked) ends the flight and wakes every query waiting on it, and the next one that still
/// needs the work takes over. Drop it only after every slot guard is released: it locks the slot.
pub(crate) struct FlightGuard<'a> {
    stats: &'a TailTextStats,
    done: Arc<Done>,
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        {
            let mut slot = self.stats.slot();
            if slot
                .flight
                .as_ref()
                .is_some_and(|f| Arc::ptr_eq(&f.done, &self.done))
            {
                slot.flight = None;
            }
        }
        self.done.finish();
    }
}

/// What [`TailTextStats::single_flight`] decided.
enum Turn<'a> {
    /// The work is already published: read it.
    Ready,
    /// Do the work. `None` when there is no flight to take (another is out for a different
    /// snapshot, or this thread owns it): the query works alone, as every query did before
    /// flights.
    Build(Option<FlightGuard<'a>>),
}

/// A prepared tail and the row map it was made from.
#[derive(Clone)]
struct Rows {
    docs: imbl::OrdMap<Id, Arc<Document>>,
    tail: Arc<PreparedTail>,
}

impl Slot {
    /// Forget everything after a poisoned lock. The epoch still moves forward, so a sync that
    /// began before the reset can never match a later epoch and put back its index.
    fn reset(&mut self) {
        *self = Slot {
            epoch: self.epoch + 1,
            ..Slot::default()
        };
    }
}

#[derive(Clone)]
struct Index {
    key: Arc<str>,
    docs: imbl::OrdMap<Id, Arc<Document>>,
    fields: HashMap<String, Field>,
    /// The terms of `fields`, as a snapshot for the queries that use this index.
    registry: Arc<TailRegistry>,
}

/// One term's entry in the registry: the distinct terms of the tail that have this hash, each
/// with the number of tail rows that contain it. Almost always one.
#[derive(Clone)]
enum Entry {
    One(Arc<str>, u64),
    /// Two or more distinct terms share the hash.
    Many(Arc<[(Arc<str>, u64)]>),
}

/// What a field of the tail holds, with every distinct term kept by hash.
///
/// **The guard that keeps hashed scoring exact.** A row's analysis holds each term as a 48-bit
/// hash and a count, so it cannot tell two terms with the same hash apart. This registry is the
/// proof that no query ever has to. It holds every distinct term of the tail (kept exact: each
/// row added or removed updates it with the row's real terms, so it never goes stale), under its
/// hash. For a query term `q` with hash `h`:
/// - no entry for `h`, or an entry that does not hold `q`: no row of the tail contains `q` (a row
///   that did would have put `q` under `h`), so its count is zero in every row;
/// - an entry that holds exactly `q`: `q` is the only term of the tail with hash `h`, so a row's
///   entry with hash `h` is `q`, with its exact count (the analysis never merged `q` with
///   another term, since there is none);
/// - an entry that holds `q` and others: a collision. A hash match proves nothing, so a match is
///   confirmed against the row's tokens, and a row without the hash still cannot contain `q`.
///
/// A prefix is the same: it matches the hashes of the registry's terms that start with it, and
/// only while none of them is shared with a term that does not (else every match is confirmed).
/// A document frequency is read from the entry, by the exact string. So a collision costs speed
/// and never changes a score, a count, or a document frequency.
///
/// The map is persistent (`imbl`), so a query takes a snapshot of it in constant time and a
/// later sync never waits for, or copies under, a query that is still scoring.
#[derive(Clone, Default)]
struct Field {
    documents: u64,
    total_length: u64,
    terms: Terms,
}

/// The distinct terms of a field of the tail, two ways: by hash (what a row's analysis is
/// matched through) and sorted (so a prefix is a range scan, not a pass over every term).
#[derive(Clone, Default)]
struct Terms {
    by_hash: imbl::HashMap<u64, Entry>,
    /// Exactly the terms held in `by_hash`, each sharing its string with its entry.
    sorted: imbl::OrdSet<Arc<str>>,
}

impl Field {
    fn add(&mut self, counts: Count) {
        self.documents += counts.documents;
        self.total_length += counts.total_length;
        for (hash, term, df) in counts.terms.into_terms() {
            let mut fresh = |term: Box<str>| {
                let term: Arc<str> = term.into();
                self.terms.sorted.insert(term.clone());
                term
            };
            let entry = match self.terms.by_hash.get(&hash) {
                None => Entry::One(fresh(term), df),
                Some(Entry::One(have, n)) if **have == *term => Entry::One(have.clone(), n + df),
                Some(Entry::One(have, n)) => {
                    Entry::Many([(have.clone(), *n), (fresh(term), df)].into())
                }
                Some(Entry::Many(group)) => {
                    let mut group: Vec<_> = group.to_vec();
                    match group.iter_mut().find(|(have, _)| **have == *term) {
                        Some((_, n)) => *n += df,
                        None => group.push((fresh(term), df)),
                    }
                    Entry::Many(group.into())
                }
            };
            self.terms.by_hash.insert(hash, entry);
        }
    }
    fn subtract(&mut self, counts: Count) {
        self.documents = self.documents.saturating_sub(counts.documents);
        self.total_length = self.total_length.saturating_sub(counts.total_length);
        for (hash, term, df) in counts.terms.into_terms() {
            let entry = match self.terms.by_hash.get(&hash) {
                Some(Entry::One(have, n)) if **have == *term => {
                    (*n > df).then(|| Entry::One(have.clone(), n - df))
                }
                Some(Entry::Many(group)) => {
                    let group: Vec<_> = group
                        .iter()
                        .filter_map(|(have, n)| {
                            if **have == *term {
                                (*n > df).then(|| (have.clone(), n - df))
                            } else {
                                Some((have.clone(), *n))
                            }
                        })
                        .collect();
                    // One term left under the hash: it is alone again.
                    match group.as_slice() {
                        [] => None,
                        [(only, n)] => Some(Entry::One(only.clone(), *n)),
                        _ => Some(Entry::Many(group.into())),
                    }
                }
                other => other.cloned(),
            };
            let kept = |entry: &Entry| match entry {
                Entry::One(have, _) => **have == *term,
                Entry::Many(group) => group.iter().any(|(have, _)| **have == *term),
            };
            if !entry.as_ref().is_some_and(kept) {
                self.terms.sorted.remove(&*term);
            }
            match entry {
                Some(entry) => self.terms.by_hash.insert(hash, entry),
                None => self.terms.by_hash.remove(&hash),
            };
        }
    }
    fn df(&self, term: &str) -> Option<u64> {
        match self.terms.by_hash.get(&bf_text::term_hash(term))? {
            Entry::One(have, n) => (**have == *term).then_some(*n),
            Entry::Many(group) => group.iter().find(|(have, _)| **have == *term).map(|g| g.1),
        }
    }
}

/// A snapshot of the registries of every field of the tail, for the query that synced them.
pub(crate) struct TailRegistry {
    fields: HashMap<String, Terms>,
}

impl TailRegistry {
    /// Tell `query`, a prepared query on `field`, which of its hash matches can be trusted.
    pub(crate) fn bind(&self, field: &str, query: &mut bf_text::PreparedQuery<'_>) {
        use bf_text::{PrefixMode, TermMode};
        let empty = Terms::default();
        let terms = self.fields.get(field).unwrap_or(&empty);
        query.bind(
            |term, hash| match terms.by_hash.get(&hash) {
                None => TermMode::Absent,
                Some(Entry::One(have, _)) if **have == *term => TermMode::Hash,
                Some(Entry::One(..)) => TermMode::Absent,
                Some(Entry::Many(group)) => {
                    if group.iter().any(|(have, _)| **have == *term) {
                        TermMode::Verify
                    } else {
                        TermMode::Absent
                    }
                }
            },
            |prefix| {
                // The terms that start with `prefix` are one run of the sorted set: a range scan
                // from the prefix, not a pass over every term of the field.
                let from = (
                    std::ops::Bound::Included(prefix),
                    std::ops::Bound::Unbounded,
                );
                let mut hashes = Vec::new();
                for term in terms.sorted.range::<_, str>(from) {
                    if !term.starts_with(prefix) {
                        break;
                    }
                    let hash = bf_text::term_hash(term);
                    if matches!(terms.by_hash.get(&hash), Some(Entry::Many(_))) {
                        // A row's entry could be a term that does not match.
                        return PrefixMode::Verify;
                    }
                    hashes.push(hash);
                }
                hashes.sort_unstable();
                if hashes.is_empty() {
                    PrefixMode::Absent
                } else {
                    PrefixMode::Hashes(hashes.into())
                }
            },
        );
    }
}

/// The counts of a set of rows, per field: what is added to or taken from a [`Field`].
#[derive(Default)]
struct Count {
    documents: u64,
    total_length: u64,
    terms: TermCounts,
    /// Scratch for [`Self::add_row`]: the probe table, each token's hash, and the positions of
    /// the row's distinct terms.
    table: Vec<u32>,
    hashes: Vec<u64>,
    distinct: Vec<u32>,
}

/// A hash passed through as it is: [`bf_text::term_hash`] already mixes its bits.
#[derive(Default, Clone, Copy)]
struct PassHasher(u64);
impl std::hash::Hasher for PassHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 << 8) | b as u64;
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
}

/// How many rows contain each distinct term of a set of rows, keyed by the term's hash so that a
/// row's terms are never hashed or compared as strings more than once (the string is kept for
/// the registry, which names terms exactly). Terms that share a hash are kept apart.
#[derive(Default)]
struct TermCounts {
    by_hash: std::collections::HashMap<u64, Counted, std::hash::BuildHasherDefault<PassHasher>>,
}

enum Counted {
    One(Box<str>, u64),
    Many(Vec<(Box<str>, u64)>),
}

impl TermCounts {
    fn bump(&mut self, hash: u64, term: &str, by: u64) {
        match self.by_hash.get_mut(&hash) {
            None => {
                self.by_hash.insert(hash, Counted::One(term.into(), by));
            }
            Some(Counted::One(have, n)) if **have == *term => *n += by,
            Some(slot @ Counted::One(..)) => {
                let Counted::One(have, n) = std::mem::replace(slot, Counted::Many(Vec::new()))
                else {
                    unreachable!()
                };
                *slot = Counted::Many(vec![(have, n), (term.into(), by)]);
            }
            Some(Counted::Many(group)) => {
                match group.iter_mut().find(|(have, _)| **have == *term) {
                    Some((_, n)) => *n += by,
                    None => group.push((term.into(), by)),
                }
            }
        }
    }
    /// Every distinct term with its hash and count.
    fn into_terms(self) -> impl Iterator<Item = (u64, Box<str>, u64)> {
        self.by_hash.into_iter().flat_map(|(hash, counted)| {
            let terms = match counted {
                Counted::One(term, n) => vec![(term, n)],
                Counted::Many(group) => group,
            };
            terms.into_iter().map(move |(term, n)| (hash, term, n))
        })
    }
}

impl Count {
    fn add_row(&mut self, tokens: &[bf_text::Token]) {
        self.documents += 1;
        self.total_length += tokens.len().max(1) as u64;
        // Find the row's distinct terms with a small open-addressed table of token positions
        // (cleared after each row), keyed by term hash: no string is sorted or hashed again.
        // Two tokens with one hash and different text are two terms, so the probe goes on past
        // an equal hash whose text differs.
        let size = (tokens.len() * 2).next_power_of_two().max(16);
        if self.table.len() < size {
            self.table.resize(size, 0);
        }
        let mask = size - 1;
        self.hashes.clear();
        self.distinct.clear();
        for (at, token) in tokens.iter().enumerate() {
            let hash = bf_text::term_hash(&token.text);
            self.hashes.push(hash);
            let mut slot = hash as usize & mask;
            loop {
                match self.table[slot] {
                    0 => {
                        self.table[slot] = at as u32 + 1;
                        self.distinct.push(at as u32);
                        break;
                    }
                    held => {
                        let held = held as usize - 1;
                        if self.hashes[held] == hash && tokens[held].text == token.text {
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
            }
        }
        self.table[..size].fill(0);
        for &at in &self.distinct {
            self.terms
                .bump(self.hashes[at as usize], &tokens[at as usize].text, 1);
        }
    }
    fn merge(&mut self, other: Count) {
        self.documents += other.documents;
        self.total_length += other.total_length;
        for (hash, term, count) in other.terms.into_terms() {
            self.terms.bump(hash, &term, count);
        }
    }
}

/// The counts of a set of rows, per field.
///
/// Each row is tokenized once. With `admit` (the rows being added), those tokens also make the
/// row's analysis and put it in the analysis cache, so the prepared tail that follows finds it
/// there and the row is not tokenized a second time. A row being removed has no analysis to keep:
/// its terms are needed as strings to take its counts back out of the registry (its old
/// analysis holds hashes only, which names a term only where no other shares the hash), and the
/// prepared tail never tokenizes a removed row.
fn tally(analyzer: &Analyzer, docs: &[&Arc<Document>], admit: bool) -> HashMap<String, Count> {
    let mut fields: HashMap<String, Count> = HashMap::new();
    let mut add = |name: &str, tokens: &[bf_text::Token]| match fields.get_mut(name) {
        Some(field) => field.add_row(tokens),
        None => fields.entry(name.to_owned()).or_default().add_row(tokens),
    };
    for doc in docs {
        if admit {
            analyzer.tail_counting(doc, &mut add);
        } else {
            for (name, tokens) in analyzer.field_tokens(doc) {
                add(name, &tokens);
            }
        }
    }
    fields
}

/// The pool that counts a large set of rows, apart from the query pool so that nothing a
/// counting thread could run is a query: a query waiting for a sync (see
/// [`TailTextStats::single_flight`]) can then never sit on a thread the sync needs. It runs only
/// counting jobs, which never block. The builder's own thread waits while the pool counts, so
/// the CPUs in use do not exceed the query pool's.
fn tally_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(crate::query_worker::workers().current_num_threads())
            .thread_name(|i| format!("bf-tally-{i}"))
            .build()
            .expect("tally pool")
    })
}

/// [`tally`], with large sets counted in parallel chunks on the [`tally_pool`] and merged.
fn tally_parallel(
    analyzer: &Analyzer,
    docs: &[&Arc<Document>],
    admit: bool,
) -> HashMap<String, Count> {
    use rayon::prelude::*;
    // The forced-collision mask is thread-local (see `bf_text::collisions`): fanning out would
    // hash on threads that have no mask and make the registry disagree with the analyses.
    #[cfg(test)]
    debug_assert!(
        !(bf_text::collisions::active() && docs.len() >= 4096),
        "a forced-collision test must stay under the 4,096-row fan-out"
    );
    if docs.len() < 4096 || !crate::fan_out() {
        return tally(analyzer, docs, admit);
    }
    let pool = tally_pool();
    let chunks = pool.current_num_threads();
    let parts: Vec<_> = pool.install(|| {
        docs.par_chunks(docs.len().div_ceil(chunks))
            .map(|chunk| tally(analyzer, chunk, admit))
            .collect()
    });
    let mut total: HashMap<String, Count> = HashMap::new();
    for part in parts {
        for (name, field) in part {
            total.entry(name).or_default().merge(field);
        }
    }
    total
}

impl TailTextStats {
    /// Lock the slot for a short, non-blocking section. A poisoned lock means a panic left the
    /// index half-updated, so forget it (the next sync rebuilds) instead of trusting it.
    fn slot(&self) -> std::sync::MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(|poisoned| {
            let mut guard = poisoned.into_inner();
            guard.reset();
            self.slot.clear_poison();
            guard
        })
    }

    /// Note `rows` upserts and deletes applied to the namespace. Once they outnumber the rows
    /// the index counted, the next sync would rebuild anyway, so drop the index (and the old row
    /// map it holds) now. A write never waits: if the slot is busy, the next sync catches up.
    pub(crate) fn note_writes(&self, rows: usize) {
        let seen = self.writes.fetch_add(rows as u64, Ordering::Relaxed) + rows as u64;
        let mut slot = match self.slot.try_lock() {
            Ok(slot) => slot,
            Err(std::sync::TryLockError::WouldBlock) => return,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                // Reset in place: locking again while this guard lives would deadlock.
                let mut slot = poisoned.into_inner();
                slot.reset();
                self.slot.clear_poison();
                slot
            }
        };
        if slot
            .index
            .as_ref()
            .is_some_and(|index| seen > index.docs.len() as u64)
        {
            slot.index = None;
        }
        if slot
            .rows
            .as_ref()
            .is_some_and(|rows| seen > rows.docs.len() as u64)
        {
            slot.rows = None;
        }
    }

    /// The prepared tail of `docs`: shared as it is when the last query asked about this very
    /// snapshot, extended by diff from the last one's otherwise, and gathered from scratch only
    /// when there is nothing to extend. Nothing waits: the lock is held to copy two handles out
    /// and to put the result back, never while analyzing, so two queries on different snapshots
    /// each build their own (the first to finish is kept, and the other's is dropped) rather than queue.
    pub(crate) fn prepared(
        &self,
        analyzer: &Analyzer,
        docs: &imbl::OrdMap<Id, Arc<Document>>,
    ) -> Arc<PreparedTail> {
        let (base, epoch) = {
            let slot = self.slot();
            (slot.rows.clone(), slot.epoch)
        };
        let mut tail = match &base {
            Some(base) if base.docs.ptr_eq(docs) && base.tail.key() == analyzer.key() => {
                if !base.tail.wants_repair() {
                    return base.tail.clone();
                }
                base.tail.clone()
            }
            Some(base) => Arc::new(analyzer.extend(&base.tail, &base.docs, docs)),
            None => Arc::new(analyzer.gather(docs)),
        };
        // Dead slots (evicted analyses) and stale ones (a same-content replace) only ever cost
        // the readers; once they have paid for it, make the slots good for everyone after. One
        // repair at a time per installed tail: a query that finds one under way reads as it is,
        // and the copies it would have made would only replace each other's analyses.
        let unchanged = |slot: &Slot| match (&slot.rows, &base) {
            (None, None) => true,
            (Some(now), Some(then)) => Arc::ptr_eq(&now.tail, &then.tail),
            _ => false,
        };
        let claim = base
            .as_ref()
            .filter(|_| tail.wants_repair())
            .and_then(|base| base.tail.claim())
            // A repair that finished since this query read the slot has made its own copy good.
            .filter(|_| unchanged(&self.slot()));
        if claim.is_some() {
            tail = Arc::new(analyzer.repair(&tail, docs));
        }
        let mut slot = self.slot();
        // Install over what this query started from, and nothing newer: a repair is a full pass,
        // and by its end another query may have installed a later snapshot (or this one's own
        // repair), which this copy must not replace. The epoch alone sees only a drain.
        if slot.epoch == epoch && unchanged(&slot) {
            slot.rows = Some(Rows {
                docs: docs.clone(),
                tail: tail.clone(),
            });
        }
        drop(slot);
        drop(claim);
        tail
    }

    /// Decide who does the sync or rebuild of the counts for the snapshot `docs`, which `ready`
    /// says is not yet published. A query that finds a flight under way for the very same
    /// snapshot waits for it to end, then looks again (the index is published by then, unless a
    /// write dropped it, in which case the next query builds). So a burst of queries on one
    /// snapshot after a drain or a schema change does one rebuild, not one each. A query on
    /// another snapshot works alone and unregistered, as every query did before.
    ///
    /// **Why waiting cannot deadlock.** A waiter blocks its thread, and a pool thread that waits
    /// for its pieces runs queued queries meanwhile, on top of what it was doing. Two things
    /// follow, and each is handled:
    /// - A query run on top of the builder's own thread (the builder waits for its counting, and
    ///   runs another query) would wait for a flight whose builder cannot resume until it
    ///   returns. It works alone instead: the flight's owner is this thread.
    /// - A query run on top of a thread that holds a piece of the builder's counting would hold
    ///   up that piece. So the counting runs on a pool of its own that runs nothing else
    ///   ([`tally_pool`]), and the builder needs no thread that could run a query.
    ///
    /// Flights are one at a time, so no two builders wait on each other, and the guard ends the
    /// flight even if its builder panics.
    fn single_flight(
        &self,
        docs: &imbl::OrdMap<Id, Arc<Document>>,
        ready: impl Fn(&Slot) -> bool,
    ) -> Turn<'_> {
        loop {
            let done = {
                let mut slot = self.slot();
                if ready(&slot) {
                    return Turn::Ready;
                }
                match &slot.flight {
                    None => {
                        let done = Arc::new(Done::default());
                        slot.flight = Some(Flight {
                            owner: std::thread::current().id(),
                            target: docs.clone(),
                            done: done.clone(),
                        });
                        return Turn::Build(Some(FlightGuard { stats: self, done }));
                    }
                    Some(flight)
                        if flight.owner != std::thread::current().id()
                            && flight.target.ptr_eq(docs) =>
                    {
                        flight.done.clone()
                    }
                    Some(_) => return Turn::Build(None),
                }
            };
            done.wait();
        }
    }

    /// Forget the counted tail (a publication has drained it), including one a sync has out.
    pub(crate) fn clear(&self) {
        let mut slot = self.slot();
        slot.index = None;
        slot.rows = None;
        slot.epoch += 1;
    }

    /// Add the tail's document count, total length, and the document frequency of each term in
    /// `terms` to `stats`, and return the registry of the tail's terms (which hash matches of a
    /// row's analysis the scoring can trust).
    ///
    /// The lock is held only to copy the published index out and to publish a new one, never
    /// while counting, so the parallel counting (which may run other queued queries on this
    /// thread while it joins) can never find the lock held by its own thread.
    pub(crate) fn adjust(
        &self,
        analyzer: &Analyzer,
        docs: &imbl::OrdMap<Id, Arc<Document>>,
        terms: &QueryTerms,
        stats: &mut NamespaceStats,
    ) -> Arc<TailRegistry> {
        let ready = |slot: &Slot| {
            slot.index
                .as_ref()
                .is_some_and(|index| index.key == *analyzer.key() && index.docs.ptr_eq(docs))
        };
        // Exactly one query does a given sync or rebuild: the rest wait for its published index
        // (the guard is released when this call ends, after the publication).
        let _flight = match self.single_flight(docs, ready) {
            Turn::Ready => None,
            Turn::Build(guard) => guard,
        };
        let (base, epoch) = {
            let slot = self.slot();
            self.writes.store(0, Ordering::Relaxed);
            (slot.index.clone(), slot.epoch)
        };
        let base = base.filter(|index| index.key == *analyzer.key());
        if let Some(index) = base.as_ref().filter(|index| index.docs.ptr_eq(docs)) {
            index.add_to(terms, stats);
            return index.registry.clone();
        }
        let mut index = base.map_or_else(
            || Index {
                key: analyzer.key().clone(),
                docs: Default::default(),
                fields: HashMap::new(),
                registry: Arc::new(TailRegistry {
                    fields: HashMap::new(),
                }),
            },
            |index| (*index).clone(),
        );
        let _tokenized = index.sync(analyzer, docs);
        #[cfg(test)]
        self.tokenized
            .fetch_add(_tokenized as u64, Ordering::Relaxed);
        index.add_to(terms, stats);
        let registry = index.registry.clone();
        let mut slot = self.slot();
        if slot.epoch == epoch {
            slot.index = Some(Arc::new(index));
        }
        registry
    }

    #[cfg(test)]
    fn resident_terms(&self) -> usize {
        let slot = self.slot();
        slot.index.as_ref().map_or(0, |index| {
            index.fields.values().map(|f| f.terms.by_hash.len()).sum()
        })
    }
}

impl Index {
    fn add_to(&self, terms: &QueryTerms, stats: &mut NamespaceStats) {
        for (name, field) in &self.fields {
            if field.documents == 0 {
                continue;
            }
            let out = stats.text.entry(name.clone()).or_default();
            out.documents += field.documents;
            out.total_length += field.total_length;
            for term in terms.get(name).into_iter().flatten() {
                if let Some(count) = field.df(term) {
                    *out.document_frequencies.entry(term.clone()).or_default() += count;
                }
            }
        }
    }

    /// Bring the counts to `docs`, and return how many rows were tokenized to do it.
    fn sync(&mut self, analyzer: &Analyzer, docs: &imbl::OrdMap<Id, Arc<Document>>) -> usize {
        let mut old: Vec<&Arc<Document>> = Vec::new();
        let mut new: Vec<&Arc<Document>> = Vec::new();
        for item in self.docs.diff(docs) {
            match item {
                imbl::ordmap::DiffItem::Add(_, doc) => new.push(doc),
                imbl::ordmap::DiffItem::Remove(_, doc) => old.push(doc),
                imbl::ordmap::DiffItem::Update { old: o, new: n } => {
                    old.push(o.1);
                    new.push(n.1);
                }
            }
        }
        if old.len() + new.len() > docs.len() {
            // Cheaper, and the only way to drop what a drained tail left behind.
            self.fields.clear();
            old.clear();
            new = docs.values().collect();
        }
        let (old_rows, new_rows) = (old.len(), new.len());
        if !old.is_empty() {
            for (name, field) in tally_parallel(analyzer, &old, false) {
                if let Some(have) = self.fields.get_mut(&name) {
                    have.subtract(field);
                }
            }
            self.fields.retain(|_, field| field.documents > 0);
        }
        if !new.is_empty() {
            for (name, field) in tally_parallel(analyzer, &new, true) {
                self.fields.entry(name).or_default().add(field);
            }
        }
        let tokenized = old_rows + new_rows;
        self.docs = docs.clone();
        self.registry = Arc::new(TailRegistry {
            fields: self
                .fields
                .iter()
                .map(|(name, field)| (name.clone(), field.terms.clone()))
                .collect(),
        });
        tokenized
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bf_types::Schema;
    use serde_json::json;

    fn schema() -> Schema {
        serde_json::from_value(json!({
            "text":{"type":"string","full_text_search":true},
            "other":{"type":"[]string","full_text_search":true}
        }))
        .unwrap()
    }

    fn row(rnd: &mut impl FnMut() -> u64, id: u64) -> Arc<Document> {
        let words = [
            "red", "fox", "blue", "a", "prefix", "été", "zz", "w1", "w2", "w3",
        ];
        let text = |rnd: &mut dyn FnMut() -> u64| {
            (0..rnd() % 9)
                .map(|_| words[(rnd() % words.len() as u64) as usize])
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut doc = json!({"id": id});
        match rnd() % 4 {
            0 => {}
            1 => doc["text"] = json!(null),
            _ => doc["text"] = json!(text(rnd)),
        }
        if rnd().is_multiple_of(2) {
            doc["other"] = json!([text(rnd), text(rnd)]);
        }
        Arc::new(serde_json::from_value(doc).unwrap())
    }

    /// The pre-index walk: tokenize every row and count it, as `adjust_reference` does.
    fn oracle(schema: &Schema, docs: &imbl::OrdMap<Id, Arc<Document>>) -> NamespaceStats {
        let mut stats = NamespaceStats::default();
        for doc in docs.values() {
            crate::text::tests::adjust_reference(&mut stats, doc, schema, true);
        }
        stats
    }

    fn via_index(
        slot: &TailTextStats,
        schema: &Schema,
        docs: &imbl::OrdMap<Id, Arc<Document>>,
        terms: &QueryTerms,
    ) -> NamespaceStats {
        let mut stats = NamespaceStats::default();
        let analyzer = Analyzer::new(schema);
        slot.adjust(&analyzer, docs, terms, &mut stats);
        stats
    }

    /// The two statistics agree on every field's documents, total length, and each term's df.
    fn same_counts(want: &NamespaceStats, got: &NamespaceStats, terms: &QueryTerms, at: &str) {
        for name in ["text", "other"] {
            let w = want.text.get(name).cloned().unwrap_or_default();
            let g = got.text.get(name).cloned().unwrap_or_default();
            assert_eq!(
                (w.documents, w.total_length),
                (g.documents, g.total_length),
                "{name} {at}"
            );
            for term in &terms[name] {
                assert_eq!(
                    w.document_frequencies.get(term).copied().unwrap_or(0),
                    g.document_frequencies.get(term).copied().unwrap_or(0),
                    "{name}.{term} {at}"
                );
            }
        }
    }

    /// Randomized inserts, replaces, and deletes (with drains between): the kept index gives
    /// exactly the counts of a fresh walk, for snapshots taken in order and out of order.
    /// The text of a document's `text` field, tokenized as the engine does.
    fn tokens_of_text(schema: &Schema, doc: &Document) -> Vec<bf_text::Token> {
        let cfg = schema["text"].text_config().unwrap();
        doc.get("text")
            .filter(|v| !v.is_null())
            .map(|v| crate::text::tokens(v, &cfg))
            .unwrap_or_default()
    }

    /// With hashes shrunk to three bits (so most distinct terms share one), document frequencies
    /// and BM25 scores through the registry stay bit-identical to the reference scorer, for exact
    /// terms, absent terms, and prefixes, across inserts, replaces, and deletes.
    #[test]
    fn forced_hash_collisions_never_change_a_count_or_a_score() {
        let schema = schema();
        let cfg = schema["text"].text_config().unwrap();
        let params = bf_text::FtsParams::default();
        bf_text::collisions::with_mask(0b111, || {
            let mut x: u64 = 0x2545F4914F6CDD1D;
            let mut rnd = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let slot = TailTextStats::default();
            let mut docs: imbl::OrdMap<Id, Arc<Document>> = Default::default();
            let mut collided = false;
            for step in 0..60u64 {
                for _ in 0..rnd() % 12 {
                    let id = rnd() % 50;
                    if rnd() % 5 == 0 {
                        docs.remove(&Id::Uint(id));
                    } else {
                        docs.insert(Id::Uint(id), row(&mut rnd, id));
                    }
                }
                let analyzer = Analyzer::new(&schema);
                let corpus = bf_text::CorpusStats::from_documents(
                    &docs
                        .values()
                        .map(|d| tokens_of_text(&schema, d))
                        .collect::<Vec<_>>(),
                );
                for raw in [
                    "red",
                    "fox red",
                    "été",
                    "missing",
                    "w1 w2 w3 a",
                    "pre",
                    "zz prefix",
                ] {
                    let terms: QueryTerms = [
                        (
                            "text".to_owned(),
                            crate::text::tokens(&json!(raw), &cfg)
                                .into_iter()
                                .map(|t| t.text)
                                .collect(),
                        ),
                        ("other".to_owned(), Default::default()),
                    ]
                    .into();
                    let mut got = NamespaceStats::default();
                    let registry = slot.adjust(&analyzer, &docs, &terms, &mut got);
                    sorted_is_exact(&registry);
                    collided |= registry
                        .fields
                        .values()
                        .any(|f| f.by_hash.values().any(|e| matches!(e, Entry::Many(_))));
                    same_counts(
                        &oracle(&schema, &docs),
                        &got,
                        &terms,
                        &format!("{raw} {step}"),
                    );
                    for prefix in [false, true] {
                        let query =
                            bf_text::Query::new(crate::text::tokens(&json!(raw), &cfg), prefix);
                        let mut scorer = bf_text::PreparedQuery::new(&query, &corpus, &params);
                        registry.bind("text", &mut scorer);
                        for doc in docs.values() {
                            let analysis = analyzer.tail(doc);
                            let tokens = tokens_of_text(&schema, doc);
                            let want = bf_text::score_document(&tokens, &query, &corpus, &params);
                            let got = analysis.fields.get("text").map_or(0.0, |terms| {
                                scorer.score(terms, || analyzer.tokens_of(doc, "text"))
                            });
                            // A missing field scores zero too (the reference sees no tokens).
                            let want = if analysis.fields.contains_key("text") {
                                want
                            } else {
                                0.0
                            };
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "{raw} prefix={prefix} {step}"
                            );
                        }
                    }
                }
            }
            assert!(collided, "the mask must have produced a collision");
        });
    }

    /// A tail whose rows hold a term more than 65,535 times, a non-ASCII term, an empty document,
    /// and a missing field, scored against the reference.
    #[test]
    fn long_counts_non_ascii_and_empty_rows_score_exactly() {
        let schema = schema();
        let cfg = schema["text"].text_config().unwrap();
        let params = bf_text::FtsParams::default();
        let mut docs: imbl::OrdMap<Id, Arc<Document>> = Default::default();
        let texts = [
            format!("{} 東京 été", "hot ".repeat(70_000)),
            "hot hot 東京".to_owned(),
            String::new(),
            "été été été".to_owned(),
        ];
        for (id, text) in texts.iter().enumerate() {
            docs.insert(
                Id::Uint(id as u64),
                Arc::new(serde_json::from_value(json!({"id": id, "text": text})).unwrap()),
            );
        }
        docs.insert(
            Id::Uint(9),
            Arc::new(serde_json::from_value(json!({"id": 9})).unwrap()),
        );
        let analyzer = Analyzer::new(&schema);
        let corpus = bf_text::CorpusStats::from_documents(
            &docs
                .values()
                .map(|d| tokens_of_text(&schema, d))
                .collect::<Vec<_>>(),
        );
        let slot = TailTextStats::default();
        for raw in ["hot", "東京", "été hot", "hot 東", "é", ""] {
            let terms: QueryTerms = [
                (
                    "text".to_owned(),
                    crate::text::tokens(&json!(raw), &cfg)
                        .into_iter()
                        .map(|t| t.text)
                        .collect(),
                ),
                ("other".to_owned(), Default::default()),
            ]
            .into();
            let mut got = NamespaceStats::default();
            let registry = slot.adjust(&analyzer, &docs, &terms, &mut got);
            same_counts(&oracle(&schema, &docs), &got, &terms, raw);
            for prefix in [false, true] {
                let query = bf_text::Query::new(crate::text::tokens(&json!(raw), &cfg), prefix);
                let mut scorer = bf_text::PreparedQuery::new(&query, &corpus, &params);
                registry.bind("text", &mut scorer);
                for doc in docs.values() {
                    let analysis = analyzer.tail(doc);
                    let want = if analysis.fields.contains_key("text") {
                        bf_text::score_document(
                            &tokens_of_text(&schema, doc),
                            &query,
                            &corpus,
                            &params,
                        )
                    } else {
                        0.0
                    };
                    let got = analysis.fields.get("text").map_or(0.0, |terms| {
                        scorer.score(terms, || analyzer.tokens_of(doc, "text"))
                    });
                    assert_eq!(got.to_bits(), want.to_bits(), "{raw} prefix={prefix}");
                }
            }
        }
        let long = analyzer.tail(&docs[&Id::Uint(0)]);
        assert_eq!(long.fields["text"].frequency("hot"), 70_000);
    }

    #[test]
    fn index_matches_a_fresh_walk_across_inserts_replaces_deletes_and_drains() {
        let schema = schema();
        let mut x: u64 = 0x9E3779B97F4A7C15;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let terms: QueryTerms = [
            (
                "text".to_owned(),
                ["red", "fox", "été", "missing"].map(String::from).into(),
            ),
            ("other".to_owned(), ["blue", "w1"].map(String::from).into()),
        ]
        .into();
        let slot = TailTextStats::default();
        let mut docs: imbl::OrdMap<Id, Arc<Document>> = Default::default();
        let mut history = vec![];
        for step in 0..400u64 {
            for _ in 0..rnd() % 40 {
                let id = rnd() % 300;
                match rnd() % 5 {
                    0 => {
                        docs.remove(&Id::Uint(id));
                    }
                    _ => {
                        docs.insert(Id::Uint(id), row(&mut rnd, id));
                    }
                }
            }
            if step % 97 == 96 {
                docs = docs
                    .iter()
                    .filter(|_| rnd() % 4 == 0)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
            }
            if step % 7 == 0 {
                history.push(docs.clone());
            }
            let want = oracle(&schema, &docs);
            let got = via_index(&slot, &schema, &docs, &terms);
            same_counts(&want, &got, &terms, &format!("step {step}"));
            if step % 50 == 49 {
                // An older snapshot (an eventual read racing a newer one) is counted exactly too.
                let old = &history[(rnd() % history.len() as u64) as usize];
                let want = oracle(&schema, old);
                let got = via_index(&slot, &schema, old, &terms);
                same_counts(&want, &got, &terms, &format!("old snapshot at step {step}"));
            }
        }
        // The vocabulary kept is the tail's: a drained tail leaves nothing.
        assert!(slot.resident_terms() > 0);
        via_index(&slot, &schema, &Default::default(), &terms);
        assert_eq!(slot.resident_terms(), 0);
    }

    /// Writes beyond the tail's size release the old row map instead of keeping it alive.
    #[test]
    fn churn_since_the_last_sync_drops_the_index() {
        let schema = schema();
        let slot = TailTextStats::default();
        let doc =
            Arc::new(serde_json::from_value::<Document>(json!({"id":1,"text":"red"})).unwrap());
        let mut docs: imbl::OrdMap<Id, Arc<Document>> =
            [(Id::Uint(1), doc.clone())].into_iter().collect();
        via_index(&slot, &schema, &docs, &QueryTerms::new());
        drop(std::mem::take(&mut docs));
        assert_eq!(
            Arc::strong_count(&doc),
            2,
            "the index holds the tail it counted"
        );
        slot.note_writes(1);
        assert_eq!(
            Arc::strong_count(&doc),
            2,
            "one write is within the tail's size"
        );
        slot.note_writes(1);
        assert_eq!(
            Arc::strong_count(&doc),
            1,
            "the index let go of the old tail"
        );
    }

    /// A panic that poisons the lock leaves no half-applied index behind: the next call
    /// rebuilds and counts exactly.
    #[test]
    fn a_poisoned_lock_resets_the_index() {
        let schema = schema();
        let slot = Arc::new(TailTextStats::default());
        let mut rnd = {
            let mut x = 12345u64;
            move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            }
        };
        let docs: imbl::OrdMap<Id, Arc<Document>> = (0..50)
            .map(|id| (Id::Uint(id), row(&mut rnd, id)))
            .collect();
        let terms: QueryTerms = [
            ("text".to_owned(), ["red", "fox"].map(String::from).into()),
            ("other".to_owned(), ["blue"].map(String::from).into()),
        ]
        .into();
        via_index(&slot, &schema, &docs, &terms);
        assert!(slot.resident_terms() > 0);
        let held = slot.clone();
        let _ = std::thread::spawn(move || {
            let mut guard = held.slot.lock().unwrap();
            // A half-applied update: counts that no tail has.
            Arc::make_mut(guard.index.as_mut().unwrap()).fields.clear();
            panic!("poison");
        })
        .join();
        assert!(slot.slot.is_poisoned());
        slot.note_writes(1);
        let got = via_index(&slot, &schema, &docs, &terms);
        same_counts(&oracle(&schema, &docs), &got, &terms, "after poison");
        assert!(!slot.slot.is_poisoned());
        assert!(slot.resident_terms() > 0);
    }

    /// A poison reset moves the epoch forward, so a sync from before it cannot put back a
    /// stale index even after later drains.
    #[test]
    fn a_poison_reset_moves_the_epoch_forward() {
        let mut slot = Slot {
            epoch: 3,
            ..Slot::default()
        };
        slot.reset();
        assert_eq!(slot.epoch, 4);
    }

    /// Readers and writers on one namespace, on the real query pool, with tails big enough that
    /// counting fans out (5,000 rows or more). Counting used to run under the index's mutex, so
    /// a worker that joined by stealing another query hung on it. Every call must finish, with
    /// exact counts.
    #[test]
    fn concurrent_readers_and_writers_on_the_query_pool_finish_and_count_exactly() {
        use std::sync::atomic::AtomicUsize;
        let schema = schema();
        let analyzer = Arc::new(Analyzer::new(&schema));
        let slot = Arc::new(TailTextStats::default());
        let terms: Arc<QueryTerms> = Arc::new(
            [
                ("text".to_owned(), ["red", "fox"].map(String::from).into()),
                ("other".to_owned(), ["blue"].map(String::from).into()),
            ]
            .into(),
        );
        let mut rnd = {
            let mut x = 0xDEADBEEFu64;
            move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            }
        };
        // Snapshots of a growing, churning tail: 5,000 rows, then rounds of 1,000 more.
        let mut docs: imbl::OrdMap<Id, Arc<Document>> = (0..5_000)
            .map(|id| (Id::Uint(id), row(&mut rnd, id)))
            .collect();
        let mut snapshots = vec![];
        for round in 0..6u64 {
            for id in 0..1_000 {
                let id = 5_000 + round * 1_000 + id;
                docs.insert(Id::Uint(id), row(&mut rnd, id));
            }
            for id in (0..200).map(|k| k * 7 + round) {
                docs.insert(Id::Uint(id), row(&mut rnd, id));
            }
            snapshots.push(Arc::new(docs.clone()));
        }
        let wants: Vec<_> = snapshots.iter().map(|d| oracle(&schema, d)).collect();
        let wants = Arc::new(wants);
        let snapshots = Arc::new(snapshots);
        let done = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = std::sync::mpsc::channel();
        let pool = crate::query_worker::workers();
        let jobs = pool.current_num_threads() * 6;
        for job in 0..jobs {
            let (slot, analyzer, terms, snapshots, wants, done, tx) = (
                slot.clone(),
                analyzer.clone(),
                terms.clone(),
                snapshots.clone(),
                wants.clone(),
                done.clone(),
                tx.clone(),
            );
            // Queued like a query future: a worker runs it inline from `spawn_fifo`.
            pool.spawn_fifo(move || {
                let which = job % snapshots.len();
                let docs = &snapshots[which];
                let mut stats = NamespaceStats::default();
                slot.note_writes(1);
                slot.adjust(&analyzer, docs, &terms, &mut stats);
                same_counts(&wants[which], &stats, &terms, &format!("job {job}"));
                done.fetch_add(1, Ordering::Relaxed);
                tx.send(()).unwrap();
            });
        }
        drop(tx);
        // A writer thread hammering note_writes while the readers run.
        let writer = {
            let slot = slot.clone();
            let done = done.clone();
            std::thread::spawn(move || {
                while done.load(Ordering::Relaxed) < jobs {
                    slot.note_writes(1);
                    std::thread::yield_now();
                }
            })
        };
        for n in 0..jobs {
            rx.recv_timeout(std::time::Duration::from_secs(120))
                .unwrap_or_else(|_| panic!("deadlock: only {n} of {jobs} finished"));
        }
        writer.join().unwrap();
    }

    /// The sorted set of every field holds exactly the terms of its hash map.
    fn sorted_is_exact(registry: &TailRegistry) {
        for (name, terms) in &registry.fields {
            let mut want: Vec<Arc<str>> = terms
                .by_hash
                .values()
                .flat_map(|e| match e {
                    Entry::One(t, _) => vec![t.clone()],
                    Entry::Many(g) => g.iter().map(|(t, _)| t.clone()).collect(),
                })
                .collect();
            want.sort();
            let got: Vec<Arc<str>> = terms.sorted.iter().cloned().collect();
            assert_eq!(got, want, "sorted terms of {name}");
        }
    }

    /// `rows` rows of `words` words each, from a vocabulary of `vocab` made-up words.
    fn passages(rows: u64, words: u64, vocab: u64, salt: u64) -> imbl::OrdMap<Id, Arc<Document>> {
        // Base-26 digits, so every number is its own word.
        let word = |mut n: u64| -> String {
            let mut word = String::new();
            while n > 0 || word.len() < 3 {
                word.push((b'a' + (n % 26) as u8) as char);
                n /= 26;
            }
            word
        };
        let mut x = 0x2545F4914F6CDD1Du64 ^ salt;
        let mut docs = imbl::OrdMap::new();
        for id in 0..rows {
            let text: Vec<String> = (0..words)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    word(x % vocab)
                })
                .collect();
            let doc = serde_json::from_value(json!({"id": id, "text": text.join(" ")})).unwrap();
            docs.insert(Id::Uint(id), Arc::new(doc));
        }
        docs
    }

    fn text_terms() -> QueryTerms {
        [
            ("text".to_owned(), ["abc".to_owned()].into()),
            ("other".to_owned(), Default::default()),
        ]
        .into()
    }

    /// A burst of concurrent queries on one snapshot does one sync, not one each, and each still
    /// gets exact counts. Rows are counted through `tokenized`: eight unshared syncs would be
    /// eight times the rows.
    #[test]
    fn a_burst_of_queries_does_one_rebuild() {
        use std::sync::Barrier;
        let schema = schema();
        let docs = passages(6_000, 12, 3_000, 1);
        let want = oracle(&schema, &docs);
        let slot = Arc::new(TailTextStats::default());
        let analyzer = Arc::new(Analyzer::new(&schema));
        let terms = text_terms();
        for round in 0..2 {
            // Round 1 is a drain: the same slot, a tail that shares no row with the last one.
            let docs = if round == 0 {
                docs.clone()
            } else {
                passages(6_000, 12, 3_000, 2)
            };
            let want = if round == 0 {
                want.clone()
            } else {
                oracle(&schema, &docs)
            };
            let before = slot.tokenized.load(Ordering::Relaxed);
            let barrier = Arc::new(Barrier::new(8));
            std::thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| {
                        barrier.wait();
                        let mut stats = NamespaceStats::default();
                        slot.adjust(&analyzer, &docs, &terms, &mut stats);
                        same_counts(&want, &stats, &terms, "burst");
                    });
                }
            });
            let done = slot.tokenized.load(Ordering::Relaxed) - before;
            assert_eq!(done, docs.len() as u64, "round {round}: rows tokenized");
        }
    }

    /// A builder that is dropped (cancelled) or panics releases its flight: a waiting query
    /// takes over and builds, and nothing deadlocks.
    #[test]
    fn a_cancelled_or_panicking_builder_hands_over() {
        let schema = schema();
        let docs = passages(1_000, 8, 500, 3);
        let want = oracle(&schema, &docs);
        let analyzer = Analyzer::new(&schema);
        let terms = text_terms();
        for panics in [false, true] {
            let slot = TailTextStats::default();
            let Turn::Build(Some(guard)) = slot.single_flight(&docs, |_| false) else {
                panic!("the first query builds");
            };
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let mut stats = NamespaceStats::default();
                    slot.adjust(&analyzer, &docs, &terms, &mut stats);
                    same_counts(&want, &stats, &terms, "after the handover");
                    tx.send(()).unwrap();
                });
                // The waiter is held while the flight is out.
                assert!(
                    rx.recv_timeout(std::time::Duration::from_millis(300))
                        .is_err()
                );
                assert_eq!(slot.tokenized.load(Ordering::Relaxed), 0);
                if panics {
                    let died = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                        let _guard = guard;
                        panic!("the builder died");
                    }));
                    assert!(died.is_err());
                } else {
                    drop(guard);
                }
                rx.recv_timeout(std::time::Duration::from_secs(60))
                    .expect("the waiter took over");
            });
            assert_eq!(slot.tokenized.load(Ordering::Relaxed), docs.len() as u64);
        }
    }

    /// A query on a thread that already owns the flight (a pool thread that waited for its
    /// counting and ran another query) works alone instead of waiting for itself.
    #[test]
    fn a_query_nested_in_its_own_flight_does_not_wait() {
        let schema = schema();
        let docs = passages(500, 8, 300, 4);
        let slot = TailTextStats::default();
        let analyzer = Analyzer::new(&schema);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _guard = slot.single_flight(&docs, |_| false);
                let mut stats = NamespaceStats::default();
                slot.adjust(&analyzer, &docs, &text_terms(), &mut stats);
                same_counts(&oracle(&schema, &docs), &stats, &text_terms(), "nested");
                tx.send(()).unwrap();
            });
            rx.recv_timeout(std::time::Duration::from_secs(60))
                .expect("no self-wait");
        });
    }

    /// A query on another snapshot than the flight's does not wait for it: it works alone.
    #[test]
    fn a_query_on_another_snapshot_does_not_wait() {
        let schema = schema();
        let (a, b) = (passages(500, 8, 300, 4), passages(500, 8, 300, 5));
        let slot = TailTextStats::default();
        let analyzer = Analyzer::new(&schema);
        let _flight = slot.single_flight(&a, |_| false);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut stats = NamespaceStats::default();
                slot.adjust(&analyzer, &b, &text_terms(), &mut stats);
                same_counts(&oracle(&schema, &b), &stats, &text_terms(), "alone");
                tx.send(()).unwrap();
            });
            rx.recv_timeout(std::time::Duration::from_secs(60))
                .expect("no wait for another snapshot's flight");
        });
    }

    /// A row is tokenized once for the index and the prepared tail together.
    #[tokio::test]
    async fn a_new_row_is_tokenized_once_for_the_counts_and_the_analysis() {
        let schema = schema();
        let docs = passages(300, 8, 200, 5);
        let context = crate::read_cache::ReadContext::new(Arc::new(
            crate::read_cache::DecodedCache::new(1 << 28, 2),
        ));
        crate::read_cache::scope(context, async {
            let analyzer = Analyzer::new(&schema);
            let slot = TailTextStats::default();
            crate::text_tail::TOKENIZED.with(|n| n.set(0));
            let mut stats = NamespaceStats::default();
            slot.adjust(&analyzer, &docs, &text_terms(), &mut stats);
            let tail = slot.prepared(&analyzer, &docs);
            assert_eq!(tail.rows.len(), 300);
            assert_eq!(tail.dead(), 0);
            assert_eq!(crate::text_tail::TOKENIZED.with(|n| n.get()), 300);
            // Reading every row through the tail analyzes nothing more.
            for (i, doc) in docs.values().enumerate() {
                analyzer.tail_in(&tail, i, doc);
            }
            assert_eq!(crate::text_tail::TOKENIZED.with(|n| n.get()), 300);
        })
        .await;
    }

    /// A prefix over a registry of tens of thousands of terms binds the same hashes a full scan
    /// would, and scores every row exactly as the reference does.
    #[test]
    fn a_prefix_over_a_large_registry_scores_exactly() {
        let schema = schema();
        let cfg = schema["text"].text_config().unwrap();
        let params = bf_text::FtsParams::default();
        let docs = passages(2_000, 40, 60_000, 6);
        let slot = TailTextStats::default();
        let analyzer = Analyzer::new(&schema);
        let mut stats = NamespaceStats::default();
        let registry = slot.adjust(&analyzer, &docs, &text_terms(), &mut stats);
        sorted_is_exact(&registry);
        let terms = &registry.fields["text"];
        assert!(terms.sorted.len() > 20_000, "{} terms", terms.sorted.len());
        let corpus = bf_text::CorpusStats::from_documents(
            &docs
                .values()
                .map(|d| tokens_of_text(&schema, d))
                .collect::<Vec<_>>(),
        );
        for prefix in ["ab", "q", "zzz", "w", "nothingstartswiththis"] {
            let range = terms
                .sorted
                .range::<_, str>((
                    std::ops::Bound::Included(prefix),
                    std::ops::Bound::Unbounded,
                ))
                .take_while(|t| t.starts_with(prefix))
                .count();
            let scan = terms
                .sorted
                .iter()
                .filter(|t| t.starts_with(prefix))
                .count();
            assert_eq!(range, scan, "{prefix}");
            let query = bf_text::Query::new(crate::text::tokens(&json!(prefix), &cfg), true);
            let mut scorer = bf_text::PreparedQuery::new(&query, &corpus, &params);
            registry.bind("text", &mut scorer);
            for doc in docs.values().step_by(7) {
                let analysis = analyzer.tail(doc);
                let want = bf_text::score_document(
                    &tokens_of_text(&schema, doc),
                    &query,
                    &corpus,
                    &params,
                );
                let got = analysis
                    .fields
                    .get("text")
                    .map_or(0.0, |t| scorer.score(t, || analyzer.tokens_of(doc, "text")));
                assert_eq!(got.to_bits(), want.to_bits(), "{prefix}");
            }
        }
    }

    /// Memory of the kept registry on a real-vocabulary tail (the NQ passages, one JSON string per
    /// line in `TW2B_TEXTS`, first `TW2B_ROWS`, default 300,000):
    /// `TW2B_TEXTS=.scratch/nq/texts.jsonl cargo test --release -p bf-engine --lib -- --ignored tw2b_memory --nocapture`.
    #[test]
    #[ignore = "measurement driver"]
    fn tw2b_memory() {
        let path = std::env::var("TW2B_TEXTS").expect("TW2B_TEXTS");
        let rows: usize = std::env::var("TW2B_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300_000);
        let schema: Schema =
            serde_json::from_value(json!({"text":{"type":"string","full_text_search":true}}))
                .unwrap();
        let mut docs: imbl::OrdMap<Id, Arc<Document>> = Default::default();
        let mut raw = 0u64;
        for (id, line) in std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .take(rows)
            .enumerate()
        {
            let text: String = serde_json::from_str(line).unwrap();
            raw += text.len() as u64 + 8;
            let doc = serde_json::from_value(json!({"id": id, "text": text})).unwrap();
            docs.insert(Id::Uint(id as u64), Arc::new(doc));
        }
        let analyzer = Analyzer::new(&schema);
        let analysis: u64 = analyzer
            .analyze_all(&docs.values().collect::<Vec<_>>())
            .iter()
            .map(|a| a.bytes())
            .sum();
        // The process's whole heap, before and after the first sync: run this test alone (it is
        // ignored, so it is), and the difference is the index (no analysis cache is attached).
        let heap = || {
            tikv_jemalloc_ctl::epoch::advance().unwrap();
            tikv_jemalloc_ctl::stats::allocated::read().unwrap() as u64
        };
        let slot = TailTextStats::default();
        let mut stats = NamespaceStats::default();
        let before = heap();
        let started = std::time::Instant::now();
        slot.adjust(&analyzer, &docs, &QueryTerms::new(), &mut stats);
        let built = started.elapsed();
        let map = heap() - before;
        let guard = slot.slot();
        let index = guard.index.as_ref().unwrap();
        let entries: u64 = index
            .fields
            .values()
            .map(|field| field.terms.by_hash.len() as u64)
            .sum();
        let sorted: u64 = index
            .fields
            .values()
            .map(|field| field.terms.sorted.len() as u64)
            .sum();
        assert_eq!(entries, sorted, "the sorted set holds exactly the terms");
        // The two structures apart, each rebuilt in the order the map holds its terms (a random
        // order for the sorted set, as the tail's terms arrive).
        let fields: Vec<_> = index.fields.values().collect();
        let before = heap();
        let by_hash: Vec<imbl::HashMap<u64, Entry>> = fields
            .iter()
            .map(|f| {
                f.terms
                    .by_hash
                    .iter()
                    .map(|(h, e)| (*h, e.clone()))
                    .collect()
            })
            .collect();
        let hash_bytes = heap() - before;
        let before = heap();
        let sets: Vec<imbl::OrdSet<Arc<str>>> = fields
            .iter()
            .map(|f| {
                let mut set = imbl::OrdSet::new();
                for entry in f.terms.by_hash.values() {
                    match entry {
                        Entry::One(t, _) => drop(set.insert(t.clone())),
                        Entry::Many(g) => g.iter().for_each(|(t, _)| drop(set.insert(t.clone()))),
                    }
                }
                set
            })
            .collect();
        let set_bytes = heap() - before;
        std::hint::black_box((&by_hash, &sets));
        // The term strings, each an `Arc<str>` (16 bytes of counts, then the text, rounded up).
        let strings: u64 = index
            .fields
            .values()
            .flat_map(|f| f.terms.sorted.iter())
            .map(|t| crate::text_tail::size_class(16 + t.len()) as u64)
            .sum();
        println!(
            "rows {rows}: raw tail {raw} B, accounted analysis {analysis} B ({:.0} B/row); registry {entries} terms: measured {map} B in all ({:.1} B/term, {:.1} B/row), of which hash map about {hash_bytes} B, sorted set about {set_bytes} B, term strings about {strings} B; first sync {built:?}",
            analysis as f64 / rows as f64,
            map as f64 / entries as f64,
            map as f64 / rows as f64,
        );
    }
}
