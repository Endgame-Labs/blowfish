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
//! One index per namespace, shared by all its snapshots through [`crate::NamespaceState`]. A
//! sync takes the index out of its slot, counts with no lock held, and puts it back, so the
//! lock never spans parallel work: counting runs on the query pool, and a pool thread that joins
//! its pieces may run another queued query on the same thread, which would lock the same mutex
//! again. A query that finds a sync under way does not wait (that sync's thread could be waiting
//! on this very one): it walks the gathered tail rows for its own terms, which is what every
//! query did before the index. Writes use `try_lock` and skip on contention. A poisoned lock
//! resets the slot, since a panic may have left counts half-applied.
//!
//! The index holds one df entry per distinct term in the tail. On 300,000 NQ passages that is
//! 316,282 terms and 13.9 MB (44 bytes a term, 46 bytes a row), 9.1 percent of the tail's 153.6 MB
//! of logical bytes (the figure `drain::tail_limit` counts) but about 1.6 percent of what the
//! rows' analyses account for (863 MB, charged before Round TW3 corrected it), and within the headroom `drain::TAIL_AMPLIFICATION` keeps (a
//! measured 3.4 times, counted as 4). It retains the previous tail's row map only until the next
//! sync, and drops itself once writes since the last sync outnumber the tail's rows
//! ([`TailTextStats::note_writes`]), so a flushed or churned tail is not kept alive by an idle
//! index.
use crate::text::QueryTerms;
use crate::text_tail::{Analyzer, PreparedTail};
use bf_types::{Document, Id};
use bf_wal::NamespaceStats;
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

#[derive(Default)]
pub(crate) struct TailTextStats {
    slot: Mutex<Slot>,
    writes: AtomicU64,
}

/// What the lock guards. The index is taken out while a sync counts, so the lock is never held
/// across the (parallel) counting.
#[derive(Default)]
struct Slot {
    index: Option<Index>,
    /// A sync has the index out.
    building: bool,
    /// Bumped by [`TailTextStats::clear`], so a sync that began before a drain does not put its
    /// stale index back.
    epoch: u64,
    /// The prepared tail of the latest snapshot a query asked about, for the next to extend.
    rows: Option<Rows>,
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

struct Index {
    key: Arc<str>,
    docs: imbl::OrdMap<Id, Arc<Document>>,
    fields: HashMap<String, Field>,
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
#[derive(Default)]
struct Field {
    documents: u64,
    total_length: u64,
    terms: imbl::HashMap<u64, Entry>,
}

impl Field {
    fn add(&mut self, counts: Count) {
        self.documents += counts.documents;
        self.total_length += counts.total_length;
        for (term, df) in counts.document_frequencies {
            let hash = bf_text::term_hash(&term);
            let entry = match self.terms.get(&hash) {
                None => Entry::One(term.into(), df),
                Some(Entry::One(have, n)) if **have == *term => Entry::One(have.clone(), n + df),
                Some(Entry::One(have, n)) => {
                    Entry::Many([(have.clone(), *n), (term.into(), df)].into())
                }
                Some(Entry::Many(group)) => {
                    let mut group: Vec<_> = group.to_vec();
                    match group.iter_mut().find(|(have, _)| **have == *term) {
                        Some((_, n)) => *n += df,
                        None => group.push((term.into(), df)),
                    }
                    Entry::Many(group.into())
                }
            };
            self.terms.insert(hash, entry);
        }
    }
    fn subtract(&mut self, counts: Count) {
        self.documents = self.documents.saturating_sub(counts.documents);
        self.total_length = self.total_length.saturating_sub(counts.total_length);
        for (term, df) in counts.document_frequencies {
            let hash = bf_text::term_hash(&term);
            let entry = match self.terms.get(&hash) {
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
            match entry {
                Some(entry) => self.terms.insert(hash, entry),
                None => self.terms.remove(&hash),
            };
        }
    }
    fn df(&self, term: &str) -> Option<u64> {
        match self.terms.get(&bf_text::term_hash(term))? {
            Entry::One(have, n) => (**have == *term).then_some(*n),
            Entry::Many(group) => group.iter().find(|(have, _)| **have == *term).map(|g| g.1),
        }
    }
}

/// A snapshot of the registries of every field of the tail, for the query that synced them.
pub(crate) struct TailRegistry {
    fields: HashMap<String, imbl::HashMap<u64, Entry>>,
}

impl TailRegistry {
    /// Tell `query`, a prepared query on `field`, which of its hash matches can be trusted.
    pub(crate) fn bind(&self, field: &str, query: &mut bf_text::PreparedQuery<'_>) {
        use bf_text::{PrefixMode, TermMode};
        let empty = imbl::HashMap::new();
        let terms = self.fields.get(field).unwrap_or(&empty);
        query.bind(
            |term, hash| match terms.get(&hash) {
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
                let mut hashes = Vec::new();
                for (hash, entry) in terms {
                    match entry {
                        Entry::One(have, _) if have.starts_with(prefix) => hashes.push(*hash),
                        Entry::One(..) => {}
                        Entry::Many(group) => {
                            if group.iter().any(|(have, _)| have.starts_with(prefix)) {
                                // A row's entry could be a term that does not match.
                                return PrefixMode::Verify;
                            }
                        }
                    }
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
    document_frequencies: HashMap<Box<str>, u64>,
}

impl Count {
    fn add_row(&mut self, tokens: &[bf_text::Token]) {
        self.documents += 1;
        self.total_length += tokens.len().max(1) as u64;
        let mut distinct: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        distinct.sort_unstable();
        distinct.dedup();
        for term in distinct {
            match self.document_frequencies.get_mut(term) {
                Some(count) => *count += 1,
                None => {
                    self.document_frequencies.insert(term.into(), 1);
                }
            }
        }
    }
    fn merge(&mut self, other: Count) {
        self.documents += other.documents;
        self.total_length += other.total_length;
        for (term, count) in other.document_frequencies {
            *self.document_frequencies.entry(term).or_default() += count;
        }
    }
}

/// The counts of a set of rows, per field.
fn tally(analyzer: &Analyzer, docs: &[&Arc<Document>]) -> HashMap<String, Count> {
    let mut fields: HashMap<String, Count> = HashMap::new();
    for doc in docs {
        for (name, tokens) in analyzer.field_tokens(doc) {
            match fields.get_mut(name) {
                Some(field) => field.add_row(&tokens),
                None => fields.entry(name.to_owned()).or_default().add_row(&tokens),
            }
        }
    }
    fields
}

/// [`tally`], with large sets counted in parallel chunks on the query pool and merged.
fn tally_parallel(analyzer: &Analyzer, docs: &[&Arc<Document>]) -> HashMap<String, Count> {
    use rayon::prelude::*;
    if docs.len() < 4096 || !crate::fan_out() {
        return tally(analyzer, docs);
    }
    let pool = crate::query_worker::workers();
    let chunks = pool.current_num_threads().saturating_sub(1).max(1);
    let parts: Vec<_> = pool.install(|| {
        docs.par_chunks(docs.len().div_ceil(chunks))
            .map(|chunk| tally(analyzer, chunk))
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

    /// Forget the counted tail (a publication has drained it), including one a sync has out.
    pub(crate) fn clear(&self) {
        let mut slot = self.slot();
        slot.index = None;
        slot.rows = None;
        slot.epoch += 1;
    }

    /// Add the tail's document count, total length, and the document frequency of each term in
    /// `terms` to `stats`. `rows` are the analyses of `docs`, as gathered by the caller.
    ///
    /// The lock is held only to take the index out and to put it back, never while counting, so
    /// the parallel counting (which may run other queued queries on this thread while it joins)
    /// can never find the lock held by its own thread. A caller that finds a sync under way
    /// does not wait for it (it could be waiting for work on this very thread): it walks `rows`
    /// for just its own terms, the pre-index cost, and leaves the index alone.
    pub(crate) fn adjust(
        &self,
        analyzer: &Analyzer,
        docs: &imbl::OrdMap<Id, Arc<Document>>,
        rows: &PreparedTail,
        terms: &QueryTerms,
        stats: &mut NamespaceStats,
    ) -> Option<Arc<TailRegistry>> {
        let (taken, epoch) = {
            let mut slot = self.slot();
            self.writes.store(0, Ordering::Relaxed);
            if slot.building {
                drop(slot);
                walk(analyzer, docs, rows, terms, stats);
                return None;
            }
            slot.building = true;
            (slot.index.take(), slot.epoch)
        };
        // Clears `building` even if counting panics (the index is then simply gone).
        let _building = Building(self);
        let mut index = match taken {
            Some(index) if index.key == *analyzer.key() => index,
            _ => Index {
                key: analyzer.key().clone(),
                docs: Default::default(),
                fields: HashMap::new(),
            },
        };
        index.sync(analyzer, docs);
        index.add_to(terms, stats);
        let registry = Arc::new(TailRegistry {
            fields: index
                .fields
                .iter()
                .map(|(name, field)| (name.clone(), field.terms.clone()))
                .collect(),
        });
        let mut slot = self.slot();
        if slot.epoch == epoch {
            slot.index = Some(index);
        }
        Some(registry)
    }

    #[cfg(test)]
    fn resident_terms(&self) -> usize {
        let slot = self.slot();
        slot.index.as_ref().map_or(0, |index| {
            index.fields.values().map(|f| f.terms.len()).sum()
        })
    }
}

/// Resets [`Slot::building`] when a sync ends, normally or by unwinding.
struct Building<'a>(&'a TailTextStats);

impl Drop for Building<'_> {
    fn drop(&mut self) {
        self.0.slot().building = false;
    }
}

/// The counts of `rows` for `terms` alone, by walking every row (what each query did before the
/// index existed).
fn walk(
    analyzer: &Analyzer,
    docs: &imbl::OrdMap<Id, Arc<Document>>,
    rows: &PreparedTail,
    terms: &QueryTerms,
    stats: &mut NamespaceStats,
) {
    for (index, doc) in docs.values().enumerate() {
        let analysis = analyzer.tail_in(rows, index, doc);
        for (name, document) in &analysis.fields {
            let field = stats.text.entry(name.clone()).or_default();
            field.documents += 1;
            field.total_length += u64::from(document.len().max(1));
            // A hash match is only a candidate (no registry here to prove it): confirm it.
            let mut tokens: Option<Vec<bf_text::Token>> = None;
            for term in terms.get(name).into_iter().flatten() {
                if document.frequency(term) > 0
                    && tokens
                        .get_or_insert_with(|| analyzer.tokens_of(doc, name))
                        .iter()
                        .any(|t| t.text == *term)
                {
                    *field.document_frequencies.entry(term.clone()).or_default() += 1;
                }
            }
        }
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

    fn sync(&mut self, analyzer: &Analyzer, docs: &imbl::OrdMap<Id, Arc<Document>>) {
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
        if !old.is_empty() {
            for (name, field) in tally_parallel(analyzer, &old) {
                if let Some(have) = self.fields.get_mut(&name) {
                    have.subtract(field);
                }
            }
            self.fields.retain(|_, field| field.documents > 0);
        }
        if !new.is_empty() {
            for (name, field) in tally_parallel(analyzer, &new) {
                self.fields.entry(name).or_default().add(field);
            }
        }
        self.docs = docs.clone();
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
        slot.adjust(&analyzer, docs, &analyzer.gather(docs), terms, &mut stats);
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
                    let registry = slot
                        .adjust(&analyzer, &docs, &analyzer.gather(&docs), &terms, &mut got)
                        .expect("no concurrent sync");
                    collided |= registry
                        .fields
                        .values()
                        .any(|f| f.values().any(|e| matches!(e, Entry::Many(_))));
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
            let registry = slot
                .adjust(&analyzer, &docs, &analyzer.gather(&docs), &terms, &mut got)
                .unwrap();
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
            guard.index.as_mut().unwrap().fields.clear();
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

    /// A reader that finds a sync under way (`building`) neither waits for it nor touches the
    /// index: it walks the rows for its own terms and gets exactly the fresh walk's counts. The
    /// old locking made such a reader wait on the mutex, which deadlocked when the sync's own
    /// thread was the reader.
    #[test]
    fn a_reader_during_a_sync_walks_without_waiting() {
        let schema = schema();
        let slot = TailTextStats::default();
        let mut rnd = {
            let mut x = 777u64;
            move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            }
        };
        let docs: imbl::OrdMap<Id, Arc<Document>> = (0..300)
            .map(|id| (Id::Uint(id), row(&mut rnd, id)))
            .collect();
        let terms: QueryTerms = [
            (
                "text".to_owned(),
                ["red", "fox", "été"].map(String::from).into(),
            ),
            ("other".to_owned(), ["blue", "w2"].map(String::from).into()),
        ]
        .into();
        slot.slot().building = true;
        let got = via_index(&slot, &schema, &docs, &terms);
        same_counts(&oracle(&schema, &docs), &got, &terms, "fallback walk");
        let after = slot.slot();
        assert!(
            after.building,
            "the reader left the other sync's flag alone"
        );
        assert!(after.index.is_none(), "the reader did not install an index");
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

    /// A panic in the middle of counting leaves `building` clear, so the index recovers.
    #[test]
    fn a_panicking_sync_does_not_wedge_the_slot() {
        let slot = TailTextStats::default();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            slot.slot().building = true;
            let _building = Building(&slot);
            panic!("counting failed");
        }));
        assert!(!slot.slot().building);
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
                slot.adjust(&analyzer, docs, &analyzer.gather(docs), &terms, &mut stats);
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

    /// Memory of the kept df map on a real-vocabulary tail (the NQ passages, one JSON string per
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
        let prepared = analyzer.gather(&docs);
        let analysis: u64 = analyzer
            .analyze_all(&docs.values().collect::<Vec<_>>())
            .iter()
            .map(|a| a.bytes())
            .sum();
        let slot = TailTextStats::default();
        let mut stats = NamespaceStats::default();
        let started = std::time::Instant::now();
        slot.adjust(&analyzer, &docs, &prepared, &QueryTerms::new(), &mut stats);
        let built = started.elapsed();
        let guard = slot.slot();
        let index = guard.index.as_ref().unwrap();
        let (mut entries, mut term_bytes) = (0u64, 0u64);
        for field in index.fields.values() {
            entries += field.terms.len() as u64;
            term_bytes += field
                .terms
                .values()
                .map(|e| match e {
                    Entry::One(t, _) => t.len() as u64,
                    Entry::Many(g) => g.iter().map(|(t, _)| t.len() as u64).sum(),
                })
                .sum::<u64>();
        }
        // A persistent map's nodes are not countable from here: report the strings and a flat 40
        // bytes of key, value, and node share per term.
        let (capacity, map) = (entries, entries * 40 + term_bytes);
        println!(
            "rows {rows}: raw tail {raw} B, accounted analysis {analysis} B ({:.0} B/row); df map: {entries} terms, capacity {capacity}, {map} B ({:.1} B/term, {:.1} B/row) = {:.1}% of raw tail, {:.1}% of analysis; first sync {built:?}",
            analysis as f64 / rows as f64,
            map as f64 / entries as f64,
            map as f64 / rows as f64,
            map as f64 / raw as f64 * 100.0,
            map as f64 / analysis as f64 * 100.0,
        );
    }
}
