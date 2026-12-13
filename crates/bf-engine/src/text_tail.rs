//! Snapshot-independent, byte-bounded analysis of immutable WAL rows.
//! Queries reuse counts; commits perform no extra tokenization or index maintenance.
use crate::{read_cache, text};
use bf_text::{DocumentTerms, FtsParams};
use bf_types::{Document, Schema};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

#[derive(Clone, Hash, PartialEq, Eq)]
pub(crate) enum Key {
    Tail(usize, Arc<str>),
}

pub(crate) struct Analysis {
    // Reserving the allocation identity prevents address reuse after a WAL row retires.
    _source: Option<Weak<Document>>,
    pub fields: BTreeMap<String, DocumentTerms>,
}
/// The size jemalloc gives a request of `n` bytes: multiples of 16 up to 128, then four classes
/// to each doubling.
pub(crate) fn size_class(n: usize) -> usize {
    if n <= 128 {
        return n.div_ceil(16).max(1) * 16;
    }
    let step = 1usize << (usize::BITS - (n - 1).leading_zeros() - 3);
    n.div_ceil(step) * step
}
impl Analysis {
    /// Whether this is the analysis of `doc`'s allocation.
    pub(crate) fn is_of(&self, doc: &Arc<Document>) -> bool {
        self._source
            .as_ref()
            .is_some_and(|source| std::ptr::eq(source.as_ptr(), Arc::as_ptr(doc)))
    }
    /// The heap one cached analysis holds, derived from the layout of what it allocates (and
    /// checked against the allocator by `analysis_charge_tracks_the_allocator`):
    /// - the `Arc` of the analysis, and the retired row's allocation its `Weak` keeps alive;
    /// - the map's node: a header and room for 11 names and values, one more node per 11 fields;
    /// - each field's name and term data (the value itself lives in the node);
    /// - the cache's entry: a slot in its hash map (at most half full after growth) with a
    ///   control byte, and a slot in its ring (a deque that doubles).
    ///
    /// The key's configuration string is one `Arc<str>` shared by every row, so it is not charged.
    pub(crate) fn bytes(&self) -> u64 {
        const NODE_CAPACITY: usize = 11;
        const NODE_HEADER: usize = 16;
        let arc = |size: usize| size_class(2 * size_of::<usize>() + size);
        let node = size_class(
            NODE_HEADER + NODE_CAPACITY * (size_of::<String>() + size_of::<DocumentTerms>()),
        );
        let slot = size_of::<(Key, (Arc<Analysis>, u64, bool))>() + 1;
        let entry = 2 * slot + 2 * size_of::<Key>();
        let fields: usize = self
            .fields
            .iter()
            .map(|(name, terms)| {
                size_class(name.capacity()) + terms.resident_bytes() as usize
                    - size_of::<DocumentTerms>()
            })
            .sum();
        (arc(size_of::<Self>())
            + arc(size_of::<Document>())
            + self.fields.len().div_ceil(NODE_CAPACITY).max(1) * node
            + fields
            + entry) as u64
    }
}
#[cfg(test)]
thread_local! {
    /// Rows this thread tokenized for analysis, for the tests that count them.
    pub(crate) static TOKENIZED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn note_tokenized() {
    TOKENIZED.with(|n| n.set(n.get() + 1));
}
pub(crate) struct Analyzer {
    fields: Vec<(String, FtsParams)>,
    key: Arc<str>,
    cache: Option<Arc<read_cache::ClockCache<Arc<Analysis>, Key>>>,
    prepared: Option<Arc<PreparedTail>>,
}

/// Query-local immutable summaries. Weak document references reserve every
/// allocation identity, and the full analysis key prevents cross-schema reuse.
pub(crate) struct PreparedTail {
    key: Arc<str>,
    /// The analyses of the snapshot's rows, in the row map's (identifier) order. A query that
    /// walks the same snapshot reads row `i` at position `i`: no lookup, and no map to build.
    ///
    /// Weak, so the analysis cache alone decides what stays resident (and its budget what is
    /// charged): an evicted analysis leaves a dead entry here, and a reader falls back to the
    /// cache (and so to analyzing the row again), exactly as it would with no prepared tail.
    /// The vector itself is shared by every query on a snapshot (see [`TailTextStats::prepared`])
    /// and extended by diff for the next one.
    pub rows: Slots,
    /// How many times a reader found a row's slot dead or stale and fell back to the cache since
    /// the slots were last made good (carried over by [`Analyzer::extend`], since it copies the
    /// dead slots forward). Readers only add to it, on the miss path; see [`Self::wants_repair`].
    misses: AtomicU64,
    /// How many repairs in a row left most of what they analyzed evicted again (the cache has no
    /// room for these rows); each doubles the wait for the next, up to [`MAX_BACKOFF`] doublings.
    futile: u32,
    /// How many slots were good right after the repair that made this tail (0 for a tail made
    /// any other way), to tell at the next repair whether that one lasted.
    stuck: usize,
    /// A repair of this tail is under way (see [`Self::claim`]).
    repairing: AtomicBool,
}

/// What a repair costs, in analyses of one row (the unit a reader's miss costs): walking a slot
/// (an upgrade and a pointer comparison, 59 ns on a 50,000-row tail) against analyzing a row
/// (6.4 microseconds for a 120-word passage), measured in release, is 1 to 109. A repair is
/// worth its walk once the misses reach that fraction of the rows; 1 to 128 is the power of two
/// just under, so it errs toward repairing a little early (a repair that finds little to do costs
/// only that walk).
const WALK_PER_ANALYSIS: u64 = 128;

/// The most doublings of the wait after futile repairs. A futile repair costs its probe, a
/// `1 / WALK_PER_ANALYSIS` fraction of the rows analyzed for nothing; at 7 doublings the wait
/// equals the rows, so a tail that never holds costs at most that probe per as many misses as it
/// has rows, under 1 percent of the analyses its readers already pay, and it can never stop
/// retrying: the repair that finds room (pressure lifted) sticks, and resets the backoff.
const MAX_BACKOFF: u32 = 7;

/// Rows per shared chunk of a prepared tail's slots (a power of two).
const CHUNK: usize = 4096;

/// A prepared tail's slots, in chunks of [`CHUNK`] that snapshots share: the next snapshot of a
/// tail that grew by appends holds the same `Arc` for every full chunk and copies only the last
/// (so a sync costs the size of the change, not of the tail, in slot copies and in the weak
/// counts it would bump). All chunks but the last are full. One insert or delete in the middle
/// moves every row after it, so the chunks after it stop sharing (each is re-cut and copied).
#[derive(Clone, Default)]
pub(crate) struct Slots {
    chunks: Vec<Arc<Vec<Weak<Analysis>>>>,
    len: usize,
}

impl Slots {
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    fn get(&self, index: usize) -> Option<&Weak<Analysis>> {
        self.chunks.get(index / CHUNK)?.get(index % CHUNK)
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Weak<Analysis>> {
        self.chunks.iter().flat_map(|chunk| chunk.iter())
    }
    fn push(&mut self, slot: Weak<Analysis>) {
        if self.len.is_multiple_of(CHUNK) {
            self.chunks.push(Arc::new(Vec::with_capacity(CHUNK)));
        }
        let last = self.chunks.last_mut().expect("a chunk was just pushed");
        Self::own(last).push(slot);
        self.len += 1;
    }
    /// The chunk, copied if a snapshot shares it, with room for a full chunk (a clone of a
    /// partial chunk holds only its length, and pushing would double it).
    fn own(chunk: &mut Arc<Vec<Weak<Analysis>>>) -> &mut Vec<Weak<Analysis>> {
        let chunk = Arc::make_mut(chunk);
        chunk.reserve_exact(CHUNK - chunk.len());
        chunk
    }
    /// Replace the slot at `index` (copying its chunk if a snapshot shares it).
    fn set(&mut self, index: usize, slot: Weak<Analysis>) {
        Arc::make_mut(&mut self.chunks[index / CHUNK])[index % CHUNK] = slot;
    }
    /// Append `len` slots of `from` starting at `start`: whole chunks are shared when both sides
    /// line up on a chunk boundary, the rest copied.
    fn append_run(&mut self, from: &Slots, start: usize, len: usize) {
        let (mut start, mut len) = (start, len);
        while len > 0 {
            if self.len.is_multiple_of(CHUNK) && start.is_multiple_of(CHUNK) && len >= CHUNK {
                self.chunks.push(from.chunks[start / CHUNK].clone());
                self.len += CHUNK;
                start += CHUNK;
                len -= CHUNK;
                continue;
            }
            let room = CHUNK - self.len % CHUNK;
            let take = len.min(room).min(CHUNK - start % CHUNK);
            if self.len.is_multiple_of(CHUNK) {
                self.chunks.push(Arc::new(Vec::with_capacity(CHUNK)));
            }
            let chunk = &from.chunks[start / CHUNK][start % CHUNK..start % CHUNK + take];
            let last = self.chunks.last_mut().expect("a chunk exists");
            Self::own(last).extend_from_slice(chunk);
            self.len += take;
            start += take;
            len -= take;
        }
    }
}

impl FromIterator<Weak<Analysis>> for Slots {
    fn from_iter<I: IntoIterator<Item = Weak<Analysis>>>(rows: I) -> Self {
        let mut slots = Slots::default();
        let mut rows = rows.into_iter().peekable();
        while rows.peek().is_some() {
            let chunk: Vec<_> = rows.by_ref().take(CHUNK).collect();
            slots.len += chunk.len();
            slots.chunks.push(Arc::new(chunk));
        }
        slots
    }
}

/// Releases a repair's claim when it ends, normally or by unwinding.
pub(crate) struct Claim<'a>(&'a PreparedTail);
impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.0.repairing.store(false, Ordering::Release);
    }
}
impl PreparedTail {
    fn new(key: Arc<str>, rows: Slots, misses: u64, futile: u32, stuck: usize) -> Self {
        Self {
            key,
            rows,
            misses: AtomicU64::new(misses),
            futile,
            stuck,
            repairing: AtomicBool::new(false),
        }
    }
    pub(crate) fn key(&self) -> &Arc<str> {
        &self.key
    }
    /// Note that a reader could not use the slot at its position.
    pub(crate) fn note_miss(&self) {
        self.misses.fetch_add(1, Ordering::Relaxed);
    }
    fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }
    /// Whether the misses since the slots were last made good have paid for making them good
    /// again (a ski-rental rule). A repair walks every row once and analyzes the dead ones. The
    /// analyses pay for themselves within one more query (each dead row costs a reader one
    /// analysis per query, and a repair one, once), so only the walk needs paying for: the misses
    /// must reach [`WALK_PER_ANALYSIS`]'s fraction of the rows.
    ///
    /// Each futile repair (the cache has no room for these rows) doubles the wait, up to
    /// [`MAX_BACKOFF`] doublings.
    pub(crate) fn wants_repair(&self) -> bool {
        let wait = (self.rows.len() as u64 / WALK_PER_ANALYSIS).max(1);
        self.misses() >= wait << self.futile.min(MAX_BACKOFF)
    }
    /// Take the right to repair this tail: `None` when a repair is already under way (the caller
    /// keeps reading as it is). Two repairs of one snapshot would analyze the same rows, and a
    /// duplicate does no good: whoever installs last decides what the slots hold.
    pub(crate) fn claim(&self) -> Option<Claim<'_>> {
        self.repairing
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Claim(self))
    }
    /// The slots whose analysis has been evicted. A dead slot still keeps its allocation (the
    /// `ArcInner` of an [`Analysis`]: 48 bytes, 56 with the slot, or 16.8 MB at 300,000 rows; see
    /// `drain::TAIL_AMPLIFICATION`) until the slot goes.
    #[cfg(test)]
    pub(crate) fn dead(&self) -> usize {
        self.rows
            .iter()
            .filter(|row| row.strong_count() == 0)
            .count()
    }
    /// The analysis of `doc` at position `index`, when this tail still holds it there.
    pub(crate) fn get(&self, index: usize, doc: &Arc<Document>) -> Option<Arc<Analysis>> {
        self.rows
            .get(index)?
            .upgrade()
            .filter(|analysis| analysis.is_of(doc))
    }
}
impl Analyzer {
    pub fn new(schema: &Schema) -> Self {
        let fields: Vec<_> = schema
            .iter()
            .filter_map(|(name, cfg)| cfg.text_config().map(|cfg| (name.clone(), cfg)))
            .collect();
        // Include the complete analysis configuration, including array semantics.
        let key = serde_json::to_string(&fields).expect("text configurations serialize");
        let context = read_cache::context();
        let prepared = context
            .as_ref()
            .and_then(|context| context.text_tail.clone())
            .filter(|tail| tail.key.as_ref() == key);
        Self {
            fields,
            key: key.into(),
            cache: context.map(|context| context.cache.text_terms.clone()),
            prepared,
        }
    }
    /// Each indexed text field the document has, with its tokens: what [`Self::analyze`] counts,
    /// for the readers that need the terms themselves (the tail's term registry, and the
    /// confirmation of a hash match).
    pub(crate) fn field_tokens<'a>(
        &'a self,
        doc: &'a Document,
    ) -> impl Iterator<Item = (&'a str, Vec<bf_text::Token>)> + 'a {
        #[cfg(test)]
        note_tokenized();
        self.fields.iter().filter_map(|(name, cfg)| {
            doc.get(name)
                .filter(|value| !value.is_null())
                .map(|value| (name.as_str(), text::tokens(value, cfg)))
        })
    }
    /// Tokenize `doc` once, hand each field's tokens to `each`, and keep the analysis those same
    /// tokens make in the cache (unless it already holds one for this row), so the prepared
    /// tail that follows finds the row analyzed instead of tokenizing it again. This is how the
    /// tail's term registry learns a new row's terms without a second tokenization.
    pub(crate) fn tail_counting(
        &self,
        doc: &Arc<Document>,
        mut each: impl FnMut(&str, &[bf_text::Token]),
    ) {
        #[cfg(test)]
        note_tokenized();
        let key = Key::Tail(Arc::as_ptr(doc) as usize, self.key.clone());
        let cached = self
            .cache
            .as_ref()
            .is_some_and(|cache| cache.get(&key).is_some());
        let mut fields = BTreeMap::new();
        for (name, cfg) in &self.fields {
            if let Some(value) = doc.get(name).filter(|value| !value.is_null()) {
                let tokens = text::tokens(value, cfg);
                each(name, &tokens);
                if !cached {
                    fields.insert(name.clone(), DocumentTerms::new(&tokens));
                }
            }
        }
        if let (false, Some(cache)) = (cached, &self.cache) {
            let analysis = Analysis {
                _source: Some(Arc::downgrade(doc)),
                fields,
            };
            cache.get_or_insert(key, Arc::new(analysis));
        }
    }
    /// The tokens of one field of `doc` (empty when it has none), for confirming a hash match.
    pub(crate) fn tokens_of(&self, doc: &Document, field: &str) -> Vec<bf_text::Token> {
        self.fields
            .iter()
            .find(|(name, _)| name == field)
            .and_then(|(_, cfg)| {
                doc.get(field)
                    .filter(|value| !value.is_null())
                    .map(|value| text::tokens(value, cfg))
            })
            .unwrap_or_default()
    }
    fn analyze(&self, doc: &Document, source: Option<Weak<Document>>) -> Analysis {
        #[cfg(test)]
        note_tokenized();
        Analysis {
            _source: source,
            fields: self
                .fields
                .iter()
                .filter_map(|(name, cfg)| {
                    doc.get(name)
                        .filter(|value| !value.is_null())
                        .map(|value| (name.clone(), DocumentTerms::new(&text::tokens(value, cfg))))
                })
                .collect(),
        }
    }
    /// The analysis of the row at position `index` of the snapshot's row map. The prepared tail
    /// answers when it holds this very row there (a pointer comparison); otherwise the cache does.
    pub fn tail_at(&self, index: usize, doc: &Arc<Document>) -> Arc<Analysis> {
        match self.prepared.as_ref() {
            Some(tail) => self.tail_in(tail, index, doc),
            None => self.tail(doc),
        }
    }
    /// [`Self::tail_at`] against `rows`. A slot that cannot serve its row is a miss: the cache
    /// is asked, and a row it does not hold is analyzed for this reader alone, not admitted.
    /// Admitting it would evict a row the shared tail holds alive and so serves to every query,
    /// and when the cache has room for only some of the rows, a scan that admits what it misses
    /// evicts what it is about to read (every row misses on every query). [`Self::repair`]
    /// admits them, a pass at a time, once the misses have paid for it.
    pub(crate) fn tail_in(
        &self,
        rows: &PreparedTail,
        index: usize,
        doc: &Arc<Document>,
    ) -> Arc<Analysis> {
        if let Some(value) = rows.get(index, doc) {
            return value;
        }
        rows.note_miss();
        let key = Key::Tail(Arc::as_ptr(doc) as usize, self.key.clone());
        match self.cache.as_ref().and_then(|cache| cache.get(&key)) {
            Some(value) => value,
            None => Arc::new(self.analyze(doc, Some(Arc::downgrade(doc)))),
        }
    }
    pub fn tail(&self, doc: &Arc<Document>) -> Arc<Analysis> {
        let key = Key::Tail(Arc::as_ptr(doc) as usize, self.key.clone());
        if let Some(value) = self.cache.as_ref().and_then(|cache| cache.get(&key)) {
            return value;
        }
        let value = Arc::new(self.analyze(doc, Some(Arc::downgrade(doc))));
        match &self.cache {
            // Another thread may have admitted this row meanwhile: keep its analysis, so a slot
            // that holds it is not retired by ours.
            Some(cache) => cache.get_or_insert(key, value),
            None => value,
        }
    }

    /// The analysis configuration's identity: statistics built under another one do not apply.
    pub(crate) fn key(&self) -> &Arc<str> {
        &self.key
    }

    /// Analyze `docs` (cached by allocation), fanning out like [`Self::gather`].
    pub(crate) fn analyze_all(&self, docs: &[&Arc<Document>]) -> Vec<Arc<Analysis>> {
        let analyze = |doc: &&Arc<Document>| self.tail(doc);
        // The forced-collision mask is thread-local (see `bf_text::collisions`): fanning out
        // would hash on threads that have no mask.
        #[cfg(test)]
        debug_assert!(
            !(bf_text::collisions::active() && docs.len() >= 512),
            "a forced-collision test must stay under the 512-row fan-out"
        );
        if docs.len() >= 512 && crate::fan_out() {
            // Async posting reads can resume on an I/O worker. Retain the query
            // pool's CPU budget instead of silently switching to global Rayon.
            let pool = crate::query_worker::workers();
            // Bound runnable chunks, leaving capacity for WAL completions.
            let chunks = pool.current_num_threads().saturating_sub(1).max(1);
            let rows: Vec<Vec<_>> = pool.install(|| {
                docs.par_chunks(docs.len().div_ceil(chunks))
                    .map(|chunk| chunk.iter().map(analyze).collect())
                    .collect()
            });
            rows.into_iter().flatten().collect()
        } else {
            docs.iter().map(analyze).collect()
        }
    }

    /// Analyze each WAL row once for statistics and ranking. Capture the cache
    /// before entering Rayon: task-local read contexts do not follow CPU jobs.
    pub fn gather(&self, docs: &imbl::OrdMap<bf_types::Id, Arc<Document>>) -> PreparedTail {
        let docs: Vec<_> = docs.values().collect();
        let analyses = self.analyze_all(&docs);
        PreparedTail::new(
            self.key.clone(),
            analyses.iter().map(Arc::downgrade).collect(),
            0,
            0,
            0,
        )
    }

    /// `base` (the prepared tail of `docs`) with every slot that cannot serve its row made good:
    /// dead (the analysis was evicted) or stale (another allocation holds the row, as when an
    /// upsert of identical content replaced it, which the map diff does not report). Those rows
    /// are looked up in the cache or analyzed again, in one parallel pass; the rest are shared.
    /// A copy, so readers of `base` are never disturbed and nothing waits.
    pub(crate) fn repair(
        &self,
        base: &PreparedTail,
        docs: &imbl::OrdMap<bf_types::Id, Arc<Document>>,
    ) -> PreparedTail {
        if *base.key != *self.key || base.rows.len() != docs.len() {
            return self.gather(docs);
        }
        let mut stale: Vec<&Arc<Document>> = Vec::new();
        let mut at: Vec<usize> = Vec::new();
        for (index, doc) in docs.values().enumerate() {
            if base.get(index, doc).is_none() {
                at.push(index);
                stale.push(doc);
            }
        }
        let mut rows = base.rows.clone();
        // The slots that serve their row, once the stale rows before `upto` are replaced: the
        // live slots, less the live ones that are still stale (another allocation holds the row).
        let good = |rows: &Slots, upto: usize| {
            let live = |slot: &Weak<Analysis>| slot.strong_count() > 0;
            rows.iter().filter(|slot| live(slot)).count()
                - at[upto..]
                    .iter()
                    .filter(|&&p| rows.get(p).is_some_and(live))
                    .count()
        };
        // Admit the stale rows `from..to`. What the cache did not keep is dead again as soon as
        // the analyses go, and what it admitted may have evicted slots that were good, so a
        // pass is judged by how many more slots are good than before it.
        let admit = |rows: &mut Slots, from: usize, to: usize| {
            let fresh = self.analyze_all(&stale[from..to]);
            for (&position, analysis) in at[from..to].iter().zip(&fresh) {
                rows.set(position, Arc::downgrade(analysis));
            }
        };
        let before = docs.len() - at.len();
        // Admit in stages, each twice the size of the last, starting with one wait's worth of
        // rows, and stop at the first stage the cache does not keep. A stage "sticks" when at least
        // half of its rows are good afterwards (net of the good slots it evicted): each such
        // row pays back its analysis within two queries. A cache that holds a tenth of the tail
        // thus stops after about a tenth of it (the stage it overflows, at most twice that), not
        // after analyzing every dead row, which a fixed small probe could not tell apart.
        //
        // A repair that did not last (more than half of the slots the last repair left good have
        // died again, as when other readers of the cache keep evicting this tail's analyses)
        // would only be undone: it counts as futile, and admits its first stage alone, a sample
        // that is cheap and whose survival at the next repair says whether the pressure is gone.
        let lasted = base.stuck == 0 || before * 2 >= base.stuck;
        let mut from = 0;
        let mut size = (docs.len() / WALK_PER_ANALYSIS as usize).max(1);
        let mut good_now = before;
        let mut sticks = lasted;
        while from < at.len() {
            let to = (from + size).min(at.len());
            admit(&mut rows, from, to);
            let good_after = good(&rows, to);
            if good_after.saturating_sub(good_now) * 2 < to - from {
                sticks = false;
                break;
            }
            good_now = good_after;
            from = to;
            size *= 2;
            if !lasted {
                break;
            }
        }
        let futile = if sticks { 0 } else { base.futile + 1 };
        PreparedTail::new(self.key.clone(), rows, 0, futile, good_now)
    }

    /// The prepared tail of `docs`, made from `base` (the prepared tail of `base_docs`) by
    /// carrying over every row the two maps share and analyzing only the rows that differ. The
    /// result is the same rows in the same order as [`Self::gather`] would give. When the
    /// changes outnumber the rows (a drained tail, or a new schema), it is simply gathered.
    pub(crate) fn extend(
        &self,
        base: &PreparedTail,
        base_docs: &imbl::OrdMap<bf_types::Id, Arc<Document>>,
        docs: &imbl::OrdMap<bf_types::Id, Arc<Document>>,
    ) -> PreparedTail {
        use imbl::ordmap::DiffItem;
        if *base.key != *self.key || base.rows.len() != base_docs.len() {
            return self.gather(docs);
        }
        // `diff` yields in key order: the base's rows that stay are a subsequence of the new ones.
        let changes: Vec<_> = base_docs.diff(docs).collect();
        if changes.len() > docs.len() {
            return self.gather(docs);
        }
        let past_the_end =
            |key: &bf_types::Id| base_docs.get_max().is_none_or(|(max, _)| key > max);
        // The fresh rows (added or replaced), in position order, and where each goes.
        let mut fresh: Vec<&Arc<Document>> = Vec::new();
        let mut at: Vec<usize> = Vec::new();
        let mut rows;
        if changes
            .iter()
            .all(|change| matches!(change, DiffItem::Add(key, _) if past_the_end(key)))
        {
            // Appends: nothing moves, and every full chunk is shared with the base.
            rows = base.rows.clone();
            for change in &changes {
                if let DiffItem::Add(_, doc) = change {
                    at.push(rows.len());
                    rows.push(Weak::new());
                    fresh.push(doc);
                }
            }
        } else {
            // Walk the new rows (the map has no rank, so positions come from the walk) and carry
            // the base's slots over in runs: a run that fills a whole chunk at the same offset
            // is shared, so replacements share every chunk they do not touch, and an insert or
            // a delete shares the chunks before it.
            rows = Slots::default();
            let mut run = (0usize, 0usize);
            let flush = |rows: &mut Slots, run: &mut (usize, usize)| {
                rows.append_run(&base.rows, run.0, run.1);
                run.1 = 0;
            };
            let mut changes = changes.iter().peekable();
            let mut cursor = 0;
            for (id, doc) in docs.iter() {
                // Removed rows sit in the base's order before this one.
                while let Some(DiffItem::Remove(key, _)) = changes.peek() {
                    if *key >= id {
                        break;
                    }
                    flush(&mut rows, &mut run);
                    cursor += 1;
                    changes.next();
                }
                match changes.peek() {
                    Some(DiffItem::Add(key, _)) if *key == id => {
                        changes.next();
                    }
                    Some(DiffItem::Update { new, .. }) if new.0 == id => {
                        changes.next();
                        flush(&mut rows, &mut run);
                        cursor += 1;
                    }
                    _ => {
                        if run.1 == 0 {
                            run.0 = cursor;
                        }
                        run.1 += 1;
                        cursor += 1;
                        continue;
                    }
                }
                flush(&mut rows, &mut run);
                at.push(rows.len());
                rows.push(Weak::new());
                fresh.push(doc);
            }
            flush(&mut rows, &mut run);
        }
        for (position, analysis) in at.into_iter().zip(self.analyze_all(&fresh)) {
            rows.set(position, Arc::downgrade(&analysis));
        }
        PreparedTail::new(
            self.key.clone(),
            rows,
            base.misses(),
            base.futile,
            base.stuck,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, EngineConfig, indexed, query, snapshot};
    use bf_storage::Storage;
    use bf_types::{Consistency, QueryRequest};
    use serde_json::json;

    #[tokio::test]
    async fn shadow_statistics_use_indexes_without_document_columns() {
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            ..Default::default()
        };
        let engine = Engine::with_config(store.clone(), config.clone());
        engine
            .write(
                "shadow",
                serde_json::from_value(json!({
                    "schema":{"text":{"type":"string","full_text_search":true}},
                    "upsert_rows":(0..600).map(|id|match id%5 {
                        0=>json!({"id":id}),
                        1=>json!({"id":id,"text":null}),
                        2=>json!({"id":id,"text":""}),
                        _=>json!({"id":id,"text":"red fox fox prefix"}),
                    }).collect::<Vec<_>>()
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        engine.index_namespace("shadow", true).await.unwrap();
        engine
            .write(
                "shadow",
                serde_json::from_value(json!({
                    "upsert_rows":[{"id":3,"text":"red blue"},{"id":4,"text":"prefix blue"}],
                    "deletes":[8,9]
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        engine.index_namespace("shadow", true).await.unwrap();
        engine.write("shadow", serde_json::from_value(json!({
            "upsert_rows":[{"id":0,"text":"red fox"},{"id":1,"text":"red fox"},{"id":2,"text":"red fox"},{"id":3,"text":null},{"id":4,"text":""},{"id":1000,"text":"blue fox"}],
            "deletes":[8,9,13,14]
        })).unwrap()).await.unwrap();
        let (state, _) = engine
            .snapshot("shadow", &Consistency::Strong)
            .await
            .unwrap();
        let mut reference = snapshot::materialize(&store, &state).await.unwrap();
        text::reference_stats(&mut reference);
        // IDs-only BM25 must not fetch shadowed text columns, even on the first
        // query with a zero decoded-cache budget. Previously those files were
        // needed to analyze the replaced documents.
        for seg in &state.segments {
            store.delete(&seg.files["docs"].key).await.unwrap();
        }
        store.drop_caches();
        for budget in [0, 1 << 24] {
            let context =
                read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(budget, 2)));
            read_cache::scope(context, async {
                for rank in [
                    json!(["text", "BM25", "red fox red"]),
                    json!(["text", "BM25", "blue"]),
                    json!(["text","BM25","pre",{"last_as_prefix":true}]),
                ] {
                    let request: QueryRequest = serde_json::from_value(
                        json!({"rank_by":rank,"top_k":10,"include_attributes":["id"]}),
                    )
                    .unwrap();
                    let expected = query::execute(&reference, &request).unwrap();
                    for _ in 0..2 {
                        let actual = indexed::execute(&store, &state, &request, &config, false)
                            .await
                            .unwrap();
                        assert_eq!(
                            serde_json::to_value(actual.result).unwrap(),
                            serde_json::to_value(&expected.result).unwrap()
                        );
                        assert!(
                            read_cache::context().unwrap().text_shadowed.is_none(),
                            "masks must leave scope with their snapshot"
                        );
                    }
                }
            })
            .await;
        }
    }
    #[tokio::test]
    async fn immutable_counts_follow_replacement_schema_changes_and_copy_on_write() {
        let schema: Schema =
            serde_json::from_value(json!({"text":{"type":"string","full_text_search":true}}))
                .unwrap();
        let cache = Arc::new(read_cache::DecodedCache::new(1 << 24, 1));
        read_cache::scope(read_cache::ReadContext::new(cache), async {
            let analyzer = Analyzer::new(&schema);
            let mut doc: Arc<Document> =
                Arc::new(serde_json::from_value(json!({"id":1,"text":"Fox fox"})).unwrap());
            let old = analyzer.tail(&doc);
            assert_eq!(old.fields["text"].frequency("fox"), 2);
            assert!(Arc::ptr_eq(&old, &analyzer.tail(&doc)));
            assert_eq!(Arc::strong_count(&doc), 1);
            let original = doc.clone();
            Arc::make_mut(&mut doc).insert("text".into(), json!("blue"));
            assert_eq!(analyzer.tail(&doc).fields["text"].frequency("fox"), 0);
            assert!(Arc::ptr_eq(&old, &analyzer.tail(&original)));
            let schema: Schema = serde_json::from_value(
                json!({"text":{"type":"string","full_text_search":{"case_sensitive":true}}}),
            )
            .unwrap();
            assert_eq!(
                Analyzer::new(&schema).tail(&original).fields["text"].frequency("Fox"),
                1
            );
            drop(original);
            Arc::make_mut(&mut doc).insert("text".into(), json!(null));
            assert!(analyzer.tail(&doc).fields.is_empty());
            Arc::make_mut(&mut doc).insert("text".into(), json!(""));
            assert!(analyzer.tail(&doc).fields["text"].is_empty());
        })
        .await;
    }

    /// The per-row charge against the heap really held: one analysis per row of about 90 tokens
    /// (about 65 distinct terms of 3 to 8 letters, like a passage), held in the real cache. This
    /// thread's own allocator counters are read, because other tests allocate at the same time.
    #[tokio::test]
    async fn analysis_charge_tracks_the_allocator() {
        let schema: Schema =
            serde_json::from_value(json!({"text":{"type":"string","full_text_search":true}}))
                .unwrap();
        let word = |n: u64| -> String {
            (0..3 + n % 6)
                .map(|i| {
                    let h = n
                        .wrapping_mul(8)
                        .wrapping_add(i)
                        .wrapping_mul(0x9e3779b97f4a7c15);
                    (b'a' + ((h >> 40) % 26) as u8) as char
                })
                .collect()
        };
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let net = || {
            tikv_jemalloc_ctl::thread::allocatedp::read().unwrap().get()
                - tikv_jemalloc_ctl::thread::deallocatedp::read()
                    .unwrap()
                    .get()
        };
        // Two fills of the cache's table: 20,000 rows sit near 61 percent of 32,768 buckets and
        // 14,000 near 85 percent, so the charge holds across the table's growth, not at one size.
        for rows in [14_000u64, 20_000] {
            let cache = Arc::new(read_cache::DecodedCache::new(1 << 32, 1));
            let docs: Vec<Arc<Document>> = (0..rows)
                .map(|id| {
                    let text: Vec<String> = (0..90)
                        .map(|_| {
                            let (a, b) = (next() % 4000, next() % 4000);
                            word(a.min(b))
                        })
                        .collect();
                    Arc::new(
                        serde_json::from_value(json!({"id":id,"text":text.join(" ")})).unwrap(),
                    )
                })
                .collect();
            read_cache::scope(read_cache::ReadContext::new(cache.clone()), async {
                let analyzer = Analyzer::new(&schema);
                let before = net();
                let held: Vec<_> = docs.iter().map(|doc| analyzer.tail(doc)).collect();
                let real = (net() - before) as f64 / rows as f64;
                let charged = cache.text_terms.resident_bytes() as f64 / rows as f64;
                println!("analysis bytes per row: real {real:.0}, charged {charged:.0}");
                assert!(held.len() == rows as usize);
                assert!(
                    (0.9..=1.15).contains(&(charged / real)),
                    "charged {charged:.0} against real {real:.0} bytes a row at {rows} rows"
                );
            })
            .await;
        }
    }

    #[tokio::test]
    async fn text_count_cache_evicts_and_honors_a_zero_budget() {
        let schema: Schema =
            serde_json::from_value(json!({"text":{"type":"string","full_text_search":true}}))
                .unwrap();
        for budget in [0, 1 << 24] {
            let cache = Arc::new(read_cache::DecodedCache::new(budget, 1));
            read_cache::scope(read_cache::ReadContext::new(cache.clone()), async {
                let analyzer = Analyzer::new(&schema);
                for id in 0..5000 {
                    let word = format!("term{id}");
                    let doc =
                        Arc::new(serde_json::from_value(json!({"id":id,"text":word})).unwrap());
                    assert_eq!(analyzer.tail(&doc).fields["text"].frequency(&word), 1);
                }
                assert!(cache.text_terms.resident_bytes() <= budget / 8);
                if budget > 0 {
                    assert!(cache.text_terms.resident_bytes() > 0);
                }
                cache.clear();
                assert_eq!(cache.text_terms.resident_bytes(), 0);
            })
            .await;
        }
    }

    #[tokio::test]
    async fn gathered_tail_is_query_local_and_reserves_replaced_document_identities() {
        let schema: Schema = serde_json::from_value(json!({
            "text":{"type":"string","full_text_search":true}
        }))
        .unwrap();
        for budget in [0, 1 << 24] {
            let cache = Arc::new(read_cache::DecodedCache::new(budget, 2));
            let context = read_cache::ReadContext::new(cache);
            read_cache::scope(context.clone(), async {
                let analyzer = Analyzer::new(&schema);
                let mut docs: imbl::OrdMap<bf_types::Id, Arc<Document>> = (0..1024)
                    .map(|id| {
                        (
                            bf_types::Id::Uint(id),
                            Arc::new(
                                serde_json::from_value(json!({
                                    "id":id,"text":"Fox fox blue"
                                }))
                                .unwrap(),
                            ),
                        )
                    })
                    .collect();
                // Held here, so they outlive a cache with no room (the tail keeps no reference).
                let held = analyzer.analyze_all(&docs.values().collect::<Vec<_>>());
                let prepared = Arc::new(PreparedTail::new(
                    analyzer.key().clone(),
                    held.iter().map(Arc::downgrade).collect(),
                    0,
                    0,
                    0,
                ));
                assert_eq!(prepared.rows.len(), docs.len());
                let original = docs[&bf_types::Id::Uint(0)].clone();
                let summary = held[0].clone();
                let mut scoped = context;
                scoped.text_tail = Some(prepared);
                read_cache::scope(scoped, async {
                    let analyzer = Analyzer::new(&schema);
                    assert!(Arc::ptr_eq(&summary, &analyzer.tail_at(0, &original)));
                    Arc::make_mut(docs.get_mut(&bf_types::Id::Uint(0)).unwrap())
                        .insert("text".into(), json!("green"));
                    let replacement = analyzer.tail_at(0, &docs[&bf_types::Id::Uint(0)]);
                    assert_eq!(replacement.fields["text"].frequency("green"), 1);
                    assert_eq!(replacement.fields["text"].frequency("fox"), 0);
                    let changed: Schema = serde_json::from_value(json!({
                        "text":{"type":"string","full_text_search":{"case_sensitive":true}}
                    }))
                    .unwrap();
                    let changed = Analyzer::new(&changed).tail(&original);
                    assert_eq!(changed.fields["text"].frequency("Fox"), 1);
                    assert!(!Arc::ptr_eq(&changed, &summary));
                })
                .await;
                assert!(read_cache::context().unwrap().text_tail.is_none());
            })
            .await;
        }
    }

    #[tokio::test]
    async fn bm25_tail_ties_offsets_and_projections_match_snapshot() {
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            max_segment_rows: 200,
            ..Default::default()
        };
        let engine = Engine::with_config(store.clone(), config.clone());
        engine
            .write(
                "ties",
                serde_json::from_value(json!({
                    "schema":{"text":{"type":"string","full_text_search":true}},
                    "upsert_rows":(0..1200).map(|id|json!({"id":id,"group":id%3,
                        "text":if id%4==0 {"red red blue"}else{"quiet"}})).collect::<Vec<_>>()
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        engine.index_namespace("ties", true).await.unwrap();
        engine.write("ties", serde_json::from_value(json!({
            "upsert_rows":(0..300).chain(1200..1600).filter(|id| ![10,16,24].contains(id)).map(|id|json!({"id":id,
                "group":id%3,"text":if id==1201 {json!(null)}else if id==1202 {json!("")}else{json!("red red blue")}})).collect::<Vec<_>>(),
            "deletes":[10,16,24]
        })).unwrap()).await.unwrap();
        let (state, _) = engine.snapshot("ties", &Consistency::Strong).await.unwrap();
        let mut reference = snapshot::materialize(&store, &state).await.unwrap();
        text::reference_stats(&mut reference);
        for budget in [0, 1 << 24] {
            let context =
                read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(budget, 2)));
            read_cache::scope(context, async {
                for offset in [0, 3, 9] {
                    for rank in [json!(["text","BM25","red red"]), json!(["text","BM25","re",{"last_as_prefix":true}])] {
                        for filter in [None, Some(json!(["group","Eq",1]))] {
                            for projection in [json!(false), json!(["text","group"]), json!(true)] {
                                let mut body = json!({"rank_by":rank,"top_k":10,"offset":offset,
                                    "include_attributes":projection,"compute_attributes":{"blue":["text","BM25","blue"]}});
                                if let Some(filter)=&filter {body["filters"]=filter.clone();}
                                let request: QueryRequest = serde_json::from_value(body).unwrap();
                                let expected=query::execute(&reference,&request).unwrap();
                                let actual=indexed::execute(&store,&state,&request,&config,false).await.unwrap();
                                assert_eq!(serde_json::to_value(actual.result).unwrap(),serde_json::to_value(expected.result).unwrap(),"budget={budget} offset={offset}");
                                assert!(read_cache::context().unwrap().text_tail.is_none());
                            }
                        }
                    }
                }
            }).await;
        }
    }

    /// Queries borrow the unindexed tail: none may copy it (`docs_btree` counts its calls), and
    /// `W17B_TAIL_ROWS=500000 cargo test --release -- --ignored tail_query_latency --nocapture`
    /// times scalar, BM25, and sparse queries against a large tail.
    async fn tail_namespace(rows: u64) -> (Engine, Storage, EngineConfig) {
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            max_segment_rows: 200,
            ..Default::default()
        };
        let engine = Engine::with_config(store.clone(), config.clone());
        engine
            .write(
                "t",
                serde_json::from_value(json!({
                    "schema":{"text":{"type":"string","full_text_search":true}},
                    "upsert_rows":(0..400).map(|id|json!({"id":id,"group":id%3,"text":"red blue"})).collect::<Vec<_>>()
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        engine.index_namespace("t", true).await.unwrap();
        for start in (400..400 + rows).step_by(5000) {
            let end = (start + 5000).min(400 + rows);
            engine
                .write(
                    "t",
                    serde_json::from_value(json!({
                        "upsert_rows":(start..end).map(|id|json!({"id":id,"group":id%3,"text":"red fox"})).collect::<Vec<_>>()
                    }))
                    .unwrap(),
                )
                .await
                .unwrap();
        }
        (engine, store, config)
    }

    fn tail_queries() -> Vec<QueryRequest> {
        [
            json!({"rank_by":["id","desc"],"filters":["group","Eq",1],"top_k":10}),
            json!({"rank_by":["text","BM25","red fox"],"top_k":10}),
            json!({"rank_by":["id","asc"],"top_k":10,"filters":["group","Eq",2]}),
        ]
        .into_iter()
        .map(|b| serde_json::from_value(b).unwrap())
        .collect()
    }

    /// A prepared tail extended by diff has the same rows in the same places as one gathered from
    /// scratch, across appends, mid-map inserts, replaces, and deletes, and is shared as it is when
    /// the snapshot has not changed.
    #[tokio::test]
    async fn an_extended_tail_matches_a_gathered_one() {
        let schema: Schema = serde_json::from_value(json!({
            "text":{"type":"string","full_text_search":true}
        }))
        .unwrap();
        let context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 26, 2)));
        read_cache::scope(context, async {
            let analyzer = Analyzer::new(&schema);
            let slot = crate::tail_text_stats::TailTextStats::default();
            let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
            let mut rnd = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let row = |id: u64, word: u64| -> Arc<Document> {
                Arc::new(
                    serde_json::from_value(json!({"id":id,"text":format!("w{word} common")}))
                        .unwrap(),
                )
            };
            let mut docs: imbl::OrdMap<bf_types::Id, Arc<Document>> = (0..50u64)
                .map(|id| (bf_types::Id::Uint(id * 10), row(id * 10, id)))
                .collect();
            let first = slot.prepared(&analyzer, &docs);
            assert!(Arc::ptr_eq(
                &first,
                &slot.prepared(&analyzer, &docs.clone())
            ));
            for round in 0..200 {
                let mut next = docs.clone();
                for _ in 0..1 + rnd() % 8 {
                    // Appends past the end on half the rounds, anywhere otherwise.
                    let id = if round % 2 == 0 {
                        1000 + round * 20 + rnd() % 20
                    } else {
                        rnd() % 1200
                    };
                    match rnd() % 4 {
                        0 => {
                            next.remove(&bf_types::Id::Uint(id));
                        }
                        _ => {
                            next.insert(bf_types::Id::Uint(id), row(id, rnd() % 100));
                        }
                    }
                }
                let extended = slot.prepared(&analyzer, &next);
                let gathered = analyzer.gather(&next);
                assert_eq!(extended.rows.len(), next.len(), "round {round}");
                for (index, doc) in next.values().enumerate() {
                    // A row the shared vector cannot serve (for example, replaced by identical
                    // content, which the map diff does not report) falls back to the cache, as
                    // scoring does through `tail_at`; the analysis is the same either way.
                    let a = extended
                        .get(index, doc)
                        .unwrap_or_else(|| analyzer.tail(doc));
                    let b = gathered
                        .get(index, doc)
                        .unwrap_or_else(|| analyzer.tail(doc));
                    assert!(Arc::ptr_eq(&a, &b), "round {round} row {index}");
                }
                docs = next;
            }
            slot.clear();
            assert!(Arc::ptr_eq(
                &slot.prepared(&analyzer, &docs),
                &slot.prepared(&analyzer, &docs.clone())
            ));
        })
        .await;
    }

    /// `Slots::append_run` puts every slot at its own position, across partial chunks, shared
    /// whole chunks, runs that start off a boundary, and a clone of a partial last chunk.
    #[test]
    fn slot_runs_land_at_their_own_positions() {
        let marks: Vec<Arc<Analysis>> = (0..CHUNK * 3 + 100)
            .map(|_| {
                Arc::new(Analysis {
                    _source: None,
                    fields: Default::default(),
                })
            })
            .collect();
        let base: Slots = marks.iter().map(Arc::downgrade).collect();
        let mut want: Vec<&Arc<Analysis>> = Vec::new();
        let mut rows = Slots::default();
        // Runs of every shape, with single pushes between them, over a snapshot that is
        // cloned (sharing its partial last chunk) at each step.
        let runs = [
            (0, 10),
            (10, CHUNK),
            (CHUNK, CHUNK),
            (7, 3),
            (CHUNK * 2, CHUNK + 50),
            (0, CHUNK * 2),
            (CHUNK * 3, 100),
            (5, 1),
        ];
        for (start, len) in runs {
            let before = rows.clone();
            rows.append_run(&base, start, len);
            want.extend(&marks[start..start + len]);
            rows.push(Arc::downgrade(&marks[1]));
            want.push(&marks[1]);
            assert_eq!(rows.len(), want.len());
            assert_eq!(rows.iter().count(), want.len());
            for (index, (slot, mark)) in rows.iter().zip(&want).enumerate() {
                assert!(
                    std::ptr::eq(slot.as_ptr(), Arc::as_ptr(mark)),
                    "run ({start}, {len}) slot {index}"
                );
            }
            let chunks = &rows.chunks;
            assert!(chunks[..chunks.len() - 1].iter().all(|c| c.len() == CHUNK));
            // The snapshot before is untouched, and a partial last chunk never doubles.
            assert_eq!(before.iter().count(), before.len());
            assert!(chunks.last().is_some_and(|c| c.capacity() <= CHUNK));
        }
    }

    /// An upsert of identical content replaces the row's allocation without a diff entry, so the
    /// extended tail's slot stays on the old allocation: stale (a miss), never at another row.
    #[tokio::test]
    async fn an_identical_upsert_leaves_a_stale_slot_in_place() {
        let schema = text_schema("text");
        let context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 30, 2)));
        read_cache::scope(context, async {
            let analyzer = Analyzer::new(&schema);
            let slot = crate::tail_text_stats::TailTextStats::default();
            let docs = rows_of("text", 0..10);
            let before = slot.prepared(&analyzer, &docs);
            let mut next = docs.clone();
            let key = bf_types::Id::Uint(4);
            let again: Document = (**docs.get(&key).unwrap()).clone();
            next.insert(key.clone(), Arc::new(again));
            next.insert(
                bf_types::Id::Uint(99),
                rows_of("text", 99..100).values().next().unwrap().clone(),
            );
            let after = slot.prepared(&analyzer, &next);
            for (index, doc) in next.values().enumerate() {
                if let Some(held) = after.rows.get(index).and_then(Weak::upgrade) {
                    assert!(holds_its_row(&held, doc), "row {index}");
                }
            }
            assert!(after.get(4, next.get(&key).unwrap()).is_none());
            assert!(Arc::ptr_eq(&before.rows.chunks[0], &before.rows.chunks[0]));
        })
        .await;
    }

    /// Whether `held` is the analysis of `doc`, or of an older allocation of the same row: an
    /// upsert of identical content replaces the allocation, which the map diff does not report
    /// (so the slot goes stale, a miss that `repair` makes good), and the old allocation may
    /// already be freed. A slot at the wrong position holds another row of the snapshot before,
    /// which is still alive, and whose content differs (the ids do).
    fn holds_its_row(held: &Analysis, doc: &Arc<Document>) -> bool {
        held.is_of(doc)
            || held
                ._source
                .as_ref()
                .is_none_or(|source| source.upgrade().is_none_or(|source| *source == **doc))
    }

    /// Over a tail of several chunks, random snapshots (appends of any size, replacements, deletes,
    /// and inserts anywhere) extended one from the last always hold exactly what a tail gathered
    /// from scratch holds, and the chunks an edit leaves alone are shared with the snapshot before.
    #[tokio::test]
    async fn a_chunked_tail_stays_exact_and_shares_what_did_not_change() {
        let schema: Schema =
            serde_json::from_value(json!({"text":{"type":"string","full_text_search":true}}))
                .unwrap();
        let context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 33, 2)));
        read_cache::scope(context, async {
            let analyzer = Analyzer::new(&schema);
            let slot = crate::tail_text_stats::TailTextStats::default();
            let mut x: u64 = 0x2545_f491_4f6c_dd1d;
            let mut rnd = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let row = |id: u64, word: u64| -> Arc<Document> {
                Arc::new(
                    serde_json::from_value(json!({"id":id,"text":format!("w{word} common")}))
                        .unwrap(),
                )
            };
            let mut docs: imbl::OrdMap<bf_types::Id, Arc<Document>> = (0..CHUNK as u64 * 2 + 700)
                .map(|id| (bf_types::Id::Uint(id * 4), row(id * 4, id)))
                .collect();
            let mut last = slot.prepared(&analyzer, &docs);
            let mut next_id = CHUNK as u64 * 8 + 10;
            let shared = |a: &PreparedTail, b: &PreparedTail| {
                a.rows
                    .chunks
                    .iter()
                    .zip(&b.rows.chunks)
                    .take_while(|(x, y)| Arc::ptr_eq(x, y))
                    .count()
            };
            for round in 0..60u64 {
                let mut next = docs.clone();
                let kind = round % 5;
                match kind {
                    // Appends, small and large.
                    0 | 1 => {
                        let n = if kind == 0 {
                            1 + rnd() % 50
                        } else {
                            1 + rnd() % 6000
                        };
                        for _ in 0..n {
                            next.insert(bf_types::Id::Uint(next_id), row(next_id, rnd() % 50));
                            next_id += 1;
                        }
                    }
                    // Replacements in the middle: positions do not move.
                    2 => {
                        for _ in 0..1 + rnd() % 20 {
                            let id = (rnd() % (next.len() as u64 / 4)) * 4;
                            if next.contains_key(&bf_types::Id::Uint(id)) {
                                next.insert(bf_types::Id::Uint(id), row(id, rnd() % 50));
                            }
                        }
                    }
                    // Deletes anywhere.
                    3 => {
                        for _ in 0..1 + rnd() % 20 {
                            next.remove(&bf_types::Id::Uint((rnd() % (next.len() as u64 * 2)) * 2));
                        }
                    }
                    // A mix, with inserts between existing ids.
                    _ => {
                        for _ in 0..1 + rnd() % 30 {
                            let id = rnd() % (next.len() as u64 * 4 + 40);
                            match rnd() % 3 {
                                0 => {
                                    next.remove(&bf_types::Id::Uint(id));
                                }
                                _ => {
                                    next.insert(bf_types::Id::Uint(id), row(id, rnd() % 50));
                                }
                            }
                        }
                    }
                }
                let extended = slot.prepared(&analyzer, &next);
                let gathered = analyzer.gather(&next);
                assert_eq!(extended.rows.len(), next.len(), "round {round}");
                assert_eq!(extended.rows.iter().count(), next.len(), "round {round}");
                for (index, doc) in next.values().enumerate() {
                    // A slot may be empty (staged admission leaves some rows for later queries),
                    // but a filled slot must hold this row: the fallback below would hide a slot
                    // put at the wrong position.
                    if let Some(held) = extended.rows.get(index).and_then(Weak::upgrade) {
                        assert!(
                            holds_its_row(&held, doc),
                            "round {round} row {index} kind {kind}: slot holds another row"
                        );
                    }
                    let a = extended
                        .get(index, doc)
                        .unwrap_or_else(|| analyzer.tail(doc));
                    let b = gathered
                        .get(index, doc)
                        .unwrap_or_else(|| analyzer.tail(doc));
                    assert!(
                        Arc::ptr_eq(&a, &b),
                        "round {round} row {index} kind {kind} len {} ext {} gat {} ids {:?}",
                        next.len(),
                        extended.get(index, doc).is_some(),
                        gathered.get(index, doc).is_some(),
                        doc.get("id")
                    );
                }
                // Every chunk but the last is full.
                let chunks = &extended.rows.chunks;
                assert!(
                    chunks
                        .iter()
                        .take(chunks.len().saturating_sub(1))
                        .all(|c| c.len() == CHUNK),
                    "round {round}"
                );
                if kind <= 1 {
                    // Appends share every full chunk of the snapshot before.
                    assert!(
                        shared(&last, &extended) >= last.rows.len() / CHUNK,
                        "round {round}"
                    );
                }
                if kind == 2 {
                    // Replacements near the front leave the full chunks behind them shared.
                    assert!(
                        extended.rows.chunks.len() < 5
                            || Arc::ptr_eq(
                                &extended.rows.chunks[extended.rows.chunks.len() - 2],
                                &last.rows.chunks[last.rows.chunks.len() - 2]
                            ),
                        "round {round}"
                    );
                }
                docs = next;
                last = extended;
            }
        })
        .await;
    }

    fn text_schema(name: &str) -> Schema {
        serde_json::from_value(json!({ name: {"type":"string","full_text_search":true} })).unwrap()
    }
    fn rows_of(
        field: &str,
        ids: impl Iterator<Item = u64>,
    ) -> imbl::OrdMap<bf_types::Id, Arc<Document>> {
        ids.map(|id| {
            (
                bf_types::Id::Uint(id),
                Arc::new(
                    serde_json::from_value(json!({"id":id, field: format!("w{} common", id % 7)}))
                        .unwrap(),
                ),
            )
        })
        .collect()
    }
    /// Every row of `tail` that serves its document is that document's cached analysis.
    fn assert_matches(
        analyzer: &Analyzer,
        tail: &PreparedTail,
        docs: &imbl::OrdMap<bf_types::Id, Arc<Document>>,
        what: &str,
    ) {
        assert_eq!(tail.rows.len(), docs.len(), "{what}");
        for (index, doc) in docs.values().enumerate() {
            if let Some(held) = tail.get(index, doc) {
                assert!(held.is_of(doc), "{what} row {index}");
                assert!(
                    Arc::ptr_eq(&held, &analyzer.tail(doc)),
                    "{what} row {index}"
                );
            }
        }
    }

    #[tokio::test]
    async fn repair_makes_evicted_and_stale_rows_good() {
        let schema = text_schema("text");
        let docs = rows_of("text", 0..300);
        // A tail whose analyses were all evicted: they lived in a cache that is gone.
        let dead = read_cache::scope(
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 26, 2))),
            async { Analyzer::new(&schema).gather(&docs) },
        )
        .await;
        assert_eq!(dead.dead(), 300);
        read_cache::scope(
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 26, 2))),
            async {
                let analyzer = Analyzer::new(&schema);
                let healed = analyzer.repair(&dead, &docs);
                assert_eq!(healed.dead(), 0);
                assert_eq!(healed.misses(), 0);
                assert_matches(&analyzer, &healed, &docs, "dead");
                for (index, doc) in docs.values().enumerate() {
                    assert!(healed.get(index, doc).is_some(), "row {index}");
                }
                // An upsert of identical content: the map diff reports nothing, so `extend`
                // keeps the old row's slot, which no longer matches its row.
                let mut same = docs.clone();
                for id in 10..40 {
                    let content = same[&bf_types::Id::Uint(id)].clone();
                    same.insert(bf_types::Id::Uint(id), Arc::new((*content).clone()));
                }
                let extended = analyzer.extend(&healed, &docs, &same);
                let stale = same
                    .values()
                    .enumerate()
                    .filter(|(index, doc)| extended.get(*index, doc).is_none())
                    .count();
                assert_eq!(stale, 30);
                let fixed = analyzer.repair(&extended, &same);
                for (index, doc) in same.values().enumerate() {
                    assert!(fixed.get(index, doc).is_some(), "row {index}");
                }
                // A repair serves the readers of the old tail untouched.
                assert!(healed.get(10, &docs[&bf_types::Id::Uint(10)]).is_some());
            },
        )
        .await;
    }

    #[tokio::test]
    async fn a_repair_the_cache_cannot_hold_backs_off_by_doubling_to_a_bound() {
        let schema = text_schema("text");
        let docs = rows_of("text", 0..640);
        // No room at all: what a repair analyzes is gone again at once.
        read_cache::scope(
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(0, 2))),
            async {
                let analyzer = Analyzer::new(&schema);
                let mut tail = analyzer.gather(&docs);
                assert_eq!(tail.dead(), 640);
                for level in 1..=3u32 {
                    tail = analyzer.repair(&tail, &docs);
                    assert_eq!(tail.futile, level);
                    // The wait doubles each time: 5 misses, then 10, 20, and so on.
                    let wait = 5u64 << level;
                    for _ in 0..wait - 1 {
                        tail.note_miss();
                    }
                    assert!(!tail.wants_repair(), "level {level}");
                    tail.note_miss();
                    assert!(tail.wants_repair(), "level {level}");
                }
                // The wait stops doubling at the number of rows: a cache that never holds them
                // is probed once per that many misses, forever.
                let hopeless =
                    PreparedTail::new(analyzer.key().clone(), tail.rows.clone(), 0, 50, 0);
                for _ in 0..639 {
                    hopeless.note_miss();
                }
                assert!(!hopeless.wants_repair());
                hopeless.note_miss();
                assert!(hopeless.wants_repair());
                // Misses do not store anything, and the readers still get the right rows.
                for (index, doc) in docs.values().enumerate().take(50) {
                    assert!(analyzer.tail_in(&tail, index, doc).is_of(doc));
                }
            },
        )
        .await;
    }

    /// A tail of `docs` made while the cache held `fit` rows' analyses, installed in `slot`, so
    /// that most of its slots are dead once the analyses go.
    async fn pressured_tail(
        slot: &crate::tail_text_stats::TailTextStats,
        schema: &Schema,
        docs: &imbl::OrdMap<bf_types::Id, Arc<Document>>,
        budget: u64,
    ) -> Arc<PreparedTail> {
        read_cache::scope(
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(budget, 2))),
            async { slot.prepared(&Analyzer::new(schema), docs) },
        )
        .await
    }
    /// Read every row of `docs` through `tail` as a query would, from a context holding it.
    async fn read_all(
        context: &read_cache::ReadContext,
        tail: &Arc<PreparedTail>,
        schema: &Schema,
        docs: &imbl::OrdMap<bf_types::Id, Arc<Document>>,
    ) {
        let mut scoped = context.clone();
        scoped.text_tail = Some(tail.clone());
        read_cache::scope(scoped, async {
            let reader = Analyzer::new(schema);
            for (index, doc) in docs.values().enumerate() {
                assert!(reader.tail_at(index, doc).is_of(doc));
            }
        })
        .await;
    }
    /// A cache budget whose text-count share (an eighth) holds about `rows` analyses of `docs`.
    fn room_for(
        schema: &Schema,
        docs: &imbl::OrdMap<bf_types::Id, Arc<Document>>,
        rows: usize,
    ) -> u64 {
        let one = Analyzer::new(schema)
            .analyze(docs.values().next().unwrap(), None)
            .bytes();
        one * rows as u64 * 8
    }
    fn live(tail: &PreparedTail) -> usize {
        tail.rows.len() - tail.dead()
    }

    #[tokio::test]
    async fn misses_under_a_tiny_budget_drive_a_repair_that_serves_most_rows() {
        let schema = text_schema("text");
        let docs = rows_of("text", 0..3_000);
        let slot = crate::tail_text_stats::TailTextStats::default();
        // The cache holds about a tenth of the tail's analyses while it is gathered.
        let tail = pressured_tail(&slot, &schema, &docs, room_for(&schema, &docs, 300)).await;
        assert!(live(&tail) < 600, "{} live", live(&tail));
        // Pressure lifts: a roomy cache, and a query that reads every row misses on the dead ones.
        let context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 26, 2)));
        assert!(!tail.wants_repair());
        read_all(&context, &tail, &schema, &docs).await;
        assert!(tail.misses() >= 2_400 && tail.wants_repair());
        let repaired = read_cache::scope(context.clone(), async {
            slot.prepared(&Analyzer::new(&schema), &docs)
        })
        .await;
        assert!(!Arc::ptr_eq(&tail, &repaired));
        assert!(live(&repaired) >= 2_850, "{} live", live(&repaired));
        assert_eq!(repaired.misses(), 0);
        assert_eq!(repaired.futile, 0);
        // And it is the installed one: the next query shares it, and reads without a miss.
        read_all(&context, &repaired, &schema, &docs).await;
        assert_eq!(repaired.misses(), 0);
        let again = read_cache::scope(context, async {
            slot.prepared(&Analyzer::new(&schema), &docs.clone())
        })
        .await;
        assert!(Arc::ptr_eq(&repaired, &again));
    }

    #[tokio::test]
    async fn a_repair_stops_at_the_stage_the_cache_overflows() {
        let schema = text_schema("text");
        let docs = rows_of("text", 0..3_000);
        // Room for a tenth of the tail.
        let budget = room_for(&schema, &docs, 300);
        read_cache::scope(
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(budget, 2))),
            async {
                let analyzer = Analyzer::new(&schema);
                let dead = PreparedTail::new(
                    analyzer.key().clone(),
                    std::iter::repeat_with(Weak::new).take(docs.len()).collect(),
                    0,
                    0,
                    0,
                );
                let repaired = analyzer.repair(&dead, &docs);
                // Futile, and it did not analyze and drop all 3,000 rows to find out: the held
                // rows are a tenth plus the stage that overflowed, far from every row.
                assert_eq!(repaired.futile, 1);
                assert!(live(&repaired) <= 600, "{} live", live(&repaired));
            },
        )
        .await;
    }

    #[tokio::test]
    async fn the_backoff_recovers_when_pressure_lifts() {
        let schema = text_schema("text");
        let docs = rows_of("text", 0..640);
        let slot = crate::tail_text_stats::TailTextStats::default();
        // No room: every repair is futile, and the wait doubles up to its bound.
        let tail = pressured_tail(&slot, &schema, &docs, 0).await;
        let mut tail = tail;
        let tiny = read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(0, 2)));
        for level in 1..=4u32 {
            let wait = 5u64 << (level - 1);
            while tail.misses() < wait {
                tail.note_miss();
            }
            assert!(tail.wants_repair(), "level {level}");
            tail = read_cache::scope(tiny.clone(), async {
                slot.prepared(&Analyzer::new(&schema), &docs)
            })
            .await;
            assert_eq!(tail.futile, level);
            assert!(!tail.wants_repair());
        }
        // Pressure lifts. The wait is 80 misses by now, and no query had to be fast to get here:
        // the next repair on a roomy cache sticks and clears the backoff.
        let roomy =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 26, 2)));
        for _ in 0..(5u64 << 4) {
            tail.note_miss();
        }
        let healed = read_cache::scope(roomy.clone(), async {
            slot.prepared(&Analyzer::new(&schema), &docs)
        })
        .await;
        assert_eq!(healed.futile, 0);
        assert_eq!(healed.dead(), 0);
        assert!(!healed.wants_repair());
        drop(roomy);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn one_repair_runs_at_a_time_and_the_installed_tail_is_live() {
        let schema = text_schema("text");
        let docs = rows_of("text", 0..1_000);
        let slot = Arc::new(crate::tail_text_stats::TailTextStats::default());
        let tail = pressured_tail(&slot, &schema, &docs, 0).await;
        let context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 26, 2)));
        read_all(&context, &tail, &schema, &docs).await;
        assert!(tail.wants_repair());
        // A repair under way: a query that finds the claim taken reads the tail as it is.
        let claim = tail.claim().expect("free");
        assert!(tail.claim().is_none());
        let skipped = read_cache::scope(context.clone(), async {
            slot.prepared(&Analyzer::new(&schema), &docs)
        })
        .await;
        assert!(Arc::ptr_eq(&tail, &skipped));
        drop(claim);
        // Many queries at once on the one snapshot: the tail they leave behind is live.
        let tasks: Vec<_> = (0..8)
            .map(|_| {
                let (slot, docs, schema, context) =
                    (slot.clone(), docs.clone(), schema.clone(), context.clone());
                tokio::spawn(async move {
                    read_cache::scope(context, async {
                        slot.prepared(&Analyzer::new(&schema), &docs)
                    })
                    .await
                })
            })
            .collect();
        for task in tasks {
            task.await.unwrap();
        }
        let installed = read_cache::scope(context.clone(), async {
            slot.prepared(&Analyzer::new(&schema), &docs)
        })
        .await;
        assert!(!Arc::ptr_eq(&tail, &installed));
        assert_eq!(installed.dead(), 0, "{} dead", installed.dead());
        assert!(!installed.wants_repair());
        // Two analyses of one row racing keep the first one admitted: nothing handed out is retired.
        read_cache::scope(context, async {
            let analyzer = Analyzer::new(&schema);
            let values: Vec<&Arc<Document>> = docs.values().collect();
            let first = analyzer.analyze_all(&values);
            let second = analyzer.analyze_all(&values);
            for (x, y) in first.iter().zip(&second) {
                assert!(Arc::ptr_eq(x, y));
            }
        })
        .await;
    }

    #[tokio::test]
    async fn readers_that_miss_pay_for_one_repair() {
        let schema = text_schema("text");
        let docs = rows_of("text", 0..320);
        let context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 26, 2)));
        read_cache::scope(context.clone(), async {
            let analyzer = Analyzer::new(&schema);
            let slot = crate::tail_text_stats::TailTextStats::default();
            let first = slot.prepared(&analyzer, &docs);
            assert!(Arc::ptr_eq(
                &first,
                &slot.prepared(&analyzer, &docs.clone())
            ));
            // Identical replacements of 40 rows: their slots are stale in the extended tail.
            let mut same = docs.clone();
            for id in 0..40 {
                let content = same[&bf_types::Id::Uint(id)].clone();
                same.insert(bf_types::Id::Uint(id), Arc::new((*content).clone()));
            }
            let extended = slot.prepared(&analyzer, &same);
            assert!(!extended.wants_repair());
            let mut scoped = context.clone();
            scoped.text_tail = Some(extended.clone());
            read_cache::scope(scoped, async {
                let reader = Analyzer::new(&schema);
                for (index, doc) in same.values().enumerate() {
                    assert!(reader.tail_at(index, doc).is_of(doc));
                }
            })
            .await;
            assert_eq!(extended.misses(), 40);
            assert!(extended.wants_repair());
            // The next query on the same snapshot gets a repaired tail, and keeps it for the rest.
            let repaired = slot.prepared(&analyzer, &same);
            assert!(!Arc::ptr_eq(&extended, &repaired));
            assert!(!repaired.wants_repair());
            assert!(Arc::ptr_eq(
                &repaired,
                &slot.prepared(&analyzer, &same.clone())
            ));
            for (index, doc) in same.values().enumerate() {
                assert!(repaired.get(index, doc).is_some(), "row {index}");
            }
        })
        .await;
    }

    /// Shrinking to a few rows (a drain), a new schema, and a cache with room for a fraction of
    /// the rows, each followed by checks of every slot against a gather.
    #[tokio::test]
    async fn the_shared_tail_survives_shrink_schema_change_and_eviction() {
        let schema = text_schema("text");
        // About 40 rows of analyses fit; the tail has 400.
        for budget in [1u64 << 26, 1 << 14, 0] {
            let context =
                read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(budget, 2)));
            read_cache::scope(context, async {
                let analyzer = Analyzer::new(&schema);
                let slot = crate::tail_text_stats::TailTextStats::default();
                let mut docs = rows_of("text", 0..400);
                for round in 0..24u64 {
                    let next = match round % 6 {
                        // Shrink to a handful of rows, then drain to nothing.
                        2 => rows_of("text", 0..3),
                        3 => rows_of("text", 0..0),
                        // Rows come and go in the middle.
                        _ => {
                            let mut next = docs.clone();
                            for id in 0..20 {
                                let id = (round * 37 + id * 11) % 500;
                                if id % 3 == 0 {
                                    next.remove(&bf_types::Id::Uint(id));
                                } else {
                                    next.insert(
                                        bf_types::Id::Uint(id),
                                        rows_of("text", id..id + 1)
                                            .values()
                                            .next()
                                            .unwrap()
                                            .clone(),
                                    );
                                }
                            }
                            next
                        }
                    };
                    let tail = slot.prepared(&analyzer, &next);
                    assert_matches(
                        &analyzer,
                        &tail,
                        &next,
                        &format!("budget {budget} round {round}"),
                    );
                    docs = next;
                }
                // Another schema key: nothing is carried over, and it is its own tail.
                let other = Analyzer::new(&text_schema("other"));
                let moved = rows_of("other", 0..50);
                let tail = slot.prepared(&other, &moved);
                assert_eq!(tail.key(), other.key());
                assert_matches(&other, &tail, &moved, "schema change");
                assert_ne!(tail.key(), analyzer.key());
            })
            .await;
        }
    }

    #[tokio::test]
    async fn concurrent_builders_each_get_a_consistent_tail() {
        let schema = text_schema("text");
        let context =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(1 << 15, 2)));
        let slot = Arc::new(crate::tail_text_stats::TailTextStats::default());
        let mut tasks = Vec::new();
        for worker in 0..6u64 {
            let (context, slot, schema) = (context.clone(), slot.clone(), schema.clone());
            tasks.push(tokio::spawn(read_cache::scope(context, async move {
                let analyzer = Analyzer::new(&schema);
                let mut docs = rows_of("text", 0..200);
                for round in 0..40u64 {
                    // Each worker walks its own line of snapshots over shared storage.
                    for id in 0..5 {
                        let id = 200 + worker * 1000 + round * 5 + id;
                        docs.insert(
                            bf_types::Id::Uint(id),
                            rows_of("text", id..id + 1).values().next().unwrap().clone(),
                        );
                    }
                    if round % 9 == 8 {
                        slot.clear();
                    }
                    let tail = slot.prepared(&analyzer, &docs);
                    assert_matches(
                        &analyzer,
                        &tail,
                        &docs,
                        &format!("worker {worker} round {round}"),
                    );
                    tokio::task::yield_now().await;
                }
            })));
        }
        for task in tasks {
            task.await.unwrap();
        }
    }

    /// `TW1_TAIL_ROWS=300000 cargo test --release -p bf-engine -- --ignored tw1_ceiling --nocapture`
    #[tokio::test(flavor = "multi_thread", worker_threads = 16)]
    #[ignore = "timing run"]
    async fn tw1_ceiling() {
        let rows: u64 = std::env::var("TW1_TAIL_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300_000);
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            max_segment_rows: 200,
            ..Default::default()
        };
        let engine = Engine::with_config(store.clone(), config.clone());
        let mut x: u64 = 88172645463325252;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let text = |r: &mut dyn FnMut() -> u64| {
            (0..90)
                .map(|_| {
                    let a = r() % 4000;
                    let b = r() % 4000;
                    format!("w{}", a.min(b) * 5)
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        engine.write("t", serde_json::from_value(json!({"schema":{"text":{"type":"string","full_text_search":true}},
            "upsert_rows":(0..400u64).map(|id|json!({"id":id,"text":text(&mut rnd)})).collect::<Vec<_>>()})).unwrap()).await.unwrap();
        engine.index_namespace("t", true).await.unwrap();
        for start in (400..400 + rows).step_by(5000) {
            let end = (start + 5000).min(400 + rows);
            engine.write("t", serde_json::from_value(json!({"upsert_rows":(start..end).map(|id|json!({"id":id,"text":text(&mut rnd)})).collect::<Vec<_>>()})).unwrap()).await.unwrap();
        }
        let (state, _) = engine.snapshot("t", &Consistency::Strong).await.unwrap();
        // `TW5_PRESSURE=1`: an analysis cache with room for half the tail's analyses (the text
        // cache is an eighth of the decoded budget).
        let mut budget = 16u64 << 30;
        if std::env::var("TW5_PRESSURE").is_ok() {
            let sizing =
                read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(16 << 30, 2)));
            let total: u64 = read_cache::scope(sizing, async {
                let analyzer = Analyzer::new(&state.schema);
                let docs: Vec<_> = state.docs.values().collect();
                analyzer
                    .analyze_all(&docs)
                    .iter()
                    .map(|analysis| analysis.bytes())
                    .sum()
            })
            .await;
            budget = total / 2 * 8;
            println!(
                "TW5 analyses {total} bytes, text cache {} bytes",
                budget / 8
            );
        }
        let ctx = read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(budget, 2)));
        let sweep_ctx = ctx.clone();
        read_cache::scope(ctx, async {
            let req: QueryRequest = serde_json::from_value(
                json!({"rank_by":["text","BM25","w5 w100 w2000 w15"],"top_k":10}),
            )
            .unwrap();
            for _ in 0..3 {
                indexed::execute(&store, &state, &req, &config, false)
                    .await
                    .unwrap();
            }
            // `TZ1_READERS=n`: only time batches of n queries on n tasks (round TZ1's scaling
            // sweep). `join_all` polls every query on one thread, so it would serialize them.
            if let Some(n) = std::env::var("TZ1_READERS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
            {
                let batches = 8;
                let ctx = sweep_ctx.clone();
                let t = std::time::Instant::now();
                for _ in 0..batches {
                    let tasks: Vec<_> = (0..n)
                        .map(|_| {
                            let (store, state, req, config, ctx) = (
                                store.clone(),
                                state.clone(),
                                req.clone(),
                                config.clone(),
                                ctx.clone(),
                            );
                            tokio::spawn(read_cache::scope(ctx, async move {
                                indexed::execute(&store, &state, &req, &config, false)
                                    .await
                                    .unwrap();
                            }))
                        })
                        .collect();
                    for task in tasks {
                        task.await.unwrap();
                    }
                }
                let secs = t.elapsed().as_secs_f64();
                println!(
                    "TZ1 readers={n} batch_ms={:.1} qps={:.2}",
                    secs * 1e3 / batches as f64,
                    (n * batches) as f64 / secs
                );
                return;
            }
            let mut full = vec![];
            let mut gather = vec![];
            for _ in 0..9 {
                let t = std::time::Instant::now();
                indexed::execute(&store, &state, &req, &config, false)
                    .await
                    .unwrap();
                full.push(t.elapsed().as_secs_f64() * 1e3);
                let analyzer = Analyzer::new(&state.schema);
                let t = std::time::Instant::now();
                let p = analyzer.gather(&state.docs);
                gather.push(t.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(p);
            }
            full.sort_by(|a, b| a.total_cmp(b));
            gather.sort_by(|a, b| a.total_cmp(b));
            let t = std::time::Instant::now();
            for _ in 0..3 {
                let rs = futures::future::join_all(
                    (0..4).map(|_| indexed::execute(&store, &state, &req, &config, false)),
                )
                .await;
                assert!(rs.iter().all(|r| r.is_ok()));
            }
            let full4 = t.elapsed().as_secs_f64() * 1e3 / 3.0;
            let t = std::time::Instant::now();
            for _ in 0..3 {
                futures::future::join_all((0..4).map(|_| async {
                    let a = Analyzer::new(&state.schema);
                    std::hint::black_box(a.gather(&state.docs));
                }))
                .await;
            }
            let gather4 = t.elapsed().as_secs_f64() * 1e3 / 3.0;
            println!("TW1 four-at-once full_ms={full4:.1} gather_ms={gather4:.1}");
            println!(
                "TW1 rows={rows} full_ms={:.1} gather_ms={:.1}",
                full[4], gather[4]
            );
        })
        .await;
    }

    /// Appends at a fixed rate while four clients run BM25, on a preloaded tail:
    /// `TW2_PRELOAD=150000 TW2_SECS=20 cargo test --release -p bf-engine --lib -- --ignored tw2_live --nocapture`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 16)]
    #[ignore = "timing run"]
    async fn tw2_live() {
        let env = |k: &str, d: u64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (preload, secs, clients) = (
            env("TW2_PRELOAD", 150_000),
            env("TW2_SECS", 20),
            env("TW2_CLIENTS", 4),
        );
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            max_segment_rows: 200,
            ..Default::default()
        };
        let engine = Engine::with_config(store.clone(), config.clone());
        let mut x: u64 = 88172645463325252;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut text = move || {
            (0..90)
                .map(|_| {
                    let a = rnd() % 4000;
                    let b = rnd() % 4000;
                    format!("w{}", a.min(b) * 5)
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        engine
            .write(
                "t",
                serde_json::from_value(
                    json!({"schema":{"text":{"type":"string","full_text_search":true}},
            "upsert_rows":(0..400u64).map(|id|json!({"id":id,"text":text()})).collect::<Vec<_>>()}),
                )
                .unwrap(),
            )
            .await
            .unwrap();
        engine.index_namespace("t", true).await.unwrap();
        for start in (400..400 + preload).step_by(5000) {
            let end = (start + 5000).min(400 + preload);
            engine.write("t", serde_json::from_value(json!({"upsert_rows":(start..end).map(|id|json!({"id":id,"text":text()})).collect::<Vec<_>>()})).unwrap()).await.unwrap();
        }
        let ctx =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(16 << 30, 2)));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let req: QueryRequest = serde_json::from_value(
            json!({"rank_by":["text","BM25","w5 w100 w2000 w15"],"top_k":10}),
        )
        .unwrap();
        let mut readers = vec![];
        for _ in 0..clients {
            let (engine, store, config, ctx, stop, req) = (
                engine.clone(),
                store.clone(),
                config.clone(),
                ctx.clone(),
                stop.clone(),
                req.clone(),
            );
            readers.push(tokio::spawn(async move {
                let mut times = vec![];
                let mut first = None;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let t = std::time::Instant::now();
                    let (state, _) = engine.snapshot("t", &Consistency::Strong).await.unwrap();
                    let r = read_cache::scope(
                        ctx.clone(),
                        indexed::execute(&store, &state, &req, &config, false),
                    )
                    .await
                    .unwrap();
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                    first.get_or_insert_with(|| serde_json::to_string(&r.result).unwrap());
                }
                times
            }));
        }
        let started = std::time::Instant::now();
        let mut appended = 0u64;
        let mut next = 400 + preload;
        let limit = env("TW2_ROWS", u64::MAX);
        while started.elapsed().as_secs() < secs && appended < limit {
            let tick = std::time::Instant::now();
            engine.write("t", serde_json::from_value(json!({"upsert_rows":(next..next + 1000).map(|id|json!({"id":id,"text":text()})).collect::<Vec<_>>()})).unwrap()).await.unwrap();
            next += 1000;
            appended += 1000;
            if let Some(left) = std::time::Duration::from_millis(100).checked_sub(tick.elapsed()) {
                tokio::time::sleep(left).await;
            }
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut all = vec![];
        for r in readers {
            all.extend(r.await.unwrap());
        }
        all.sort_by(|a, b| a.total_cmp(b));
        let hwm = std::fs::read_to_string("/proc/self/status")
            .unwrap()
            .lines()
            .find(|l| l.starts_with("VmHWM"))
            .unwrap()
            .to_owned();
        println!(
            "TW2LIVE wall_s={:.1} queries={} p50_ms={:.1} p90_ms={:.1} appended_rows={appended} {}",
            started.elapsed().as_secs_f64(),
            all.len(),
            all[all.len() / 2],
            all[all.len() * 9 / 10],
            hwm.split_whitespace().collect::<Vec<_>>().join(" ")
        );
    }

    /// One sync of a 1,000-row append on a large tail, stage by stage:
    /// `TH3_TAIL=300000 TH3_ROUNDS=30 cargo test --release -p bf-engine --lib -- --ignored th3_sync --nocapture`.
    #[tokio::test]
    #[ignore = "timing run"]
    async fn th3_sync() {
        use crate::tail_text_stats::TailTextStats;
        let env = |k: &str, d: u64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (tail_rows, rounds, batch) = (
            env("TH3_TAIL", 300_000),
            env("TH3_ROUNDS", 30),
            env("TH3_BATCH", 1000),
        );
        let schema: Schema =
            serde_json::from_value(json!({"text":{"type":"string","full_text_search":true}}))
                .unwrap();
        let mut x: u64 = 88172645463325252;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut row = move |id: u64| {
            let text = (0..90)
                .map(|_| format!("w{}", (rnd() % 4000).min(rnd() % 4000) * 5))
                .collect::<Vec<_>>()
                .join(" ");
            Arc::new(serde_json::from_value::<Document>(json!({"id":id,"text":text})).unwrap())
        };
        let mut docs: imbl::OrdMap<bf_types::Id, Arc<Document>> = imbl::OrdMap::new();
        for id in 0..tail_rows {
            docs.insert(bf_types::Id::Uint(id), row(id));
        }
        let ctx =
            read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(16 << 30, 2)));
        read_cache::scope(ctx, async {
            let analyzer = Analyzer::new(&schema);
            let stats = TailTextStats::default();
            let terms: crate::text::QueryTerms = [("text".to_owned(), ["w5".to_owned()].into())].into();
            let mut ns = bf_wal::NamespaceStats::default();
            stats.adjust(&analyzer, &docs, &terms, &mut ns);
            stats.prepared(&analyzer, &docs);
            let (mut t_adjust, mut t_prep, mut t_rows) = (vec![], vec![], vec![]);
            let mut next = tail_rows;
            for _ in 0..rounds {
                let t = std::time::Instant::now();
                for id in next..next + batch {
                    docs.insert(bf_types::Id::Uint(id), row(id));
                }
                next += batch;
                t_rows.push(t.elapsed().as_secs_f64() * 1e3);
                let t = std::time::Instant::now();
                let mut ns = bf_wal::NamespaceStats::default();
                stats.adjust(&analyzer, &docs, &terms, &mut ns);
                t_adjust.push(t.elapsed().as_secs_f64() * 1e3);
                let t = std::time::Instant::now();
                stats.prepared(&analyzer, &docs);
                t_prep.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            let (a, p) = (med(&mut t_adjust), med(&mut t_prep));
            println!(
                "TH3SYNC tail={tail_rows} batch={batch} build_rows_ms={:.2} adjust_ms={a:.2} prepared_ms={p:.2} sync_ms={:.2}",
                med(&mut t_rows),
                a + p
            );
        })
        .await;
    }

    /// Ceiling for a per-snapshot term-to-rows posting map: score only the rows that hold a
    /// query term, against scoring every row (`TW2_TAIL_ROWS=300000`, `--ignored tw2_posting`).
    #[tokio::test]
    #[ignore = "timing run"]
    async fn tw2_posting() {
        let rows: u64 = std::env::var("TW2_TAIL_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300_000);
        let schema: Schema =
            serde_json::from_value(json!({"text":{"type":"string","full_text_search":true}}))
                .unwrap();
        let cfg = schema["text"].text_config().unwrap();
        let mut x: u64 = 88172645463325252;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let docs: Vec<Arc<Document>> = (0..rows)
            .map(|id| {
                let text = (0..90)
                    .map(|_| format!("w{}", (rnd() % 4000).min(rnd() % 4000) * 5))
                    .collect::<Vec<_>>()
                    .join(" ");
                Arc::new(serde_json::from_value(json!({"id":id,"text":text})).unwrap())
            })
            .collect();
        let analyzer = Analyzer::new(&schema);
        let refs: Vec<_> = docs.iter().collect();
        let analyses = analyzer.analyze_all(&refs);
        let query = bf_text::Query::new(text::tokens(&json!("w5 w100 w2000 w15"), &cfg), false);
        let stats = bf_text::CorpusStats {
            total_docs: rows,
            average_doc_length: 90.0,
            ..Default::default()
        };
        let mut scorer = bf_text::PreparedQuery::new(&query, &stats, &cfg);
        // A timing run on words that cannot collide at this size: trust the hashes.
        scorer.bind(
            |_, _| bf_text::TermMode::Hash,
            |_| bf_text::PrefixMode::Absent,
        );
        let t = std::time::Instant::now();
        let mut hits = 0usize;
        let mut sum = 0.0f64;
        for a in &analyses {
            let score = a
                .fields
                .get("text")
                .map_or(0.0, |terms| scorer.score(terms, Vec::new));
            hits += usize::from(score > 0.0);
            sum += f64::from(score);
        }
        let all_ms = t.elapsed().as_secs_f64() * 1e3;
        // The map: query term to the rows holding it (built here for the four terms only; a real
        // map would hold every term, one entry per (term, row)).
        let t = std::time::Instant::now();
        let mut postings: std::collections::BTreeSet<usize> = Default::default();
        let mut entries = 0usize;
        for (i, a) in analyses.iter().enumerate() {
            let terms = &a.fields["text"];
            entries += terms.hashed_terms().count();
            if ["w5", "w100", "w2000", "w15"]
                .iter()
                .any(|t| terms.frequency(t) > 0)
            {
                postings.insert(i);
            }
        }
        let build_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        let mut sum2 = 0.0f64;
        for &i in &postings {
            sum2 += f64::from(scorer.score(&analyses[i].fields["text"], Vec::new));
        }
        let some_ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "TW2POSTING rows={rows} hit_rows={hits} ({:.1} percent) score_all_ms={all_ms:.1} score_posting_rows_ms={some_ms:.1} full_map_entries={entries} (x8 bytes = {} MB) build_ms={build_ms:.1} same={}",
            hits as f64 * 100.0 / rows as f64,
            (entries * 8) >> 20,
            sum == sum2
        );
    }

    #[tokio::test]
    async fn queries_never_copy_the_tail() {
        let (engine, store, config) = tail_namespace(3000).await;
        let (state, _) = engine.snapshot("t", &Consistency::Strong).await.unwrap();
        assert!(state.docs.len() >= 3000);
        let before = crate::TAIL_COPIES.with(|c| c.get());
        for request in tail_queries() {
            indexed::execute(&store, &state, &request, &config, false)
                .await
                .unwrap();
        }
        // An upsert that reads rows (a conditional write) takes the write path too.
        engine
            .write(
                "t",
                serde_json::from_value(json!({"patch_rows":[{"id":500,"group":9}]})).unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            crate::TAIL_COPIES.with(|c| c.get()),
            before,
            "a query or write copied the tail"
        );
    }

    #[tokio::test]
    #[ignore = "timing run: set W17B_TAIL_ROWS"]
    async fn tail_query_latency() {
        let rows: u64 = std::env::var("W17B_TAIL_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(500_000);
        let (engine, store, config) = tail_namespace(rows).await;
        let (state, _) = engine.snapshot("t", &Consistency::Strong).await.unwrap();
        for (i, request) in tail_queries().into_iter().enumerate() {
            let mut times = vec![];
            for _ in 0..7 {
                let t = std::time::Instant::now();
                indexed::execute(&store, &state, &request, &config, false)
                    .await
                    .unwrap();
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "W17B_LATENCY rows={rows} query={i} median_ms={:.1}",
                times[3]
            );
        }
        let t = std::time::Instant::now();
        engine
            .write(
                "t",
                serde_json::from_value(json!({"patch_rows":[{"id":500,"group":9}]})).unwrap(),
            )
            .await
            .unwrap();
        println!(
            "W17B_LATENCY rows={rows} patch_write_ms={:.1}",
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    #[tokio::test]
    async fn serialized_snapshots_match_reference_across_writes_deletes_and_publications() {
        for budget in [0, 1 << 24] {
            let store = Storage::open(&bf_storage::StorageConfig {
                url: "memory://".into(),
                ..Default::default()
            })
            .await
            .unwrap();
            let config = EngineConfig {
                indexing: false,
                decoded_cache_bytes: budget,
                recall_sample_rate: 0.0,
                ..Default::default()
            };
            let engine = Engine::with_config(store.clone(), config.clone());
            let initial = json!({"schema":{"text":{"type":"string","full_text_search":true},"other":{"type":"[]string","full_text_search":true}},"upsert_rows":(0..80).map(|id|json!({"id":id,"group":id%3,"text":if id%7==0 {json!(null)}else if id%5==0 {json!("")}else {json!(format!("red fox fox blue term{}",id%11))},"other":["red fox","blue"]})).collect::<Vec<_>>()});
            engine
                .write("tail", serde_json::from_value(initial).unwrap())
                .await
                .unwrap();
            engine.index_namespace("tail", true).await.unwrap();
            let context =
                read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(budget, 1)));
            read_cache::scope(context,async {
                for step in 0..12u64 {
                    let body=json!({"upsert_rows":[{"id":step*5,"group":step%3,"text":format!("red blue blue update{step}"),"other":["fox", ""]},{"id":100+step,"group":1,"text":"red prefix","other":[]}],"deletes":[step*5+1]});
                    engine.write("tail",serde_json::from_value(body).unwrap()).await.unwrap();
                    let (state,_)=engine.snapshot("tail",&Consistency::Strong).await.unwrap();
                    let mut reference=snapshot::materialize(&store,&state).await.unwrap();
                    text::reference_stats(&mut reference);
                    for raw in [json!(["text","BM25","red fox red"]),json!(["text","BM25","pre",{"last_as_prefix":true}]),json!(["Sum",[["text","BM25","blue"],["other","BM25","fox"]]])] {
                        for filter in [None,Some(json!(["group","Eq",1]))] {
                            let mut body=json!({"rank_by":raw,"top_k":10,"include_attributes":["id"],"compute_attributes":{"blue_score":["text","BM25","blue blue"],"other_score":["other","BM25","red"]}});
                            if let Some(filter)=filter {body["filters"]=filter;}
                            let request:QueryRequest=serde_json::from_value(body).unwrap();
                            let expected=query::execute(&reference,&request).unwrap();
                            for _ in 0..2 {
                                let actual=indexed::execute(&store,&state,&request,&config,false).await.unwrap();
                                assert_eq!(serde_json::to_value(actual.result).unwrap(),serde_json::to_value(&expected.result).unwrap(),"budget={budget} step={step}");
                            }
                        }
                    }
                    if step%3==2 {engine.index_namespace("tail",true).await.unwrap();}
                }
            }).await;
        }
    }

    /// A tail past the fan-out threshold (4,096 rows) is scored in parallel chunks, with rows that
    /// replace, delete, and move the later rows' positions between queries: every answer equals
    /// the reference's, for the top-k path and for the keep-every-score path.
    #[tokio::test]
    async fn a_large_tail_scored_in_chunks_matches_reference() {
        for budget in [0, 1 << 24] {
            let store = Storage::open(&bf_storage::StorageConfig {
                url: "memory://".into(),
                ..Default::default()
            })
            .await
            .unwrap();
            let config = EngineConfig {
                indexing: false,
                decoded_cache_bytes: budget,
                recall_sample_rate: 0.0,
                ..Default::default()
            };
            let engine = Engine::with_config(store.clone(), config.clone());
            let row = |id: u64| json!({"id":id,"group":id%3,"text":format!("red fox blue term{} term{} {}",id%13,id%97,if id.is_multiple_of(5) {"fox fox"} else {"cat"}),"other":["red", format!("t{}", id%7)]});
            let initial = json!({"schema":{"text":{"type":"string","full_text_search":true},"other":{"type":"[]string","full_text_search":true}},"upsert_rows":(0..60).map(row).collect::<Vec<_>>()});
            engine
                .write("big", serde_json::from_value(initial).unwrap())
                .await
                .unwrap();
            engine.index_namespace("big", true).await.unwrap();
            engine
                .write(
                    "big",
                    serde_json::from_value(
                        json!({"upsert_rows":(60..6060).map(row).collect::<Vec<_>>()}),
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
            let context =
                read_cache::ReadContext::new(Arc::new(read_cache::DecodedCache::new(budget, 1)));
            read_cache::scope(context, async {
                for step in 0..3u64 {
                    let body = json!({"upsert_rows":[{"id":step*7,"group":1,"text":format!("red blue update{step}"),"other":["fox"]},row(7000+step)],"deletes":[step*11+3, 100+step]});
                    engine
                        .write("big", serde_json::from_value(body).unwrap())
                        .await
                        .unwrap();
                    let (state, _) = engine
                        .snapshot("big", &Consistency::Strong)
                        .await
                        .unwrap();
                    let mut reference = snapshot::materialize(&store, &state).await.unwrap();
                    text::reference_stats(&mut reference);
                    for raw in [
                        json!(["text","BM25","red fox cat"]),
                        json!(["Sum",[["text","BM25","blue"],["other","BM25","fox"]]]),
                    ] {
                        for filter in [None, Some(json!(["group","Eq",1]))] {
                            let mut body = json!({"rank_by":raw,"top_k":25,"include_attributes":["id"],"compute_attributes":{"blue_score":["text","BM25","blue term3"]}});
                            if let Some(filter) = filter {
                                body["filters"] = filter;
                            }
                            let request: QueryRequest = serde_json::from_value(body).unwrap();
                            let expected = query::execute(&reference, &request).unwrap();
                            let actual = indexed::execute(&store, &state, &request, &config, false)
                                .await
                                .unwrap();
                            assert_eq!(
                                serde_json::to_value(actual.result).unwrap(),
                                serde_json::to_value(&expected.result).unwrap(),
                                "budget={budget} step={step}"
                            );
                        }
                    }
                }
            })
            .await;
        }
    }
}
