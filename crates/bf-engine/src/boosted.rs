//! `Sum(BM25, boost)` where the boost is a non-decreasing function of one numeric attribute, answered
//! by opening only the text windows that can still reach the `k`th total.
//!
//! The text index bounds every window of 128 rows (`bf_text::SegmentReader::window_bounds`). The
//! segment keeps one maximum of the attribute per window (read from the column the first time and
//! held in the shared read cache). A row's total is its BM25 score plus the boost of its value, so
//! no row of a window totals more than `text bound + boost(maximum)`: windows are opened in
//! descending order of that sum, each batch is scored exactly (the same arithmetic the ordinal
//! scorer runs, so totals carry its bits), and the walk stops at the first window whose bound is
//! strictly below the `k`th total. The strict test keeps windows that can only tie, because a
//! tied row with a lower ID would win. Windows that match no text are bounded by the boost alone,
//! so a row that matches no query term can still be found when its attribute is large.
//!
//! A row with no number in the attribute reads as 0 (as `Attribute` reads it), so the segment keeps
//! the numbers with a presence bitmap (a sparse column costs little) and a window that holds such a
//! row has 0 among its candidates for the maximum. A segment whose attribute is not a number type,
//! or whose column would not fit the cache, has no usable maxima, and the ordinal scorer answers it.
use crate::{
    NamespaceState,
    ordinal_scan::{Contender, offer},
    segment,
    sum_text::{self, Scores},
};
use bf_storage::Storage;
use bf_types::*;
use roaring::RoaringBitmap;
use std::{
    collections::{BinaryHeap, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

/// Text work shared by the boosted subqueries of one multi-query that read the same clause under
/// the same filters (a sweep of weights, say): the window bounds and the scored windows are
/// computed once per segment, and each subquery keeps its own top `k` and its own stopping bound.
/// A row's BM25 score does not depend on which windows were scored with it, so a subquery that
/// reuses a window reads the same bits it would have computed.
///
/// Memory scales with the windows in flight, not the namespace: scores are kept per opened window
/// (one block of `WINDOW` scores, allocated when first scored), and a segment's share is dropped
/// as soon as every subquery that shares it has finished that segment.
pub(crate) struct TextShare {
    me: std::sync::Weak<TextShare>,
    segments: Mutex<HashMap<String, Arc<SegmentShare>>>,
    /// Per clause-and-filters sweep state (subquery count, in-flight cap, and wakeup notifier).
    users: HashMap<String, Arc<Sweep>>,
}
/// Coordination state for one clause-and-filters weight sweep.
struct Sweep {
    /// Subqueries participating in this sweep.
    users: usize,
    /// Maximum segments of this sweep that may hold shared score blocks at once.
    max_in_flight: usize,
    /// Segments of this sweep currently open in `TextShare::segments` (guarded by `segments`).
    in_flight: std::sync::atomic::AtomicUsize,
    /// Woken whenever a segment of this sweep is inserted into or removed from `segments`.
    changed: tokio::sync::Notify,
}
/// The scores of one scored window (`f32` bits by row; 0 for a row that does not match).
type Block = Arc<ScoreBlock>;
/// A window's scores (the last window of a segment may be short; its tail stays 0); counted in
/// `SCORE_BYTES` while alive.
struct ScoreBlock([u32; bf_text::WINDOW]);
const BLOCK_BYTES: u64 = (bf_text::WINDOW * 4) as u64;
impl ScoreBlock {
    fn new() -> Arc<Self> {
        let now = SCORE_BYTES.fetch_add(BLOCK_BYTES, Ordering::Relaxed) + BLOCK_BYTES;
        SCORE_PEAK.fetch_max(now, Ordering::Relaxed);
        Arc::new(Self([0; bf_text::WINDOW]))
    }
}
impl Drop for ScoreBlock {
    fn drop(&mut self) {
        SCORE_BYTES.fetch_sub(BLOCK_BYTES, Ordering::Relaxed);
    }
}
static SCORE_BYTES: AtomicU64 = AtomicU64::new(0);
static SCORE_PEAK: AtomicU64 = AtomicU64::new(0);
/// The most bytes of shared window scores alive at once since the process started (or since
/// `reset_score_peak`), for tests and benchmarks.
pub fn shared_score_peak_bytes() -> u64 {
    SCORE_PEAK.load(Ordering::Relaxed)
}
/// The bytes of shared window scores alive now.
pub fn shared_score_bytes() -> u64 {
    SCORE_BYTES.load(Ordering::Relaxed)
}
/// Restart the peak from the bytes alive now.
pub fn reset_shared_score_peak() {
    SCORE_PEAK.store(SCORE_BYTES.load(Ordering::Relaxed), Ordering::Relaxed);
}
/// A subquery's view of the windows it has opened in a segment.
type Blocks = Vec<Option<Block>>;
/// One segment's shared text work.
pub(crate) struct SegmentShare {
    parent: std::sync::Weak<TextShare>,
    sweep: Arc<Sweep>,
    key: String,
    /// Subqueries that have not yet finished this segment.
    remaining: std::sync::atomic::AtomicUsize,
    bounds: tokio::sync::OnceCell<Arc<Vec<f64>>>,
    /// Every window scored so far.
    scored: tokio::sync::Mutex<Blocks>,
    /// Windows subqueries are about to need: whichever takes the lock scores them all in one search
    /// (one pass over the postings and one set of per-search costs), so the others find them done.
    wanted: Mutex<Vec<usize>>,
}
/// Held by a subquery while it works on a segment; the last one out releases the segment's share
/// and its concurrency slot.
pub(crate) struct SegmentLease(Arc<SegmentShare>);
impl Drop for SegmentLease {
    fn drop(&mut self) {
        let share = &self.0;
        let left = share.remaining.fetch_sub(1, Ordering::AcqRel);
        if left == 1 {
            if let Ok(mut scored) = share.scored.try_lock() {
                *scored = Vec::new();
            }
            if let Some(parent) = share.parent.upgrade() {
                let mut segments = parent
                    .segments
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if segments.remove(&share.key).is_some() {
                    let active = share.sweep.in_flight.load(Ordering::Relaxed);
                    share
                        .sweep
                        .in_flight
                        .store(active.saturating_sub(1), Ordering::Relaxed);
                    drop(segments);
                    share.sweep.changed.notify_waiters();
                }
            }
        }
    }
}
fn shareable(q: &QueryRequest) -> bool {
    q.limit.as_ref().and_then(Limit::per).is_none()
        && q.aggregate_by.is_none()
        && q.group_by.is_none()
}
impl TextShare {
    /// A share for the subqueries of a multi-query when at least two of them are boosted over the
    /// same clause and filters, else `None` (a lone query keeps no copy of its scored windows).
    /// `max_in_flight` caps how many segments of each shared sweep may hold scores at once, so a
    /// fast subquery cannot run arbitrarily far ahead of a slow one and pin the whole namespace.
    pub(crate) fn of_queries(queries: &[QueryRequest], max_in_flight: usize) -> Option<Arc<Self>> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for key in queries
            .iter()
            .filter(|q| shareable(q))
            .filter_map(share_key)
        {
            *counts.entry(key).or_default() += 1;
        }
        let slots = max_in_flight.max(1);
        let users: HashMap<String, Arc<Sweep>> = counts
            .into_iter()
            .filter(|&(_, n)| n > 1)
            .map(|(k, n)| {
                (
                    k,
                    Arc::new(Sweep {
                        users: n,
                        max_in_flight: slots,
                        in_flight: 0.into(),
                        changed: tokio::sync::Notify::new(),
                    }),
                )
            })
            .collect();
        (!users.is_empty()).then(|| {
            Arc::new_cyclic(|me| Self {
                me: me.clone(),
                segments: Mutex::default(),
                users,
            })
        })
    }
    /// Enter `docs_key` for `q`, waiting for a concurrency slot only when creating a new segment
    /// share. Must be awaited before acquiring a worker permit so slow subqueries can always make
    /// progress on already-opened segments.
    pub(crate) async fn enter(&self, docs_key: &str, q: &QueryRequest) -> Option<SegmentLease> {
        if !shareable(q) {
            return None;
        }
        let own = share_key(q)?;
        let sweep = self.users.get(&own)?.clone();
        let key = format!("{docs_key}|{own}");
        loop {
            let notified = sweep.changed.notified();
            tokio::pin!(notified);
            // Register before checking `segments` so neither a sibling insert nor a slot release
            // can slip between our check and awaiting `notified`.
            notified.as_mut().enable();
            {
                let mut segments = self
                    .segments
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(existing) = segments.get(&key).cloned() {
                    return Some(SegmentLease(existing));
                }
                let active = sweep.in_flight.load(Ordering::Relaxed);
                if active < sweep.max_in_flight {
                    sweep.in_flight.store(active + 1, Ordering::Relaxed);
                    let share = Arc::new(SegmentShare {
                        parent: self.me.clone(),
                        sweep: sweep.clone(),
                        key: key.clone(),
                        remaining: sweep.users.into(),
                        bounds: Default::default(),
                        scored: Default::default(),
                        wanted: Default::default(),
                    });
                    segments.insert(key, share.clone());
                    drop(segments);
                    sweep.changed.notify_waiters();
                    return Some(SegmentLease(share));
                }
            }
            notified.await;
        }
    }
    /// The segment's share for a subquery's clause and filters, if entered.
    pub(crate) fn segment(&self, docs_key: &str, q: &QueryRequest) -> Option<Arc<SegmentShare>> {
        if !shareable(q) {
            return None;
        }
        let own = share_key(q)?;
        let key = format!("{docs_key}|{own}");
        self.segments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned()
    }
}
/// What makes two subqueries' text work interchangeable: the clause and the filters (so the same
/// rows are allowed).
fn share_key(q: &QueryRequest) -> Option<String> {
    let boost = Boost::of(q.rank_by.as_ref()?)?;
    Some(format!(
        "{}|{}",
        serde_json::to_string(boost.clause).ok()?,
        serde_json::to_string(&q.filters).ok()?
    ))
}
impl SegmentShare {
    /// The scored blocks of `windows`' allowed rows, scoring only the windows no subquery has scored.
    async fn scores(
        &self,
        reader: &bf_text::SegmentReader,
        text: (
            &bf_text::Query,
            &bf_text::CorpusStats,
            &bf_types::FullTextConfig,
        ),
        allowed: &RoaringBitmap,
        windows: &[usize],
        rows: usize,
    ) -> std::io::Result<Vec<(usize, Block)>> {
        self.wanted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend_from_slice(windows);
        let mut scored = self.scored.lock().await;
        let mut missing = std::mem::take(
            &mut *self
                .wanted
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        missing.sort_unstable();
        missing.dedup();
        if scored.is_empty() {
            scored.resize(rows.div_ceil(bf_text::WINDOW), None);
        }
        missing.retain(|&w| scored[w].is_none());
        let mut mask = RoaringBitmap::new();
        for &w in &missing {
            mask.extend(allowed.range(window_rows(w, rows)));
        }
        let own = windows
            .iter()
            .filter(|&&w| missing.binary_search(&w).is_ok())
            .count();
        REUSED.fetch_add((windows.len() - own) as u64, Ordering::Relaxed);
        if !missing.is_empty() {
            let hits = reader
                .search_prefetched(text.0, text.1, text.2, mask.len() as usize, Some(&mask))
                .await?;
            let mut blocks: Vec<Block> = missing.iter().map(|_| ScoreBlock::new()).collect();
            for hit in hits {
                let w = hit.row as usize / bf_text::WINDOW;
                let i = missing
                    .binary_search(&w)
                    .expect("a hit lies in a mask window");
                Arc::get_mut(&mut blocks[i])
                    .expect("a new block is unshared")
                    .0[hit.row as usize % bf_text::WINDOW] = hit.score.to_bits();
            }
            for (w, block) in missing.into_iter().zip(blocks) {
                scored[w] = Some(block);
            }
        }
        let mut got: Vec<(usize, Block)> = windows
            .iter()
            .map(|&w| (w, scored[w].clone().expect("a wanted window is scored")))
            .collect();
        got.sort_unstable_by_key(|(w, _)| *w);
        Ok(got)
    }
}
/// A batch's scores by row.
enum Lookup {
    Owned(Scores),
    /// The batch's windows in ascending order, and the index of the one read last (rows are read in
    /// ascending order, so it is nearly always the next read's window too).
    Shared(Vec<(usize, Block)>, std::cell::Cell<usize>),
}
impl Lookup {
    fn shared(blocks: Vec<(usize, Block)>) -> Self {
        Lookup::Shared(blocks, std::cell::Cell::new(0))
    }
    fn get(&self, row: u32) -> f32 {
        match self {
            Lookup::Owned(scores) => scores.get(row),
            Lookup::Shared(blocks, last) => {
                let w = row as usize / bf_text::WINDOW;
                let mut i = last.get();
                if blocks[i].0 != w {
                    i = blocks
                        .binary_search_by_key(&w, |(w, _)| *w)
                        .expect("a batch row lies in a scored window");
                    last.set(i);
                }
                f32::from_bits(blocks[i].1.0[row as usize % bf_text::WINDOW])
            }
        }
    }
}
/// The rows of window `w`.
fn window_rows(w: usize, rows: usize) -> std::ops::Range<u32> {
    (w * bf_text::WINDOW) as u32..((w + 1) * bf_text::WINDOW).min(rows) as u32
}

/// Window counts of the boosted path since the process started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoostOutcomes {
    /// Segments the path answered (a segment with no usable maxima is not counted).
    pub segments: u64,
    /// Windows with a bound above zero and an allowed row, in those segments.
    pub candidates: u64,
    /// Windows the path opened and scored.
    pub opened: u64,
    /// Windows a subquery took from another subquery's scoring (a sweep of weights).
    pub reused: u64,
    /// Windows with no possible text match skipped because they can only tie the `k`th total
    /// with IDs above the `k`th row's.
    pub tied: u64,
}
static SEGMENTS: AtomicU64 = AtomicU64::new(0);
static CANDIDATES: AtomicU64 = AtomicU64::new(0);
static OPENED: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static TIED: AtomicU64 = AtomicU64::new(0);
/// How many windows the boosted path considered and opened, for tests and benchmarks.
pub fn boost_outcomes() -> BoostOutcomes {
    BoostOutcomes {
        segments: SEGMENTS.load(Ordering::Relaxed),
        candidates: CANDIDATES.load(Ordering::Relaxed),
        opened: OPENED.load(Ordering::Relaxed),
        reused: REUSED.load(Ordering::Relaxed),
        tied: TIED.load(Ordering::Relaxed),
    }
}

/// A rank of the form `Sum(clause, term)`: one BM25 clause and one term that reads a single numeric
/// attribute and never decreases as its value grows (a non-negative weight, `Saturate`, and so on).
pub(crate) struct Boost<'a> {
    pub clause: &'a RankBy,
    term: &'a RankBy,
    attribute: String,
}

impl<'a> Boost<'a> {
    pub(crate) fn of(rank: &'a RankBy) -> Option<Self> {
        let RankBy::Sum(xs) = rank else {
            return None;
        };
        let [a, b] = xs.as_slice() else {
            return None;
        };
        let (clause, term) = match (a, b) {
            (RankBy::Bm25 { .. }, RankBy::Bm25 { .. }) => return None,
            (RankBy::Bm25 { .. }, _) => (a, b),
            (_, RankBy::Bm25 { .. }) => (b, a),
            _ => return None,
        };
        let attribute = sum_text::monotone_attribute(term)?;
        (attribute != "id").then_some(Self {
            clause,
            term,
            attribute,
        })
    }
    /// The attribute the boost reads.
    pub(crate) fn attribute(&self) -> &str {
        &self.attribute
    }
}

/// The term's value at an attribute value, with the full scorer's operations (the caller adds a
/// relative allowance for the order the total's terms are added in).
fn term_at(x: &RankBy, v: f64) -> f64 {
    match x {
        RankBy::Constant(n) => n.as_f64().unwrap_or(0.0),
        RankBy::Attribute(_) => v,
        RankBy::Product { weight, expr, .. } => weight * term_at(expr, v),
        RankBy::Sum(xs) => xs.iter().map(|x| term_at(x, v)).sum(),
        RankBy::Max(xs) => xs.iter().map(|x| term_at(x, v)).fold(0.0, f64::max),
        RankBy::Saturate { expr, params } => {
            let (midpoint, exponent) =
                sum_text::bounded_params(params).expect("a monotone term has bounded parameters");
            let x = term_at(expr, v).max(0.0);
            1.0 - 1.0 / (1.0 + (x / midpoint).powf(exponent))
        }
        _ => f64::INFINITY,
    }
}

/// An attribute's values in a segment and its largest value in each window; `None` when the
/// attribute is not a number type or its column would not fit the cache (kept so the column is not
/// read again to learn that).
pub(crate) struct WindowMaxima(Option<Column>);
struct Column {
    /// Which rows hold a number, one bit per row; `None` when every row does (the values are then
    /// by row).
    present: Option<Presence>,
    /// The numbers: by row when `present` is `None`, else in the order of the present rows.
    values: Vec<f64>,
    /// Per window, the largest value, counting 0 when some row of the window holds none (a missing
    /// value reads as 0, as `Attribute` reads it).
    maxima: Vec<f64>,
}

/// A presence bitmap with the number of present rows before each window, so the index of a row's
/// value is one lookup and a popcount over at most two words (a window is 128 rows).
struct Presence {
    words: Vec<u64>,
    before: Vec<u32>,
}

impl Presence {
    fn new(present: &RoaringBitmap, rows: usize) -> Self {
        let mut words = vec![0u64; rows.div_ceil(64).next_multiple_of(2)];
        for row in present {
            words[row as usize / 64] |= 1 << (row % 64);
        }
        let mut before = Vec::with_capacity(words.len() / 2);
        let mut n = 0u32;
        for pair in words.chunks(2) {
            before.push(n);
            n += pair.iter().map(|w| w.count_ones()).sum::<u32>();
        }
        Self { words, before }
    }
    /// The index of the row's value among the present values, or `None` when the row holds none.
    fn index(&self, row: u32) -> Option<usize> {
        let (word, bit) = (row as usize / 64, row % 64);
        let w = self.words[word];
        if w >> bit & 1 == 0 {
            return None;
        }
        let mut n = self.before[row as usize / bf_text::WINDOW] as usize;
        if word % 2 == 1 {
            n += self.words[word - 1].count_ones() as usize;
        }
        Some(n + (w & ((1u64 << bit) - 1)).count_ones() as usize)
    }
    fn bytes(&self) -> u64 {
        self.words.len() as u64 * 8 + self.before.len() as u64 * 4
    }
}

impl Column {
    /// The row's value, 0 when it holds none.
    fn value(&self, row: u32) -> f64 {
        match &self.present {
            None => self.values[row as usize],
            Some(p) => p.index(row).map_or(0.0, |i| self.values[i]),
        }
    }
    /// What the cache is charged: values, window maxima, and the presence bits when there are any.
    fn bytes(&self) -> u64 {
        (self.values.len() + self.maxima.len()) as u64 * 8
            + self.present.as_ref().map_or(0, Presence::bytes)
            + 64
    }
}

/// The values and maxima of `attribute` over each window of the segment, read from the column once
/// per segment and kept in the shared read cache.
async fn maxima(
    store: &Storage,
    state: &NamespaceState,
    seg: &bf_wal::Segment,
    attribute: &str,
) -> Result<Arc<WindowMaxima>, ApiError> {
    if !matches!(
        state
            .schema
            .get(attribute)
            .and_then(|a| a.data_type.as_ref()),
        Some(AttributeType::Scalar(
            ScalarType::Int | ScalarType::Uint | ScalarType::Float
        ))
    ) {
        return Ok(Arc::new(WindowMaxima(None)));
    }
    let Some(docs) = seg.files.get("docs") else {
        return Ok(Arc::new(WindowMaxima(None)));
    };
    let rows = seg.row_count as usize;
    let windows = rows.div_ceil(bf_text::WINDOW);
    let key = format!("{}:{attribute}:window-maxima", docs.key);
    if let Some(found) = crate::read_cache::get::<WindowMaxima>(&key, (rows + windows) as u64 * 8) {
        return Ok(found);
    }
    // A column that would take more than an eighth of the read cache would evict what other queries
    // share, and could not stay resident: the ordinal scorer answers such a segment.
    let cap = crate::read_cache::capacity() / MAX_CACHE_SHARE;
    let unusable = || crate::read_cache::insert(&key, 64, WindowMaxima(None));
    let Some(read) = segment::numeric_column(store, seg, attribute, cap).await? else {
        return Ok(unusable());
    };
    let segment::NumericColumn { present, values } = read;
    let mut best = vec![f64::NEG_INFINITY; windows];
    let mut held = vec![0usize; windows];
    for (row, &v) in present.iter().zip(&values) {
        let w = row as usize / bf_text::WINDOW;
        best[w] = best[w].max(v);
        held[w] += 1;
    }
    for (w, (m, &n)) in best.iter_mut().zip(&held).enumerate() {
        let len = ((w + 1) * bf_text::WINDOW).min(rows) - w * bf_text::WINDOW;
        if n < len {
            *m = m.max(0.0);
        }
    }
    let column = Column {
        present: (present.len() as usize != rows).then(|| Presence::new(&present, rows)),
        values,
        maxima: best,
    };
    let bytes = column.bytes();
    if bytes > cap {
        return Ok(unusable());
    }
    Ok(crate::read_cache::insert(
        &key,
        bytes,
        WindowMaxima(Some(column)),
    ))
}

/// The segment's contenders: the rows to hydrate, and the clause's hits among them.
pub(crate) struct Selection {
    pub rows: RoaringBitmap,
    pub hits: Vec<bf_text::SearchHit>,
}

/// A segment's cached values may take at most `1 / MAX_CACHE_SHARE` of the read cache.
const MAX_CACHE_SHARE: u64 = 8;
/// Windows in the first batch; each later batch is four times larger, up to `MAX_BATCH`.
const FIRST_BATCH: usize = 16;
const MAX_BATCH: usize = 512;
/// Relative allowance for the order a total's two terms are added in (the bound adds in `f64`).
const SLACK: f64 = 1e-9;

/// The best `k` rows of the segment by total (ties by ID), or `None` when this segment has no
/// usable maxima and the ordinal scorer must answer it.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn select(
    store: &Storage,
    state: &NamespaceState,
    seg: &bf_wal::Segment,
    reader: &bf_text::SegmentReader,
    boost: &Boost<'_>,
    query: &bf_text::Query,
    stats: &bf_text::CorpusStats,
    cfg: &bf_types::FullTextConfig,
    allowed: &RoaringBitmap,
    k: usize,
    shared: Option<&crate::indexed::Floors>,
    share: Option<&SegmentShare>,
) -> Result<Option<Selection>, ApiError> {
    let started = std::time::Instant::now();
    let maxima = maxima(store, state, seg, boost.attribute()).await?;
    let Some(column) = maxima.0.as_ref() else {
        return Ok(None);
    };
    crate::ann::stage(started, "boost maxima");
    let text = match share {
        Some(share) => share
            .bounds
            .get_or_try_init(|| async {
                reader.window_bounds(query, stats, cfg).await.map(Arc::new)
            })
            .await
            .map_err(segment::index_error)?
            .clone(),
        None => Arc::new(
            reader
                .window_bounds(query, stats, cfg)
                .await
                .map_err(segment::index_error)?,
        ),
    };
    crate::ann::stage(started, "boost text bounds");
    let ids = segment::ids(store, seg).await?;
    let rows = seg.row_count as usize;
    let mut order: Vec<(f64, usize)> = Vec::new();
    for (w, &m) in column.maxima.iter().enumerate() {
        let (start, end) = (
            (w * bf_text::WINDOW) as u32,
            ((w + 1) * bf_text::WINDOW).min(rows) as u32,
        );
        let bound = (text.get(w).copied().unwrap_or(0.0) + term_at(boost.term, m)) * (1.0 + SLACK);
        if bound > 0.0 && allowed.range(start..end).next().is_some() {
            order.push((bound, w));
        }
    }
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut best: BinaryHeap<Contender> = BinaryHeap::new();
    let mut all_hits: Vec<bf_text::SearchHit> = Vec::new();
    let mut shared_scores: Blocks = Vec::new();
    let (mut next, mut batch, mut opened, mut tied) = (0, FIRST_BATCH, 0, 0u64);
    let mut global: Option<f64> = None;
    while next < order.len() && k > 0 {
        // The segment's own `k`th total, or the `k`th among every segment's scored rows if higher.
        let local = (best.len() == k)
            .then(|| best.peek().map(|c| c.score))
            .flatten();
        let floor = match (local, global) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        let mut mask = RoaringBitmap::new();
        let mut opening = Vec::new();
        let mut taken = 0;
        while next < order.len() && taken < batch {
            let (bound, w) = order[next];
            // Bounds descend and the floor only rises: nothing after this window can reach it.
            if floor.is_some_and(|f| bound < f) {
                next = order.len();
                break;
            }
            next += 1;
            // A window no query term occurs in totals exactly `boost(maximum)` at best, so when
            // that is below the segment's `k`th total, or ties it and every ID in the window is
            // above the `k`th row's, no row of it can place (a tie goes to the lower ID).
            if best.len() == k
                && text.get(w).copied().unwrap_or(0.0) == 0.0
                && let Some(worst) = best.peek()
            {
                let best_total = term_at(boost.term, column.maxima[w]);
                if best_total < worst.score
                    || (best_total == worst.score
                        && allowed
                            .range(window_rows(w, rows))
                            .all(|row| ids[row as usize] >= *worst.id))
                {
                    tied += 1;
                    continue;
                }
            }
            taken += 1;
            opening.push(w);
            mask.extend(allowed.range(window_rows(w, rows)));
        }
        if mask.is_empty() {
            break;
        }
        opened += taken;
        // This batch's scores: from the search, or (in a sweep) the segment's shared array.
        let (scores, hits) = match share {
            Some(share) => {
                let blocks = share
                    .scores(reader, (query, stats, cfg), allowed, &opening, rows)
                    .await
                    .map_err(segment::index_error)?;
                if shared_scores.is_empty() {
                    shared_scores.resize(rows.div_ceil(bf_text::WINDOW), None);
                }
                for (w, b) in &blocks {
                    shared_scores[*w] = Some(b.clone());
                }
                (Lookup::shared(blocks), Vec::new())
            }
            None => {
                let hits = reader
                    .search_prefetched(query, stats, cfg, mask.len() as usize, Some(&mask))
                    .await
                    .map_err(segment::index_error)?;
                (
                    Lookup::Owned(Scores::new(hits.clone(), seg.row_count)),
                    hits,
                )
            }
        };
        let mut totals: Vec<f64> = Vec::new();
        for row in &mask {
            // The full scorer's arithmetic: the clause's `f32` score as `f64`, plus the term.
            let score = f64::from(scores.get(row)) + term_at(boost.term, column.value(row));
            if score <= 0.0 {
                continue;
            }
            totals.push(score);
            offer(
                &mut best,
                Contender {
                    score,
                    id: &ids[row as usize],
                    row,
                },
                k,
            );
        }
        if let Some(shared) = shared {
            global = shared.offer_totals(totals.into_iter());
        }
        all_hits.extend(hits);
        batch = (batch * 4).min(MAX_BATCH);
    }
    SEGMENTS.fetch_add(1, Ordering::Relaxed);
    CANDIDATES.fetch_add(order.len() as u64, Ordering::Relaxed);
    OPENED.fetch_add(opened as u64, Ordering::Relaxed);
    TIED.fetch_add(tied, Ordering::Relaxed);
    if crate::ann::trace_stages() {
        let ideal = best.peek().map_or(0, |worst| {
            order
                .iter()
                .filter(|(bound, _)| *bound >= worst.score)
                .count()
        });
        eprintln!(
            "STAGE boost windows {} candidates {} opened {opened} ideal {ideal} rows {rows} present {} cache_bytes {}",
            column.maxima.len(),
            order.len(),
            column
                .present
                .as_ref()
                .map_or(rows, |_| column.values.len()),
            column.bytes()
        );
    }
    let mut selected = RoaringBitmap::new();
    for c in &best {
        selected.insert(c.row);
    }
    if share.is_some() {
        // A winner's hit is its score in its window's block (0 when it matches no term).
        for row in &selected {
            let score = f32::from_bits(
                shared_scores[row as usize / bf_text::WINDOW]
                    .as_ref()
                    .expect("a winner's window was scored")
                    .0[row as usize % bf_text::WINDOW],
            );
            if score > 0.0 {
                all_hits.push(bf_text::SearchHit { row, score });
            }
        }
    }
    all_hits.retain(|h| selected.contains(h.row));
    crate::ann::stage(started, "boost total");
    Ok(Some(Selection {
        rows: selected,
        hits: all_hits,
    }))
}

#[cfg(test)]
mod tests {
    use super::TextShare;
    use bf_types::QueryRequest;
    use futures::{StreamExt, future::join_all};
    use serde_json::json;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    #[tokio::test]
    async fn text_share_enter_does_not_deadlock_when_siblings_queue_behind_cap() {
        let sub = |w: f64| -> QueryRequest {
            serde_json::from_value(json!({
                "rank_by": ["Sum", [["text", "BM25", "hello"], ["Product", w, ["Attribute", "m"]]]],
                "top_k": 10
            }))
            .unwrap()
        };
        let queries = vec![sub(0.1), sub(1.0), sub(10.0), sub(100.0)];
        let max_in_flight = 2;
        let share = TextShare::of_queries(&queries, max_in_flight).expect("shareable sweep");
        let segs: Vec<String> = (0..32).map(|i| format!("seg-{i}")).collect();
        let sweep = share.users.values().next().unwrap().clone();

        tokio::time::timeout(
            Duration::from_secs(5),
            join_all(queries.iter().enumerate().map(|(qi, q)| {
                let share = share.clone();
                let segs = segs.clone();
                let q = q.clone();
                let sweep = sweep.clone();
                async move {
                    futures::stream::iter(segs)
                        .map(|seg| {
                            let share = share.clone();
                            let q = q.clone();
                            let sweep = sweep.clone();
                            async move {
                                let lease = share.enter(&seg, &q).await.expect("segment lease");
                                assert!(
                                    sweep.in_flight.load(Ordering::Acquire) <= max_in_flight,
                                    "exceeded max_in_flight"
                                );
                                // Stagger subqueries so fast ones queue on new segments while slow
                                // ones are still catching up on already-open segments.
                                for _ in 0..=qi {
                                    tokio::task::yield_now().await;
                                }
                                drop(lease);
                            }
                        })
                        .buffer_unordered(4)
                        .collect::<Vec<()>>()
                        .await;
                }
            })),
        )
        .await
        .expect("TextShare::enter must not deadlock when siblings wait for the same segment");

        assert_eq!(sweep.in_flight.load(Ordering::Acquire), 0);
        assert!(share.segments.lock().unwrap().is_empty());
    }
}
