use crate::{FtsParams, Token};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Namespace-wide statistics, including all segments and the unindexed WAL tail.
///
/// Present but empty fields contribute a normalization length of one. Missing
/// fields are excluded from these statistics. Deleted or superseded rows
/// must be removed by the engine before combining statistics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CorpusStats {
    /// Number of documents with this field, including present but empty text.
    pub total_docs: u64,
    /// Average normalization length (retained token count, with a minimum of one).
    pub average_doc_length: f64,
    /// Number of documents containing each term (not its total occurrence count).
    pub document_frequencies: BTreeMap<String, u64>,
}

impl CorpusStats {
    /// Compute statistics for tokenized documents, suitable for a WAL tail.
    pub fn from_documents(documents: &[Vec<Token>]) -> Self {
        let mut stats = Self {
            total_docs: documents.len() as u64,
            ..Self::default()
        };
        let mut length = 0u64;
        for doc in documents {
            length += doc.len().max(1) as u64;
            for term in doc.iter().map(|t| &t.text).collect::<BTreeSet<_>>() {
                *stats.document_frequencies.entry(term.clone()).or_default() += 1;
            }
        }
        stats.average_doc_length = if stats.total_docs == 0 {
            0.0
        } else {
            length as f64 / stats.total_docs as f64
        };
        stats
    }

    /// Combine disjoint collections, weighting their average lengths by document count.
    pub fn merge(&mut self, other: &Self) {
        let length = self.average_doc_length * self.total_docs as f64
            + other.average_doc_length * other.total_docs as f64;
        self.total_docs += other.total_docs;
        self.average_doc_length = if self.total_docs == 0 {
            0.0
        } else {
            length / self.total_docs as f64
        };
        for (term, count) in &other.document_frequencies {
            *self.document_frequencies.entry(term.clone()).or_default() += count;
        }
    }
}

/// A normalized query. Repeated terms retain their query frequency.
#[derive(Clone, Debug, Default)]
pub struct Query {
    /// Tokens in query order (positions are used by phrase filters).
    pub tokens: Vec<Token>,
    /// Treat the last retained token as a byte prefix, contributing a flat 1.0.
    pub last_as_prefix: bool,
}

impl Query {
    /// Construct a query from tokens, preserving repetitions and phrase position gaps.
    pub fn new(tokens: Vec<Token>, last_as_prefix: bool) -> Self {
        Self {
            tokens,
            last_as_prefix,
        }
    }

    pub(crate) fn exact_terms(&self) -> BTreeMap<&str, u32> {
        let end = self
            .tokens
            .len()
            .saturating_sub(usize::from(self.last_as_prefix));
        let mut terms = BTreeMap::new();
        for token in &self.tokens[..end] {
            *terms.entry(token.text.as_str()).or_default() += 1;
        }
        terms
    }

    pub(crate) fn prefix(&self) -> Option<&str> {
        self.last_as_prefix
            .then(|| self.tokens.last().map(|t| t.text.as_str()))
            .flatten()
    }
}

pub(crate) fn term_score(
    tf: u32,
    length: u32,
    qf: u32,
    df: u64,
    stats: &CorpusStats,
    p: &FtsParams,
) -> f32 {
    if tf == 0 || qf == 0 || df == 0 || stats.total_docs == 0 || stats.average_doc_length <= 0.0 {
        return 0.0;
    }
    let n = stats.total_docs as f64;
    let df = df.min(stats.total_docs) as f64;
    let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
    let k1 = p.k1 as f64;
    let k3 = p.k3 as f64;
    let norm = k1 * (1.0 - p.b as f64 + p.b as f64 * length as f64 / stats.average_doc_length);
    (idf * (tf as f64 * (k1 + 1.0) / (tf as f64 + norm))
        * (qf as f64 * (k3 + 1.0) / (qf as f64 + k3))) as f32
}

/// The common saturation factor is independent of the term's IDF and query frequency.
/// Cache its exact f64 values for ordinary passage lengths and term frequencies.
/// Unusual values use the reference arithmetic directly.
pub(crate) struct Saturation {
    key: (u32, u32, u64),
    values: Vec<f64>,
    /// Row-window maxima, independent of IDF and query frequency. They belong
    /// to this normalization table, so changed statistics cannot reuse them.
    pub(crate) maxima: RwLock<BoundCache>,
}

/// A multiplicative hasher for maps keyed by one object offset or term hash. These keys are
/// never attacker-chosen hash-flooding inputs, and `SipHash` showed up in warm-query profiles.
#[derive(Default, Clone, Copy)]
pub(crate) struct OffsetHasher(u64);
impl std::hash::Hasher for OffsetHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_u64(&mut self, value: u64) {
        // The high bits carry the entropy hashbrown uses for its control bytes.
        self.0 = (self.0 ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 ^= self.0 >> 29;
    }
}
pub(crate) type OffsetMap<V> =
    std::collections::HashMap<u64, V, std::hash::BuildHasherDefault<OffsetHasher>>;

/// The exact `(window, maximum)` pairs of one decoded posting frame.
pub(crate) type FrameMaxima = Arc<[(usize, f64)]>;

/// One cached entry and the admission epoch of its last use.
struct Stamped<V> {
    value: V,
    used: AtomicU64,
}

type BoostTermKey = (Arc<str>, u64);

#[derive(Default)]
pub(crate) struct BoundCache {
    frames: OffsetMap<Stamped<FrameMaxima>>,
    // Term maxima use -1 for windows without any posting. This keeps
    // prefix presence separate from a zero normalization value.
    terms: OffsetMap<TermBounds>,
    compact: OffsetMap<Stamped<CompactMaxima>>,
    boost_terms: std::collections::HashMap<BoostTermKey, Stamped<Arc<[f32]>>>,
    frame_bytes: usize,
    term_bytes: usize,
    compact_bytes: usize,
    boost_bytes: usize,
    /// Frames admitted so far. A term summary built from fewer is stale: a new frame can only
    /// tighten it. Evicting a frame never invalidates a summary, which stays a valid bound.
    generation: u64,
    /// The clock for recency: an entry's stamp is the clock when it was last admitted or read. It
    /// advances once per `EVICT_HEADROOM` bytes admitted, the amount an eviction pass frees, so
    /// an entry in steady use is written once per that much churn and not on every read: a
    /// write per read would bounce the entry's cache line between the cores of a busy server.
    clock: AtomicU64,
    /// Bytes admitted since the clock last advanced.
    admitted: usize,
}
struct TermBounds {
    known_frames: u64,
    maxima: Arc<[f64]>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum BoundKey {
    Compact(u64),
    Frame(u64),
    BoostTerm(Arc<str>, u64),
}

/// Byte ceilings for a fully decoded term. A dense zero marks an empty window. A sparse entry
/// contains a little-endian u16 window ordinal followed by the nonzero ceiling in that window.
#[derive(Clone)]
pub(crate) enum CompactMaxima {
    Dense(Arc<[u8]>),
    Sparse(Arc<[u8]>),
}

impl CompactMaxima {
    const ENTRY_BYTES: usize = size_of::<u16>() + size_of::<u8>();

    fn new(windows: usize, occupied: &[(usize, u8)], available: usize) -> Option<Self> {
        let sparse = occupied.len() * Self::ENTRY_BYTES;
        if windows <= usize::from(u16::MAX) + 1 && sparse < windows {
            if sparse > available {
                return None;
            }
            let mut bytes = Vec::with_capacity(occupied.len() * Self::ENTRY_BYTES);
            for &(window, maximum) in occupied {
                bytes.extend_from_slice(&(window as u16).to_le_bytes());
                bytes.push(maximum);
            }
            Some(Self::Sparse(bytes.into()))
        } else {
            if windows > available {
                return None;
            }
            let mut bytes = vec![0; windows];
            for &(window, maximum) in occupied {
                bytes[window] = maximum;
            }
            Some(Self::Dense(bytes.into()))
        }
    }

    pub(crate) fn add_bounds(&self, totals: &mut [f64], unit_bound: f64) {
        match self {
            Self::Dense(bytes) => {
                for (total, &byte) in totals.iter_mut().zip(bytes.iter()) {
                    *total += f64::from(byte) * unit_bound;
                }
            }
            Self::Sparse(bytes) => {
                for (window, maximum) in Self::sparse_entries(bytes) {
                    totals[window] += f64::from(maximum) * unit_bound;
                }
            }
        }
    }

    /// Visit the live windows containing this term in ascending order.
    pub(crate) fn visit_live(&self, live: &[u64], mut visit: impl FnMut(usize)) {
        match self {
            Self::Dense(bytes) => {
                for (lane, &word) in live.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let window = lane * u64::BITS as usize + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if bytes[window] != 0 {
                            visit(window);
                        }
                    }
                }
            }
            Self::Sparse(bytes) => {
                for (window, _) in Self::sparse_entries(bytes) {
                    if live[window / 64] >> (window % 64) & 1 != 0 {
                        visit(window);
                    }
                }
            }
        }
    }

    fn sparse_entries(bytes: &[u8]) -> impl Iterator<Item = (usize, u8)> + '_ {
        bytes
            .as_chunks::<{ Self::ENTRY_BYTES }>()
            .0
            .iter()
            .map(|&[lo, hi, byte]| (usize::from(u16::from_le_bytes([lo, hi])), byte))
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Dense(bytes) | Self::Sparse(bytes) => bytes.len(),
        }
    }
}

// The smallest map has four slots, and larger maps double at a 7/8 load factor.
// Four key/value/control slots per entry cover spare capacity in either case.
// Also charge one padding control group, two Arc reference counts, and Arc alignment.
const fn bound_entry_bytes<V>() -> usize {
    keyed_bound_entry_bytes::<u64, V>()
}

const fn keyed_bound_entry_bytes<K, V>() -> usize {
    4 * (size_of::<(K, V)>() + 1) + 16 + 2 * size_of::<usize>() + align_of::<usize>() - 1
}

fn attribute_bytes(attribute: &str) -> usize {
    2 * size_of::<usize>() + align_of::<usize>() - 1 + attribute.len()
}

impl BoundCache {
    fn bytes(&self) -> usize {
        self.frame_bytes + self.term_bytes + self.compact_bytes + self.boost_bytes
    }

    fn frame_charge(windows: &[(usize, f64)]) -> usize {
        // The Arc holds exactly the populated slice.
        std::mem::size_of_val(windows) + bound_entry_bytes::<Stamped<FrameMaxima>>()
    }

    fn compact_charge(maxima: &CompactMaxima) -> usize {
        maxima.bytes() + bound_entry_bytes::<Stamped<CompactMaxima>>()
    }

    fn boost_term_charge(attribute: &str, maxima: &[f32]) -> usize {
        keyed_bound_entry_bytes::<BoostTermKey, Stamped<Arc<[f32]>>>()
            // Charge the key even when its layout has been evicted.
            + attribute_bytes(attribute)
            + size_of_val(maxima)
    }

    pub(crate) fn boost_term(&self, key: &BoostTermKey) -> Option<Arc<[f32]>> {
        let entry = self.boost_terms.get(key)?;
        self.touch(entry);
        Some(entry.value.clone())
    }

    pub(crate) fn admit_boost_term(&mut self, key: BoostTermKey, maxima: Arc<[f32]>) -> bool {
        let charge = Self::boost_term_charge(&key.0, &maxima);
        if self.boost_terms.contains_key(&key) || !self.make_room(charge) {
            return false;
        }
        self.admitted(charge);
        self.boost_bytes += charge;
        self.boost_terms.insert(key, self.stamp(maxima));
        true
    }

    /// Count an admission, advancing the clock after every `EVICT_HEADROOM` bytes.
    fn admitted(&mut self, charge: usize) {
        self.admitted += charge;
        if self.admitted >= Saturation::EVICT_HEADROOM {
            self.admitted = 0;
            self.clock.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn stamp<V>(&self, value: V) -> Stamped<V> {
        Stamped {
            value,
            used: AtomicU64::new(self.clock.load(Ordering::Relaxed)),
        }
    }

    fn touch<V>(&self, entry: &Stamped<V>) {
        let now = self.clock.load(Ordering::Relaxed);
        if entry.used.load(Ordering::Relaxed) != now {
            entry.used.store(now, Ordering::Relaxed);
        }
    }

    /// The exact window maxima of the frame at `offset`, counted as a use.
    pub(crate) fn frame(&self, offset: u64) -> Option<FrameMaxima> {
        let entry = self.frames.get(&offset)?;
        self.touch(entry);
        Some(entry.value.clone())
    }

    pub(crate) fn has_frame(&self, offset: u64) -> bool {
        self.frames.contains_key(&offset)
    }

    /// Frames admitted so far: the version a term summary is checked against.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    fn compact(&self, offset: u64) -> Option<CompactMaxima> {
        let entry = self.compact.get(&offset)?;
        self.touch(entry);
        Some(entry.value.clone())
    }

    /// Admit one frame, evicting older entries if the budget requires. Returns whether it fit.
    pub(crate) fn admit_frame(&mut self, offset: u64, windows: FrameMaxima) -> bool {
        if self.frames.contains_key(&offset) {
            return false;
        }
        let charge = Self::frame_charge(&windows);
        if !self.make_room(charge) {
            return false;
        }
        self.admitted(charge);
        self.frame_bytes += charge;
        self.generation += 1;
        let entry = self.stamp(windows);
        self.frames.insert(offset, entry);
        true
    }

    /// Admit one compact entry under the same budget and policy as frames.
    fn admit_compact(&mut self, offset: u64, maxima: CompactMaxima) -> bool {
        let charge = Self::compact_charge(&maxima);
        if !self.make_room(charge) {
            return false;
        }
        self.admitted(charge);
        self.compact_bytes += charge;
        let entry = self.stamp(maxima);
        self.compact.insert(offset, entry);
        true
    }

    /// Free enough space for `charge` bytes under the shared budget. Every cached byte counts
    /// against `MAX_BOUND_BYTES`. The derived term summaries go first, since they can be rebuilt
    /// from the frames. Frames, compact entries, and boosts are then evicted in order of
    /// last use. Eviction frees down to
    /// `EVICT_HEADROOM` below the budget, so the scan over every entry is paid once per that many
    /// admitted bytes rather than once per admission.
    fn make_room(&mut self, charge: usize) -> bool {
        if charge > Saturation::MAX_BOUND_BYTES {
            return false;
        }
        if self.bytes() + charge <= Saturation::MAX_BOUND_BYTES {
            return true;
        }
        self.terms = OffsetMap::default();
        self.term_bytes = 0;
        if self.bytes() + charge <= Saturation::MAX_BOUND_BYTES {
            return true;
        }
        let target = (Saturation::MAX_BOUND_BYTES - Saturation::EVICT_HEADROOM).max(charge);
        let mut by_use: Vec<_> = self
            .frames
            .iter()
            .map(|(&offset, e)| {
                (
                    e.used.load(Ordering::Relaxed),
                    offset,
                    BoundKey::Frame(offset),
                    Self::frame_charge(&e.value),
                )
            })
            .chain(self.compact.iter().map(|(&offset, e)| {
                (
                    e.used.load(Ordering::Relaxed),
                    offset,
                    BoundKey::Compact(offset),
                    Self::compact_charge(&e.value),
                )
            }))
            .chain(self.boost_terms.iter().map(|((attribute, offset), e)| {
                (
                    e.used.load(Ordering::Relaxed),
                    *offset,
                    BoundKey::BoostTerm(attribute.clone(), *offset),
                    Self::boost_term_charge(attribute, &e.value),
                )
            }))
            .collect();
        by_use.sort_unstable();
        for (_, _, key, bytes) in by_use {
            if self.bytes() + charge <= target {
                break;
            }
            match key {
                BoundKey::Frame(offset) => {
                    self.frames.remove(&offset);
                    self.frame_bytes -= bytes;
                }
                BoundKey::Compact(offset) => {
                    self.compact.remove(&offset);
                    self.compact_bytes -= bytes;
                }
                BoundKey::BoostTerm(attribute, offset) => {
                    self.boost_terms.remove(&(attribute, offset));
                    self.boost_bytes -= bytes;
                }
            }
        }
        true
    }

    pub(crate) fn term(&self, offset: u64) -> Option<Arc<[f64]>> {
        self.terms
            .get(&offset)
            .filter(|term| term.known_frames == self.generation)
            .map(|term| term.maxima.clone())
    }

    pub(crate) fn remember_term(&mut self, offset: u64, windows: Arc<[f64]>, known_frames: u64) {
        if self
            .terms
            .get(&offset)
            .is_some_and(|term| term.known_frames > known_frames)
        {
            return;
        }
        let entry = bound_entry_bytes::<TermBounds>();
        let charge = std::mem::size_of_val(windows.as_ref()) + entry;
        let old_charge = self.terms.get(&offset).map_or(0, |term| {
            std::mem::size_of_val(term.maxima.as_ref()) + entry
        });
        // Summaries only borrow space no frame or compact entry holds.
        if self.bytes() - old_charge + charge <= Saturation::MAX_BOUND_BYTES {
            self.term_bytes = self.term_bytes - old_charge + charge;
            self.terms.insert(
                offset,
                TermBounds {
                    known_frames,
                    maxima: windows,
                },
            );
        }
    }
}
impl Saturation {
    const LENGTHS: usize = 1025;
    const FREQUENCIES: usize = 17;
    /// One budget for everything a reader caches about window maxima: exact frame maxima,
    /// compact maxima, boost bounds, and the derived term summaries. It is the 8 MiB the frames
    /// always had.
    /// There is no fixed split between the kinds: a split can only be a guess at the workload
    /// (a halved frame pool queued more windows at `k=50`, and a full compact pool refused every
    /// later term for the reader's lifetime). Instead every byte of every entry is charged to
    /// this one limit, and when it is reached the entries least recently used go first,
    /// whichever kind they are (see `BoundCache::make_room`). Derived summaries borrow the
    /// remaining space and are dropped first.
    pub(crate) const MAX_BOUND_BYTES: usize = 8 << 20;
    /// Bytes an eviction pass frees beyond the entry being admitted: one sixteenth of the
    /// budget (512 KiB). The pass scans every entry, and this keeps that cost to one scan per
    /// 512 KiB admitted, which is about 6 of the largest compact entries (78 KB at 10M rows)
    /// and far more of the small ones.
    const EVICT_HEADROOM: usize = Self::MAX_BOUND_BYTES / 16;
    /// The normalization table, which every reader that has searched holds. The window maxima
    /// (up to `MAX_BOUND_BYTES`) are charged as they grow (`bound_bytes`), not up front: a flat
    /// worst case of 16 MB per reader made a namespace of a few dozen segments overflow the
    /// decoded cache, which then evicted and rebuilt its readers on every query.
    pub(crate) const TABLE_BYTES: usize = Self::LENGTHS * Self::FREQUENCIES * 8 + 64;
    /// Bytes the window maxima hold now, with their map entries.
    pub(crate) fn bound_bytes(&self) -> usize {
        self.maxima.read().unwrap().bytes()
    }
    /// Compact entries cached now.
    pub(crate) fn compact_entries(&self) -> usize {
        self.maxima.read().unwrap().compact.len()
    }
    pub(crate) fn compact_bound_bytes(&self) -> usize {
        self.maxima.read().unwrap().compact_bytes
    }
    pub(crate) fn new(stats: &CorpusStats, p: &FtsParams) -> Self {
        let k1 = p.k1 as f64;
        let b = p.b as f64;
        let mut values = Vec::with_capacity(Self::LENGTHS * Self::FREQUENCIES);
        for length in 0..Self::LENGTHS {
            let norm = k1 * (1.0 - b + b * length as f64 / stats.average_doc_length);
            for tf in 0..Self::FREQUENCIES {
                values.push(tf as f64 * (k1 + 1.0) / (tf as f64 + norm));
            }
        }
        Self {
            key: (
                p.k1.to_bits(),
                p.b.to_bits(),
                stats.average_doc_length.to_bits(),
            ),
            values,
            maxima: Default::default(),
        }
    }
    pub(crate) fn matches(&self, stats: &CorpusStats, p: &FtsParams) -> bool {
        self.key
            == (
                p.k1.to_bits(),
                p.b.to_bits(),
                stats.average_doc_length.to_bits(),
            )
    }
    fn get(&self, tf: u32, length: u32) -> Option<f64> {
        ((tf as usize) < Self::FREQUENCIES && (length as usize) < Self::LENGTHS)
            .then(|| self.values[length as usize * Self::FREQUENCIES + tf as usize])
    }
    pub(crate) fn factor(&self, tf: u32, length: u32) -> f64 {
        self.get(tf, length).unwrap_or_else(|| {
            let k1 = f32::from_bits(self.key.0) as f64;
            let b = f32::from_bits(self.key.1) as f64;
            let average = f64::from_bits(self.key.2);
            let norm = k1 * (1.0 - b + b * length as f64 / average);
            tf as f64 * (k1 + 1.0) / (tf as f64 + norm)
        })
    }
    pub(crate) fn compact_unit(&self) -> f64 {
        let ceiling = f64::from(f32::from_bits(self.key.0)) + 1.0;
        // The saturation numerator and division can each round up once.
        (ceiling.next_up().next_up() / f64::from(u8::MAX)).next_up()
    }

    pub(crate) fn compact_maxima(
        &self,
        offset: u64,
        postings: impl Iterator<Item = (u32, u32)>,
        lengths: &[u32],
        window_rows: usize,
        windows: usize,
    ) -> Option<(CompactMaxima, bool)> {
        if let Some(cached) = self.maxima.read().unwrap().compact(offset) {
            return Some((cached, false));
        }
        // An entry that cannot fit even in an empty cache is not worth building.
        let available =
            Self::MAX_BOUND_BYTES.checked_sub(bound_entry_bytes::<Stamped<CompactMaxima>>())?;
        if windows > usize::from(u16::MAX) + 1 && windows > available {
            return None;
        }
        let unit = self.compact_unit();
        let byte = |factor: f64| {
            let rounded = (factor / unit).ceil() as u8;
            // Correct a division rounded down across an integral boundary.
            rounded.saturating_add(u8::from(f64::from(rounded) * unit < factor))
        };
        let mut occupied = Vec::new();
        let mut current = 0;
        let mut maximum: f64 = 0.0;
        for (row, tf) in postings {
            let window = row as usize / window_rows;
            if window != current {
                if maximum > 0.0 {
                    occupied.push((current, byte(maximum)));
                }
                current = window;
                maximum = 0.0;
            }
            maximum = maximum.max(self.factor(tf, lengths[row as usize]));
        }
        if maximum > 0.0 {
            occupied.push((current, byte(maximum)));
        }
        let maxima = CompactMaxima::new(windows, &occupied, available)?;
        let mut cache = self.maxima.write().unwrap();
        if let Some(cached) = cache.compact(offset) {
            return Some((cached, false));
        }
        cache
            .admit_compact(offset, maxima.clone())
            .then_some((maxima, true))
    }

    pub(crate) fn remember(
        &self,
        offset: u64,
        postings: &[(u32, u32)],
        lengths: &[u32],
        window_rows: usize,
    ) {
        if self.maxima.read().unwrap().has_frame(offset) {
            return;
        }
        let mut windows: Vec<(usize, f64)> = Vec::new();
        for &(row, tf) in postings {
            let length = lengths[row as usize];
            let saturation = self.factor(tf, length).max(0.0);
            let window = row as usize / window_rows;
            if let Some((last, maximum)) = windows.last_mut()
                && *last == window
            {
                *maximum = maximum.max(saturation);
            } else {
                windows.push((window, saturation));
            }
        }
        // The temporary Vec's spare capacity drops when it becomes the exact-size Arc.
        self.maxima
            .write()
            .unwrap()
            .admit_frame(offset, windows.into());
    }
}

/// Query-invariant work for one term. Keep the reference scorer's operation order so
/// precomputation cannot move a rounded score across a top-k tie or pruning bound.
pub(crate) struct TermWeight {
    idf: f64,
    query: f64,
    k1: f64,
    b: f64,
    average: f64,
}

impl TermWeight {
    pub(crate) fn new(qf: u32, df: u64, stats: &CorpusStats, p: &FtsParams) -> Self {
        let n = stats.total_docs as f64;
        let df = df.min(stats.total_docs) as f64;
        let k3 = p.k3 as f64;
        Self {
            idf: if qf == 0 || df == 0.0 || n == 0.0 || stats.average_doc_length <= 0.0 {
                0.0
            } else {
                (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
            },
            query: qf as f64 * (k3 + 1.0) / (qf as f64 + k3),
            k1: p.k1 as f64,
            b: p.b as f64,
            average: stats.average_doc_length,
        }
    }

    #[inline]
    pub(crate) fn score_cached(&self, tf: u32, length: u32, table: &Saturation) -> f32 {
        if tf == 0 || self.idf == 0.0 {
            return 0.0;
        }
        match table.get(tf, length) {
            Some(saturation) => self.score_saturation(saturation),
            None => self.score(tf, length),
        }
    }

    /// An upper bound on the score of a row whose saturation factor is at most `saturation`: the
    /// score computed in `f64`, widened past its `f32` rounding.
    #[inline]
    pub(crate) fn bound(&self, saturation: f64) -> f64 {
        self.idf * saturation * self.query * (1.0 + 8.0 * f64::from(f32::EPSILON))
    }

    #[inline]
    pub(crate) fn score_saturation(&self, saturation: f64) -> f32 {
        (self.idf * saturation * self.query) as f32
    }

    pub(crate) fn score(&self, tf: u32, length: u32) -> f32 {
        if tf == 0 || self.idf == 0.0 {
            return 0.0;
        }
        let norm = self.k1 * (1.0 - self.b + self.b * length as f64 / self.average);
        (self.idf * (tf as f64 * (self.k1 + 1.0) / (tf as f64 + norm)) * self.query) as f32
    }
}

/// Score a tokenized document using externally supplied corpus statistics.
///
/// This uses Lucene's positive IDF, exact retained-token lengths, standard BM25
/// document saturation, and `(k3+1)*qtf/(k3+qtf)` query saturation. Prefix matches
/// contribute once per document regardless of the number of expanded terms.
/// It is the reference scorer for the engine's brute-force WAL tail.
pub fn score_document(
    document: &[Token],
    query: &Query,
    stats: &CorpusStats,
    params: &FtsParams,
) -> f32 {
    let mut frequencies = BTreeMap::new();
    for token in document {
        *frequencies.entry(token.text.as_str()).or_insert(0u32) += 1;
    }
    let mut score = 0.0;
    for (term, qf) in query.exact_terms() {
        score += term_score(
            *frequencies.get(term).unwrap_or(&0),
            document.len() as u32,
            qf,
            *stats.document_frequencies.get(term).unwrap_or(&0),
            stats,
            params,
        );
    }
    if let Some(prefix) = query.prefix()
        && frequencies.keys().any(|term| term.starts_with(prefix))
    {
        score += 1.0;
    }
    score
}

/// The 48-bit hash of a term, as the retained analysis of a document stores it.
///
/// Seeded once per process from the standard library's random state, so the hash of a term is
/// not predictable from outside (a crafted set of colliding terms could force the exact slow
/// path, never a wrong score, but there is no reason to make that easy). The hash is never
/// persisted. Two different terms can hash alike: the engine keeps a registry of the distinct
/// terms of the tail that tells it which hashes are shared (see `tail_text_stats`), and a hash
/// match is trusted only where that registry proves the hash belongs to one term.
pub fn term_hash(term: &str) -> u64 {
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let seed = *SEED.get_or_init(|| {
        use std::hash::BuildHasher;
        std::collections::hash_map::RandomState::new().hash_one(0x5eed_u64)
    });
    let bytes = term.as_bytes();
    let mut h = seed ^ (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        h = (h ^ word).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 32;
    }
    if !tail.is_empty() {
        let mut word = 0u64;
        for (i, b) in tail.iter().enumerate() {
            word |= u64::from(*b) << (8 * i);
        }
        h = (h ^ word).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        h ^= h >> 29;
    }
    h = (h ^ (h >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h = (h ^ (h >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    let h = h >> 16;
    #[cfg(feature = "force-collisions")]
    let h = h & collisions::mask();
    h
}

/// Tests only (the `force-collisions` feature is enabled by a dev-dependency, never by a
/// setting): shrink the hash of the calling thread to a few bits, so distinct terms collide.
#[cfg(feature = "force-collisions")]
pub mod collisions {
    use std::cell::Cell;
    thread_local! {
        static MASK: Cell<u64> = const { Cell::new(u64::MAX) };
    }
    pub(crate) fn mask() -> u64 {
        MASK.with(Cell::get)
    }
    /// Whether the calling thread has a mask set. The mask belongs to one thread: work that fans
    /// out to a pool hashes on threads that have none, so a test that forces collisions must
    /// keep every step under the fan-out thresholds (512 rows to analyze, 4,096 to count).
    pub fn active() -> bool {
        mask() != u64::MAX
    }
    /// Run `f` with term hashes on this thread masked by `mask`. Only this thread's hashes are
    /// masked (see [`active`]).
    pub fn with_mask<T>(mask: u64, f: impl FnOnce() -> T) -> T {
        let old = MASK.with(|m| m.replace(mask));
        struct Restore(u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                MASK.with(|m| m.set(self.0));
            }
        }
        let _restore = Restore(old);
        f()
    }
}

/// Counts too large for an entry, by hash (boxed again so the common empty case costs one word).
type Spill = Box<[(u64, u32)]>;

/// The count field of an entry holds at most this; a term that occurs more often keeps its true
/// count in the spill table, and the entry holds this marker (so nothing saturates).
const SPILLED: u64 = 0xFFFF;

/// Position-free term counts for an immutable document. Reuse these across
/// queries when only BM25 scores and corpus deltas are needed.
///
/// One word per distinct term, in hash order: the term's 48-bit [`term_hash`] above a 16-bit
/// count. A document of 60 distinct terms is 480 bytes, with no term text to chase and nothing
/// to compare but integers. A count that does not fit in 16 bits is [`SPILLED`] and kept in full
/// in a side table (empty for every ordinary document), so counts are exact at any length.
/// The retained token count is exact too.
///
/// Distinct terms may share a hash. Two such terms in one document share an entry, with their
/// counts added, so the entry alone cannot tell them apart. A reader may therefore trust an
/// entry only where it knows that no other term of the tail has that hash; otherwise it confirms
/// a match against the document's tokens (see [`TermMode`]).
#[derive(Clone, Debug, Default)]
pub struct DocumentTerms {
    length: u32,
    entries: Box<[u64]>,
    /// `(hash, count)` of each term whose count reached [`SPILLED`], in hash order.
    spill: Option<Box<Spill>>,
}
impl DocumentTerms {
    /// Analyze already-tokenized input once, retaining exact term frequencies.
    pub fn new(tokens: &[Token]) -> Self {
        let mut hashes: Vec<u64> = tokens.iter().map(|t| term_hash(&t.text)).collect();
        hashes.sort_unstable();
        let mut entries: Vec<u64> = Vec::new();
        let mut spill: Vec<(u64, u32)> = Vec::new();
        let mut i = 0;
        while i < hashes.len() {
            let hash = hashes[i];
            let run = hashes[i..].iter().take_while(|&&h| h == hash).count();
            if run as u64 >= SPILLED {
                entries.push(hash << 16 | SPILLED);
                spill.push((hash, run as u32));
            } else {
                entries.push(hash << 16 | run as u64);
            }
            i += run;
        }
        Self {
            length: tokens.len() as u32,
            entries: entries.into_boxed_slice(),
            spill: (!spill.is_empty()).then(|| Box::new(spill.into_boxed_slice())),
        }
    }
    /// Each distinct hash with its occurrence count, in hash order.
    pub fn hashed_terms(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.entries.iter().map(|&e| (e >> 16, self.count(e)))
    }
    fn count(&self, entry: u64) -> u32 {
        let count = entry & SPILLED;
        if count < SPILLED {
            return count as u32;
        }
        let spill = self.spill.as_ref().expect("a spilled entry has a spill");
        let at = spill
            .binary_search_by_key(&(entry >> 16), |&(h, _)| h)
            .expect("a spilled entry is in the spill table");
        spill[at].1
    }
    /// Retained token count, before the corpus's minimum-one normalization.
    pub fn len(&self) -> u32 {
        self.length
    }
    /// Whether the document has no retained tokens.
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    /// Number of occurrences of the terms that have this [`term_hash`]. This is the count of
    /// one term only where no other term in the tail shares the hash.
    pub fn frequency_of_hash(&self, hash: u64) -> u32 {
        let key = hash << 16;
        let at = self.entries.partition_point(|&e| e < key);
        match self.entries.get(at) {
            Some(&entry) if entry >> 16 == hash => self.count(entry),
            _ => 0,
        }
    }
    /// [`Self::frequency_of_hash`] of `term`'s hash (see there for when this is exact).
    pub fn frequency(&self, term: &str) -> u32 {
        self.frequency_of_hash(term_hash(term))
    }
    /// Whether any hash of the sorted, distinct `hashes` has an entry.
    fn has_any(&self, hashes: &[u64]) -> bool {
        if hashes.len() <= self.entries.len() {
            hashes.iter().any(|&h| self.frequency_of_hash(h) > 0)
        } else {
            self.entries
                .iter()
                .any(|&e| hashes.binary_search(&(e >> 16)).is_ok())
        }
    }
    /// Allocation charge: the struct, the entry table, and the spill table, each with the
    /// allocator's size-class rounding (jemalloc's classes are at most 25 percent apart) and then
    /// rounded up to a multiple of 16 bytes.
    pub fn resident_bytes(&self) -> u64 {
        let round = |n: usize| (n + n / 4).div_ceil(16) * 16;
        let spill = self.spill.as_ref().map_or(0, |s| {
            size_of::<Box<[(u64, u32)]>>() + round(s.len() * size_of::<(u64, u32)>())
        });
        (size_of::<Self>() + round(self.entries.len() * 8) + spill) as u64
    }
}

/// How far a hash match of one query term can be trusted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermMode {
    /// No document of the tail has this term (it has no entry in the tail's term registry, or
    /// the entry is another term's): its count is zero everywhere.
    Absent,
    /// The registry proves that no other term of the tail has this term's hash, so an entry with
    /// the hash is this term, with its exact count.
    Hash,
    /// A hash match is only a candidate, and is confirmed against the document's tokens. A
    /// document without an entry cannot contain the term (equal terms have equal hashes), so
    /// this still costs nothing for most rows. The default when nothing is known.
    Verify,
}

/// How a query's prefix is matched against a document.
#[derive(Clone, Debug)]
pub enum PrefixMode {
    /// The prefix matches no term of the tail.
    Absent,
    /// The sorted hashes of every distinct term of the tail that starts with the prefix, none of
    /// them shared with a term that does not: a document has a matching term exactly when it has
    /// an entry with one of these hashes.
    Hashes(std::sync::Arc<[u64]>),
    /// Check the document's tokens. The default when nothing is known.
    Verify,
}

/// Query weights prepared once for scoring many immutable document summaries.
/// Contributions accumulate in the reference scorer's lexical f32 order.
pub struct PreparedQuery<'a> {
    terms: Vec<(&'a str, TermWeight, u64, TermMode)>,
    prefix: Option<(&'a str, PrefixMode)>,
}
impl<'a> PreparedQuery<'a> {
    /// Prepare exact weights for this query, corpus snapshot, and configuration. Every match is
    /// confirmed against the document's tokens until [`Self::bind`] says what can be trusted.
    pub fn new(query: &'a Query, stats: &CorpusStats, params: &FtsParams) -> Self {
        Self {
            terms: query
                .exact_terms()
                .into_iter()
                .map(|(term, qf)| {
                    (
                        term,
                        TermWeight::new(
                            qf,
                            *stats.document_frequencies.get(term).unwrap_or(&0),
                            stats,
                            params,
                        ),
                        term_hash(term),
                        TermMode::Verify,
                    )
                })
                .collect(),
            prefix: query.prefix().map(|prefix| (prefix, PrefixMode::Verify)),
        }
    }
    /// Say how far each exact term's hash match (given the term and its hash) and the prefix can
    /// be trusted, from the registry of the tail being scored.
    pub fn bind(
        &mut self,
        mut term: impl FnMut(&str, u64) -> TermMode,
        prefix: impl FnOnce(&str) -> PrefixMode,
    ) {
        for (text, _, hash, mode) in &mut self.terms {
            *mode = term(text, *hash);
        }
        if let Some((text, mode)) = &mut self.prefix {
            *mode = prefix(text);
        }
    }
    /// Score cached counts with bit-identical arithmetic to [`score_document`]. `tokens` returns
    /// the document's tokens for this field; it is called at most once, and only when a hash
    /// match or the prefix has to be confirmed against them.
    pub fn score(&self, document: &DocumentTerms, tokens: impl Fn() -> Vec<Token>) -> f32 {
        let confirmed = std::cell::OnceCell::new();
        let tokens = || -> &[Token] { confirmed.get_or_init(&tokens) };
        let mut score = 0.0;
        for (term, weight, hash, mode) in &self.terms {
            let tf = match mode {
                TermMode::Absent => continue,
                TermMode::Hash => document.frequency_of_hash(*hash),
                TermMode::Verify => {
                    if document.frequency_of_hash(*hash) == 0 {
                        0
                    } else {
                        tokens().iter().filter(|t| t.text == *term).count() as u32
                    }
                }
            };
            score += weight.score(tf, document.length);
        }
        if let Some((prefix, mode)) = &self.prefix {
            let has = match mode {
                PrefixMode::Absent => false,
                PrefixMode::Hashes(hashes) => document.has_any(hashes),
                PrefixMode::Verify => tokens().iter().any(|t| t.text.starts_with(prefix)),
            };
            if has {
                score += 1.0;
            }
        }
        score
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn document_terms_match_a_tree_of_counts() {
        let words = [
            "fox", "Fox", "a", "", "été", "zebra", "fo", "foxes", "0", "a b",
        ];
        for seed in 0..200u32 {
            let tokens: Vec<Token> = (0..(seed % 40))
                .map(|i| Token {
                    text: words[((seed * 7 + i * i * 3 + i) % words.len() as u32) as usize]
                        .to_string(),
                    position: i,
                    element: 0,
                })
                .collect();
            let mut expected: BTreeMap<&str, u32> = BTreeMap::new();
            for token in &tokens {
                *expected.entry(token.text.as_str()).or_default() += 1;
            }
            let terms = DocumentTerms::new(&tokens);
            assert_eq!(terms.len() as usize, tokens.len());
            assert_eq!(terms.is_empty(), tokens.is_empty());
            for word in words.iter().chain(&["zzz", "f", "foxe", "é"]) {
                assert_eq!(
                    terms.frequency(word),
                    expected.get(word).copied().unwrap_or(0),
                    "{word:?}"
                );
            }
            let tree_bytes = expected.len() * 130;
            if expected.len() > 8 {
                assert!(terms.resident_bytes() < tree_bytes as u64);
            }
            assert_eq!(terms.hashed_terms().count(), expected.len());
        }
        assert_eq!(DocumentTerms::default().frequency("x"), 0);
    }
    fn token(text: &str, position: u32) -> Token {
        Token {
            text: text.to_string(),
            position,
            element: 0,
        }
    }
    /// A count past 16 bits is kept in full: no saturation, and the neighbours stay exact.
    #[test]
    fn counts_beyond_sixteen_bits_are_exact() {
        for n in [65_534u32, 65_535, 65_536, 70_000, 200_001] {
            let mut tokens: Vec<Token> = (0..n).map(|i| token("hot", i)).collect();
            tokens.extend((0..3).map(|i| token("cold", n + i)));
            tokens.push(token("zz", n + 3));
            let terms = DocumentTerms::new(&tokens);
            assert_eq!(terms.frequency("hot"), n, "{n}");
            assert_eq!(terms.frequency("cold"), 3);
            assert_eq!(terms.frequency("zz"), 1);
            assert_eq!(terms.len(), n + 4);
            let total: u64 = terms.hashed_terms().map(|(_, c)| u64::from(c)).sum();
            assert_eq!(total, u64::from(n) + 4);
        }
    }
    #[test]
    fn the_term_hash_has_forty_eight_bits() {
        for word in [
            "",
            "a",
            "été",
            "東京",
            "abcdefgh",
            "abcdefghi",
            "x".repeat(100).as_str(),
        ] {
            assert!(term_hash(word) < 1 << 48);
            assert_eq!(term_hash(word), term_hash(word));
        }
        assert_ne!(term_hash("ab"), term_hash("ba"));
    }
    /// Forced collisions: terms that share a hash are told apart by the tokens, never by the
    /// entry (the engine's registry tests cover the trusted mode).
    #[cfg(feature = "force-collisions")]
    #[test]
    fn colliding_terms_are_scored_exactly_by_verifying() {
        let words = [
            "alpha", "beta", "gamma", "delta", "été", "東京", "zeta", "eta",
        ];
        collisions::with_mask(0b11, || {
            let params = FtsParams::default();
            let docs: Vec<Vec<Token>> = (0..60u32)
                .map(|d| {
                    (0..d % 13)
                        .map(|i| token(words[((d * 5 + i * 3 + i * i) % 8) as usize], i))
                        .collect()
                })
                .collect();
            let stats = CorpusStats::from_documents(&docs);
            for raw in ["alpha", "beta gamma", "été zeta eta", "delta missing"] {
                for prefix in [false, true] {
                    let query = Query::new(
                        raw.split(' ')
                            .enumerate()
                            .map(|(i, w)| token(w, i as u32))
                            .collect(),
                        prefix,
                    );
                    let scorer = PreparedQuery::new(&query, &stats, &params);
                    for tokens in &docs {
                        let terms = DocumentTerms::new(tokens);
                        assert_eq!(
                            scorer.score(&terms, || tokens.clone()).to_bits(),
                            score_document(tokens, &query, &stats, &params).to_bits(),
                            "{raw} {prefix}"
                        );
                    }
                }
            }
        });
    }
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn compact_maxima_bound_every_exact_window_maximum(
            k1 in prop_oneof![0.001f32..32.0, Just(f32::MIN_POSITIVE), Just(f32::MAX)],
            b in prop_oneof![0.0f32..1.0, Just(0.0), Just(1.0)],
            // An average below one is not a real corpus, but the bound must hold for it too.
            average in prop_oneof![0.01f64..1.0, 1.0f64..1_000_000.0],
            // Length zero normalizes like an empty field.
            lengths in prop::collection::vec(prop_oneof![Just(0u32), 1u32..250_000], 1..1_025),
            frequencies in prop::collection::vec(0u32..50, 1..257),
            df in 1u64..1_000,
            qf in 1u32..6,
        ) {
            const WINDOW_ROWS: usize = 128;
            let params = FtsParams { k1, b, ..Default::default() };
            let stats = CorpusStats {
                total_docs: 1_000,
                average_doc_length: average,
                ..Default::default()
            };
            let table = Saturation::new(&stats, &params);
            let postings: Vec<_> = frequencies.iter().cycle().zip(&lengths).enumerate()
                .filter(|&(_, (&tf, _))| tf > 0)
                .map(|(row, (&tf, _))| (row as u32, tf))
                .collect();
            let windows = lengths.len().div_ceil(WINDOW_ROWS);
            // The same posting list fits either representation when trailing windows are empty.
            for (offset, windows) in [(1, windows), (2, windows * 4)] {
                let (maxima, admitted) = table.compact_maxima(
                    offset, postings.iter().copied(), &lengths, WINDOW_ROWS, windows,
                ).unwrap();
                prop_assert!(admitted);
                let mut exact = vec![0.0f64; windows];
                for &(row, tf) in &postings {
                    let row = row as usize;
                    let window = row / WINDOW_ROWS;
                    exact[window] = exact[window].max(table.factor(tf, lengths[row]));
                }
                let mut compact = vec![0.0; windows];
                maxima.add_bounds(&mut compact, table.compact_unit());
                let mask = (0..windows).step_by(2).fold(0u64, |mask, w| mask | 1 << w);
                let mut visited = Vec::new();
                maxima.visit_live(&[mask], |window| visited.push(window));
                let expected: Vec<_> = exact.iter().enumerate()
                    .filter_map(|(window, &score)| (window % 2 == 0 && score > 0.0).then_some(window))
                    .collect();
                prop_assert_eq!(visited, expected);
                for (bound, exact) in compact.into_iter().zip(exact) {
                    prop_assert!(bound >= exact, "{bound} < {exact}");
                    prop_assert_eq!(bound == 0.0, exact == 0.0);
                }
                // The weighted bound the prefilter adds covers every row's full score,
                // with IDF and query weight, as the scorer rounds it. A k1 near f32::MAX
                // overflows the score's f32 itself, so it is left to the saturation check.
                if k1 < 1.0e6 {
                    let weight = TermWeight::new(qf, df, &stats, &params);
                    let mut weighted = vec![0.0; windows];
                    maxima.add_bounds(&mut weighted, weight.bound(table.compact_unit()));
                    for &(row, tf) in &postings {
                        let row = row as usize;
                        let score = f64::from(weight.score_cached(tf, lengths[row], &table));
                        prop_assert!(
                            weighted[row / WINDOW_ROWS] >= score,
                            "row {row}: {} < {score}", weighted[row / WINDOW_ROWS]
                        );
                    }
                }
            }
        }
    }

    fn flat_table() -> Saturation {
        Saturation::new(
            &CorpusStats {
                average_doc_length: 1.0,
                ..Default::default()
            },
            &FtsParams::default(),
        )
    }

    /// Recompute every charge from the maps, so a drifted counter fails.
    fn audit(cache: &BoundCache) {
        let frames: usize = cache
            .frames
            .values()
            .map(|e| BoundCache::frame_charge(&e.value))
            .sum();
        let compact: usize = cache
            .compact
            .values()
            .map(|e| BoundCache::compact_charge(&e.value))
            .sum();
        let terms: usize = cache
            .terms
            .values()
            .map(|t| size_of_val(t.maxima.as_ref()) + bound_entry_bytes::<TermBounds>())
            .sum();
        let boosts: usize = cache
            .boost_terms
            .iter()
            .map(|((attribute, _), e)| BoundCache::boost_term_charge(attribute, &e.value))
            .sum();
        assert_eq!(cache.frame_bytes, frames);
        assert_eq!(cache.compact_bytes, compact);
        assert_eq!(cache.term_bytes, terms);
        assert_eq!(cache.boost_bytes, boosts);
        assert!(cache.bytes() <= Saturation::MAX_BOUND_BYTES);
    }

    #[test]
    fn boost_windows_share_the_bound_cache_budget() {
        let mut cache = BoundCache::default();
        let name: Arc<str> = Arc::from("popularity");
        assert!(cache.admit_boost_term((name.clone(), 0), Arc::from([1.0])));
        let large = "recency";
        let overhead = BoundCache::boost_term_charge(large, &[]);
        let windows = (Saturation::MAX_BOUND_BYTES - overhead) / size_of::<f32>();
        let key = (Arc::from(large), 1);
        assert!(cache.admit_boost_term(key.clone(), vec![0.0; windows].into()));
        assert!(cache.boost_term(&(name, 0)).is_none());
        assert_eq!(cache.boost_term(&key).unwrap().len(), windows);
        audit(&cache);
    }

    #[test]
    fn one_budget_evicts_frames_and_compact_entries_by_last_use() {
        const WINDOW_ROWS: usize = 128;
        const WINDOWS: usize = 1024;
        let lengths = vec![1; WINDOWS * WINDOW_ROWS];
        let postings = (0..WINDOWS)
            .step_by(2)
            .map(|w| ((w * WINDOW_ROWS) as u32, 1));
        let table = flat_table();
        // Older frames and compact entries first, then enough compact entries to overflow.
        table.remember(1_000, &[(0, 1)], &lengths, WINDOW_ROWS);
        table.remember(1_001, &[(0, 1)], &lengths, WINDOW_ROWS);
        let charge = WINDOWS + bound_entry_bytes::<Stamped<CompactMaxima>>();
        let fits = Saturation::MAX_BOUND_BYTES / charge;
        // Twice what fits, so the cache evicts several times over.
        for offset in 0..2 * fits as u64 {
            let (maxima, admitted) = table
                .compact_maxima(offset, postings.clone(), &lengths, WINDOW_ROWS, WINDOWS)
                .unwrap();
            assert!(admitted);
            assert!(matches!(maxima, CompactMaxima::Dense(_)));
            // Keep the first compact entry and the second frame in use.
            let cache = table.maxima.read().unwrap();
            assert!(cache.frame(1_001).is_some());
            assert!(cache.compact(0).is_some());
            drop(cache);
            audit(&table.maxima.read().unwrap());
        }
        {
            let cache = table.maxima.read().unwrap();
            assert!(!cache.has_frame(1_000), "the idle frame was evicted first");
            assert!(cache.has_frame(1_001), "the frame in use stayed");
            assert!(cache.compact(0).is_some(), "the entry in use stayed");
            assert!(cache.compact(1).is_none(), "an idle entry was evicted");
            // New arrivals are never refused for want of room, but the total never exceeds it.
            assert!(cache.bytes() <= Saturation::MAX_BOUND_BYTES);
        }
        // Terms that arrive after the cache fills are admitted too, and an entry already
        // present is found, not admitted twice.
        let late = 3 * fits as u64;
        let (_, admitted) = table
            .compact_maxima(late, postings.clone(), &lengths, WINDOW_ROWS, WINDOWS)
            .unwrap();
        assert!(admitted);
        let (_, admitted) = table
            .compact_maxima(late, postings, &lengths, WINDOW_ROWS, WINDOWS)
            .unwrap();
        assert!(!admitted);
        audit(&table.maxima.read().unwrap());
    }

    #[test]
    fn an_entry_larger_than_the_whole_budget_is_refused_and_evicts_nothing() {
        let table = flat_table();
        table.remember(1, &[(0, 1)], &[1], 128);
        let windows = Saturation::MAX_BOUND_BYTES + 1;
        assert!(
            table
                .compact_maxima(2, [(0, 1)].into_iter(), &[1], 128, windows)
                .is_none()
        );
        let cache = table.maxima.read().unwrap();
        assert!(cache.has_frame(1));
        audit(&cache);
    }

    #[test]
    fn concurrent_admission_while_summaries_are_dropped_keeps_every_charge_exact() {
        const WINDOW_ROWS: usize = 128;
        const WINDOWS: usize = 700;
        let table = Arc::new(flat_table());
        let lengths = Arc::new(vec![1u32; WINDOWS * WINDOW_ROWS]);
        let handles: Vec<_> = (0..6u64)
            .map(|thread| {
                let (table, lengths) = (table.clone(), lengths.clone());
                std::thread::spawn(move || {
                    for i in 0..4_000u64 {
                        let offset = thread * 1_000_000 + i;
                        match thread % 3 {
                            // Compact entries.
                            0 => {
                                let postings = (0..WINDOWS)
                                    .step_by(3)
                                    .map(|w| ((w * WINDOW_ROWS) as u32, 1));
                                let _ = table.compact_maxima(
                                    offset,
                                    postings,
                                    &lengths,
                                    WINDOW_ROWS,
                                    WINDOWS,
                                );
                            }
                            // Frames, which also invalidate summaries.
                            1 => table.remember(
                                offset,
                                &[(0, 1), (128, 1), (256, 1)],
                                &lengths,
                                WINDOW_ROWS,
                            ),
                            // Derived summaries, which every admission may drop.
                            _ => {
                                let mut cache = table.maxima.write().unwrap();
                                let generation = cache.generation();
                                cache.remember_term(offset, vec![1.0; 4_096].into(), generation);
                            }
                        }
                        if i % 97 == 0 {
                            audit(&table.maxima.read().unwrap());
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        audit(&table.maxima.read().unwrap());
    }

    #[test]
    fn compact_admission_reclaims_only_the_derived_term_summaries() {
        let table = flat_table();
        table.remember(10, &[(0, 1)], &[1], 128);
        let frames = table.bound_bytes();
        let available = Saturation::MAX_BOUND_BYTES - frames - bound_entry_bytes::<TermBounds>();
        {
            let mut cache = table.maxima.write().unwrap();
            let generation = cache.generation();
            cache.remember_term(
                10,
                vec![1.0; available / size_of::<f64>()].into(),
                generation,
            );
            assert!(cache.term(10).is_some());
        }
        let (_, admitted) = table
            .compact_maxima(10, [(0, 1)].into_iter(), &[1], 128, 1)
            .unwrap();
        assert!(admitted);
        let cache = table.maxima.read().unwrap();
        assert!(cache.term(10).is_none());
        assert!(cache.has_frame(10));
        assert_eq!(cache.bytes(), frames + cache.compact_bytes);
    }

    #[test]
    fn term_bounds_refresh_after_new_frames_and_share_the_admission_budget() {
        let params = FtsParams::default();
        let stats = CorpusStats {
            total_docs: 256,
            average_doc_length: 1.0,
            ..Default::default()
        };
        let table = Saturation::new(&stats, &params);
        table.remember(10, &[(0, 1)], &[1; 256], 128);
        {
            let mut maxima = table.maxima.write().unwrap();
            maxima.remember_term(10, vec![1.0, -1.0].into(), 1);
            assert_eq!(maxima.term(10).as_deref(), Some([1.0, -1.0].as_slice()));
        }
        table.remember(20, &[(128, 1)], &[1; 256], 128);
        let mut maxima = table.maxima.write().unwrap();
        assert!(
            maxima.term(10).is_none(),
            "a new frame tightens the summary"
        );
        let bytes = maxima.bytes();
        maxima.remember_term(10, vec![1.0, 1.0].into(), 2);
        assert_eq!(maxima.bytes(), bytes, "replacement charges only one vector");
        assert_eq!(maxima.term(10).as_deref(), Some([1.0, 1.0].as_slice()));
        for offset in 100..300 {
            maxima.remember_term(offset, vec![1.0; 8192].into(), 2);
        }
        assert!(maxima.bytes() <= Saturation::MAX_BOUND_BYTES);
        assert!(maxima.terms.len() < 200);
        assert_eq!(maxima.term(10).as_deref(), Some([1.0, 1.0].as_slice()));
    }

    #[test]
    fn concurrent_bound_publication_preserves_the_observed_generation() {
        let table = Saturation::new(
            &CorpusStats {
                total_docs: 256,
                average_doc_length: 1.0,
                ..Default::default()
            },
            &FtsParams::default(),
        );
        table.remember(10, &[(0, 1)], &[1; 256], 128);
        let old_generation = table.maxima.read().unwrap().generation();
        let old: Arc<[f64]> = vec![2.0, 2.0].into();
        table.remember(20, &[(128, 1)], &[1; 256], 128);
        {
            let mut cache = table.maxima.write().unwrap();
            cache.remember_term(10, old.clone(), old_generation);
            assert!(cache.term(10).is_none(), "late publication must stay stale");
            cache.remember_term(10, vec![1.0, 1.0].into(), 2);
        }
        let current = table.maxima.read().unwrap().term(10).unwrap();
        // An owned snapshot holds no read guard. A delayed older computation
        // cannot replace this newer summary or prevent another frame admission.
        let mut cache = table.maxima.try_write().unwrap();
        cache.remember_term(10, old.clone(), old_generation);
        assert!(Arc::ptr_eq(&current, &cache.term(10).unwrap()));
        assert_eq!(current.as_ref(), [1.0, 1.0]);
        assert_eq!(old.as_ref(), [2.0, 2.0]);
    }

    #[test]
    fn prepared_weights_preserve_reference_score_bits() {
        for k1 in [0.0, 0.5, 1.2, 3.0] {
            for b in [0.0, 0.75, 1.0] {
                for k3 in [0.0, 8.0, 100.0] {
                    let p = FtsParams {
                        k1,
                        b,
                        k3,
                        ..Default::default()
                    };
                    for n in [0, 1, 128, 1_000_000] {
                        for average in [0.0, 1.0, 73.8123] {
                            let stats = CorpusStats {
                                total_docs: n,
                                average_doc_length: average,
                                ..Default::default()
                            };
                            let table = Saturation::new(&stats, &p);
                            for df in [0, 1, n / 2, n, n + 1] {
                                for qf in [0, 1, 3, 10] {
                                    let weight = TermWeight::new(qf, df, &stats, &p);
                                    for tf in [0, 1, 4, 16, 17, 128] {
                                        for length in [1, 32, 128, 1023, 1024, 1025, 4096] {
                                            assert_eq!(
                                                weight.score_cached(tf, length, &table).to_bits(),
                                                term_score(tf, length, qf, df, &stats, &p)
                                                    .to_bits()
                                            );
                                            assert_eq!(
                                                weight.score(tf, length).to_bits(),
                                                term_score(tf, length, qf, df, &stats, &p)
                                                    .to_bits()
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod prepared_tests {
    use super::*;
    use crate::{tokenize, tokenize_array};
    #[test]
    fn prepared_counts_preserve_reference_bits_for_queries_and_parameters() {
        for k1 in [0.1, 1.2, 3.0] {
            for b in [0.0, 0.75, 1.0] {
                for k3 in [0.1, 8.0, 100.0] {
                    let params = FtsParams {
                        k1,
                        b,
                        k3,
                        ..Default::default()
                    };
                    let documents: Vec<_> = [
                        "",
                        "a",
                        "a a z",
                        "red foxes fox",
                        "prefix prefixed prelude",
                        "é 東京",
                    ]
                    .map(|s| tokenize(s, &params))
                    .into_iter()
                    .chain([tokenize_array(&["a red", "a fox", ""], &params)])
                    .collect();
                    let stats = CorpusStats::from_documents(&documents);
                    for raw in [
                        "",
                        "a",
                        "a a z",
                        "red fox missing",
                        "pre",
                        "prefix pre",
                        "é 東京",
                    ] {
                        for prefix in [false, true] {
                            let query = Query::new(tokenize(raw, &params), prefix);
                            let verified = PreparedQuery::new(&query, &stats, &params);
                            // What a registry of the whole corpus would prove (terms
                            // that share a hash are confirmed against the tokens).
                            let mut bound = PreparedQuery::new(&query, &stats, &params);
                            let mut by_hash: BTreeMap<u64, BTreeSet<&str>> = BTreeMap::new();
                            for token in documents.iter().flatten() {
                                by_hash
                                    .entry(term_hash(&token.text))
                                    .or_default()
                                    .insert(&token.text);
                            }
                            bound.bind(
                                |term, hash| match by_hash.get(&hash) {
                                    None => TermMode::Absent,
                                    Some(terms) if !terms.contains(term) => TermMode::Absent,
                                    Some(terms) if terms.len() == 1 => TermMode::Hash,
                                    Some(_) => TermMode::Verify,
                                },
                                |prefix| {
                                    let hits: Vec<_> = by_hash
                                        .iter()
                                        .filter(|(_, t)| t.iter().any(|t| t.starts_with(prefix)))
                                        .collect();
                                    if hits.iter().any(|(_, t)| t.len() > 1) {
                                        PrefixMode::Verify
                                    } else if hits.is_empty() {
                                        PrefixMode::Absent
                                    } else {
                                        PrefixMode::Hashes(hits.iter().map(|(h, _)| **h).collect())
                                    }
                                },
                            );
                            for tokens in &documents {
                                let terms = DocumentTerms::new(tokens);
                                assert_eq!(terms.len(), tokens.len() as u32);
                                assert_eq!(terms.is_empty(), tokens.is_empty());
                                let want = score_document(tokens, &query, &stats, &params);
                                for scorer in [&verified, &bound] {
                                    assert_eq!(
                                        scorer.score(&terms, || tokens.clone()).to_bits(),
                                        want.to_bits(),
                                        "{raw} prefix={prefix}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
