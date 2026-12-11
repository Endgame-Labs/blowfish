#[path = "bundle.rs"]
mod bundle;
#[path = "compact.rs"]
mod compact;
#[path = "positions.rs"]
mod positions;
#[path = "subword.rs"]
mod subword;
use crate::scoring::{Saturation, TermWeight};
use crate::{CorpusStats, FtsParams, Query, Token, Tokenizer};
use async_trait::async_trait;
use bitpacking::{BitPacker, BitPacker4x};
use bundle::VERSION_BUNDLED;
use bytes::Bytes;
use fst::{IntoStreamer, Streamer};
use futures::{StreamExt, TryStreamExt, future::try_join_all};
use roaring::RoaringBitmap;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::sync::Arc;

/// Bundled dictionaries with lossless per-document position and element deltas.
const VERSION_COMPRESSED: u32 = 6;
/// Actual-length posting tails and variable-width block directories.
const VERSION_COMPACT: u32 = 7;
/// Format 8: slim records inside checksummed bundles (see `compact.rs`), no FST padding.
const VERSION_SLIM: u32 = 8;
/// Format 9: format 8 plus a persisted subword index beside the dictionary (see `subword.rs`).
const VERSION_SUBWORD: u32 = 9;

const BLOCK: usize = 128;

/// Rows per scoring window (the unit of [`SegmentReader::window_bounds`]).
pub const WINDOW: usize = BLOCK;
/// Whether to score a mask's rows directly instead of walking windows. The window walk pays per
/// window it touches and the direct path per allowed row, so the direct path wins when the mask is
/// sparse and scattered: at most a quarter of the segment's rows, and (sampling eight spots of
/// 64 consecutive allowed rows) fewer than `DIRECT_ROWS_PER_WINDOW` allowed rows per touched window.
/// A contiguous range keeps the window walk, whose bounds prune it. Only speed depends on this.
fn direct_mask(allowed: &RoaringBitmap, docs: u32) -> bool {
    const SPOTS: u64 = 8;
    const RUN: usize = 64;
    const DIRECT_ROWS_PER_WINDOW: u64 = 24;
    let len = allowed.len();
    if len == 0 || len.saturating_mul(4) > u64::from(docs) {
        return false;
    }
    let (mut rows, mut windows) = (0u64, 0u64);
    for spot in 0..SPOTS.min(len) {
        let Some(first) = allowed.select((spot * len / SPOTS) as u32) else {
            return false;
        };
        let mut last = usize::MAX;
        for row in allowed.range(first..).take(RUN) {
            rows += 1;
            if row as usize / BLOCK != last {
                windows += 1;
                last = row as usize / BLOCK;
            }
        }
    }
    rows < windows * DIRECT_ROWS_PER_WINDOW
}
const FOOTER: usize = 72;
const MAGIC: &[u8; 8] = b"BFTEXT01";
/// Eager term metadata: postings, lengths, term metadata, dictionary.
const VERSION: u32 = 1;
/// Lazy term metadata: postings, term metadata, lengths, dictionary. The dictionary maps each
/// term to `(record offset << DF_BITS) | document frequency`, and every term's block directory is
/// a separately checksummed record that is read only when a query needs the term.
const VERSION_LAZY: u32 = 2;
/// Chunked dictionary and packed lengths: postings, term records, dictionary chunks, lengths, chunk index. Each
/// chunk is a small FST over `CHUNK_TERMS` consecutive terms with its own checksum, and the
/// index (first term, offset, length, checksum per chunk) sits next to the lengths in the
/// metadata tail, so a query reads only the chunks that hold its terms.
const VERSION_CHUNKED: u32 = 3;
/// Version 3 with each term's record stored immediately before its posting blocks, and the phrase
/// positions in one region after all postings. `metadata_offset` is where that positions region begins,
/// so records live in `[0, metadata_offset)` and a record's handle offset is absolute.
const VERSION_COLOCATED: u32 = 4;
/// Terms of at most this many blocks are read together with their record (version 4).
const SMALL_BLOCKS: usize = 32;
/// Upper bound of one compressed posting block.
const MAX_BLOCK_BYTES: usize = 1026;
/// Terms per dictionary chunk (version 3).
#[cfg(any(test, feature = "legacy-fixtures"))]
const CHUNK_TERMS: usize = 2048;
/// Decoded dictionary chunks kept per reader before the memo is reset.
const MEMO_CHUNKS: usize = 512;
/// Bytes of decoded subword chunks kept per reader before the memo is reset.
const SUBWORD_MEMO_BYTES: usize = 8 << 20;
/// Separate decoded posting budgets for sparse and dense lists.
const MEMO_POSTING_BYTES: usize = 8 << 20;
/// One decoded posting block: `(row, tf)` entries in row order, with a small table that maps a
/// scoring window to its slice of entries without a binary search. The table is built once when
/// the block is decoded and shared by every query that scores the block.
///
/// Everything lives in one allocation so a query touches one pointer: pair 0 is a header
/// (`first window`, `shift | table pairs << 8`), the next pairs hold the table's bytes, and the
/// entries follow. Each table bucket spans `1 << shift` windows, so the table never exceeds 129
/// bytes, and `offsets[k]` counts the entries before bucket `k`'s first row. The last item equals
/// the entry count.
#[derive(Clone, Debug)]
struct Postings(Arc<[(u32, u32)]>);
impl Postings {
    fn header(&self) -> (usize, u32, usize) {
        let (first_window, packed) = self.0[0];
        (
            first_window as usize,
            packed & 0xff,
            1 + (packed >> 8) as usize,
        )
    }
    fn offset(&self, k: usize) -> usize {
        let pair = self.0[1 + k / 8];
        let word = if k % 8 < 4 { pair.0 } else { pair.1 };
        (word >> (8 * (k % 4))) as usize & 0xff
    }
    /// The entries whose rows lie in `window`, exactly as two partition points would find them.
    /// The caller must pass a window the block touches.
    fn window(&self, window: usize) -> &[(u32, u32)] {
        self.window_at(window).1
    }
    fn window_at(&self, window: usize) -> (usize, &[(u32, u32)]) {
        let (first_window, shift, entries) = self.header();
        let k = (window - first_window) >> shift;
        let start = self.offset(k);
        let bucket = &self.0[entries..][start..self.offset(k + 1)];
        if shift == 0 {
            return (start, bucket);
        }
        let a = bucket.partition_point(|&(row, _)| (row as usize) < window * BLOCK);
        let b = a + bucket[a..].partition_point(|&(row, _)| (row as usize) < (window + 1) * BLOCK);
        (start + a, &bucket[a..b])
    }
}
impl std::ops::Deref for Postings {
    type Target = [(u32, u32)];
    fn deref(&self) -> &[(u32, u32)] {
        &self.0[self.header().2..]
    }
}
impl PartialEq for Postings {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl From<Vec<(u32, u32)>> for Postings {
    fn from(entries: Vec<(u32, u32)>) -> Self {
        assert!(
            entries.len() <= BLOCK,
            "a posting block holds at most BLOCK entries"
        );
        let (first_window, last_window) = match (entries.first(), entries.last()) {
            (Some(&(first, _)), Some(&(last, _))) => {
                (first as usize / BLOCK, last as usize / BLOCK)
            }
            _ => (0, 0),
        };
        let windows = last_window - first_window + 1;
        let mut shift = 0;
        while windows.div_ceil(1 << shift) > BLOCK {
            shift += 1;
        }
        let buckets = windows.div_ceil(1 << shift);
        let mut offsets = Vec::with_capacity(buckets + 8);
        let mut at = 0;
        for k in 0..buckets {
            let boundary = (first_window + (k << shift)) * BLOCK;
            while at < entries.len() && (entries[at].0 as usize) < boundary {
                at += 1;
            }
            offsets.push(at as u8);
        }
        offsets.push(entries.len() as u8);
        offsets.resize(offsets.len().next_multiple_of(8), 0);
        let table_pairs = offsets.len() / 8;
        let mut data = Vec::with_capacity(1 + table_pairs + entries.len());
        data.push((first_window as u32, shift | (table_pairs as u32) << 8));
        data.extend(offsets.as_chunks::<8>().0.iter().map(|b| {
            (
                u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            )
        }));
        data.extend(entries);
        Self(data.into())
    }
}
/// Raw, statistics-independent frequencies for one selected dense term.
struct DenseFrequencies {
    values: Box<[u8]>,
    overflow: Box<[(u32, u32)]>,
    /// Per window, the Pareto frontier of its rows' (tf, length) pairs: no other row has both a
    /// frequency at least as high and a length at least as short. BM25's saturation factor is
    /// monotone in both, so a window's exact maximum is the maximum over its frontier. This keeps
    /// the bounds exact while making a recompute (when corpus statistics change, as they do on
    /// every write) cost a few points per window instead of every row. Window `w` owns
    /// `frontier[frontier_start[w]..frontier_start[w + 1]]`.
    frontier_start: Box<[u32]>,
    frontier: Box<[(u32, u32)]>,
    bounds: std::sync::Mutex<Option<DenseBounds>>,
}
struct DenseBounds {
    saturation: std::sync::Weak<Saturation>,
    values: Arc<[f32]>,
}
/// A term earns its array on this use (see `SegmentReader::earn_dense`).
const DENSE_USES: u32 = 2;
/// Most arrays one reader keeps.
const MAX_DENSE_TERMS: usize = 32;
#[derive(Default)]
struct DenseSelection {
    uses: std::collections::HashMap<u64, u32>,
    /// Arrays built or being built, and the bytes they hold or will hold.
    terms: usize,
    bytes: usize,
}
impl DenseFrequencies {
    /// Bytes an array for `docs` rows takes before any overflow entries.
    fn reserve(docs: usize) -> usize {
        // Bounds plus an allowance of four frontier points per window.
        docs + std::mem::size_of::<Self>() + 128 + docs.div_ceil(BLOCK) * (4 + 4 + 4 * 8)
    }
    fn get(&self, row: u32) -> u32 {
        let tf = self.values[row as usize];
        if tf < u8::MAX {
            u32::from(tf)
        } else {
            let i = self
                .overflow
                .binary_search_by_key(&row, |&(r, _)| r)
                .unwrap();
            self.overflow[i].1
        }
    }
    fn bytes(&self) -> usize {
        self.values.len()
            + self.overflow.len() * 8
            + std::mem::size_of::<Self>()
            + 128
            + self.values.len().div_ceil(BLOCK) * 4
            + self.frontier_start.len() * 4
            + self.frontier.len() * 8
    }
    /// Build the per-window frontiers of already-filled values and overflow.
    fn frontiers(&mut self, lengths: &[u32]) {
        let mut start = Vec::with_capacity(self.values.len().div_ceil(BLOCK) + 1);
        let mut points = Vec::new();
        let mut minimum_length = [u32::MAX; u8::MAX as usize];
        let mut overflow = Vec::new();
        for (w, rows) in self.values.chunks(BLOCK).enumerate() {
            start.push(points.len() as u32);
            let base = w * BLOCK;
            let mut highest = 0;
            for (i, (&tf, &length)) in rows
                .iter()
                .zip(&lengths[base..base + rows.len()])
                .enumerate()
            {
                match tf {
                    0 => {}
                    u8::MAX => overflow.push((self.get((base + i) as u32), length)),
                    _ => {
                        let tf = usize::from(tf);
                        minimum_length[tf] = minimum_length[tf].min(length);
                        highest = highest.max(tf);
                    }
                }
            }
            // One length per ordinary frequency can affect the frontier. Only frequencies
            // that overflow the byte array need a sort.
            overflow.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let ordinary = minimum_length[..=highest]
                .iter_mut()
                .enumerate()
                .skip(1)
                .rev()
                .map(|(tf, length)| (tf as u32, std::mem::replace(length, u32::MAX)));
            let mut shortest = u32::MAX;
            for (tf, length) in overflow.drain(..).chain(ordinary) {
                if length < shortest {
                    shortest = length;
                    points.push((tf, length));
                }
            }
        }
        start.push(points.len() as u32);
        self.frontier_start = start.into();
        self.frontier = points.into();
    }
    fn bounds(&self, saturation: &Arc<Saturation>) -> Arc<[f32]> {
        let mut memo = self.bounds.lock().unwrap();
        if let Some(bounds) = &*memo
            && bounds.saturation.ptr_eq(&Arc::downgrade(saturation))
        {
            return bounds.values.clone();
        }
        let mut values = vec![-1.0f32; self.values.len().div_ceil(BLOCK)];
        for (w, value) in values.iter_mut().enumerate() {
            let points = &self.frontier
                [self.frontier_start[w] as usize..self.frontier_start[w + 1] as usize];
            for &(tf, length) in points {
                // Round upward when narrowing, preserving the exact upper bound.
                let bound = (saturation.factor(tf, length) as f32).next_up();
                *value = value.max(bound);
            }
        }
        let values: Arc<[f32]> = values.into();
        *memo = Some(DenseBounds {
            saturation: Arc::downgrade(saturation),
            values: values.clone(),
        });
        values
    }

    fn boost_bounds(
        &self,
        saturation: &Saturation,
        layout: &crate::BoostLayout,
        offset: u64,
        lengths: &[u32],
    ) -> (Arc<[f32]>, bool) {
        let key = (layout.attribute.clone(), offset);
        if let Some(bounds) = saturation.maxima.read().unwrap().boost_term(&key) {
            return (bounds, false);
        }
        let mut maxima = vec![0.0f32; layout.ceilings.len()];
        for (row, (&tf, &length)) in self.values.iter().zip(lengths).enumerate() {
            if tf != 0 {
                let factor = saturation.factor(self.get(row as u32), length);
                let bound = &mut maxima[layout.bucket(row)];
                *bound = bound.max((factor as f32).next_up());
            }
        }
        let maxima: Arc<[f32]> = maxima.into();
        let mut cache = saturation.maxima.write().unwrap();
        if let Some(cached) = cache.boost_term(&key) {
            return (cached, false);
        }
        let admitted = cache.admit_boost_term(key, maxima.clone());
        (maxima, admitted)
    }
}

struct CachedPostings {
    postings: Postings,
    dense: bool,
    recent: bool,
}
struct DecodedPostings {
    /// Byte budget of each of the sparse and dense pools.
    limit: usize,
    /// The charge last reported to the owner's cache.
    reported: u64,
    blocks: crate::scoring::OffsetMap<CachedPostings>,
    order: std::collections::VecDeque<u64>,
    bytes: usize,
    dense_order: std::collections::VecDeque<u64>,
    dense_bytes: usize,
    /// Bytes of the reader's frequency arrays, charged with the memo.
    arrays: usize,
    /// Bytes of the resident subword index, charged with the memo.
    subword_bytes: usize,
    /// Bytes of the saturation table's window maxima, charged with the memo.
    bounds: usize,
    /// Bytes of the reader's boost layouts, charged with the memo.
    layouts: usize,
}
impl Default for DecodedPostings {
    fn default() -> Self {
        Self {
            limit: MEMO_POSTING_BYTES,
            reported: 0,
            blocks: Default::default(),
            order: Default::default(),
            bytes: 0,
            dense_order: Default::default(),
            dense_bytes: 0,
            arrays: 0,
            subword_bytes: 0,
            bounds: 0,
            layouts: 0,
        }
    }
}
impl DecodedPostings {
    /// Bytes the memo holds now: decoded entries plus per-block bookkeeping (map slot, queue slot,
    /// allocation header, and window table).
    fn charge(&self) -> u64 {
        const PER_BLOCK: usize = 200;
        (self.bytes
            + self.dense_bytes
            + self.arrays
            + self.subword_bytes
            + self.bounds
            + self.layouts
            + self.blocks.len() * PER_BLOCK) as u64
    }
    /// The charge to report to the cache if it moved enough since the last report.
    fn report(&mut self) -> Option<u64> {
        let now = self.charge();
        if now.abs_diff(self.reported) < (1 << 20).max(self.reported / 8) {
            return None;
        }
        self.reported = now;
        Some(now)
    }
    fn get(&mut self, offset: u64) -> Option<Postings> {
        let cached = self.blocks.get_mut(&offset)?;
        if cached.dense {
            cached.recent = true;
        }
        Some(cached.postings.clone())
    }

    fn insert(&mut self, offset: u64, postings: Postings, dense: bool) {
        let bytes = postings.len() * 8;
        self.blocks.insert(
            offset,
            CachedPostings {
                postings,
                dense,
                recent: false,
            },
        );
        if dense {
            self.dense_bytes += bytes;
            self.dense_order.push_back(offset);
            // CLOCK protects frequently queried common words. Sparse lists retain
            // their own budget, so long lists cannot evict exact sparse bounds.
            while self.dense_bytes > self.limit || self.dense_order.len() > self.limit / 1024 {
                let offset = self
                    .dense_order
                    .pop_front()
                    .expect("dense posting memo is nonempty");
                match self.blocks.get_mut(&offset) {
                    Some(cached) if cached.recent => {
                        cached.recent = false;
                        self.dense_order.push_back(offset);
                    }
                    Some(_) => {
                        let cached = self.blocks.remove(&offset).unwrap();
                        self.dense_bytes -= cached.postings.len() * 8;
                    }
                    None => {}
                }
            }
        } else {
            self.bytes += bytes;
            self.order.push_back(offset);
            while self.bytes > self.limit || self.order.len() > self.limit / 1024 {
                let offset = self
                    .order
                    .pop_front()
                    .expect("sparse posting memo is nonempty");
                if let Some(cached) = self.blocks.remove(&offset) {
                    self.bytes -= cached.postings.len() * 8;
                }
            }
        }
    }
}
const DF_BITS: u32 = 28;
const DF_MASK: u64 = (1 << DF_BITS) - 1;
const RECORD_HEADER: usize = 8;
const BLOCK_META: usize = 52;
/// Decoded term records kept per reader before the memo is reset.
const MEMO_TERMS: usize = 16384;
/// Term handles a reader remembers (see `term_ids`): a query looks up a few dozen terms, and 1,024
/// entries are about 64 KiB per reader, small enough that the reader's charge ignores them.
const LOOKUP_MEMO: usize = 1024;
const TAIL: u64 = 64 * 1024;
/// Windows whose posting blocks a prefetching search reads in its first batch.
const FIRST_WINDOWS: usize = 24;
/// A cold prefetching search widens its first posting batch to every window whose bound is at
/// least this fraction of the segment's best window bound. The top-k floor that the first
/// windows establish is typically half of that best bound, so the wide batch usually covers every
/// window the floor leaves competitive and the refinement wave (still the exact fallback) is empty.
const WIDE_FIRST_BOUND: f64 = 0.3;
/// Most posting bytes (estimated from block sizes) that the widened first batch may add.
const WIDE_FIRST_BYTES: u64 = 4 << 20;

fn invalid(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}
fn input(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message)
}
fn put32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn put64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn checked_slice(data: &[u8], range: Range<usize>) -> io::Result<&[u8]> {
    data.get(range)
        .ok_or_else(|| invalid("truncated text segment"))
}
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}
impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .ok_or_else(|| invalid("overflowing length"))?;
        let data = checked_slice(self.data, self.at..end)?;
        self.at = end;
        Ok(data)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}
fn verify(data: &[u8], checksum: u32) -> io::Result<()> {
    if crc32fast::hash(data) != checksum {
        Err(invalid("text segment checksum mismatch"))
    } else {
        Ok(())
    }
}

/// A cache-friendly immutable object abstraction. Implementations must return
/// exactly the requested bytes, and the object's length and contents must be stable.
#[async_trait]
pub trait RangeRead: Send + Sync {
    /// Read a half-open byte range from the immutable object.
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes>;
    /// Read independent ranges in request order. Cached backends should override
    /// this to coalesce aligned blocks before issuing bounded parallel requests.
    async fn read_batch(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        futures::stream::iter(ranges)
            .map(|range| self.read(range))
            .buffered(32)
            .try_collect()
            .await
    }
    /// Object length in bytes.
    fn len(&self) -> u64;
    /// Whether the object contains no bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// An in-memory object, useful for tests, newly built segments, and small deployments.
#[derive(Clone, Debug)]
pub struct MemoryRangeRead(pub Bytes);
impl From<Vec<u8>> for MemoryRangeRead {
    fn from(value: Vec<u8>) -> Self {
        Self(value.into())
    }
}
#[async_trait]
impl RangeRead for MemoryRangeRead {
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        if range.start > range.end || range.end > self.len() {
            return Err(input("range outside object"));
        }
        Ok(self.0.slice(range.start as usize..range.end as usize))
    }
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
}

/// What one segment adds to a text field's corpus statistics (see [`SegmentBuilder::finish_counted`]).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FieldCounts {
    /// Rows with a value for the field.
    pub documents: u64,
    /// The sum of those rows' lengths in tokens (at least one each).
    pub total_length: u64,
    /// Every term and the number of rows it occurs in, in term order.
    pub terms: Vec<(String, u32)>,
}

/// A term, its blocks' metadata, and (when built directly) their final payloads.
type TermBlocks<'a> = (&'a str, Vec<BlockMeta>, Vec<Vec<u8>>);
/// The compressed postings, the phrase positions, and the terms of `compress_terms`.
type Compressed<'a> = (Vec<u8>, Vec<u8>, Vec<TermBlocks<'a>>);

#[derive(Clone, Debug)]
struct BlockMeta {
    first: u32,
    last: u32,
    count: u32,
    max_tf: u32,
    min_length: u32,
    offset: u64,
    size: u32,
    crc: u32,
    positions: u64,
    positions_size: u32,
    positions_crc: u32,
}
impl BlockMeta {
    fn encode(&self, out: &mut Vec<u8>) {
        for v in [
            self.first,
            self.last,
            self.count,
            self.max_tf,
            self.min_length,
        ] {
            put32(out, v);
        }
        put64(out, self.offset);
        put32(out, self.size);
        put32(out, self.crc);
        put64(out, self.positions);
        put32(out, self.positions_size);
        put32(out, self.positions_crc);
    }
    fn decode(c: &mut Cursor<'_>) -> io::Result<Self> {
        Ok(Self {
            first: c.u32()?,
            last: c.u32()?,
            count: c.u32()?,
            max_tf: c.u32()?,
            min_length: c.u32()?,
            offset: c.u64()?,
            size: c.u32()?,
            crc: c.u32()?,
            positions: c.u64()?,
            positions_size: c.u32()?,
            positions_crc: c.u32()?,
        })
    }
    fn upper_bound(&self, weight: &TermWeight, saturation: &Saturation) -> f32 {
        // Independent extrema form an upper bound under arbitrary corpus statistics.
        // The upward margin protects against f32 rounding near the heap threshold.
        weight.score_cached(self.max_tf, self.min_length, saturation) * (1.0 + 8.0 * f32::EPSILON)
    }
}
#[derive(Clone, Debug)]
struct TermMeta {
    df: u32,
    blocks: Vec<BlockMeta>,
}
/// One term's postings, stored flat: a posting is one `rows` entry and one `ends` entry (the
/// running count of positions through that posting), with every position in `positions`. A
/// `Vec<Posting>` with a position vector per posting cost about 48 bytes plus a heap allocation
/// per posting; this costs 8.
#[derive(Debug, Default)]
struct TermPostings {
    rows: Vec<u32>,
    ends: Vec<u32>,
    positions: Vec<(u32, u32)>,
}
impl TermPostings {
    /// The positions of the `i`th posting.
    fn of(&self, i: usize) -> &[(u32, u32)] {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.positions[start..self.ends[i] as usize]
    }
}

/// A fast hash of a term (FxHash over 8-byte words from a random per-builder seed), used to pick a
/// term's shard and to key the shard maps. The seed is unknown to writers, so crafted words cannot
/// be made to collide on purpose. Output bytes never depend on it: shards merge in term order.
#[derive(Clone, Copy)]
struct TermHasher {
    state: u64,
    seed: u64,
    #[cfg(test)]
    degenerate: bool,
}
impl TermHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    #[inline]
    fn add(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}
impl std::hash::Hasher for TermHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.add(u64::from_le_bytes(*word));
        }
        if !rest.is_empty() {
            let mut word = [0u8; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(word) ^ ((rest.len() as u64) << 56));
        }
    }
    #[inline]
    fn write_u8(&mut self, byte: u8) {
        self.add(byte as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        #[cfg(test)]
        if self.degenerate {
            return 0;
        }
        // Mix the seed in last (a keyed multiply), then fold the high bits down: shard choice
        // uses the top bits, the map uses the low ones.
        let h = (self.state ^ self.seed).wrapping_mul(Self::K);
        h ^ (h >> 29)
    }
}
/// Builds [`TermHasher`]s that share one seed.
#[derive(Clone, Copy)]
struct TermState {
    seed: u64,
    #[cfg(test)]
    degenerate: bool,
}
impl Default for TermState {
    /// A fresh random seed (std's `RandomState` draws its keys from the OS).
    fn default() -> Self {
        use std::hash::BuildHasher;
        Self {
            seed: std::collections::hash_map::RandomState::new().hash_one(0x9e37_79b9u32) | 1,
            #[cfg(test)]
            degenerate: false,
        }
    }
}
impl std::hash::BuildHasher for TermState {
    type Hasher = TermHasher;
    #[inline]
    fn build_hasher(&self) -> TermHasher {
        TermHasher {
            // The seed also starts the state, so a collision must hold for the keyed state.
            state: self.seed,
            seed: self.seed,
            #[cfg(test)]
            degenerate: self.degenerate,
        }
    }
}
type TermMap = std::collections::HashMap<String, TermPostings, TermState>;
fn term_hash(state: &TermState, term: &str) -> u64 {
    std::hash::BuildHasher::hash_one(state, term)
}

/// One document's tokens grouped by term: `(term hash, token index)` ordered by hash, then term
/// text, then `(element, position)`, so every term's occurrences are contiguous and its
/// positions ascend. `starts[s]..starts[s + 1]` is the slice that belongs to shard `s`.
struct GroupedDocument {
    entries: Vec<(u64, u32)>,
    starts: Vec<u32>,
}
/// The shard a term hash belongs to: a monotone function of the hash, so shards are contiguous
/// runs of a hash-ordered list.
fn shard_of(hash: u64, shards: usize) -> usize {
    ((hash as u128 * shards as u128) >> 64) as usize
}
fn group_document(tokens: &[Token], shards: usize, state: &TermState) -> GroupedDocument {
    let mut entries: Vec<(u64, u32)> = tokens
        .iter()
        .enumerate()
        .map(|(i, token)| (term_hash(state, &token.text), i as u32))
        .collect();
    entries.sort_unstable_by(|a, b| {
        let (x, y) = (&tokens[a.1 as usize], &tokens[b.1 as usize]);
        a.0.cmp(&b.0)
            .then_with(|| x.text.cmp(&y.text))
            .then_with(|| (x.element, x.position).cmp(&(y.element, y.position)))
    });
    let mut starts = vec![entries.len() as u32; shards + 1];
    let mut next = 0;
    for (i, entry) in entries.iter().enumerate() {
        let shard = shard_of(entry.0, shards);
        while next <= shard {
            starts[next] = i as u32;
            next += 1;
        }
    }
    GroupedDocument { entries, starts }
}

/// Incremental segment writer. Rows are assigned consecutive zero-based ordinals;
/// use `add_missing_document` for a missing/null field to keep row alignment with other indexes.
///
/// Postings accumulate in hash shards (a term never spans two), so a batch of documents is
/// grouped by term in parallel per document, then appended in parallel per shard in row order.
/// The shards merge into term order when the segment is finished, so the bytes do not depend on
/// the shard count or the thread count. The shard count is the rayon pool's thread count, read
/// when the first batch arrives: one shard per thread keeps every thread busy in the append
/// phase, and more would only split the same work into smaller pieces.
#[derive(Default)]
pub struct SegmentBuilder {
    lengths: Vec<u32>,
    /// The random hash seed shared by every shard map and the shard choice.
    hasher: TermState,
    /// Terms in order, for builders filled directly (tests); the shards merge at finish.
    postings: BTreeMap<String, TermPostings>,
    shards: Vec<TermMap>,
    positions: bool,
    tokenizer: Tokenizer,
}
impl SegmentBuilder {
    /// Start an index, optionally including the independent phrase-position stream.
    pub fn new(positions: bool) -> Self {
        Self {
            positions,
            ..Self::default()
        }
    }
    /// Select the field tokenizer for boolean subword semantics. It must match
    /// the tokenizer used to produce documents and queries.
    pub fn with_tokenizer(positions: bool, tokenizer: Tokenizer) -> Self {
        Self {
            positions,
            tokenizer,
            ..Self::default()
        }
    }
    /// Add one analyzed document and return its segment-local row ID.
    pub fn add_document(&mut self, tokens: &[Token]) -> io::Result<u32> {
        let row = u32::try_from(self.lengths.len()).map_err(|_| input("too many segment rows"))?;
        self.add_documents(&[Some(tokens)])?;
        Ok(row)
    }
    /// Add analyzed documents in row order (`None` is a missing field, as in
    /// [`Self::add_missing_document`]). The same bytes result as adding them one at a time; a
    /// large batch is grouped and appended on the rayon pool.
    pub fn add_documents<T: AsRef<[Token]> + Sync>(
        &mut self,
        docs: &[Option<T>],
    ) -> io::Result<()> {
        use rayon::prelude::*;
        let first = self.lengths.len();
        u32::try_from(first + docs.len()).map_err(|_| input("too many segment rows"))?;
        for tokens in docs.iter().flatten() {
            u32::try_from(tokens.as_ref().len().max(1))
                .map_err(|_| input("too many tokens in document"))?;
        }
        debug_assert!(self.postings.is_empty(), "documents added after settle");
        if self.shards.is_empty() {
            self.shards = (0..rayon::current_num_threads().max(1))
                .map(|_| TermMap::with_hasher(self.hasher))
                .collect();
        }
        let shards = self.shards.len();
        let state = self.hasher;
        let parallel = docs.len() >= 16 && shards > 1;
        let group = |doc: &Option<T>| {
            doc.as_ref()
                .map(|tokens| group_document(tokens.as_ref(), shards, &state))
        };
        let grouped: Vec<Option<GroupedDocument>> = if parallel {
            docs.par_iter().map(group).collect()
        } else {
            docs.iter().map(group).collect()
        };
        for doc in docs {
            self.lengths
                .push(doc.as_ref().map_or(0, |t| t.as_ref().len().max(1) as u32));
        }
        let append = |(shard, map): (usize, &mut TermMap)| -> io::Result<()> {
            for (i, (doc, grouped)) in docs.iter().zip(&grouped).enumerate() {
                let (Some(doc), Some(grouped)) = (doc, grouped) else {
                    continue;
                };
                let tokens = doc.as_ref();
                let row = (first + i) as u32;
                let range = grouped.starts[shard] as usize..grouped.starts[shard + 1] as usize;
                let entries = &grouped.entries[range];
                let mut at = 0;
                while at < entries.len() {
                    let term = tokens[entries[at].1 as usize].text.as_str();
                    let mut end = at + 1;
                    while end < entries.len()
                        && entries[end].0 == entries[at].0
                        && tokens[entries[end].1 as usize].text == term
                    {
                        end += 1;
                    }
                    let entry = match map.get_mut(term) {
                        Some(entry) => entry,
                        None => map.entry(term.into()).or_default(),
                    };
                    entry.positions.extend(
                        entries[at..end]
                            .iter()
                            .map(|e| &tokens[e.1 as usize])
                            .map(|t| (t.element, t.position)),
                    );
                    u32::try_from(entry.positions.len())
                        .map_err(|_| input("too many positions"))?;
                    entry.rows.push(row);
                    entry.ends.push(entry.positions.len() as u32);
                    at = end;
                }
            }
            Ok(())
        };
        if parallel {
            let results: Vec<io::Result<()>> =
                self.shards.par_iter_mut().enumerate().map(append).collect();
            results.into_iter().collect()
        } else {
            self.shards.iter_mut().enumerate().try_for_each(append)
        }
    }
    /// The terms in order, merged out of the shards (plus `postings` when a builder was filled
    /// that way). One sorted `Vec` sized up front: no map is rebuilt and no sort scratch is
    /// allocated beyond it.
    fn sorted_terms(&mut self) -> Vec<(String, TermPostings)> {
        let shards = std::mem::take(&mut self.shards);
        let mut all: Vec<(String, TermPostings)> = Vec::with_capacity(
            shards.iter().map(TermMap::len).sum::<usize>() + self.postings.len(),
        );
        all.extend(std::mem::take(&mut self.postings));
        for shard in shards {
            all.extend(shard);
        }
        use rayon::prelude::*;
        all.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));
        all
    }
    /// Move the merged terms into `postings`, for experiments that read them directly.
    #[cfg(test)]
    pub(crate) fn settle(&mut self) {
        self.postings = self.sorted_terms().into_iter().collect();
    }
    /// Add a missing/null field while preserving row alignment. Missing fields
    /// are excluded from BM25 corpus counts; present but empty fields count as
    /// one normalization token, matching the oracle.
    pub fn add_missing_document(&mut self) -> io::Result<u32> {
        let row = u32::try_from(self.lengths.len()).map_err(|_| input("too many segment rows"))?;
        self.lengths.push(0);
        Ok(row)
    }
    /// Phase 1 of `finish`: compress every term's blocks. `post` holds the blocks of all terms in
    /// order and `pos` the phrase positions; block offsets are relative until a layout places
    /// them. With `direct`, `post` stays empty and each block's final payload is returned beside
    /// its term instead (and its `size` and `crc` describe that payload).
    fn compress_terms<'a>(
        &self,
        sorted: &'a [(String, TermPostings)],
        compressed_positions: bool,
        direct: bool,
    ) -> io::Result<Compressed<'a>> {
        // Phase 1: compress every term's blocks. `post` holds the blocks of all terms in order and
        // `pos` the phrase positions; block offsets are relative until phase 2 places them.
        // Terms are independent, so ranges of them compress in parallel into their own buffers,
        // and the buffers join in term order with their blocks' offsets shifted: the same bytes
        // as one serial pass, whatever the range size.
        use rayon::prelude::*;
        let (has_positions, lengths) = (self.positions, &self.lengths);
        let range = sorted
            .len()
            .div_ceil(rayon::current_num_threads().max(1) * 8)
            .max(256);
        let parts: Vec<Compressed> = sorted
            .par_chunks(range)
            .map(|part| -> io::Result<Compressed> {
                let packer = BitPacker4x::new();
                let mut post: Vec<u8> = Vec::new();
                let mut pos: Vec<u8> = Vec::new();
                let mut terms: Vec<TermBlocks> = Vec::with_capacity(part.len());
                for (term, postings) in part {
                    let mut blocks = Vec::new();
                    let mut payloads = Vec::new();
                    for first in (0..postings.rows.len()).step_by(BLOCK) {
                        let last = (first + BLOCK).min(postings.rows.len());
                        let rows = &postings.rows[first..last];
                        let mut deltas = [0; BLOCK];
                        let mut frequencies = [0; BLOCK];
                        let mut previous = rows[0];
                        for (i, row) in rows.iter().enumerate() {
                            deltas[i] = row - previous;
                            previous = *row;
                            frequencies[i] = postings.of(first + i).len() as u32;
                        }
                        let doc_bits = packer.num_bits(&deltas);
                        let tf_bits = packer.num_bits(&frequencies);
                        let mut compressed = vec![0; 2 + BLOCK * 8];
                        compressed[0] = doc_bits;
                        compressed[1] = tf_bits;
                        let n = packer.compress(&deltas, &mut compressed[2..], doc_bits);
                        let m = packer.compress(&frequencies, &mut compressed[2 + n..], tf_bits);
                        compressed.truncate(2 + n + m);
                        // Direct: keep each block's final payload (a short block's postings
                        // take the compact tail encoding) instead of laying `post` out.
                        let payload = direct.then(|| {
                            if rows.len() < BLOCK {
                                let postings: Vec<(u32, u32)> = rows
                                    .iter()
                                    .zip(&frequencies)
                                    .map(|(&row, &tf)| (row, tf))
                                    .collect();
                                compact::encode_tail(&postings)
                            } else {
                                compressed.clone()
                            }
                        });
                        let offset = post.len() as u64;
                        if payload.is_none() {
                            post.extend_from_slice(&compressed);
                        }
                        let positions_offset = pos.len() as u64;
                        if has_positions {
                            if compressed_positions {
                                positions::encode((first..last).map(|i| postings.of(i)), &mut pos);
                            } else {
                                for i in first..last {
                                    for &(element, position) in postings.of(i) {
                                        put32(&mut pos, element);
                                        put32(&mut pos, position);
                                    }
                                }
                            }
                        }
                        let positions_size = pos.len() as u64 - positions_offset;
                        let positions_crc = crc32fast::hash(&pos[positions_offset as usize..]);
                        let block = BlockMeta {
                            first: rows[0],
                            last: *rows.last().unwrap(),
                            count: rows.len() as u32,
                            max_tf: *frequencies.iter().max().unwrap(),
                            min_length: rows
                                .iter()
                                .map(|row| lengths[*row as usize])
                                .min()
                                .unwrap(),
                            offset,
                            size: payload.as_ref().unwrap_or(&compressed).len() as u32,
                            crc: crc32fast::hash(payload.as_ref().unwrap_or(&compressed)),
                            positions: positions_offset,
                            positions_size: u32::try_from(positions_size)
                                .map_err(|_| input("positions block too large"))?,
                            positions_crc,
                        };
                        blocks.push(block);
                        payloads.extend(payload);
                    }
                    terms.push((term.as_str(), blocks, payloads));
                }
                Ok((post, pos, terms))
            })
            .collect::<io::Result<_>>()?;
        let mut post: Vec<u8> = Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum());
        let mut pos: Vec<u8> = Vec::with_capacity(parts.iter().map(|p| p.1.len()).sum());
        let mut terms: Vec<TermBlocks> = Vec::with_capacity(sorted.len());
        for (part_post, part_pos, mut part_terms) in parts {
            let (post_base, pos_base) = (post.len() as u64, pos.len() as u64);
            for (_, blocks, _) in &mut part_terms {
                for block in blocks {
                    block.offset += post_base;
                    block.positions += pos_base;
                }
            }
            post.extend_from_slice(&part_post);
            pos.extend_from_slice(&part_pos);
            terms.append(&mut part_terms);
        }
        Ok((post, pos, terms))
    }
    /// Produce immutable dictionary-bundled bytes. Older segments remain readable
    /// during automatic upgrades. No other crate's serialization is embedded.
    pub fn finish(self) -> io::Result<Vec<u8>> {
        self.finish_inner(false).map(|(bytes, _)| bytes)
    }

    /// [`Self::finish`], also returning what the segment adds to the field's corpus statistics:
    /// its documents (rows with a value), their total length, and each term's document count.
    /// These are exactly the counts a separate pass over the same tokens would make, so the
    /// caller need not tokenize every document a second time.
    pub fn finish_counted(self) -> io::Result<(Vec<u8>, FieldCounts)> {
        let (bytes, counts) = self.finish_inner(true)?;
        Ok((bytes, counts.expect("counts were requested")))
    }

    fn finish_inner(mut self, counted: bool) -> io::Result<(Vec<u8>, Option<FieldCounts>)> {
        // One pass: the compressed blocks go straight into the bundled layout. (The builder's
        // intermediate colocated layout, which `bundle::bundle` once decoded, verified, and laid
        // out again, is now only what upgrades and migration fixtures read.)
        let sorted = self.sorted_terms();
        let counts = counted.then(|| {
            use rayon::prelude::*;
            FieldCounts {
                documents: self.lengths.iter().filter(|&&n| n > 0).count() as u64,
                total_length: self.lengths.iter().map(|&n| u64::from(n)).sum(),
                terms: sorted
                    .par_iter()
                    .map(|(term, postings)| (term.clone(), postings.rows.len() as u32))
                    .collect(),
            }
        });
        let (_, position_data, compressed) = self.compress_terms(&sorted, true, true)?;
        let mut terms = Vec::with_capacity(compressed.len());
        for (term, blocks, payloads) in compressed {
            let df: u64 = blocks.iter().map(|b| u64::from(b.count)).sum();
            if df > DF_MASK {
                return Err(input("text segment too large"));
            }
            terms.push(bundle::Term {
                text: term.as_bytes().to_vec(),
                df: df as u32,
                blocks,
                payloads,
                compact: true,
                slim: true,
                positions: self.positions,
            });
        }
        let mut lengths = Vec::new();
        encode_lengths(&self.lengths, &mut lengths);
        let mut footer = Vec::with_capacity(FOOTER);
        footer.extend_from_slice(MAGIC);
        put32(&mut footer, VERSION_COLOCATED);
        put32(&mut footer, u32::from(self.positions));
        put32(&mut footer, self.lengths.len() as u32);
        put32(&mut footer, self.tokenizer as u32);
        put64(&mut footer, self.lengths.iter().map(|&n| n as u64).sum());
        // The offsets, the bundle index's checksum, and the footer's own are set by the layout.
        for _ in 0..3 {
            put64(&mut footer, 0);
        }
        for crc in [crc32fast::hash(&lengths), 0, 0, 0] {
            put32(&mut footer, crc);
        }
        debug_assert_eq!(footer.len(), FOOTER);
        let bytes = subword::add(bundle::emit(
            bundle::Parts {
                terms,
                position_data,
                lengths,
                footer,
                has_positions: self.positions,
            },
            VERSION_SLIM,
        )?)?;
        Ok((bytes, counts))
    }

    /// Produce format-4 bytes solely for migration tests and measurements.
    #[cfg(feature = "legacy-fixtures")]
    pub fn finish_colocated_fixture(self) -> io::Result<Vec<u8>> {
        self.finish_colocated()
    }

    #[cfg(any(test, feature = "legacy-fixtures"))]
    fn finish_colocated(self) -> io::Result<Vec<u8>> {
        self.finish_colocated_impl(false)
    }

    /// Produce format-5 bytes solely for migration tests and measurements.
    #[cfg(feature = "legacy-fixtures")]
    pub fn finish_bundled_fixture(self) -> io::Result<Vec<u8>> {
        bundle::legacy_bundle(self.finish_colocated()?)
    }

    /// Produce format-7 bytes (what v0.1.86 wrote) solely for migration tests and measurements.
    #[cfg(feature = "legacy-fixtures")]
    pub fn finish_compact_fixture(self) -> io::Result<Vec<u8>> {
        bundle::format_seven(self.finish_colocated_impl(true)?)
    }

    /// Produce format-8 bytes (what v0.1.92 wrote) solely for migration tests and measurements.
    #[cfg(feature = "legacy-fixtures")]
    pub fn finish_slim_fixture(self) -> io::Result<Vec<u8>> {
        bundle::format_eight(self.finish_colocated_impl(true)?)
    }

    /// Produce format-6 bytes solely for migration tests and measurements.
    #[cfg(feature = "legacy-fixtures")]
    pub fn finish_compressed_fixture(self) -> io::Result<Vec<u8>> {
        bundle::format_six(self.finish_colocated_impl(true)?)
    }

    #[cfg(any(test, feature = "legacy-fixtures"))]
    fn finish_colocated_impl(mut self, compressed_positions: bool) -> io::Result<Vec<u8>> {
        let sorted = self.sorted_terms();
        let (post, pos, terms) = self.compress_terms(&sorted, compressed_positions, false)?;
        // Phase 2: each term's record sits immediately before its blocks, so one read returns a
        // short term's record and postings together. Phrase positions follow all postings.
        let record_size = |blocks: usize| RECORD_HEADER + BLOCK_META * blocks + 4;
        let postings_len = post.len() as u64
            + terms
                .iter()
                .map(|(_, b, _)| record_size(b.len()) as u64)
                .sum::<u64>();
        let mut bytes = Vec::with_capacity(postings_len as usize + pos.len());
        let mut chunk_terms: Vec<(&str, u64)> = Vec::new();
        let mut chunk_data: Vec<(String, Vec<u8>)> = Vec::new();
        let mut cursor = 0usize;
        for (term, mut blocks, _) in terms {
            let record_offset = bytes.len() as u64;
            let df: u64 = blocks.iter().map(|b| b.count as u64).sum();
            if df > DF_MASK || record_offset >> (64 - DF_BITS) != 0 {
                return Err(input("text segment too large"));
            }
            let blocks_start = record_offset + record_size(blocks.len()) as u64;
            let first = blocks[0].offset;
            let mut record = Vec::with_capacity(record_size(blocks.len()));
            put32(&mut record, df as u32);
            put32(&mut record, blocks.len() as u32);
            for block in &mut blocks {
                block.offset = blocks_start + (block.offset - first);
                block.positions += postings_len;
                block.encode(&mut record);
            }
            let crc = crc32fast::hash(&record);
            put32(&mut record, crc);
            bytes.extend_from_slice(&record);
            let last = blocks.last().unwrap();
            let length = (last.offset + last.size as u64 - blocks_start) as usize;
            bytes.extend_from_slice(&post[cursor..cursor + length]);
            cursor += length;
            chunk_terms.push((term, (record_offset << DF_BITS) | df));
            if chunk_terms.len() == CHUNK_TERMS {
                chunk_data.push(build_chunk(&chunk_terms)?);
                chunk_terms.clear();
            }
        }
        if !chunk_terms.is_empty() {
            chunk_data.push(build_chunk(&chunk_terms)?);
        }
        drop(post);
        debug_assert_eq!(bytes.len() as u64, postings_len);
        let metadata_offset = bytes.len() as u64;
        bytes.extend_from_slice(&pos);
        drop(pos);
        let mut index = Vec::new();
        put32(&mut index, chunk_data.len() as u32);
        for (first, blob) in &chunk_data {
            put32(&mut index, first.len() as u32);
            index.extend_from_slice(first.as_bytes());
            put64(&mut index, bytes.len() as u64);
            put32(&mut index, blob.len() as u32);
            put32(&mut index, crc32fast::hash(blob));
            bytes.extend_from_slice(blob);
        }
        let lengths_offset = bytes.len() as u64;
        encode_lengths(&self.lengths, &mut bytes);
        let dictionary_offset = bytes.len() as u64;
        bytes.extend_from_slice(&index);
        let lengths_crc =
            crc32fast::hash(&bytes[lengths_offset as usize..dictionary_offset as usize]);
        let dictionary_crc = crc32fast::hash(&bytes[dictionary_offset as usize..]);
        let mut footer = Vec::with_capacity(FOOTER);
        footer.extend_from_slice(MAGIC);
        put32(&mut footer, VERSION_COLOCATED);
        put32(&mut footer, u32::from(self.positions));
        put32(&mut footer, self.lengths.len() as u32);
        put32(&mut footer, self.tokenizer as u32);
        put64(&mut footer, self.lengths.iter().map(|&n| n as u64).sum());
        // Offsets keep the version-one field order: lengths first, then term metadata.
        // Term records are checksummed individually, so the metadata checksum is zero.
        for n in [lengths_offset, metadata_offset, dictionary_offset] {
            put64(&mut footer, n);
        }
        for crc in [lengths_crc, 0, dictionary_crc] {
            put32(&mut footer, crc);
        }
        let crc = crc32fast::hash(&footer);
        put32(&mut footer, crc);
        debug_assert_eq!(footer.len(), FOOTER);
        bytes.extend(footer);
        Ok(bytes)
    }
}

/// Document lengths, packed per 128-row block as `minimum (u32) | bits (u8) | packed offsets`.
/// Typical passages need about one byte per row, against four unpacked.
fn encode_lengths(lengths: &[u32], out: &mut Vec<u8>) {
    let packer = BitPacker4x::new();
    for block in lengths.chunks(BLOCK) {
        let min = *block.iter().min().unwrap();
        let mut offsets = [min; BLOCK];
        offsets[..block.len()].copy_from_slice(block);
        for v in &mut offsets {
            *v -= min;
        }
        let bits = packer.num_bits(&offsets);
        put32(out, min);
        out.push(bits);
        let start = out.len();
        out.resize(start + 16 * bits as usize, 0);
        packer.compress(&offsets, &mut out[start..], bits);
    }
}
fn decode_lengths(data: &[u8], docs: usize) -> io::Result<Vec<u32>> {
    let packer = BitPacker4x::new();
    let mut out = Vec::with_capacity(docs.div_ceil(BLOCK) * BLOCK);
    let mut at = 0;
    while out.len() < docs {
        let min = u32::from_le_bytes(checked_slice(data, at..at + 4)?.try_into().unwrap());
        let bits = *data
            .get(at + 4)
            .ok_or_else(|| invalid("truncated lengths"))?;
        let size = 16 * bits as usize;
        if bits > 32 {
            return Err(invalid("invalid length block"));
        }
        let packed = checked_slice(data, at + 5..at + 5 + size)?;
        let mut offsets = [0u32; BLOCK];
        packer.decompress(packed, &mut offsets, bits);
        for v in offsets {
            out.push(
                min.checked_add(v)
                    .ok_or_else(|| invalid("invalid document length"))?,
            );
        }
        at += 5 + size;
    }
    if at != data.len() {
        return Err(invalid("trailing document lengths"));
    }
    out.truncate(docs);
    Ok(out)
}

#[cfg(any(test, feature = "legacy-fixtures"))]
fn build_chunk(terms: &[(&str, u64)]) -> io::Result<(String, Vec<u8>)> {
    let mut builder = fst::MapBuilder::memory();
    for (term, handle) in terms {
        builder
            .insert(term, *handle)
            .map_err(|e| invalid(&e.to_string()))?;
    }
    let blob = builder.into_inner().map_err(|e| invalid(&e.to_string()))?;
    Ok((terms[0].0.to_owned(), blob))
}

/// One positive BM25 result. Scores descend, with the smaller row ID winning ties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchHit {
    /// Segment-local document ordinal.
    pub row: u32,
    /// Positive BM25 score.
    pub score: f32,
}
impl Eq for SearchHit {}
impl Ord for SearchHit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.row.cmp(&self.row))
    }
}
impl PartialOrd for SearchHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Diagnostics for checking pruning effectiveness and I/O budgets.
#[derive(Clone, Debug, Default)]
pub struct SearchMetrics {
    /// Posting blocks whose compressed payloads were read.
    pub blocks_read: usize,
    /// Row windows skipped using conservative block-max bounds.
    pub windows_pruned: usize,
    /// Windows the compact saturation maxima rejected before any exact bound was computed.
    pub windows_prefiltered: usize,
    /// Rows scored after allowed-row filtering.
    pub rows_scored: usize,
    /// Every window's score bound, for [`SegmentReader::window_bounds`] and for a shared search
    /// that was asked for them (see `bounded`). An empty vector means every window scores 0.
    pub window_bounds: Vec<f64>,
    /// Whether `window_bounds` was asked for and is known: a search that ends without computing
    /// the bounds (a selective mask scored directly) leaves it false.
    pub bounded: bool,
}

/// What a staged round knows about the clause it listed first, used to skip windows of the clause
/// it lists second. A row that the first clause has not listed scores at most `caps[window]` there
/// (a score a window's rows cannot exceed, no higher than the first clause's list floor), so a
/// window in which no row can reach the total the round needs holds no row that matters.
pub struct WindowGate<'a> {
    /// The first clause's score cap for rows of each window; a window past the end has cap 0.
    pub caps: &'a [f64],
    /// Whether a row of this clause with score at most `bound` (second argument), whose other
    /// clause scores at most `cap` (first argument), can still total enough to matter. It must be
    /// monotone in both arguments.
    pub keeps: &'a (dyn Fn(f64, f64) -> bool + Sync),
}

/// A window gate with an additional numeric boost ceiling.
pub struct BoostWindowGate<'a> {
    /// The first clause's score cap for each physical window.
    pub caps: &'a [f64],
    /// The segment's immutable boost lookup and ceilings.
    pub layout: &'a crate::BoostLayout,
    /// Whether the cheap and expensive clause caps and the boost's maximum dictionary code
    /// could reach the total needed. It must be monotone in both scores and in the boost value.
    pub keeps: &'a (dyn Fn(f64, f64, u16) -> bool + Sync),
}

#[derive(Clone, Copy)]
enum Gate<'a> {
    Plain(&'a WindowGate<'a>),
    Boost(&'a BoostWindowGate<'a>),
}

static STRATA_SEARCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Searches that bounded rows by popularity strata (a boost gate over a layout with more than one
/// band), counted so tests can check that the strata path ran.
#[doc(hidden)]
pub fn strata_searches() -> u64 {
    STRATA_SEARCHES.load(std::sync::atomic::Ordering::Relaxed)
}

fn cheap_cap(caps: &[f64], window: usize) -> f64 {
    caps.get(window).copied().unwrap_or(0.0)
}

impl Gate<'_> {
    fn keeps(&self, window: usize, bound: f64) -> bool {
        match self {
            Self::Plain(gate) => (gate.keeps)(cheap_cap(gate.caps, window), bound),
            Self::Boost(gate) => (gate.keeps)(
                cheap_cap(gate.caps, window),
                bound,
                gate.layout.physical[window],
            ),
        }
    }
}

impl BoostWindowGate<'_> {
    fn cap(&self, window: usize) -> f64 {
        cheap_cap(self.caps, window)
    }
}

/// Per-query bounds over virtual windows. Physical windows still determine I/O ordering, so
/// several live bands in one group never reopen a posting frame.
struct StratifiedBounds<'a> {
    layout: &'a crate::BoostLayout,
    dense: crate::scratch::Windows,
    small: crate::scratch::Windows,
    live: Vec<u8>,
}

impl<'a> StratifiedBounds<'a> {
    fn new(layout: &'a crate::BoostLayout) -> Self {
        Self {
            layout,
            dense: crate::scratch::Windows::take(layout.ceilings.len()),
            small: crate::scratch::Windows::take(layout.ceilings.len()),
            live: vec![0; layout.ceilings.len() / layout.bands()],
        }
    }

    fn add_dense(&mut self, maxima: &[f32], weight: &TermWeight) {
        for (bound, &maximum) in self.dense.iter_mut().zip(maxima) {
            *bound += weight.bound(f64::from(maximum));
        }
    }

    fn add_sparse(&mut self, physical: &[f64], weight: &TermWeight) {
        let bands = self.layout.bands();
        for (bounds, maxima) in self.dense.chunks_mut(bands).zip(physical.chunks(bands)) {
            let maximum = maxima.iter().copied().fold(0.0, f64::max);
            let bound = weight.bound(maximum);
            for total in bounds {
                *total += bound;
            }
        }
    }

    fn add_small(&mut self, row: usize, total: f64) {
        let best = &mut self.small[self.layout.bucket(row)];
        *best = best.max(total);
    }

    fn decide(&mut self, gate: &BoostWindowGate<'_>, margin: f64) {
        let bands = self.layout.bands();
        for (group, live) in self.live.iter_mut().enumerate() {
            let start = group * bands;
            let end = (start + bands).min(self.layout.physical.len());
            let cap = (start..end).map(|w| gate.cap(w)).fold(0.0, f64::max);
            for band in 0..bands {
                let bucket = start + band;
                let ceiling = self.layout.ceilings[bucket];
                let score = (self.dense[bucket] + self.small[bucket]) * margin;
                if ceiling != crate::BoostLayout::EMPTY
                    && score > 0.0
                    && (gate.keeps)(cap, score, ceiling)
                {
                    *live |= 1 << band;
                }
            }
        }
    }

    fn row_gate<'search>(
        &'search self,
        window: usize,
        gate: &'search BoostWindowGate<'search>,
        physical_dense: f64,
        margin: f64,
    ) -> impl Fn(usize, f64) -> bool + 'search {
        let group = self.layout.window_group(window);
        let bands = self.layout.bands();
        let live = self.live[group];
        let cap = gate.cap(window);
        let start = group * bands;
        let dense = &self.dense[start..start + bands];
        let codes = &self.layout.ceilings[start..start + bands];
        move |row, small| {
            let band = self.layout.band(row);
            live >> band & 1 != 0
                && (gate.keeps)(
                    cap,
                    (dense[band].min(physical_dense) + small) * margin,
                    codes[band],
                )
        }
    }
}

/// A monotone score floor for one top-k query over disjoint live segments.
///
/// Readers publish a floor only after finding `k` actual hits. Other segments
/// can then omit strictly lower scores, while retaining ties. Create a fresh
/// threshold for each query; never share it across queries or rank expressions.
pub struct SearchThreshold {
    k: usize,
    score: std::sync::atomic::AtomicU32,
    /// The `k` best scores offered by every reader so far (merged mode only).
    merged: Option<std::sync::Mutex<BinaryHeap<Reverse<u32>>>>,
}
impl SearchThreshold {
    /// Start a query whose merged result needs at most `k` hits.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            score: std::sync::atomic::AtomicU32::new(0),
            merged: None,
        }
    }

    /// Like [`SearchThreshold::new`], but the floor is the `k`th best score over every row any
    /// sharing reader has scored so far, not the best of the readers' own `k`th scores. Readers
    /// over disjoint segments offer each row they keep exactly once, so the floor rises as fast as
    /// one reader over the union of the segments would raise it. A reader may return fewer than
    /// `k` hits, in no particular order; every row it leaves out scores at most the final
    /// [`SearchThreshold::floor`].
    pub fn merged(k: usize) -> Self {
        Self {
            merged: Some(Default::default()),
            ..Self::new(k)
        }
    }

    /// Offer the scores of rows no reader has offered before (merged mode).
    fn offer(&self, scores: impl IntoIterator<Item = f32>) {
        let Some(merged) = &self.merged else { return };
        let mut best = merged.lock().expect("threshold lock");
        for score in scores.into_iter().filter(|s| s.is_finite() && *s > 0.0) {
            let bits = score.to_bits();
            if best.len() < self.k {
                best.push(Reverse(bits));
            } else if best.peek().is_some_and(|m| bits > m.0) {
                best.pop();
                best.push(Reverse(bits));
            }
        }
        if self.k > 0 && best.len() == self.k {
            self.score.fetch_max(
                best.peek().expect("full").0,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    /// The number of hits a query sharing this threshold needs.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The current floor: rows scoring strictly below it are skipped (0 before any is known).
    pub fn floor(&self) -> f32 {
        f32::from_bits(self.score.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Raise the floor to `score` when the caller knows `k` rows elsewhere that outrank any row
    /// scoring strictly below it. Lower, negative, and non-finite values are ignored.
    pub fn raise(&self, score: f32) {
        if score.is_finite() && score > 0.0 {
            self.score
                .fetch_max(score.to_bits(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Publish a reader's finished heap (once per search): a merged threshold takes every score in
    /// it, a plain one its `k`th.
    fn publish(&self, heap: &BinaryHeap<Reverse<SearchHit>>) {
        if self.merged.is_some() {
            self.offer(heap.iter().map(|h| h.0.score));
        } else if self.k > 0 && heap.len() == self.k {
            // Nonnegative finite scores and positive infinity have ordered bits.
            let score = heap.peek().unwrap().0.score.to_bits();
            if score > self.score.load(std::sync::atomic::Ordering::Relaxed) {
                self.score
                    .fetch_max(score, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

/// What a shared search adds to its threshold.
#[derive(Clone, Copy)]
enum Extra<'a> {
    Plain,
    /// Also report every window's bound.
    Bounds,
    /// Skip windows and rows the gate rules out.
    Gate(Gate<'a>),
}

enum SearchMode<'a> {
    Demand,
    Prefetched,
    Shared(&'a SearchThreshold, Extra<'a>),
    /// Stop once every window's bound is known, and return the bounds.
    Windows,
}

/// Postings the small-term bound pass prefetches ahead. Each posting's row length and row bound are
/// random reads over arrays of hundreds of kilobytes, which miss cache; a hint far enough ahead
/// hides most of the latency (round H3 measured the optimum flat from 10 to 16 postings, and worse
/// at 24, where hinted lines start to evict each other).
const PREFETCH_AHEAD: usize = 16;

/// A nonfaulting L1 hint for the cache line holding `address`. It never dereferences a value, so
/// every address is acceptable.
#[inline(always)]
fn prefetch_line<T>(address: *const T) {
    // SAFETY: the instruction is a hint and cannot fault.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        std::arch::asm!("prfm pldl1keep, [{address}]", address = in(reg) address, options(readonly, nostack, preserves_flags));
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_prefetch(address.cast(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}

fn search_floor(
    heap: &BinaryHeap<Reverse<SearchHit>>,
    k: usize,
    shared: Option<&SearchThreshold>,
) -> Option<f64> {
    let local = if heap.len() == k {
        heap.peek().map_or(0.0, |hit| hit.0.score)
    } else {
        0.0
    };
    let shared = shared.map_or(0.0, |threshold| {
        f32::from_bits(threshold.score.load(std::sync::atomic::Ordering::Relaxed))
    });
    let floor = local.max(shared);
    (floor > 0.0).then_some(f64::from(floor))
}

/// Pack the nonzero frequencies of a scoring lane into one bit per row.
fn frequency_presence(frequencies: &[u8]) -> u64 {
    let (words, tail) = frequencies.as_chunks::<8>();
    let mut presence = 0;
    for (i, word) in words.iter().enumerate() {
        const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
        const LOW_BITS: u64 = !HIGH_BITS;
        let values = u64::from_le_bytes(*word);
        // Adding 127 sets each nonzero low part's high bit without carrying
        // into the next byte. Preserve high bits already set in the input.
        let high = (((values & LOW_BITS) + LOW_BITS) | values) & HIGH_BITS;
        // Move the high bits of the eight bytes into one consecutive byte.
        let mask = ((high >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56;
        presence |= mask << (i * 8);
    }
    for (i, &frequency) in tail.iter().enumerate() {
        presence |= u64::from(frequency != 0) << (words.len() * 8 + i);
    }
    presence
}

#[cfg(test)]
thread_local! {
    /// Each small term's exact per-window best score from the latest searches on this thread,
    /// as `(document frequency, table)`, for tests of the table's contract.
    static EXACT_TABLES: std::cell::RefCell<Vec<(u64, Vec<f64>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether `BF_TRACE_STAGES` is set (read once: every search asks).
fn trace_stages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BF_TRACE_STAGES").is_some())
}

/// Diagnostics for `BF_TRACE_STAGES`: how many windows and small-term postings the compact
/// prefilter kept. It walks every small posting, so a search calls it only while tracing.
#[cold]
#[inline(never)]
fn trace_prefilter(terms: &[SearchTerm], before: &[u64], live: &[u64], compact_bytes: usize) {
    let count = |mask: &[u64]| {
        let windows: u32 = mask.iter().map(|word| word.count_ones()).sum();
        let postings = terms
            .iter()
            .filter(|term| term.small)
            .flat_map(|term| term.postings.iter().flatten())
            .flat_map(|frame| frame.iter())
            .filter(|&&(row, _)| {
                let w = row as usize / BLOCK;
                mask[w / 64] >> (w % 64) & 1 != 0
            })
            .count();
        (windows, postings)
    };
    let (all_windows, all_postings) = count(before);
    let (live_windows, live_postings) = count(live);
    eprintln!(
        "FTS prefilter windows={live_windows}/{all_windows} postings={live_postings}/{all_postings} compact_bytes={compact_bytes}",
    );
}

/// A term's upper bound on its score in each window, kept in the form it is computed from.
enum WindowBounds {
    /// Not kept (a query too wide for the per-window tables): bound a window from its blocks.
    None,
    /// The best score in each window, exactly (a sparse term whose postings were all scored).
    Exact(crate::scratch::Windows),
    /// The largest saturation factor in each window, `-1` where the term has no posting.
    Sparse(Arc<[f64]>),
    /// The same for a dense term's frequency array.
    Dense(Arc<[f32]>),
}

/// Query-local terms stay in dictionary order, preserving reference f32 addition.
struct SearchTerm {
    meta: Arc<TermMeta>,
    weight: TermWeight,
    prefix: bool,
    postings: Vec<Option<Postings>>,
    bounds: WindowBounds,
    small: bool,
    /// Exact scores keyed by posting ordinal (frames start at multiples of `BLOCK`).
    small_scores: crate::scratch::Scores,
    dense: Option<Arc<DenseFrequencies>>,
}

impl SearchTerm {
    fn new(meta: Arc<TermMeta>, weight: TermWeight, prefix: bool) -> Self {
        Self {
            meta,
            weight,
            prefix,
            postings: Vec::new(),
            bounds: WindowBounds::None,
            small: false,
            small_scores: crate::scratch::Scores::default(),
            dense: None,
        }
    }

    fn span(&self, window: usize) -> Range<usize> {
        let blocks = &self.meta.blocks;
        blocks.partition_point(|b| (b.last as usize) < window * BLOCK)
            ..blocks.partition_point(|b| (b.first as usize) < (window + 1) * BLOCK)
    }

    /// Scoring visits the overlapping frames in order. Seek the first one,
    /// then stop at the end of the window while visiting them.
    fn scoring_blocks(&self, start: u32, end: u32) -> impl Iterator<Item = (usize, &Postings)> {
        let first = self.meta.blocks.partition_point(|block| block.last < start);
        self.meta.blocks[first..]
            .iter()
            .zip(&self.postings[first..])
            .take_while(move |(block, _)| block.first < end)
            .enumerate()
            .filter_map(move |(i, (_, postings))| Some((first + i, postings.as_ref()?)))
    }

    /// The maxima record empty windows explicitly. An exact small-term bound
    /// of zero also lets us skip its nonnegative contributions.
    fn contributes_in_window(&self, window: usize) -> bool {
        match &self.bounds {
            WindowBounds::Exact(best) => best[window] != 0.0,
            WindowBounds::Sparse(maxima) => maxima[window] >= 0.0,
            WindowBounds::Dense(maxima) => maxima[window] >= 0.0,
            WindowBounds::None => true,
        }
    }

    fn bound(&self, window: usize, saturation: &Saturation) -> f64 {
        let known = match &self.bounds {
            WindowBounds::None => None,
            WindowBounds::Exact(best) => best.get(window).copied(),
            WindowBounds::Sparse(maxima) => maxima
                .get(window)
                .map(|&maximum| self.weight.bound(maximum.max(0.0))),
            WindowBounds::Dense(maxima) => maxima
                .get(window)
                .map(|&maximum| self.weight.bound(f64::from(maximum.max(0.0)))),
        };
        known.unwrap_or_else(|| {
            self.meta.blocks[self.span(window)]
                .iter()
                .map(|b| f64::from(b.upper_bound(&self.weight, saturation)))
                .fold(0.0, f64::max)
        }) + f64::from(self.prefix)
    }
}

/// Where a reader finds each term's block directory.
enum Terms {
    /// Version 1: every term decoded at open, addressed by dictionary ordinal.
    Eager(Vec<Arc<TermMeta>>),
    /// Version 2: records are read on demand, addressed by the dictionary value.
    Lazy {
        start: u64,
        end: u64,
        memo: std::sync::Mutex<std::collections::HashMap<u64, Arc<TermMeta>>>,
    },
}

#[derive(Clone)]
struct DictionaryChunk {
    map: fst::Map<Bytes>,
    bytes: Bytes,
    offset: u64,
}

struct ChunkEntry {
    first: Vec<u8>,
    offset: u64,
    len: u32,
    crc: u32,
}
/// The term dictionary: one FST read whole (versions 1 and 2), or an index of small FST chunks
/// read on demand (version 3).
/// Terms with punctuation inside (`a-b`, `3.5`, `foo_bar!x`), keyed by each subword they contain. The
/// default tokenizers keep such a term whole, but boolean token filters also match its subwords, which
/// the dictionary's sort order cannot find. The index holds only those terms (a few percent of the
/// vocabulary), so a query never scans the whole dictionary.
#[derive(Default)]
struct SubwordIndex {
    /// `(subword, term handle)`, sorted and unique.
    built: std::sync::OnceLock<Vec<(Box<str>, u64)>>,
    /// Serializes the one-time build, so concurrent first queries scan the dictionary once.
    gate: futures::lock::Mutex<()>,
    /// Format 9: the index as stored, read a chunk at a time. Formats 7 and 8 have none and build `built`.
    stored: Option<StoredSubwords>,
}
/// One decoded subword chunk: `(subword, term handle)`, sorted.
type SubwordPairs = Arc<subword::Chunk>;
/// The subword chunks of a format-9 segment (see `subword.rs`).
struct StoredSubwords {
    entries: Vec<ChunkEntry>,
    /// Decoded chunks by position. Reset when full, like the dictionary's.
    memo: std::sync::Mutex<SubwordMemo>,
}
/// Decoded subword chunks and the bytes they hold.
#[derive(Default)]
struct SubwordMemo {
    chunks: std::collections::HashMap<usize, SubwordPairs>,
    bytes: usize,
}
impl SubwordMemo {
    /// Keep `decoded` chunks, resetting the memo first when they would not fit the chunk count or
    /// `budget` bytes (a chunk alone over the budget is still kept for the next query).
    fn admit(&mut self, decoded: Vec<(usize, SubwordPairs)>, budget: usize) {
        let added: usize = decoded.iter().map(|(_, p)| p.bytes()).sum();
        if self.chunks.len() + decoded.len() > MEMO_CHUNKS || self.bytes + added > budget {
            self.chunks.clear();
            self.bytes = 0;
        }
        for (c, pairs) in decoded {
            self.bytes += pairs.bytes();
            if let Some(old) = self.chunks.insert(c, pairs) {
                self.bytes -= old.bytes();
            }
        }
    }
}
impl SubwordIndex {
    fn stored(entries: Vec<ChunkEntry>) -> Self {
        Self {
            stored: Some(StoredSubwords {
                entries,
                memo: Default::default(),
            }),
            ..Default::default()
        }
    }
    /// Handles of compound terms having a subword equal to `text`, or starting with it.
    fn lookup(pairs: &[(Box<str>, u64)], text: &str, prefix: bool) -> impl Iterator<Item = u64> {
        let start = pairs.partition_point(|(w, _)| &**w < text);
        pairs[start..]
            .iter()
            .take_while(move |(w, _)| {
                if prefix {
                    w.starts_with(text)
                } else {
                    &**w == text
                }
            })
            .map(|&(_, id)| id)
    }
}

enum Dictionary {
    Whole(fst::Map<Bytes>),
    Chunked {
        entries: Vec<ChunkEntry>,
        memo: std::sync::Mutex<std::collections::HashMap<usize, DictionaryChunk>>,
    },
}

/// What a reader needs to start without reading the object: its footer and the dictionary's chunk
/// index `(first term, offset, length, crc32)`. The engine keeps it in the manifest (version 4 segments).
#[derive(Clone, Debug, PartialEq)]
pub struct TextHeader {
    /// The 72-byte footer.
    pub footer: Vec<u8>,
    /// Dictionary chunks in term order.
    pub chunks: Vec<(Vec<u8>, u64, u32, u32)>,
}
impl TextHeader {
    /// How many of `chunks` are dictionary bundles. Format 9 lists its subword chunks after them.
    pub fn dictionary_chunks(&self) -> usize {
        match self.footer.get(8..12) {
            Some(v) if v == VERSION_SUBWORD.to_le_bytes().as_slice() => {
                self.footer.get(60..64).map_or(self.chunks.len(), |n| {
                    (u32::from_le_bytes(n.try_into().unwrap()) as usize).min(self.chunks.len())
                })
            }
            _ => self.chunks.len(),
        }
    }
    /// Whether this header describes a layout the indexer leaves as written: formats 9 and 8, and format 7,
    /// which stay readable and which [`upgrade_segment`] returns unchanged. Anything else is
    /// rewritten by the upgrade. This must agree with `upgrade_segment`: a layout reported as not
    /// current that the upgrade returns unchanged is rewritten forever.
    pub fn is_current(&self) -> bool {
        [VERSION_COMPACT, VERSION_SLIM, VERSION_SUBWORD]
            .iter()
            .any(|v| self.footer.get(8..12) == Some(v.to_le_bytes().as_slice()))
    }
}

/// Upgrade format-4, format-5, or format-6 postings to format 9 without tokenizing documents.
/// Format-7, format-8, and format-9 bytes are returned unchanged (formats 7 and 8 stay readable). Formats 1–3 return `None`, so callers can rebuild
/// from their immutable document columns. The footer, lengths, and dictionary index are checked;
/// conversion also checks posting and phrase payloads. Unknown formats are errors.
pub fn upgrade_segment(bytes: Vec<u8>) -> io::Result<Option<Vec<u8>>> {
    let footer = checked_slice(&bytes, bytes.len().saturating_sub(FOOTER)..bytes.len())?;
    if footer.len() != FOOTER || &footer[..8] != MAGIC {
        return Err(invalid("text segment has no valid footer"));
    }
    verify(
        &footer[..FOOTER - 4],
        u32::from_le_bytes(footer[68..72].try_into().unwrap()),
    )?;
    let version = u32::from_le_bytes(footer[8..12].try_into().unwrap());
    match version {
        VERSION | VERSION_LAZY | VERSION_CHUNKED => Ok(None),
        VERSION_COLOCATED | VERSION_BUNDLED | VERSION_COMPRESSED | VERSION_COMPACT
        | VERSION_SLIM | VERSION_SUBWORD => {
            let _header = text_header(&bytes)?.ok_or_else(|| invalid("missing text header"))?;
            let lengths = u64::from_le_bytes(footer[32..40].try_into().unwrap()) as usize;
            let positions = u64::from_le_bytes(footer[40..48].try_into().unwrap()) as usize;
            let dictionary = u64::from_le_bytes(footer[48..56].try_into().unwrap()) as usize;
            if u32::from_le_bytes(footer[12..16].try_into().unwrap()) > 1
                || !(positions <= lengths
                    && lengths <= dictionary
                    && dictionary < bytes.len() - FOOTER)
            {
                return Err(invalid("invalid text segment offsets or flags"));
            }
            tokenizer_of(u32::from_le_bytes(footer[20..24].try_into().unwrap()))?;
            verify(
                checked_slice(&bytes, lengths..dictionary)?,
                u32::from_le_bytes(footer[56..60].try_into().unwrap()),
            )?;
            verify(
                checked_slice(&bytes, dictionary..bytes.len() - FOOTER)?,
                u32::from_le_bytes(footer[64..68].try_into().unwrap()),
            )?;
            if version >= VERSION_COMPACT {
                Ok(Some(bytes))
            } else {
                bundle::bundle(bytes, version >= VERSION_COMPRESSED).map(Some)
            }
        }
        _ => Err(invalid("unknown text segment format")),
    }
}
/// Size of the persisted subword index a segment would carry (Round TF2's measurement; not part of the API).
#[doc(hidden)]
pub fn subword_index_stats(bytes: &[u8]) -> io::Result<(usize, usize, usize, usize)> {
    let header = text_header(bytes)?.ok_or_else(|| invalid("missing text header"))?;
    let mut pairs = Vec::new();
    let mut compound = std::collections::BTreeSet::new();
    let count = header.dictionary_chunks();
    for (_, offset, len, _) in &header.chunks[..count] {
        let blob = Bytes::copy_from_slice(checked_slice(
            bytes,
            *offset as usize..*offset as usize + *len as usize,
        )?);
        let map = SegmentReader::decode_bundle(
            &blob,
            u32::from_le_bytes(header.footer[8..12].try_into().unwrap()) >= 8,
        )?;
        let mut stream = map.stream();
        while let Some((term, handle)) = stream.next() {
            let before = pairs.len();
            subword::compound_pairs(term, handle, &mut pairs);
            if pairs.len() > before {
                compound.insert(handle);
            }
        }
    }
    subword::normalize(&mut pairs);
    let chunks = subword::encode(&pairs)?;
    let encoded: usize = chunks.iter().map(|(_, b)| b.len()).sum();
    let fences: usize = chunks.iter().map(|(f, _)| f.len() + 20).sum();
    Ok((compound.len(), pairs.len(), encoded + fences, chunks.len()))
}

/// The header of a finished version 4 to 9 segment (`None` for older versions).
pub fn text_header(bytes: &[u8]) -> io::Result<Option<TextHeader>> {
    if bytes.len() < FOOTER {
        return Err(invalid("text segment has no footer"));
    }
    let footer = &bytes[bytes.len() - FOOTER..];
    let mut c = Cursor::new(footer);
    if c.take(8)? != MAGIC {
        return Err(invalid("unknown text segment format"));
    }
    if !matches!(
        c.u32()?,
        VERSION_COLOCATED
            | VERSION_BUNDLED
            | VERSION_COMPRESSED
            | VERSION_COMPACT
            | VERSION_SLIM
            | VERSION_SUBWORD
    ) {
        return Ok(None);
    }
    let mut c = Cursor::new(&footer[32..]);
    let (lengths_offset, metadata_offset, dictionary_offset) = (c.u64()?, c.u64()?, c.u64()?);
    let index = checked_slice(bytes, dictionary_offset as usize..bytes.len() - FOOTER)?;
    let version = u32::from_le_bytes(footer[8..12].try_into().unwrap());
    let dictionary_count = u32::from_le_bytes(footer[60..64].try_into().unwrap());
    let (entries, subwords) = parse_index_region(
        index,
        version,
        dictionary_count,
        metadata_offset,
        lengths_offset,
    )?;
    Ok(Some(TextHeader {
        footer: footer.to_vec(),
        chunks: entries
            .into_iter()
            .chain(subwords)
            .map(|e| (e.first, e.offset, e.len, e.crc))
            .collect(),
    }))
}

/// An immutable segment. Opening reads the last 64 KiB, then any missing index
/// metadata in one additional read (version 2: just the lengths and dictionary, about
/// 20 bytes per distinct term, with each term's block directory read when a query needs it).
/// Posting payloads and phrase positions stay lazy.
pub struct SegmentReader {
    source: Arc<dyn RangeRead>,
    dictionary: Dictionary,
    terms: Terms,
    /// Per-row lengths: set at open, or read on demand (`ensure_lengths`) for a reader opened from a header.
    lengths: std::sync::OnceLock<Vec<u32>>,
    docs: u32,
    /// Where the packed lengths are, for a reader opened from a header: offset, end, and checksum.
    lazy_lengths: Option<(u64, u64, u32)>,
    total_tokens: u64,
    positions: bool,
    tokenizer: Tokenizer,
    /// End of the posting and position payloads.
    postings_end: u64,
    /// Version 4: each term's record is followed by its blocks (`SMALL_BLOCKS` and fewer are read with it).
    colocated: bool,
    bundled: bool,
    compressed_positions: bool,
    compact: bool,
    /// Format 8: records and short postings are covered by the bundle checksum alone.
    slim: bool,
    decoded: std::sync::Mutex<DecodedPostings>,
    /// Told the memo's charge as it grows and shrinks (set once by the owning cache).
    memo_charge: std::sync::OnceLock<Arc<dyn Fn(u64) + Send + Sync>>,
    /// Compound terms by subword, built on the first boolean token query (memory-only).
    subwords: SubwordIndex,
    saturation: std::sync::Mutex<Option<Arc<Saturation>>>,
    /// Boost layouts by source and attribute. They depend on the segment's rows alone, so
    /// changed corpus statistics (which replace `saturation`) leave them in place.
    boosts: std::sync::RwLock<std::collections::HashMap<Box<str>, Arc<crate::BoostLayout>>>,
    /// Window maxima were remembered since the last charge report (see `report_bounds`).
    bounds_dirty: std::sync::atomic::AtomicBool,
    /// Directly addressable frequencies of the dense terms this reader has seen often (memory-only).
    dense: std::sync::RwLock<BTreeMap<u64, Arc<DenseFrequencies>>>,
    dense_select: std::sync::Mutex<DenseSelection>,
    /// Handles of the terms looked up before, so a repeated term skips the dictionary: a query
    /// looks each of its terms up in every segment several times (a list search, then masked
    /// scores of the rows it found). Reset when it holds `LOOKUP_MEMO` terms.
    term_ids: std::sync::Mutex<std::collections::HashMap<Box<str>, Option<u64>>>,
}

fn check_block(
    b: &BlockMeta,
    docs: u32,
    previous: Option<u32>,
    postings_end: u64,
    positions: bool,
) -> io::Result<()> {
    if b.count == 0
        || b.count > BLOCK as u32
        || b.first > b.last
        || b.last >= docs
        || previous.is_some_and(|last| last >= b.first)
        || b.max_tf == 0
        || b.min_length == 0
        || b.size == 0
        || b.size > 1275
        || b.offset
            .checked_add(b.size as u64)
            .is_none_or(|end| end > postings_end)
        || b.positions
            .checked_add(b.positions_size as u64)
            .is_none_or(|end| end > postings_end)
        || (!positions && b.positions_size != 0)
    {
        return Err(invalid("invalid posting block metadata"));
    }
    Ok(())
}

impl SegmentReader {
    fn saturation(&self, stats: &CorpusStats, params: &FtsParams) -> Arc<Saturation> {
        let mut memo = self.saturation.lock().unwrap();
        if let Some(table) = memo.as_ref().filter(|table| table.matches(stats, params)) {
            return table.clone();
        }
        let table = Arc::new(Saturation::new(stats, params));
        *memo = Some(table.clone());
        table
    }

    /// Slice already fetched dictionary bundles before consulting the backend. This
    /// also works for uncached range readers, and keeps short postings query-local.
    async fn read_ranges(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        if self.slim {
            return self.read_slim_ranges(ranges).await;
        }
        let mut out = vec![Bytes::new(); ranges.len()];
        let mut missing = Vec::new();
        let mut slots = Vec::new();
        {
            let memo = match &self.dictionary {
                Dictionary::Chunked { memo, .. } if self.bundled => Some(memo.lock().unwrap()),
                _ => None,
            };
            for (i, range) in ranges.into_iter().enumerate() {
                let found = memo.as_ref().and_then(|memo| {
                    let Dictionary::Chunked { entries, .. } = &self.dictionary else {
                        return None;
                    };
                    let chunk = entries
                        .partition_point(|e| e.offset <= range.start)
                        .checked_sub(1)
                        .and_then(|i| memo.get(&i));
                    if let Some(chunk) =
                        chunk.filter(|chunk| range.end <= chunk.offset + chunk.bytes.len() as u64)
                    {
                        return Some(chunk.bytes.slice(
                            (range.start - chunk.offset) as usize
                                ..(range.end - chunk.offset) as usize,
                        ));
                    }
                    None
                });
                if let Some(bytes) = found {
                    out[i] = bytes;
                } else {
                    slots.push(i);
                    missing.push(range);
                }
            }
        }
        if !missing.is_empty() {
            let values = self.source.read_batch(missing).await?;
            if values.len() != slots.len() {
                return Err(invalid("invalid range batch"));
            }
            for (slot, value) in slots.into_iter().zip(values) {
                out[slot] = value;
            }
        }
        Ok(out)
    }

    /// Format 8: a short term's postings have no checksum of their own, so a range inside the
    /// dictionary region is only ever served from a bundle that passed its CRC. Other ranges
    /// (long-term postings) come from the backend, and their blocks carry their own CRCs.
    async fn read_slim_ranges(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        let Dictionary::Chunked { entries, .. } = &self.dictionary else {
            return Err(invalid("slim dictionary missing"));
        };
        let start = entries.first().map_or(u64::MAX, |e| e.offset);
        let mut out = vec![Bytes::new(); ranges.len()];
        let (mut plain, mut plain_slots) = (Vec::new(), Vec::new());
        let mut missing = Vec::new();
        {
            // Resident bundles first: a warm query takes this path for every short-term block.
            let Dictionary::Chunked { memo, .. } = &self.dictionary else {
                unreachable!()
            };
            let memo = memo.lock().unwrap();
            for (i, range) in ranges.into_iter().enumerate() {
                if range.start < start {
                    if range.end > start {
                        return Err(invalid("posting range crosses into the dictionary"));
                    }
                    plain_slots.push(i);
                    plain.push(range);
                    continue;
                }
                let chunk = entries
                    .partition_point(|e| e.offset <= range.start)
                    .checked_sub(1)
                    .ok_or_else(|| invalid("posting range outside the dictionary"))?;
                let base = entries[chunk].offset;
                if range.end > base + u64::from(entries[chunk].len) {
                    return Err(invalid("posting range outside its bundle"));
                }
                match memo.get(&chunk) {
                    Some(bundle) => {
                        out[i] = bundle
                            .bytes
                            .slice((range.start - base) as usize..(range.end - base) as usize)
                    }
                    None => missing.push((i, chunk, range)),
                }
            }
        }
        if !missing.is_empty() {
            let wanted: Vec<usize> = missing.iter().map(|m| m.1).collect();
            let chunks = self.chunks(&wanted).await?;
            for ((slot, chunk, range), bundle) in missing.into_iter().zip(chunks) {
                let base = entries[chunk].offset;
                out[slot] = bundle
                    .bytes
                    .slice((range.start - base) as usize..(range.end - base) as usize);
            }
        }
        if !plain.is_empty() {
            let values = self.source.read_batch(plain).await?;
            if values.len() != plain_slots.len() {
                return Err(invalid("invalid range batch"));
            }
            for (slot, value) in plain_slots.into_iter().zip(values) {
                out[slot] = value;
            }
        }
        Ok(out)
    }

    /// The FST of a dictionary bundle. Formats 5 to 7 start with the FST length and its reservation;
    /// format 8 adds the bundle's base position offset after them.
    fn decode_bundle(bytes: &Bytes, slim: bool) -> io::Result<fst::Map<Bytes>> {
        let header = if slim { 16 } else { 8 };
        let mut c = Cursor::new(bytes);
        let len = c.u32()? as usize;
        let reserve = c.u32()? as usize;
        if len > reserve {
            return Err(invalid("invalid dictionary reservation"));
        }
        c.take(header - 8 + reserve)?;
        fst::Map::new(bytes.slice(header..header + len)).map_err(|e| invalid(&e.to_string()))
    }

    /// Open and validate the footer, dictionary, and document lengths (and, for version-1
    /// segments, the whole block directory).
    pub async fn open(source: Arc<dyn RangeRead>) -> io::Result<Self> {
        let len = source.len();
        if len < FOOTER as u64 {
            return Err(invalid("text segment has no footer"));
        }
        let tail_start = len.saturating_sub(TAIL);
        let tail = read_exact(&*source, tail_start..len).await?;
        let raw_footer = &tail[tail.len() - FOOTER..];
        let mut c = Cursor::new(raw_footer);
        if c.take(8)? != MAGIC {
            return Err(invalid("unknown text segment format"));
        }
        let version = c.u32()?;
        if version != VERSION
            && version != VERSION_LAZY
            && version != VERSION_CHUNKED
            && version != VERSION_COLOCATED
            && version != VERSION_BUNDLED
            && version != VERSION_COMPRESSED
            && version != VERSION_COMPACT
            && version != VERSION_SLIM
            && version != VERSION_SUBWORD
        {
            return Err(invalid("unknown text segment format"));
        }
        let colocated = version >= VERSION_COLOCATED;
        let bundled = version >= VERSION_BUNDLED;
        let chunked = version == VERSION_CHUNKED || colocated;
        let lazy = version == VERSION_LAZY || chunked;
        let flags = c.u32()?;
        if flags > 1 {
            return Err(invalid("unknown text segment flags"));
        }
        let docs = c.u32()?;
        let tokenizer = match c.u32()? {
            0 => Tokenizer::WordV4,
            1 => Tokenizer::WordV3,
            2 => Tokenizer::WordV2,
            3 => Tokenizer::WordV1,
            4 => Tokenizer::WordV0,
            5 => Tokenizer::Whitespace,
            6 => Tokenizer::Smartcn,
            7 => Tokenizer::Kuromoji,
            8 => Tokenizer::Nori,
            9 => Tokenizer::PreTokenizedArray,
            _ => return Err(invalid("unknown field tokenizer")),
        };
        let total_tokens = c.u64()?;
        let lengths_offset = c.u64()?;
        let metadata_offset = c.u64()?;
        let dictionary_offset = c.u64()?;
        let lengths_crc = c.u32()?;
        let metadata_crc = c.u32()?;
        let dictionary_crc = c.u32()?;
        verify(&raw_footer[..FOOTER - 4], c.u32()?)?;
        let footer_start = len - FOOTER as u64;
        let ordered = if lazy {
            metadata_offset <= lengths_offset
                && lengths_offset <= dictionary_offset
                && dictionary_offset < footer_start
                && (chunked || dictionary_offset - lengths_offset == docs as u64 * 4)
        } else {
            lengths_offset <= metadata_offset
                && metadata_offset <= dictionary_offset
                && dictionary_offset < footer_start
                && metadata_offset - lengths_offset == docs as u64 * 4
        };
        if !ordered {
            return Err(invalid("invalid text segment offsets"));
        }
        let index = if lengths_offset >= tail_start {
            tail.slice((lengths_offset - tail_start) as usize..tail.len() - FOOTER)
        } else {
            read_exact(&*source, lengths_offset..footer_start).await?
        };
        // Version 1 keeps `lengths | metadata | dictionary` contiguous. Version 2 keeps
        // `lengths | dictionary` here, with the term records earlier in the file.
        let (lengths_end, dict_start) = if lazy {
            let end = (dictionary_offset - lengths_offset) as usize;
            (end, end)
        } else {
            (
                (metadata_offset - lengths_offset) as usize,
                (dictionary_offset - lengths_offset) as usize,
            )
        };
        verify(&index[..lengths_end], lengths_crc)?;
        if !lazy {
            verify(&index[lengths_end..dict_start], metadata_crc)?;
        }
        verify(&index[dict_start..], dictionary_crc)?;
        let lengths: Vec<u32> = if chunked {
            decode_lengths(&index[..lengths_end], docs as usize)?
        } else {
            index[..lengths_end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|n| u32::from_le_bytes(*n))
                .collect()
        };
        if lengths.iter().map(|&n| n as u64).sum::<u64>() != total_tokens {
            return Err(invalid("invalid document length sum"));
        }
        if chunked {
            let (entries, subwords) = parse_index_region(
                &index[dict_start..],
                version,
                metadata_crc,
                metadata_offset,
                lengths_offset,
            )?;
            return Ok(Self {
                source,
                dictionary: Dictionary::Chunked {
                    entries,
                    memo: Default::default(),
                },
                terms: Terms::Lazy {
                    start: if colocated { 0 } else { metadata_offset },
                    end: if colocated && !bundled {
                        metadata_offset
                    } else {
                        lengths_offset
                    },
                    memo: Default::default(),
                },
                lengths: lengths_cell(lengths),
                docs,
                lazy_lengths: None,
                total_tokens,
                positions: flags != 0,
                tokenizer,
                postings_end: if colocated {
                    lengths_offset
                } else {
                    metadata_offset
                },
                colocated,
                bundled,
                compressed_positions: version >= VERSION_COMPRESSED,
                compact: version >= VERSION_COMPACT,
                slim: version >= VERSION_SLIM,
                decoded: Default::default(),
                memo_charge: Default::default(),
                subwords: if version >= VERSION_SUBWORD {
                    SubwordIndex::stored(subwords)
                } else {
                    Default::default()
                },
                dense: Default::default(),
                dense_select: Default::default(),
                term_ids: Default::default(),
                saturation: Default::default(),
                boosts: Default::default(),
                bounds_dirty: Default::default(),
            });
        }
        let dictionary =
            fst::Map::new(index.slice(dict_start..)).map_err(|e| invalid(&e.to_string()))?;
        if lazy {
            return Ok(Self {
                source,
                dictionary: Dictionary::Whole(dictionary),
                terms: Terms::Lazy {
                    start: metadata_offset,
                    end: lengths_offset,
                    memo: Default::default(),
                },
                lengths: lengths_cell(lengths),
                docs,
                lazy_lengths: None,
                total_tokens,
                positions: flags != 0,
                tokenizer,
                postings_end: metadata_offset,
                colocated: false,
                bundled: false,
                compressed_positions: false,
                compact: false,
                slim: false,
                decoded: Default::default(),
                memo_charge: Default::default(),
                subwords: Default::default(),
                dense: Default::default(),
                dense_select: Default::default(),
                term_ids: Default::default(),
                saturation: Default::default(),
                boosts: Default::default(),
                bounds_dirty: Default::default(),
            });
        }
        let mut c = Cursor::new(&index[lengths_end..dict_start]);
        let count = c.u32()? as usize;
        if count != dictionary.len() || count > c.data.len() / 8 {
            return Err(invalid("invalid term count"));
        }
        let mut terms = Vec::with_capacity(count);
        for _ in 0..count {
            let df = c.u32()?;
            let block_count = c.u32()? as usize;
            if df == 0
                || df > docs
                || block_count != (df as usize).div_ceil(BLOCK)
                || block_count > c.data.len() / 52
            {
                return Err(invalid("invalid posting count"));
            }
            let mut blocks = Vec::with_capacity(block_count);
            let mut previous = None;
            let mut posting_count = 0u64;
            for _ in 0..block_count {
                let b = BlockMeta::decode(&mut c)?;
                check_block(&b, docs, previous, lengths_offset, flags != 0)?;
                previous = Some(b.last);
                posting_count += b.count as u64;
                blocks.push(b);
            }
            if posting_count != df as u64 {
                return Err(invalid("inconsistent document frequency"));
            }
            terms.push(Arc::new(TermMeta { df, blocks }));
        }
        if c.at != c.data.len() {
            return Err(invalid("trailing term metadata"));
        }
        let mut stream = dictionary.stream();
        let mut ordinal = 0;
        while let Some((term, id)) = stream.next() {
            if id != ordinal || std::str::from_utf8(term).is_err() {
                return Err(invalid("invalid term dictionary"));
            }
            ordinal += 1;
        }
        Ok(Self {
            source,
            dictionary: Dictionary::Whole(dictionary),
            terms: Terms::Eager(terms),
            lengths: lengths_cell(lengths),
            docs,
            lazy_lengths: None,
            total_tokens,
            positions: flags != 0,
            tokenizer,
            postings_end: lengths_offset,
            colocated: false,
            bundled: false,
            compressed_positions: false,
            compact: false,
            slim: false,
            decoded: Default::default(),
            memo_charge: Default::default(),
            subwords: Default::default(),
            dense: Default::default(),
            dense_select: Default::default(),
            term_ids: Default::default(),
            saturation: Default::default(),
            boosts: Default::default(),
            bounds_dirty: Default::default(),
        })
    }
    /// Document frequency recorded in a dictionary handle.
    fn handle_df(&self, handle: u64) -> u32 {
        match &self.terms {
            Terms::Eager(terms) => terms[handle as usize].df,
            Terms::Lazy { .. } => (handle & DF_MASK) as u32,
        }
    }
    /// Block directories for dictionary handles. Version 2 reads only the missing records,
    /// in one batched request, and memoizes them for later queries.
    async fn load(
        &self,
        handles: impl IntoIterator<Item = u64>,
    ) -> io::Result<BTreeMap<u64, Arc<TermMeta>>> {
        let mut out = BTreeMap::new();
        match &self.terms {
            Terms::Eager(terms) => {
                for h in handles {
                    out.insert(h, terms[h as usize].clone());
                }
            }
            Terms::Lazy { start, end, memo } => {
                let mut missing = Vec::new();
                {
                    let memo = memo.lock().unwrap();
                    for h in handles {
                        match memo.get(&h) {
                            Some(meta) => {
                                out.insert(h, meta.clone());
                            }
                            None => missing.push(h),
                        }
                    }
                }
                missing.sort_unstable();
                missing.dedup();
                if missing.is_empty() {
                    return Ok(out);
                }
                if self.compact {
                    let decoded = self.compact_records(&missing).await?;
                    let mut memo = memo.lock().unwrap();
                    if memo.len() + decoded.len() > MEMO_TERMS {
                        memo.clear();
                    }
                    for (h, meta) in missing.into_iter().zip(decoded) {
                        memo.insert(h, meta.clone());
                        out.insert(h, meta);
                    }
                    return Ok(out);
                }
                let docs = self.num_docs();
                let mut ranges = Vec::with_capacity(missing.len());
                for &h in &missing {
                    let df = (h & DF_MASK) as usize;
                    let begin = start
                        .checked_add(h >> DF_BITS)
                        .ok_or_else(|| invalid("invalid term record"))?;
                    let size = RECORD_HEADER + BLOCK_META * df.div_ceil(BLOCK) + 4;
                    if df == 0 || begin + size as u64 > *end {
                        return Err(invalid("invalid term record"));
                    }
                    // A short term's blocks follow its record: read them in the same request, so
                    // the block cache holds the postings by the time a query asks for them.
                    let blocks = df.div_ceil(BLOCK);
                    let extra = if self.colocated && !self.bundled && blocks <= SMALL_BLOCKS {
                        blocks * MAX_BLOCK_BYTES
                    } else {
                        0
                    };
                    ranges.push(begin..(begin + (size + extra) as u64).min(*end));
                }
                let values = self.read_ranges(ranges.clone()).await?;
                if values.len() != ranges.len() {
                    return Err(invalid("invalid term record batch"));
                }
                let mut decoded = Vec::with_capacity(missing.len());
                for ((&h, range), bytes) in missing.iter().zip(&ranges).zip(values) {
                    if bytes.len() as u64 != range.end - range.start {
                        return Err(invalid("short term record"));
                    }
                    let size =
                        RECORD_HEADER + BLOCK_META * ((h & DF_MASK) as usize).div_ceil(BLOCK) + 4;
                    let bytes = &bytes[..size];
                    let body = &bytes[..size - 4];
                    verify(
                        body,
                        u32::from_le_bytes(bytes[size - 4..].try_into().unwrap()),
                    )?;
                    let mut c = Cursor::new(body);
                    let df = c.u32()?;
                    let count = c.u32()? as usize;
                    if df as u64 != h & DF_MASK || count != (df as usize).div_ceil(BLOCK) {
                        return Err(invalid("invalid posting count"));
                    }
                    let mut blocks = Vec::with_capacity(count);
                    let (mut previous, mut total) = (None, 0u64);
                    for _ in 0..count {
                        let b = BlockMeta::decode(&mut c)?;
                        check_block(&b, docs, previous, self.postings_end, self.positions)?;
                        previous = Some(b.last);
                        total += b.count as u64;
                        blocks.push(b);
                    }
                    if total != df as u64 || c.at != c.data.len() {
                        return Err(invalid("inconsistent document frequency"));
                    }
                    decoded.push((h, Arc::new(TermMeta { df, blocks })));
                }
                let mut memo = memo.lock().unwrap();
                if memo.len() + decoded.len() > MEMO_TERMS {
                    memo.clear();
                }
                for (h, meta) in decoded {
                    memo.insert(h, meta.clone());
                    out.insert(h, meta);
                }
            }
        }
        Ok(out)
    }
    /// Conservative cache charge for lengths, term metadata, dictionary bundles,
    /// (the decoded-posting memo is charged as it grows, through `set_memo_charge`). A whole legacy FST's backing bytes
    /// are charged separately by the caller. Lazy lengths are charged before loading.
    pub fn resident_bytes(&self) -> u64 {
        const MALLOC_OVERHEAD: usize = 16;
        let terms = match &self.terms {
            Terms::Eager(terms) => {
                let blocks: usize = terms
                    .iter()
                    .map(|t| {
                        t.blocks.capacity() * std::mem::size_of::<BlockMeta>() + MALLOC_OVERHEAD
                    })
                    .sum();
                terms.capacity() * std::mem::size_of::<Arc<TermMeta>>() + blocks
            }
            // Memoized records are bounded by `MEMO_TERMS`; count a typical small term each.
            Terms::Lazy { .. } => MEMO_TERMS * 128,
        };
        let dictionary = match &self.dictionary {
            Dictionary::Whole(_) => 0,
            // Charge the largest possible resident bundles and their alias tables.
            Dictionary::Chunked { entries, .. } => {
                let mut sizes: Vec<_> = entries.iter().map(|e| e.len as usize).collect();
                sizes.sort_unstable_by(|a, b| b.cmp(a));
                entries.iter().map(|e| e.first.len() + 48).sum::<usize>()
                    + sizes.into_iter().take(MEMO_CHUNKS).sum::<usize>()
            }
        };
        (terms + dictionary + self.docs as usize * 4 + Saturation::TABLE_BYTES) as u64
    }
    /// Compact window maxima cached now (a diagnostic, which tests use to check that the
    /// prefilter admitted them).
    #[doc(hidden)]
    pub fn compact_entries(&self) -> usize {
        self.saturation
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |saturation| saturation.compact_entries())
    }
    /// Dense terms with a resident frequency array, and the bytes those arrays hold.
    pub fn dense_arrays(&self) -> (usize, usize) {
        let dense = self.dense.read().unwrap();
        (dense.len(), dense.values().map(|v| v.bytes()).sum())
    }
    /// Count this query's use of each dense term, and build the arrays that have earned one.
    ///
    /// Rule (no training workload, no setting): a term whose document frequency is above the
    /// sparse threshold is "dense". Serving it from the posting memo costs a decode of the frames
    /// each query touches, and building its array costs one decode of the whole list, so the array
    /// is built when the term is seen for the `DENSE_USES`th time (rent twice, then buy). At most
    /// `MAX_DENSE_TERMS` arrays per reader, and their bytes plus the posting memo's charge fit in
    /// the reader's pool budget; a term that does not fit stays on the posting path. The
    /// arrays are charged to the owning cache through the memo's charge hook, and are dropped with
    /// the reader. Terms used only as prefix expansions are never counted.
    async fn earn_dense(
        &self,
        selections: &BTreeMap<u64, (u32, bool, u64)>,
        metas: &BTreeMap<u64, Arc<TermMeta>>,
    ) -> io::Result<()> {
        let mut earned = Vec::new();
        {
            let mut select = self.dense_select.lock().unwrap();
            let budget = self.decoded.lock().unwrap().limit;
            for (&id, &(qf, _, _)) in selections {
                let meta = &metas[&id];
                if qf == 0 || self.sparse_term(meta.df) {
                    continue;
                }
                let uses = select.uses.entry(id).or_default();
                *uses = uses.saturating_add(1);
                if *uses != DENSE_USES {
                    continue;
                }
                let cost = DenseFrequencies::reserve(self.docs as usize);
                if select.terms < MAX_DENSE_TERMS && select.bytes + cost <= budget {
                    select.terms += 1;
                    select.bytes += cost;
                    earned.push(id);
                }
            }
        }
        for id in earned {
            let built = self.build_dense(&metas[&id]).await;
            let mut select = self.dense_select.lock().unwrap();
            match built {
                Ok(dense) => {
                    let cost = DenseFrequencies::reserve(self.docs as usize);
                    select.bytes = select.bytes - cost + dense.bytes();
                    self.dense.write().unwrap().insert(id, Arc::new(dense));
                }
                Err(e) => {
                    select.terms -= 1;
                    select.bytes -= DenseFrequencies::reserve(self.docs as usize);
                    return Err(e);
                }
            }
            let arrays = select.bytes;
            drop(select);
            let mut memo = self.decoded.lock().unwrap();
            memo.arrays = arrays;
            let charge = memo.charge();
            memo.reported = charge;
            drop(memo);
            if let Some(hook) = self.memo_charge.get() {
                hook(charge);
            }
        }
        Ok(())
    }
    /// Decode a term's whole list (all blocks in one batched read) into a raw frequency array.
    /// The decode bypasses the posting memo: the array replaces those frames.
    async fn build_dense(&self, meta: &TermMeta) -> io::Result<DenseFrequencies> {
        self.ensure_lengths().await?;
        let mut values = vec![0u8; self.docs as usize];
        let mut overflow = Vec::new();
        let mut fill = |postings: &mut dyn Iterator<Item = (u32, u32)>| {
            for (row, tf) in postings {
                values[row as usize] = tf.min(u32::from(u8::MAX)) as u8;
                if tf >= u32::from(u8::MAX) {
                    overflow.push((row, tf));
                }
            }
        };
        // Frames the memo already decoded need no read; the rest come in one batched read.
        let cached: Vec<_> = {
            let mut memo = self.decoded.lock().unwrap();
            meta.blocks.iter().map(|b| memo.get(b.offset)).collect()
        };
        let mut missing = Vec::new();
        for (block, hit) in meta.blocks.iter().zip(&cached) {
            match hit {
                Some(postings) => fill(&mut postings.iter().copied()),
                None => missing.push(block),
            }
        }
        let ranges = missing
            .iter()
            .map(|b| b.offset..b.offset + u64::from(b.size))
            .collect();
        let raws = self.read_ranges(ranges).await?;
        for (block, raw) in missing.into_iter().zip(raws) {
            fill(&mut self.decode_posting_entries(block, &raw)?.into_iter());
        }
        // The memo's blocks fill first, then the read ones, so rows arrive out of order and
        // `get` binary-searches this list.
        overflow.sort_unstable_by_key(|&(row, _)| row);
        let mut dense = DenseFrequencies {
            values: values.into(),
            overflow: overflow.into(),
            frontier_start: Default::default(),
            frontier: Default::default(),
            bounds: Default::default(),
        };
        dense.frontiers(self.lens());
        Ok(dense)
    }

    /// Bound each decoded-posting pool (sparse and dense) to `limit` bytes, and report the memo's
    /// actual charge to `charge` as it grows and shrinks, so the owning cache pays for what is
    /// resident rather than for a flat worst case. Takes effect once; later calls do nothing.
    pub fn set_memo_charge(&self, limit: usize, charge: Arc<dyn Fn(u64) + Send + Sync>) {
        if self.memo_charge.set(charge).is_ok() {
            self.decoded.lock().unwrap().limit = limit;
        }
    }
    /// The decoded lengths. Callers that read postings or score call `ensure_lengths` first.
    fn lens(&self) -> &[u32] {
        self.lengths.get().map_or(&[], Vec::as_slice)
    }
    /// Read the per-row lengths of a reader opened from a header (a no-op after the first call).
    pub async fn ensure_lengths(&self) -> io::Result<()> {
        if self.lengths.get().is_some() {
            return Ok(());
        }
        let Some((offset, end, crc)) = self.lazy_lengths else {
            return Err(invalid("missing document lengths"));
        };
        let bytes = read_exact(&*self.source, offset..end).await?;
        verify(&bytes, crc)?;
        let lengths = decode_lengths(&bytes, self.docs as usize)?;
        let sum: u64 = lengths.iter().map(|&n| n as u64).sum();
        if sum != self.total_tokens {
            return Err(invalid("invalid document length sum"));
        }
        let _ = self.lengths.set(lengths);
        Ok(())
    }
    /// Open from a header kept elsewhere (the manifest), without reading the object: the footer
    /// and the dictionary's chunk index. Document lengths load on first use. Versions 4,
    /// 5, 6, and 7 have headers.
    pub fn open_with_header(source: Arc<dyn RangeRead>, header: &TextHeader) -> io::Result<Self> {
        let len = source.len();
        if header.footer.len() != FOOTER || len < FOOTER as u64 {
            return Err(invalid("invalid text header"));
        }
        let raw = &header.footer[..];
        let mut c = Cursor::new(raw);
        if c.take(8)? != MAGIC {
            return Err(invalid("unknown text segment format"));
        }
        let version = c.u32()?;
        if !matches!(
            version,
            VERSION_COLOCATED
                | VERSION_BUNDLED
                | VERSION_COMPRESSED
                | VERSION_COMPACT
                | VERSION_SLIM
                | VERSION_SUBWORD
        ) {
            return Err(invalid("unknown text segment format"));
        }
        let flags = c.u32()?;
        let docs = c.u32()?;
        let tokenizer = tokenizer_of(c.u32()?)?;
        let total_tokens = c.u64()?;
        let lengths_offset = c.u64()?;
        let metadata_offset = c.u64()?;
        let dictionary_offset = c.u64()?;
        let lengths_crc = c.u32()?;
        let dictionary_count = c.u32()? as usize;
        let _dictionary_crc = c.u32()?;
        verify(&raw[..FOOTER - 4], c.u32()?)?;
        if flags > 1
            || !(metadata_offset <= lengths_offset
                && lengths_offset <= dictionary_offset
                && dictionary_offset < len - FOOTER as u64)
        {
            return Err(invalid("invalid text segment offsets"));
        }
        // Format 9 lists its subword chunks after the dictionary's, and the footer counts the first part.
        let split = if version >= VERSION_SUBWORD {
            if dictionary_count > header.chunks.len() {
                return Err(invalid("invalid text header"));
            }
            dictionary_count
        } else {
            header.chunks.len()
        };
        let entries_of = |chunks: &[(Vec<u8>, u64, u32, u32)]| -> io::Result<Vec<ChunkEntry>> {
            let mut entries: Vec<ChunkEntry> = Vec::with_capacity(chunks.len());
            for (first, offset, length, crc) in chunks {
                if *offset < metadata_offset
                    || offset
                        .checked_add(*length as u64)
                        .is_none_or(|end| end > lengths_offset)
                    || entries.last().is_some_and(|p| p.first >= *first)
                {
                    return Err(invalid("invalid dictionary chunk"));
                }
                entries.push(ChunkEntry {
                    first: first.clone(),
                    offset: *offset,
                    len: *length,
                    crc: *crc,
                });
            }
            Ok(entries)
        };
        let entries = entries_of(&header.chunks[..split])?;
        let subwords = entries_of(&header.chunks[split..])?;
        Ok(Self {
            source,
            dictionary: Dictionary::Chunked {
                entries,
                memo: Default::default(),
            },
            terms: Terms::Lazy {
                start: 0,
                end: if version >= VERSION_BUNDLED {
                    lengths_offset
                } else {
                    metadata_offset
                },
                memo: Default::default(),
            },
            lengths: std::sync::OnceLock::new(),
            docs,
            lazy_lengths: Some((lengths_offset, dictionary_offset, lengths_crc)),
            total_tokens,
            positions: flags != 0,
            tokenizer,
            postings_end: lengths_offset,
            colocated: true,
            bundled: version >= VERSION_BUNDLED,
            compressed_positions: version >= VERSION_COMPRESSED,
            compact: version >= VERSION_COMPACT,
            slim: version >= VERSION_SLIM,
            decoded: Default::default(),
            memo_charge: Default::default(),
            subwords: if version >= VERSION_SUBWORD {
                SubwordIndex::stored(subwords)
            } else {
                Default::default()
            },
            dense: Default::default(),
            dense_select: Default::default(),
            term_ids: Default::default(),
            saturation: Default::default(),
            boosts: Default::default(),
            bounds_dirty: Default::default(),
        })
    }
    /// Number of segment rows, including empty or missing fields.
    pub fn num_docs(&self) -> u32 {
        self.docs
    }
    /// Per-row normalization lengths. Present fields have a minimum of one;
    /// missing fields have length zero.
    pub fn doc_lengths(&self) -> &[u32] {
        self.lens()
    }
    /// Count rows containing each exact term within a segment-local row mask.
    /// Counts follow the input order, including repeated and absent terms. No
    /// prefix expansion or boolean subword matching is applied.
    ///
    /// Only blocks intersecting the mask are read, without positions. Within
    /// each block, intersection walks the smaller of the mask and the postings.
    /// A row outside this segment returns an error.
    pub async fn document_frequencies(
        &self,
        terms: &[&str],
        rows: &RoaringBitmap,
    ) -> io::Result<Vec<u64>> {
        if rows.max().is_some_and(|row| row >= self.docs) {
            return Err(input("statistics row outside segment"));
        }
        if rows.is_empty() || terms.is_empty() {
            return Ok(vec![0; terms.len()]);
        }
        let handles = self.lookup(terms).await?;
        // A complete mask needs only the frequencies already in the dictionary.
        if rows.len() == u64::from(self.docs) {
            return Ok(handles
                .iter()
                .map(|h| h.map_or(0, |h| u64::from(self.handle_df(h))))
                .collect());
        }
        let metas = self.load(handles.iter().flatten().copied()).await?;
        let mut counts = BTreeMap::<u64, u64>::new();
        let mut missing = Vec::new();
        {
            let mut decoded = self.decoded.lock().unwrap();
            for (&handle, meta) in &metas {
                let count = counts.entry(handle).or_default();
                for block in &meta.blocks {
                    let selected = rows.range_cardinality(block.first..=block.last);
                    if selected == 0 {
                        continue;
                    }
                    let span = u64::from(block.last) - u64::from(block.first) + 1;
                    if selected == span {
                        *count += u64::from(block.count);
                    } else if u64::from(block.count) == span {
                        // A gap-free block contains every selected row, even
                        // for a ubiquitous term and a very sparse mask.
                        *count += selected;
                    } else if let Some(postings) = decoded.get(block.offset) {
                        *count += masked_count(&postings, block, rows, selected);
                    } else {
                        missing.push((handle, meta.df, block, selected));
                    }
                }
            }
        }
        if !missing.is_empty() {
            self.ensure_lengths().await?;
            let ranges = missing
                .iter()
                .map(|(_, _, block, _)| block.offset..block.offset + u64::from(block.size))
                .collect();
            let values = self.read_ranges(ranges).await?;
            if values.len() != missing.len() {
                return Err(invalid("invalid statistics posting batch"));
            }
            for ((handle, df, block, selected), bytes) in missing.into_iter().zip(values) {
                let postings = self.decode_postings(block, &bytes, df)?;
                *counts.entry(handle).or_default() +=
                    masked_count(&postings, block, rows, selected);
            }
        }
        Ok(handles
            .iter()
            .map(|h| h.map_or(0, |h| counts[&h]))
            .collect())
    }
    /// Per-segment statistics for the engine's namespace-wide aggregation. Reads the whole
    /// dictionary (every chunk, for version 3 segments).
    pub async fn stats(&self) -> io::Result<CorpusStats> {
        self.ensure_lengths().await?;
        let present = self.lens().iter().filter(|&&n| n > 0).count() as u64;
        let mut stats = CorpusStats {
            total_docs: present,
            average_doc_length: if present == 0 {
                0.0
            } else {
                self.total_tokens as f64 / present as f64
            },
            ..CorpusStats::default()
        };
        for (term, id) in self.all_terms().await? {
            stats.document_frequencies.insert(
                String::from_utf8(term).map_err(|e| invalid(&e.to_string()))?,
                self.handle_df(id) as u64,
            );
        }
        Ok(stats)
    }
    /// Decoded chunks, fetched in one batch for those the memo lacks.
    async fn chunks(&self, wanted: &[usize]) -> io::Result<Vec<DictionaryChunk>> {
        let Dictionary::Chunked { entries, memo } = &self.dictionary else {
            return Ok(Vec::new());
        };
        let mut have: BTreeMap<usize, DictionaryChunk> = BTreeMap::new();
        let mut missing = Vec::new();
        {
            let memo = memo.lock().unwrap();
            for &c in wanted {
                match memo.get(&c) {
                    Some(map) => {
                        have.insert(c, map.clone());
                    }
                    None => missing.push(c),
                }
            }
        }
        missing.sort_unstable();
        missing.dedup();
        if !missing.is_empty() {
            let ranges = missing
                .iter()
                .map(|&c| entries[c].offset..entries[c].offset + entries[c].len as u64)
                .collect::<Vec<_>>();
            let values = self.source.read_batch(ranges).await?;
            if values.len() != missing.len() {
                return Err(invalid("invalid dictionary batch"));
            }
            let mut decoded = Vec::new();
            for (&c, bytes) in missing.iter().zip(values) {
                if bytes.len() != entries[c].len as usize {
                    return Err(invalid("short dictionary chunk"));
                }
                verify(&bytes, entries[c].crc)?;
                let map = if self.bundled {
                    Self::decode_bundle(&bytes, self.slim)?
                } else {
                    fst::Map::new(bytes.clone()).map_err(|e| invalid(&e.to_string()))?
                };
                decoded.push((
                    c,
                    DictionaryChunk {
                        map,
                        bytes,
                        offset: entries[c].offset,
                    },
                ));
            }
            let mut memo = memo.lock().unwrap();
            if memo.len() + decoded.len() > MEMO_CHUNKS {
                memo.clear();
            }
            for (c, map) in decoded {
                have.insert(c, map.clone());
                memo.insert(c, map);
            }
            while memo.len() > MEMO_CHUNKS {
                let key = *memo.keys().next().expect("nonempty chunk memo");
                memo.remove(&key);
            }
        }
        Ok(wanted.iter().map(|c| have[c].clone()).collect())
    }
    /// Dictionary handles of exact terms, reading only the chunks that hold them.
    async fn lookup(&self, texts: &[&str]) -> io::Result<Vec<Option<u64>>> {
        let known: Vec<Option<Option<u64>>> = {
            let memo = self.term_ids.lock().unwrap();
            texts.iter().map(|t| memo.get(*t).copied()).collect()
        };
        if known.iter().all(Option::is_some) {
            return Ok(known.into_iter().flatten().collect());
        }
        let found = self.lookup_dictionary(texts).await?;
        let mut memo = self.term_ids.lock().unwrap();
        if texts.len() > LOOKUP_MEMO {
            return Ok(found);
        }
        if memo.len() + texts.len() > LOOKUP_MEMO {
            memo.clear();
        }
        for (text, id) in texts.iter().zip(&found) {
            memo.insert((*text).into(), *id);
        }
        Ok(found)
    }
    async fn lookup_dictionary(&self, texts: &[&str]) -> io::Result<Vec<Option<u64>>> {
        match &self.dictionary {
            Dictionary::Whole(map) => Ok(texts.iter().map(|t| map.get(t)).collect()),
            Dictionary::Chunked { entries, .. } => {
                let at: Vec<Option<usize>> = texts
                    .iter()
                    .map(|t| {
                        entries
                            .partition_point(|e| e.first.as_slice() <= t.as_bytes())
                            .checked_sub(1)
                    })
                    .collect();
                let wanted: Vec<usize> = at.iter().flatten().copied().collect();
                let maps = self.chunks(&wanted).await?;
                let by_chunk: BTreeMap<usize, &fst::Map<Bytes>> = wanted
                    .iter()
                    .copied()
                    .zip(maps.iter().map(|chunk| &chunk.map))
                    .collect();
                Ok(texts
                    .iter()
                    .zip(at)
                    .map(|(t, c)| c.and_then(|c| by_chunk[&c].get(t)))
                    .collect())
            }
        }
    }
    async fn term(&self, text: &str) -> io::Result<Option<u64>> {
        Ok(self.lookup(&[text]).await?[0])
    }
    async fn prefix_terms(&self, prefix: &str) -> io::Result<Vec<u64>> {
        use fst::Automaton;
        let scan = |map: &fst::Map<Bytes>, out: &mut Vec<u64>| {
            let mut stream = map
                .search(fst::automaton::Str::new(prefix).starts_with())
                .into_stream();
            while let Some((_, id)) = stream.next() {
                out.push(id);
            }
        };
        let mut terms = Vec::new();
        match &self.dictionary {
            Dictionary::Whole(map) => scan(map, &mut terms),
            Dictionary::Chunked { entries, .. } if entries.is_empty() => {}
            Dictionary::Chunked { entries, .. } => {
                let first = entries
                    .partition_point(|e| e.first.as_slice() <= prefix.as_bytes())
                    .saturating_sub(1);
                let mut wanted = vec![first];
                wanted.extend(
                    (first + 1..entries.len())
                        .take_while(|&c| entries[c].first.starts_with(prefix.as_bytes())),
                );
                for map in self.chunks(&wanted).await? {
                    scan(&map.map, &mut terms);
                }
            }
        }
        Ok(terms)
    }
    /// Every term and handle (a scan: fetches every chunk of a version 3 dictionary).
    async fn all_terms(&self) -> io::Result<Vec<(Vec<u8>, u64)>> {
        let mut out = Vec::new();
        self.for_each_term(|term, id| out.push((term.to_vec(), id)))
            .await?;
        Ok(out)
    }
    /// Visit every term and handle without copying terms (the same scan as `all_terms`).
    async fn for_each_term(&self, mut visit: impl FnMut(&[u8], u64)) -> io::Result<()> {
        let mut collect = |map: &fst::Map<Bytes>| {
            let mut stream = map.stream();
            while let Some((term, id)) = stream.next() {
                visit(term, id);
            }
        };
        match &self.dictionary {
            Dictionary::Whole(map) => collect(map),
            Dictionary::Chunked { entries, .. } => {
                let all: Vec<usize> = (0..entries.len()).collect();
                for map in self.chunks(&all).await? {
                    collect(&map.map);
                }
            }
        }
        Ok(())
    }
    /// Whether an offset is inside the dictionary bundles (the end of the long postings and positions).
    fn in_bundle(&self, offset: u64) -> bool {
        matches!(&self.dictionary, Dictionary::Chunked { entries, .. }
            if entries.first().is_some_and(|e| offset >= e.offset))
    }
    fn sparse_term(&self, df: u32) -> bool {
        df as usize
            <= (self.docs as usize)
                .div_ceil(BLOCK)
                .saturating_mul(4)
                .max(SMALL_BLOCKS * BLOCK)
    }

    async fn postings(&self, b: &BlockMeta, df: u32) -> io::Result<Postings> {
        if let Some(postings) = self.decoded.lock().unwrap().get(b.offset) {
            return Ok(postings);
        }
        self.ensure_lengths().await?;
        let bytes = self
            .read_ranges(std::iter::once(b.offset..b.offset + b.size as u64).collect())
            .await?
            .remove(0);
        self.decode_postings(b, &bytes, df)
    }
    fn decode_posting_entries(&self, b: &BlockMeta, bytes: &[u8]) -> io::Result<Vec<(u32, u32)>> {
        if bytes.len() != b.size as usize {
            return Err(invalid("short posting block"));
        }
        // Format 8 short-term blocks sit in the dictionary region, which `read_slim_ranges` serves only
        // from CRC-verified bundles; a long term's blocks (and every older format's) carry their own CRC.
        if !self.slim || !self.in_bundle(b.offset) {
            verify(bytes, b.crc)?;
        }
        let out = if self.compact && b.count < BLOCK as u32 {
            let out = compact::decode_tail(bytes, b)?;
            let lengths = self.lens();
            for &(row, tf) in &out {
                if tf > lengths[row as usize] || lengths[row as usize] < b.min_length {
                    return Err(invalid("posting row out of bounds"));
                }
            }
            out
        } else {
            if bytes.len() < 2 {
                return Err(invalid("short posting block"));
            }
            let bits = bytes[0];
            let tf_bits = bytes[1];
            if bits > 32
                || tf_bits > 32
                || bytes.len() != 2 + 16 * (bits as usize + tf_bits as usize)
            {
                return Err(invalid("invalid packed posting size"));
            }
            let packer = BitPacker4x::new();
            let mut deltas = [0; BLOCK];
            let mut tfs = [0; BLOCK];
            let n = packer.decompress(&bytes[2..], &mut deltas, bits);
            packer.decompress(&bytes[2 + n..], &mut tfs, tf_bits);
            let mut row = b.first;
            let mut out = Vec::with_capacity(b.count as usize);
            let lengths = self.lens();
            for i in 0..b.count as usize {
                if (i == 0 && deltas[i] != 0)
                    || (i > 0 && deltas[i] == 0)
                    || tfs[i] == 0
                    || tfs[i] > b.max_tf
                {
                    return Err(invalid("invalid posting payload"));
                }
                row = row
                    .checked_add(deltas[i])
                    .ok_or_else(|| invalid("posting row overflow"))?;
                if row > b.last
                    || tfs[i] > lengths[row as usize]
                    || lengths[row as usize] < b.min_length
                {
                    return Err(invalid("posting row out of bounds"));
                }
                out.push((row, tfs[i]));
            }
            if row != b.last {
                return Err(invalid("invalid last posting row"));
            }
            out
        };
        Ok(out)
    }
    fn decode_postings(&self, b: &BlockMeta, bytes: &[u8], df: u32) -> io::Result<Postings> {
        let out: Postings = self.decode_posting_entries(b, bytes)?.into();
        let mut memo = self.decoded.lock().unwrap();
        if let Some(existing) = memo.get(b.offset) {
            return Ok(existing);
        }
        memo.insert(b.offset, out.clone(), !self.sparse_term(df));
        let report = memo.report();
        drop(memo);
        if let (Some(charge), Some(hook)) = (report, self.memo_charge.get()) {
            hook(charge);
        }
        Ok(out)
    }
    /// Posting payload ranges for exact terms and the final prefix expansion.
    /// Sorted, unique ranges exclude positions and blocks with no allowed rows.
    /// Planning reads the queried terms' block directories (version 2 segments) in one batch.
    pub async fn prefetch_plan(
        &self,
        query: &Query,
        allowed: Option<&RoaringBitmap>,
    ) -> io::Result<Vec<Range<u64>>> {
        let (_, ids) = futures::try_join!(self.ensure_lengths(), self.query_handles(query))?;
        let metas = self.load(ids.iter().copied()).await?;
        Ok(Self::plan_ranges(&ids, &metas, allowed))
    }
    async fn query_handles(&self, query: &Query) -> io::Result<std::collections::BTreeSet<u64>> {
        let terms: Vec<&str> = query.exact_terms().keys().copied().collect();
        let mut ids: std::collections::BTreeSet<u64> =
            self.lookup(&terms).await?.into_iter().flatten().collect();
        if let Some(prefix) = query.prefix() {
            ids.extend(self.prefix_terms(prefix).await?);
        }
        Ok(ids)
    }
    fn plan_ranges(
        ids: &std::collections::BTreeSet<u64>,
        metas: &BTreeMap<u64, Arc<TermMeta>>,
        allowed: Option<&RoaringBitmap>,
    ) -> Vec<Range<u64>> {
        let mut ranges: Vec<_> = ids
            .iter()
            .flat_map(|id| &metas[id].blocks)
            .filter(|b| allowed.is_none_or(|rows| rows.range(b.first..=b.last).next().is_some()))
            .map(|b| b.offset..b.offset + b.size as u64)
            .collect();
        ranges.sort_unstable_by_key(|range| range.start);
        ranges.dedup();
        ranges
    }
    /// Exact BM25 with block-max MaxScore and parallel posting reads. Promising
    /// windows establish a top-k threshold before the remaining competitive
    /// frames are fetched. Batch payloads stay available throughout scoring,
    /// including when the backend has no cache.
    pub async fn search_prefetched(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        k: usize,
        allowed: Option<&RoaringBitmap>,
    ) -> io::Result<Vec<SearchHit>> {
        self.search_internal(query, stats, params, k, allowed, SearchMode::Prefetched)
            .await
            .map(|(hits, _)| hits)
    }
    /// Contribute to a shared top-k query over disjoint live segments.
    ///
    /// This may return fewer than `k` hits when another segment has established
    /// a higher floor. Merge all readers' results before truncating to `k`.
    pub async fn search_prefetched_shared(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        allowed: Option<&RoaringBitmap>,
        threshold: &SearchThreshold,
    ) -> io::Result<Vec<SearchHit>> {
        self.search_internal(
            query,
            stats,
            params,
            threshold.k,
            allowed,
            SearchMode::Shared(threshold, Extra::Plain),
        )
        .await
        .map(|(hits, _)| hits)
    }
    /// [`Self::search_prefetched_shared`], also returning every window's score bound (`None` when
    /// the search ended without computing them; an empty vector means every window scores 0).
    pub async fn search_prefetched_shared_bounds(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        allowed: Option<&RoaringBitmap>,
        threshold: &SearchThreshold,
    ) -> io::Result<(Vec<SearchHit>, Option<Vec<f64>>)> {
        let (hits, metrics) = self
            .search_internal(
                query,
                stats,
                params,
                threshold.k,
                allowed,
                SearchMode::Shared(threshold, Extra::Bounds),
            )
            .await?;
        Ok((hits, metrics.bounded.then_some(metrics.window_bounds)))
    }
    /// [`Self::search_prefetched_shared`] skipping every window and row that `gate` rules out.
    pub async fn search_prefetched_gated(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        allowed: Option<&RoaringBitmap>,
        threshold: &SearchThreshold,
        gate: &WindowGate<'_>,
    ) -> io::Result<Vec<SearchHit>> {
        self.search_internal(
            query,
            stats,
            params,
            threshold.k,
            allowed,
            SearchMode::Shared(threshold, Extra::Gate(Gate::Plain(gate))),
        )
        .await
        .map(|(hits, _)| hits)
    }
    /// [`Self::search_prefetched_gated`], using each window's numeric boost ceiling.
    pub async fn search_prefetched_boost_gated(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        allowed: Option<&RoaringBitmap>,
        threshold: &SearchThreshold,
        gate: &BoostWindowGate<'_>,
    ) -> io::Result<Vec<SearchHit>> {
        self.search_internal(
            query,
            stats,
            params,
            threshold.k,
            allowed,
            SearchMode::Shared(threshold, Extra::Gate(Gate::Boost(gate))),
        )
        .await
        .map(|(hits, _)| hits)
    }
    /// Get or build one numeric attribute's boost layout.
    ///
    /// `source` names the immutable row codes (the key of the filters file they came from), and
    /// the layout is kept under `source` and `attribute`, so different codes never share one.
    /// On a miss, `values` supplies the codes' numeric values, with null ranked as zero.
    /// Every code must be a valid index into that array and less than `u16::MAX`.
    /// The layout depends only on the segment, so a change of corpus statistics keeps it.
    /// A reader holds at most [`crate::BoostLayout::MAX_BYTES`] of layouts, and `None` means
    /// this one did not fit.
    pub fn boost_layout(
        &self,
        source: &str,
        attribute: &str,
        codes: &[u16],
        values: impl FnOnce() -> Vec<f64>,
    ) -> Option<Arc<crate::BoostLayout>> {
        let rows = self.docs as usize;
        if codes.len() != rows {
            return None;
        }
        let key = format!("{source}:{attribute}");
        if let Some(layout) = self.boosts.read().unwrap().get(key.as_str()) {
            return Some(layout.clone());
        }
        let held: usize = self
            .boosts
            .read()
            .unwrap()
            .values()
            .map(|l| l.bytes())
            .sum();
        let values = values();
        if !crate::BoostLayout::fits(held, rows, rows.div_ceil(WINDOW), values.len()) {
            return None;
        }
        let layout = Arc::new(crate::BoostLayout::new(&key, codes, &values));
        let held = {
            let mut layouts = self.boosts.write().unwrap();
            if let Some(cached) = layouts.get(key.as_str()) {
                return Some(cached.clone());
            }
            let held: usize = layouts.values().map(|l| l.bytes()).sum();
            if held + layout.bytes() > crate::BoostLayout::MAX_BYTES {
                return None;
            }
            layouts.insert(key.into(), layout.clone());
            held + layout.bytes()
        };
        let report = {
            let mut memo = self.decoded.lock().unwrap();
            memo.layouts = held;
            memo.report()
        };
        if let (Some(charge), Some(hook)) = (report, self.memo_charge.get()) {
            hook(charge);
        }
        Some(layout)
    }
    /// Layout builds cached by this reader (a diagnostic for tests).
    #[doc(hidden)]
    pub fn boost_layouts_held(&self) -> usize {
        self.boosts.read().unwrap().len()
    }
    /// [`Self::search_prefetched_shared`] with an optional gate, also returning the counters
    /// (a diagnostic, which tests use to check that the compact prefilter pruned).
    #[doc(hidden)]
    pub async fn search_prefetched_shared_with_metrics(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        allowed: Option<&RoaringBitmap>,
        threshold: &SearchThreshold,
        gate: Option<&WindowGate<'_>>,
    ) -> io::Result<(Vec<SearchHit>, SearchMetrics)> {
        let extra = gate.map_or(Extra::Plain, |gate| Extra::Gate(Gate::Plain(gate)));
        self.search_internal(
            query,
            stats,
            params,
            threshold.k,
            allowed,
            SearchMode::Shared(threshold, extra),
        )
        .await
    }
    /// Batched, exact search with posting-read, scored-row, and pruning counters.
    pub async fn search_prefetched_with_metrics(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        k: usize,
        allowed: Option<&RoaringBitmap>,
    ) -> io::Result<(Vec<SearchHit>, SearchMetrics)> {
        self.search_internal(query, stats, params, k, allowed, SearchMode::Prefetched)
            .await
    }
    /// An upper bound on the BM25 score of any row in each scoring window (rows
    /// `w * WINDOW..(w + 1) * WINDOW`), for every window of the segment, without
    /// reading or scoring rows beyond what the bounds need. The bounds are the ones
    /// a search prunes by, so a row's exact score never exceeds its window's bound.
    /// An empty vector means every window scores 0 (no query term occurs here).
    pub async fn window_bounds(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
    ) -> io::Result<Vec<f64>> {
        self.search_internal(query, stats, params, 1, None, SearchMode::Windows)
            .await
            .map(|(_, metrics)| metrics.window_bounds)
    }
    /// Top-k BM25 with namespace-wide statistics, optional live/allowed rows, and
    /// conservative block-max pruning. An empty query or `k == 0` returns no hits.
    pub async fn search(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        k: usize,
        allowed: Option<&RoaringBitmap>,
    ) -> io::Result<Vec<SearchHit>> {
        self.search_with_metrics(query, stats, params, k, allowed)
            .await
            .map(|(hits, _)| hits)
    }
    /// Search with pruning and I/O diagnostics.
    pub async fn search_with_metrics(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        k: usize,
        allowed: Option<&RoaringBitmap>,
    ) -> io::Result<(Vec<SearchHit>, SearchMetrics)> {
        self.search_internal(query, stats, params, k, allowed, SearchMode::Demand)
            .await
    }
    /// Charge the saturation table's window maxima, which a search may have grown, to the owner's
    /// cache (a small change is not reported, as with the posting memo).
    fn report_bounds(&self) {
        // Only a search that remembered maxima can have changed the charge.
        if !self.bounds_dirty.load(std::sync::atomic::Ordering::Relaxed)
            || !self
                .bounds_dirty
                .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }
        let Some(saturation) = self.saturation.lock().unwrap().clone() else {
            return;
        };
        let bytes = saturation.bound_bytes();
        let report = {
            let mut memo = self.decoded.lock().unwrap();
            memo.bounds = bytes;
            memo.report()
        };
        if let (Some(charge), Some(hook)) = (report, self.memo_charge.get()) {
            hook(charge);
        }
    }
    async fn search_internal(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        k: usize,
        allowed: Option<&RoaringBitmap>,
        mode: SearchMode<'_>,
    ) -> io::Result<(Vec<SearchHit>, SearchMetrics)> {
        let found = self
            .search_unreported(query, stats, params, k, allowed, mode)
            .await;
        self.report_bounds();
        found
    }
    async fn search_unreported(
        &self,
        query: &Query,
        stats: &CorpusStats,
        params: &FtsParams,
        k: usize,
        allowed: Option<&RoaringBitmap>,
        mode: SearchMode<'_>,
    ) -> io::Result<(Vec<SearchHit>, SearchMetrics)> {
        let prefetch = !matches!(mode, SearchMode::Demand);
        let (threshold, extra) = match mode {
            SearchMode::Shared(threshold, extra) => (Some(threshold), extra),
            _ => (None, Extra::Plain),
        };
        let gate = match extra {
            Extra::Gate(gate) => Some(gate),
            _ => None,
        };
        let want_bounds = matches!(extra, Extra::Bounds);
        params.validate().map_err(|e| input(&e))?;
        self.ensure_lengths().await?;
        let mut metrics = SearchMetrics {
            bounded: want_bounds,
            ..Default::default()
        };
        if k == 0 || query.tokens.is_empty() {
            return Ok((Vec::new(), metrics));
        }
        // A fully live, unfiltered segment needs no per-posting bitmap probe.
        // Check the actual range, rather than cardinality, because callers may
        // supply a bitmap containing ordinals outside this segment.
        let allowed = allowed.filter(|rows| !rows.contains_range(0..self.docs));
        let exact = query.exact_terms();
        let mut selections: BTreeMap<u64, (u32, bool, u64)> = BTreeMap::new();
        let exact_terms: Vec<&str> = exact.keys().copied().collect();
        let found = self.lookup(&exact_terms).await?;
        for ((term, qf), id) in exact.iter().zip(found) {
            if let Some(id) = id {
                selections.insert(
                    id,
                    (
                        *qf,
                        false,
                        *stats.document_frequencies.get(*term).unwrap_or(&0),
                    ),
                );
            }
        }
        if let Some(prefix) = query.prefix() {
            for id in self.prefix_terms(prefix).await? {
                selections.entry(id).or_insert((0, false, 0)).1 = true;
            }
        }
        let saturation = self.saturation(stats, params);
        let lengths = self.lens();
        let metas = self.load(selections.keys().copied()).await?;
        let windows = (self.num_docs() as usize).div_ceil(BLOCK);
        // Bound auxiliary window metadata, including broad prefix expansions.
        let cached_windows = if windows.saturating_mul(selections.len()) <= 65_536 {
            windows
        } else {
            0
        };
        self.earn_dense(&selections, &metas).await?;
        let mut terms: Vec<_> = {
            let dense = self.dense.read().unwrap();
            selections
                .iter()
                .map(|(&id, &(qf, prefix, df))| {
                    let mut term = SearchTerm::new(
                        metas[&id].clone(),
                        TermWeight::new(qf, df, stats, params),
                        prefix,
                    );
                    term.dense = dense.get(&id).cloned();
                    term
                })
                .collect()
        };
        if terms.is_empty() {
            return Ok((Vec::new(), metrics));
        }
        {
            let mut memo = self.decoded.lock().unwrap();
            for term in &mut terms {
                // Dense frames are consulted only after window pruning. Probing
                // them here hashes and retains every common-word frame, including
                // those that cannot affect the top k.
                term.postings = if term.dense.is_some() {
                    Vec::new()
                } else if self.sparse_term(term.meta.df) {
                    term.meta
                        .blocks
                        .iter()
                        .map(|b| memo.get(b.offset))
                        .collect()
                } else {
                    vec![None; term.meta.blocks.len()]
                };
                term.small = prefetch
                    && term.dense.is_none()
                    && !term.prefix
                    && (term.meta.blocks.len() <= SMALL_BLOCKS
                        || (self.sparse_term(term.meta.df)
                            && term.postings.iter().all(Option::is_some)));
            }
        }
        // Sparse partials and final scores each accumulate at most n positive
        // terms. Two n-unit-roundoff allowances fit within n * EPSILON; the
        // additional margin covers bounds and the prefix contribution.
        let roundoff = (terms.len() as f64 + 8.0) * f64::from(f32::EPSILON);
        let margin = if roundoff < 1.0 {
            1.0 / (1.0 - roundoff)
        } else {
            f64::INFINITY
        };
        let mut bounds = vec![0.0f64; windows];
        let mut prefix_windows = vec![false; windows];
        let mut heap: BinaryHeap<Reverse<SearchHit>> = BinaryHeap::new();
        if prefetch {
            let wanted = terms
                .iter()
                .enumerate()
                .filter(|(_, term)| term.small)
                .flat_map(|(t, term)| {
                    term.postings
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.is_none())
                        .map(move |(b, _)| (t, b))
                })
                .collect();
            self.read_search_blocks(&mut terms, wanted, &saturation, &mut metrics)
                .await?;
        }
        let bounds_only = matches!(mode, SearchMode::Windows);
        if !bounds_only && terms.iter().all(|term| term.small) {
            // Every posting is already available. Accumulate once in reference
            // order instead of building window bounds and scoring those rows again.
            let mut scores = crate::scratch::Rows::take(self.docs as usize);
            for term in &terms {
                for postings in term.postings.iter().flatten() {
                    for &(row, tf) in postings.iter() {
                        if allowed.is_some_and(|rows| !rows.contains(row)) {
                            continue;
                        }
                        let score =
                            term.weight
                                .score_cached(tf, lengths[row as usize], &saturation);
                        if score <= 0.0 {
                            continue;
                        }
                        scores.add(row, score);
                    }
                }
            }
            metrics.rows_scored = scores.touched().len();
            if want_bounds {
                // Every row's exact score is known, so a window's bound is its best row.
                metrics.window_bounds = vec![0.0; windows];
                for &row in scores.touched() {
                    let w = row as usize / BLOCK;
                    metrics.window_bounds[w] =
                        metrics.window_bounds[w].max(f64::from(scores[row as usize]));
                }
                // The caller compares these with sums that `masked_scores` rebuilds in
                // another order, so they carry the same upward margin as the main path.
                for bound in &mut metrics.window_bounds {
                    if *bound > 0.0 {
                        *bound *= margin;
                    }
                }
            }
            let floor = search_floor(&heap, k, threshold);
            for &row in scores.touched() {
                if floor.is_some_and(|floor| f64::from(scores[row as usize]) < floor) {
                    continue;
                }
                let hit = SearchHit {
                    row,
                    score: scores[row as usize],
                };
                if heap.len() < k {
                    heap.push(Reverse(hit));
                } else if hit > heap.peek().unwrap().0 {
                    *heap.peek_mut().unwrap() = Reverse(hit);
                }
            }
            if let Some(threshold) = threshold {
                threshold.publish(&heap);
            }
            let mut hits: Vec<_> = heap.into_iter().map(|r| r.0).collect();
            if !threshold.is_some_and(|threshold| threshold.merged.is_some()) {
                hits.sort_unstable_by(|a, b| b.cmp(a));
            }
            return Ok((hits, metrics));
        }
        if let Some(rows) = allowed
            && !bounds_only
            && query.prefix().is_none()
            && direct_mask(rows, self.docs)
        {
            metrics.bounded = false;
            return self
                .search_allowed_rows(&mut terms, rows, k, &saturation, threshold, &mut metrics)
                .await
                .map(|hits| (hits, metrics));
        }
        let have_small = terms.iter().any(|term| term.small);
        let boost_gate = match gate {
            Some(Gate::Boost(gate)) => Some(gate),
            _ => None,
        };
        let mut strata = boost_gate
            .filter(|gate| gate.layout.bands() > 1 && query.prefix().is_none())
            .map(|gate| StratifiedBounds::new(gate.layout));
        if strata.is_some() {
            STRATA_SEARCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // A search for a mask's rows has no use for a window that holds none of them. Finding those
        // windows once costs less than asking the mask about every window, as the loop below does.
        let mut with_rows = vec![0u64; windows.div_ceil(64)];
        let masked = allowed.is_some() && !(bounds_only || want_bounds);
        if let Some(rows) = allowed.filter(|_| masked) {
            let mut rows = rows.iter();
            while let Some(row) = rows.next() {
                let w = row as usize / BLOCK;
                if w >= windows {
                    break;
                }
                with_rows[w / 64] |= 1 << (w % 64);
                // One seek per occupied window. Stop at the last window before the next
                // window's first row can exceed the bitmap's u32 ordinal range.
                if w + 1 == windows {
                    break;
                }
                rows.advance_to(((w + 1) * BLOCK) as u32);
            }
        }
        for term in terms.iter_mut().filter(|term| !term.small) {
            // A window the term has no posting in holds `-1`, which bounds zero here.
            let kept = match &term.dense {
                Some(dense) => {
                    let maxima = dense.bounds(&saturation);
                    for (bound, &maximum) in bounds.iter_mut().zip(maxima.iter()) {
                        *bound += term.weight.bound(f64::from(maximum.max(0.0)));
                    }
                    if term.prefix {
                        for (w, &maximum) in maxima.iter().enumerate() {
                            prefix_windows[w] |= maximum >= 0.0;
                        }
                    }
                    if let Some(strata) = &mut strata {
                        let (maxima, admitted) = dense.boost_bounds(
                            &saturation,
                            strata.layout,
                            term.meta.blocks[0].offset,
                            lengths,
                        );
                        if admitted {
                            self.bounds_dirty
                                .store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        strata.add_dense(&maxima, &term.weight);
                    }
                    WindowBounds::Dense(maxima)
                }
                None => {
                    let maxima = self.term_maxima(&saturation, term, windows);
                    for (bound, &maximum) in bounds.iter_mut().zip(maxima.iter()) {
                        *bound += term.weight.bound(maximum.max(0.0));
                    }
                    if term.prefix {
                        for (w, &maximum) in maxima.iter().enumerate() {
                            prefix_windows[w] |= maximum >= 0.0;
                        }
                    }
                    if let Some(strata) = &mut strata {
                        strata.add_sparse(&maxima, &term.weight);
                    }
                    WindowBounds::Sparse(maxima)
                }
            };
            if cached_windows > 0 {
                term.bounds = kept;
            }
        }
        // Capture the floor once so the prefilter and exact refinement use the same cutoff.
        let start_floor = search_floor(&heap, k, threshold);
        let trace = trace_stages();
        let keeps_window = |w: usize, bound: f64| {
            bound > 0.0
                && start_floor.is_none_or(|floor| bound >= floor)
                && gate.is_none_or(|gate| gate.keeps(w, bound))
        };
        // Bit `w` is set when window `w` needs its exact bound.
        let mut live = vec![u64::MAX; windows.div_ceil(64)];
        if !windows.is_multiple_of(64) {
            live[windows / 64] = (1 << (windows % 64)) - 1;
        }
        if masked {
            for (live, with_rows) in live.iter_mut().zip(&with_rows) {
                *live &= with_rows;
            }
        }
        let mut compact = Vec::new();
        if !bounds_only && !want_bounds && have_small && (start_floor.is_some() || gate.is_some()) {
            let mut coarse = crate::scratch::Windows::take(windows);
            coarse.copy_from_slice(&bounds);
            let unit = saturation.compact_unit();
            let complete = terms.iter().filter(|term| term.small).all(|term| {
                let Some((maxima, admitted)) = saturation.compact_maxima(
                    term.meta.blocks[0].offset,
                    term.postings
                        .iter()
                        .flatten()
                        .flat_map(|frame| frame.iter().copied()),
                    lengths,
                    BLOCK,
                    windows,
                ) else {
                    return false;
                };
                if admitted {
                    self.bounds_dirty
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                maxima.add_bounds(&mut coarse, term.weight.bound(unit));
                compact.push(maxima);
                true
            });
            if complete {
                let before = trace.then(|| live.clone());
                let mut pruned = 0;
                for (i, word) in live.iter_mut().enumerate() {
                    let mut candidates = *word;
                    while candidates != 0 {
                        let bit = candidates.trailing_zeros();
                        candidates &= candidates - 1;
                        let w = i * 64 + bit as usize;
                        if !keeps_window(w, (coarse[w] + f64::from(prefix_windows[w])) * margin) {
                            *word &= !(1 << bit);
                            pruned += 1;
                        }
                    }
                }
                metrics.windows_prefiltered += pruned;
                if let Some(before) = before {
                    trace_prefilter(&terms, &before, &live, saturation.compact_bound_bytes());
                }
                if live.iter().all(|&word| word == 0) {
                    return Ok((Vec::new(), metrics));
                }
            } else {
                compact.clear();
            }
        }
        let mut row_bounds =
            crate::scratch::Rows::take(if have_small { self.docs as usize } else { 0 });
        let mut small_best = crate::scratch::Windows::take(if have_small { windows } else { 0 });
        let mut compact = compact.into_iter();
        for term in terms.iter_mut().filter(|term| term.small) {
            let mut best = crate::scratch::Windows::take(windows);
            let row_values = row_bounds.as_ptr();
            let weight = &term.weight;
            let mut add = |w: usize, row: u32, tf: u32| {
                let score = weight.score_cached(tf, lengths[row as usize], &saturation);
                let total = f64::from(row_bounds.add(row, score));
                // A row's total only grows as terms add to it, so the largest total
                // seen in a window is the largest final total there.
                if total > small_best[w] {
                    small_best[w] = total;
                }
                if f64::from(score) > best[w] {
                    best[w] = f64::from(score);
                }
                score
            };
            // Every live posting's score is saved once, whichever way the live windows are found.
            let last = term.meta.blocks.len() - 1;
            let len = last * BLOCK + term.meta.blocks[last].count as usize;
            term.small_scores = crate::scratch::Scores::take(len);
            if let Some(maxima) = compact.next() {
                let mut first = 0;
                maxima.visit_live(&live, |w| {
                    // Sweep the frame directory once in window order.
                    let blocks = &term.meta.blocks;
                    while first < blocks.len() && (blocks[first].last as usize) < w * BLOCK {
                        first += 1;
                    }
                    for (b, block) in blocks.iter().enumerate().skip(first) {
                        if block.first as usize >= (w + 1) * BLOCK {
                            break;
                        }
                        let (start, entries) = term.postings[b].as_ref().unwrap().window_at(w);
                        let start = b * BLOCK + start;
                        for (&(row, tf), score) in entries
                            .iter()
                            .zip(&mut term.small_scores[start..start + entries.len()])
                        {
                            *score = add(w, row, tf);
                        }
                    }
                });
            } else {
                for (b, postings) in term.postings.iter().enumerate() {
                    let Some(postings) = postings else { continue };
                    for (i, &(row, tf)) in postings.iter().enumerate() {
                        let w = row as usize / BLOCK;
                        if live[w / 64] >> (w % 64) & 1 == 0 {
                            continue;
                        }
                        if let Some(&(ahead, _)) = postings.get(i + PREFETCH_AHEAD) {
                            prefetch_line(lengths.as_ptr().wrapping_add(ahead as usize));
                            prefetch_line(row_values.wrapping_add(ahead as usize));
                        }
                        term.small_scores[b * BLOCK + i] = add(w, row, tf);
                    }
                }
            }
            #[cfg(test)]
            EXACT_TABLES.with(|tables| {
                tables
                    .borrow_mut()
                    .push((u64::from(term.meta.df), best.to_vec()))
            });
            if cached_windows > 0 {
                term.bounds = WindowBounds::Exact(best);
            }
        }
        let dense_bounds = bounds.clone();
        // Known sparse terms must co-occur at a row, rather than at unrelated
        // maxima in the same window. This tightens the bound before any dense read.
        for (bound, &best) in bounds.iter_mut().zip(small_best.iter()) {
            *bound += best;
        }
        if let (Some(strata), Some(gate)) = (&mut strata, boost_gate) {
            for &row in row_bounds.touched() {
                strata.add_small(row as usize, f64::from(row_bounds[row as usize]));
            }
            strata.decide(gate, margin);
            if trace {
                let kept: u32 = strata.live.iter().map(|bands| bands.count_ones()).sum();
                let populated = strata
                    .layout
                    .ceilings
                    .iter()
                    .filter(|&&code| code != crate::BoostLayout::EMPTY)
                    .count();
                eprintln!("FTS boost bands={kept}/{populated}");
            }
        }
        if bounds_only || want_bounds {
            metrics.window_bounds = bounds
                .iter()
                .enumerate()
                .map(|(w, b)| (b + f64::from(prefix_windows[w])) * margin)
                .collect();
            if bounds_only {
                return Ok((Vec::new(), metrics));
            }
        }
        let mut items = Vec::new();
        let mut consider = |w: usize| {
            let bound = (bounds[w] + f64::from(prefix_windows[w])) * margin;
            if keeps_window(w, bound)
                && strata
                    .as_ref()
                    .is_none_or(|strata| strata.live[strata.layout.window_group(w)] != 0)
            {
                items.push((w, bound));
            }
        };
        for (i, &word) in live.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                consider(i * 64 + word.trailing_zeros() as usize);
                word &= word - 1;
            }
        }
        let mut order = Ranked::new(items);
        let mut next = 0;
        let mut batch_size = if prefetch {
            self.first_windows(&terms, &mut order)
        } else {
            usize::MAX
        };
        let mut by_bound = Vec::with_capacity(terms.len());
        // A merged threshold takes the score of each row a window keeps, once.
        let merged = threshold.is_some_and(|threshold| threshold.merged.is_some());
        let mut kept_scores: Vec<f32> = Vec::new();
        let mut essential = vec![true; terms.len()];
        while next < order.len() {
            let mut batch = if batch_size == usize::MAX {
                // Everything left is one batch: keep what the floor allows without
                // ordering it. Scoring takes windows in descending order lazily.
                let floor = search_floor(&heap, k, threshold);
                let mut kept = Vec::new();
                for &(window, bound) in &order.items[next..] {
                    if floor.is_some_and(|floor| bound < floor) {
                        metrics.windows_pruned += 1;
                        continue;
                    }
                    let start = (window * BLOCK) as u32;
                    let end = ((window + 1) * BLOCK).min(self.num_docs() as usize) as u32;
                    if allowed.is_some_and(|rows| rows.range(start..end).next().is_none()) {
                        continue;
                    }
                    kept.push((window, bound));
                }
                next = order.len();
                Ranked::new(kept)
            } else {
                let mut kept = Vec::new();
                while next < order.len() && kept.len() < batch_size {
                    let (window, bound) = order.get(next);
                    if search_floor(&heap, k, threshold).is_some_and(|floor| bound < floor) {
                        // Bounds descend, and the heap threshold only rises.
                        metrics.windows_pruned += order.len() - next;
                        next = order.len();
                        break;
                    }
                    next += 1;
                    let start = (window * BLOCK) as u32;
                    let end = ((window + 1) * BLOCK).min(self.num_docs() as usize) as u32;
                    if allowed.is_some_and(|rows| rows.range(start..end).next().is_none()) {
                        continue;
                    }
                    kept.push((window, bound));
                }
                Ranked::sorted(kept)
            };
            if batch.len() == 0 {
                break;
            }
            if trace {
                eprintln!(
                    "FTS batch windows={} of {} heap_min={:?}",
                    batch.len(),
                    order.len(),
                    heap.peek().map(|h| h.0.score)
                );
            }
            batch_size = usize::MAX;
            if prefetch {
                let mut wanted = Vec::new();
                // A frame can intersect several windows. Sweep their union in
                // row order, requesting each frame once, without sorting a much
                // larger vector of duplicate term/frame pairs. Scoring retains
                // the original descending-bound window order.
                let mut windows: Vec<_> = batch.items.iter().map(|&(w, _)| w).collect();
                windows.sort_unstable();
                for (t, term) in terms.iter().enumerate() {
                    if term.dense.is_some() {
                        continue;
                    }
                    let mut after = 0;
                    for &window in &windows {
                        let span = term.span(window);
                        for b in span.start.max(after)..span.end {
                            let meta = &term.meta.blocks[b];
                            if term.postings[b].is_none()
                                && allowed.is_none_or(|rows| {
                                    rows.range(meta.first..=meta.last).next().is_some()
                                })
                            {
                                wanted.push((t, b));
                            }
                        }
                        after = after.max(span.end);
                    }
                }
                self.read_search_blocks(&mut terms, wanted, &saturation, &mut metrics)
                    .await?;
            }
            let mut taken = 0;
            while taken < batch.len() {
                let (window, bound) = batch.get(taken);
                taken += 1;
                if search_floor(&heap, k, threshold).is_some_and(|floor| bound < floor) {
                    // Bounds descend, and the heap threshold only rises.
                    metrics.windows_pruned += batch.len() - taken + 1;
                    break;
                }
                let start = (window * BLOCK) as u32;
                let end = ((window + 1) * BLOCK).min(self.num_docs() as usize) as u32;
                if !prefetch {
                    let mut wanted = Vec::new();
                    for (t, term) in terms.iter().enumerate() {
                        if term.dense.is_some() {
                            continue;
                        }
                        for b in term.span(window) {
                            let meta = &term.meta.blocks[b];
                            if term.postings[b].is_none()
                                && allowed.is_none_or(|rows| {
                                    rows.range(meta.first..=meta.last).next().is_some()
                                })
                            {
                                wanted.push((t, b));
                            }
                        }
                    }
                    self.read_search_blocks(&mut terms, wanted, &saturation, &mut metrics)
                        .await?;
                }
                let floor = search_floor(&heap, k, threshold);
                let width = (end - start) as usize;
                // Bit i set: row `start + i` may still compete.
                let mut candidates = [u64::MAX; BLOCK / 64];
                if let Some(floor) = floor {
                    // Block-max MaxScore: low-impact terms cannot create a hit on
                    // their own. Generate candidates only from the essential terms.
                    // Strict inequality retains every score tie. Prefix expansions
                    // each get a conservative flat contribution, counted only once
                    // when computing the final score.
                    by_bound.clear();
                    by_bound.extend(
                        terms
                            .iter()
                            .enumerate()
                            .map(|(t, term)| (t, term.bound(window, &saturation))),
                    );
                    by_bound.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
                    essential.fill(true);
                    let mut nonessential = 0.0;
                    let mut skipped = 0;
                    for &(t, bound) in &by_bound {
                        let upper = (nonessential + bound) * margin;
                        if upper >= floor && gate.is_none_or(|gate| gate.keeps(window, upper)) {
                            break;
                        }
                        nonessential += bound;
                        essential[t] = false;
                        skipped += 1;
                    }
                    if skipped > 0 {
                        candidates = [0; BLOCK / 64];
                        for (term, &essential) in terms.iter().zip(&essential) {
                            if !essential {
                                continue;
                            }
                            if let Some(dense) = &term.dense {
                                for (lane, frequencies) in candidates
                                    .iter_mut()
                                    .zip(dense.values[start as usize..end as usize].chunks(64))
                                {
                                    *lane |= frequency_presence(frequencies);
                                }
                                continue;
                            }
                            for (_, postings) in term.scoring_blocks(start, end) {
                                for &(row, _) in postings.window(window) {
                                    let i = (row - start) as usize;
                                    candidates[i / 64] |= 1 << (i % 64);
                                }
                            }
                        }
                    }
                }
                // Test the sparse bound and allowed mask once per candidate, not
                // again for every term that hits it.
                let mut competitive = [0u32; BLOCK];
                let mut count = 0;
                let mut kept = [0u64; BLOCK / 64];
                let row_gate = strata.as_ref().zip(boost_gate).map(|(strata, gate)| {
                    strata.row_gate(window, gate, dense_bounds[window], margin)
                });
                for (lane, &bits) in candidates.iter().enumerate() {
                    if lane * 64 >= width {
                        break;
                    }
                    let mut bits = bits;
                    if bits == u64::MAX && lane * 64 + 64 > width {
                        bits &= (1u64 << (width - lane * 64)) - 1;
                    }
                    while bits != 0 {
                        let bit = bits.trailing_zeros();
                        bits &= bits - 1;
                        let row = start + lane as u32 * 64 + bit;
                        if allowed.is_none_or(|rows| rows.contains(row))
                            && floor.is_none_or(|floor| {
                                row_bounds.is_empty()
                                    || (f64::from(row_bounds[row as usize])
                                        + dense_bounds[window]
                                        + f64::from(prefix_windows[window]))
                                        * margin
                                        >= floor
                            })
                            && gate.is_none_or(|gate| {
                                if let Some(keeps) = &row_gate {
                                    let small = if row_bounds.is_empty() {
                                        0.0
                                    } else {
                                        f64::from(row_bounds[row as usize])
                                    };
                                    keeps(row as usize, small)
                                } else {
                                    row_bounds.is_empty()
                                        || gate.keeps(
                                            window,
                                            (f64::from(row_bounds[row as usize])
                                                + dense_bounds[window]
                                                + f64::from(prefix_windows[window]))
                                                * margin,
                                        )
                                }
                            })
                        {
                            competitive[count] = row;
                            count += 1;
                            kept[lane] |= 1 << bit;
                        }
                    }
                }
                let competitive = &competitive[..count];
                if competitive.is_empty() {
                    continue;
                }
                let candidates = kept;
                let mut scores = [0.0f32; BLOCK];
                let mut prefix_matches = [false; BLOCK];
                for term in &terms {
                    if !term.contributes_in_window(window) {
                        continue;
                    }
                    if term.small {
                        for (b, postings) in term.scoring_blocks(start, end) {
                            let (start_at, entries) = postings.window_at(window);
                            let first = b * BLOCK + start_at;
                            let cached = &term.small_scores[first..first + entries.len()];
                            for (&(row, _), &score) in entries.iter().zip(cached) {
                                let i = (row - start) as usize;
                                if candidates[i / 64] >> (i % 64) & 1 != 0 {
                                    scores[i] += score;
                                }
                            }
                        }
                        continue;
                    }
                    if let Some(dense) = &term.dense {
                        for &row in competitive {
                            let tf = dense.get(row);
                            if tf > 0 {
                                let i = (row - start) as usize;
                                scores[i] += term.weight.score_cached(
                                    tf,
                                    lengths[row as usize],
                                    &saturation,
                                );
                                prefix_matches[i] |= term.prefix;
                            }
                        }
                        continue;
                    }
                    for (_, postings) in term.scoring_blocks(start, end) {
                        let postings = postings.window(window);
                        let mut add = |row: u32, tf| {
                            let i = (row - start) as usize;
                            scores[i] +=
                                term.weight
                                    .score_cached(tf, lengths[row as usize], &saturation);
                            prefix_matches[i] |= term.prefix;
                        };
                        if competitive.len() * 8 < postings.len() {
                            // A common-word frame can have 128 entries but only one
                            // rare-term candidate. Seek those rows instead of scanning
                            // the entire frame and testing the same mask repeatedly.
                            for &row in competitive {
                                if let Ok(i) = postings.binary_search_by_key(&row, |&(r, _)| r) {
                                    add(row, postings[i].1);
                                }
                            }
                        } else {
                            for &(row, tf) in postings {
                                let i = (row - start) as usize;
                                if candidates[i / 64] >> (i % 64) & 1 != 0 {
                                    add(row, tf);
                                }
                            }
                        }
                    }
                }
                for &row in competitive {
                    let i = (row - start) as usize;
                    let score = scores[i] + f32::from(prefix_matches[i]);
                    if score <= 0.0 {
                        continue;
                    }
                    metrics.rows_scored += 1;
                    let hit = SearchHit { row, score };
                    if heap.len() < k {
                        heap.push(Reverse(hit));
                        if merged {
                            kept_scores.push(score);
                        }
                    } else if hit > heap.peek().unwrap().0 {
                        *heap.peek_mut().unwrap() = Reverse(hit);
                        if merged {
                            kept_scores.push(score);
                        }
                    }
                }
                if let Some(threshold) = threshold {
                    if merged {
                        threshold.offer(kept_scores.drain(..));
                    } else {
                        threshold.publish(&heap);
                    }
                }
            }
        }
        let mut hits: Vec<_> = heap.into_iter().map(|r| r.0).collect();
        if !threshold.is_some_and(|threshold| threshold.merged.is_some()) {
            hits.sort_unstable_by(|a, b| b.cmp(a));
        }
        Ok((hits, metrics))
    }

    /// Each window's largest saturation factor over `term`'s postings (`-1` where it has none), as
    /// an upper bound: decoded frames give the exact maxima, and a frame not yet decoded gives its
    /// block's bound across the windows it spans. The result is query-independent, so it is kept
    /// until a newly decoded frame can tighten it.
    fn term_maxima(
        &self,
        saturation: &Saturation,
        term: &SearchTerm,
        windows: usize,
    ) -> Arc<[f64]> {
        let key = term.meta.blocks.first().map(|b| b.offset);
        // Clone immutable cached bounds under a read lock. Sparse
        // scoring, normalization, and query weights run without it.
        let (known_frames, cached, frames) = {
            let maxima = saturation.maxima.read().unwrap();
            let cached = key.and_then(|key| maxima.term(key));
            let frames: Vec<_> = if cached.is_none() {
                term.meta
                    .blocks
                    .iter()
                    .map(|b| maxima.frame(b.offset))
                    .collect()
            } else {
                Vec::new()
            };
            (maxima.generation(), cached, frames)
        };
        // Reuse query-independent window maxima while the set of decoded frame bounds is
        // unchanged. New frames invalidate this summary, allowing their tighter bounds to take
        // effect.
        if let Some(cached) = cached {
            return cached;
        }
        let mut normalized = vec![-1.0f64; windows];
        for (b, frame) in term.meta.blocks.iter().zip(frames) {
            if let Some(windows) = frame {
                for &(w, maximum) in windows.iter() {
                    normalized[w] = normalized[w].max(maximum);
                }
            } else {
                let maximum = saturation.factor(b.max_tf, b.min_length).max(0.0);
                for value in &mut normalized[b.first as usize / BLOCK..=b.last as usize / BLOCK] {
                    *value = value.max(maximum);
                }
            }
        }
        let normalized: Arc<[f64]> = normalized.into();
        if let Some(key) = key {
            // Publish the generation actually observed, even if another query admitted tighter
            // frames in the meantime.
            saturation
                .maxima
                .write()
                .unwrap()
                .remember_term(key, normalized.clone(), known_frames);
            self.bounds_dirty
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        normalized
    }

    /// Windows in a prefetching search's first posting batch. A warm search (every block of the
    /// default first windows is decoded already) keeps `FIRST_WINDOWS`. A cold one reads wider,
    /// because each later batch costs a full storage round trip while the extra blocks of one
    /// parallel batch cost almost nothing: see `WIDE_FIRST_BOUND`. Results do not depend on the
    /// choice, since whatever the floor leaves competitive is still fetched afterwards.
    fn first_windows(&self, terms: &[SearchTerm], order: &mut Ranked) -> usize {
        let best = order.items.iter().map(|item| item.1).fold(0.0, f64::max);
        let wide = order
            .items
            .iter()
            .filter(|item| item.1 >= WIDE_FIRST_BOUND * best)
            .count();
        if wide <= FIRST_WINDOWS {
            return FIRST_WINDOWS;
        }
        let narrow: Vec<usize> = (0..FIRST_WINDOWS.min(order.len()))
            .map(|i| order.get(i).0)
            .collect();
        let cold = {
            let mut memo = self.decoded.lock().unwrap();
            narrow.iter().any(|&window| {
                terms
                    .iter()
                    .filter(|term| term.dense.is_none() && !term.small)
                    .any(|term| {
                        term.span(window).any(|b| {
                            term.postings[b].is_none()
                                && memo.get(term.meta.blocks[b].offset).is_none()
                        })
                    })
            })
        };
        if !cold {
            return FIRST_WINDOWS;
        }
        let windows = (self.num_docs() as usize).div_ceil(BLOCK).max(1) as u64;
        let bytes: u64 = terms
            .iter()
            .filter(|term| term.dense.is_none() && !term.small)
            .flat_map(|term| &term.meta.blocks)
            .map(|b| u64::from(b.size))
            .sum();
        let per_window = (bytes / windows).max(1);
        wide.min((WIDE_FIRST_BYTES / per_window) as usize)
            .max(FIRST_WINDOWS)
    }

    /// Score a highly selective mask directly: look up each query term's frequency at the allowed
    /// rows (the dense array where present, the intersecting decoded posting blocks otherwise)
    /// instead of walking windows. Terms add in dictionary order into one f32 accumulator per row,
    /// exactly as the window path does, so scores and ordering are bit-identical.
    async fn search_allowed_rows(
        &self,
        terms: &mut [SearchTerm],
        allowed: &RoaringBitmap,
        k: usize,
        saturation: &Arc<Saturation>,
        threshold: Option<&SearchThreshold>,
        metrics: &mut SearchMetrics,
    ) -> io::Result<Vec<SearchHit>> {
        let rows: Vec<u32> = allowed.range(0..self.docs).collect();
        let mut wanted = Vec::new();
        for (t, term) in terms.iter().enumerate() {
            if term.dense.is_some() {
                continue;
            }
            for (b, meta) in term.meta.blocks.iter().enumerate() {
                if term.postings[b].is_none()
                    && allowed.range(meta.first..=meta.last).next().is_some()
                {
                    wanted.push((t, b));
                }
            }
        }
        self.read_search_blocks(terms, wanted, saturation, metrics)
            .await?;
        let lengths = self.lens();
        let mut scores = crate::scratch::Rows::take(self.docs as usize);
        for term in terms.iter() {
            if let Some(dense) = &term.dense {
                for &row in &rows {
                    let tf = dense.get(row);
                    if tf > 0 {
                        let score = term
                            .weight
                            .score_cached(tf, lengths[row as usize], saturation);
                        if score > 0.0 {
                            scores.add(row, score);
                        }
                    }
                }
                continue;
            }
            for (meta, postings) in term.meta.blocks.iter().zip(&term.postings) {
                let Some(postings) = postings else {
                    continue;
                };
                let lo = rows.partition_point(|&r| r < meta.first);
                let hi = lo + rows[lo..].partition_point(|&r| r <= meta.last);
                let wanted = &rows[lo..hi];
                let mut add = |row: u32, tf: u32| {
                    let score = term
                        .weight
                        .score_cached(tf, lengths[row as usize], saturation);
                    if score > 0.0 {
                        scores.add(row, score);
                    }
                };
                if wanted.len() * 8 < postings.len() {
                    for &row in wanted {
                        if let Ok(i) = postings.binary_search_by_key(&row, |&(r, _)| r) {
                            add(row, postings[i].1);
                        }
                    }
                } else {
                    let mut at = 0;
                    for &(row, tf) in postings.iter() {
                        while at < wanted.len() && wanted[at] < row {
                            at += 1;
                        }
                        if at == wanted.len() {
                            break;
                        }
                        if wanted[at] == row {
                            add(row, tf);
                        }
                    }
                }
            }
        }
        metrics.rows_scored = scores.touched().len();
        let mut heap: BinaryHeap<Reverse<SearchHit>> = BinaryHeap::new();
        let floor = search_floor(&heap, k, threshold);
        for &row in scores.touched() {
            if floor.is_some_and(|floor| f64::from(scores[row as usize]) < floor) {
                continue;
            }
            let hit = SearchHit {
                row,
                score: scores[row as usize],
            };
            if heap.len() < k {
                heap.push(Reverse(hit));
            } else if hit > heap.peek().unwrap().0 {
                *heap.peek_mut().unwrap() = Reverse(hit);
            }
        }
        if let Some(threshold) = threshold {
            threshold.publish(&heap);
        }
        let mut hits: Vec<_> = heap.into_iter().map(|r| r.0).collect();
        hits.sort_unstable_by(|a, b| b.cmp(a));
        Ok(hits)
    }
    /// Read missing frames in address order, keeping direct term/block ordinals.
    async fn read_search_blocks(
        &self,
        terms: &mut [SearchTerm],
        mut wanted: Vec<(usize, usize)>,
        saturation: &Saturation,
        metrics: &mut SearchMetrics,
    ) -> io::Result<()> {
        if wanted.is_empty() {
            return Ok(());
        }
        {
            let mut memo = self.decoded.lock().unwrap();
            wanted.retain(|&(t, b)| {
                let term = &mut terms[t];
                if term.postings[b].is_none() {
                    term.postings[b] = memo.get(term.meta.blocks[b].offset);
                }
                term.postings[b].is_none()
            });
        }
        if wanted.is_empty() {
            return Ok(());
        }
        wanted.sort_unstable_by_key(|&(t, b)| terms[t].meta.blocks[b].offset);
        let ranges = wanted
            .iter()
            .map(|&(t, b)| {
                let meta = &terms[t].meta.blocks[b];
                meta.offset..meta.offset + u64::from(meta.size)
            })
            .collect();
        let values = self.read_ranges(ranges).await?;
        if values.len() != wanted.len() {
            return Err(invalid("invalid posting batch length"));
        }
        for ((t, b), bytes) in wanted.into_iter().zip(values) {
            let term = &mut terms[t];
            term.postings[b] =
                Some(self.decode_postings(&term.meta.blocks[b], &bytes, term.meta.df)?);
            if !self.sparse_term(term.meta.df) {
                saturation.remember(
                    term.meta.blocks[b].offset,
                    term.postings[b].as_ref().unwrap(),
                    self.lens(),
                    BLOCK,
                );
                self.bounds_dirty
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            metrics.blocks_read += 1;
        }
        Ok(())
    }
    async fn bitmap(&self, ids: &[u64]) -> io::Result<RoaringBitmap> {
        let metas = self.load(ids.iter().copied()).await?;
        self.bitmap_within(ids, &metas, None).await
    }
    /// The rows of the terms `ids` (their metadata already loaded). With `within`, only the posting blocks whose row
    /// span `first..=last` holds a row of `within` are fetched and decoded, so the result is the union restricted to
    /// `within`'s blocks: a superset of the union's intersection with `within`, and equal to it after `&= within`.
    /// One wave reads every kept block of every term.
    async fn bitmap_within(
        &self,
        ids: &[u64],
        metas: &BTreeMap<u64, Arc<TermMeta>>,
        within: Option<&RoaringBitmap>,
    ) -> io::Result<RoaringBitmap> {
        // A running set over a sixteenth of the rows overlaps nearly every 128-row block: skip the per-block checks.
        let within = within.filter(|w| w.len() * 16 < u64::from(self.num_docs()));
        let mut out = RoaringBitmap::new();
        for id in ids {
            let meta = &metas[id];
            let postings = try_join_all(
                meta.blocks
                    .iter()
                    .filter(|b| within.is_none_or(|w| w.range(b.first..=b.last).next().is_some()))
                    .map(|b| self.postings(b, meta.df)),
            )
            .await?;
            // One term's blocks ascend, so its rows arrive sorted: build them without per-row inserts.
            let rows = RoaringBitmap::from_sorted_iter(
                postings.iter().flat_map(|p| p.iter().map(|(row, _)| *row)),
            )
            .map_err(|_| invalid("posting rows out of order"))?;
            if out.is_empty() {
                out = rows;
            } else {
                out |= rows;
            }
        }
        Ok(out)
    }
    /// The rows matching every group, where a group is one query token's term handles (a row matches a group when it
    /// is in any of them). The groups run rarest first (by total document frequency, ties in query order), so the
    /// running set shrinks fastest, and each later group reads only the posting blocks that overlap it. An empty
    /// group, or an empty running set, ends the walk with no rows. `groups` must not be empty.
    async fn intersect_groups(&self, groups: &[Vec<u64>]) -> io::Result<RoaringBitmap> {
        if groups.iter().any(Vec::is_empty) {
            return Ok(RoaringBitmap::new());
        }
        let metas = self.load(groups.iter().flatten().copied()).await?;
        let mut order: Vec<(u64, usize)> = groups
            .iter()
            .enumerate()
            .map(|(i, g)| (g.iter().map(|id| u64::from(metas[id].df)).sum(), i))
            .collect();
        order.sort_unstable();
        let mut result: Option<RoaringBitmap> = None;
        for (_, i) in order {
            let rows = self
                .bitmap_within(&groups[i], &metas, result.as_ref())
                .await?;
            let rows = match result.take() {
                Some(mut so_far) => {
                    so_far &= rows;
                    so_far
                }
                None => rows,
            };
            let empty = rows.is_empty();
            result = Some(rows);
            if empty {
                break;
            }
        }
        Ok(result.expect("groups is not empty"))
    }
    /// Handles of the terms a boolean token matches: the term itself (or its prefix matches), and the
    /// punctuated terms having it as a subword. The two lookups run in one wave.
    async fn boolean_terms(&self, text: &str, prefix: bool) -> io::Result<Vec<u64>> {
        let exact = async {
            Ok::<_, io::Error>(if prefix {
                self.prefix_terms(text).await?
            } else {
                self.term(text).await?.into_iter().collect()
            })
        };
        if !matches!(self.tokenizer, Tokenizer::WordV3 | Tokenizer::WordV4) {
            return exact.await;
        }
        let compound = async {
            Ok::<_, io::Error>(match &self.subwords.stored {
                Some(stored) => self.stored_subwords(stored, text, prefix).await?,
                None => SubwordIndex::lookup(self.subword_pairs().await?, text, prefix).collect(),
            })
        };
        let (mut ids, compound) = futures::try_join!(exact, compound)?;
        ids.extend(compound);
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }
    /// Handles from a format-9 segment's stored subword index, reading only the chunks that can hold
    /// `text` (or, for a prefix, every subword starting with it).
    async fn stored_subwords(
        &self,
        stored: &StoredSubwords,
        text: &str,
        prefix: bool,
    ) -> io::Result<Vec<u64>> {
        let entries = &stored.entries;
        let Some(first) = entries
            .partition_point(|e| e.first.as_slice() <= text.as_bytes())
            .checked_sub(1)
        else {
            // The text sorts before every subword.
            if !prefix || entries.is_empty() || !entries[0].first.starts_with(text.as_bytes()) {
                return Ok(Vec::new());
            }
            return self
                .subword_chunks(stored, text, prefix, 0..=self.prefix_end(entries, text, 0))
                .await;
        };
        let last = if prefix {
            self.prefix_end(entries, text, first)
        } else {
            first
        };
        self.subword_chunks(stored, text, prefix, first..=last)
            .await
    }
    /// The last chunk after `first` whose fence still starts with `prefix`.
    fn prefix_end(&self, entries: &[ChunkEntry], prefix: &str, first: usize) -> usize {
        let mut last = first;
        while last + 1 < entries.len() && entries[last + 1].first.starts_with(prefix.as_bytes()) {
            last += 1;
        }
        last
    }
    async fn subword_chunks(
        &self,
        stored: &StoredSubwords,
        text: &str,
        prefix: bool,
        chunks: std::ops::RangeInclusive<usize>,
    ) -> io::Result<Vec<u64>> {
        let mut have: BTreeMap<usize, SubwordPairs> = BTreeMap::new();
        let mut missing = Vec::new();
        {
            let memo = stored.memo.lock().unwrap();
            for c in chunks.clone() {
                match memo.chunks.get(&c) {
                    Some(pairs) => {
                        have.insert(c, pairs.clone());
                    }
                    None => missing.push(c),
                }
            }
        }
        if !missing.is_empty() {
            let ranges = missing
                .iter()
                .map(|&c| {
                    stored.entries[c].offset
                        ..stored.entries[c].offset + stored.entries[c].len as u64
                })
                .collect::<Vec<_>>();
            let values = self.source.read_batch(ranges).await?;
            if values.len() != missing.len() {
                return Err(invalid("invalid subword batch"));
            }
            let mut decoded = Vec::new();
            for (&c, bytes) in missing.iter().zip(values) {
                let entry = &stored.entries[c];
                if bytes.len() != entry.len as usize {
                    return Err(invalid("short subword chunk"));
                }
                verify(&bytes, entry.crc)?;
                decoded.push((c, Arc::new(subword::decode(&bytes, &entry.first)?)));
            }
            let total = {
                let mut memo = stored.memo.lock().unwrap();
                for (c, pairs) in &decoded {
                    have.insert(*c, pairs.clone());
                }
                memo.admit(decoded, SUBWORD_MEMO_BYTES);
                memo.bytes
            };
            // Charge the cache what the memo holds now, as the built index is charged.
            let charge = {
                let mut memo = self.decoded.lock().unwrap();
                memo.subword_bytes = total;
                let charge = memo.charge();
                memo.reported = charge;
                charge
            };
            if let Some(hook) = self.memo_charge.get() {
                hook(charge);
            }
        }
        Ok(have
            .values()
            .flat_map(|chunk| chunk.lookup(text, prefix))
            .collect())
    }
    /// The subword index, built by one dictionary scan the first time a boolean token query needs it.
    async fn subword_pairs(&self) -> io::Result<&[(Box<str>, u64)]> {
        if let Some(pairs) = self.subwords.built.get() {
            return Ok(pairs);
        }
        let _gate = self.subwords.gate.lock().await;
        if let Some(pairs) = self.subwords.built.get() {
            return Ok(pairs);
        }
        let mut pairs: Vec<(Box<str>, u64)> = Vec::new();
        let mut invalid_term = false;
        self.for_each_term(|term, id| {
            invalid_term |= !subword::compound_pairs(term, id, &mut pairs);
        })
        .await?;
        if invalid_term {
            return Err(invalid("dictionary term is not UTF-8"));
        }
        subword::normalize(&mut pairs);
        let bytes: usize = pairs
            .iter()
            .map(|(w, _)| w.len() + std::mem::size_of::<(Box<str>, u64)>() + 16)
            .sum();
        let pairs = self.subwords.built.get_or_init(|| pairs);
        let charge = {
            let mut memo = self.decoded.lock().unwrap();
            memo.subword_bytes = bytes;
            let charge = memo.charge();
            memo.reported = charge;
            charge
        };
        if let Some(hook) = self.memo_charge.get() {
            hook(charge);
        }
        Ok(pairs)
    }
    /// Rows containing every query token. Empty queries match every row, including
    /// null fields. Boolean UAX #29 matching also recognizes punctuation-delimited
    /// subwords; it does not affect BM25 statistics or phrase positions.
    pub async fn contains_all_tokens(&self, query: &Query) -> io::Result<RoaringBitmap> {
        // Every token's dictionary and subword chunks are read in one wave, then the postings of the
        // first token start the intersection: building every row of the segment first costs about 5 ns a row.
        let handles = self.token_handles(query).await?;
        if handles.is_empty() {
            return Ok((0..self.num_docs()).collect());
        }
        self.intersect_groups(&handles).await
    }
    /// Rows containing at least one query token; empty queries match no rows.
    pub async fn contains_any_token(&self, query: &Query) -> io::Result<RoaringBitmap> {
        let mut ids: Vec<u64> = self
            .token_handles(query)
            .await?
            .into_iter()
            .flatten()
            .collect();
        ids.sort_unstable();
        ids.dedup();
        self.bitmap(&ids).await
    }
    /// Each query token's term handles, resolved concurrently.
    async fn token_handles(&self, query: &Query) -> io::Result<Vec<Vec<u64>>> {
        try_join_all(query.tokens.iter().enumerate().map(|(i, token)| {
            self.boolean_terms(
                &token.text,
                query.last_as_prefix && i + 1 == query.tokens.len(),
            )
        }))
        .await
    }
    /// Rows containing query tokens at their relative positions within one array
    /// element. Returns `Unsupported` if positions were omitted at build time.
    /// Prefix matching is not valid for this operator.
    pub async fn contains_token_sequence(&self, query: &Query) -> io::Result<RoaringBitmap> {
        if query.last_as_prefix {
            return Err(input("phrase queries do not support last_as_prefix"));
        }
        if !self.positions {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "segment has no positions",
            ));
        }
        if query.tokens.is_empty() {
            return Ok((0..self.num_docs()).collect());
        }
        // The distinct terms resolve in one wave, then the candidates are the rows of every term, rarest first.
        let mut texts: Vec<&str> = query.tokens.iter().map(|t| t.text.as_str()).collect();
        texts.sort_unstable();
        texts.dedup();
        let ids = try_join_all(texts.iter().map(|t| self.term(t))).await?;
        let Some(groups) = ids
            .into_iter()
            .map(|id| id.map(|id| vec![id]))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(RoaringBitmap::new());
        };
        let candidates = self.intersect_groups(&groups).await?;
        if candidates.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        // Each distinct term streams its position lists in row order. The join walks the candidate rows once,
        // moves every stream to the row, and matches the shifted positions in reusable buffers.
        let mut fetched: Vec<Vec<(Postings, Bytes)>> = Vec::new();
        let mut distinct: Vec<&str> = Vec::new();
        for term in query.exact_terms().keys() {
            let id = self.term(term).await?.unwrap();
            let meta = self.load([id]).await?.remove(&id).unwrap();
            let blocks: Vec<_> = meta
                .blocks
                .iter()
                .filter(|b| candidates.range(b.first..=b.last).next().is_some())
                .collect();
            fetched.push(
                try_join_all(blocks.iter().map(|b| async {
                    let postings = self.postings(b, meta.df).await?;
                    let raw = read_exact(
                        &*self.source,
                        b.positions..b.positions + b.positions_size as u64,
                    )
                    .await?;
                    verify(&raw, b.positions_crc)?;
                    Ok::<_, io::Error>((postings, raw))
                }))
                .await?,
            );
            distinct.push(term);
        }
        let mut cursors = Vec::with_capacity(fetched.len());
        for blocks in &fetched {
            cursors.push(PositionCursor::new(blocks, self.compressed_positions));
        }
        let slot: Vec<usize> = query
            .tokens
            .iter()
            .map(|q| {
                distinct
                    .iter()
                    .position(|t| *t == q.text)
                    .expect("every token is a distinct term")
            })
            .collect();
        let first_position = query.tokens[0].position as i64;
        let mut at = vec![0usize; query.tokens.len()];
        let mut out = RoaringBitmap::new();
        for row in &candidates {
            for cursor in &mut cursors {
                cursor.seek(row)?;
            }
            at.fill(0);
            let first = &cursors[slot[0]].positions;
            'starts: for &(element, position) in first {
                // Starts and their shifted targets both ascend, so each token keeps one cursor into its list.
                for (i, q) in query.tokens.iter().enumerate() {
                    let target = position as i64 + q.position as i64 - first_position;
                    if !(0..=u32::MAX as i64).contains(&target) {
                        continue 'starts;
                    }
                    let list = &cursors[slot[i]].positions;
                    let want = (element, target as u32);
                    while at[i] < list.len() && list[at[i]] < want {
                        at[i] += 1;
                    }
                    if list.get(at[i]) != Some(&want) {
                        continue 'starts;
                    }
                }
                out.try_push(row)
                    .map_err(|_| invalid("candidate rows out of order"))?;
                break;
            }
        }
        for cursor in &mut cursors {
            cursor.finish()?;
        }
        Ok(out)
    }
}

/// One term's position lists in row order, over the blocks that overlap the candidate rows. Every block it enters is
/// decoded to its end, so malformed positions fail the same way whichever rows the join asks for.
struct PositionCursor<'a> {
    blocks: &'a [(Postings, Bytes)],
    compressed: bool,
    /// The block being read, its decoder, and the next posting within it.
    block: usize,
    decoder: Option<positions::Decoder<'a>>,
    next: usize,
    /// The positions of the last row read.
    positions: Vec<(u32, u32)>,
    row: Option<u32>,
}

impl<'a> PositionCursor<'a> {
    fn new(blocks: &'a [(Postings, Bytes)], compressed: bool) -> Self {
        Self {
            blocks,
            compressed,
            block: 0,
            decoder: None,
            next: 0,
            positions: Vec::new(),
            row: None,
        }
    }

    /// Reads the positions of `row`, which the term's postings must contain, into `positions`.
    fn seek(&mut self, row: u32) -> io::Result<()> {
        if self.row == Some(row) {
            return Ok(());
        }
        loop {
            let Some((postings, raw)) = self.blocks.get(self.block) else {
                return Err(invalid("phrase candidate missing from postings"));
            };
            let decoder = match &mut self.decoder {
                Some(decoder) => decoder,
                None => self
                    .decoder
                    .insert(positions::Decoder::new(raw, self.compressed)?),
            };
            while let Some(&(posting_row, tf)) = postings.get(self.next) {
                self.next += 1;
                if posting_row < row {
                    decoder.document_into(tf, &mut self.positions)?;
                } else if posting_row == row {
                    decoder.document_into(tf, &mut self.positions)?;
                    self.row = Some(row);
                    return Ok(());
                } else {
                    return Err(invalid("phrase candidate missing from postings"));
                }
            }
            // Past this block's last posting: finish it and start the next.
            self.decoder
                .take()
                .expect("a block decoder is open")
                .finish()?;
            self.block += 1;
            self.next = 0;
        }
    }

    /// Decodes whatever remains of the open block and checks that it ends cleanly.
    fn finish(&mut self) -> io::Result<()> {
        if let (Some(mut decoder), Some((postings, _))) =
            (self.decoder.take(), self.blocks.get(self.block))
        {
            while let Some(&(_, tf)) = postings.get(self.next) {
                self.next += 1;
                decoder.document_into(tf, &mut self.positions)?;
            }
            decoder.finish()?;
            self.block += 1;
        }
        // Blocks the join never entered (past the last candidate) are decoded too.
        for (postings, raw) in self.blocks.get(self.block..).unwrap_or_default() {
            let mut decoder = positions::Decoder::new(raw, self.compressed)?;
            for &(_, tf) in postings.iter() {
                decoder.document_into(tf, &mut self.positions)?;
            }
            decoder.finish()?;
        }
        self.block = self.blocks.len();
        Ok(())
    }
}

/// Each posting block has at most 128 rows. Sparse masks probe those sorted
/// postings, while dense masks visit each posting once.
fn masked_count(
    postings: &[(u32, u32)],
    block: &BlockMeta,
    rows: &RoaringBitmap,
    selected: u64,
) -> u64 {
    if selected < u64::from(block.count) {
        rows.range(block.first..=block.last)
            .filter(|row| postings.binary_search_by_key(row, |&(row, _)| row).is_ok())
            .count() as u64
    } else {
        postings
            .iter()
            .filter(|(row, _)| rows.contains(*row))
            .count() as u64
    }
}

/// The chunk index region of a segment: the dictionary's index and, from format 9, the subword index's
/// right after it. Format 9's footer counts the dictionary chunks (in the slot older formats left zero).
fn parse_index_region(
    data: &[u8],
    version: u32,
    dictionary_count: u32,
    low: u64,
    high: u64,
) -> io::Result<(Vec<ChunkEntry>, Vec<ChunkEntry>)> {
    let mut c = Cursor::new(data);
    let dictionary = parse_chunks(&mut c, data, low, high)?;
    let subwords = if version >= VERSION_SUBWORD {
        if dictionary.len() != dictionary_count as usize {
            return Err(invalid("invalid dictionary chunk count"));
        }
        parse_chunks(&mut c, data, low, high)?
    } else {
        Vec::new()
    };
    if c.at != data.len() {
        return Err(invalid("trailing dictionary index"));
    }
    Ok((dictionary, subwords))
}

fn parse_chunks(
    c: &mut Cursor<'_>,
    data: &[u8],
    low: u64,
    high: u64,
) -> io::Result<Vec<ChunkEntry>> {
    let count = c.u32()? as usize;
    if count > data.len() / 20 {
        return Err(invalid("invalid dictionary chunk count"));
    }
    let mut entries: Vec<ChunkEntry> = Vec::with_capacity(count);
    for _ in 0..count {
        let first_len = c.u32()? as usize;
        let first = c.take(first_len)?.to_vec();
        let offset = c.u64()?;
        let len = c.u32()?;
        let crc = c.u32()?;
        if offset < low
            || offset.checked_add(len as u64).is_none_or(|end| end > high)
            || entries.last().is_some_and(|p| p.first >= first)
        {
            return Err(invalid("invalid dictionary chunk"));
        }
        entries.push(ChunkEntry {
            first,
            offset,
            len,
            crc,
        });
    }
    Ok(entries)
}

fn tokenizer_of(code: u32) -> io::Result<Tokenizer> {
    Ok(match code {
        0 => Tokenizer::WordV4,
        1 => Tokenizer::WordV3,
        2 => Tokenizer::WordV2,
        3 => Tokenizer::WordV1,
        4 => Tokenizer::WordV0,
        5 => Tokenizer::Whitespace,
        6 => Tokenizer::Smartcn,
        7 => Tokenizer::Kuromoji,
        8 => Tokenizer::Nori,
        9 => Tokenizer::PreTokenizedArray,
        _ => return Err(invalid("unknown field tokenizer")),
    })
}

fn lengths_cell(lengths: Vec<u32>) -> std::sync::OnceLock<Vec<u32>> {
    let cell = std::sync::OnceLock::new();
    let _ = cell.set(lengths);
    cell
}

async fn read_exact(source: &dyn RangeRead, range: Range<u64>) -> io::Result<Bytes> {
    if range.start > range.end || range.end > source.len() {
        return Err(invalid("invalid object range"));
    }
    let length = range.end - range.start;
    let data = source.read(range).await?;
    if data.len() as u64 != length {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "short object range read",
        ));
    }
    Ok(data)
}

/// Window candidates `(window, bound)` that are visited in descending-bound order
/// (ties by window) but sorted only as far as the visit reaches. The order is
/// strict and total, so every visit sequence matches a full sort.
struct Ranked {
    items: Vec<(usize, f64)>,
    sorted: usize,
}

impl Ranked {
    fn new(items: Vec<(usize, f64)>) -> Self {
        Self { items, sorted: 0 }
    }

    fn sorted(items: Vec<(usize, f64)>) -> Self {
        let sorted = items.len();
        Self { items, sorted }
    }

    fn cmp(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
        b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    /// The `i`th window in visit order.
    fn get(&mut self, i: usize) -> (usize, f64) {
        if i >= self.sorted {
            let target = (self.sorted * 2).max(i + 1).max(64).min(self.items.len());
            let tail = &mut self.items[self.sorted..];
            let count = target - self.sorted;
            if count < tail.len() {
                tail.select_nth_unstable_by(count - 1, Self::cmp);
            }
            tail[..count].sort_unstable_by(Self::cmp);
            self.sorted = target;
        }
        self.items[i]
    }
}

#[cfg(test)]
mod subword_memo_tests {
    use super::*;

    fn chunk(words: usize) -> SubwordPairs {
        let pairs: Vec<(Box<str>, u64)> = (0..words)
            .map(|w| (format!("w{w:06}").into(), (w as u64) << DF_BITS | 1))
            .collect();
        let encoded = subword::encode(&pairs).unwrap();
        assert_eq!(encoded.len(), 1);
        Arc::new(subword::decode(&encoded[0].1, encoded[0].0.as_bytes()).unwrap())
    }

    #[test]
    fn the_memo_counts_its_decoded_bytes_and_resets_at_its_budget() {
        let one = chunk(300);
        // A decoded pair costs a handle and a share of one word, not a copied word.
        assert!(one.bytes() < 300 * 80, "{}", one.bytes());
        let mut memo = SubwordMemo::default();
        let budget = one.bytes() * 3 + 1;
        memo.admit(vec![(0, one.clone())], budget);
        assert_eq!(memo.bytes, one.bytes());
        memo.admit(vec![(1, one.clone()), (2, one.clone())], budget);
        assert_eq!((memo.chunks.len(), memo.bytes), (3, one.bytes() * 3));
        // The fourth does not fit: the memo resets and keeps only the new chunk.
        memo.admit(vec![(3, one.clone())], budget);
        assert_eq!((memo.chunks.len(), memo.bytes), (1, one.bytes()));
        // Re-admitting a held chunk does not double-count it.
        memo.admit(vec![(3, one.clone())], budget);
        assert_eq!(memo.bytes, one.bytes());
        // A chunk over the budget alone is still kept.
        memo.admit(vec![(4, one.clone())], 1);
        assert_eq!((memo.chunks.len(), memo.bytes), (1, one.bytes()));
    }

    #[test]
    fn a_group_shares_one_word_across_its_handles() {
        let pairs: Vec<(Box<str>, u64)> = (0..1000u64)
            .map(|h| ("com".into(), (h << DF_BITS) | 1))
            .collect();
        let encoded = subword::encode(&pairs).unwrap();
        let chunk = subword::decode(&encoded[0].1, b"com").unwrap();
        assert_eq!(chunk.lookup("com", false).count(), 1000);
        assert_eq!(chunk.lookup("co", true).count(), 1000);
        assert_eq!(chunk.lookup("coma", false).count(), 0);
        assert!(chunk.bytes() < 1000 * 9 + 200, "{}", chunk.bytes());
    }
}

#[cfg(test)]
mod posting_cache_tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn scoring_seek_visits_loaded_frames_in_order_across_window_edges() {
        let entries = [(4, 128), (129, 255), (300, 510), (511, 640)];
        let blocks = entries
            .map(|(first, last)| BlockMeta {
                first,
                last,
                count: 2,
                max_tf: 1,
                min_length: 1,
                offset: 0,
                size: 0,
                crc: 0,
                positions: 0,
                positions_size: 0,
                positions_crc: 0,
            })
            .to_vec();
        let params = FtsParams::default();
        let mut term = SearchTerm::new(
            Arc::new(TermMeta { df: 8, blocks }),
            TermWeight::new(1, 8, &CorpusStats::default(), &params),
            false,
        );
        term.postings = entries
            .into_iter()
            .map(|(first, last)| Some(vec![(first, 1), (last, 1)].into()))
            .collect();
        term.postings[2] = None;

        for (window, end, expected) in [
            (0, 128, &[0][..]),
            (1, 256, &[0, 1][..]),
            (2, 384, &[][..]),
            (3, 512, &[3][..]),
            (4, 640, &[3][..]),
            (5, 641, &[3][..]),
            (6, 769, &[][..]),
        ] {
            let actual: Vec<_> = term
                .scoring_blocks(window * BLOCK as u32, end)
                .map(|(index, _)| index)
                .collect();
            assert_eq!(actual, expected, "window {window}");
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn dense_candidate_bits_match_scalar_frequencies(
            frequencies in proptest::collection::vec(prop_oneof![Just(0u8), any::<u8>()], 0..=64),
        ) {
            let expected = frequencies
                .iter()
                .enumerate()
                .fold(0u64, |bits, (i, &tf)| bits | (u64::from(tf != 0) << i));
            prop_assert_eq!(frequency_presence(&frequencies), expected);
        }

        #[test]
        fn a_window_bound_is_never_below_a_score_it_covers(
            k1 in 0.001f32..32.0,
            b in 0.0f32..=1.0,
            average in 1.0f64..10_000.0,
            seed in 0usize..5000,
        ) {
            let params = FtsParams { k1, b, ..FtsParams::default() };
            let stats = CorpusStats {
                total_docs: 1_000_003,
                average_doc_length: average,
                ..Default::default()
            };
            let table = Arc::new(Saturation::new(&stats, &params));
            let lengths: Vec<_> = (0..2 * BLOCK + 13).map(|row| {
                [1, 2, 9, 37, 38, 120, 1023, 1024, 5000][(row + seed) % 9]
            }).collect();
            let mut values = vec![0; lengths.len()];
            let mut overflow = Vec::new();
            for (row, value) in values.iter_mut().enumerate() {
                if (BLOCK..2 * BLOCK).contains(&row) { continue; }
                let tf = (1 + (seed + row) % 400) as u32;
                *value = tf.min(u32::from(u8::MAX)) as u8;
                if *value == u8::MAX { overflow.push((row as u32, tf)); }
            }
            let mut dense = DenseFrequencies {
                values: values.into(),
                overflow: overflow.into(),
                frontier_start: Box::default(),
                frontier: Box::default(),
                bounds: Default::default(),
            };
            dense.frontiers(&lengths);
            let dense_bounds = dense.bounds(&table);
            prop_assert_eq!(dense_bounds[1], -1.0);
            for (qf, df) in [(1, 1), (1, 977), (2, 40_000), (3, 999_999)] {
                let weight = TermWeight::new(qf, df, &stats, &params);
                for (row, &length) in lengths.iter().enumerate() {
                    let tf = dense.get(row as u32);
                    let score = f64::from(weight.score_cached(tf, length, &table));
                    let factor = if tf > 0 { table.factor(tf, length) } else { 0.0 };
                    prop_assert!(weight.bound(factor) >= score, "row {row}, tf {tf}, length {length}");
                    prop_assert!(weight.bound(f64::from(dense_bounds[row / BLOCK].max(0.0))) >= score,
                        "dense row {row}, tf {tf}, length {length}");
                }
            }
        }
    }

    fn tables_docs(rows: usize) -> Vec<Vec<Token>> {
        (0..rows)
            .map(|row| {
                let mut words = vec!["common"; 1 + row % 3];
                // "gap" skips the first, third, and fourth windows entirely.
                if (128..256).contains(&row) || (640..700).contains(&row) {
                    words.extend(["gap"; 2]);
                }
                if row % 211 == 5 {
                    words.push("rare");
                }
                words.extend(vec!["pad"; row % 9]);
                words
                    .into_iter()
                    .enumerate()
                    .map(|(i, w)| Token::new(w, i as u32))
                    .collect()
            })
            .collect()
    }

    /// No table may show -1 (no posting) or 0 where its term scores: skipping such a window
    /// would drop the term's contribution.
    #[test]
    fn window_tables_never_hide_a_window_where_the_term_scores() {
        futures::executor::block_on(async {
            let params = FtsParams::default();
            // 5,197 rows: the last window holds 77 rows, which is not a multiple of 64.
            let docs = tables_docs(5_197);
            let mut builder = SegmentBuilder::new(false);
            for doc in &docs {
                builder.add_document(doc).unwrap();
            }
            let reader =
                SegmentReader::open(Arc::new(MemoryRangeRead::from(builder.finish().unwrap())))
                    .await
                    .unwrap();
            let stats = CorpusStats::from_documents(&docs);
            let saturation = reader.saturation(&stats, &params);
            let windows = docs.len().div_ceil(BLOCK);
            // Windows where each term has a posting, and the exact best score and factor there.
            let postings = |word: &str| {
                let mut best = vec![0.0f64; windows];
                let mut present = vec![false; windows];
                for (row, doc) in docs.iter().enumerate() {
                    let tf = doc.iter().filter(|t| t.text == word).count() as u32;
                    if tf > 0 {
                        let w = row / BLOCK;
                        present[w] = true;
                        best[w] = best[w].max(saturation.factor(tf, doc.len() as u32));
                    }
                }
                (present, best)
            };
            // Sparse: the term-maxima table, with and without decoded frames.
            for word in ["common", "gap", "rare"] {
                let id = reader.term(word).await.unwrap().unwrap();
                let meta = reader.load([id]).await.unwrap().remove(&id).unwrap();
                let term = SearchTerm::new(
                    meta.clone(),
                    TermWeight::new(1, u64::from(meta.df), &stats, &params),
                    false,
                );
                let (present, best) = postings(word);
                let table = reader.term_maxima(&saturation, &term, windows);
                for w in 0..windows {
                    if present[w] {
                        assert!(table[w] >= best[w] && table[w] > 0.0, "sparse {word} {w}");
                    } else {
                        // An undecoded frame bounds every window its block spans, so a window
                        // without a posting may show any bound, but never NaN.
                        assert!(!table[w].is_nan(), "sparse {word} window {w}");
                    }
                }
            }
            // Dense: build the frequency arrays, then check the table they give.
            reader.dense_select.lock().unwrap().terms = 0;
            let query = Query::new(crate::tokenize("common gap rare", &params), false);
            for _ in 0..3 {
                reader
                    .search_prefetched(&query, &stats, &params, 10, None)
                    .await
                    .unwrap();
            }
            let dense_terms: Vec<_> = reader
                .dense
                .read()
                .unwrap()
                .iter()
                .map(|(&id, dense)| (id, dense.clone()))
                .collect();
            assert!(!dense_terms.is_empty(), "a dense array was built");
            for word in ["common", "gap", "rare"] {
                let id = reader.term(word).await.unwrap().unwrap();
                let Some((_, dense)) = dense_terms.iter().find(|(d, _)| *d == id) else {
                    continue;
                };
                let (present, best) = postings(word);
                let table = dense.bounds(&saturation);
                for w in 0..windows {
                    if present[w] {
                        assert!(
                            f64::from(table[w]) >= best[w] && table[w] > 0.0,
                            "dense {word} {w}"
                        );
                    } else {
                        assert_eq!(table[w], -1.0, "dense {word} empty window {w}");
                    }
                }
            }
            // Exact: small terms record the best row score of every window they occupy.
            let fresh = SegmentReader::open(Arc::new(MemoryRangeRead::from({
                let mut builder = SegmentBuilder::new(false);
                for doc in &docs {
                    builder.add_document(doc).unwrap();
                }
                builder.finish().unwrap()
            })))
            .await
            .unwrap();
            fresh.dense_select.lock().unwrap().terms = MAX_DENSE_TERMS;
            let query = Query::new(crate::tokenize("gap rare common", &params), false);
            EXACT_TABLES.with(|t| t.borrow_mut().clear());
            // No floor, so no window is pruned and every table is complete.
            fresh
                .search_prefetched(&query, &stats, &params, 10, None)
                .await
                .unwrap();
            let recorded = EXACT_TABLES.with(|t| t.borrow().clone());
            assert!(!recorded.is_empty(), "the small-term scan ran");
            for (df, table) in recorded {
                let word = ["common", "gap", "rare"]
                    .into_iter()
                    .find(|word| {
                        docs.iter()
                            .filter(|d| d.iter().any(|t| t.text == *word))
                            .count() as u64
                            == df
                    })
                    .unwrap();
                let id = fresh.term(word).await.unwrap().unwrap();
                let meta = fresh.load([id]).await.unwrap().remove(&id).unwrap();
                let weight = TermWeight::new(1, u64::from(meta.df), &stats, &params);
                for (w, &value) in table.iter().enumerate() {
                    let exact = docs[w * BLOCK..((w + 1) * BLOCK).min(docs.len())]
                        .iter()
                        .map(|doc| {
                            let tf = doc.iter().filter(|t| t.text == word).count() as u32;
                            f64::from(weight.score_cached(tf, doc.len() as u32, &saturation))
                        })
                        .fold(0.0, f64::max);
                    assert_eq!(value, exact, "exact {word} window {w}");
                }
            }
        });
    }

    /// A full cache still admits what a query needs, and the search stays exact while its own
    /// compact entries are evicted by the next admission.
    #[test]
    fn search_stays_exact_when_the_bound_cache_is_full_and_evicting() {
        futures::executor::block_on(async {
            let params = FtsParams::default();
            let docs = tables_docs(5_197);
            let mut builder = SegmentBuilder::new(false);
            for doc in &docs {
                builder.add_document(doc).unwrap();
            }
            let reader =
                SegmentReader::open(Arc::new(MemoryRangeRead::from(builder.finish().unwrap())))
                    .await
                    .unwrap();
            let stats = CorpusStats::from_documents(&docs);
            let saturation = reader.saturation(&stats, &params);
            // Fill the budget with unrelated entries, oldest first.
            let lengths = vec![1u32; 128 * 1024];
            let filler = |offset: u64| {
                let postings = (0..1024).step_by(2).map(|w| ((w * 128) as u32, 1));
                saturation.compact_maxima(offset, postings, &lengths, 128, 1024)
            };
            filler(1 << 40).unwrap();
            let charge = saturation.bound_bytes();
            // Three times what the budget holds, so the fillers evict each other many times.
            let fillers = (3 * Saturation::MAX_BOUND_BYTES / charge) as u64;
            for offset in (1 << 40) + 1..(1 << 40) + fillers {
                filler(offset).unwrap();
            }
            assert!(
                (saturation.compact_entries() as u64) < fillers,
                "the early fillers were evicted"
            );
            assert!(saturation.bound_bytes() <= Saturation::MAX_BOUND_BYTES);
            assert!(
                saturation.bound_bytes() + Saturation::MAX_BOUND_BYTES / 16 + 2 * charge
                    > Saturation::MAX_BOUND_BYTES,
                "the cache is full"
            );
            let query = Query::new(crate::tokenize("gap rare common", &params), false);
            let expected = |k: usize| {
                let mut all: Vec<_> = docs
                    .iter()
                    .enumerate()
                    .map(|(row, doc)| SearchHit {
                        row: row as u32,
                        score: crate::score_document(doc, &query, &stats, &params),
                    })
                    .filter(|h| h.score > 0.0)
                    .collect();
                all.sort_unstable_by(|a, b| b.cmp(a));
                all.truncate(k);
                all
            };
            for k in [3, 10, 50] {
                let reference = expected(k);
                let threshold = SearchThreshold::new(k);
                threshold.raise(reference.last().unwrap().score);
                let hits = reader
                    .search_prefetched_shared(&query, &stats, &params, None, &threshold)
                    .await
                    .unwrap();
                assert_eq!(
                    hits.iter()
                        .map(|h| (h.row, h.score.to_bits()))
                        .collect::<Vec<_>>(),
                    reference
                        .iter()
                        .map(|h| (h.row, h.score.to_bits()))
                        .collect::<Vec<_>>(),
                    "k={k}"
                );
            }
            assert!(saturation.bound_bytes() <= Saturation::MAX_BOUND_BYTES);
        });
    }

    /// A stratum ceiling narrowed to `f32` must round up: every row's exact `f64` factor stays
    /// at or under its bucket's ceiling. One ulp too low would let a gate drop a tied row.
    #[test]
    fn stratum_ceilings_never_sit_below_an_exact_factor() {
        let rows = 40 * BLOCK + 17;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let lengths: Vec<u32> = (0..rows).map(|_| 1 + (next() % 300) as u32).collect();
        let values: Vec<u8> = (0..rows).map(|_| (next() % 12) as u8).collect();
        let dense = DenseFrequencies {
            values: values.clone().into(),
            overflow: Box::default(),
            frontier_start: Box::default(),
            frontier: Box::default(),
            bounds: Default::default(),
        };
        let stats = CorpusStats {
            total_docs: rows as u64,
            average_doc_length: 150.0,
            ..Default::default()
        };
        let params = FtsParams::default();
        let saturation = Arc::new(Saturation::new(&stats, &params));
        let codes: Vec<u16> = (0..rows).map(|_| (next() % 64) as u16).collect();
        let weights: Vec<f64> = (0..64).map(f64::from).collect();
        let layout = crate::BoostLayout::new("s:popularity", &codes, &weights);
        assert!(layout.bands() > 1);
        let (ceilings, _) = dense.boost_bounds(&saturation, &layout, 7, &lengths);
        let mut rounded_down = 0;
        for row in 0..rows {
            if values[row] == 0 {
                continue;
            }
            let factor = saturation.factor(u32::from(values[row]), lengths[row]);
            let ceiling = f64::from(ceilings[layout.bucket(row)]);
            assert!(ceiling >= factor, "row {row}: {ceiling} under {factor}");
            rounded_down += usize::from(f64::from(factor as f32) < factor);
        }
        // The input must be one where plain narrowing would have rounded some factor down.
        assert!(rounded_down > 0);
    }

    #[test]
    fn dense_frontier_groups_equal_frequencies_within_each_window() {
        let mut values = vec![0; BLOCK + 3];
        let mut lengths = vec![0; BLOCK + 3];
        values[..8].copy_from_slice(&[2, 2, 1, 3, 4, 255, 255, 255]);
        lengths[..8].copy_from_slice(&[10, 7, 7, 8, 9, 60, 60, 40]);
        values[BLOCK..].copy_from_slice(&[2, 2, 1]);
        lengths[BLOCK..].copy_from_slice(&[15, 14, 13]);
        let mut dense = DenseFrequencies {
            values: values.into(),
            overflow: vec![(5, 255), (6, 300), (7, 256)].into(),
            frontier_start: Box::default(),
            frontier: Box::default(),
            bounds: Default::default(),
        };

        dense.frontiers(&lengths);
        assert_eq!(&*dense.frontier_start, &[0, 5, 7]);
        assert_eq!(
            &*dense.frontier,
            &[
                (300, 60),
                (256, 40),
                (4, 9),
                (3, 8),
                (2, 7),
                (2, 14),
                (1, 13)
            ]
        );
    }

    /// Window 0 holds the highest frequencies and later windows lower ones, so a frontier that
    /// kept a window's minimum lengths for the next (a missed reset) would bound them wrongly.
    /// With `b = 0` the score ignores length, so the answer must still match the exhaustive scorer.
    /// (A stale length only loosens a bound, so the frontier unit test above is what fails
    /// without the reset; this one guards the ranking end to end.)
    #[test]
    fn dense_frontier_resets_between_windows_and_ranks_like_the_exhaustive_scorer() {
        futures::executor::block_on(async {
            let params = FtsParams {
                b: 0.0,
                ..FtsParams::default()
            };
            let mut state = 0x2545_f491_4f6c_dd1du64;
            let docs: Vec<_> = (0..BLOCK * 24)
                .map(|row| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let ceiling = if row < BLOCK {
                        40
                    } else {
                        1 + (row / BLOCK) % 5
                    };
                    let tf = 1 + (state >> 33) as usize % ceiling;
                    let filler = (state >> 20) as usize % 60;
                    let mut tokens = vec![crate::Token::new("common", 0); tf];
                    tokens.extend(vec![crate::Token::new("filler", 0); filler]);
                    tokens
                })
                .collect();
            let mut builder = SegmentBuilder::new(false);
            for doc in &docs {
                builder.add_document(doc).unwrap();
            }
            let reader =
                SegmentReader::open(Arc::new(MemoryRangeRead::from(builder.finish().unwrap())))
                    .await
                    .unwrap();
            let stats = CorpusStats::from_documents(&docs);
            let query = Query::new(crate::tokenize("common", &params), false);
            for k in [1, 10, 300] {
                let (hits, _) = reader
                    .search_prefetched_with_metrics(&query, &stats, &params, k, None)
                    .await
                    .unwrap();
                let mut all: Vec<_> = (0..docs.len() as u32)
                    .map(|row| SearchHit {
                        row,
                        score: crate::score_document(&docs[row as usize], &query, &stats, &params),
                    })
                    .collect();
                all.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.row.cmp(&b.row)));
                all.truncate(k);
                assert_eq!(hits, all, "k = {k}");
            }
        });
    }

    #[test]
    fn ranked_visits_windows_like_a_full_sort() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for len in [0usize, 1, 5, 63, 64, 65, 200, 1_000, 5_000] {
            let items: Vec<(usize, f64)> = (0..len)
                .map(|w| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (w, ((state >> 40) % 50) as f64 / 4.0)
                })
                .collect();
            let mut expected = items.clone();
            expected.sort_unstable_by(Ranked::cmp);
            let mut ranked = Ranked::new(items);
            let visited: Vec<_> = (0..len).map(|i| ranked.get(i)).collect();
            assert_eq!(visited, expected);
        }
    }

    #[test]
    fn memo_reports_its_actual_charge_as_it_grows_and_shrinks() {
        let mut memo = DecodedPostings {
            limit: 4 << 20,
            ..Default::default()
        };
        assert_eq!(memo.charge(), 0);
        assert_eq!(memo.report(), None, "a small change is not reported");
        let block = || -> Postings { (0..128u32).map(|row| (row, 1)).collect::<Vec<_>>().into() };
        let mut reports = Vec::new();
        for offset in 0..20_000u64 {
            memo.insert(offset, block(), true);
            reports.extend(memo.report());
        }
        // Dense blocks beyond the limit evict older ones, so the charge stays bounded.
        assert!(memo.dense_bytes <= memo.limit);
        assert!(reports.len() > 1, "growth is reported in steps");
        let last = *reports.last().unwrap();
        assert!(last >= memo.dense_bytes as u64);
        assert!(last <= memo.limit as u64 + (memo.blocks.len() * 200) as u64 + (1 << 20));
        assert_eq!(memo.reported, last);
    }

    #[test]
    fn dense_overflow_stays_sorted_when_only_later_blocks_are_memoized() {
        futures::executor::block_on(async {
            let params = FtsParams::default();
            let docs: Vec<_> = (0..4 * BLOCK)
                .map(|_| crate::tokenize(&"common ".repeat(300), &params))
                .collect();
            let mut builder = SegmentBuilder::new(false);
            for doc in &docs {
                builder.add_document(doc).unwrap();
            }
            let reader =
                SegmentReader::open(Arc::new(MemoryRangeRead::from(builder.finish().unwrap())))
                    .await
                    .unwrap();
            reader.ensure_lengths().await.unwrap();
            let id = reader.lookup(&["common"]).await.unwrap()[0].unwrap();
            let meta = reader.load([id]).await.unwrap()[&id].clone();
            assert!(meta.blocks.len() >= 4);
            // Warm the memo with the last block only; earlier blocks are read.
            let last = meta.blocks.last().unwrap();
            let raw = reader
                .read_ranges(
                    std::iter::once(last.offset..last.offset + u64::from(last.size)).collect(),
                )
                .await
                .unwrap();
            let postings: Postings = reader.decode_posting_entries(last, &raw[0]).unwrap().into();
            reader
                .decoded
                .lock()
                .unwrap()
                .insert(last.offset, postings, true);
            let dense = reader.build_dense(&meta).await.unwrap();
            for row in 0..docs.len() as u32 {
                assert_eq!(dense.get(row), 300, "row {row}");
            }
        });
    }

    #[test]
    fn window_maxima_are_charged_as_they_grow_and_not_reserved_up_front() {
        futures::executor::block_on(async {
            let params = FtsParams::default();
            let docs: Vec<_> = (0..16_384)
                .map(|row| {
                    crate::tokenize(&format!("common t{} u{}", row % 7, row % 1000), &params)
                })
                .collect();
            let mut builder = SegmentBuilder::new(false);
            for doc in &docs {
                builder.add_document(doc).unwrap();
            }
            let reader =
                SegmentReader::open(Arc::new(MemoryRangeRead::from(builder.finish().unwrap())))
                    .await
                    .unwrap();
            // A flat worst case (about 16 MB per reader) once made a namespace of a few dozen
            // segments overflow the decoded cache, which then evicted its readers on every query.
            assert!(
                reader.resident_bytes() < 4 << 20,
                "{}",
                reader.resident_bytes()
            );
            let reported = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let hook = reported.clone();
            reader.set_memo_charge(
                1 << 30,
                Arc::new(move |bytes| hook.store(bytes, std::sync::atomic::Ordering::Relaxed)),
            );
            let stats = CorpusStats::from_documents(&docs);
            let mut last = 0;
            for text in ["common", "t3", "u17", "u999 t2", "common u5 t1"] {
                let query = Query::new(crate::tokenize(text, &params), false);
                reader
                    .search_prefetched(&query, &stats, &params, 10, None)
                    .await
                    .unwrap();
                let saturation = reader.saturation.lock().unwrap().clone().unwrap();
                let bounds = saturation.bound_bytes();
                // The memo charge follows the bound cache exactly, so the cache cannot be
                // under-charged however far the cache grows.
                let memo = reader.decoded.lock().unwrap();
                assert_eq!(memo.bounds, bounds, "{text}");
                assert!(memo.charge() >= bounds as u64, "{text}");
                assert!(bounds >= last, "{text}: the bound cache only grows");
                last = bounds;
            }
            assert!(last > 0, "searches remember window maxima");
            assert!(last <= Saturation::MAX_BOUND_BYTES * 2);
            // A reported charge (a step of at least 1 MiB or an eighth) never exceeds the truth.
            assert!(
                reported.load(std::sync::atomic::Ordering::Relaxed)
                    <= reader.decoded.lock().unwrap().charge()
            );
        });
    }

    #[test]
    fn pruned_dense_frames_do_not_receive_cache_second_chances() {
        futures::executor::block_on(async {
            let params = FtsParams::default();
            let docs: Vec<_> = (0..32_768)
                .map(|row| {
                    crate::tokenize(if row < 10 { "common jackpot" } else { "common" }, &params)
                })
                .collect();
            let mut builder = SegmentBuilder::new(false);
            for doc in &docs {
                builder.add_document(doc).unwrap();
            }
            let reader =
                SegmentReader::open(Arc::new(MemoryRangeRead::from(builder.finish().unwrap())))
                    .await
                    .unwrap();
            // These tests exercise the posting memo: keep the frequency arrays off.
            reader.dense_select.lock().unwrap().terms = MAX_DENSE_TERMS;
            let stats = CorpusStats::from_documents(&docs);
            reader
                .search_prefetched(
                    &Query::new(crate::tokenize("common", &params), false),
                    &stats,
                    &params,
                    docs.len(),
                    None,
                )
                .await
                .unwrap();
            {
                let mut memo = reader.decoded.lock().unwrap();
                for cached in memo.blocks.values_mut() {
                    cached.recent = false;
                }
            }
            let query = Query::new(crate::tokenize("common jackpot", &params), false);
            let (hits, metrics) = reader
                .search_prefetched_with_metrics(&query, &stats, &params, 10, None)
                .await
                .unwrap();
            let expected: Vec<_> = (0..10)
                .map(|row| SearchHit {
                    row,
                    score: crate::score_document(&docs[row as usize], &query, &stats, &params),
                })
                .collect();
            assert_eq!(hits, expected);
            assert!(metrics.windows_pruned > 200, "{metrics:?}");
            let memo = reader.decoded.lock().unwrap();
            let dense = memo.blocks.values().filter(|cached| cached.dense).count();
            let probed = memo
                .blocks
                .values()
                .filter(|cached| cached.dense && cached.recent)
                .count();
            assert!(probed > 0 && probed < dense / 4, "{probed}/{dense}");
        });
    }

    #[test]
    fn later_queries_rebuild_tighter_bounds_from_decoded_frames() {
        futures::executor::block_on(async {
            let params = FtsParams::default();
            let docs: Vec<_> = (0..16_384)
                .map(|row| {
                    if row % 128 == 0 {
                        let mut tokens = vec![crate::Token::new("common", 0); 16];
                        tokens.extend(vec![crate::Token::new("filler", 0); 128]);
                        tokens
                    } else {
                        vec![crate::Token::new("common", 0)]
                    }
                })
                .collect();
            let mut builder = SegmentBuilder::new(false);
            for doc in &docs {
                builder.add_document(doc).unwrap();
            }
            let reader =
                SegmentReader::open(Arc::new(MemoryRangeRead::from(builder.finish().unwrap())))
                    .await
                    .unwrap();
            // These tests exercise the posting memo: keep the frequency arrays off.
            reader.dense_select.lock().unwrap().terms = MAX_DENSE_TERMS;
            let stats = CorpusStats::from_documents(&docs);
            let saturation = reader.saturation(&stats, &params);
            let id = reader.term("common").await.unwrap().unwrap();
            let meta = reader.load([id]).await.unwrap().remove(&id).unwrap();
            let key = meta.blocks[0].offset;
            let coarse = meta
                .blocks
                .iter()
                .map(|b| saturation.factor(b.max_tf, b.min_length))
                .fold(0.0, f64::max);
            let query = Query::new(crate::tokenize("common", &params), false);
            reader
                .search_prefetched(&query, &stats, &params, docs.len(), None)
                .await
                .unwrap();
            assert!(
                saturation.maxima.read().unwrap().term(key).is_none(),
                "new frame maxima invalidate the original directory-only summary"
            );
            let hits = reader
                .search_prefetched(&query, &stats, &params, 10, None)
                .await
                .unwrap();
            let tightened = saturation.maxima.read().unwrap().term(key).unwrap();
            assert!(tightened.iter().copied().fold(0.0, f64::max) < coarse);
            let mut expected: Vec<_> = docs
                .iter()
                .enumerate()
                .map(|(row, doc)| SearchHit {
                    row: row as u32,
                    score: crate::score_document(doc, &query, &stats, &params),
                })
                .collect();
            expected.sort_unstable_by(|a, b| b.cmp(a));
            expected.truncate(10);
            assert_eq!(hits, expected);
        });
    }

    #[test]
    fn posting_window_slices_match_partition_points() {
        // Dense blocks (one window per bucket), wide sparse blocks (several windows per
        // bucket), single-window blocks, and blocks that start or end mid-window.
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..400u64 {
            let n = 1 + (next() % BLOCK as u64) as usize;
            let spread = [1u64, 3, 40, 900, 100_000][(case % 5) as usize];
            let mut row = (next() % 5000) as u32;
            let entries: Vec<(u32, u32)> = (0..n)
                .map(|i| {
                    if i > 0 {
                        row += 1 + (next() % spread) as u32;
                    }
                    (row, 1 + (next() % 4) as u32)
                })
                .collect();
            let postings: Postings = entries.clone().into();
            let (first, last) = (
                entries[0].0 as usize / BLOCK,
                entries[n - 1].0 as usize / BLOCK,
            );
            for window in first..=last {
                let (start, end) = ((window * BLOCK) as u32, ((window + 1) * BLOCK) as u32);
                let lo = entries.partition_point(|&(r, _)| r < start);
                let hi = entries.partition_point(|&(r, _)| r < end);
                assert_eq!(postings.window(window), &entries[lo..hi], "case {case}");
            }
        }
    }

    #[test]
    fn dense_clock_is_bounded_and_cannot_evict_sparse_frames() {
        let mut memo = DecodedPostings::default();
        let postings: Postings = vec![(0, 1); BLOCK].into();
        memo.insert(0, postings.clone(), false);
        let capacity = MEMO_POSTING_BYTES / (BLOCK * 8);
        for offset in 1..=capacity as u64 {
            memo.insert(offset, postings.clone(), true);
        }
        assert!(memo.get(1).is_some());
        memo.insert(capacity as u64 + 1, postings.clone(), true);
        assert!(memo.get(1).is_some(), "a read earns a second chance");
        assert!(memo.get(2).is_none());
        for offset in capacity as u64 + 2..=capacity as u64 * 2 {
            memo.insert(offset, postings.clone(), true);
        }
        assert!(memo.get(0).is_some());
        assert!(memo.get(capacity as u64 * 2).is_some());
        assert!(memo.bytes <= MEMO_POSTING_BYTES);
        assert!(memo.dense_bytes <= MEMO_POSTING_BYTES);
        assert!(memo.dense_order.len() <= capacity);
        assert_eq!(memo.order.len(), 1);
    }
}

#[cfg(test)]
mod sharded_build {
    use super::*;

    /// The builder as it was before postings were sharded: one ordered map, one document at a time.
    fn oracle(docs: &[Option<Vec<Token>>], positions: bool) -> SegmentBuilder {
        let mut builder = SegmentBuilder::new(positions);
        for tokens in docs {
            let row = builder.lengths.len() as u32;
            let Some(tokens) = tokens else {
                builder.lengths.push(0);
                continue;
            };
            builder.lengths.push(tokens.len().max(1) as u32);
            let mut terms: BTreeMap<&str, Vec<(u32, u32)>> = BTreeMap::new();
            for token in tokens {
                terms
                    .entry(&token.text)
                    .or_default()
                    .push((token.element, token.position));
            }
            for (term, mut found) in terms {
                found.sort_unstable();
                let entry = builder.postings.entry(term.into()).or_default();
                entry.positions.extend_from_slice(&found);
                entry.rows.push(row);
                entry.ends.push(entry.positions.len() as u32);
            }
        }
        builder
    }

    /// Deterministic documents: a few hot terms in most rows, a long tail of rare ones, several
    /// elements, repeated terms, non-ASCII text, empty documents, and missing ones.
    fn documents(rows: usize) -> Vec<Option<Vec<Token>>> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..rows)
            .map(|row| {
                if row % 17 == 3 {
                    return None;
                }
                let count = if row % 13 == 5 {
                    0
                } else {
                    (next() % 90) as usize
                };
                let mut element = 0;
                let mut position = 0;
                Some(
                    (0..count)
                        .map(|_| {
                            if next() % 11 == 0 {
                                element += 1;
                                position = 0;
                            }
                            position += 1;
                            let pick = next();
                            let text = match pick % 4 {
                                0 => format!("hot{}", pick >> 8 & 3),
                                1 => format!("café{}", pick >> 8 & 63),
                                _ => format!("rare{}", pick >> 8 & 0xfff),
                            };
                            Token {
                                text,
                                position,
                                element,
                            }
                        })
                        .collect(),
                )
            })
            .collect()
    }

    #[test]
    fn sharded_postings_give_the_same_bytes_as_one_ordered_map() {
        for positions in [true, false] {
            for rows in [0, 1, 15, 16, 17, 700, 2500] {
                let docs = documents(rows);
                let expected = oracle(&docs, positions).finish().unwrap();
                // One batch, several uneven batches, and one document at a time.
                let mut whole = SegmentBuilder::new(positions);
                whole.add_documents(&docs).unwrap();
                assert!(
                    whole.finish().unwrap() == expected,
                    "{rows} rows, one batch"
                );
                let mut split = SegmentBuilder::new(positions);
                for batch in docs.chunks(333) {
                    split.add_documents(batch).unwrap();
                }
                assert!(split.finish().unwrap() == expected, "{rows} rows, batches");
                if rows <= 700 {
                    let mut single = SegmentBuilder::new(positions);
                    for doc in &docs {
                        match doc {
                            Some(tokens) => single.add_document(tokens).map(|_| ()),
                            None => single.add_missing_document().map(|_| ()),
                        }
                        .unwrap();
                    }
                    assert!(single.finish().unwrap() == expected, "{rows} rows, singly");
                }
            }
        }
    }

    /// Real analysis: stemming, accent folding, string arrays, Unicode, empty and missing fields,
    /// and a few terms that appear in nearly every row.
    #[test]
    fn analyzed_text_gives_the_same_bytes_as_one_ordered_map() {
        const WORDS: [&str; 24] = [
            "the",
            "running",
            "runs",
            "Ran",
            "café",
            "Cafés",
            "naïve",
            "über",
            "日本語",
            "データ",
            "searching",
            "searches",
            "engines",
            "engine",
            "blowfish",
            "swimming",
            "ünïcödé",
            "a",
            "storage",
            "objects",
            "buckets",
            "bucket",
            "query",
            "queries",
        ];
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for params in [bf_text_params(false, false), bf_text_params(true, true)] {
            let docs: Vec<Option<Vec<Token>>> = (0..1500)
                .map(|row| match row % 11 {
                    0 => None,
                    1 => Some(crate::analysis::tokenize("", &params)),
                    _ => {
                        let elements = 1 + next() % 4;
                        let texts: Vec<String> = (0..elements)
                            .map(|_| {
                                let words = next() % 40;
                                (0..words)
                                    .map(|_| {
                                        // Squaring the pick makes the first words very hot.
                                        let pick = (next() % 24) as usize;
                                        WORDS[pick * pick / 24]
                                    })
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            })
                            .collect();
                        Some(crate::analysis::tokenize_array(&texts, &params))
                    }
                })
                .collect();
            for positions in [true, false] {
                let expected = oracle(&docs, positions).finish().unwrap();
                let mut sharded = SegmentBuilder::new(positions);
                for batch in docs.chunks(400) {
                    sharded.add_documents(batch).unwrap();
                }
                assert!(sharded.finish().unwrap() == expected, "{params:?}");
            }
        }
    }

    fn bf_text_params(stemming: bool, ascii_folding: bool) -> crate::FtsParams {
        crate::FtsParams {
            stemming,
            ascii_folding,
            ..crate::FtsParams::default()
        }
    }

    #[test]
    fn the_shard_count_does_not_change_the_bytes() {
        let docs = documents(900);
        let expected = oracle(&docs, true).finish().unwrap();
        for threads in [1, 2, 3, 7] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let bytes = pool.install(|| {
                let mut builder = SegmentBuilder::new(true);
                builder.add_documents(&docs).unwrap();
                builder.finish().unwrap()
            });
            assert!(bytes == expected, "{threads} threads");
        }
    }

    /// Run `body` on a dedicated pool of `threads`, so the parallel path runs on any machine.
    fn on_pool<R: Send>(threads: usize, body: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(body)
    }

    #[test]
    fn random_documents_match_the_oracle_on_every_pool_size() {
        for seed in 1..=24u64 {
            let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let vocabulary = 1 + (next() % 300) as usize;
            let docs: Vec<Option<Vec<Token>>> = (0..(20 + next() % 200))
                .map(|_| match next() % 9 {
                    0 => None,
                    _ => {
                        let n = next() % 30;
                        let words: Vec<String> = (0..n)
                            .map(|_| {
                                let pick = (next() % vocabulary as u64) as usize;
                                format!("w{}", pick * pick % vocabulary)
                            })
                            .collect();
                        Some(crate::analysis::tokenize(
                            &words.join(" "),
                            &bf_text_params(false, false),
                        ))
                    }
                })
                .collect();
            for positions in [true, false] {
                let expected = oracle(&docs, positions).finish().unwrap();
                for threads in [1, 2, 3, 7] {
                    let batch = 1 + (next() % 64) as usize;
                    let bytes = on_pool(threads, || {
                        let mut builder = SegmentBuilder::new(positions);
                        for chunk in docs.chunks(batch) {
                            builder.add_documents(chunk).unwrap();
                        }
                        builder.finish().unwrap()
                    });
                    assert!(
                        bytes == expected,
                        "seed {seed}, {threads} threads, positions {positions}"
                    );
                }
            }
        }
    }

    #[test]
    fn colliding_hashes_and_one_hot_shard_keep_the_bytes() {
        let docs = documents(600);
        for positions in [true, false] {
            let expected = oracle(&docs, positions).finish().unwrap();
            for threads in [2, 7] {
                let bytes = on_pool(threads, || {
                    let mut builder = SegmentBuilder::new(positions);
                    // Every term hashes to 0: one shard gets everything, and its map collides fully.
                    builder.hasher.degenerate = true;
                    builder.add_documents(&docs).unwrap();
                    builder.finish().unwrap()
                });
                assert!(
                    bytes == expected,
                    "{threads} threads, positions {positions}"
                );
            }
        }
    }

    #[test]
    fn each_builder_draws_its_own_hash_seed() {
        let seeds: std::collections::HashSet<u64> = (0..8)
            .map(|_| SegmentBuilder::new(false).hasher.seed)
            .collect();
        assert!(seeds.len() > 1);
    }
}

#[cfg(test)]
#[path = "bw39_experiment.rs"]
mod bw39_experiment;
#[cfg(test)]
#[path = "bw40_experiment.rs"]
mod bw40_experiment;
#[cfg(test)]
#[path = "experiments.rs"]
mod experiments;

#[cfg(test)]
mod finish_pins {
    use super::*;

    /// FNV-1a over the bytes, with the length: a stable fingerprint with no dependency.
    fn fingerprint(bytes: &[u8]) -> (u64, usize) {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            hash = (hash ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
        (hash, bytes.len())
    }

    /// Zipf-like documents with hot words, rare words, compounds (subword terms), accents,
    /// several elements, and empty and missing fields: enough terms for many dictionary chunks.
    fn corpus(rows: usize) -> Vec<Option<Vec<Token>>> {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let params = crate::FtsParams::default();
        (0..rows)
            .map(|i| match next() % 17 {
                0 => None,
                1 => Some(crate::analysis::tokenize("", &params)),
                _ => {
                    let elements = 1 + next() % 3;
                    let texts: Vec<String> = (0..elements)
                        .map(|_| {
                            (0..next() % 60)
                                .map(|_| {
                                    let pick = next() % 20_000;
                                    match pick % 11 {
                                        0 => format!("w{}-x{}", pick % 97, pick % 13),
                                        1 => format!("café{}", pick % 500),
                                        2 => "the".to_string(),
                                        3 => format!("hot{}", pick % 7),
                                        _ => format!(
                                            "t{}",
                                            (pick * pick / 20_000) % 9_000 + (i % 3) as u64
                                        ),
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .collect();
                    Some(crate::analysis::tokenize_array(&texts, &params))
                }
            })
            .collect()
    }

    fn build(docs: &[Option<Vec<Token>>], positions: bool, threads: usize) -> Vec<u8> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut builder = SegmentBuilder::new(positions);
                for batch in docs.chunks(300) {
                    builder.add_documents(batch).unwrap();
                }
                builder.finish().unwrap()
            })
    }

    /// The bytes `finish` wrote before it ran on the pool (fingerprints taken from v0.1.170),
    /// on every pool size.
    #[test]
    fn finish_bytes_do_not_depend_on_the_pool() {
        let docs = corpus(6_000);
        let mut seen = vec![];
        for positions in [true, false] {
            let first = fingerprint(&build(&docs, positions, 1));
            for threads in [2, 3, 8] {
                assert_eq!(
                    fingerprint(&build(&docs, positions, threads)),
                    first,
                    "{threads} threads, positions {positions}"
                );
            }
            seen.push(first);
        }
        assert_eq!(
            seen, PINNED,
            "finish no longer writes the bytes v0.1.170 wrote"
        );
    }

    /// The one-pass `finish` writes the very bytes the two-step path (the builder's colocated
    /// layout, then `bundle::bundle`'s decode and re-layout) wrote, for segments of one row, of a
    /// partial block, of many blocks, and with terms long enough to sit outside their bundles.
    #[test]
    fn one_pass_finish_matches_the_colocated_then_bundled_path() {
        for rows in [1usize, 2, 130, 3_000, 12_000] {
            let docs = corpus(rows);
            for positions in [true, false] {
                let build = || {
                    let mut builder = SegmentBuilder::new(positions);
                    for batch in docs.chunks(300) {
                        builder.add_documents(batch).unwrap();
                    }
                    builder
                };
                let two_step =
                    bundle::bundle(build().finish_colocated_impl(true).unwrap(), true).unwrap();
                let one_pass = build().finish().unwrap();
                assert_eq!(
                    fingerprint(&one_pass),
                    fingerprint(&two_step),
                    "{rows} rows, positions {positions}"
                );
                assert!(one_pass == two_step, "{rows} rows, positions {positions}");
            }
        }
    }

    const PINNED: [(u64, usize); 2] = [
        (480_590_228_433_952_046, 1_537_755),
        (1_610_401_533_389_323_139, 774_413),
    ];
}
