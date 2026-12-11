//! Conservative trigram candidates followed by the reference filter evaluator.
use bf_types::{ApiError, Document, Filter, FilterOp, Id, Schema};
use bytes::Bytes;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

/// The stored form: the JSON of two maps (trigram to Roaring bitmap), which the builder fills
/// and serde reads or writes. A query never holds one; it holds a [`Trigrams`].
#[derive(Default, Serialize, Deserialize)]
pub(crate) struct TrigramFile {
    sensitive: BTreeMap<String, RoaringBitmap>,
    folded: BTreeMap<String, RoaringBitmap>,
}
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Side {
    Sensitive = 0,
    Folded = 1,
}
/// One map's keys in file order (strictly ascending) and where each bitmap's JSON array sits.
#[derive(Default)]
struct Keys {
    text: String,
    ends: Vec<u32>,
    /// Offset in the JSON and length of `[...]`, per key.
    spans: Vec<(u64, u32)>,
}
impl Keys {
    fn key(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.text[start..self.ends[i] as usize]
    }
    fn find(&self, gram: &str) -> Option<usize> {
        let (mut lo, mut hi) = (0, self.ends.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            match self.key(mid).cmp(gram) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Equal => return Some(mid),
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }
    /// Append a key, which must sort after the last one.
    fn push(&mut self, key: &str, span: (u64, u32)) -> Option<()> {
        if self.ends.last().is_some() && key <= self.key(self.ends.len() - 1) {
            return None;
        }
        self.text.push_str(key);
        self.ends.push(u32::try_from(self.text.len()).ok()?);
        self.spans.push(span);
        Some(())
    }
    fn shrink(&mut self) {
        self.text.shrink_to_fit();
        self.ends.shrink_to_fit();
        self.spans.shrink_to_fit();
    }
    fn heap_bytes(&self) -> u64 {
        (self.text.capacity() + 4 * self.ends.capacity() + 16 * self.spans.capacity()) as u64
    }
}
/// A cursor over the JSON this module writes: compact, with each Roaring bitmap as an array of
/// its serialized bytes. serde's generic path decodes those arrays one number at a time, about
/// 6 ns per byte of file, which is most of a cold fuzzy query once the index has 40,000 rows.
struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn eat(&mut self, token: &[u8]) -> Option<()> {
        self.0 = self.0.strip_prefix(token)?;
        Some(())
    }
    /// A JSON string. Escapes (a trigram of `"`, `\`, or a control character) are rare, so
    /// those few go through serde.
    fn key(&mut self) -> Option<String> {
        self.eat(b"\"")?;
        let mut end = 0;
        let mut escaped = false;
        loop {
            match *self.0.get(end)? {
                b'"' => break,
                b'\\' => {
                    escaped = true;
                    end += 2;
                }
                // serde rejects a raw control byte inside a string.
                b if b < 0x20 => return None,
                _ => end += 1,
            }
        }
        let text = &self.0[..end];
        self.0 = &self.0[end + 1..];
        if escaped {
            serde_json::from_slice(&[b"\"", text, b"\""].concat()).ok()
        } else {
            std::str::from_utf8(text).ok().map(str::to_owned)
        }
    }
    fn bitmap(&mut self) -> Option<RoaringBitmap> {
        self.eat(b"[")?;
        let text = self.0;
        // Each number takes at least two bytes with its delimiter.
        let mut bytes = Vec::with_capacity(text.len() / 2 + 1);
        let digit = |at: usize| text.get(at).filter(|b| b.is_ascii_digit());
        let mut at = 0;
        loop {
            let mut value = u32::from(digit(at)? - b'0');
            at += 1;
            // serde rejects a number with a leading zero (`007`), and one over 255 is no byte.
            if value != 0 {
                for _ in 0..2 {
                    let Some(d) = digit(at) else { break };
                    value = value * 10 + u32::from(d - b'0');
                    at += 1;
                }
                if value > 255 {
                    return None;
                }
            }
            if digit(at).is_some() {
                return None;
            }
            bytes.push(value as u8);
            at += 1;
            match *text.get(at - 1)? {
                b',' => {}
                b']' => break,
                _ => return None,
            }
        }
        self.0 = &text[at..];
        RoaringBitmap::deserialize_from(&*bytes).ok()
    }
    /// One map, noting where each bitmap's array starts and ends without reading its digits
    /// (the body holds only digits and commas, so its end is the next `]`). A bitmap's body is
    /// checked when it is read: the block's CRC already vouches for the stored bytes.
    fn keys(&mut self, total: usize) -> Option<Keys> {
        self.eat(b"{")?;
        let mut out = Keys::default();
        if self.0.first() == Some(&b'}') {
            self.0 = &self.0[1..];
            return Some(out);
        }
        loop {
            let key = self.key()?;
            self.eat(b":")?;
            let at = total - self.0.len();
            if self.0.first() != Some(&b'[') {
                return None;
            }
            let len = memchr::memchr(b']', self.0)? + 1;
            out.push(&key, (at as u64, u32::try_from(len).ok()?))?;
            self.0 = &self.0[len..];
            match self.0.split_first()? {
                (b',', rest) => self.0 = rest,
                (b'}', rest) => {
                    self.0 = rest;
                    out.shrink();
                    return Some(out);
                }
                _ => return None,
            }
        }
    }
}
/// A bitmap's stored array: the direct reader for the exact bytes serde writes, serde for any
/// other valid JSON (spacing).
fn parse_bitmap(text: &[u8]) -> Result<RoaringBitmap, ApiError> {
    let mut r = Reader(text);
    match r.bitmap() {
        Some(bitmap) if r.0.is_empty() => Ok(bitmap),
        _ => serde_json::from_slice(text).map_err(|_| crate::segment::corrupt()),
    }
}
fn grams(text: &str) -> Vec<String> {
    text.chars()
        .collect::<Vec<_>>()
        .windows(3)
        .map(|w| w.iter().collect())
        .collect()
}
/// Where the stored JSON can be read again: the segment file (a range read, through the range
/// cache) or, for an index built from other bytes, a held copy.
enum Origin {
    Object {
        file: bf_wal::SegmentFile,
        /// Where the JSON starts in the file.
        base: u64,
    },
    Resident(Bytes),
}
/// Bitmaps read so far, and what they hold.
#[derive(Default)]
struct Filled {
    bitmaps: HashMap<(Side, usize), Arc<RoaringBitmap>>,
    bytes: u64,
}
/// A segment's trigram index for queries: the keys and where each bitmap sits in the stored
/// JSON, built by one pass over the file, and the bitmaps themselves, read and decoded when a
/// query asks for one and kept (and charged) from then on. A fuzzy or pattern query needs about
/// 10 of the 35,000 trigrams, and decoding the digits of the rest was most of a cold query.
pub(crate) struct Trigrams {
    sides: [Keys; 2],
    origin: Origin,
    /// Heap bytes held whatever has been read: the key tables and a held copy of the JSON.
    base: u64,
    filled: Mutex<Filled>,
    /// Tells the decoded cache the new total when bitmaps are added.
    charge: OnceLock<Box<dyn Fn(u64) -> bool + Send + Sync>>,
}
/// Heap bytes one decoded bitmap holds: its serialized size, 32 bytes per roaring `Container`
/// in its `Vec` (which grows by doubling from four, so a quarter of the slots can be empty; the
/// serialized form's 8 bytes of header per container are not heap, but small blocks round up by
/// about as much, so those cancel), and about 96 for the `Arc` (16 bytes of counts, 24 for
/// the bitmap's `Vec`) and its map slot (a 24-byte key and value, and a control byte, in a table
/// that is between half and seven eighths full).
fn bitmap_bytes(bitmap: &RoaringBitmap) -> u64 {
    let containers = u64::from(bitmap.statistics().n_containers);
    96 + bitmap.serialized_size() as u64 + 32 * containers.next_power_of_two().max(4)
}
impl Trigrams {
    /// Index a stored file's JSON. `object` says where it can be read again (the file and the
    /// JSON's offset in it); without it, or when the JSON is not the exact bytes this module
    /// writes (spacing, repeated or unsorted keys), a canonical copy is held instead.
    pub fn open(
        bytes: &[u8],
        object: Option<(bf_wal::SegmentFile, u64)>,
    ) -> Result<Self, ApiError> {
        let scan = |bytes: &[u8]| {
            let mut r = Reader(bytes);
            r.eat(b"{\"sensitive\":")?;
            let sensitive = r.keys(bytes.len())?;
            r.eat(b",\"folded\":")?;
            let folded = r.keys(bytes.len())?;
            r.eat(b"}")?;
            r.0.is_empty().then_some([sensitive, folded])
        };
        let (sides, origin) = match (scan(bytes), object) {
            (Some(sides), Some((file, base))) => (sides, Origin::Object { file, base }),
            (Some(sides), None) => (sides, Origin::Resident(Bytes::copy_from_slice(bytes))),
            (None, _) => {
                let file: TrigramFile =
                    serde_json::from_slice(bytes).map_err(|_| crate::segment::corrupt())?;
                let canonical = serde_json::to_vec(&file).map_err(crate::segment::index_error)?;
                let sides = scan(&canonical).ok_or_else(crate::segment::corrupt)?;
                (sides, Origin::Resident(canonical.into()))
            }
        };
        let held = match &origin {
            Origin::Resident(bytes) => bytes.len() as u64,
            Origin::Object { .. } => 0,
        };
        let base = sides.iter().map(Keys::heap_bytes).sum::<u64>() + held;
        Ok(Self {
            sides,
            origin,
            base,
            filled: Mutex::default(),
            charge: OnceLock::new(),
        })
    }
    /// Ask `charge` to accept the new resident size before bitmaps are added. When it refuses
    /// (the total cannot fit the cache), the bitmaps are used for that query and not kept, so
    /// the entry never holds more than it is charged for.
    pub fn charge_with(&self, charge: Box<dyn Fn(u64) -> bool + Send + Sync>) {
        let _ = self.charge.set(charge);
    }
    /// Heap bytes the index holds now: the key tables, a held copy of the JSON if any, and the
    /// bitmaps read so far (see [`bitmap_bytes`]; the key tables are exact capacities).
    pub fn resident_bytes(&self) -> u64 {
        self.base + self.filled.lock().expect("trigram lock").bytes
    }
    /// The bitmaps of the keys `wanted`, from memory or read from the file in one batch.
    async fn resolve(
        &self,
        store: &bf_storage::Storage,
        wanted: &[(Side, usize)],
    ) -> Result<HashMap<(Side, usize), Arc<RoaringBitmap>>, ApiError> {
        let mut got = HashMap::new();
        let mut missing = Vec::new();
        {
            let filled = self.filled.lock().expect("trigram lock");
            for &want in wanted {
                match filled.bitmaps.get(&want) {
                    Some(bitmap) => {
                        got.insert(want, bitmap.clone());
                    }
                    None => missing.push(want),
                }
            }
        }
        if missing.is_empty() {
            return Ok(got);
        }
        let spans: Vec<(u64, u32)> = missing
            .iter()
            .map(|&(side, i)| self.sides[side as usize].spans[i])
            .collect();
        let texts: Vec<Bytes> = match &self.origin {
            Origin::Resident(bytes) => spans
                .iter()
                .map(|&(at, len)| bytes.slice(at as usize..at as usize + len as usize))
                .collect(),
            Origin::Object { file, base } => {
                let ranges = spans
                    .iter()
                    .map(|&(at, len)| base + at..base + at + u64::from(len))
                    .collect();
                crate::segment::ObjectReader::new(store, file)
                    .read_batch(ranges)
                    .await
                    .map_err(crate::segment::index_error)?
            }
        };
        let mut added = Vec::with_capacity(missing.len());
        for (want, text) in missing.into_iter().zip(&texts) {
            added.push((want, Arc::new(parse_bitmap(text)?)));
        }
        // The charge is made under the lock, so two fills report in the order they land.
        let mut filled = self.filled.lock().expect("trigram lock");
        let mut fresh = 0;
        for (want, bitmap) in &added {
            if !filled.bitmaps.contains_key(want) {
                fresh += bitmap_bytes(bitmap);
            }
        }
        let keep = match self.charge.get() {
            Some(charge) if fresh > 0 => charge(self.base + filled.bytes + fresh),
            _ => true,
        };
        for (want, bitmap) in added {
            if keep && !filled.bitmaps.contains_key(&want) {
                filled.bitmaps.insert(want, bitmap.clone());
            }
            got.insert(want, bitmap);
        }
        if keep {
            filled.bytes += fresh;
        }
        Ok(got)
    }
    /// Every stored bitmap, read now (tests, to compare with serde).
    #[cfg(test)]
    fn entries(&self) -> Result<BTreeMap<(bool, String), RoaringBitmap>, ApiError> {
        let Origin::Resident(bytes) = &self.origin else {
            unreachable!("tests hold their bytes")
        };
        let mut out = BTreeMap::new();
        for (s, keys) in self.sides.iter().enumerate() {
            for i in 0..keys.ends.len() {
                let (at, len) = keys.spans[i];
                let bitmap = parse_bitmap(&bytes[at as usize..at as usize + len as usize])?;
                out.insert((s == 1, keys.key(i).to_owned()), bitmap);
            }
        }
        Ok(out)
    }
    pub async fn candidates(
        &self,
        store: &bf_storage::Storage,
        f: &Filter,
        live: &RoaringBitmap,
    ) -> Result<RoaringBitmap, ApiError> {
        // The keys a query asks for do not depend on what the bitmaps hold, so one pass with no
        // bitmaps lists them, and the next has them all.
        let mut wanted = Vec::new();
        self.compute(f, live, &mut |side, gram| {
            if let Some(i) = self.sides[side as usize].find(gram) {
                wanted.push((side, i));
            }
            None
        })?;
        wanted.sort_unstable_by_key(|&(side, i)| (side as u8, i));
        wanted.dedup();
        let got = self.resolve(store, &wanted).await?;
        self.compute(f, live, &mut |side, gram| {
            let i = self.sides[side as usize].find(gram)?;
            got.get(&(side, i)).cloned()
        })
    }
    fn compute(
        &self,
        f: &Filter,
        live: &RoaringBitmap,
        postings: &mut Postings,
    ) -> Result<RoaringBitmap, ApiError> {
        let Filter::Compare {
            op, value, params, ..
        } = f
        else {
            return Ok(live.clone());
        };
        if *op != FilterOp::Fuzzy {
            let text = value.as_str().expect("validated pattern");
            let pattern = if *op == FilterOp::Regex {
                text.to_owned()
            } else {
                globset::GlobBuilder::new(text)
                    .case_insensitive(matches!(op, FilterOp::IGlob | FilterOp::NotIGlob))
                    .build()
                    .map_err(|_| ApiError::bad("invalid glob pattern"))?
                    .regex()
                    .to_owned()
            };
            let hir = regex_syntax::ParserBuilder::new()
                .utf8(false)
                .build()
                .parse(&pattern)
                .map_err(|_| ApiError::bad("invalid regular expression"))?;
            return Ok(regex_candidates(&hir, postings, live));
        }
        let config = crate::filter::fuzzy_params(params.as_ref())?;
        let query = value.as_str().expect("validated fuzzy string");
        let Some(distance) = config.distance(query) else {
            return Ok(RoaringBitmap::new());
        };
        let folded;
        let (query, side) = if config.case_sensitive {
            (query, Side::Sensitive)
        } else {
            folded = query.to_lowercase();
            (folded.as_str(), Side::Folded)
        };
        // Each edit destroys at most three query trigrams. Count occurrences,
        // including repeated grams, so repetition cannot introduce false negatives.
        let grams = grams(query);
        let required = grams.len().saturating_sub(3 * distance);
        if required == 0 {
            return Ok(live.clone());
        }
        let mut counts = BTreeMap::<u32, usize>::new();
        for gram in grams {
            if let Some(rows) = postings(side, &gram) {
                for row in &*rows & live {
                    *counts.entry(row).or_default() += 1;
                }
            }
        }
        Ok(counts
            .into_iter()
            .filter_map(|(row, count)| (count >= required).then_some(row))
            .collect())
    }
}
/// Looks up a trigram's bitmap in one of the two maps.
type Postings<'a> = dyn FnMut(Side, &str) -> Option<Arc<RoaringBitmap>> + 'a;
impl TrigramFile {
    pub fn build<D: std::borrow::Borrow<Document>>(docs: &BTreeMap<Id, D>, name: &str) -> Self {
        let mut out = Self::default();
        for (row, doc) in docs.values().enumerate() {
            let Some(value) = doc.borrow().get(name) else {
                continue;
            };
            let strings: Vec<_> = if let Some(s) = value.as_str() {
                vec![s]
            } else {
                value
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str())
                    .collect()
            };
            for s in strings {
                for gram in grams(s) {
                    out.sensitive.entry(gram).or_default().insert(row as u32);
                }
                for gram in grams(&s.to_lowercase()) {
                    out.folded.entry(gram).or_default().insert(row as u32);
                }
            }
        }
        out
    }
}
/// New index flags must be rebuilt before a query can rely on them.
pub(crate) fn ready(
    f: &Filter,
    schema: &Schema,
    segments: &[bf_wal::Segment],
) -> Result<(), ApiError> {
    match f {
        Filter::And(fs) | Filter::Or(fs) => {
            for f in fs {
                ready(f, schema, segments)?
            }
        }
        Filter::Not(f) => ready(f, schema, segments)?,
        Filter::Compare { attribute, op, .. } => {
            let setting = |cfg: &bf_types::AttributeSchema| match op {
                FilterOp::Fuzzy => cfg.fuzzy,
                FilterOp::Regex => cfg.regex,
                FilterOp::Glob | FilterOp::NotGlob | FilterOp::IGlob | FilterOp::NotIGlob => {
                    cfg.glob
                }
                _ => None,
            };
            if schema
                .get(attribute)
                .is_some_and(|cfg| setting(cfg) == Some(true))
                && segments.iter().any(|seg| {
                    seg.schema
                        .get(attribute)
                        .is_some_and(|cfg| setting(cfg) != Some(true))
                })
            {
                return Err(ApiError::new(
                    409,
                    format!("{op:?} index for '{attribute}' is still being built"),
                ));
            }
        }
    }
    Ok(())
}
// Extract only mandatory literals. Optional branches contribute the full live
// set; alternations union candidates, and concatenations intersect them. Every
// candidate is verified with the original regex/glob matcher before returning.
fn regex_candidates(
    hir: &regex_syntax::hir::Hir,
    postings: &mut Postings,
    live: &RoaringBitmap,
) -> RoaringBitmap {
    use regex_syntax::hir::HirKind;
    if let Some(strings) = exact_strings(hir) {
        let mut out = RoaringBitmap::new();
        for text in strings {
            let mut rows = live.clone();
            for gram in grams(&text) {
                match postings(Side::Sensitive, &gram) {
                    Some(bitmap) => rows &= &*bitmap,
                    None => rows.clear(),
                }
            }
            out |= rows;
        }
        return out;
    }
    match hir.kind() {
        HirKind::Concat(xs) => xs
            .iter()
            .fold(live.clone(), |rows, x| regex_candidates(x, postings, &rows)),
        HirKind::Alternation(xs) => xs.iter().fold(RoaringBitmap::new(), |rows, x| {
            rows | regex_candidates(x, postings, live)
        }),
        HirKind::Capture(c) => regex_candidates(&c.sub, postings, live),
        HirKind::Repetition(r) if r.min > 0 => regex_candidates(&r.sub, postings, live),
        _ => live.clone(),
    }
}
fn exact_strings(hir: &regex_syntax::hir::Hir) -> Option<Vec<String>> {
    use regex_syntax::hir::{Class, HirKind};
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => Some(vec![String::new()]),
        HirKind::Literal(lit) => Some(vec![std::str::from_utf8(&lit.0).ok()?.to_owned()]),
        HirKind::Class(Class::Unicode(class)) => {
            let mut values = vec![];
            for range in class.iter() {
                if range.end() as u32 - range.start() as u32 > 16 {
                    return None;
                }
                for ch in range.start()..=range.end() {
                    values.push(ch.to_string());
                }
                if values.len() > 16 {
                    return None;
                }
            }
            Some(values)
        }
        HirKind::Capture(c) => exact_strings(&c.sub),
        HirKind::Concat(xs) => {
            let mut values = vec![String::new()];
            for x in xs {
                let part = exact_strings(x)?;
                if values.len().checked_mul(part.len())? > 4096 {
                    return None;
                }
                values = values
                    .iter()
                    .flat_map(|a| part.iter().map(move |b| format!("{a}{b}")))
                    .collect();
            }
            Some(values)
        }
        HirKind::Alternation(xs) => {
            let mut values = vec![];
            for x in xs {
                values.extend(exact_strings(x)?);
                if values.len() > 4096 {
                    return None;
                }
            }
            Some(values)
        }
        _ => None,
    }
}

fn score_clauses<'a>(rank: &'a bf_types::RankBy, out: &mut Vec<&'a bf_types::RankBy>) {
    use bf_types::RankBy;
    match rank {
        RankBy::Filter(_) => out.push(rank),
        RankBy::Sum(xs) | RankBy::Max(xs) => {
            for x in xs {
                score_clauses(x, out)
            }
        }
        RankBy::Product { expr, .. }
        | RankBy::Saturate { expr, .. }
        | RankBy::Decay { expr, .. }
        | RankBy::Dist { expr, .. } => score_clauses(expr, out),
        _ => {}
    }
}
pub(crate) async fn segment_scores(
    store: &bf_storage::Storage,
    seg: &bf_wal::Segment,
    rank: Option<&bf_types::RankBy>,
    allowed: &RoaringBitmap,
    out: &mut crate::NamespaceState,
) -> Result<Option<RoaringBitmap>, ApiError> {
    let mut clauses = vec![];
    if let Some(rank) = rank {
        score_clauses(rank, &mut clauses)
    }
    if clauses.is_empty() {
        return Ok(None);
    }
    let ids = crate::segment::ids(store, seg).await?;
    let mut direct = None;
    for clause in clauses {
        let bf_types::RankBy::Filter(f) = clause else {
            unreachable!()
        };
        let rows = crate::segment::filter_rows(store, seg, f, &out.schema, allowed).await?;
        if rank == Some(clause) {
            direct = Some(rows.clone());
        }
        let scores = out
            .scores
            .entry(crate::indexed::rank_key(clause))
            .or_default();
        for row in rows {
            scores.insert(ids[row as usize].clone(), 1.0);
        }
    }
    Ok(direct)
}
pub(crate) fn tail_scores(
    rank: Option<&bf_types::RankBy>,
    docs: &imbl::OrdMap<Id, std::sync::Arc<Document>>,
    out: &mut crate::NamespaceState,
) -> Result<(), ApiError> {
    let mut clauses = vec![];
    if let Some(rank) = rank {
        score_clauses(rank, &mut clauses)
    }
    for clause in clauses {
        let bf_types::RankBy::Filter(f) = clause else {
            unreachable!()
        };
        let scores = out
            .scores
            .entry(crate::indexed::rank_key(clause))
            .or_default();
        for (id, doc) in docs {
            scores.insert(
                id.clone(),
                f64::from(u8::from(crate::filter::matches(
                    f,
                    Some(doc.as_ref()),
                    None,
                    &out.schema,
                )?)),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    /// The direct reader and serde read the same bytes to the same index, and anything the
    /// direct reader does not recognize (extra spacing, damage) still goes through
    /// serde, with the same result or error.
    #[test]
    fn direct_decode_matches_serde() {
        let texts = [
            "say \"hello\" back\\slash tab\there\u{1}",
            "Ünïcödé 🐡 straße İstanbul",
            "plain ascii text with repeated repeated repeated words",
            "ab",
            "",
        ];
        let mut docs: BTreeMap<_, _> = texts
            .iter()
            .enumerate()
            .map(|(i, s)| {
                (
                    Id::Uint(i as u64),
                    Document::from_iter([("s".into(), json!(s))]),
                )
            })
            .collect();
        // A long list with dense, sparse, and run-length containers.
        for i in 0..70_000u64 {
            let s = if i % 7 == 0 { "dense run abc" } else { "xyz" };
            docs.insert(
                Id::Uint(100 + i),
                Document::from_iter([("s".into(), json!(s))]),
            );
        }
        let file = TrigramFile::build(&docs, "s");
        let bytes = serde_json::to_vec(&file).unwrap();
        let same = |a: &Trigrams, b: &TrigramFile| a.entries().unwrap() == maps(b);
        let direct = Trigrams::open(&bytes, None).unwrap();
        // The exact bytes serde writes are indexed in place, with no second copy.
        assert!(matches!(direct.origin, Origin::Resident(ref held) if held[..] == bytes[..]));
        assert!(same(&direct, &file));
        assert!(same(&direct, &serde_json::from_slice(&bytes).unwrap()));
        // Escaped keys index like the rest.
        let entries = direct.entries().unwrap();
        assert!(entries.contains_key(&(false, "\"he".into())));
        assert!(entries.contains_key(&(false, "\\sl".into())));
        let pretty = serde_json::to_vec_pretty(&file).unwrap();
        assert!(same(&Trigrams::open(&pretty, None).unwrap(), &file));
        let empty = serde_json::to_vec(&TrigramFile::default()).unwrap();
        assert!(
            Trigrams::open(&empty, None)
                .unwrap()
                .entries()
                .unwrap()
                .is_empty()
        );
        for damaged in [&bytes[..bytes.len() - 1], b"{}", b"[]", b""] {
            assert!(Trigrams::open(damaged, None).is_err());
        }
        // A bitmap's body is checked when it is read, and the whole file is refused all the
        // same: here an out-of-range byte, or an invalid bitmap.
        let mut bad = bytes.clone();
        let at = bad.iter().position(|&b| b == b'[').unwrap();
        bad[at + 1] = b'9';
        bad[at + 2] = b'9';
        bad[at + 3] = b'9';
        assert_eq!(
            Trigrams::open(&bad, None)
                .and_then(|t| t.entries())
                .is_err(),
            serde_json::from_slice::<TrigramFile>(&bad).is_err()
        );
    }
    fn maps(file: &TrigramFile) -> BTreeMap<(bool, String), RoaringBitmap> {
        let side = |m: &BTreeMap<String, RoaringBitmap>, folded| {
            m.iter()
                .map(|(k, v)| ((folded, k.clone()), v.clone()))
                .collect::<Vec<_>>()
        };
        [side(&file.sensitive, false), side(&file.folded, true)]
            .concat()
            .into_iter()
            .collect()
    }
    fn docs_of(texts: impl Iterator<Item = String>) -> BTreeMap<Id, Document> {
        texts
            .enumerate()
            .map(|(i, s)| {
                (
                    Id::Uint(i as u64),
                    Document::from_iter([("s".into(), json!(s))]),
                )
            })
            .collect()
    }
    /// Reading mutated bytes: the direct reader and serde agree on Ok or Err, and on the value.
    #[test]
    fn decode_agrees_with_serde_on_mutated_bytes() {
        let texts = [
            "say \"hi\" a\\b\tc",
            "Ünï 🐡 straße",
            "abcabc abcd",
            "xyzzy",
        ];
        let docs = docs_of(texts.iter().map(|s| s.to_string()));
        let bytes = serde_json::to_vec(&TrigramFile::build(&docs, "s")).unwrap();
        let check = |m: &[u8]| {
            // Opening notes the keys and where each bitmap sits; reading every bitmap is what
            // checks their bodies.
            let ours = Trigrams::open(m, None).and_then(|t| t.entries());
            let theirs = serde_json::from_slice::<TrigramFile>(m);
            match (ours, theirs) {
                (Ok(a), Ok(b)) => {
                    assert!(
                        a == maps(&b),
                        "values differ on {:?}",
                        String::from_utf8_lossy(m)
                    )
                }
                (Err(_), Err(_)) => {}
                (a, b) => panic!(
                    "ok/err differ (ours ok: {}, serde ok: {}) on {:?}",
                    a.is_ok(),
                    b.is_ok(),
                    String::from_utf8_lossy(m)
                ),
            }
        };
        check(&bytes);
        let swaps = [
            b'0', b'1', b'9', b'7', 0x00, 0x01, 0x1f, 0x20, b'"', b'\\', b',', b']', b'[', b':',
            b'{', b'}', b'-', b'.', b'e', b' ', 0x80, 0xff, 0xc3,
        ];
        for i in 0..bytes.len() {
            for &b in &swaps {
                let mut m = bytes.clone();
                m[i] = b;
                check(&m);
                let mut m = bytes.clone();
                m.insert(i, b); // `0` before a digit makes `007`
                check(&m);
            }
            let mut m = bytes.clone();
            m.remove(i);
            check(&m);
        }
        let mut seed = 0x2545f4914f6cdd1du64;
        for _ in 0..10_000 {
            let mut m = bytes.clone();
            for _ in 0..1 + seed % 3 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let at = (seed >> 8) as usize % m.len();
                m[at] = seed as u8;
            }
            check(&m);
        }
    }
    /// A query reads only the bitmaps it asks for, charges each as it arrives, and a repeat
    /// reads nothing more.
    #[tokio::test]
    async fn bitmaps_are_read_on_demand_and_charged() {
        let docs = docs_of(
            ["alpha beta gamma", "alphabet soup", "gamma rays", "delta"]
                .into_iter()
                .map(String::from),
        );
        let index = Trigrams::open(
            &serde_json::to_vec(&TrigramFile::build(&docs, "s")).unwrap(),
            None,
        )
        .unwrap();
        let charged = Arc::new(Mutex::new(Vec::new()));
        let log = charged.clone();
        index.charge_with(Box::new(move |bytes| {
            log.lock().unwrap().push(bytes);
            true
        }));
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let live: RoaringBitmap = (0..4).collect();
        let before = index.resident_bytes();
        let f = Filter::parse(json!(["s", "Glob", "*alpha*"])).unwrap();
        let rows = index.candidates(&store, &f, &live).await.unwrap();
        assert_eq!(rows.iter().collect::<Vec<_>>(), [0, 1]);
        // `alp`, `lph`, and `pha`: three of the index's many trigrams.
        let filled = index.filled.lock().unwrap().bitmaps.len();
        assert_eq!(filled, 3);
        let after = index.resident_bytes();
        assert!(after > before);
        assert_eq!(*charged.lock().unwrap(), [after]);
        index.candidates(&store, &f, &live).await.unwrap();
        assert_eq!(index.resident_bytes(), after);
        assert_eq!(charged.lock().unwrap().len(), 1);
    }
    /// When the cache refuses a bigger charge, new bitmaps serve their query and are not kept,
    /// so the entry never holds more than it was charged for, and answers stay right.
    #[tokio::test]
    async fn refused_charges_leave_bitmaps_uncached() {
        let docs = docs_of(
            ["alpha beta gamma", "alphabet soup", "gamma rays", "delta"]
                .into_iter()
                .map(String::from),
        );
        let index = Trigrams::open(
            &serde_json::to_vec(&TrigramFile::build(&docs, "s")).unwrap(),
            None,
        )
        .unwrap();
        let limit = index.resident_bytes();
        index.charge_with(Box::new(move |bytes| bytes <= limit));
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let live: RoaringBitmap = (0..4).collect();
        let f = Filter::parse(json!(["s", "Glob", "*alpha*"])).unwrap();
        for _ in 0..2 {
            let rows = index.candidates(&store, &f, &live).await.unwrap();
            assert_eq!(rows.iter().collect::<Vec<_>>(), [0, 1]);
            assert_eq!(index.resident_bytes(), limit);
            assert!(index.filled.lock().unwrap().bitmaps.is_empty());
        }
    }
    /// `resident_bytes` stays within 0.9 to 1.5 times the heap the index really holds with every
    /// bitmap read (and a copy of the JSON, as `open` without a file keeps), for an ordinary index and for rare trigrams scattered over many 65,536-row containers.
    #[test]
    fn resident_bytes_tracks_the_allocator() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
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
        let ordinary = docs_of((0..20_000).map(|_| {
            (0..40)
                .map(|_| word(next() % 4000))
                .collect::<Vec<_>>()
                .join(" ")
        }));
        let scattered = docs_of((0..300_000u64).map(|i| {
            if i % 7 == 0 {
                // Rare trigrams, each in a few rows spread over every 65,536-row container.
                format!("common {} {}", word(next()), word(next()))
            } else {
                "common filler".to_string()
            }
        }));
        for (name, docs) in [("ordinary", ordinary), ("scattered", scattered)] {
            let bytes = serde_json::to_vec(&TrigramFile::build(&docs, "s")).unwrap();
            drop(docs);
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let store = rt.block_on(async {
                bf_storage::Storage::open(&bf_storage::StorageConfig {
                    url: "memory://".into(),
                    ..Default::default()
                })
                .await
                .unwrap()
            });
            let mut ratios = Vec::new();
            for _ in 0..7 {
                // This thread's own counters: other tests allocate and free at the same time.
                let net = || {
                    tikv_jemalloc_ctl::thread::allocatedp::read().unwrap().get()
                        - tikv_jemalloc_ctl::thread::deallocatedp::read()
                            .unwrap()
                            .get()
                };
                let before = net();
                let copy_held = {
                    let copy = bytes.clone();
                    let held = net() - before;
                    drop(copy);
                    held
                };
                let before = net();
                let index = Trigrams::open(&bytes, None).unwrap();
                let all: Vec<_> = index
                    .sides
                    .iter()
                    .enumerate()
                    .flat_map(|(s, keys)| {
                        let side = if s == 0 {
                            Side::Sensitive
                        } else {
                            Side::Folded
                        };
                        (0..keys.ends.len()).map(move |i| (side, i))
                    })
                    .collect();
                drop(rt.block_on(index.resolve(&store, &all)).unwrap());
                let held = net() - before;
                // The allocator rounds the copy of the JSON a large block up (to a quarter step
                // of a power of two), which no query-time index has: count what it really took.
                let estimate = index.resident_bytes() - bytes.len() as u64 + copy_held;
                ratios.push(estimate as f64 / held as f64);
            }
            ratios.sort_by(f64::total_cmp);
            let ratio = ratios[ratios.len() / 2];
            eprintln!("{name}: estimate / measured = {ratios:.2?}");
            assert!(
                (0.9..=1.5).contains(&ratio),
                "{name}: estimate is {ratio:.2} times the measured heap"
            );
        }
    }
    #[tokio::test]
    async fn trigram_narrowing_never_discards_edit_matches() {
        let query = "abc🐡abcéabc";
        let chars: Vec<_> = query.chars().collect();
        let mut strings = vec![query.to_owned(), query.to_uppercase()];
        for i in 0..chars.len() {
            let mut deleted = chars.clone();
            deleted.remove(i);
            strings.push(deleted.into_iter().collect());
            let mut replaced = chars.clone();
            replaced[i] = 'x';
            strings.push(replaced.into_iter().collect());
            let mut inserted = chars.clone();
            inserted.insert(i, 'z');
            strings.push(inserted.into_iter().collect());
        }
        let first = strings.clone();
        for s in first {
            for i in 0..s.chars().count() {
                let mut second: Vec<_> = s.chars().collect();
                second[i] = 'y';
                strings.push(second.into_iter().collect());
            }
        }
        let docs: BTreeMap<_, _> = strings
            .iter()
            .enumerate()
            .map(|(i, s)| {
                (
                    Id::Uint(i as u64),
                    Document::from_iter([("s".into(), json!(format!("prefix {s} suffix")))]),
                )
            })
            .collect();
        let index = Trigrams::open(
            &serde_json::to_vec(&TrigramFile::build(&docs, "s")).unwrap(),
            None,
        )
        .unwrap();
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let live: RoaringBitmap = (0..docs.len() as u32).collect();
        for sensitive in [false, true] {
            let f = Filter::parse(json!(["s","Fuzzy",query,{"max_edit_distance":[{"min_query_chars":9,"distance":2}],"case_sensitive":sensitive}])).unwrap();
            let candidates = index.candidates(&store, &f, &live).await.unwrap();
            let Filter::Compare { params, .. } = &f else {
                unreachable!()
            };
            let config = crate::filter::fuzzy_params(params.as_ref()).unwrap();
            for (i, doc) in docs.values().enumerate() {
                if config.matches(doc["s"].as_str().unwrap(), query) {
                    assert!(candidates.contains(i as u32), "lost {}", doc["s"]);
                }
            }
        }
    }
}
