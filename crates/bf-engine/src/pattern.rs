//! Conservative trigram candidates followed by the reference filter evaluator.
use bf_types::{ApiError, Document, Filter, FilterOp, Id, Schema};
use bytes::Bytes;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

/// Opens the first binary form: two full maps, one per case mode. The legacy JSON form starts
/// with `{`, so the forms never mix.
const MAGIC: &[u8; 8] = b"BFTG0001";
/// Opens the shared form: the same layout, but a plain trigram (see [`plain`]) in the first map
/// holds only the rows the folded map has and the exact trigram lacks, and only when there are
/// any (see [`Trigrams::locate`]).
const MAGIC_SHARED: &[u8; 8] = b"BFTG0002";
/// Opens the checked form, the only one written now: the shared form with a CRC-32 after each
/// bitmap (inside its range, so reading the bitmap reads its CRC) and one over each side's header
/// (the magic, counts, tables, and key blob), so a ranged read,
/// which skips the block's own CRC, still verifies every byte it uses. Files of the older forms
/// are read whole (the block CRC checks them) until compaction rewrites them.
const MAGIC_CHECKED: &[u8; 8] = b"BFTG0003";
/// Opens the blocked form, the only one written now (`BFTG0004`): the checked form's CRCs, with
/// each map's keys in blocks of [`BLOCK_ENTRIES`] and a small fence (each block's first key and
/// where it sits) up front, so a cold query reads the fence and only the key blocks its trigrams
/// fall in, not the whole key table. See [`TrigramFile::to_binary`].
const MAGIC_BLOCKED: &[u8; 8] = b"BFTG0004";
/// Keys in a block: about 4 KiB of keys and offsets at the usual 16 bytes a trigram.
const BLOCK_ENTRIES: usize = 256;
/// Key blocks closer than this are read together.
const BLOCK_GAP: u64 = 16 << 10;
/// The builder's form: two maps (trigram to Roaring bitmap), which [`TrigramFile::to_binary`]
/// writes as the binary layout described there. The JSON a serde round trip of this gives is
/// the legacy stored form, which [`Trigrams`] still reads. A query never holds one; it holds a
/// [`Trigrams`].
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
    /// Offset in the index bytes and length of the key's bitmap (binary) or `[...]` (legacy JSON).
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
/// Where one trigram's postings are: those at `keep`, less those at `less`.
struct Located {
    keep: (Side, usize),
    less: Option<(Side, usize)>,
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
/// Reads `N` little-endian bytes at `at`, or `None` past the end.
fn le<const N: usize>(bytes: &[u8], at: usize) -> Option<[u8; N]> {
    bytes.get(at..at.checked_add(N)?)?.try_into().ok()
}
/// The bitmap bytes of a stored range of the checked form (the bitmap, then its CRC-32), once
/// the CRC holds.
fn crc_checked(stored: &[u8]) -> Result<&[u8], ApiError> {
    let (bitmap, crc) = stored
        .split_last_chunk::<4>()
        .ok_or_else(crate::segment::corrupt)?;
    if crc32fast::hash(bitmap) != u32::from_le_bytes(*crc) {
        return Err(crate::segment::corrupt());
    }
    Ok(bitmap)
}
/// A bitmap's stored bytes in the binary form: Roaring's portable serialization, all of it.
fn parse_binary_bitmap(bytes: &[u8]) -> Result<RoaringBitmap, ApiError> {
    let mut rest = bytes;
    match RoaringBitmap::deserialize_from(&mut rest) {
        Ok(bitmap) if rest.is_empty() => Ok(bitmap),
        _ => Err(crate::segment::corrupt()),
    }
}
/// Bytes of one side's header (counts, key ends, bitmap ends, the key blob, and the header CRC
/// of the checked form), from its first eight bytes.
/// `None` when the sizes overflow.
fn side_header_len(head: &[u8], checked: bool) -> Option<usize> {
    let n = u32::from_le_bytes(le(head, 0)?) as usize;
    let keys_len = u32::from_le_bytes(le(head, 4)?) as usize;
    let fixed = if checked { 12 } else { 8 };
    n.checked_mul(12)?.checked_add(fixed)?.checked_add(keys_len)
}
/// One side of the binary form: `bytes` starts with the side's header (at least
/// [`side_header_len`] bytes of it; the bitmaps need not be present) and the side starts at
/// `at` in the stored block. Notes where each bitmap sits without reading any. Returns the
/// side's keys and where the side ends in the block, or `None` for anything that is not the
/// exact layout [`TrigramFile::to_binary`] writes: a key out of order or split inside a
/// character, offsets that go backwards, or (in the checked form) a header whose CRC differs.
fn scan_side(bytes: &[u8], at: u64, checked: bool) -> Option<(Keys, u64)> {
    let n = u32::from_le_bytes(le(bytes, 0)?) as usize;
    let keys_len = u32::from_le_bytes(le(bytes, 4)?) as usize;
    let key_ends = 8usize;
    let bitmap_ends = key_ends.checked_add(n.checked_mul(4)?)?;
    let key_blob = bitmap_ends.checked_add(n.checked_mul(8)?)?;
    let key_blob_end = key_blob.checked_add(keys_len)?;
    let bitmap_blob = if checked {
        // The header CRC follows the key blob and covers everything before it, magic included.
        let header = bytes.get(..key_blob_end)?;
        let stored = u32::from_le_bytes(le(bytes, key_blob_end)?);
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(MAGIC_CHECKED);
        hasher.update(header);
        (hasher.finalize() == stored).then_some(())?;
        key_blob_end.checked_add(4)?
    } else {
        key_blob_end
    };
    let text = std::str::from_utf8(bytes.get(key_blob..key_blob_end)?).ok()?;
    let mut out = Keys::default();
    let (mut key_start, mut bitmap_start) = (0usize, 0u64);
    for i in 0..n {
        let key_end = u32::from_le_bytes(le(bytes, key_ends + 4 * i)?) as usize;
        let bitmap_end = u64::from_le_bytes(le(bytes, bitmap_ends + 8 * i)?);
        let len = bitmap_end.checked_sub(bitmap_start)?;
        out.push(
            text.get(key_start..key_end)?,
            (
                at.checked_add(bitmap_blob as u64)?
                    .checked_add(bitmap_start)?,
                u32::try_from(len).ok()?,
            ),
        )?;
        // A stored bitmap of the checked form ends with its CRC, so it is at least four bytes.
        (!checked || len >= 4).then_some(())?;
        (key_start, bitmap_start) = (key_end, bitmap_end);
    }
    // The last key ends the blob, and the last bitmap ends the side.
    (key_start == keys_len).then_some(())?;
    out.shrink();
    Some((
        out,
        at.checked_add(bitmap_blob as u64)?
            .checked_add(bitmap_start)?,
    ))
}
/// One map of the blocked form as the fence has it: its blocks' first keys, where each block and
/// its first bitmap sit (in the stored block's coordinates), and where the map ends.
#[derive(Default)]
struct Fence {
    n: usize,
    first_keys: Vec<String>,
    offs: Vec<u64>,
    lens: Vec<u32>,
    starts: Vec<u64>,
    end: u64,
}
impl Fence {
    /// The block whose range `gram` falls in (the last whose first key is at most `gram`), or
    /// `None` when `gram` sorts before every key.
    fn block_for(&self, gram: &str) -> Option<usize> {
        self.first_keys
            .partition_point(|k| k.as_str() <= gram)
            .checked_sub(1)
    }
    fn heap_bytes(&self) -> u64 {
        (self
            .first_keys
            .iter()
            .map(|k| k.capacity() + 24)
            .sum::<usize>()
            + 20 * self.offs.capacity()) as u64
    }
}
/// The fence section of the blocked form: the magic, its payload length (u32), the payload, and
/// a CRC-32 of all of those. Returns its total length from the first twelve bytes.
fn fence_section_len(head: &[u8]) -> Option<usize> {
    let len = u32::from_le_bytes(le(head, 8)?) as usize;
    len.checked_add(16)
}
/// Both fences from a whole fence section (CRC checked), and where the section ends. `total` is
/// the stored block's length. Everything that is laid out after the section is accounted for:
/// blocks, then the bitmaps, side after side, ending at `total`.
fn scan_fences(section: &[u8], total: u64) -> Option<[Fence; 2]> {
    let (body, crc) = section.split_last_chunk::<4>()?;
    (body.starts_with(MAGIC_BLOCKED)
        && fence_section_len(body)? == section.len()
        && crc32fast::hash(body) == u32::from_le_bytes(*crc))
    .then_some(())?;
    let payload = body.get(12..)?;
    let mut at = 0usize;
    let mut next = section.len() as u64;
    let mut out = [Fence::default(), Fence::default()];
    for fence in &mut out {
        let n = u32::from_le_bytes(le(payload, at)?) as usize;
        let nb = u32::from_le_bytes(le(payload, at + 4)?) as usize;
        fence.end = u64::from_le_bytes(le(payload, at + 8)?);
        at += 16;
        (nb == n.div_ceil(BLOCK_ENTRIES)).then_some(())?;
        fence.n = n;
        for j in 0..nb {
            let off = u64::from_le_bytes(le(payload, at)?);
            let len = u32::from_le_bytes(le(payload, at + 8)?);
            let start = u64::from_le_bytes(le(payload, at + 12)?);
            let klen = u16::from_le_bytes(le(payload, at + 20)?) as usize;
            let key = std::str::from_utf8(payload.get(at + 22..at + 22 + klen)?).ok()?;
            at += 22 + klen;
            // Blocks follow one another from where the side begins.
            (off == next && len >= 4).then_some(())?;
            next = off.checked_add(u64::from(len))?;
            (fence.first_keys.last().is_none_or(|k| k.as_str() < key)).then_some(())?;
            (j == 0 || fence.starts.last().is_some_and(|&s| s <= start)).then_some(())?;
            fence.first_keys.push(key.to_owned());
            fence.offs.push(off);
            fence.lens.push(len);
            fence.starts.push(start);
        }
        // The bitmaps start where the last block ends, and the side ends past the last one.
        if nb > 0 {
            (fence.starts[0] == next).then_some(())?;
            (fence.starts.last().is_some_and(|&s| s <= fence.end)).then_some(())?;
            (fence.starts.iter().all(|&s| s >= next)).then_some(())?;
        } else {
            (fence.end == next).then_some(())?;
        }
        next = fence.end;
    }
    (at == payload.len() && next == total).then_some(out)
}
/// One block of the blocked form: the keys of entries `j * BLOCK_ENTRIES` on, with the
/// bitmaps' spans (offset in the stored block's coordinates, and length). Everything is checked
/// against the block's CRC and the fence: the count, the first key, the order, that the last
/// key sorts before the next block's first, and that the bitmap lengths add up to where the
/// next block's bitmaps start.
fn parse_block(bytes: &[u8], fence: &Fence, j: usize) -> Option<Keys> {
    (bytes.len() == *fence.lens.get(j)? as usize).then_some(())?;
    let (body, crc) = bytes.split_last_chunk::<4>()?;
    (crc32fast::hash(body) == u32::from_le_bytes(*crc)).then_some(())?;
    let c = u32::from_le_bytes(le(body, 0)?) as usize;
    (c == BLOCK_ENTRIES.min(fence.n.checked_sub(j * BLOCK_ENTRIES)?) && c > 0).then_some(())?;
    let key_ends = 4usize;
    let lens = key_ends.checked_add(c.checked_mul(4)?)?;
    let blob = lens.checked_add(c.checked_mul(4)?)?;
    let text = std::str::from_utf8(body.get(blob..)?).ok()?;
    let mut out = Keys::default();
    let (mut key_start, mut bitmap_at) = (0usize, *fence.starts.get(j)?);
    for i in 0..c {
        let key_end = u32::from_le_bytes(le(body, key_ends + 4 * i)?) as usize;
        let len = u32::from_le_bytes(le(body, lens + 4 * i)?);
        // A stored bitmap of the checked form ends with its CRC, so it is at least four bytes.
        (len >= 4).then_some(())?;
        out.push(text.get(key_start..key_end)?, (bitmap_at, len))?;
        bitmap_at = bitmap_at.checked_add(u64::from(len))?;
        key_start = key_end;
    }
    (key_start == text.len() && out.key(0) == fence.first_keys[j]).then_some(())?;
    let next_start = fence.starts.get(j + 1).copied().unwrap_or(fence.end);
    (bitmap_at == next_start).then_some(())?;
    if let Some(next) = fence.first_keys.get(j + 1) {
        (out.key(c - 1) < next.as_str()).then_some(())?;
    }
    out.shrink();
    Some(out)
}
/// The blocked form read whole: the same keys and spans [`scan_binary`] gives for the others.
fn scan_blocked(bytes: &[u8]) -> Option<[Keys; 2]> {
    let head = bytes.get(..12)?;
    let section = bytes.get(..fence_section_len(head)?)?;
    let fences = scan_fences(section, bytes.len() as u64)?;
    let mut sides = [Keys::default(), Keys::default()];
    for (keys, fence) in sides.iter_mut().zip(&fences) {
        for j in 0..fence.offs.len() {
            let from = usize::try_from(fence.offs[j]).ok()?;
            let block = parse_block(
                bytes.get(from..from.checked_add(fence.lens[j] as usize)?)?,
                fence,
                j,
            )?;
            for i in 0..block.ends.len() {
                keys.push(block.key(i), block.spans[i])?;
            }
        }
        keys.shrink();
    }
    Some(sides)
}
/// Both maps of the binary form, noting where each bitmap sits without reading any of them.
/// `None` for anything that is not the exact layout [`TrigramFile::to_binary`] writes: a
/// wrong length, a key out of order or split inside a character, or offsets that go backwards.
fn scan_binary(bytes: &[u8]) -> Option<[Keys; 2]> {
    if bytes.starts_with(MAGIC_BLOCKED) {
        return scan_blocked(bytes);
    }
    let checked = bytes.starts_with(MAGIC_CHECKED);
    let mut at = MAGIC.len() as u64;
    let mut side = || -> Option<Keys> {
        let (keys, end) = scan_side(bytes.get(at as usize..)?, at, checked)?;
        (end <= bytes.len() as u64).then_some(())?;
        at = end;
        Some(keys)
    };
    let sensitive = side()?;
    let folded = side()?;
    (at == bytes.len() as u64).then_some([sensitive, folded])
}
/// A trigram of ASCII characters with no uppercase letter. Lowercasing a text leaves such a
/// window as it was, so the folded postings of it hold every row that has it exactly, plus the
/// rows that have it only cased differently (`Seg`, `SEG`, or the Kelvin sign for `k`). The
/// case-sensitive map stores just those extra rows, which are few, instead of the exact
/// postings, which are about the folded ones. Every other trigram (an uppercase letter, or any
/// non-ASCII character, where folding is not a plain lowercase) is stored exact.
fn plain(gram: &str) -> bool {
    gram.is_ascii() && !gram.bytes().any(|b| b.is_ascii_uppercase())
}
fn grams(text: &str) -> Vec<String> {
    text.chars()
        .collect::<Vec<_>>()
        .windows(3)
        .map(|w| w.iter().collect())
        .collect()
}
/// Trigram to rows, built without a `String` per window. A window of three ASCII characters is
/// a 21-bit key (7 bits a character) into a direct table; the table and each distinct trigram's
/// bitmap exist once, and the `String` is made once per distinct trigram, at [`Self::finish`].
/// A window with any other character (the Unicode path) is a `String` key, as before.
#[derive(Default)]
struct Accumulator {
    /// `1 +` the index into `ascii` of an ASCII trigram's key, or 0. Allocated zeroed on the first
    /// ASCII window, and counted in full as foreground memory (see [`SLOT_BYTES`]) until the
    /// accumulator drops: the allocator may hand back dirty pages that it then zeroes, so a
    /// small input is not assumed to touch few of them.
    slot: Vec<u32>,
    /// Each distinct ASCII trigram: its key, the last row added (so a row repeating it inserts
    /// once), and its rows.
    ascii: Vec<(u32, u32, RoaringBitmap)>,
    other: BTreeMap<String, RoaringBitmap>,
}
const ASCII_KEYS: usize = 1 << 21;
/// What one accumulator's direct table holds (8 MiB); a trigram build has two.
const SLOT_BYTES: i64 = (ASCII_KEYS * size_of::<u32>()) as i64;
impl Drop for Accumulator {
    fn drop(&mut self) {
        if !self.slot.is_empty() {
            crate::warm_graph::charge_foreground(-SLOT_BYTES);
        }
    }
}
impl Accumulator {
    /// Records `row` under a three-character ASCII window with key `key`.
    fn ascii_window(&mut self, key: u32, row: u32) {
        if self.slot.is_empty() {
            crate::warm_graph::charge_foreground(SLOT_BYTES);
            self.slot = vec![0; ASCII_KEYS];
        }
        let slot = &mut self.slot[key as usize];
        if *slot == 0 {
            self.ascii.push((key, u32::MAX, RoaringBitmap::new()));
            *slot = self.ascii.len() as u32;
        }
        let entry = &mut self.ascii[*slot as usize - 1];
        if entry.1 != row {
            entry.1 = row;
            entry.2.insert(row);
        }
    }
    /// Adds every window of `text` (any characters) for `row`. Rows arrive in ascending order.
    fn add(&mut self, text: &str, row: u32) {
        let mut last = ['\0'; 3];
        for (i, c) in text.chars().enumerate() {
            last = [last[1], last[2], c];
            if i < 2 {
                continue;
            }
            if last.iter().all(char::is_ascii) {
                let key = last.iter().fold(0u32, |k, &c| (k << 7) | c as u32);
                self.ascii_window(key, row);
            } else {
                self.other
                    .entry(last.iter().collect())
                    .or_default()
                    .insert(row);
            }
        }
    }
    /// Adds `text`'s windows to `exact`, and those of its lowercase to `folded`. For ASCII text
    /// that is one pass, folding each byte as it rolls in; any other text is two.
    fn add_both(exact: &mut Self, folded: &mut Self, text: &str, row: u32) {
        if !text.is_ascii() {
            exact.add(text, row);
            folded.add(&text.to_lowercase(), row);
            return;
        }
        let (mut k, mut kf) = (0u32, 0u32);
        for (i, b) in text.bytes().enumerate() {
            k = ((k << 7) | u32::from(b)) & (ASCII_KEYS as u32 - 1);
            kf = ((kf << 7) | u32::from(b.to_ascii_lowercase())) & (ASCII_KEYS as u32 - 1);
            if i >= 2 {
                exact.ascii_window(k, row);
                folded.ascii_window(kf, row);
            }
        }
    }
    /// The trigrams as the sorted map the file is written from.
    fn finish(mut self) -> BTreeMap<String, RoaringBitmap> {
        // The table is not needed to write the map: release it (and its charge) first.
        if !self.slot.is_empty() {
            self.slot = Vec::new();
            crate::warm_graph::charge_foreground(-SLOT_BYTES);
        }
        let mut out = std::mem::take(&mut self.other);
        for (key, _, rows) in std::mem::take(&mut self.ascii) {
            let gram = [(key >> 14) & 127, (key >> 7) & 127, key & 127]
                .map(|c| char::from(c as u8))
                .iter()
                .collect();
            out.insert(gram, rows);
        }
        out
    }
}
/// Where the stored JSON can be read again: the segment file (a range read, through the range
/// cache) or, for an index built from other bytes, a held copy.
enum Origin {
    Object {
        file: bf_wal::SegmentFile,
        /// Where the index bytes start in the file.
        base: u64,
    },
    Resident(Bytes),
}
/// Bitmaps read so far, and what they hold.
#[derive(Default)]
struct Filled {
    bitmaps: HashMap<(Side, usize), Arc<RoaringBitmap>>,
    /// Key blocks of the blocked form read so far (block `j` of a side holds entries
    /// `j * BLOCK_ENTRIES` on).
    blocks: Loaded,
    bytes: u64,
}
/// The key blocks a query has, from the cache or just read.
type Loaded = HashMap<(Side, usize), Arc<Keys>>;
/// Heap bytes one cached key block holds, with its map slot.
fn block_bytes(keys: &Keys) -> u64 {
    keys.heap_bytes() + 96
}
/// A segment's trigram index for queries: the keys and where each bitmap sits in the stored
/// bytes, built by one pass over the file's tables (or its JSON, for a legacy file), and the bitmaps themselves, read and decoded when a
/// query asks for one and kept (and charged) from then on. A fuzzy or pattern query needs about
/// 10 of the 35,000 trigrams, and decoding the digits of the rest was most of a cold query.
pub(crate) struct Trigrams {
    /// Whether the stored bitmaps are Roaring's bytes (the binary form) or JSON arrays (legacy).
    binary: bool,
    /// Whether the case-sensitive map stores plain trigrams as differences (`BFTG0002` and later).
    shared: bool,
    /// Whether each stored bitmap has a CRC to check when it is read (`BFTG0003`).
    checked: bool,
    sides: [Keys; 2],
    /// The fences of the blocked form read cold, whose key blocks are read as queries need them
    /// (`sides` is then empty); `None` when `sides` holds every key.
    blocked: Option<[Fence; 2]>,
    origin: Origin,
    /// Heap bytes held whatever has been read: the key tables and a held copy of the JSON.
    base: u64,
    filled: Mutex<Filled>,
    /// Tells the decoded cache the new total when bitmaps are added.
    charge: OnceLock<Box<dyn Fn(u64) -> bool + Send + Sync>>,
}
/// The least a cold open asks for of a block's start before it knows how big the first header
/// is: what a request is worth in bytes (the same 64 KiB as [`BITMAP_GAP`]: reading that much
/// that is not wanted costs less than one more request), about 4,000 trigrams a side at 16
/// bytes each.
///
/// The blocked form's fences (about 25 bytes a 256 trigrams: 3 KB of a 20,000-row segment's
/// 19 MB) are well inside it, so a cold query reads no more of the head. A file of the checked
/// form (`BFTG0003`) reads its first header in a second read, of exactly the rest.
pub(crate) const HEAD_GUESS: u64 = 64 << 10;
/// Bitmaps closer than this are read together (the gap is fetched and dropped), and a merged
/// read stays within [`BITMAP_MAX`]: the vector scans' rules (64 KiB, and 2 MiB for vectors).
const BITMAP_GAP: u64 = 64 << 10;
const BITMAP_MAX: u64 = 2 << 20;
/// The length of the checked form's header `bytes` starts with.
fn header_len_of(bytes: &[u8]) -> Result<u64, ApiError> {
    side_header_len(bytes, true)
        .map(|n| n as u64)
        .ok_or_else(crate::segment::corrupt)
}
/// The bytes of the checked form's side header at `at` (a block offset), from `head` (the block's first bytes)
/// when it holds them, with one more read for what it lacks.
async fn side_header(
    reader: &crate::segment::ObjectReader,
    base: u64,
    len: u64,
    at: u64,
    head: &Bytes,
    guess: u64,
) -> Result<Bytes, ApiError> {
    let read = |from: u64, to: u64| async move {
        reader
            .read_exact(base + from..base + to)
            .await
            .map_err(crate::segment::index_error)
    };
    let mut have = if (at as usize) < head.len() {
        head.slice(at as usize..)
    } else {
        Bytes::new()
    };
    if have.len() < 8 {
        let end = (at + guess).min(len);
        if end < at + 8 {
            return Err(crate::segment::corrupt());
        }
        have = read(at, end).await?;
    }
    let want = side_header_len(&have, true).ok_or_else(crate::segment::corrupt)? as u64;
    if at.checked_add(want).is_none_or(|end| end > len) {
        return Err(crate::segment::corrupt());
    }
    if (have.len() as u64) < want {
        let rest = read(at + have.len() as u64, at + want).await?;
        let mut joined = Vec::with_capacity(want as usize);
        joined.extend_from_slice(&have);
        joined.extend_from_slice(&rest);
        have = joined.into();
    }
    Ok(have)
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
    /// Index a stored file's trigram bytes (binary, or legacy JSON). `object` says where they can be
    /// read again (the file and their offset in it); without it, or when legacy JSON is not the
    /// exact bytes this module wrote (spacing, repeated or unsorted keys), a canonical copy is held
    /// instead.
    pub fn open(
        bytes: &[u8],
        object: Option<(bf_wal::SegmentFile, u64)>,
    ) -> Result<Self, ApiError> {
        if bytes.starts_with(MAGIC)
            || bytes.starts_with(MAGIC_SHARED)
            || bytes.starts_with(MAGIC_CHECKED)
            || bytes.starts_with(MAGIC_BLOCKED)
        {
            let sides = scan_binary(bytes).ok_or_else(crate::segment::corrupt)?;
            let (origin, held) = match object {
                Some((file, base)) => (Origin::Object { file, base }, 0),
                None => (Origin::Resident(Bytes::copy_from_slice(bytes)), bytes.len()),
            };
            let base = sides.iter().map(Keys::heap_bytes).sum::<u64>() + held as u64;
            return Ok(Self {
                binary: true,
                shared: !bytes.starts_with(MAGIC),
                checked: bytes.starts_with(MAGIC_CHECKED) || bytes.starts_with(MAGIC_BLOCKED),
                sides,
                blocked: None,
                origin,
                base,
                filled: Mutex::default(),
                charge: OnceLock::new(),
            });
        }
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
            binary: false,
            shared: false,
            checked: false,
            sides,
            blocked: None,
            origin,
            base,
            filled: Mutex::default(),
            charge: OnceLock::new(),
        })
    }
    /// Open a binary index in a stored file without reading its bitmaps, or most of its bytes:
    /// `head` is the block's first bytes (a guess of [`HEAD_GUESS`], or all of the block when
    /// that is shorter), and each side's header is read from where the one before it ends (its
    /// first bitmap-end table says where), so a cold open reads the two headers (the keys and
    /// where each bitmap sits, about 16 bytes a trigram) and never the bitmaps. A query then
    /// range-reads the few it needs. `None` for a block that is not the checked form (the caller
    /// reads it whole, and the block's CRC checks it: the older forms have no CRC of their own).
    /// The block's CRC is not checked here (it covers bytes this does not read), so every byte
    /// used is covered by one of its own: each side's header CRC when the headers are scanned,
    /// and each bitmap's CRC when it is read.
    pub async fn open_ranged(
        file: &bf_wal::SegmentFile,
        reader: &crate::segment::ObjectReader,
        base: u64,
        len: u64,
        head: Bytes,
    ) -> Result<Option<Self>, ApiError> {
        if head.starts_with(MAGIC_BLOCKED) {
            return Self::open_fenced(file, reader, base, len, head)
                .await
                .map(Some);
        }
        if !head.starts_with(MAGIC_CHECKED) {
            return Ok(None);
        }
        let mut at = MAGIC.len() as u64;
        let mut guessed = HEAD_GUESS;
        let mut sides = Vec::with_capacity(2);
        for _ in 0..2 {
            // The second side is at least about as big as the first (the shared form has every
            // trigram in the folded map), so ask for twice the first's header and read the
            // rest only when it is longer.
            let guess = guessed.max(HEAD_GUESS);
            let header = side_header(reader, base, len, at, &head, guess).await?;
            guessed = 2 * header_len_of(&header)?;
            // 150,000 keys take milliseconds to scan and check: off the reactor.
            let (keys, end) = crate::ann_dir::on_worker(async move {
                scan_side(&header, at, true).ok_or_else(crate::segment::corrupt)
            })
            .await?;
            if end > len {
                return Err(crate::segment::corrupt());
            }
            sides.push(keys);
            at = end;
        }
        if at != len {
            return Err(crate::segment::corrupt());
        }
        let folded = sides.pop().expect("two sides");
        let sides = [sides.pop().expect("two sides"), folded];
        let base_bytes = sides.iter().map(Keys::heap_bytes).sum::<u64>();
        Ok(Some(Self {
            binary: true,
            shared: true,
            checked: true,
            sides,
            blocked: None,
            origin: Origin::Object {
                file: file.clone(),
                base,
            },
            base: base_bytes,
            filled: Mutex::default(),
            charge: OnceLock::new(),
        }))
    }
    /// Opens the blocked form: the fences are the start of the block, in the first read (a
    /// longer section costs one more read, of exactly the rest). No key block is read until a
    /// query asks for one.
    async fn open_fenced(
        file: &bf_wal::SegmentFile,
        reader: &crate::segment::ObjectReader,
        base: u64,
        len: u64,
        head: Bytes,
    ) -> Result<Self, ApiError> {
        let want = fence_section_len(&head).ok_or_else(crate::segment::corrupt)? as u64;
        if want > len {
            return Err(crate::segment::corrupt());
        }
        let section = if head.len() as u64 >= want {
            head.slice(..want as usize)
        } else {
            reader
                .read_exact(base..base + want)
                .await
                .map_err(crate::segment::index_error)?
        };
        let fences = crate::ann_dir::on_worker(async move {
            scan_fences(&section, len).ok_or_else(crate::segment::corrupt)
        })
        .await?;
        let base_bytes = fences.iter().map(Fence::heap_bytes).sum::<u64>();
        Ok(Self {
            binary: true,
            shared: true,
            checked: true,
            sides: [Keys::default(), Keys::default()],
            blocked: Some(fences),
            origin: Origin::Object {
                file: file.clone(),
                base,
            },
            base: base_bytes,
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
        loaded: &Loaded,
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
        let spans = missing
            .iter()
            .map(|&(side, i)| {
                self.span(side, i, loaded)
                    .ok_or_else(crate::segment::corrupt)
            })
            .collect::<Result<Vec<(u64, u32)>, _>>()?;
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
                    .read_batch_exact(ranges, BITMAP_GAP, BITMAP_MAX)
                    .await
                    .map_err(crate::segment::index_error)?
            }
        };
        let mut added = Vec::with_capacity(missing.len());
        for (want, text) in missing.into_iter().zip(&texts) {
            // A ranged read skips the block's CRC, so each bitmap carries its own.
            let text = if self.checked {
                crc_checked(text)?
            } else {
                text
            };
            let bitmap = if self.binary {
                parse_binary_bitmap(text)?
            } else {
                parse_bitmap(text)?
            };
            added.push((want, Arc::new(bitmap)));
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
                let text = &bytes[at as usize..at as usize + len as usize];
                let text = if self.checked {
                    crc_checked(text)?
                } else {
                    text
                };
                let bitmap = if self.binary {
                    parse_binary_bitmap(text)?
                } else {
                    parse_bitmap(text)?
                };
                out.insert((s == 1, keys.key(i).to_owned()), bitmap);
            }
        }
        Ok(out)
    }
    /// Where `gram`'s postings are for a query in `side`: its key, and in the shared form a
    /// key whose rows are to be removed from it. A [`plain`] trigram read case-sensitively is
    /// the folded postings less the stored difference (if any), which is exactly the rows that
    /// have it: a text window of lowercase ASCII is the same window after lowercasing
    /// (lowercasing is per character for ASCII, and an expanding `İ` only inserts characters
    /// between windows), so the folded postings hold every such row.
    fn locate(&self, side: Side, gram: &str, loaded: &Loaded) -> Option<Located> {
        if self.shared && side == Side::Sensitive && plain(gram) {
            let i = self.find(Side::Folded, gram, loaded)?;
            return Some(Located {
                keep: (Side::Folded, i),
                less: self
                    .find(Side::Sensitive, gram, loaded)
                    .map(|j| (Side::Sensitive, j)),
            });
        }
        Some(Located {
            keep: (side, self.find(side, gram, loaded)?),
            less: None,
        })
    }
    /// The index of `gram` among `side`'s keys, from the key block it falls in when the keys are
    /// blocked (the block must be in `loaded`).
    fn find(&self, side: Side, gram: &str, loaded: &Loaded) -> Option<usize> {
        match &self.blocked {
            None => self.sides[side as usize].find(gram),
            Some(fences) => {
                let j = fences[side as usize].block_for(gram)?;
                let keys = loaded.get(&(side, j))?;
                Some(j * BLOCK_ENTRIES + keys.find(gram)?)
            }
        }
    }
    /// Where key `i` of `side`'s bitmap sits.
    fn span(&self, side: Side, i: usize, loaded: &Loaded) -> Option<(u64, u32)> {
        match &self.blocked {
            None => self.sides[side as usize].spans.get(i).copied(),
            Some(_) => {
                let j = i / BLOCK_ENTRIES;
                loaded
                    .get(&(side, j))?
                    .spans
                    .get(i - j * BLOCK_ENTRIES)
                    .copied()
            }
        }
    }
    /// The key blocks `grams` fall in, from the cache or one batch of ranged reads (each block
    /// checked against its CRC and the fence). A cache the charge refuses holds none, and the
    /// query keeps what it read.
    async fn load_blocks(
        &self,
        store: &bf_storage::Storage,
        grams: &[(Side, String)],
    ) -> Result<Loaded, ApiError> {
        let Some(fences) = &self.blocked else {
            return Ok(Loaded::new());
        };
        let mut needs = Vec::new();
        for (side, gram) in grams {
            // The shared form reads a plain trigram in the first map from the folded one too.
            let both = self.shared && *side == Side::Sensitive && plain(gram);
            for s in [Some(*side), both.then_some(Side::Folded)]
                .into_iter()
                .flatten()
            {
                if let Some(j) = fences[s as usize].block_for(gram) {
                    needs.push((s, j));
                }
            }
        }
        needs.sort_unstable_by_key(|&(side, j)| (side as u8, j));
        needs.dedup();
        let mut loaded = Loaded::new();
        let mut missing = Vec::new();
        {
            let filled = self.filled.lock().expect("trigram lock");
            for &need in &needs {
                match filled.blocks.get(&need) {
                    Some(keys) => {
                        loaded.insert(need, keys.clone());
                    }
                    None => missing.push(need),
                }
            }
        }
        if missing.is_empty() {
            return Ok(loaded);
        }
        let Origin::Object { file, base } = &self.origin else {
            return Err(crate::segment::corrupt());
        };
        let ranges = missing
            .iter()
            .map(|&(side, j)| {
                let f = &fences[side as usize];
                base + f.offs[j]..base + f.offs[j] + u64::from(f.lens[j])
            })
            .collect();
        let texts = crate::segment::ObjectReader::new(store, file)
            .read_batch_exact(ranges, BLOCK_GAP, BITMAP_MAX)
            .await
            .map_err(crate::segment::index_error)?;
        let mut added = Vec::with_capacity(missing.len());
        for (&(side, j), text) in missing.iter().zip(&texts) {
            let keys =
                parse_block(text, &fences[side as usize], j).ok_or_else(crate::segment::corrupt)?;
            added.push(((side, j), Arc::new(keys)));
        }
        let mut filled = self.filled.lock().expect("trigram lock");
        let fresh: u64 = added
            .iter()
            .filter(|(k, _)| !filled.blocks.contains_key(k))
            .map(|(_, keys)| block_bytes(keys))
            .sum();
        let keep = match self.charge.get() {
            Some(charge) if fresh > 0 => charge(self.base + filled.bytes + fresh),
            _ => true,
        };
        for (need, keys) in added {
            if keep {
                filled.blocks.entry(need).or_insert_with(|| keys.clone());
            }
            loaded.insert(need, keys);
        }
        if keep {
            filled.bytes += fresh;
        }
        Ok(loaded)
    }
    pub async fn candidates(
        &self,
        store: &bf_storage::Storage,
        f: &Filter,
        live: &RoaringBitmap,
    ) -> Result<RoaringBitmap, ApiError> {
        // A blocked index first reads the key blocks the query's trigrams fall in: a listing
        // pass stands every trigram in as present and records which it asks for.
        let everyone = Arc::new(live.clone());
        let loaded = if self.blocked.is_some() {
            let none = Loaded::new();
            let mut list = Plan {
                file: self,
                loaded: &none,
                full: Some(everyone.clone()),
                wanted: Vec::new(),
                got: None,
                asked: Some(Vec::new()),
            };
            self.compute(f, live, &mut list)?;
            self.load_blocks(store, &list.asked.unwrap_or_default())
                .await?
        } else {
            Loaded::new()
        };
        // Planning pass: every key that is present stands in with all of `live`, so the AND/OR
        // tree is evaluated against key presence alone. A conjunction with a missing key is
        // empty, so its other keys are dropped from the list (the planner rewinds them), and
        // only the bitmaps of surviving branches are read. The planning result is a superset
        // of the real one, so a dropped branch is empty in the real pass too.
        let mut plan = Plan {
            file: self,
            loaded: &loaded,
            full: Some(everyone),
            wanted: Vec::new(),
            got: None,
            asked: None,
        };
        let planned = self.compute(f, live, &mut plan)?;
        let mut wanted = plan.wanted;
        if planned.is_empty() {
            return Ok(planned);
        }
        wanted.sort_unstable_by_key(|&(side, i)| (side as u8, i));
        wanted.dedup();
        let got = self.resolve(store, &wanted, &loaded).await?;
        let mut real = Plan {
            file: self,
            loaded: &loaded,
            full: None,
            wanted: Vec::new(),
            got: Some(got),
            asked: None,
        };
        self.compute(f, live, &mut real)
    }
    fn compute(
        &self,
        f: &Filter,
        live: &RoaringBitmap,
        postings: &mut Plan,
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
        let mark = postings.mark();
        let mut present = 0;
        for gram in grams {
            if let Some(rows) = postings.get(side, &gram) {
                present += 1;
                for row in rows.within(live) {
                    *counts.entry(row).or_default() += 1;
                }
            }
        }
        if present < required {
            // A row needs `required` of the grams, and fewer keys exist: nothing can match.
            postings.rewind(mark);
            return Ok(RoaringBitmap::new());
        }
        Ok(counts
            .into_iter()
            .filter_map(|(row, count)| (count >= required).then_some(row))
            .collect())
    }
}
/// How a query looks up trigrams: in the planning pass (`full` set) a present key is every live
/// row and the keys looked up are listed in `wanted`; in the real pass (`got` set) a key is its
/// bitmap as read.
struct Plan<'a> {
    file: &'a Trigrams,
    loaded: &'a Loaded,
    /// In a listing pass, the trigrams asked for (every trigram is then present).
    asked: Option<Vec<(Side, String)>>,
    full: Option<Arc<RoaringBitmap>>,
    wanted: Vec<(Side, usize)>,
    got: Option<HashMap<(Side, usize), Arc<RoaringBitmap>>>,
}
impl Plan<'_> {
    fn get(&mut self, side: Side, gram: &str) -> Option<Posting> {
        if let Some(asked) = &mut self.asked {
            asked.push((side, gram.to_owned()));
            return Some(Posting {
                keep: self.full.clone()?,
                less: None,
            });
        }
        let at = self.file.locate(side, gram, self.loaded)?;
        if let Some(full) = &self.full {
            self.wanted.push(at.keep);
            self.wanted.extend(at.less);
            return Some(Posting {
                keep: full.clone(),
                less: None,
            });
        }
        let got = self.got.as_ref()?;
        Some(Posting {
            keep: got.get(&at.keep)?.clone(),
            less: at.less.and_then(|less| got.get(&less).cloned()),
        })
    }
    /// A point to rewind to: the keys listed so far.
    fn mark(&self) -> usize {
        self.wanted.len()
    }
    /// Drops the keys listed since `mark`, for a branch found empty.
    fn rewind(&mut self, mark: usize) {
        self.wanted.truncate(mark);
    }
}
/// One trigram's rows: those of `keep`, less those of `less`. Applied to the rows a query still
/// holds, which are fewer than the postings, so the difference is never built.
struct Posting {
    keep: Arc<RoaringBitmap>,
    less: Option<Arc<RoaringBitmap>>,
}
impl Posting {
    /// The rows of `live` with this trigram.
    fn within(&self, live: &RoaringBitmap) -> RoaringBitmap {
        let mut rows = &*self.keep & live;
        if let Some(less) = &self.less {
            rows -= &**less;
        }
        rows
    }
    /// Drops the rows of `rows` without this trigram.
    fn narrow(&self, rows: &mut RoaringBitmap) {
        *rows &= &*self.keep;
        if let Some(less) = &self.less {
            *rows -= &**less;
        }
    }
}
impl TrigramFile {
    /// The stored bytes: [`MAGIC_CHECKED`], then the sensitive map (a [`plain`] trigram stored as the
    /// difference from its folded rows, as [`TrigramFile::build`] makes it) and the folded map, each as
    ///
    /// - `n` (u32), the number of trigrams, and `keys_len` (u32), the bytes of all the keys;
    /// - `n` key end offsets (u32 each, into the key blob);
    /// - `n` bitmap end offsets (u64 each, into the bitmap blob);
    /// - the key blob: every trigram's UTF-8 in ascending byte order, back to back;
    /// - a CRC-32 (u32) of the magic and everything above in this side's header;
    /// - the bitmap blob: every trigram's bitmap in Roaring's portable serialization, each
    ///   followed by its own CRC-32 (u32), back to back, in key order. A bitmap end offset
    ///   counts the CRC.
    ///
    /// All integers are little-endian. A key is found by binary search over the end offsets, and
    /// a bitmap is one range of the file.
    pub fn to_binary(&self) -> Result<Vec<u8>, ApiError> {
        self.write_blocked()
    }
    /// The checked form (`BFTG0003`), for tests of the reader.
    #[cfg(test)]
    fn to_binary_v3(&self) -> Result<Vec<u8>, ApiError> {
        self.write(MAGIC_CHECKED)
    }
    /// The blocked form, `BFTG0004`:
    /// - the magic, the length of the fence payload (u32), the payload, and a CRC-32 of all of
    ///   those, so the fence is read and checked at once, and sits at the start of the block;
    /// - the payload, for each map in turn: the number of keys (u32), the number of key blocks
    ///   (u32), and the offset where the map ends (u64); then for each block its offset (u64),
    ///   length (u32), the offset of its first bitmap (u64), and its first key (a u16 length, then
    ///   the bytes);
    /// - then each map's blocks, back to back, and its bitmaps. A block holds
    ///   [`BLOCK_ENTRIES`] keys (the last holds the rest): the count (u32), the end of each key in
    ///   the key blob (u32 each), the length of each bitmap (u32 each, the CRC included), the key
    ///   blob, and a CRC-32 of all of those;
    /// - the bitmaps are the checked form's: Roaring's portable serialization, each followed by
    ///   its own CRC-32, back to back in key order.
    ///
    /// All integers are little-endian. A key is found by binary search of the fence and then of
    /// one block, and a bitmap is one range of the file.
    fn write_blocked(&self) -> Result<Vec<u8>, ApiError> {
        struct Built {
            n: usize,
            blocks: Vec<Vec<u8>>,
            firsts: Vec<String>,
            starts: Vec<u64>,
            bitmaps: Vec<u8>,
        }
        let mut built = Vec::with_capacity(2);
        for map in [&self.sensitive, &self.folded] {
            let mut side = Built {
                n: map.len(),
                blocks: vec![],
                firsts: vec![],
                starts: vec![],
                bitmaps: vec![],
            };
            let entries: Vec<_> = map.iter().collect();
            for chunk in entries.chunks(BLOCK_ENTRIES) {
                side.firsts.push(chunk[0].0.clone());
                side.starts.push(side.bitmaps.len() as u64);
                let mut block = Vec::new();
                block.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
                let mut end = 0u32;
                for (key, _) in chunk {
                    end += key.len() as u32;
                    block.extend_from_slice(&end.to_le_bytes());
                }
                for (_, bitmap) in chunk {
                    let from = side.bitmaps.len();
                    bitmap
                        .serialize_into(&mut side.bitmaps)
                        .map_err(crate::segment::index_error)?;
                    let crc = crc32fast::hash(&side.bitmaps[from..]);
                    side.bitmaps.extend_from_slice(&crc.to_le_bytes());
                    block.extend_from_slice(&((side.bitmaps.len() - from) as u32).to_le_bytes());
                }
                for (key, _) in chunk {
                    block.extend_from_slice(key.as_bytes());
                }
                let crc = crc32fast::hash(&block);
                block.extend_from_slice(&crc.to_le_bytes());
                side.blocks.push(block);
            }
            built.push(side);
        }
        let payload: usize = built
            .iter()
            .map(|b| 16 + b.firsts.iter().map(|k| 22 + k.len()).sum::<usize>())
            .sum();
        let section = MAGIC_BLOCKED.len() + 4 + payload + 4;
        let mut out = Vec::with_capacity(
            section
                + built
                    .iter()
                    .map(|b| b.bitmaps.len() + b.blocks.iter().map(Vec::len).sum::<usize>())
                    .sum::<usize>(),
        );
        out.extend_from_slice(MAGIC_BLOCKED);
        out.extend_from_slice(&(payload as u32).to_le_bytes());
        let mut at = section as u64;
        for side in &built {
            let blocks_len: u64 = side.blocks.iter().map(|b| b.len() as u64).sum();
            let bitmaps_at = at + blocks_len;
            let end = bitmaps_at + side.bitmaps.len() as u64;
            out.extend_from_slice(
                &u32::try_from(side.n)
                    .map_err(crate::segment::index_error)?
                    .to_le_bytes(),
            );
            out.extend_from_slice(&(side.blocks.len() as u32).to_le_bytes());
            out.extend_from_slice(&end.to_le_bytes());
            let mut off = at;
            for (j, block) in side.blocks.iter().enumerate() {
                out.extend_from_slice(&off.to_le_bytes());
                out.extend_from_slice(&(block.len() as u32).to_le_bytes());
                out.extend_from_slice(&(bitmaps_at + side.starts[j]).to_le_bytes());
                let key = &side.firsts[j];
                out.extend_from_slice(
                    &u16::try_from(key.len())
                        .map_err(crate::segment::index_error)?
                        .to_le_bytes(),
                );
                out.extend_from_slice(key.as_bytes());
                off += block.len() as u64;
            }
            at = end;
        }
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        for side in &built {
            for block in &side.blocks {
                out.extend_from_slice(block);
            }
            out.extend_from_slice(&side.bitmaps);
        }
        Ok(out)
    }
    /// The shared form without CRCs, for tests of the reader.
    #[cfg(test)]
    fn to_binary_v2(&self) -> Result<Vec<u8>, ApiError> {
        self.write(MAGIC_SHARED)
    }
    /// The first binary form, for tests of the reader (the maps must be [`Self::build_full`]).
    #[cfg(test)]
    fn to_binary_v1(&self) -> Result<Vec<u8>, ApiError> {
        self.write(MAGIC)
    }
    #[cfg(test)]
    fn write(&self, magic: &[u8; 8]) -> Result<Vec<u8>, ApiError> {
        let size: usize = [&self.sensitive, &self.folded]
            .iter()
            .flat_map(|map| map.values())
            .map(RoaringBitmap::serialized_size)
            .sum();
        let mut out = Vec::with_capacity(MAGIC.len() + size + 64 * 1024);
        out.extend_from_slice(magic);
        let checked = magic == MAGIC_CHECKED;
        for map in [&self.sensitive, &self.folded] {
            let side_start = out.len();
            let n = u32::try_from(map.len()).map_err(crate::segment::index_error)?;
            let keys_len = u32::try_from(map.keys().map(String::len).sum::<usize>())
                .map_err(crate::segment::index_error)?;
            out.extend_from_slice(&n.to_le_bytes());
            out.extend_from_slice(&keys_len.to_le_bytes());
            let mut end = 0u32;
            for key in map.keys() {
                end += key.len() as u32;
                out.extend_from_slice(&end.to_le_bytes());
            }
            let mut end = 0u64;
            for bitmap in map.values() {
                end += bitmap.serialized_size() as u64 + if checked { 4 } else { 0 };
                out.extend_from_slice(&end.to_le_bytes());
            }
            for key in map.keys() {
                out.extend_from_slice(key.as_bytes());
            }
            if checked {
                let mut hasher = crc32fast::Hasher::new();
                hasher.update(MAGIC_CHECKED);
                hasher.update(&out[side_start..]);
                out.extend_from_slice(&hasher.finalize().to_le_bytes());
            }
            for bitmap in map.values() {
                let from = out.len();
                bitmap
                    .serialize_into(&mut out)
                    .map_err(crate::segment::index_error)?;
                if checked {
                    let crc = crc32fast::hash(&out[from..]);
                    out.extend_from_slice(&crc.to_le_bytes());
                }
            }
        }
        Ok(out)
    }
    /// The index of `docs`' attribute `name`, for writing: the folded map in full, and the
    /// sensitive map with each [`plain`] trigram as the rows it lacks from the folded map.
    pub fn build<D: std::borrow::Borrow<Document>>(docs: &BTreeMap<Id, D>, name: &str) -> Self {
        Self::build_with(docs, name, true)
    }
    /// Both maps in full (the first binary form and the legacy JSON hold these).
    #[cfg(test)]
    fn build_full<D: std::borrow::Borrow<Document>>(docs: &BTreeMap<Id, D>, name: &str) -> Self {
        Self::build_with(docs, name, false)
    }
    /// [`Self::build`] as it was before the integer-keyed accumulator: a `String` per window.
    #[cfg(test)]
    fn build_reference<D: std::borrow::Borrow<Document>>(
        docs: &BTreeMap<Id, D>,
        name: &str,
        shared: bool,
    ) -> Self {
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
        out.settle(shared)
    }
    fn build_with<D: std::borrow::Borrow<Document>>(
        docs: &BTreeMap<Id, D>,
        name: &str,
        shared: bool,
    ) -> Self {
        let mut out = Self::default();
        let (mut sensitive, mut folded) = (Accumulator::default(), Accumulator::default());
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
                Accumulator::add_both(&mut sensitive, &mut folded, s, row as u32);
            }
        }
        out.sensitive = sensitive.finish();
        out.folded = folded.finish();
        out.settle(shared)
    }
    /// Turns the two full maps into what is written: with `shared`, each plain trigram of the
    /// case-sensitive map as the rows it lacks from the folded map; and run containers.
    fn settle(mut self, shared: bool) -> Self {
        let out = &mut self;
        if shared {
            // A plain trigram keeps only the rows that have it cased differently.
            let folded = &out.folded;
            out.sensitive.retain(|gram, rows| {
                if !plain(gram) {
                    return true;
                }
                // A plain trigram folds to itself, so every row that has it is in the folded map.
                // A missing entry would make the reader's folded-less-difference empty and drop
                // matches, so it fails the write loudly rather than writing a lossy index.
                let all = folded
                    .get(gram)
                    .expect("a plain trigram folds to itself, so the folded map holds it");
                *rows = all - &*rows;
                !rows.is_empty()
            });
        }
        // Rows in id order give long runs of consecutive rows: store those as run containers
        // (part of Roaring's portable format, so every reader decodes them as before).
        for bitmap in out.sensitive.values_mut().chain(out.folded.values_mut()) {
            // A short bitmap has no run worth a container (a run costs 4 bytes, a value 2).
            if bitmap.len() >= 16 {
                bitmap.optimize();
            }
        }
        self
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
    postings: &mut Plan,
    live: &RoaringBitmap,
) -> RoaringBitmap {
    // A branch that comes out empty needs none of the keys it listed.
    let mark = postings.mark();
    let rows = regex_branch(hir, postings, live);
    if rows.is_empty() {
        postings.rewind(mark);
    }
    rows
}
fn regex_branch(
    hir: &regex_syntax::hir::Hir,
    postings: &mut Plan,
    live: &RoaringBitmap,
) -> RoaringBitmap {
    use regex_syntax::hir::HirKind;
    if live.is_empty() {
        return RoaringBitmap::new();
    }
    if let Some(strings) = exact_strings(hir) {
        let mut out = RoaringBitmap::new();
        for text in strings {
            let mut rows = live.clone();
            let mark = postings.mark();
            for gram in grams(&text) {
                match postings.get(Side::Sensitive, &gram) {
                    Some(posting) => posting.narrow(&mut rows),
                    None => rows.clear(),
                }
                if rows.is_empty() {
                    break;
                }
            }
            if rows.is_empty() {
                postings.rewind(mark);
            }
            out |= rows;
        }
        return out;
    }
    match hir.kind() {
        HirKind::Concat(xs) => {
            let mut rows = windowed(hir, postings, live);
            for x in xs {
                if rows.is_empty() {
                    break;
                }
                rows = regex_candidates(x, postings, &rows);
                if rows.is_empty() {
                    break;
                }
            }
            rows
        }
        HirKind::Alternation(xs) => xs.iter().fold(RoaringBitmap::new(), |rows, x| {
            rows | regex_candidates(x, postings, live)
        }),
        HirKind::Capture(c) => regex_candidates(&c.sub, postings, live),
        HirKind::Repetition(r) if r.min > 0 => regex_candidates(&r.sub, postings, live),
        _ => live.clone(),
    }
}
/// The characters each position of a concatenation can match, in order, or `None` where the
/// text is not a short set of characters (a repetition, a large class, or bytes that are not
/// UTF-8). Zero-width parts (anchors, empty) are skipped: they leave their neighbors adjacent
/// in the text.
fn positions(hir: &regex_syntax::hir::Hir, out: &mut Vec<Option<Vec<char>>>) {
    use regex_syntax::hir::{Class, HirKind};
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => {}
        HirKind::Literal(lit) => match std::str::from_utf8(&lit.0) {
            Ok(text) => out.extend(text.chars().map(|c| Some(vec![c]))),
            Err(_) => out.push(None),
        },
        HirKind::Class(Class::Unicode(class)) => {
            let total: usize = class.iter().map(|r| r.len()).sum();
            out.push((0 < total && total <= CLASS_CHARS).then(|| {
                class
                    .iter()
                    .flat_map(|r| r.start()..=r.end())
                    .collect::<Vec<_>>()
            }));
        }
        HirKind::Class(Class::Bytes(class)) => {
            let total: usize = class.iter().map(|r| r.len()).sum();
            let ascii = class.iter().all(|r| r.end() < 0x80);
            out.push((ascii && 0 < total && total <= CLASS_CHARS).then(|| {
                class
                    .iter()
                    .flat_map(|r| r.start()..=r.end())
                    .map(char::from)
                    .collect::<Vec<_>>()
            }));
        }
        HirKind::Capture(c) => positions(&c.sub, out),
        HirKind::Concat(xs) => xs.iter().for_each(|x| positions(x, out)),
        _ => out.push(None),
    }
}
/// The most characters a class may hold to be looked up (a case-insensitive letter is 2 to 4).
const CLASS_CHARS: usize = 64;
/// The most trigrams one window of a concatenation looks up.
const WINDOW_VARIANTS: usize = 64;
/// How the folded map spells `c`: the characters a text's lowercase holds where `c` was. A
/// character whose lowercase is several characters (`İ`) is `None`: the text's windows around it
/// are not windows of the pattern. The three sigmas fold to `σ` or `ς`, as the lowercase of a
/// text does by position.
fn folded_forms(c: char) -> Option<Vec<char>> {
    if matches!(c, 'Σ' | 'σ' | 'ς') {
        return Some(vec!['σ', 'ς']);
    }
    let mut lower = c.to_lowercase();
    let first = lower.next()?;
    lower.next().is_none().then_some(vec![first])
}
/// Candidates from every window of three consecutive positions of a concatenation, which is
/// what a pattern too long to enumerate case variants of (a long `IGlob`, or a `(?i)` regex)
/// has: a window of plain characters looks up its trigram in the case-sensitive map, as an
/// enumerated string does, and any other window looks up each trigram its characters can fold
/// to in the folded map (lowercase, as the index builder writes it), which holds the rows that
/// have the window in any case. Windows of the text, not of the pattern: a window the folded
/// map cannot spell (see [`folded_forms`]) or that has too many variants is skipped, which only
/// widens the candidates. The rows are a superset of the matches; verification decides.
fn windowed(
    hir: &regex_syntax::hir::Hir,
    postings: &mut Plan,
    live: &RoaringBitmap,
) -> RoaringBitmap {
    let mut places = Vec::new();
    positions(hir, &mut places);
    let mut rows = live.clone();
    for window in places.windows(3) {
        let Some(sets) = window.iter().cloned().collect::<Option<Vec<_>>>() else {
            continue;
        };
        let plain = sets.iter().all(|set| set.len() == 1);
        let (side, variants) = if plain {
            (
                Side::Sensitive,
                vec![sets.iter().map(|set| set[0]).collect::<String>()],
            )
        } else {
            let mut spelled = Vec::new();
            for set in &sets {
                let mut forms = Vec::new();
                for &c in set {
                    let Some(f) = folded_forms(c) else {
                        forms.clear();
                        break;
                    };
                    forms.extend(f);
                }
                forms.sort_unstable();
                forms.dedup();
                spelled.push(forms);
            }
            let count = spelled
                .iter()
                .try_fold(1usize, |n, f| n.checked_mul(f.len()))
                .unwrap_or(usize::MAX);
            if count == 0 || count > WINDOW_VARIANTS {
                continue;
            }
            let mut out = vec![String::new()];
            for forms in &spelled {
                out = out
                    .iter()
                    .flat_map(|a| forms.iter().map(move |c| format!("{a}{c}")))
                    .collect();
            }
            (Side::Folded, out)
        };
        let mut found = RoaringBitmap::new();
        for gram in variants {
            if let Some(posting) = postings.get(side, &gram) {
                found |= posting.within(&rows);
            }
        }
        rows &= found;
        if rows.is_empty() {
            break;
        }
    }
    rows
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
        let file = TrigramFile::build_full(&docs, "s");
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
    /// Run containers are in Roaring's portable format: a file with them reads back to the same
    /// maps through the ordinary reader, and is smaller than the same maps without runs.
    #[test]
    fn run_containers_read_back() {
        let docs = docs_of((0..5000).map(|i| format!("Category-{} user{}", i / 500, i)));
        let file = TrigramFile::build(&docs, "s");
        let bytes = file.to_binary().unwrap();
        let mut plain = TrigramFile {
            sensitive: file.sensitive.clone(),
            folded: file.folded.clone(),
        };
        for b in plain
            .sensitive
            .values_mut()
            .chain(plain.folded.values_mut())
        {
            b.remove_run_compression();
        }
        assert!(plain.to_binary().unwrap().len() > bytes.len() * 2);
        for (a, b) in [(&file, &bytes), (&plain, &plain.to_binary().unwrap())] {
            let read = Trigrams::open(b, None).unwrap().entries().unwrap();
            assert_eq!(read, maps(a));
        }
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
        let bytes = serde_json::to_vec(&TrigramFile::build_full(&docs, "s")).unwrap();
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
    fn mixed_docs() -> BTreeMap<Id, Document> {
        let mut texts: Vec<String> = [
            "say \"hello\" back\\slash tab\there\u{1}",
            "Ünïcödé 🐡 straße İstanbul",
            "plain ascii text with repeated repeated repeated words",
            "alpha beta gamma",
            "alphabet soup",
            "ab",
            "",
        ]
        .map(String::from)
        .to_vec();
        // Dense, sparse, and run-length containers over more than one 65,536-row chunk.
        texts.extend((0..70_000u64).map(|i| match i % 7 {
            0 => "dense run abc".into(),
            1 => format!("rare{}", i % 5003),
            _ => "xyz".into(),
        }));
        docs_of(texts.into_iter())
    }
    /// The integer-keyed builder writes the same bytes as the `String`-per-window one, for
    /// ASCII, mixed-case, Unicode (including characters whose lowercase changes length), short
    /// and empty strings, repeated windows in a row, and array attributes.
    #[test]
    fn integer_keyed_build_writes_the_same_bytes() {
        let texts = [
            "The quick brown Fox jumps over the lazy dog; THE QUICK brown fox.",
            "aaaaaaaaaa aaaa",
            "ab",
            "",
            "ÄÖÜ straße İstanbul ǅ Kelvin K and k, naïve café — 日本語のテキスト",
            "mixed ASCII then ünï then ASCII Again",
            "\u{0}\u{7f}abc\u{7f}\u{0}",
            "Seg SEG seg sEg",
        ];
        let mut docs = BTreeMap::new();
        let mut at = 0u64;
        for round in 0..40usize {
            for (i, t) in texts.iter().enumerate() {
                let value = match (round + i) % 5 {
                    0 => json!([t, texts[(i + 1) % texts.len()]]),
                    1 => json!(null),
                    2 => json!(7),
                    _ => json!(t),
                };
                let mut doc = Document::new();
                doc.insert("s".into(), value);
                if (round + i) % 11 == 0 {
                    doc.remove("s");
                }
                docs.insert(Id::Uint(at), doc);
                at += 1;
            }
        }
        for docs in [docs, mixed_docs()] {
            let new = TrigramFile::build(&docs, "s");
            assert!(!new.folded.is_empty());
            assert!(
                new.to_binary().unwrap()
                    == TrigramFile::build_reference(&docs, "s", true)
                        .to_binary()
                        .unwrap()
            );
            assert!(
                TrigramFile::build_full(&docs, "s").to_binary_v1().unwrap()
                    == TrigramFile::build_reference(&docs, "s", false)
                        .to_binary_v1()
                        .unwrap()
            );
        }
    }
    /// Build time of the integer-keyed accumulator against the `String`-per-window one, at 40,000
    /// passages of about 600 bytes (Round TB1's fixture). Run with
    /// `cargo test --release -p bf-engine --lib trigram_build_speed -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing, not a check"]
    fn trigram_build_speed() {
        let mut text = String::new();
        for e in std::fs::read_dir("../../docs").unwrap().flatten() {
            if e.path().extension().is_some_and(|x| x == "md") {
                text.push_str(&std::fs::read_to_string(e.path()).unwrap());
            }
        }
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut seed = 0x9e3779b97f4a7c15u64;
        let passages = (0..40_000).map(|_| {
            let mut s = String::new();
            while s.len() < 600 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                s.push_str(words[(seed % words.len() as u64) as usize]);
                s.push(' ');
            }
            s
        });
        let docs = docs_of(passages);
        let time = |f: &dyn Fn() -> TrigramFile| {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let file = f();
                best = best.min(t.elapsed().as_secs_f64());
                drop(file);
            }
            best
        };
        for _ in 0..2 {
            let old = time(&|| TrigramFile::build_reference(&docs, "s", true));
            let new = time(&|| TrigramFile::build(&docs, "s"));
            eprintln!(
                "TRIGRAM BUILD 40,000 passages: reference {old:.3} s, integer keys {new:.3} s ({:.2} times)",
                old / new
            );
        }
    }
    /// Both stored forms read to the same bitmaps, and a binary file is a fraction of the JSON.
    #[test]
    fn binary_and_json_forms_read_the_same() {
        let file = TrigramFile::build_full(&mixed_docs(), "s");
        let json = serde_json::to_vec(&file).unwrap();
        let binary = file.to_binary_v1().unwrap();
        assert!(binary.starts_with(MAGIC));
        assert!(
            binary.len() * 2 < json.len(),
            "{} vs {}",
            binary.len(),
            json.len()
        );
        let from_binary = Trigrams::open(&binary, None).unwrap();
        assert!(from_binary.binary);
        assert!(from_binary.entries().unwrap() == maps(&file));
        assert!(Trigrams::open(&json, None).unwrap().entries().unwrap() == maps(&file));
        // Writing is deterministic.
        assert!(binary == file.to_binary_v1().unwrap());
        // An empty index and one empty side.
        let empty = TrigramFile::default().to_binary_v1().unwrap();
        assert!(
            Trigrams::open(&empty, None)
                .unwrap()
                .entries()
                .unwrap()
                .is_empty()
        );
    }
    /// Every kind of pattern filter returns the same candidates from the JSON form and the
    /// binary form of one index.
    #[tokio::test]
    async fn binary_and_json_forms_give_the_same_candidates() {
        let docs = mixed_docs();
        let file = TrigramFile::build_full(&docs, "s");
        let json = Trigrams::open(&serde_json::to_vec(&file).unwrap(), None).unwrap();
        let binary = Trigrams::open(&file.to_binary_v1().unwrap(), None).unwrap();
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let live: RoaringBitmap = (0..docs.len() as u32).filter(|r| r % 11 != 3).collect();
        let fuzzy = |q: &str, d: u32, sensitive: bool| json!(["s","Fuzzy",q,{"max_edit_distance":[{"min_query_chars":3*(d+1),"distance":d}],"case_sensitive":sensitive}]);
        let filters = [
            json!(["s", "Glob", "*alpha*"]),
            json!(["s", "IGlob", "*ALPHA*"]),
            json!(["s", "NotGlob", "*alpha*"]),
            json!(["s", "Glob", "rare5*"]),
            json!(["s", "Regex", "dense (run|walk) a.c"]),
            json!(["s", "Regex", "(?i)STRASSE|straße"]),
            json!(["s", "Regex", "^$"]),
            json!(["s", "Regex", "zzzzzz"]),
            fuzzy("alpah", 1, false),
            fuzzy("ALPHABET", 2, true),
            fuzzy("denze run", 1, false),
            fuzzy("🐡 straße", 1, false),
            fuzzy("qqqqqqqq", 1, false),
            fuzzy("ab", 0, false),
        ];
        let mut nonempty = 0;
        for f in filters {
            let f = Filter::parse(f).unwrap();
            let a = json.candidates(&store, &f, &live).await.unwrap();
            let b = binary.candidates(&store, &f, &live).await.unwrap();
            assert!(a == b, "candidates differ for {f:?}");
            nonempty += usize::from(!a.is_empty());
        }
        assert!(nonempty >= 8, "the filters should mostly match something");
    }
    /// The shared form (`BFTG0002`) answers every case-sensitive and case-insensitive pattern
    /// with the full form's candidates exactly, so no true match is lost: mixed case,
    /// `İ`, `ß`, Greek final sigma, the Kelvin sign, regex classes, and negated globs.
    #[tokio::test]
    async fn shared_form_never_loses_a_match() {
        let texts = [
            "Hello World",
            "HELLO WORLD",
            "hello world",
            "hElLo",
            "İstanbul İSTANBUL istanbul ISTANBUL",
            "Straße STRASSE strasse",
            "ΟΔΟΣ οδος ΑΣ Σ ΣΑΣ",
            "\u{212a}elvin Kelvin kelvin",
            "caf\u{e9} CAF\u{c9} cafe",
            "ab",
            "",
        ];
        let mut docs = docs_of(texts.iter().map(|s| s.to_string()));
        for i in 0..200u64 {
            docs.insert(
                Id::Uint(100 + i),
                Document::from_iter([("s".into(), json!(format!("Row{i} HELLO {}", i % 3)))]),
            );
        }
        let full = TrigramFile::build_full(&docs, "s");
        let shared_file = TrigramFile::build(&docs, "s");
        let (v1, v2, v3) = (
            full.to_binary_v1().unwrap(),
            shared_file.to_binary_v2().unwrap(),
            shared_file.to_binary_v3().unwrap(),
        );
        assert!(v2.starts_with(MAGIC_SHARED) && v2.len() < v1.len());
        assert!(v3.starts_with(MAGIC_CHECKED) && v3.len() > v2.len());
        let (full, shared, checked) = (
            Trigrams::open(&v1, None).unwrap(),
            Trigrams::open(&v2, None).unwrap(),
            Trigrams::open(&v3, None).unwrap(),
        );
        assert!(shared.shared && !full.shared && checked.shared && checked.checked);
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let live: RoaringBitmap = (0..docs.len() as u32).collect();
        let rows: Vec<String> = docs
            .values()
            .map(|d| d["s"].as_str().unwrap().to_owned())
            .collect();
        let regexes = [
            "Hello",
            "HELLO",
            "hello",
            "(?i)hello",
            "[Hh]ello",
            "^Hel",
            "Wor|WOR",
            "İstan",
            "ISTAN",
            "istan",
            "(?i)istanbul",
            "Straße",
            "STRASSE",
            "(?i)strasse",
            "ΟΔΟΣ",
            "οδος",
            "ΑΣ",
            "ΣΑΣ",
            "(?i)οδος",
            "Kelvin",
            "\\x{212a}elvin",
            "(?i)kelvin",
            "café",
            "CAFÉ",
            "(?i)café",
            "Row1[0-9] HELLO",
            "ab",
            "abc",
            "zzz",
        ];
        // Each filter, and the regex that decides its true matches (a glob has none here).
        let mut filters: Vec<(String, serde_json::Value, Option<regex::Regex>)> = vec![];
        for r in regexes {
            let re = regex::Regex::new(r).unwrap();
            filters.push((format!("Regex {r}"), json!(["s", "Regex", r]), Some(re)));
        }
        for g in [
            "*Hello*",
            "*HELLO*",
            "*hello*",
            "*İstan*",
            "*Straße*",
            "*ΟΔΟΣ*",
            "*Row1?*",
        ] {
            for op in ["Glob", "IGlob", "NotGlob", "NotIGlob"] {
                filters.push((format!("{op} {g}"), json!(["s", op, g]), None));
            }
        }
        let mut exact_checked = 0;
        for (name, f, truth) in &filters {
            let f = Filter::parse(f.clone()).unwrap();
            let a = full.candidates(&store, &f, &live).await.unwrap();
            let b = shared.candidates(&store, &f, &live).await.unwrap();
            assert!(a == b, "{name}: the shared form changed the candidates");
            let c = checked.candidates(&store, &f, &live).await.unwrap();
            assert!(a == c, "{name}: the checked form changed the candidates");
            if let Some(re) = truth {
                for (row, text) in rows.iter().enumerate() {
                    if re.is_match(text) {
                        assert!(b.contains(row as u32), "{name}: lost match {text:?}");
                        exact_checked += 1;
                    }
                }
            }
        }
        assert!(exact_checked > 40);
        let fuzzy = |q: &str, d: u32, sensitive: bool| json!(["s","Fuzzy",q,{"max_edit_distance":[{"min_query_chars":3*(d+1),"distance":d}],"case_sensitive":sensitive}]);
        for (q, d, sensitive) in [
            ("Hello", 0, true),
            ("HELLO", 1, true),
            ("hellp", 1, true),
            ("İstanbul", 1, true),
            ("Straße", 1, true),
            ("ΟΔΟΣ", 0, true),
            ("Kelvin", 1, true),
            ("hello", 1, false),
            ("ΟΔΟΣ", 1, false),
        ] {
            let f = Filter::parse(fuzzy(q, d, sensitive)).unwrap();
            let a = full.candidates(&store, &f, &live).await.unwrap();
            let b = shared.candidates(&store, &f, &live).await.unwrap();
            assert!(a == b, "fuzzy {q}: the shared form changed the candidates");
        }
    }
    /// A cold open reads the keys and the bitmaps a query needs, not the file, and every answer
    /// is the whole-file reader's: tiny files (the whole block is the head), files whose headers
    /// fit the first read, and files whose headers do not; literal, case-insensitive, regex, and
    /// absent patterns; and legacy JSON, which reads whole.
    #[tokio::test]
    async fn cold_open_reads_keys_and_needed_bitmaps_only() {
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        // (alphabet, documents, characters each)
        let shapes: [(&str, usize, usize); 4] = [
            ("abc", 5, 8),
            ("abcdefghijkl0123 -", 3000, 30),
            (
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                4000,
                50,
            ),
            ("abcDEF", 20000, 30),
        ];
        for (shape, (alphabet, count, width)) in shapes.into_iter().enumerate() {
            let alphabet: Vec<char> = alphabet.chars().collect();
            let texts: Vec<String> = (0..count)
                .map(|_| (0..width).map(|_| alphabet[next(alphabet.len())]).collect())
                .collect();
            let docs = docs_of(texts.iter().cloned());
            let bytes = TrigramFile::build(&docs, "s").to_binary().unwrap();
            let whole = Trigrams::open(&bytes, None).unwrap();
            let file = crate::segment::put_value_bytes(&store, format!("tr1/{shape}.bfx"), &bytes)
                .await
                .unwrap();
            let live: RoaringBitmap = (0..count as u32).collect();
            let stats = Arc::new(bf_storage::BackendStats::default());
            let cold = stats
                .scope("test", crate::segment::trigram_index(&store, &file))
                .await
                .unwrap();
            let open_bytes: u64 = stats.snapshot().iter().map(|m| m.bytes).sum();
            let fences = cold
                .blocked
                .as_ref()
                .expect("a cold open of the blocked form");
            assert!(fences[0].n == whole.sides[0].ends.len());
            assert!(fences[1].n == whole.sides[1].ends.len());
            let big = file.size > 4 * (open_bytes.max(1));
            // Shape 2 has about 150,000 distinct trigrams: its headers are most of the file.
            assert!(
                shape == 0 || open_bytes < file.size,
                "shape {shape}: opening read the file"
            );
            if shape == 3 {
                assert!(
                    big,
                    "shape {shape}: opening read {open_bytes} of {}",
                    file.size
                );
            }
            let mut patterns = vec![];
            for _ in 0..12 {
                let t = &texts[next(count)];
                let from = next(width - 4);
                let part = &t[from..from + 3 + next(2)];
                let other = &texts[next(count)][..4];
                patterns.push(json!(["s", "Glob", format!("*{part}*")]));
                patterns.push(json!(["s", "IGlob", format!("*{}*", part.to_uppercase())]));
                patterns.push(json!(["s", "Regex", format!("({part}|{other})")]));
                patterns.push(json!(["s", "Regex", format!("^{other}")]));
                patterns.push(json!(["s", "NotGlob", format!("*{part}*")]));
            }
            patterns.push(json!(["s", "Glob", "*zzzz*"]));
            patterns.push(json!(["s", "Regex", "(qqq|zzz)"]));
            for p in patterns {
                let f = Filter::parse(p.clone()).unwrap();
                let a = whole.candidates(&store, &f, &live).await.unwrap();
                let b = stats
                    .scope("test", cold.candidates(&store, &f, &live))
                    .await
                    .unwrap();
                assert!(a == b, "shape {shape}: {p}");
            }
            if shape == 3 {
                // Twelve patterns' worth of bitmaps are far fewer bytes than the file.
                let all: u64 = stats.snapshot().iter().map(|m| m.bytes).sum();
                assert!(
                    all < file.size,
                    "shape {shape}: read {all} of {}",
                    file.size
                );
            }
        }
        // A legacy JSON block is read whole and still answers.
        let docs = docs_of(["alpha beta", "gamma alpha"].into_iter().map(String::from));
        let json_bytes = serde_json::to_vec(&TrigramFile::build_full(&docs, "s")).unwrap();
        let file = crate::segment::put_value_bytes(&store, "tr1/legacy.bfx".into(), &json_bytes)
            .await
            .unwrap();
        let cold = crate::segment::trigram_index(&store, &file).await.unwrap();
        let f = Filter::parse(json!(["s", "Glob", "*alpha*"])).unwrap();
        let live: RoaringBitmap = (0..2).collect();
        let rows = cold.candidates(&store, &f, &live).await.unwrap();
        assert_eq!(rows.iter().collect::<Vec<_>>(), [0, 1]);
    }
    /// Dropping impossible branches before the bitmaps are read changes no answer: every
    /// randomized pattern (alternation, classes, optional groups, IGlob, NotGlob, fuzzy) gives
    /// what a plan that reads every key's bitmap gives, and reads no more keys.
    #[tokio::test]
    async fn pruned_plan_answers_as_the_unpruned_plan_does() {
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let alphabet: Vec<char> = "abcdefgh -".chars().collect();
        let texts: Vec<String> = (0..2000)
            .map(|_| (0..24).map(|_| alphabet[next(alphabet.len())]).collect())
            .collect();
        let bytes = TrigramFile::build(&docs_of(texts.iter().cloned()), "s")
            .to_binary()
            .unwrap();
        let file = Trigrams::open(&bytes, None).unwrap();
        let live: RoaringBitmap = (0..2000u32).collect();
        let mut all = vec![];
        for (s, keys) in file.sides.iter().enumerate() {
            let side = if s == 1 {
                Side::Folded
            } else {
                Side::Sensitive
            };
            all.extend((0..keys.ends.len()).map(|i| (side, i)));
        }
        let got = file.resolve(&store, &all, &Loaded::new()).await.unwrap();
        let alien = ["zzz", "qqq", "xyz"];
        let mut pieces = vec![];
        for _ in 0..60 {
            let t = &texts[next(texts.len())];
            let from = next(18);
            pieces.push(t[from..from + 3 + next(3)].to_string());
        }
        let mut patterns = vec![];
        for i in 0..pieces.len() {
            let (a, b) = (&pieces[i], &pieces[(i * 7 + 3) % pieces.len()]);
            let z = alien[next(alien.len())];
            for p in [
                ("Glob", format!("*{a}*")),
                ("Glob", format!("*{a}*{z}*")),
                ("Glob", format!("*{z}*{a}*")),
                ("IGlob", format!("*{}*", a.to_uppercase())),
                ("IGlob", format!("*{}*{z}*", a.to_uppercase())),
                ("NotGlob", format!("*{a}*{z}*")),
                ("NotIGlob", format!("*{}*", a.to_uppercase())),
                ("Regex", format!("({a}|{b}|{z})")),
                ("Regex", format!("({a}{z}|{b})")),
                ("Regex", format!("({a}|{z}){b}")),
                ("Regex", format!("{a}[a-c]{b}")),
                ("Regex", format!("{a}(x{z})?{b}")),
                ("Regex", format!("{a}.*({z}|{b}).*{a}")),
                ("Regex", format!("({a}.*{z})|({b}.*{a})")),
                ("Regex", format!("(?i){a}[a-d]+{z}")),
                ("Regex", format!("^{z}|{a}$")),
                ("Regex", format!("({z}|{a})+{b}")),
            ] {
                patterns.push(json!(["s", p.0, p.1]));
            }
            for sensitive in [true, false] {
                patterns.push(json!(["s", "Fuzzy", a, {"max_edit_distance":[{"min_query_chars":6,"distance":1}],"case_sensitive":sensitive}]));
            }
        }
        let mut fewer = 0;
        for p in patterns {
            let Ok(f) = Filter::parse(p.clone()) else {
                continue;
            };
            let pruned = file.candidates(&store, &f, &live).await.unwrap();
            let none = Loaded::new();
            let mut full = Plan {
                asked: None,
                loaded: &none,
                file: &file,
                full: None,
                wanted: vec![],
                got: Some(got.clone()),
            };
            let unpruned = file.compute(&f, &live, &mut full).unwrap();
            assert!(pruned == unpruned, "{p}");
            let mut plan = Plan {
                asked: None,
                loaded: &none,
                file: &file,
                full: Some(Arc::new(live.clone())),
                wanted: vec![],
                got: None,
            };
            file.compute(&f, &live, &mut plan).unwrap();
            if plan.wanted.len() < all.len() {
                fewer += 1;
            }
        }
        assert!(fewer > 0);
    }
    /// A 3,000-row text index in a stored file big enough for the ranged read.
    async fn ranged_fixture() -> (bf_storage::Storage, Vec<String>, TrigramFile) {
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let mut seed = 0x9e3779b97f4a7c15u64;
        let alphabet: Vec<char> = "abcdefghijkl0123 -".chars().collect();
        let texts: Vec<String> = (0..3000)
            .map(|_| {
                (0..30)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        alphabet[(seed % alphabet.len() as u64) as usize]
                    })
                    .collect()
            })
            .collect();
        let file = TrigramFile::build(&docs_of(texts.iter().cloned()), "s");
        (store, texts, file)
    }
    /// Opens `bytes` as a stored file and answers `*gram*` the way a cold query does.
    async fn cold_answer(
        store: &bf_storage::Storage,
        name: &str,
        bytes: &[u8],
        gram: &str,
    ) -> Result<(u64, RoaringBitmap), ApiError> {
        let file = crate::segment::put_value_bytes(store, format!("tr1b/{name}.bfx"), bytes)
            .await
            .unwrap();
        let stats = Arc::new(bf_storage::BackendStats::default());
        let index = stats
            .scope("test", crate::segment::trigram_index(store, &file))
            .await?;
        let f = Filter::parse(json!(["s", "Glob", format!("*{gram}*")])).unwrap();
        let live: RoaringBitmap = (0..3000).collect();
        let rows = index.candidates(store, &f, &live).await?;
        let read: u64 = stats.snapshot().iter().map(|m| m.bytes).sum();
        Ok((read, rows))
    }
    /// Damage anywhere the ranged read uses is an error, never a short answer: a key byte that
    /// keeps the keys valid and ordered, a key end, a bitmap end, a bitmap's body, a bitmap's
    /// CRC, and the header's CRC.
    #[tokio::test]
    async fn ranged_read_refuses_damage_it_reads() {
        let (store, _, file) = ranged_fixture().await;
        let bytes = file.to_binary_v3().unwrap();
        let whole = Trigrams::open(&bytes, None).unwrap();
        let gram = "abc";
        let (read, good) = cold_answer(&store, "good", &bytes, gram).await.unwrap();
        assert!(read < bytes.len() as u64 / 2, "the fixture reads ranged");
        assert!(!good.is_empty());
        // Where each part of the folded side (the side `*abc*` reads) sits.
        let start = whole.sides[0]
            .spans
            .last()
            .map_or(MAGIC.len() as u64, |s| s.0 + u64::from(s.1)) as usize;
        let n = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()) as usize;
        let keys_len = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap()) as usize;
        let key_ends = start + 8;
        let bitmap_ends = key_ends + 4 * n;
        let key_blob = bitmap_ends + 8 * n;
        let header_crc = key_blob + keys_len;
        let i = whole.sides[1].find(gram).unwrap();
        let (body, body_len) = whole.sides[1].spans[i];
        // The key `abd`'s last byte, one up: still valid UTF-8, still ascending.
        let key_at = key_blob + whole.sides[1].ends[i] as usize - 1;
        let mut cases: Vec<(&str, usize, u8)> = vec![
            ("key byte", key_at, 0x01),
            ("key end", key_ends + 4 * (n / 2), 0x01),
            ("bitmap end", bitmap_ends + 8 * (n / 2), 0x01),
            (
                "bitmap body low bit",
                (body + u64::from(body_len)) as usize - 5,
                0x01,
            ),
            ("bitmap body first byte", body as usize, 0x01),
            (
                "bitmap crc",
                (body + u64::from(body_len)) as usize - 1,
                0x01,
            ),
            ("header crc", header_crc, 0x01),
            ("count", start, 0x01),
            ("magic", 7, 0x02),
        ];
        // A flip in the first side's header is read as well.
        cases.push((
            "first side key byte",
            8 + 8 + 12 * whole.sides[0].ends.len(),
            0x01,
        ));
        for (name, at, flip) in cases {
            let mut damaged = bytes.clone();
            damaged[at] ^= flip;
            let got = cold_answer(&store, name, &damaged, gram).await;
            assert!(got.is_err(), "{name}: a damaged byte gave an answer");
        }
    }
    /// The blocked form: damage anywhere a cold query reads (the fence, the key block of the
    /// trigram, and its bitmap) is an error, and a flip in any byte of a small file is refused.
    #[tokio::test]
    async fn blocked_form_refuses_damage_it_reads() {
        let (store, _, file) = ranged_fixture().await;
        let bytes = file.to_binary().unwrap();
        let whole = Trigrams::open(&bytes, None).unwrap();
        let gram = "abc";
        let (read, good) = cold_answer(&store, "b-good", &bytes, gram).await.unwrap();
        assert!(
            read < bytes.len() as u64 / 4,
            "reads {read} of {}",
            bytes.len()
        );
        assert!(!good.is_empty());
        let section = fence_section_len(&bytes).unwrap();
        let fences = scan_fences(&bytes[..section], bytes.len() as u64).unwrap();
        let (j, i) = (
            fences[1].block_for(gram).unwrap(),
            whole.sides[1].find(gram).unwrap(),
        );
        let block = fences[1].offs[j] as usize;
        let block_len = fences[1].lens[j] as usize;
        let (body, body_len) = whole.sides[1].spans[i];
        let cases: Vec<(&str, usize, u8)> = vec![
            ("fence byte", 14, 0x01),
            ("fence length low", 8, 0x01),
            ("fence length high", 11, 0x01),
            ("fence crc", section - 1, 0x01),
            ("magic", 7, 0x02),
            ("block count", block, 0x01),
            ("block key byte", block + block_len - 6, 0x01),
            ("block crc", block + block_len - 1, 0x01),
            (
                "bitmap body",
                (body + u64::from(body_len)) as usize - 5,
                0x01,
            ),
            (
                "bitmap crc",
                (body + u64::from(body_len)) as usize - 1,
                0x01,
            ),
        ];
        for (name, at, flip) in cases {
            let mut damaged = bytes.clone();
            damaged[at] ^= flip;
            let got = cold_answer(&store, &format!("b-{name}"), &damaged, gram).await;
            assert!(got.is_err(), "{name}: a damaged byte gave an answer");
        }
        // Every byte of a small file, flipped, is refused whole.
        let small = TrigramFile::build(
            &docs_of(["alpha beta", "gamma alpha"].map(String::from).into_iter()),
            "s",
        )
        .to_binary()
        .unwrap();
        for at in 0..small.len() {
            for flip in [0x01u8, 0x80] {
                let mut damaged = small.clone();
                damaged[at] ^= flip;
                let refused = match Trigrams::open(&damaged, None) {
                    Err(_) => true,
                    Ok(t) => t.entries().is_err(),
                };
                assert!(refused, "byte {at} flipped by {flip:#x} was accepted");
            }
        }
    }
    /// Files of the older forms (`BFTG0001` and `BFTG0002`) are read whole, so the block's CRC
    /// checks them, and answer as the checked form does.
    #[tokio::test]
    async fn older_forms_read_whole_and_answer_the_same() {
        let (store, texts, file) = ranged_fixture().await;
        let docs = docs_of(texts.iter().cloned());
        let v1 = TrigramFile::build_full(&docs, "s").to_binary_v1().unwrap();
        let v2 = file.to_binary_v2().unwrap();
        let v3 = file.to_binary_v3().unwrap();
        let v4 = file.to_binary().unwrap();
        for (k, gram) in ["abc", "0 -", "zzz", "l0l"].into_iter().enumerate() {
            let (r4, a4) = cold_answer(&store, &format!("v4-{k}"), &v4, gram)
                .await
                .unwrap();
            assert!(
                r4 < v4.len() as u64 / 2,
                "{gram}: blocked form reads ranged"
            );
            let (r3, a3) = cold_answer(&store, &format!("v3-{k}"), &v3, gram)
                .await
                .unwrap();
            let (r2, a2) = cold_answer(&store, &format!("v2-{k}"), &v2, gram)
                .await
                .unwrap();
            let (r1, a1) = cold_answer(&store, &format!("v1-{k}"), &v1, gram)
                .await
                .unwrap();
            assert!(
                a1 == a3 && a2 == a3 && a4 == a3,
                "{gram}: forms answer differently"
            );
            assert!(
                r3 < v3.len() as u64 / 2,
                "{gram}: checked form reads ranged"
            );
            assert!(
                r2 >= v2.len() as u64 && r1 >= v1.len() as u64,
                "{gram}: whole"
            );
        }
        // The old form's damage is caught by the block CRC: flip a byte after it is stored.
        let stored = crate::segment::put_value_bytes(&store, "tr1b/old.bfx".into(), &v2)
            .await
            .unwrap();
        let mut raw = store.get(&stored.key).await.unwrap().to_vec();
        raw[v2.len() / 2] ^= 1;
        store.put(&stored.key, raw).await.unwrap();
        let index = crate::segment::trigram_index(&store, &stored).await;
        assert!(index.is_err(), "a damaged old file opened");
    }
    /// A manifest with no `metadata_len` gets the 64 KiB guess, and two cold opens of one file
    /// at once both succeed and agree.
    #[tokio::test]
    async fn ranged_open_without_metadata_len_and_concurrently() {
        let (store, _, file) = ranged_fixture().await;
        let bytes = file.to_binary().unwrap();
        let stored = crate::segment::put_value_bytes(&store, "tr1b/meta.bfx".into(), &bytes)
            .await
            .unwrap();
        let mut guessed = stored.clone();
        guessed.metadata_len = 0;
        let f = Filter::parse(json!(["s", "Glob", "*abc*"])).unwrap();
        let live: RoaringBitmap = (0..3000).collect();
        let (a, b, c) = tokio::join!(
            crate::segment::trigram_index(&store, &guessed),
            crate::segment::trigram_index(&store, &stored),
            crate::segment::trigram_index(&store, &stored),
        );
        let mut answers = vec![];
        for index in [a, b, c] {
            let index = index.unwrap();
            assert!(index.checked);
            answers.push(index.candidates(&store, &f, &live).await.unwrap());
        }
        let whole = Trigrams::open(&bytes, None).unwrap();
        let want = whole.candidates(&store, &f, &live).await.unwrap();
        assert!(answers.iter().all(|a| *a == want));
    }
    /// A damaged binary file is refused at open (its framing) or at the first read of the
    /// bitmap that is damaged, and never panics: every prefix, then single and multi-byte
    /// mutations, then a table that disagrees with its blobs.
    #[test]
    fn damaged_binary_files_are_refused_without_panicking() {
        let docs = docs_of(
            ["say \"hi\" a\\b", "Ünï 🐡 straße", "abcabc abcd", "xyzzy"]
                .into_iter()
                .map(String::from),
        );
        let file = TrigramFile::build_full(&docs, "s");
        let bytes = file.to_binary_v1().unwrap();
        let read = |m: &[u8]| Trigrams::open(m, None).and_then(|t| t.entries());
        assert!(read(&bytes).unwrap() == maps(&file));
        for len in 0..bytes.len() {
            assert!(read(&bytes[..len]).is_err(), "prefix {len}");
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(read(&extra).is_err());
        let mut seed = 0x2545f4914f6cdd1du64;
        for i in 0..bytes.len() {
            for flip in [0x01u8, 0x80, 0xff] {
                let mut m = bytes.clone();
                m[i] ^= flip;
                let _ = read(&m);
            }
            let mut m = bytes.clone();
            m.remove(i);
            assert!(read(&m).is_err(), "removed byte {i}");
        }
        for _ in 0..5_000 {
            let mut m = bytes.clone();
            for _ in 0..1 + seed % 3 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let at = (seed >> 8) as usize % m.len();
                m[at] = seed as u8;
            }
            let _ = read(&m);
        }
    }
    /// The checked form refuses every single-byte change: its header CRCs and bitmap CRCs
    /// cover every byte.
    #[test]
    fn checked_form_refuses_every_byte_flip() {
        let docs = docs_of(
            ["say \"hi\" a\\b", "Ünï 🐡 straße", "abcabc abcd", "xyzzy"]
                .into_iter()
                .map(String::from),
        );
        let file = TrigramFile::build(&docs, "s");
        let bytes = file.to_binary().unwrap();
        let read = |m: &[u8]| Trigrams::open(m, None).and_then(|t| t.entries());
        assert!(read(&bytes).is_ok());
        for i in 0..bytes.len() {
            for flip in [0x01u8, 0x80, 0xff] {
                let mut m = bytes.clone();
                m[i] ^= flip;
                assert!(read(&m).is_err(), "byte {i} ^ {flip:#x} was accepted");
            }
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
            &serde_json::to_vec(&TrigramFile::build_full(&docs, "s")).unwrap(),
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
            &serde_json::to_vec(&TrigramFile::build_full(&docs, "s")).unwrap(),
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
        let cases = [("ordinary", ordinary), ("scattered", scattered)];
        for (name, binary, docs) in cases
            .into_iter()
            .flat_map(|(n, d)| [(n, false, d.clone()), (n, true, d)])
        {
            let file = TrigramFile::build_full(&docs, "s");
            let bytes = if binary {
                file.to_binary_v1().unwrap()
            } else {
                serde_json::to_vec(&file).unwrap()
            };
            drop((docs, file));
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
                drop(
                    rt.block_on(index.resolve(&store, &all, &Loaded::new()))
                        .unwrap(),
                );
                let held = net() - before;
                // The allocator rounds the copy of the JSON a large block up (to a quarter step
                // of a power of two), which no query-time index has: count what it really took.
                let estimate = index.resident_bytes() - bytes.len() as u64 + copy_held;
                ratios.push(estimate as f64 / held as f64);
            }
            ratios.sort_by(f64::total_cmp);
            let ratio = ratios[ratios.len() / 2];
            eprintln!("{name} (binary: {binary}): estimate / measured = {ratios:.2?}");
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
            &serde_json::to_vec(&TrigramFile::build_full(&docs, "s")).unwrap(),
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
    /// Long case-insensitive patterns look up the folded map, not case variants: every
    /// randomized IGlob and `(?i)` regex of 1 to 40 characters (ASCII and not, with the cased
    /// forms that fold together: Kelvin sign, long s, the sigmas, `ß`, `İ`) keeps every row a
    /// full scan matches, and a long one narrows to few rows.
    #[tokio::test]
    async fn case_insensitive_patterns_keep_every_match_and_narrow() {
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for alphabet in [
            "abcdefgh ABCDEFGH-",
            "abKkSsσςΣßẞİiıéÉ \u{212a}\u{17f}ǅǆ",
            "ab",
        ] {
            let alphabet: Vec<char> = alphabet.chars().collect();
            let texts: Vec<String> = (0..300)
                .map(|_| {
                    (0..20 + next(30))
                        .map(|_| alphabet[next(alphabet.len())])
                        .collect()
                })
                .collect();
            let docs = docs_of(texts.iter().cloned());
            let bytes = TrigramFile::build(&docs, "s").to_binary().unwrap();
            let file = Trigrams::open(&bytes, None).unwrap();
            let live: RoaringBitmap = (0..texts.len() as u32).collect();
            let schema = Schema::new();
            let (mut long, mut narrowed) = (0, 0);
            for _ in 0..120 {
                let t: Vec<char> = texts[next(texts.len())].chars().collect();
                let len = (1 + next(40)).min(t.len());
                let from = next(t.len() - len + 1);
                let part: String = t[from..from + len]
                    .iter()
                    .map(|&c| match next(4) {
                        0 => c.to_uppercase().next().unwrap_or(c),
                        1 => c.to_lowercase().next().unwrap_or(c),
                        _ => c,
                    })
                    .collect();
                let cut = next(len + 1);
                let (a, b) =
                    part.split_at(part.char_indices().nth(cut).map_or(part.len(), |(i, _)| i));
                let patterns = [
                    json!(["s", "IGlob", format!("*{part}*")]),
                    json!(["s", "IGlob", format!("{a}*{b}")]),
                    json!(["s", "Regex", format!("(?i){part}")]),
                    json!(["s", "Regex", format!("(?i)({a}|{b}x)")]),
                    json!(["s", "Regex", format!("(?i){a}.{{0,3}}{b}")]),
                    json!(["s", "Regex", format!("(?i)[a-c]{part}")]),
                    json!(["s", "Regex", format!("(?i:{a})+{b}")]),
                    json!(["s", "Regex", format!("{a}(?i){b}")]),
                ];
                for p in patterns {
                    let Ok(f) = Filter::parse(p.clone()) else {
                        continue;
                    };
                    let got = file.candidates(&store, &f, &live).await.unwrap();
                    for (row, doc) in docs.values().enumerate() {
                        if crate::filter::matches(&f, Some(doc), None, &schema).unwrap() {
                            assert!(got.contains(row as u32), "lost row {row} for {p}");
                        }
                    }
                    if p[1] == "IGlob" && len >= 16 && alphabet.len() > 3 {
                        long += 1;
                        if got.len() * 4 < live.len() {
                            narrowed += 1;
                        }
                    }
                }
            }
            assert!(
                long == 0 || narrowed * 2 > long,
                "long IGlobs narrowed {narrowed} of {long}"
            );
        }
    }
    /// Stores `bytes` and answers `f` the way a cold query does: the rows, the bytes read
    /// (opening included), and the requests.
    async fn cold_rows(
        store: &bf_storage::Storage,
        name: &str,
        bytes: &[u8],
        f: &Filter,
        live: u32,
    ) -> Result<(RoaringBitmap, u64, u64), ApiError> {
        let file = crate::segment::put_value_bytes(store, format!("tr3/{name}.bfx"), bytes)
            .await
            .unwrap();
        let stats = Arc::new(bf_storage::BackendStats::default());
        let index = stats
            .scope("test", crate::segment::trigram_index(store, &file))
            .await?;
        let live: RoaringBitmap = (0..live).collect();
        let rows = index.candidates(store, f, &live).await?;
        let snap = stats.snapshot();
        Ok((
            rows,
            snap.iter().map(|m| m.bytes).sum(),
            snap.iter().map(|m| m.requests).sum(),
        ))
    }
    /// A fuzzy query on a cold blocked index (its trigrams fall in several blocks, in both
    /// case modes) gives the whole-file reader's candidates.
    #[tokio::test]
    async fn fuzzy_on_a_cold_blocked_index_matches_the_whole_reader() {
        let (store, texts, file) = ranged_fixture().await;
        let bytes = file.to_binary().unwrap();
        let whole = Trigrams::open(&bytes, None).unwrap();
        let live: RoaringBitmap = (0..3000).collect();
        let mut checked = 0;
        for (n, text) in texts.iter().step_by(250).enumerate() {
            let query: String = text.chars().take(12).collect();
            for sensitive in [false, true] {
                for distance in [0, 1, 2] {
                    let f = Filter::parse(json!(["s", "Fuzzy", query, {
                        "max_edit_distance": [{"min_query_chars": 3 * (distance + 1), "distance": distance}],
                        "case_sensitive": sensitive
                    }]))
                    .unwrap();
                    let want = whole.candidates(&store, &f, &live).await.unwrap();
                    let (got, read, _) = cold_rows(
                        &store,
                        &format!("fz{n}-{sensitive}-{distance}"),
                        &bytes,
                        &f,
                        3000,
                    )
                    .await
                    .unwrap();
                    assert!(got == want, "fuzzy {query} d{distance} case {sensitive}");
                    assert!(read < bytes.len() as u64, "fuzzy read the whole file");
                    checked += 1;
                }
            }
        }
        assert!(checked > 30);
    }
    /// Trigrams at the edges of key blocks, in both maps: equal to a block's first key, equal
    /// to its last, just past it (between two blocks), before the first key, and past the last.
    #[tokio::test]
    async fn trigrams_at_block_boundaries_are_found_cold() {
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let mut seed = 0x1357_9bdf_2468_ace1u64;
        let alphabet: Vec<char> = "abcdefghijklABCDEFGHIJKL0123 -".chars().collect();
        let texts: Vec<String> = (0..3000)
            .map(|_| {
                (0..30)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        alphabet[(seed % alphabet.len() as u64) as usize]
                    })
                    .collect()
            })
            .collect();
        let bytes = TrigramFile::build(&docs_of(texts.iter().cloned()), "s")
            .to_binary()
            .unwrap();
        let whole = Trigrams::open(&bytes, None).unwrap();
        let section = fence_section_len(&bytes).unwrap();
        let fences = scan_fences(&bytes[..section], bytes.len() as u64).unwrap();
        let live: RoaringBitmap = (0..3000).collect();
        let mut grams = std::collections::BTreeSet::new();
        for side in 0..2 {
            assert!(fences[side].n > 3 * BLOCK_ENTRIES, "several blocks");
            let keys = &whole.sides[side];
            for j in 0..fences[side].first_keys.len() {
                let first = j * BLOCK_ENTRIES;
                let last = ((j + 1) * BLOCK_ENTRIES).min(keys.ends.len()) - 1;
                for i in [first.saturating_sub(1), first, (first + 1).min(last), last] {
                    grams.insert(keys.key(i).to_owned());
                }
                // Between this block's last key and the next block's first: the last key with
                // its final character raised (it may be a key, or sort between).
                let mut up: Vec<char> = keys.key(last).chars().collect();
                *up.last_mut().unwrap() = '~';
                grams.insert(up.into_iter().collect());
            }
        }
        grams.insert("   ".into());
        grams.insert("\u{1}\u{1}\u{1}".into());
        grams.insert("zzz".into());
        grams.insert("~~~".into());
        let mut n = 0;
        for gram in &grams {
            if gram.chars().any(|c| "*?[]{}\\".contains(c)) {
                continue;
            }
            for op in ["Glob", "IGlob"] {
                let f = Filter::parse(json!(["s", op, format!("*{gram}*")])).unwrap();
                let want = whole.candidates(&store, &f, &live).await.unwrap();
                let (got, _, _) = cold_rows(&store, &format!("edge{n}"), &bytes, &f, 3000)
                    .await
                    .unwrap();
                assert!(got == want, "{op} {gram:?}");
                n += 1;
            }
        }
        assert!(n > 100);
    }
    /// A fence longer than the first 64 KiB read (about 670,000 keys) is read in a second
    /// request, exactly, and answers as the whole-file reader does. The index is synthetic:
    /// many distinct trigrams, each in one row of ten.
    #[tokio::test]
    async fn a_fence_longer_than_the_first_read_costs_one_more_read() {
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let mut file = TrigramFile::default();
        let chars: Vec<char> = (0x21u8..0x7f).map(char::from).collect();
        let key = |n: usize| -> String {
            let k = chars.len();
            [chars[n / (k * k) % k], chars[n / k % k], chars[n % k]]
                .iter()
                .collect()
        };
        for n in 0..700_000usize {
            file.folded
                .insert(key(n), RoaringBitmap::from_iter([(n % 10) as u32]));
        }
        for n in 0..300 {
            file.sensitive
                .insert(key(n * 1000), RoaringBitmap::from_iter([(n % 10) as u32]));
        }
        let bytes = file.to_binary().unwrap();
        let section = fence_section_len(&bytes).unwrap();
        assert!(
            section as u64 > HEAD_GUESS,
            "the fence is {section} bytes: make more keys"
        );
        let whole = Trigrams::open(&bytes, None).unwrap();
        let live: RoaringBitmap = (0..10).collect();
        for (n, gram) in [key(0), key(1), key(256 * 100), key(699_999), key(123_456)]
            .into_iter()
            .enumerate()
        {
            if gram.chars().any(|c| "*?[]{}\\".contains(c)) {
                continue;
            }
            let f = Filter::parse(json!(["s", "IGlob", format!("*{gram}*")])).unwrap();
            let want = whole.candidates(&store, &f, &live).await.unwrap();
            let (got, read, requests) = cold_rows(&store, &format!("fence{n}"), &bytes, &f, 10)
                .await
                .unwrap();
            assert!(got == want, "{gram:?}");
            assert!(read < bytes.len() as u64 / 10, "read {read}");
            assert!(requests >= 3, "{requests} requests");
        }
        // One byte of the longer section flipped is refused.
        let mut damaged = bytes.clone();
        damaged[section - 20] ^= 1;
        let f = Filter::parse(json!(["s", "IGlob", "*abc*"])).unwrap();
        assert!(
            cold_rows(&store, "fence-bad", &damaged, &f, 10)
                .await
                .is_err()
        );
    }
}
