//! Format 9: the persisted subword index. Terms with punctuation inside (`a-b`, `3.5`) are also found by
//! their subwords in boolean token filters, which the dictionary's sort order cannot answer. Formats 7 and 8
//! build that index by scanning the whole dictionary on the first filter query; format 9 writes it beside the
//! dictionary, so a query reads only the chunks that hold its tokens.
//!
//! The index is `(subword, term handle)` pairs, sorted and unique, cut into chunks at subword boundaries (a
//! subword's handles never span two chunks). A chunk is a run of groups:
//! `shared prefix bytes | suffix length | suffix | handle count | first term offset | offset deltas | dfs`.
//! Each chunk's first subword (its fence), offset, length, and CRC sit in the segment's chunk index, after the
//! dictionary's, so a reader finds a token's chunk without reading anything.
use super::compact::{put_varint, put_varint64, varint, varint64};
use super::*;

/// A chunk is closed at the first subword boundary after it holds this many bytes.
pub(super) const CHUNK_BYTES: usize = 16 << 10;

/// The pairs a stored term contributes: one for each punctuation-delimited subword, unless the term is a
/// plain word (found by the dictionary directly). `Ok(false)` if the term is not UTF-8.
pub(super) fn compound_pairs(term: &[u8], handle: u64, out: &mut Vec<(Box<str>, u64)>) -> bool {
    // Plain ASCII words are the vast majority and have no other subword.
    if term.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_') {
        return true;
    }
    let Ok(term) = std::str::from_utf8(term) else {
        return false;
    };
    let words: Vec<&str> = crate::analysis::subwords(term).collect();
    // A term that is one subword equal to itself is found by the dictionary directly.
    if words.len() == 1 && words[0] == term {
        return true;
    }
    out.extend(words.into_iter().map(|w| (Box::<str>::from(w), handle)));
    true
}

/// Sort and deduplicate pairs into their canonical order.
pub(super) fn normalize(pairs: &mut Vec<(Box<str>, u64)>) {
    pairs.sort_unstable();
    pairs.dedup();
    pairs.shrink_to_fit();
}

/// Cut sorted, unique pairs into chunks: `(fence, bytes)`.
pub(super) fn encode(pairs: &[(Box<str>, u64)]) -> io::Result<Vec<(String, Vec<u8>)>> {
    let mut chunks = Vec::new();
    let mut blob: Vec<u8> = Vec::new();
    let mut fence = String::new();
    let mut previous: &str = "";
    let mut at = 0;
    while at < pairs.len() {
        let word = &*pairs[at].0;
        let end = at + pairs[at..].partition_point(|(w, _)| &**w == word);
        if blob.len() >= CHUNK_BYTES {
            chunks.push((std::mem::take(&mut fence), std::mem::take(&mut blob)));
            previous = "";
        }
        if blob.is_empty() {
            fence = word.to_owned();
        }
        let shared = common_prefix(previous, word);
        put_varint(&mut blob, shared as u32);
        put_varint(&mut blob, (word.len() - shared) as u32);
        blob.extend_from_slice(&word.as_bytes()[shared..]);
        put_varint(&mut blob, (end - at) as u32);
        let mut last = 0;
        for (i, (_, handle)) in pairs[at..end].iter().enumerate() {
            let offset = handle >> DF_BITS;
            put_varint64(&mut blob, if i == 0 { offset } else { offset - last });
            last = offset;
        }
        for (_, handle) in &pairs[at..end] {
            put_varint(&mut blob, (handle & DF_MASK) as u32);
        }
        previous = word;
        at = end;
    }
    if !blob.is_empty() {
        chunks.push((fence, blob));
    }
    Ok(chunks)
}

fn common_prefix(a: &str, b: &str) -> usize {
    let n = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    // Back up to a character boundary so a suffix stays valid UTF-8.
    (0..=n).rev().find(|&i| b.is_char_boundary(i)).unwrap_or(0)
}

/// One decoded chunk: each distinct subword once, with the handles sharing it. A pair costs
/// 8 bytes here, not a copied word plus a handle.
#[derive(Debug, Default)]
pub(super) struct Chunk {
    /// `(subword, start)` ascending; a group's handles are `handles[start..next start]`.
    groups: Vec<(Box<str>, u32)>,
    handles: Vec<u64>,
}

impl Chunk {
    /// Handles of terms having a subword equal to `text`, or starting with it.
    pub(super) fn lookup<'a>(
        &'a self,
        text: &'a str,
        prefix: bool,
    ) -> impl Iterator<Item = u64> + 'a {
        let first = self.groups.partition_point(|(w, _)| &**w < text);
        let matching = self.groups[first..].iter().take_while(move |(w, _)| {
            if prefix {
                w.starts_with(text)
            } else {
                &**w == text
            }
        });
        let count = matching.count();
        let (start, end) = if count == 0 {
            (0, 0)
        } else {
            let end = match self.groups.get(first + count) {
                Some(g) => g.1 as usize,
                None => self.handles.len(),
            };
            (self.groups[first].1 as usize, end)
        };
        self.handles[start..end].iter().copied()
    }

    /// Bytes this chunk holds resident, with allocator overhead.
    pub(super) fn bytes(&self) -> usize {
        self.groups
            .iter()
            .map(|(w, _)| w.len() + std::mem::size_of::<(Box<str>, u32)>() + 16)
            .sum::<usize>()
            + self.handles.len() * 8
            + 64
    }
}

/// Decode one chunk, which `fence` must begin.
pub(super) fn decode(blob: &[u8], fence: &[u8]) -> io::Result<Chunk> {
    let mut c = Cursor::new(blob);
    let mut out = Chunk::default();
    let mut word = String::new();
    while c.at < blob.len() {
        let shared = varint(&mut c)? as usize;
        let suffix = varint(&mut c)? as usize;
        if shared > word.len() || !word.is_char_boundary(shared) {
            return Err(invalid("invalid subword prefix"));
        }
        word.truncate(shared);
        word.push_str(
            std::str::from_utf8(c.take(suffix)?).map_err(|_| invalid("subword is not UTF-8"))?,
        );
        let count = varint(&mut c)? as usize;
        if word.is_empty() || count == 0 || count > blob.len() {
            return Err(invalid("invalid subword group"));
        }
        if out.groups.is_empty() && word.as_bytes() != fence {
            return Err(invalid("subword chunk does not begin at its fence"));
        }
        let start = out.handles.len();
        let mut offsets = Vec::with_capacity(count);
        let mut offset = 0u64;
        for i in 0..count {
            let delta = varint64(&mut c)?;
            if i > 0 && delta == 0 {
                return Err(invalid("duplicate subword handle"));
            }
            offset = offset
                .checked_add(delta)
                .filter(|o| o >> (64 - DF_BITS) == 0)
                .ok_or_else(|| invalid("subword handle overflow"))?;
            offsets.push(offset);
        }
        for offset in offsets {
            let df = u64::from(varint(&mut c)?);
            if df == 0 || df > DF_MASK {
                return Err(invalid("invalid subword document frequency"));
            }
            out.handles.push((offset << DF_BITS) | df);
        }
        out.groups.push((word.as_str().into(), start as u32));
    }
    Ok(out)
}

/// Turn format-8 bytes into format 9 by writing the subword index between the dictionary
/// bundles and the lengths. (Format 9 is format 8's records and bundles, so a format-7 segment, whose
/// records are laid out differently, cannot take one: it is read as written.) Nothing before the lengths moves, so every term handle stays valid, and the
/// postings and dictionary are copied as they are. A format-9 segment is returned unchanged.
pub(super) fn add(bytes: Vec<u8>) -> io::Result<Vec<u8>> {
    let footer = checked_slice(&bytes, bytes.len().saturating_sub(FOOTER)..bytes.len())?;
    let version = u32::from_le_bytes(
        footer
            .get(8..12)
            .ok_or_else(|| invalid("text segment has no footer"))?
            .try_into()
            .unwrap(),
    );
    if version == VERSION_SUBWORD {
        return Ok(bytes);
    }
    if version != VERSION_SLIM {
        return Err(invalid("a subword index needs a format 8 segment"));
    }
    let header = text_header(&bytes)?.ok_or_else(|| invalid("text header missing"))?;
    let lengths = u64::from_le_bytes(footer[32..40].try_into().unwrap()) as usize;
    let dictionary = u64::from_le_bytes(footer[48..56].try_into().unwrap()) as usize;
    // Each dictionary chunk streams on its own; `normalize` puts the pairs in their one order.
    use rayon::prelude::*;
    let per_chunk: Vec<Vec<(Box<str>, u64)>> = header
        .chunks
        .par_iter()
        .map(
            |(_, offset, len, crc)| -> io::Result<Vec<(Box<str>, u64)>> {
                let mut pairs = Vec::new();
                let blob =
                    checked_slice(&bytes, *offset as usize..*offset as usize + *len as usize)?;
                verify(blob, *crc)?;
                let map = SegmentReader::decode_bundle(&Bytes::copy_from_slice(blob), true)?;
                let mut stream = map.stream();
                while let Some((term, handle)) = fst::Streamer::next(&mut stream) {
                    if !compound_pairs(term, handle, &mut pairs) {
                        return Err(invalid("dictionary term is not UTF-8"));
                    }
                }
                Ok(pairs)
            },
        )
        .collect::<io::Result<_>>()?;
    let mut pairs: Vec<(Box<str>, u64)> = per_chunk.into_iter().flatten().collect();
    normalize(&mut pairs);
    let chunks = encode(&pairs)?;
    let mut out =
        Vec::with_capacity(bytes.len() + chunks.iter().map(|(_, b)| b.len() + 64).sum::<usize>());
    out.extend_from_slice(&bytes[..lengths]);
    let mut index = bytes[dictionary..bytes.len() - FOOTER].to_vec();
    put32(&mut index, chunks.len() as u32);
    for (fence, blob) in &chunks {
        put32(&mut index, fence.len() as u32);
        index.extend_from_slice(fence.as_bytes());
        put64(&mut index, out.len() as u64);
        put32(&mut index, blob.len() as u32);
        put32(&mut index, crc32fast::hash(blob));
        out.extend_from_slice(blob);
    }
    let lengths_offset = out.len() as u64;
    out.extend_from_slice(&bytes[lengths..dictionary]);
    let dictionary_offset = out.len() as u64;
    let index_crc = crc32fast::hash(&index);
    out.extend(index);
    let mut footer = footer.to_vec();
    footer[8..12].copy_from_slice(&VERSION_SUBWORD.to_le_bytes());
    footer[32..40].copy_from_slice(&lengths_offset.to_le_bytes());
    footer[48..56].copy_from_slice(&dictionary_offset.to_le_bytes());
    // The slot older formats left zero counts the dictionary's chunks, where the subword chunks begin.
    footer[60..64].copy_from_slice(&(header.chunks.len() as u32).to_le_bytes());
    footer[64..68].copy_from_slice(&index_crc.to_le_bytes());
    let crc = crc32fast::hash(&footer[..68]);
    footer[68..].copy_from_slice(&crc.to_le_bytes());
    out.extend(footer);
    Ok(out)
}
