//! WAL encoding 3: the f16 vectors of a large entry as one raw little-endian block.
//!
//! Encoding 2 turns each vector into f16 base64 inside the JSON and zstd-compresses the whole
//! text, which spends most of its time on bytes that barely shrink (f16 mantissas are noise).
//! Encoding 3 keeps the entry's JSON with an empty string where each packed vector was, and
//! stores the vectors beside it as raw f16 bytes with no base64 and no compression unless a
//! sample of them compresses well. Frame, after the version byte (all integers little endian):
//!
//! ```text
//! u32 json_zstd_len | zstd(JSON, placeholders "")
//! u32 vector_count  | vector_count * u32 values_in_vector
//! u8 codec (0 raw, 1 zstd) | raw block to the end, or u32 zstd_len | zstd(block)
//! ```
//!
//! Vectors appear in document order, then in each document's key order, for the attributes the
//! batch schema types as f16; this is the order the placeholders appear in the JSON.
use crate::packed::{Packed, f16_attributes};
use crate::{Error, WalEntry};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use half::slice::HalfFloatSliceExt;
use serde_json::value::RawValue;
use std::borrow::Cow;

/// Entries whose f16 vector strings total less than this keep encodings 1 and 2: they are small
/// enough that the encode cost does not matter.
pub(crate) const RAW_MIN_CANDIDATE_BYTES: usize = 1 << 20;
/// A vector block is zstd-compressed only when a sample of it shrinks below this fraction.
const COMPRESS_BELOW: f64 = 0.85;
const SAMPLE_BYTES: usize = 256 << 10;
const MAX_BLOCK_BYTES: usize = 1 << 30;
const CHUNK: usize = 512;

/// An entry split into its JSON (vectors replaced by `""`) and its packed vectors.
pub(crate) struct RawParts {
    pub json: Vec<u8>,
    pub block: Vec<u8>,
    pub lens: Vec<u32>,
}

/// Append the f16 form of little-endian f32 `src`, which must be exactly representable.
fn append_f16_exact(src: &[u8], dst: &mut Vec<u8>) -> bool {
    if src.is_empty() || src.len() % 4 != 0 {
        return false;
    }
    let mut f = [0f32; CHUNK];
    let mut h = [half::f16::ZERO; CHUNK];
    let mut back = [0f32; CHUNK];
    for chunk in src.chunks(CHUNK * 4) {
        let m = chunk.len() / 4;
        for (o, c) in f[..m].iter_mut().zip(chunk.as_chunks::<4>().0) {
            *o = f32::from_le_bytes(*c);
        }
        h[..m].convert_from_f32_slice(&f[..m]);
        h[..m].convert_to_f32_slice(&mut back[..m]);
        if f[..m]
            .iter()
            .zip(&back[..m])
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return false;
        }
        let at = dst.len();
        dst.resize(at + m * 2, 0);
        for (o, x) in dst[at..].as_chunks_mut::<2>().0.iter_mut().zip(&h[..m]) {
            *o = x.to_le_bytes();
        }
    }
    true
}

/// The base64 of the f32 values of little-endian f16 `src` (the internal vector string).
fn f16_to_f32_base64(src: &[u8], scratch: &mut Vec<u8>) -> String {
    scratch.clear();
    scratch.reserve(src.len() * 2);
    let mut h = [half::f16::ZERO; CHUNK];
    let mut f = [0f32; CHUNK];
    for chunk in src.chunks(CHUNK * 2) {
        let m = chunk.len() / 2;
        for (o, c) in h[..m].iter_mut().zip(chunk.as_chunks::<2>().0) {
            *o = half::f16::from_le_bytes(*c);
        }
        h[..m].convert_to_f32_slice(&mut f[..m]);
        for x in &f[..m] {
            scratch.extend_from_slice(&x.to_le_bytes());
        }
    }
    STANDARD.encode(&scratch)
}

/// Split `entry`: `None` when it has no f16 vectors or any one is not exactly an f16.
pub(crate) fn split_entry(entry: &WalEntry) -> Option<RawParts> {
    let empty = RawValue::from_string("\"\"".into()).ok()?;
    let mut attrs = Vec::with_capacity(entry.batches.len());
    let mut counts = Vec::with_capacity(entry.batches.len());
    let mut block = Vec::new();
    let mut lens: Vec<u32> = Vec::new();
    let mut decoded = Vec::new();
    for batch in &entry.batches {
        let names = f16_attributes(&batch.schema);
        let before = lens.len();
        for doc in &batch.upserts {
            for (key, value) in doc {
                if !names.contains(&key.as_str()) {
                    continue;
                }
                match value {
                    serde_json::Value::Null => {}
                    serde_json::Value::String(s) => {
                        decoded.clear();
                        STANDARD.decode_vec(s, &mut decoded).ok()?;
                        let at = block.len();
                        if !append_f16_exact(&decoded, &mut block) {
                            return None;
                        }
                        lens.push(u32::try_from((block.len() - at) / 2).ok()?);
                    }
                    _ => return None,
                }
            }
        }
        counts.push(lens.len() - before);
        attrs.push(names);
    }
    if lens.is_empty() || block.len() > MAX_BLOCK_BYTES {
        return None;
    }
    let strings = counts
        .iter()
        .map(|n| (0..*n).map(|_| Cow::Borrowed(&*empty)).collect())
        .collect();
    let json = serde_json::to_vec(&Packed::new(entry, attrs, strings)).ok()?;
    Some(RawParts { json, block, lens })
}

/// Build the stored payload (version byte included) from `parts`.
pub(crate) fn frame(parts: &RawParts, version: u8) -> Result<Vec<u8>, Error> {
    let json = zstd::bulk::compress(&parts.json, 3)?;
    let sample = &parts.block[..parts.block.len().min(SAMPLE_BYTES)];
    let compressible = !sample.is_empty()
        && (zstd::bulk::compress(sample, 1)?.len() as f64) < COMPRESS_BELOW * sample.len() as f64;
    let block = if compressible {
        Some(zstd::bulk::compress(&parts.block, 1)?)
    } else {
        None
    };
    let mut out = Vec::with_capacity(
        1 + 4
            + json.len()
            + 4
            + parts.lens.len() * 4
            + 5
            + block.as_ref().map_or(parts.block.len(), Vec::len),
    );
    out.push(version);
    out.extend_from_slice(
        &u32::try_from(json.len())
            .map_err(|_| Error::Format)?
            .to_le_bytes(),
    );
    out.extend_from_slice(&json);
    out.extend_from_slice(&(parts.lens.len() as u32).to_le_bytes());
    for len in &parts.lens {
        out.extend_from_slice(&len.to_le_bytes());
    }
    match block {
        Some(block) => {
            out.push(1);
            out.extend_from_slice(&(block.len() as u32).to_le_bytes());
            out.extend_from_slice(&block);
        }
        None => {
            out.push(0);
            out.extend_from_slice(&parts.block);
        }
    }
    Ok(out)
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if self.0.len() < n {
            return Err(Error::Format);
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

fn inflate(bytes: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    use std::io::Read;
    let mut out = Vec::new();
    zstd::stream::read::Decoder::new(bytes)?
        .take(limit as u64 + 1)
        .read_to_end(&mut out)?;
    if out.len() > limit {
        return Err(Error::Format);
    }
    Ok(out)
}

/// Decode a payload's body (after the version byte) into an entry with its internal strings.
pub(crate) fn decode(body: &[u8]) -> Result<WalEntry, Error> {
    let mut r = Reader(body);
    let json_len = r.u32()? as usize;
    let json = inflate(r.take(json_len)?, 1 << 30)?;
    let count = r.u32()? as usize;
    // Every length is read from the payload, so it is checked against what remains before use.
    if count > r.0.len() / 4 {
        return Err(Error::Format);
    }
    let lens: Vec<u32> = r
        .take(count * 4)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let total: usize = lens
        .iter()
        .try_fold(0usize, |a, l| a.checked_add(*l as usize))
        .and_then(|v| v.checked_mul(2))
        .filter(|v| *v <= MAX_BLOCK_BYTES)
        .ok_or(Error::Format)?;
    let codec = r.take(1)?[0];
    let block = match codec {
        0 => Cow::Borrowed(r.take(total)?),
        1 => {
            let n = r.u32()? as usize;
            Cow::Owned(inflate(r.take(n)?, total)?)
        }
        _ => return Err(Error::Format),
    };
    if block.len() != total || !r.0.is_empty() {
        return Err(Error::Format);
    }
    let mut entry: WalEntry = serde_json::from_slice(&json)?;
    let mut at = 0usize;
    let mut next = lens.iter();
    let mut scratch = Vec::new();
    for batch in &mut entry.batches {
        let names: Vec<String> = f16_attributes(&batch.schema)
            .into_iter()
            .map(str::to_owned)
            .collect();
        for doc in &mut batch.upserts {
            for (key, value) in doc.iter_mut() {
                if !names.contains(key) {
                    continue;
                }
                match value {
                    serde_json::Value::Null => {}
                    serde_json::Value::String(s) if s.is_empty() => {
                        let n = *next.next().ok_or(Error::Format)? as usize * 2;
                        *s = f16_to_f32_base64(&block[at..at + n], &mut scratch);
                        at += n;
                    }
                    _ => return Err(Error::Format),
                }
            }
        }
    }
    if next.next().is_some() || at != block.len() {
        return Err(Error::Format);
    }
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WriteBatch;
    use crate::packed;
    use crate::{DistanceMetric, FORMAT_VERSION, PACKED_FORMAT_VERSION, RAW_FORMAT_VERSION};
    use bf_types::{Document, Schema};
    use serde_json::{Value, json};

    const DIM: usize = 64;
    const ROWS: usize = 3000;

    fn b64(values: &[f32]) -> String {
        STANDARD.encode(
            values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }
    fn noise(i: usize, d: usize) -> f32 {
        let x = (i * 2654435761usize + d * 40503 + 12345) as u32;
        half::f16::from_f32(((x >> 7) % 20000) as f32 / 1000.0 - 10.0).to_f32()
    }
    fn entry_with(vector: impl Fn(usize, usize) -> f32, f16: bool) -> WalEntry {
        let mut schema = Schema::new();
        let ty = format!("[{DIM}]{}", if f16 { "f16" } else { "f32" });
        for name in ["v", "w"] {
            schema.insert(
                name.into(),
                serde_json::from_value(json!({ "type": ty })).unwrap(),
            );
        }
        let upserts = (0..ROWS)
            .map(|i| {
                let mut doc = Document::new();
                doc.insert("id".into(), json!(i));
                let v: Vec<f32> = (0..DIM).map(|d| vector(i, d)).collect();
                doc.insert("v".into(), Value::String(b64(&v)));
                let w: Vec<f32> = (0..DIM).map(|d| vector(i + 1, d)).collect();
                doc.insert(
                    "w".into(),
                    if i % 11 == 0 {
                        Value::Null
                    } else {
                        Value::String(b64(&w))
                    },
                );
                doc.insert("text".into(), json!(format!("row \"{i}\" \\ é")));
                doc
            })
            .collect();
        let now = chrono::Utc::now();
        WalEntry::new(vec![
            WriteBatch {
                upserts,
                deletes: vec![],
                schema,
                distance_metric: DistanceMetric::default(),
                created_at: now,
                updated_at: now,
            },
            // A second batch with no vectors at all.
            WriteBatch {
                upserts: vec![],
                deletes: vec![bf_types::Id::Uint(7)],
                schema: Schema::new(),
                distance_metric: DistanceMetric::default(),
                created_at: now,
                updated_at: now,
            },
        ])
    }
    fn same(a: &WalEntry, b: &WalEntry) {
        assert_eq!(
            serde_json::to_vec(a).unwrap(),
            serde_json::to_vec(b).unwrap()
        );
    }

    #[test]
    fn large_f16_entries_use_encoding_three_and_round_trip_bit_for_bit() {
        let original = entry_with(noise, true);
        assert!(packed::candidate_bytes(&original) >= RAW_MIN_CANDIDATE_BYTES);
        let bytes = original.encode().unwrap();
        assert_eq!(bytes[0], RAW_FORMAT_VERSION);
        same(&WalEntry::decode(&bytes).unwrap(), &original);
    }

    #[test]
    fn encoding_three_is_within_the_size_of_encoding_two() {
        let original = entry_with(noise, true);
        let three = original.encode().unwrap().len();
        let (json, version) = original.to_json().unwrap();
        assert_eq!(version, PACKED_FORMAT_VERSION);
        let two = encode_payload_for_test(&json, version).len();
        assert!(three as f64 <= 1.1 * two as f64, "{three} against {two}");
    }
    fn encode_payload_for_test(json: &[u8], version: u8) -> Vec<u8> {
        crate::encode_payload(json, version).unwrap()
    }

    #[test]
    fn encodings_one_and_two_still_decode() {
        let original = entry_with(noise, true);
        // Encoding 1: the plain JSON.
        let plain =
            crate::encode_payload(&serde_json::to_vec(&original).unwrap(), FORMAT_VERSION).unwrap();
        assert_eq!(plain[0], FORMAT_VERSION);
        same(&WalEntry::decode(&plain).unwrap(), &original);
        // Encoding 2: the packed JSON this entry used to be written as.
        let (json, version) = original.to_json().unwrap();
        let two = crate::encode_payload(&json, version).unwrap();
        assert_eq!(two[0], PACKED_FORMAT_VERSION);
        same(&WalEntry::decode(&two).unwrap(), &original);
    }

    #[test]
    fn compressible_vectors_are_compressed_and_round_trip() {
        let original = entry_with(|_, d| if d % 2 == 0 { 0.5 } else { 1.0 }, true);
        let bytes = original.encode().unwrap();
        assert_eq!(bytes[0], RAW_FORMAT_VERSION);
        let raw_len: usize = ROWS * DIM * 2 * 10 / 11 + ROWS * DIM * 2 / 11 * 0;
        assert!(bytes.len() < raw_len / 4, "{} not compressed", bytes.len());
        same(&WalEntry::decode(&bytes).unwrap(), &original);
    }

    #[test]
    fn entries_that_do_not_pack_exactly_do_not_use_encoding_three() {
        let inexact = entry_with(|i, d| i as f32 + d as f32 + 0.1, true);
        assert_ne!(inexact.encode().unwrap()[0], RAW_FORMAT_VERSION);
        let f32_attrs = entry_with(noise, false);
        assert_eq!(f32_attrs.encode().unwrap()[0], FORMAT_VERSION);
        for x in [f32::NAN, f32::INFINITY] {
            let e = entry_with(
                move |i, d| if i == 5 && d == 3 { x } else { noise(i, d) },
                true,
            );
            let bytes = e.encode().unwrap();
            same(&WalEntry::decode(&bytes).unwrap(), &e);
        }
        for x in [5.960_464_5e-8f32, -65504., -0.0] {
            let e = entry_with(
                move |i, d| if i % 9 == 0 && d == 3 { x } else { noise(i, d) },
                true,
            );
            let bytes = e.encode().unwrap();
            assert_eq!(bytes[0], RAW_FORMAT_VERSION);
            same(&WalEntry::decode(&bytes).unwrap(), &e);
        }
    }

    #[test]
    fn corrupt_encoding_three_payloads_fail_closed() {
        let bytes = entry_with(noise, true).encode().unwrap();
        // Every strict prefix is rejected, and so is trailing data.
        for cut in [1, 2, 5, 40, bytes.len() / 2, bytes.len() - 1] {
            assert!(WalEntry::decode(&bytes[..cut]).is_err(), "cut {cut}");
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(WalEntry::decode(&extra).is_err());
        // A vector count far beyond the payload, and an unknown codec byte.
        let json_len = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
        let count_at = 5 + json_len;
        let mut huge = bytes.clone();
        huge[count_at..count_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(WalEntry::decode(&huge).is_err());
        let count = u32::from_le_bytes(bytes[count_at..count_at + 4].try_into().unwrap()) as usize;
        let codec_at = count_at + 4 + 4 * count;
        let mut bad = bytes.clone();
        bad[codec_at] = 9;
        assert!(WalEntry::decode(&bad).is_err());
        // A length that no longer matches its block.
        let mut short = bytes.clone();
        let first = count_at + 4;
        let v = u32::from_le_bytes(short[first..first + 4].try_into().unwrap());
        short[first..first + 4].copy_from_slice(&(v + 1).to_le_bytes());
        assert!(WalEntry::decode(&short).is_err());
    }

    #[test]
    fn counted_json_length_matches_serde_json() {
        for e in [entry_with(noise, true), entry_with(noise, false)] {
            assert_eq!(e.json_len(), serde_json::to_vec(&e).unwrap().len() as u64);
        }
        // A string attribute with an escape takes the plain count and is still exact.
        let mut e = entry_with(noise, true);
        e.batches[0].upserts[3].insert("v".into(), Value::String("a\"b\\c\n".into()));
        assert_eq!(e.json_len(), serde_json::to_vec(&e).unwrap().len() as u64);
        let mut tombstone = entry_with(noise, true);
        tombstone.tombstone = true;
        assert_eq!(
            tombstone.json_len(),
            serde_json::to_vec(&tombstone).unwrap().len() as u64
        );
    }
}
