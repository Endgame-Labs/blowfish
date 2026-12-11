//! Shared analysis and deletion-adjusted, field-level corpus statistics.
use crate::{NamespaceState, segment};
use bf_storage::Storage;
use bf_text::{CorpusStats, FtsParams, Token};
use bf_types::{ApiError, Document, Schema};
use bf_wal::{NamespaceStats, TextStats};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn tokens(value: &Value, params: &FtsParams) -> Vec<Token> {
    match value {
        Value::String(s) => bf_text::tokenize(s, params),
        Value::Array(a) => bf_text::tokenize_array(
            &a.iter().filter_map(Value::as_str).collect::<Vec<_>>(),
            params,
        ),
        _ => vec![],
    }
}
pub(crate) fn prefix(params: Option<&Value>) -> bool {
    params
        .and_then(|p| p.get("last_as_prefix"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}
/// Add one document to (or remove it from) the field statistics.
pub(crate) fn adjust(stats: &mut NamespaceStats, doc: &Document, schema: &Schema, add: bool) {
    adjust_batch(stats, &[doc], schema, add);
}

/// One field's counts over a batch of documents, before they are merged into the namespace map.
#[derive(Default)]
struct FieldDelta {
    documents: u64,
    total_length: u64,
    terms: std::collections::HashMap<String, u64, foldhash::fast::RandomState>,
}
impl FieldDelta {
    fn merge(&mut self, other: FieldDelta) {
        self.documents += other.documents;
        self.total_length += other.total_length;
        let (mut big, small) = if self.terms.len() >= other.terms.len() {
            (std::mem::take(&mut self.terms), other.terms)
        } else {
            (other.terms, std::mem::take(&mut self.terms))
        };
        for (term, n) in small {
            *big.entry(term).or_default() += n;
        }
        self.terms = big;
    }
}
type Delta = BTreeMap<String, FieldDelta>;

/// Documents per parallel task: enough to amortize a task, small enough to balance the pool.
const ADJUST_CHUNK: usize = 256;

/// Add a batch of documents to (or remove them from) the field statistics. Each document is
/// tokenized once, on the rayon pool; every worker counts into its own local map, the maps merge
/// pairwise, and the namespace's ordered map is touched once per distinct term rather than once
/// per token. The result is exactly what applying the documents one at a time gives: the counts
/// are sums, and saturating at zero (removal) commutes with summing.
pub(crate) fn adjust_batch(
    stats: &mut NamespaceStats,
    docs: &[&Document],
    schema: &Schema,
    add: bool,
) {
    let fields: Vec<_> = schema
        .iter()
        .filter_map(|(name, cfg)| Some((name, cfg.text_config()?)))
        .collect();
    if fields.is_empty() || docs.is_empty() {
        return;
    }
    // Each worker folds its chunks into one delta, so the merge below joins a handful of maps
    // (one per worker), not one per chunk of documents.
    let delta = docs
        .par_chunks(ADJUST_CHUNK)
        .fold(
            || (Delta::new(), Vec::<String>::new()),
            |(mut delta, mut terms), chunk| {
                for doc in chunk {
                    for (name, params) in &fields {
                        let Some(value) = doc.get(*name).filter(|v| !v.is_null()) else {
                            continue;
                        };
                        let tokens = tokens(value, params);
                        let field = delta.entry((*name).clone()).or_default();
                        field.documents += 1;
                        field.total_length += tokens.len().max(1) as u64;
                        terms.clear();
                        terms.extend(tokens.into_iter().map(|t| t.text));
                        terms.sort_unstable();
                        terms.dedup();
                        for term in terms.drain(..) {
                            *field.terms.entry(term).or_default() += 1;
                        }
                    }
                }
                (delta, terms)
            },
        )
        .map(|(delta, _)| delta)
        .reduce(Delta::new, |mut a, b| {
            for (name, field) in b {
                a.entry(name).or_default().merge(field);
            }
            a
        });
    for (name, delta) in delta {
        let field = stats.text.entry(name).or_default();
        if add {
            field.documents += delta.documents;
            field.total_length += delta.total_length;
            let mut terms: Vec<_> = delta.terms.into_iter().collect();
            terms.par_sort_unstable();
            for (term, n) in terms {
                *field.document_frequencies.entry(term).or_default() += n;
            }
        } else {
            field.documents = field.documents.saturating_sub(delta.documents);
            field.total_length = field.total_length.saturating_sub(delta.total_length);
            for (term, n) in delta.terms {
                if let Some(count) = field.document_frequencies.get_mut(&term) {
                    *count = count.saturating_sub(n);
                    if *count == 0 {
                        field.document_frequencies.remove(&term);
                    }
                }
            }
        }
    }
}
fn corpus(stats: &TextStats) -> CorpusStats {
    CorpusStats {
        total_docs: stats.documents,
        average_doc_length: if stats.documents == 0 {
            0.0
        } else {
            stats.total_length as f64 / stats.documents as f64
        },
        document_frequencies: stats.document_frequencies.clone(),
    }
}
/// Decode immutable checkpoint statistics once, rather than once per BM25 query.
pub(crate) fn checkpoint_corpus(
    stats: &NamespaceStats,
) -> std::sync::Arc<BTreeMap<String, CorpusStats>> {
    stats
        .text
        .iter()
        .map(|(name, stats)| (name.clone(), corpus(stats)))
        .collect::<BTreeMap<_, _>>()
        .into()
}
type TextMap = BTreeMap<String, TextStats>;

/// Equal positive additions and removals cancel exactly, including document counts,
/// lengths, and per-term document frequencies. Keep the immutable checkpoint object
/// instead of decoding and rebuilding every vocabulary chunk for a zero-net update.
pub(crate) fn unchanged_stats(added: &TextMap, removed: &TextMap) -> bool {
    added.len() == removed.len()
        && added.iter().all(|(name, a)| {
            removed.get(name).is_some_and(|b| {
                a.documents == b.documents
                    && a.total_length == b.total_length
                    && a.document_frequencies == b.document_frequencies
            })
        })
}

const STATS_MAGIC: &[u8; 8] = b"BFSTAT01";
const CHUNKED_MAGIC: &[u8; 8] = b"BFSTAT02";
/// Terms per statistics chunk.
const STATS_CHUNK_TERMS: usize = 4096;
/// Out-of-line checkpoint text statistics: per field, the document count and total length plus
/// FSTs from term to document frequency. Queries look up only their own terms, directly in the
/// downloaded bytes, so there is nothing to decode or clone.
pub(crate) struct TextIndex {
    fields: BTreeMap<String, (u64, u64, Vec<fst::Map<bytes::Bytes>>)>,
    bytes: u64,
}
/// Serialize per-term statistics in chunks (`MAGIC | chunk | chunk | ...`, each chunk an FST of
/// up to `STATS_CHUNK_TERMS` terms with its own checksum). The chunk index goes in the manifest,
/// next to the object's reference, so a query can range-read the chunks it needs.
pub(crate) fn encode_text_stats(
    text: &TextMap,
) -> Result<(Vec<u8>, bf_wal::TextStatsIndex), ApiError> {
    let mut out = CHUNKED_MAGIC.to_vec();
    let mut index = bf_wal::TextStatsIndex::default();
    for (name, stats) in text {
        let mut field = bf_wal::FieldStatsIndex {
            documents: stats.documents,
            total_length: stats.total_length,
            chunks: Vec::new(),
        };
        let terms: Vec<_> = stats.document_frequencies.iter().collect();
        for chunk in terms.chunks(STATS_CHUNK_TERMS) {
            let mut builder = fst::MapBuilder::memory();
            for (term, df) in chunk {
                builder.insert(term, **df).map_err(segment::index_error)?;
            }
            let blob = builder.into_inner().map_err(segment::index_error)?;
            field.chunks.push((
                chunk[0].0.clone(),
                out.len() as u64,
                blob.len() as u32,
                crc32fast::hash(&blob),
            ));
            out.extend(blob);
        }
        index.fields.insert(name.clone(), field);
    }
    Ok((out, index))
}
/// A run of sorted `(term, document frequency)` pairs.
type Block = Vec<(Vec<u8>, u64)>;
/// Chunks decoded and re-encoded together by one merge step.
const MERGE_WINDOW_CHUNKS: usize = 32;
/// Encode the complete chunks of `pending` (all of it when `last`), in parallel, appending them to
/// `out` in term order and recording them in `field`.
fn write_full_chunks(
    pending: &mut Vec<(Vec<u8>, u64)>,
    out: &mut Vec<u8>,
    field: &mut bf_wal::FieldStatsIndex,
    last: bool,
) -> Result<(), ApiError> {
    let take = if last {
        pending.len()
    } else {
        pending.len() / STATS_CHUNK_TERMS * STATS_CHUNK_TERMS
    };
    if take == 0 {
        return Ok(());
    }
    let blocks: Vec<(Block, String)> = {
        let drained: Vec<(Vec<u8>, u64)> = pending.drain(..take).collect();
        let mut blocks = Vec::new();
        let mut it = drained.into_iter().peekable();
        while it.peek().is_some() {
            let block: Vec<_> = it.by_ref().take(STATS_CHUNK_TERMS).collect();
            let first = String::from_utf8(block[0].0.clone()).map_err(segment::index_error)?;
            blocks.push((block, first));
        }
        blocks
    };
    let built: Vec<Vec<u8>> = blocks
        .par_iter()
        .map(|(block, _)| {
            let mut builder = fst::MapBuilder::memory();
            for (term, df) in block {
                builder.insert(term, *df).map_err(segment::index_error)?;
            }
            builder.into_inner().map_err(segment::index_error)
        })
        .collect::<Result<_, ApiError>>()?;
    for ((_, first), blob) in blocks.into_iter().zip(built) {
        field.chunks.push((
            first,
            out.len() as u64,
            blob.len() as u32,
            crc32fast::hash(&blob),
        ));
        out.extend(blob);
    }
    Ok(())
}
/// Rewrite the out-of-line statistics object after a publication, without ever holding the term
/// map in memory: stream the previous object's FST chunks in term order, apply the batch's
/// term-frequency changes (`added` minus `removed`, both small and sorted), and write new chunks as
/// they fill. Memory is the previous object's bytes, the new object's bytes, and the two deltas,
/// whatever the vocabulary size. Returns the new object and its chunk index.
pub(crate) fn merge_text_stats(
    old: &[u8],
    index: &bf_wal::TextStatsIndex,
    added: &TextMap,
    removed: &TextMap,
) -> Result<(Vec<u8>, bf_wal::TextStatsIndex), ApiError> {
    let bad = || ApiError::new(500, "stored statistics are corrupt or unsupported");
    if old.len() < 8 || &old[..8] != CHUNKED_MAGIC {
        return Err(bad());
    }
    let mut out = CHUNKED_MAGIC.to_vec();
    out.reserve(old.len() + old.len() / 8);
    let mut merged = bf_wal::TextStatsIndex::default();
    let names: BTreeSet<&String> = index
        .fields
        .keys()
        .chain(added.keys())
        .chain(removed.keys())
        .collect();
    let empty = TextStats::default();
    let no_chunks = bf_wal::FieldStatsIndex::default();
    for name in names {
        let was = index.fields.get(name).unwrap_or(&no_chunks);
        let (add, rem) = (
            added.get(name).unwrap_or(&empty),
            removed.get(name).unwrap_or(&empty),
        );
        let mut field = bf_wal::FieldStatsIndex {
            documents: (was.documents + add.documents).saturating_sub(rem.documents),
            total_length: (was.total_length + add.total_length).saturating_sub(rem.total_length),
            chunks: Vec::new(),
        };
        // Signed changes per term, in term order.
        let mut delta: BTreeMap<&str, i64> = BTreeMap::new();
        for (term, df) in &add.document_frequencies {
            *delta.entry(term).or_default() += *df as i64;
        }
        for (term, df) in &rem.document_frequencies {
            *delta.entry(term).or_default() -= *df as i64;
        }
        let mut delta = delta.into_iter().filter(|(_, v)| *v != 0).peekable();
        let mut pending: Vec<(Vec<u8>, u64)> = Vec::new();
        // Old chunks are decoded and new chunks encoded in parallel, a window of chunks at a
        // time (the work is FST decoding and building, which is most of a merge's CPU); the
        // merge of the sorted streams stays sequential and cheap. Memory is one window.
        for window in was.chunks.chunks(MERGE_WINDOW_CHUNKS) {
            let decoded: Vec<Vec<(Vec<u8>, u64)>> = window
                .par_iter()
                .map(|(_, offset, len, crc)| {
                    let blob = old
                        .get(*offset as usize..*offset as usize + *len as usize)
                        .ok_or_else(bad)?;
                    if crc32fast::hash(blob) != *crc {
                        return Err(bad());
                    }
                    let map = fst::Map::new(blob).map_err(|_| bad())?;
                    let mut terms = Vec::with_capacity(STATS_CHUNK_TERMS);
                    let mut stream = fst::IntoStreamer::into_stream(&map);
                    while let Some((term, df)) = fst::Streamer::next(&mut stream) {
                        terms.push((term.to_vec(), df));
                    }
                    Ok(terms)
                })
                .collect::<Result<_, ApiError>>()?;
            for (term, df) in decoded.into_iter().flatten() {
                // New terms that sort before this one.
                while let Some((u, v)) = delta.next_if(|(u, _)| u.as_bytes() < term.as_slice()) {
                    if v > 0 {
                        pending.push((u.as_bytes().to_vec(), v as u64));
                    }
                }
                let change = delta
                    .next_if(|(u, _)| u.as_bytes() == term.as_slice())
                    .map_or(0, |(_, v)| v);
                let df = (df as i64 + change).max(0) as u64;
                if df > 0 {
                    pending.push((term, df));
                }
            }
            write_full_chunks(&mut pending, &mut out, &mut field, false)?;
        }
        for (u, v) in delta {
            if v > 0 {
                pending.push((u.as_bytes().to_vec(), v as u64));
            }
        }
        write_full_chunks(&mut pending, &mut out, &mut field, true)?;
        merged.fields.insert(name.clone(), field);
    }
    Ok((out, merged))
}
/// The legacy whole-object format (`MAGIC | header length | JSON header | FSTs | crc32`).
fn decode_text_stats(bytes: bytes::Bytes) -> Result<TextIndex, ApiError> {
    let bad = || ApiError::new(500, "stored statistics are corrupt or unsupported");
    if bytes.len() < 16 || &bytes[..8] != STATS_MAGIC {
        return Err(bad());
    }
    let (body, tail) = bytes.split_at(bytes.len() - 4);
    if crc32fast::hash(body) != u32::from_le_bytes(tail.try_into().unwrap()) {
        return Err(bad());
    }
    let header_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let header: BTreeMap<String, (u64, u64, usize)> =
        serde_json::from_slice(bytes.get(12..12 + header_len).ok_or_else(bad)?)
            .map_err(|_| bad())?;
    let mut at = 12 + header_len;
    let mut fields = BTreeMap::new();
    for (name, (documents, total_length, len)) in header {
        let blob = bytes.slice(at..(at + len).min(bytes.len() - 4));
        at += len;
        fields.insert(
            name,
            (
                documents,
                total_length,
                vec![fst::Map::new(blob).map_err(|_| bad())?],
            ),
        );
    }
    Ok(TextIndex {
        fields,
        bytes: bytes.len() as u64,
    })
}
/// Decode every chunk of a chunked object that was read whole.
fn decode_chunked(
    bytes: &bytes::Bytes,
    index: &bf_wal::TextStatsIndex,
) -> Result<TextIndex, ApiError> {
    let bad = || ApiError::new(500, "stored statistics are corrupt or unsupported");
    if bytes.len() < 8 || &bytes[..8] != CHUNKED_MAGIC {
        return Err(bad());
    }
    let mut fields = BTreeMap::new();
    for (name, field) in &index.fields {
        let mut maps = Vec::with_capacity(field.chunks.len());
        for (_, offset, len, crc) in &field.chunks {
            let blob = bytes
                .get(*offset as usize..(*offset as usize + *len as usize))
                .ok_or_else(bad)?;
            if crc32fast::hash(blob) != *crc {
                return Err(bad());
            }
            maps.push(
                fst::Map::new(bytes.slice(*offset as usize..*offset as usize + *len as usize))
                    .map_err(|_| bad())?,
            );
        }
        fields.insert(name.clone(), (field.documents, field.total_length, maps));
    }
    Ok(TextIndex {
        fields,
        bytes: bytes.len() as u64,
    })
}
/// The whole statistics object (the legacy format, and the indexer or slow paths with a shadowed
/// or unindexed tail), cached while the checkpoint is current.
async fn load_index(
    store: &Storage,
    file: &bf_wal::SegmentFile,
) -> Result<std::sync::Arc<TextIndex>, ApiError> {
    let key = format!("tstats:{}", file.key);
    if let Some(index) = crate::read_cache::get(&key, file.size) {
        return Ok(index);
    }
    let bytes = segment::read_whole(store, file).await?;
    let index = match &file.stats_index {
        Some(chunks) => decode_chunked(&bytes, chunks)?,
        None => decode_text_stats(bytes)?,
    };
    let resident = index.bytes;
    Ok(crate::read_cache::insert(&key, resident, index))
}
/// Rebuild the complete map (the indexer and the slow path with a shadowed or unindexed tail).
async fn load_text(store: &Storage, file: &bf_wal::SegmentFile) -> Result<TextMap, ApiError> {
    let index = load_index(store, file).await?;
    let mut out = TextMap::new();
    for (name, (documents, total_length, maps)) in &index.fields {
        let mut stats = TextStats {
            documents: *documents,
            total_length: *total_length,
            ..Default::default()
        };
        for map in maps {
            let mut stream = fst::IntoStreamer::into_stream(map);
            while let Some((term, df)) = fst::Streamer::next(&mut stream) {
                stats.document_frequencies.insert(
                    String::from_utf8(term.to_vec()).map_err(segment::index_error)?,
                    df,
                );
            }
        }
        out.insert(name.clone(), stats);
    }
    Ok(out)
}
/// Namespace-wide statistics of the checkpoint, including per-term text statistics.
pub(crate) async fn full_stats(
    store: &Storage,
    state: &NamespaceState,
) -> Result<NamespaceStats, ApiError> {
    let mut stats = (*state.stats).clone();
    if let Some(file) = &state.text_stats {
        stats.text = load_text(store, file).await?;
    }
    Ok(stats)
}
/// Query terms per text field, so corpus statistics carry only the frequencies a query uses.
pub(crate) type QueryTerms = BTreeMap<String, BTreeSet<String>>;
/// The checkpoint's corpus statistics per text field, restricted to the query's terms. A chunked
/// object reads only the chunks that hold the terms (ranged, in one batch).
async fn checkpoint_corpus_of(
    store: &Storage,
    state: &NamespaceState,
    terms: &QueryTerms,
) -> Result<std::sync::Arc<BTreeMap<String, CorpusStats>>, ApiError> {
    let Some(file) = &state.text_stats else {
        return Ok(state.corpus.clone());
    };
    corpus_for(store, file, terms).await
}
async fn corpus_for(
    store: &Storage,
    file: &bf_wal::SegmentFile,
    terms: &QueryTerms,
) -> Result<std::sync::Arc<BTreeMap<String, CorpusStats>>, ApiError> {
    let averaged = |documents: u64, total_length: u64| CorpusStats {
        total_docs: documents,
        average_doc_length: if documents == 0 {
            0.0
        } else {
            total_length as f64 / documents as f64
        },
        ..Default::default()
    };
    let Some(index) = &file.stats_index else {
        let index = load_index(store, file).await?;
        return Ok(index
            .fields
            .iter()
            .map(|(name, (documents, total_length, maps))| {
                let mut stats = averaged(*documents, *total_length);
                for term in terms.get(name).into_iter().flatten() {
                    if let Some(df) = maps.iter().find_map(|m| m.get(term)) {
                        stats.document_frequencies.insert(term.clone(), df);
                    }
                }
                (name.clone(), stats)
            })
            .collect::<BTreeMap<_, _>>()
            .into());
    };
    // Which chunk holds each query term.
    let mut wanted: BTreeMap<(&str, usize), Vec<&String>> = BTreeMap::new();
    for (name, field) in &index.fields {
        for term in terms.get(name).into_iter().flatten() {
            let at = field
                .chunks
                .partition_point(|c| c.0.as_str() <= term.as_str());
            if let Some(chunk) = at.checked_sub(1) {
                wanted.entry((name, chunk)).or_default().push(term);
            }
        }
    }
    let keys: Vec<_> = wanted.keys().copied().collect();
    let ranges = keys
        .iter()
        .map(|(name, c)| {
            let (_, offset, len, _) = &index.fields[*name].chunks[*c];
            *offset..*offset + *len as u64
        })
        .collect::<Vec<_>>();
    let blobs = if ranges.is_empty() {
        Vec::new()
    } else {
        segment::read_ranges(store, file, ranges)
            .await
            .map_err(segment::index_error)?
    };
    let mut out: BTreeMap<String, CorpusStats> = index
        .fields
        .iter()
        .map(|(name, f)| (name.clone(), averaged(f.documents, f.total_length)))
        .collect();
    for ((name, c), blob) in keys.iter().zip(blobs) {
        let (_, _, len, crc) = &index.fields[*name].chunks[*c];
        if blob.len() != *len as usize || crc32fast::hash(&blob) != *crc {
            return Err(ApiError::new(
                500,
                "stored statistics are corrupt or unsupported",
            ));
        }
        let map = fst::Map::new(blob).map_err(segment::index_error)?;
        let stats = out.get_mut(*name).expect("field present");
        for term in &wanted[&(*name, *c)] {
            if let Some(df) = map.get(term) {
                stats.document_frequencies.insert((*term).clone(), df);
            }
        }
    }
    Ok(out.into())
}
/// Fetch and cache the checkpoint's text statistics ahead of a BM25 query: the chunks holding
/// the query's terms for a chunked object (the manifest's chunk index says which), the whole
/// object for the legacy format.
pub(crate) async fn warm_corpus(store: &Storage, file: &bf_wal::SegmentFile, terms: &QueryTerms) {
    if file.stats_index.is_some() {
        let _ = corpus_for(store, file, terms).await;
    } else {
        let _ = load_index(store, file).await;
    }
}
/// Load out-of-line text statistics into `state`, for callers (the indexer and branch pins)
/// that carry or rewrite the complete statistics.
pub(crate) async fn hydrate(store: &Storage, state: &mut NamespaceState) -> Result<(), ApiError> {
    if state.text_stats.is_some() {
        let stats = full_stats(store, state).await?;
        state.corpus = checkpoint_corpus(&stats);
        state.stats = stats.into();
        state.text_stats = None;
    }
    Ok(())
}
pub(crate) fn reference_stats(state: &mut NamespaceState) {
    let mut stats = NamespaceStats::default();
    for doc in state.docs.values() {
        adjust(&mut stats, doc, &state.schema, true);
    }
    state.corpus = stats
        .text
        .iter()
        .map(|(name, s)| (name.clone(), corpus(s)))
        .collect::<BTreeMap<_, _>>()
        .into();
}
/// Exact corpus statistics and the query's segment-local shadow masks. The masks
/// belong to this snapshot, and can also exclude replaced rows during retrieval.
#[derive(Clone, Default)]
pub(crate) struct GlobalStats {
    pub corpus: std::sync::Arc<BTreeMap<String, CorpusStats>>,
    pub shadowed: Option<std::sync::Arc<BTreeMap<String, roaring::RoaringBitmap>>>,
    pub tail: Option<std::sync::Arc<crate::text_tail::PreparedTail>>,
}

/// Start at the checkpoint's live totals, subtract shadowed segment rows, and add the tail.
pub(crate) async fn global_stats(
    store: &Storage,
    state: &NamespaceState,
    terms: &QueryTerms,
) -> Result<GlobalStats, ApiError> {
    let fields: BTreeSet<_> = state
        .schema
        .iter()
        .filter(|(_, s)| s.text_config().is_some())
        .map(|(n, _)| n.clone())
        .collect();
    if fields.is_empty() {
        return Ok(Default::default());
    }
    if state.segments.iter().any(|seg| {
        fields.iter().any(|f| {
            !segment::seg_text_matches(seg, &state.schema, f)
                || (!state.shadowed.is_empty() && !seg.files.contains_key(&format!("fts:{f}")))
        })
    }) {
        let mut stats = NamespaceStats::default();
        for seg in &state.segments {
            let live = crate::snapshot::allowed(store, state, seg, None).await?;
            for doc in segment::projected_documents(store, seg, &live, Some(&fields))
                .await?
                .values()
            {
                adjust(&mut stats, doc, &state.schema, true);
            }
        }
        for doc in state.docs.values() {
            adjust(&mut stats, doc, &state.schema, true);
        }
        return Ok(GlobalStats {
            corpus: fields
                .into_iter()
                .map(|name| {
                    let c = stats.text.get(&name).map(corpus).unwrap_or_default();
                    (name, c)
                })
                .collect::<BTreeMap<_, _>>()
                .into(),
            shadowed: None,
            tail: None,
        });
    }
    if state.shadowed.is_empty() && state.docs.is_empty() {
        return Ok(GlobalStats {
            corpus: checkpoint_corpus_of(store, state, terms).await?,
            shadowed: None,
            tail: None,
        });
    }
    let started = std::time::Instant::now();
    let base = checkpoint_corpus_of(store, state, terms).await?;
    // Keep exact integer lengths. Multiplying a rounded average by its document
    // count can move the final normalization across an f64 rounding boundary.
    let counts: BTreeMap<String, (u64, u64)> = match &state.text_stats {
        Some(file) => match &file.stats_index {
            Some(index) => index
                .fields
                .iter()
                .map(|(name, field)| (name.clone(), (field.documents, field.total_length)))
                .collect(),
            None => load_index(store, file)
                .await?
                .fields
                .iter()
                .map(|(name, (docs, length, _))| (name.clone(), (*docs, *length)))
                .collect(),
        },
        None => state
            .stats
            .text
            .iter()
            .map(|(name, field)| (name.clone(), (field.documents, field.total_length)))
            .collect(),
    };
    let mut stats = NamespaceStats::default();
    for name in &fields {
        let (documents, total_length) = counts.get(name).copied().unwrap_or_default();
        let document_frequencies = terms
            .get(name)
            .into_iter()
            .flatten()
            .filter_map(|term| {
                base.get(name)?
                    .document_frequencies
                    .get(term)
                    .map(|df| (term.clone(), *df))
            })
            .collect();
        stats.text.insert(
            name.clone(),
            TextStats {
                documents,
                total_length,
                document_frequencies,
            },
        );
    }
    crate::ann::stage(started, "bm25 checkpoint stats");
    let analyzer = crate::text_tail::Analyzer::new(&state.schema);
    let started = std::time::Instant::now();
    let shadowed = if state.shadowed.is_empty() {
        None
    } else {
        Some(std::sync::Arc::new(
            subtract_shadowed(store, state, &fields, terms, &mut stats).await?,
        ))
    };
    crate::ann::stage(started, "bm25 shadow stats");
    let started = std::time::Instant::now();
    let tail = std::sync::Arc::new(analyzer.gather(&state.docs));
    for summary in tail.rows.values() {
        adjust_summary(&mut stats, summary, terms, true);
    }
    crate::ann::stage(started, "bm25 tail stats tokenization");
    Ok(GlobalStats {
        corpus: fields
            .into_iter()
            .map(|name| {
                let c = stats.text.get(&name).map(corpus).unwrap_or_default();
                (name, c)
            })
            .collect::<BTreeMap<_, _>>()
            .into(),
        shadowed,
        tail: Some(tail),
    })
}

/// Read lengths and intersect query-term postings, rather than hydrating and
/// analyzing the text of every replaced row. Published deletion masks are applied
/// first: a row already removed from the checkpoint must not be subtracted twice.
async fn subtract_shadowed(
    store: &Storage,
    state: &NamespaceState,
    fields: &BTreeSet<String>,
    terms: &QueryTerms,
    stats: &mut NamespaceStats,
) -> Result<BTreeMap<String, roaring::RoaringBitmap>, ApiError> {
    let shadowed = &state.shadowed;
    let removed = futures::future::try_join_all(state.segments.iter().map(|seg| async move {
        let (rows, live) = tokio::try_join!(
            segment::lookup_many(store, seg, shadowed),
            segment::live(store, seg),
        )?;
        let rows = rows & live;
        let mut removed = BTreeMap::new();
        if !rows.is_empty() {
            for name in fields {
                let file = seg
                    .files
                    .get(&format!("fts:{name}"))
                    .ok_or_else(segment::corrupt)?;
                let reader = segment::text_index(store, file).await?;
                reader
                    .ensure_lengths()
                    .await
                    .map_err(segment::index_error)?;
                if reader.num_docs() != seg.row_count {
                    return Err(segment::corrupt());
                }
                let mut field = TextStats::default();
                for row in &rows {
                    let length = reader.doc_lengths()[row as usize];
                    // Zero is a missing/null field; present empty fields have
                    // normalization length one, including stopword-only text.
                    if length != 0 {
                        field.documents += 1;
                        field.total_length += u64::from(length);
                    }
                }
                let wanted: Vec<_> = terms
                    .get(name)
                    .into_iter()
                    .flatten()
                    .map(String::as_str)
                    .collect();
                let counts = reader
                    .document_frequencies(&wanted, &rows)
                    .await
                    .map_err(segment::index_error)?;
                field.document_frequencies = wanted
                    .into_iter()
                    .zip(counts)
                    .filter(|(_, count)| *count != 0)
                    .map(|(term, count)| (term.to_owned(), count))
                    .collect();
                removed.insert(name.clone(), field);
            }
        }
        Ok::<_, ApiError>((seg.id.clone(), rows, removed))
    }))
    .await?;
    let mut masks = BTreeMap::new();
    for (segment, rows, removed) in removed {
        masks.insert(segment, rows);
        for (name, removed) in removed {
            let field = stats.text.entry(name).or_default();
            field.documents = field.documents.saturating_sub(removed.documents);
            field.total_length = field.total_length.saturating_sub(removed.total_length);
            for (term, removed) in removed.document_frequencies {
                if let Some(count) = field.document_frequencies.get_mut(&term) {
                    *count = count.saturating_sub(removed);
                    if *count == 0 {
                        field.document_frequencies.remove(&term);
                    }
                }
            }
        }
    }
    Ok(masks)
}

fn adjust_summary(
    stats: &mut NamespaceStats,
    summary: &crate::text_tail::Analysis,
    terms: &QueryTerms,
    add: bool,
) {
    for (name, document) in &summary.fields {
        let field = stats.text.entry(name.clone()).or_default();
        let length = u64::from(document.len().max(1));
        if add {
            field.documents += 1;
            field.total_length += length;
        } else {
            field.documents = field.documents.saturating_sub(1);
            field.total_length = field.total_length.saturating_sub(length);
        }
        for term in terms.get(name).into_iter().flatten() {
            if document.frequency(term) == 0 {
                continue;
            }
            if add {
                *field.document_frequencies.entry(term.clone()).or_default() += 1;
            } else if let Some(count) = field.document_frequencies.get_mut(term) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    field.document_frequencies.remove(term);
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The per-document function the batched update replaced, kept as the oracle.
    pub(crate) fn adjust_reference(
        stats: &mut NamespaceStats,
        doc: &Document,
        schema: &Schema,
        add: bool,
    ) {
        for (name, cfg) in schema {
            let Some(params) = cfg.text_config() else {
                continue;
            };
            let Some(value) = doc.get(name).filter(|v| !v.is_null()) else {
                continue;
            };
            let tokens = tokens(value, &params);
            let field = stats.text.entry(name.clone()).or_default();
            let length = tokens.len().max(1) as u64;
            let terms: BTreeSet<_> = tokens.iter().map(|t| &t.text).collect();
            if add {
                field.documents += 1;
                field.total_length += length;
                for term in terms {
                    *field.document_frequencies.entry(term.clone()).or_default() += 1;
                }
            } else {
                field.documents = field.documents.saturating_sub(1);
                field.total_length = field.total_length.saturating_sub(length);
                for term in terms {
                    if let Some(count) = field.document_frequencies.get_mut(term) {
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            field.document_frequencies.remove(term);
                        }
                    }
                }
            }
        }
    }
    fn same(a: &NamespaceStats, b: &NamespaceStats) -> bool {
        serde_json::to_string(&a.text).unwrap() == serde_json::to_string(&b.text).unwrap()
    }
    #[test]
    fn batched_statistics_match_the_per_document_oracle() {
        let schema: Schema = serde_json::from_value(serde_json::json!({
            "title":{"type":"string","full_text_search":true},
            "tags":{"type":"[]string","full_text_search":true},
            "body":{"type":"string","full_text_search":{"stemming":true}},
            "n":{"type":"uint"}
        }))
        .unwrap();
        let words = [
            "red", "fox", "jumps", "over", "the", "lazy", "dog", "Foxes", "running", "dogs", "a",
            "x1", "café", "Zebra",
        ];
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        let sentence = |n: usize, next: &mut dyn FnMut() -> usize| {
            (0..n)
                .map(|_| words[next() % words.len()])
                .collect::<Vec<_>>()
                .join(" ")
        };
        let docs: Vec<Document> = (0..1500)
            .map(|i| {
                let mut v = serde_json::json!({"n": i});
                if i % 7 != 0 {
                    v["title"] = sentence(next() % 6, &mut next).into();
                }
                if i % 5 == 0 {
                    v["tags"] = serde_json::json!([sentence(2, &mut next), sentence(0, &mut next)]);
                }
                if i % 11 == 0 {
                    v["body"] = serde_json::Value::Null;
                } else if i % 3 == 0 {
                    v["body"] = sentence(next() % 30, &mut next).into();
                }
                serde_json::from_value(v).unwrap()
            })
            .collect();
        let refs: Vec<&Document> = docs.iter().collect();
        let (mut want, mut got) = (NamespaceStats::default(), NamespaceStats::default());
        for doc in &docs {
            adjust_reference(&mut want, doc, &schema, true);
        }
        adjust_batch(&mut got, &refs, &schema, true);
        assert!(same(&want, &got));
        assert!(!got.text["title"].document_frequencies.is_empty());
        // Removing a subset, a second batch added on top, and removing more than was added
        // (saturating) all agree with one-at-a-time.
        for (add, range) in [
            (false, 100..900),
            (true, 0..700),
            (false, 0..1500),
            (false, 0..1500),
        ] {
            for doc in &docs[range.clone()] {
                adjust_reference(&mut want, doc, &schema, add);
            }
            adjust_batch(&mut got, &refs[range], &schema, add);
            assert!(same(&want, &got), "add={add}");
        }
    }
    /// The corpus statistics a flush takes from its segment builds' tokens are the statistics a
    /// separate tokenizing pass over the same documents makes: through several segments, with
    /// missing, null, empty, array, and non-string values and a field no document has.
    #[test]
    fn statistics_from_segment_builds_match_a_tokenizing_pass() {
        let schema: Schema = serde_json::from_value(serde_json::json!({
            "title":{"type":"string","full_text_search":true},
            "tags":{"type":"[]string","full_text_search":true},
            "body":{"type":"string","full_text_search":{"stemming":true}},
            "absent":{"type":"string","full_text_search":true},
            "n":{"type":"uint"}
        }))
        .unwrap();
        let words = [
            "red",
            "fox",
            "jumps",
            "over",
            "the",
            "lazy",
            "dog",
            "Foxes",
            "running",
            "dogs",
            "a",
            "x1",
            "café",
            "Zebra",
            "well-known",
            "e-mail",
        ];
        let mut seed = 11u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        let sentence = |n: usize, next: &mut dyn FnMut() -> usize| {
            (0..n)
                .map(|_| words[next() % words.len()])
                .collect::<Vec<_>>()
                .join(" ")
        };
        let docs: Vec<Document> = (0..1500)
            .map(|i| {
                let mut v = serde_json::json!({"n": i});
                if i % 13 == 0 {
                    v["title"] = serde_json::json!(42);
                } else if i % 7 != 0 {
                    v["title"] = sentence(next() % 6, &mut next).into();
                }
                if i % 5 == 0 {
                    v["tags"] = serde_json::json!([sentence(2, &mut next), sentence(0, &mut next)]);
                }
                if i % 11 == 0 {
                    v["body"] = serde_json::Value::Null;
                } else if i % 3 == 0 {
                    v["body"] = sentence(next() % 30, &mut next).into();
                }
                serde_json::from_value(v).unwrap()
            })
            .collect();
        let mut want = NamespaceStats::default();
        for doc in &docs {
            adjust_reference(&mut want, doc, &schema, true);
        }
        let counts = crate::segment::TextCounts::default();
        let mut rest = &docs[..];
        for size in [400, 1, 599, 500] {
            let (part, tail) = rest.split_at(size);
            rest = tail;
            for (name, config) in &schema {
                let Some(params) = config.text_config() else {
                    continue;
                };
                let values = part
                    .iter()
                    .map(|d| d.get(name).filter(|v| !v.is_null()).cloned())
                    .collect();
                let (_, field) = crate::segment::build_text(values, params, true).unwrap();
                counts.add(name, field.unwrap());
            }
        }
        let mut got = NamespaceStats::default();
        counts.apply(&mut got);
        assert!(same(&want, &got));
        assert!(!got.text["title"].document_frequencies.is_empty());
        assert!(
            !got.text.contains_key("absent"),
            "a field with no documents adds nothing"
        );
    }
    #[tokio::test]
    async fn immutable_corpus_statistics_are_shared_between_queries() {
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let schema: Schema = serde_json::from_value(serde_json::json!({
            "text":{"type":"string","full_text_search":true}
        }))
        .unwrap();
        let mut stats = NamespaceStats::default();
        adjust(
            &mut stats,
            &serde_json::from_value(serde_json::json!({"text":"red fox"})).unwrap(),
            &schema,
            true,
        );
        let state = NamespaceState {
            schema,
            corpus: checkpoint_corpus(&stats),
            stats: stats.into(),
            ..Default::default()
        };
        let first = global_stats(&store, &state, &QueryTerms::new())
            .await
            .unwrap();
        let second = global_stats(&store, &state, &QueryTerms::new())
            .await
            .unwrap();
        assert!(std::sync::Arc::ptr_eq(&first.corpus, &second.corpus));
        assert_eq!(first.corpus["text"].total_docs, 1);
        assert_eq!(first.corpus["text"].document_frequencies["fox"], 1);
    }
    #[tokio::test]
    async fn out_of_line_text_statistics_round_trip_and_restrict_to_query_terms() {
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let mut text = TextMap::new();
        let mut field = TextStats {
            documents: 3,
            total_length: 9,
            ..Default::default()
        };
        // 10,000 terms span three chunks.
        for i in 0..10_000u64 {
            field.document_frequencies.insert(format!("t{i:05}"), i + 1);
        }
        text.insert("text".into(), field);
        let (bytes, index) = encode_text_stats(&text).unwrap();
        assert_eq!(index.fields["text"].chunks.len(), 3);
        let mut file = segment::put_file(&store, "ns/t/segments/text-stats-x.bfs".into(), bytes, 0)
            .await
            .unwrap();
        file.stats_index = Some(index);
        let state = NamespaceState {
            text_stats: Some(file.clone().into()),
            ..Default::default()
        };
        assert_eq!(
            full_stats(&store, &state).await.unwrap().text["text"].document_frequencies,
            text["text"].document_frequencies
        );
        let terms = QueryTerms::from([(
            "text".into(),
            BTreeSet::from([
                "t00007".into(),
                "t05000".into(),
                "t09999".into(),
                "nope".into(),
            ]),
        )]);
        let corpus = checkpoint_corpus_of(&store, &state, &terms).await.unwrap();
        assert_eq!(corpus["text"].total_docs, 3);
        assert_eq!(corpus["text"].average_doc_length, 3.0);
        assert_eq!(corpus["text"].document_frequencies.len(), 3);
        assert_eq!(corpus["text"].document_frequencies["t05000"], 5001);
        assert_eq!(corpus["text"].document_frequencies["t09999"], 10_000);
    }
    #[test]
    fn streamed_statistics_merge_equals_the_in_memory_update() {
        // 3 chunks, then enough chunks (about 73) to span several merge windows.
        for terms in [10_000u64, 300_000] {
            streamed_merge_of(terms);
        }
    }
    fn streamed_merge_of(terms: u64) {
        let mut base = TextMap::new();
        let mut field = TextStats {
            documents: 100,
            total_length: 900,
            ..Default::default()
        };
        for i in 0..terms {
            field
                .document_frequencies
                .insert(format!("t{:05}", i * 2), (i % 7) + 1);
        }
        base.insert("text".into(), field);
        base.insert("title".into(), TextStats::default());
        let (bytes, index) = encode_text_stats(&base).unwrap();
        let mut added = TextMap::new();
        let mut removed = TextMap::new();
        let mut add = TextStats {
            documents: 5,
            total_length: 40,
            ..Default::default()
        };
        let mut rem = TextStats {
            documents: 2,
            total_length: 10,
            ..Default::default()
        };
        // New terms before, inside, and after the old range; bumps; and removals that hit zero.
        for t in [
            "a", "t00001", "t00003", "t05001", "t19999", "t99999", "zzz", "t00000", "t00004",
        ] {
            *add.document_frequencies.entry(t.to_string()).or_default() += 1;
        }
        for t in ["t00002", "t00004", "t00006", "t19998", "unknown"] {
            *rem.document_frequencies.entry(t.to_string()).or_default() += 9;
        }
        added.insert("text".into(), add.clone());
        removed.insert("text".into(), rem.clone());
        // A field that appears only in the batch.
        added.insert("body".into(), add.clone());
        let mut expected = base.clone();
        for (name, a) in &added {
            let f = expected.entry(name.clone()).or_default();
            f.documents += a.documents;
            f.total_length += a.total_length;
            for (t, d) in &a.document_frequencies {
                *f.document_frequencies.entry(t.clone()).or_default() += d;
            }
        }
        for (name, r) in &removed {
            let f = expected.get_mut(name).unwrap();
            f.documents -= r.documents;
            f.total_length -= r.total_length;
            for (t, d) in &r.document_frequencies {
                if let Some(c) = f.document_frequencies.get_mut(t) {
                    *c = c.saturating_sub(*d);
                    if *c == 0 {
                        f.document_frequencies.remove(t);
                    }
                }
            }
        }
        let (merged, merged_index) = merge_text_stats(&bytes, &index, &added, &removed).unwrap();
        let (want, want_index) = encode_text_stats(&expected).unwrap();
        assert_eq!(merged, want);
        assert_eq!(
            serde_json::to_string(&merged_index).unwrap(),
            serde_json::to_string(&want_index).unwrap()
        );
    }
}
