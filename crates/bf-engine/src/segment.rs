//! Immutable column blocks, ID dictionaries, filter bitmaps, and live generations.
use crate::{filter, read_cache, storage_error};
use bf_storage::{CreateResult, Storage};
use bf_types::{ApiError, AttributeType, Document, Filter, Id, Schema};
use bf_wal::{Segment, SegmentFile};
use bytes::Bytes;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{collections::BTreeMap, io, ops::Range, sync::Arc};

#[path = "segment_upgrade.rs"]
pub(crate) mod upgrade;

#[path = "segment_id_filter.rs"]
mod id_predicate;

const MAGIC: &[u8; 8] = b"BFSEG001";
const FOOTER: usize = 32;
const BLOCK_ROWS: usize = 256;

#[cfg(test)]
#[path = "segment_prefetch_tests.rs"]
mod prefetch_tests;

#[derive(Clone, Serialize, Deserialize)]
struct Block {
    offset: u64,
    length: u64,
    crc: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    uncompressed_length: Option<usize>,
}
#[derive(Clone, Serialize, Deserialize)]
struct Column {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    compressed: bool,
    blocks: Vec<Block>,
    /// Vector blocks use native f16/f32 little-endian elements, separate from attributes.
    vector: Option<(usize, bool)>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    vector_i8: bool,
}
#[derive(Default, Serialize, Deserialize)]
struct Directory {
    #[serde(skip)]
    version: u32,
    /// Dense attributes live in ANN objects: dimensions, f16, and i8, respectively.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    vectors: BTreeMap<String, (usize, bool, bool)>,
    columns: BTreeMap<String, Column>,
}

/// A small adapter keeps storage/cache range semantics out of the on-disk formats.
#[derive(Clone)]
pub(crate) struct ObjectReader {
    pub store: Storage,
    /// Object key and sizes for range reads and cache lookup. `stats_index` and `text_header`
    /// are always `None` here. Read those indexes from the original manifest entry.
    pub file: SegmentFile,
    prefetched: Option<(u64, Bytes)>,
    /// One-pass scans (compaction, recluster) read through the caches without filling them.
    bypass: bool,
}
impl ObjectReader {
    pub fn new(store: &Storage, file: &SegmentFile) -> Self {
        Self {
            store: store.clone(),
            file: SegmentFile {
                key: file.key.clone(),
                size: file.size,
                metadata_len: file.metadata_len,
                stats_index: None,
                text_header: None,
            },
            prefetched: None,
            bypass: false,
        }
    }
    /// Read through the block caches without admitting what this reader fetches.
    pub fn bypass_cache(mut self) -> Self {
        self.bypass = true;
        self
    }
    fn range_reader(&self) -> io::Result<bf_storage::RangeReader> {
        let reader = self
            .store
            .range_reader_with_length(&self.file.key, self.file.size, true)
            .map_err(io::Error::other)?;
        let reader = if self.file.key.ends_with(".bft") {
            reader.text_blocks()
        } else {
            reader
        };
        Ok(if read_cache::warming_disk() {
            reader.warm_disk()
        } else if self.bypass || !read_cache::admitting() {
            reader.bypass_cache()
        } else {
            reader
        })
    }
    pub async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        if let Some((start, bytes)) = &self.prefetched
            && range.start >= *start
            && range.end <= *start + bytes.len() as u64
            && range.start <= range.end
        {
            return Ok(bytes.slice((range.start - start) as usize..(range.end - start) as usize));
        }
        if !self.bypass
            && let Some(mut bytes) =
                crate::local_ann::read(&self.file.key, std::slice::from_ref(&range))
        {
            return Ok(bytes.remove(0));
        }
        self.range_reader()?
            .read_with_stats(range, &read_cache::stats())
            .await
            .map_err(io::Error::other)
    }
    pub async fn read_batch(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        if !self.bypass
            && let Some(bytes) = crate::local_ann::read(&self.file.key, &ranges)
        {
            return Ok(bytes);
        }
        self.range_reader()?
            .read_batch_with_stats(&ranges, &read_cache::stats())
            .await
            .map_err(io::Error::other)
    }
    /// Read exactly these ranges (merging those at most `gap` bytes apart into reads of at most
    /// `max` bytes) and cache each one whole, not in blocks: a cold leaf scan then fetches
    /// the bytes it uses, not the blocks around them.
    pub async fn read_batch_exact(
        &self,
        ranges: Vec<Range<u64>>,
        gap: u64,
        max: u64,
    ) -> io::Result<Vec<Bytes>> {
        if !self.bypass
            && let Some(bytes) = crate::local_ann::read(&self.file.key, &ranges)
        {
            return Ok(bytes);
        }
        self.range_reader()?
            .read_exact_batch_with_stats(&ranges, gap, max, &read_cache::stats())
            .await
            .map_err(io::Error::other)
    }
    /// One range, read exactly and cached whole (see [`Self::read_batch_exact`]): a header or a
    /// footer whose size is known, where a block read would fetch the bytes around it.
    pub async fn read_exact(&self, range: Range<u64>) -> io::Result<Bytes> {
        if range.is_empty() {
            return Ok(Bytes::new());
        }
        let mut got = self
            .read_batch_exact(std::iter::once(range).collect(), 0, u64::MAX)
            .await?;
        got.pop().ok_or_else(|| io::Error::other("empty read"))
    }
    /// Read small ranges scattered over the object (document column blocks) through small cache
    /// blocks, so a miss fetches `BF_SPARSE_BLOCK_BYTES` (default 16 KiB) instead of a full
    /// block, and the cache holds those blocks without the megabyte around each one.
    pub async fn read_batch_sparse(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        static BLOCK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let block = *BLOCK.get_or_init(|| {
            std::env::var("BF_SPARSE_BLOCK_BYTES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(bf_storage::SPARSE_BLOCK_BYTES)
        });
        self.read_batch_shaped(ranges, |reader| reader.sparse(block))
            .await
    }
    /// Read rows of `unit` bytes each (a rerank's full-precision vectors), scattered over the
    /// object, in cache blocks the size of a row (see [`bf_storage::RangeReader::rows`]). The
    /// 16 KiB sparse blocks held eight 2 KiB rows' worth of bytes for each row a rerank read.
    pub async fn read_batch_rows(
        &self,
        ranges: Vec<Range<u64>>,
        unit: usize,
    ) -> io::Result<Vec<Bytes>> {
        self.read_batch_shaped(ranges, |reader| reader.rows(unit))
            .await
    }
    async fn read_batch_shaped(
        &self,
        ranges: Vec<Range<u64>>,
        shape: impl FnOnce(bf_storage::RangeReader) -> bf_storage::RangeReader,
    ) -> io::Result<Vec<Bytes>> {
        if !self.bypass
            && let Some(bytes) = crate::local_ann::read(&self.file.key, &ranges)
        {
            return Ok(bytes);
        }
        shape(self.range_reader()?)
            .read_batch_with_stats(&ranges, &read_cache::stats())
            .await
            .map_err(io::Error::other)
    }
}

pub(crate) async fn vector_index(
    store: &Storage,
    file: &SegmentFile,
) -> Result<Arc<bf_vector::Index<ObjectReader>>, ApiError> {
    if let Some(index) = read_cache::get(&file.key, file.metadata_len) {
        return Ok(index);
    }
    let index =
        bf_vector::Index::open_with_metadata_len(ObjectReader::new(store, file), file.metadata_len)
            .await
            .map_err(index_error)?;
    // Resident bytes of the decoded centroids, row sets, and checksums.
    let resident = index.resident_bytes();
    Ok(read_cache::insert(&file.key, resident, index))
}

/// The whole object, read through the block cache.
pub(crate) async fn read_whole(store: &Storage, file: &SegmentFile) -> Result<Bytes, ApiError> {
    ObjectReader::new(store, file)
        .read(0..file.size)
        .await
        .map_err(index_error)
}

/// A whole object read once through the block caches without filling them.
pub(crate) async fn read_whole_uncached(
    store: &Storage,
    file: &SegmentFile,
) -> Result<Bytes, ApiError> {
    ObjectReader::new(store, file)
        .bypass_cache()
        .read(0..file.size)
        .await
        .map_err(index_error)
}

/// Independent byte ranges of an object, in one batch through the block cache.
pub(crate) async fn read_ranges(
    store: &Storage,
    file: &SegmentFile,
    ranges: Vec<Range<u64>>,
) -> io::Result<Vec<Bytes>> {
    ObjectReader::new(store, file).read_batch(ranges).await
}

/// Read and cache a docs file's column directory, so hydration needs only the data blocks.
pub(crate) async fn warm_docs(store: &Storage, segment: &Segment) {
    if let Some(file) = segment.files.get("docs") {
        let _ = directory(&ObjectReader::new(store, file)).await;
    }
}

pub(crate) async fn text_index(
    store: &Storage,
    file: &SegmentFile,
) -> Result<Arc<bf_text::SegmentReader>, ApiError> {
    if let Some(index) = read_cache::get(&file.key, file.metadata_len) {
        return Ok(index);
    }
    let mut reader = ObjectReader::new(store, file);
    if file.metadata_len > file.size {
        return Err(corrupt());
    }
    if let Some(header) = &file.text_header {
        // The manifest carries the footer and dictionary index: no read until a query needs data.
        let header = text_header_of(header)?;
        let index = bf_text::SegmentReader::open_with_header(Arc::new(reader), &header)
            .map_err(index_error)?;
        let resident = index.resident_bytes() + 16384;
        let index = read_cache::insert(&file.key, resident, index);
        return Ok(charge_memo(&file.key, resident, index));
    }
    let start = file.size.saturating_sub(file.metadata_len.max(65536));
    let bytes = reader.read(start..file.size).await.map_err(index_error)?;
    reader.prefetched = Some((start, bytes));
    let index = bf_text::SegmentReader::open(Arc::new(reader))
        .await
        .map_err(index_error)?;
    // The retained encoded buffer (the dictionary borrows it) plus the decoded directory.
    let resident = file.metadata_len.max(65536) + index.resident_bytes();
    let index = read_cache::insert(&file.key, resident, index);
    Ok(charge_memo(&file.key, resident, index))
}

/// Make a cached reader's decoded-posting memo pay its actual size into the decoded cache. Each
/// pool may hold up to a thirty-second of the general budget (8 to 64 MiB), so a few readers
/// cannot crowd out the rest.
fn charge_memo(
    key: &str,
    base: u64,
    index: Arc<bf_text::SegmentReader>,
) -> Arc<bf_text::SegmentReader> {
    if let Some(cache) = read_cache::context().map(|c| c.cache) {
        let limit = (read_cache::capacity() / 32).clamp(8 << 20, 64 << 20) as usize;
        let (key, ptr) = (key.to_owned(), Arc::as_ptr(&index) as usize);
        index.set_memo_charge(
            limit,
            Arc::new(move |memo| {
                cache.recharge::<bf_text::SegmentReader>(&key, ptr, base + memo);
            }),
        );
    }
    index
}

fn text_header_of(header: &bf_wal::TextHeaderRef) -> Result<bf_text::TextHeader, ApiError> {
    if !header.footer.len().is_multiple_of(2) || !header.footer.is_ascii() {
        return Err(corrupt());
    }
    Ok(bf_text::TextHeader {
        footer: (0..header.footer.len() / 2)
            .map(|i| {
                u8::from_str_radix(&header.footer[2 * i..2 * i + 2], 16).map_err(|_| corrupt())
            })
            .collect::<Result<_, _>>()?,
        chunks: header
            .chunks
            .iter()
            .map(|(first, o, l, c)| (first.clone().into_bytes(), *o, *l, *c))
            .collect(),
    })
}

pub(crate) fn corrupt() -> ApiError {
    ApiError::new(500, "stored segment is corrupt or unsupported")
}
pub(crate) fn index_error(e: impl std::fmt::Display) -> ApiError {
    tracing::error!(error=%e, "segment operation failed");
    ApiError::new(503, "segment is unavailable or corrupt")
}
fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, ApiError> {
    serde_json::to_vec(value).map_err(index_error)
}
fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, ApiError> {
    serde_json::from_slice(bytes).map_err(index_error)
}
fn block(body: &mut Vec<u8>, bytes: &[u8]) -> Block {
    let b = Block {
        offset: body.len() as u64,
        length: bytes.len() as u64,
        crc: crc32fast::hash(bytes),
        uncompressed_length: None,
    };
    body.extend_from_slice(bytes);
    b
}

/// Run CPU work that borrows from the caller (so it cannot go to `spawn_blocking`) and fans out
/// on the Rayon pool, without parking the async executor: on a multi-threaded runtime the
/// worker hands its other tasks off first. A segment build is one future, so serial CPU steps
/// inside it would otherwise leave every other core idle (Round W13 measured 29 s of it in
/// the NQ load).
pub(crate) fn parallel<R>(work: impl FnOnce() -> R) -> R {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

/// One encoded block and, for a compressed one, its uncompressed length.
type EncodedBlock = (Vec<u8>, Option<usize>);

/// Document-v2 keeps dense-vector shape metadata, but no vector payload. Every string column
/// is zstd level 3, independently per 256-row block; checksums cover the compressed bytes.
/// Blocks encode and compress across the Rayon pool and are appended in order.
fn encode_documents(schema: &Schema, rows: &[&Document]) -> Result<(Vec<u8>, u64), ApiError> {
    let mut body = Vec::new();
    let mut dir = Directory::default();
    for (name, config) in schema {
        if let Some((dims, dtype)) = dense_type(config) {
            dir.vectors.insert(
                name.clone(),
                (
                    dims,
                    dtype == bf_vector::VectorType::F16,
                    dtype == bf_vector::VectorType::I8,
                ),
            );
            continue;
        }
        let compressed = matches!(
            config.data_type,
            Some(
                AttributeType::Scalar(bf_types::ScalarType::String)
                    | AttributeType::Array(bf_types::ScalarType::String)
            )
        );
        use rayon::prelude::*;
        let encoded: Vec<Result<EncodedBlock, ApiError>> = rows
            .par_chunks(BLOCK_ROWS)
            .map(|chunk| {
                let data = encode(&chunk.iter().map(|d| d.get(name)).collect::<Vec<_>>())?;
                if compressed {
                    let packed = zstd::bulk::compress(&data, 3).map_err(index_error)?;
                    Ok((packed, Some(data.len())))
                } else {
                    Ok((data, None))
                }
            })
            .collect();
        let mut blocks = Vec::with_capacity(encoded.len());
        for result in encoded {
            let (bytes, uncompressed) = result?;
            let mut b = block(&mut body, &bytes);
            b.uncompressed_length = uncompressed;
            blocks.push(b);
        }
        dir.columns.insert(
            name.clone(),
            Column {
                blocks,
                vector: None,
                vector_i8: false,
                compressed,
            },
        );
    }
    finish_version(body, &dir, 2)
}

fn decode_column(data: &[u8], col: &Column, b: &Block) -> Result<Vec<Option<Value>>, ApiError> {
    if col.compressed {
        let length = b.uncompressed_length.ok_or_else(corrupt)?;
        let bytes = zstd::bulk::decompress(data, length).map_err(index_error)?;
        if bytes.len() != length {
            return Err(corrupt());
        }
        decode(&bytes)
    } else {
        decode(data)
    }
}
/// Maintenance scans need only a few rows of each compressed JSON block. Skip the other
/// values while parsing, rather than allocating hundreds of strings for each requested row.
fn decode_selected_column(
    data: &[u8],
    col: &Column,
    b: &Block,
    first: u32,
    count: usize,
    rows: &RoaringBitmap,
) -> Result<Vec<(u32, Value)>, ApiError> {
    struct Selected<'a> {
        first: u32,
        count: usize,
        rows: &'a RoaringBitmap,
    }
    impl<'de> serde::de::Visitor<'de> for Selected<'_> {
        type Value = Vec<(u32, Value)>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a document column with {} values", self.count)
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut found = Vec::new();
            for i in 0..self.count {
                if self.rows.contains(self.first + i as u32) {
                    let value = seq
                        .next_element::<Option<Value>>()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                    if let Some(value) = value {
                        found.push((self.first + i as u32, value));
                    }
                } else if seq.next_element::<serde::de::IgnoredAny>()?.is_none() {
                    return Err(serde::de::Error::invalid_length(i, &self));
                }
            }
            if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                return Err(serde::de::Error::invalid_length(self.count + 1, &self));
            }
            Ok(found)
        }
    }
    let unpacked;
    let data = if col.compressed {
        let length = b.uncompressed_length.ok_or_else(corrupt)?;
        unpacked = zstd::bulk::decompress(data, length).map_err(index_error)?;
        if unpacked.len() != length {
            return Err(corrupt());
        }
        unpacked.as_slice()
    } else {
        data
    };
    let mut decoder = serde_json::Deserializer::from_slice(data);
    let found = serde::Deserializer::deserialize_seq(&mut decoder, Selected { first, count, rows })
        .map_err(index_error)?;
    decoder.end().map_err(index_error)?;
    Ok(found)
}
fn finish(body: Vec<u8>, directory: &Directory) -> Result<(Vec<u8>, u64), ApiError> {
    finish_version(body, directory, 1)
}
fn finish_version(
    mut body: Vec<u8>,
    directory: &Directory,
    version: u32,
) -> Result<(Vec<u8>, u64), ApiError> {
    let dir = encode(directory)?;
    let mut footer = Vec::with_capacity(FOOTER);
    footer.extend_from_slice(MAGIC);
    footer.extend_from_slice(&version.to_le_bytes());
    footer.extend_from_slice(&(body.len() as u64).to_le_bytes());
    footer.extend_from_slice(&(dir.len() as u32).to_le_bytes());
    footer.extend_from_slice(&crc32fast::hash(&dir).to_le_bytes());
    footer.extend_from_slice(&crc32fast::hash(&footer).to_le_bytes());
    let meta = (dir.len() + FOOTER) as u64;
    body.extend_from_slice(&dir);
    body.extend_from_slice(&footer);
    Ok((body, meta))
}
async fn directory(reader: &ObjectReader) -> Result<Arc<Directory>, ApiError> {
    if let Some(dir) = read_cache::get(&reader.file.key, reader.file.metadata_len) {
        return Ok(dir);
    }
    let size = reader.file.size;
    let start = size.saturating_sub(reader.file.metadata_len.max(65536));
    let bytes = reader.read(start..size).await.map_err(index_error)?;
    let dir = decode_directory(reader, &bytes, start)?;
    Ok(read_cache::insert(
        &reader.file.key,
        reader.file.metadata_len.max(65536).saturating_mul(16),
        dir,
    ))
}
fn decode_directory(
    reader: &ObjectReader,
    bytes: &[u8],
    start: u64,
) -> Result<Directory, ApiError> {
    let size = reader.file.size;
    if size < FOOTER as u64 || reader.file.metadata_len > size {
        return Err(corrupt());
    }
    let footer = &bytes[bytes.len() - FOOTER..];
    if &footer[..8] != MAGIC
        || !matches!(u32::from_le_bytes(footer[8..12].try_into().unwrap()), 1 | 2)
        || crc32fast::hash(&footer[..28]) != u32::from_le_bytes(footer[28..32].try_into().unwrap())
    {
        return Err(corrupt());
    }
    let offset = u64::from_le_bytes(footer[12..20].try_into().unwrap());
    let length = u32::from_le_bytes(footer[20..24].try_into().unwrap()) as u64;
    if offset.checked_add(length) != Some(size - FOOTER as u64) || offset < start {
        return Err(corrupt());
    }
    let data = &bytes[(offset - start) as usize..bytes.len() - FOOTER];
    if crc32fast::hash(data) != u32::from_le_bytes(footer[24..28].try_into().unwrap()) {
        return Err(corrupt());
    }
    let mut dir: Directory = decode(data)?;
    dir.version = u32::from_le_bytes(footer[8..12].try_into().unwrap());
    if dir.vectors.iter().any(|(name, (dims, f16, i8))| {
        *dims == 0 || *dims > 65536 || (*f16 && *i8) || dir.columns.contains_key(name)
    }) || (dir.version == 2 && dir.columns.values().any(|c| c.vector.is_some()))
    {
        return Err(corrupt());
    }
    for col in dir.columns.values() {
        for b in &col.blocks {
            if b.offset
                .checked_add(b.length)
                .is_none_or(|end| end > offset)
            {
                return Err(corrupt());
            }
        }
    }
    Ok(dir)
}
async fn read_block(reader: &ObjectReader, b: &Block) -> Result<Bytes, ApiError> {
    let data = reader
        .read(b.offset..b.offset + b.length)
        .await
        .map_err(index_error)?;
    if crc32fast::hash(&data) != b.crc {
        return Err(corrupt());
    }
    Ok(data)
}
pub(crate) async fn put_file(
    store: &Storage,
    key: String,
    bytes: Vec<u8>,
    metadata_len: u64,
) -> Result<SegmentFile, ApiError> {
    put_bytes(store, key, bytes.into(), metadata_len).await
}
/// [`put_file`] for bytes the caller keeps a handle on.
pub(crate) async fn put_bytes(
    store: &Storage,
    key: String,
    bytes: bytes::Bytes,
    metadata_len: u64,
) -> Result<SegmentFile, ApiError> {
    let file = SegmentFile {
        stats_index: None,
        text_header: None,
        key,
        size: bytes.len() as u64,
        metadata_len,
    };
    if store
        .create_unique(&file.key, bytes)
        .await
        .map_err(storage_error)?
        == CreateResult::Conflict
    {
        return Err(corrupt());
    }
    Ok(file)
}
pub(crate) async fn put_value<T: Serialize>(
    store: &Storage,
    key: String,
    value: &T,
) -> Result<SegmentFile, ApiError> {
    put_value_bytes(store, key, &encode(value)?).await
}
/// [`put_value`] for bytes the caller has already encoded.
pub(crate) async fn put_value_bytes(
    store: &Storage,
    key: String,
    value: &[u8],
) -> Result<SegmentFile, ApiError> {
    let mut body = vec![];
    let b = block(&mut body, value);
    let dir = Directory {
        columns: BTreeMap::from([(
            "value".into(),
            Column {
                compressed: false,
                blocks: vec![b],
                vector: None,
                vector_i8: false,
            },
        )]),
        ..Default::default()
    };
    let (bytes, meta) = finish(body, &dir)?;
    put_file(store, key, bytes, meta).await
}
pub(crate) async fn get_value<T: DeserializeOwned + Send + Sync + 'static>(
    store: &Storage,
    file: &SegmentFile,
) -> Result<Arc<T>, ApiError> {
    let bytes = file.size.saturating_mul(16);
    get_value_weighed(store, file, decode::<T>, move |_| bytes).await
}
/// [`get_value`] with its own decoder, and the decoded value's resident size as its cache charge.
pub(crate) async fn get_value_weighed<T: Send + Sync + 'static>(
    store: &Storage,
    file: &SegmentFile,
    decode: fn(&[u8]) -> Result<T, ApiError>,
    weigh: impl FnOnce(&T) -> u64 + Send + 'static,
) -> Result<Arc<T>, ApiError> {
    if let Some(value) = read_cache::get(&file.key, file.size) {
        return Ok(value);
    }
    let mut reader = ObjectReader::new(store, file);
    let bytes = reader.read(0..file.size).await.map_err(index_error)?;
    let dir = decode_directory(&reader, &bytes, 0)?;
    reader.prefetched = Some((0, bytes));
    let b = dir
        .columns
        .get("value")
        .and_then(|c| c.blocks.first())
        .ok_or_else(corrupt)?;
    let data = read_block(&reader, b).await?;
    // Decode and weigh on the worker: weighing walks every entry of a large index.
    let (value, bytes) = crate::ann_dir::on_worker(async move {
        let value = decode(&data)?;
        let bytes = weigh(&value);
        Ok::<_, ApiError>((value, bytes))
    })
    .await?;
    Ok(read_cache::insert(&file.key, bytes, value))
}

/// A segment's trigram index: one pass over the file notes where each bitmap sits, and a query
/// reads the few bitmaps it needs, which the cached entry keeps and charges as they arrive.
pub(crate) async fn trigram_index(
    store: &Storage,
    file: &SegmentFile,
) -> Result<Arc<crate::pattern::Trigrams>, ApiError> {
    use crate::pattern::Trigrams;
    if let Some(index) = read_cache::get::<Trigrams>(&file.key, file.size) {
        return Ok(index);
    }
    let reader = ObjectReader::new(store, file);
    // The directory and footer are `metadata_len` bytes; a manifest that lacks it gets the guess
    // the other index readers use.
    let meta = if file.metadata_len >= FOOTER as u64 {
        file.metadata_len
    } else {
        65536
    };
    let tail = file.size.saturating_sub(meta);
    let head_len = crate::pattern::HEAD_GUESS.min(tail);
    // The directory (the tail) and the start of the block (the stored value begins the file)
    // are read together, then each side's header, then only the bitmaps a query needs: a cold
    // open reads the keys, not the file.
    let (tail_bytes, head) = tokio::join!(
        reader.read_exact(tail..file.size),
        reader.read_exact(0..head_len)
    );
    let tail_bytes = tail_bytes.map_err(index_error)?;
    let head = head.map_err(index_error)?;
    let dir = decode_directory(&reader, &tail_bytes, tail)?;
    let b = dir
        .columns
        .get("value")
        .and_then(|c| c.blocks.first())
        .ok_or_else(corrupt)?;
    let ranged = if b.offset == 0 && b.length >= head_len {
        crate::pattern::Trigrams::open_ranged(file, &reader, b.offset, b.length, head).await?
    } else {
        None
    };
    let index = match ranged {
        Some(index) => index,
        None => {
            // Legacy JSON, or a layout this did not expect: read the block whole, as before.
            let data = read_block(&reader, b).await?;
            let (file_ref, offset) = (file.clone(), b.offset);
            crate::ann_dir::on_worker(
                async move { Trigrams::open(&data, Some((file_ref, offset))) },
            )
            .await?
        }
    };
    let resident = index.resident_bytes();
    let index = read_cache::insert(&file.key, resident, index);
    if let Some(cache) = read_cache::context().map(|c| c.cache) {
        // Weak: the cache holds the entry, which holds this callback.
        let cache = Arc::downgrade(&cache);
        let (key, ptr) = (file.key.clone(), Arc::as_ptr(&index) as usize);
        index.charge_with(Box::new(move |bytes| {
            cache
                .upgrade()
                .is_some_and(|cache| cache.recharge::<Trigrams>(&key, ptr, bytes))
        }));
    }
    Ok(index)
}

#[derive(Serialize, Deserialize)]
pub(crate) struct IdIndex {
    ids: Vec<Id>,
}
impl std::ops::Deref for IdIndex {
    type Target = Vec<Id>;
    fn deref(&self) -> &Self::Target {
        &self.ids
    }
}
/// A segment's ID filter: its smallest and largest ID plus a Bloom filter with a false-positive rate
/// low enough (about 1e-5) that a write batch of thousands of IDs rarely has to open any segment's
/// full ID list. It is a small object of its own (3 bytes per row, against about 35 for `ids.bfi`),
/// so a write or publication checks every segment without loading a single ID list.
///
/// Layout: `BFIF0001`, the Bloom's probe count (u8), the length of the JSON `[min, max]` (u32 LE),
/// that JSON, then the bit array.
pub(crate) struct IdFilter {
    min: Id,
    max: Id,
    probes: u8,
    bits: Vec<u8>,
}
const ID_FILTER_MAGIC: &[u8; 8] = b"BFIF0001";
/// 24 bits per ID with 16 probes: a false-positive rate of about 1e-5.
const ID_FILTER_BITS_PER_ID: usize = 24;
const ID_FILTER_PROBES: u8 = 16;
/// Two independent 64-bit hashes of an ID (FNV-1a with a splitmix finalizer, then a second round).
pub(crate) fn id_hash(id: &Id) -> (u64, u64) {
    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    let h = match id {
        Id::Uint(n) => mix(*n ^ 0x9e3779b97f4a7c15),
        Id::String(s) => mix(s.bytes().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        }) ^ 0x517cc1b727220a95),
    };
    (h, mix(h ^ 0xd6e8feb86659fd93) | 1)
}
impl IdFilter {
    /// `ids` must be sorted and non-empty.
    pub(crate) fn build(ids: &[Id]) -> Self {
        let nbits = (ids.len() * ID_FILTER_BITS_PER_ID).max(64);
        let mut bits = vec![0u8; nbits.div_ceil(8)];
        let modulus = bits.len() as u64 * 8;
        for id in ids {
            let (h1, h2) = id_hash(id);
            for i in 0..ID_FILTER_PROBES as u64 {
                let bit = h1.wrapping_add(i.wrapping_mul(h2)) % modulus;
                bits[(bit / 8) as usize] |= 1 << (bit % 8);
            }
        }
        Self {
            min: ids.first().cloned().unwrap_or(Id::Uint(0)),
            max: ids.last().cloned().unwrap_or(Id::Uint(0)),
            probes: ID_FILTER_PROBES,
            bits,
        }
    }
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let range = serde_json::to_vec(&(&self.min, &self.max)).expect("IDs serialize");
        let mut out = Vec::with_capacity(13 + range.len() + self.bits.len());
        out.extend_from_slice(ID_FILTER_MAGIC);
        out.push(self.probes);
        out.extend_from_slice(&(range.len() as u32).to_le_bytes());
        out.extend_from_slice(&range);
        out.extend_from_slice(&self.bits);
        out
    }
    pub(crate) fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 13 || &bytes[..8] != ID_FILTER_MAGIC {
            return None;
        }
        let probes = bytes[8];
        let len = u32::from_le_bytes(bytes[9..13].try_into().ok()?) as usize;
        let (min, max): (Id, Id) = serde_json::from_slice(bytes.get(13..13 + len)?).ok()?;
        let bits = bytes.get(13 + len..)?.to_vec();
        (probes > 0 && !bits.is_empty()).then_some(Self {
            min,
            max,
            probes,
            bits,
        })
    }
    fn resident_bytes(&self) -> u64 {
        (self.bits.capacity() + 128) as u64
    }
    /// The wanted IDs this segment might hold: those inside its ID range that pass the Bloom filter.
    fn candidates<S: IdSet>(&self, wanted: &S) -> Vec<Id> {
        let modulus = self.bits.len() as u64 * 8;
        wanted
            .ids_between(&self.min, &self.max)
            .filter(|id| {
                let (h1, h2) = id_hash(id);
                (0..self.probes as u64).all(|i| {
                    let bit = h1.wrapping_add(i.wrapping_mul(h2)) % modulus;
                    self.bits[(bit / 8) as usize] & (1 << (bit % 8)) != 0
                })
            })
            .cloned()
            .collect()
    }
}
/// Read what [`lookup_many`] reads for a tail's IDs: the small ID filter, and the ID list when it is
/// small (a large list is read only when the filter finds a candidate). A speculative warm-up
/// that runs before the tail's IDs are known; failures are ignored.
pub(crate) async fn warm_shadow_check(store: &Storage, segment: &Segment) {
    if segment.consecutive_ids_from.is_some() {
        return;
    }
    let small = segment
        .files
        .get("ids")
        .is_some_and(|f| f.size <= crate::indexed::RANGED_IDS_BYTES);
    let _ = futures::future::join(id_filter(store, segment), async {
        if small {
            let _ = ids(store, segment).await;
        }
    })
    .await;
}
/// The segment's ID filter, or `None` for a segment built before filters existed.
async fn id_filter(store: &Storage, segment: &Segment) -> Result<Option<Arc<IdFilter>>, ApiError> {
    let Some(file) = segment.files.get("idfilter") else {
        return Ok(None);
    };
    let key = format!("idfilter:{}", file.key);
    if let Some(filter) = read_cache::get(&key, file.size) {
        return Ok(Some(filter));
    }
    let bytes = ObjectReader::new(store, file)
        .read(0..file.size)
        .await
        .map_err(index_error)?;
    let filter = IdFilter::from_bytes(&bytes).ok_or_else(corrupt)?;
    let size = filter.resident_bytes();
    Ok(Some(read_cache::insert(&key, size, filter)))
}
/// Build documents and filter dictionaries in sorted global-ID order.
/// Tokenize in parallel (bounded chunks keep memory flat), then feed the builder a chunk at a time
/// in row order (it groups and appends on the same pool).
/// A text file's bytes, metadata length, and header; and, when `counted`, what the file adds to
/// its field's corpus statistics (see [`bf_text::SegmentBuilder::finish_counted`]).
type BuiltText = (
    (Vec<u8>, u64, Option<bf_wal::TextHeaderRef>),
    Option<bf_text::FieldCounts>,
);

pub(crate) fn build_text(
    values: Vec<Option<Value>>,
    params: bf_text::FtsParams,
    counted: bool,
) -> Result<BuiltText, ApiError> {
    use rayon::prelude::*;
    let mut builder = bf_text::SegmentBuilder::with_tokenizer(true, params.tokenizer);
    for chunk in values.chunks(1024) {
        let tokens: Vec<Option<Vec<bf_text::Token>>> = chunk
            .par_iter()
            .map(|value| value.as_ref().map(|v| crate::text::tokens(v, &params)))
            .collect();
        builder.add_documents(&tokens).map_err(index_error)?;
    }
    if counted {
        let (bytes, counts) = builder.finish_counted().map_err(index_error)?;
        Ok((text_file_parts(bytes)?, Some(counts)))
    } else {
        Ok((
            text_file_parts(builder.finish().map_err(index_error)?)?,
            None,
        ))
    }
}

/// The text counts of the segments of one flush, gathered as their builds finish, so the
/// flush's corpus statistics come from the tokens the builds already made.
#[derive(Default)]
pub(crate) struct TextCounts(std::sync::Mutex<BTreeMap<String, Vec<bf_text::FieldCounts>>>);

impl TextCounts {
    pub(crate) fn add(&self, field: &str, counts: bf_text::FieldCounts) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(field.to_string())
            .or_default()
            .push(counts);
    }

    /// Add the gathered counts to `stats`, as counting the same documents there would: a field
    /// with no document adds nothing, and each term's count is summed over the segments.
    pub(crate) fn apply(&self, stats: &mut bf_wal::NamespaceStats) {
        use rayon::prelude::*;
        let gathered = std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()));
        for (name, parts) in gathered {
            let documents: u64 = parts.iter().map(|p| p.documents).sum();
            if documents == 0 {
                continue;
            }
            let field = stats.text.entry(name).or_default();
            field.documents += documents;
            field.total_length += parts.iter().map(|p| p.total_length).sum::<u64>();
            let mut terms: Vec<(String, u64)> = parts
                .into_iter()
                .flat_map(|p| p.terms)
                .map(|(term, n)| (term, u64::from(n)))
                .collect();
            terms.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));
            for (term, n) in terms {
                *field.document_frequencies.entry(term).or_default() += n;
            }
        }
    }
}

fn text_file_parts(
    bytes: Vec<u8>,
) -> Result<(Vec<u8>, u64, Option<bf_wal::TextHeaderRef>), ApiError> {
    // bf-text v1 stores the document-length region offset at footer byte 32.
    let footer = &bytes[bytes.len() - 72..];
    let lengths_offset = u64::from_le_bytes(footer[32..40].try_into().expect("v1 footer"));
    let metadata_len = bytes.len() as u64 - lengths_offset;
    let header = bf_text::text_header(&bytes)
        .map_err(index_error)?
        .map(|h| {
            Ok::<_, ApiError>(bf_wal::TextHeaderRef {
                footer: h.footer.iter().map(|b| format!("{b:02x}")).collect(),
                chunks: h
                    .chunks
                    .into_iter()
                    .map(|(first, o, l, c)| {
                        Ok((String::from_utf8(first).map_err(index_error)?, o, l, c))
                    })
                    .collect::<Result<_, ApiError>>()?,
            })
        })
        .transpose()?;
    Ok((bytes, metadata_len, header))
}

/// Whether a text object needs the current layout or a manifest header.
pub(crate) fn text_needs_upgrade(file: &SegmentFile) -> bool {
    file.text_header
        .as_ref()
        .is_none_or(|h| text_header_of(h).is_ok_and(|h| !h.is_current()))
}

pub(crate) async fn upgrade_text(
    store: &Storage,
    ns: &str,
    seg: &mut Segment,
) -> Result<Option<String>, ApiError> {
    let Some((key, old)) = seg
        .files
        .iter()
        .find(|(key, file)| key.starts_with("fts:") && text_needs_upgrade(file))
        .map(|(k, f)| (k.clone(), f.clone()))
    else {
        return Ok(None);
    };
    let source = ObjectReader::new(store, &old)
        .bypass_cache()
        .read(0..old.size)
        .await
        .map_err(index_error)?
        .to_vec();
    let converted = tokio::task::spawn_blocking(move || bf_text::upgrade_segment(source))
        .await
        .map_err(index_error)?
        .map_err(index_error)?;
    let (bytes, metadata, header) = if let Some(bytes) = converted {
        text_file_parts(bytes)?
    } else {
        // Formats 1–3 lack colocated records. Only these layouts need document tokenization.
        let attribute = key.strip_prefix("fts:").expect("text file");
        let params = seg
            .schema
            .get(attribute)
            .and_then(|s| s.text_config())
            .ok_or_else(corrupt)?;
        let rows = (0..seg.row_count).collect();
        let columns = std::collections::BTreeSet::from([attribute.to_string()]);
        let mut documents = projected_rows_with(store, seg, &rows, Some(&columns), true).await?;
        let values = (0..seg.row_count)
            .map(|row| {
                documents
                    .get_mut(&row)
                    .and_then(|d| d.remove(attribute))
                    .filter(|v| !v.is_null())
            })
            .collect();
        drop(documents);
        tokio::task::spawn_blocking(move || build_text(values, params, false))
            .await
            .map_err(index_error)??
            .0
    };
    // The caller repeats this until no text object is pending. A result that still counts as pending
    // would be uploaded again on every turn, inside one pass that publishes nothing, so refuse it.
    if header
        .as_ref()
        .is_none_or(|h| text_header_of(h).is_ok_and(|h| !h.is_current()))
    {
        return Err(index_error(format!(
            "text upgrade of {key} in segment {} produced a layout that still needs an upgrade",
            seg.id
        )));
    }
    let mut file = put_file(
        store,
        format!(
            "ns/{ns}/segments/{}/fts.{}.bft",
            seg.id,
            uuid::Uuid::new_v4()
        ),
        bytes,
        metadata,
    )
    .await?;
    file.text_header = header;
    seg.files.insert(key, file);
    Ok(Some(old.key))
}

/// One vector attribute's values at the stored precision, for the rows that have one: row
/// positions (ascending, within the segment being built) and their packed little-endian bytes.
pub(crate) struct PackedColumn {
    pub dims: usize,
    pub dtype: bf_vector::VectorType,
    pub rows: Vec<u32>,
    pub data: Vec<u8>,
}
impl PackedColumn {
    pub fn new(dims: usize, dtype: bf_vector::VectorType) -> Self {
        Self {
            dims,
            dtype,
            rows: Vec::new(),
            data: Vec::new(),
        }
    }
    /// Append a vector for row `row` (rows must be pushed in ascending order).
    #[cfg(test)]
    pub fn push(&mut self, row: u32, v: &[f32]) -> Result<(), ApiError> {
        self.dtype
            .pack(v, self.dims, &mut self.data)
            .map_err(index_error)?;
        self.rows.push(row);
        Ok(())
    }
}
/// A distinct value of a filter column, keyed without formatting it. Two values share a key
/// exactly when `Value::to_string` gives the same text (numbers by representation: an unsigned
/// integer, a negative one, or an `f64` by its bits), which is how the column deduplicated
/// before this key existed.
#[derive(Hash, PartialEq, Eq)]
enum FilterKey<'a> {
    Null,
    Bool(bool),
    Unsigned(u64),
    Negative(i64),
    Float(u64),
    Text(&'a str),
    /// Arrays and objects (and any number outside the three forms) by their JSON text.
    Json(String),
}
impl<'a> FilterKey<'a> {
    fn of(value: &'a Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::String(s) => Self::Text(s),
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    Self::Unsigned(u)
                } else if let Some(i) = n.as_i64() {
                    Self::Negative(i)
                } else if let Some(f) = n.as_f64().filter(|_| n.is_f64()) {
                    Self::Float(f.to_bits())
                } else {
                    Self::Json(value.to_string())
                }
            }
            _ => Self::Json(value.to_string()),
        }
    }
}

/// The distinct values of one filter column with the rows holding each, in the column's sort
/// order (values that compare equal, such as `1` and `1.0`, keep their JSON-text order).
fn filter_values(rows: &[&Document], name: &str) -> Vec<(Value, RoaringBitmap)> {
    let mut at: std::collections::HashMap<FilterKey, usize> = std::collections::HashMap::new();
    let mut values: Vec<(Value, RoaringBitmap)> = Vec::new();
    for (row, doc) in rows.iter().enumerate() {
        let value = doc.get(name).unwrap_or(&Value::Null);
        let i = *at.entry(FilterKey::of(value)).or_insert_with(|| {
            values.push((value.clone(), RoaringBitmap::new()));
            values.len() - 1
        });
        values[i].1.insert(row as u32);
    }
    values.sort_by(|a, b| {
        filter::compare(&a.0, &b.0).then_with(|| a.0.to_string().cmp(&b.0.to_string()))
    });
    values
}

/// Pack attribute `name` of `rows` into a column, decoding rows in parallel (a row's vector
/// arrives as base64 or a JSON array, and decoding it is most of the cost). Every worker writes
/// its rows straight into their place in one buffer, so the column is never held twice, and the
/// first failing row's error is the one returned, as in a serial loop.
fn pack_documents(
    rows: &[&Document],
    name: &str,
    dims: usize,
    dtype: bf_vector::VectorType,
) -> Result<PackedColumn, ApiError> {
    use rayon::prelude::*;
    const CHUNK: usize = 256;
    let width = dims * dtype.width();
    let present: Vec<Vec<u32>> = rows
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(c, chunk)| {
            (0..chunk.len())
                .filter(|&i| chunk[i].get(name).is_some_and(|v| !v.is_null()))
                .map(|i| (c * CHUNK + i) as u32)
                .collect()
        })
        .collect();
    let mut data = vec![0u8; present.iter().map(Vec::len).sum::<usize>() * width];
    let mut slots = Vec::with_capacity(present.len());
    let mut rest = data.as_mut_slice();
    for part in &present {
        let (slot, tail) = rest.split_at_mut(part.len() * width);
        slots.push(slot);
        rest = tail;
    }
    let results: Vec<Result<(), ApiError>> = present
        .par_iter()
        .zip(slots)
        .map(|(part, slot)| {
            let mut scratch = Vec::with_capacity(width);
            for (k, &row) in part.iter().enumerate() {
                let value = rows[row as usize].get(name).ok_or_else(corrupt)?;
                scratch.clear();
                dtype
                    .pack(&bf_types::decode_vector(value)?, dims, &mut scratch)
                    .map_err(index_error)?;
                slot[k * width..(k + 1) * width].copy_from_slice(&scratch);
            }
            Ok(())
        })
        .collect();
    for result in results {
        result?;
    }
    Ok(PackedColumn {
        dims,
        dtype,
        rows: present.concat(),
        data,
    })
}

/// One deterministic ANN recipe for new segments and restored independent ownership.
pub(crate) fn ann_builder(
    dims: usize,
    metric: bf_vector::Metric,
    dtype: bf_vector::VectorType,
    rows: usize,
) -> Result<bf_vector::IndexBuilder, bf_vector::Error> {
    Ok(bf_vector::IndexBuilder::new(dims, metric)?
        .params(bf_vector::BuildParams {
            clusters: Some(((rows as f64).sqrt().ceil() as usize).max(1)),
            ..Default::default()
        })
        .vector_type(dtype))
}

/// The dimensions and stored precision of a dense vector attribute (None for any other type).
pub(crate) fn dense_type(
    config: &bf_types::AttributeSchema,
) -> Option<(usize, bf_vector::VectorType)> {
    match config.data_type {
        Some(AttributeType::Vector { dimensions, f16 }) => Some((
            dimensions,
            if f16 {
                bf_vector::VectorType::F16
            } else {
                bf_vector::VectorType::F32
            },
        )),
        Some(AttributeType::VectorI8 { dimensions }) => {
            Some((dimensions, bf_vector::VectorType::I8))
        }
        _ => None,
    }
}

/// Build a segment from `docs` (ID order). A vector attribute in `vectors` is taken from there
/// (and `docs` need not carry it); any other is packed from the documents. Vectors stay at their
/// stored precision from here on: the ANN build, which runs on a blocking worker, owns the packed
/// bytes (4 KB per row less than a decoded f32 copy), with no duplicate vector column in the document object.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_with<D: std::borrow::Borrow<Document>>(
    store: &Storage,
    ns: &str,
    schema: &Schema,
    metric: bf_types::DistanceMetric,
    docs: &BTreeMap<Id, D>,
    vectors: BTreeMap<String, PackedColumn>,
    start: u64,
    end: u64,
) -> Result<Segment, ApiError> {
    build_with_delegation(
        store,
        ns,
        schema,
        metric,
        docs,
        vectors,
        start,
        end,
        &Default::default(),
        None,
    )
    .await
}

/// The same segment build, with fully tier-owned vector attributes delegated through lineage.
/// Document shape and filter values remain intact; no replacement ANN index is created. With
/// `counts`, each text file's corpus-statistics counts are added there as its build finishes.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_with_delegation<D: std::borrow::Borrow<Document>>(
    store: &Storage,
    ns: &str,
    schema: &Schema,
    metric: bf_types::DistanceMetric,
    docs: &BTreeMap<Id, D>,
    mut vectors: BTreeMap<String, PackedColumn>,
    start: u64,
    end: u64,
    delegated: &std::collections::BTreeSet<String>,
    counts: Option<&std::sync::Arc<TextCounts>>,
) -> Result<Segment, ApiError> {
    let row_count =
        u32::try_from(docs.len()).map_err(|_| ApiError::bad("segment exceeds u32 rows"))?;
    let id = segment_id();
    let prefix = format!("ns/{ns}/segments/{id}");
    let mut files = BTreeMap::new();
    let t0 = std::time::Instant::now();
    let rows: Vec<&Document> = docs.values().map(|d| d.borrow()).collect();
    crate::ann::task_stage(t0, "seg rows collected", &id);
    for (name, config) in schema {
        if let Some((dims, dtype)) = dense_type(config)
            && !delegated.contains(name)
            && !vectors.contains_key(name)
        {
            vectors.insert(
                name.clone(),
                parallel(|| pack_documents(&rows, name, dims, dtype))?,
            );
        }
    }
    crate::ann::task_stage(t0, "seg vectors packed", &id);
    // Index builds are CPU-bound: start them on blocking workers as soon as a column's blocks
    // are written, so they overlap with document encoding and uploads below.
    let mut ann_jobs = Vec::new();
    for (column, (name, config)) in schema.iter().enumerate() {
        if delegated.contains(name) {
            continue;
        }
        let Some((dimensions, dtype)) = dense_type(config) else {
            continue;
        };
        let packed = vectors.remove(name).ok_or_else(corrupt)?;
        if packed.dims != dimensions || packed.dtype != dtype {
            return Err(corrupt());
        }
        let metric = vector_metric(metric);
        // Leaf clusters: sqrt(rows).
        // The job emits the final `.bfa` object itself, so the repack does not run on the
        // async executor after the join.
        let sid = id.clone();
        let job = tokio::task::spawn_blocking(move || {
            let blob = ann_builder(dimensions, metric, dtype, packed.rows.len())?
                .build_packed(packed.rows, packed.data)?;
            crate::ann::task_stage(t0, "seg ann clustered", &sid);
            bf_vector::Fragment::build_ann(&blob)
        });
        ann_jobs.push((name.clone(), column, job));
    }
    let mut fts_jobs = Vec::new();
    for (column, (name, config)) in schema.iter().enumerate() {
        if let Some(params) = config.text_config() {
            let values: Vec<Option<Value>> = rows
                .iter()
                .map(|row| row.get(name).filter(|v| !v.is_null()).cloned())
                .collect();
            let counted = counts.is_some();
            let job = tokio::task::spawn_blocking(move || build_text(values, params, counted));
            fts_jobs.push((name.clone(), column, job));
        }
    }
    crate::ann::task_stage(t0, "seg jobs spawned", &id);
    let (bytes, meta) = parallel(|| encode_documents(schema, &rows))?;
    crate::ann::task_stage(t0, "seg encode_documents", &id);
    files.insert(
        "docs".into(),
        put_file(store, format!("{prefix}/docs.bfc"), bytes, meta).await?,
    );
    crate::ann::task_stage(t0, "seg docs put", &id);
    let ids: Vec<_> = docs.keys().cloned().collect();
    let consecutive_ids_from = consecutive_run(&ids);
    let id_range = ids.first().cloned().zip(ids.last().cloned());
    let filter = IdFilter::build(&ids);
    files.insert(
        "idfilter".into(),
        put_file(
            store,
            format!("{prefix}/idfilter.bff"),
            filter.to_bytes(),
            0,
        )
        .await?,
    );
    if !fts_jobs.is_empty() {
        files.insert(
            crate::text_keys::ROLE.into(),
            crate::text_keys::put(store, &prefix, &ids).await?,
        );
    }
    files.insert(
        "ids".into(),
        put_value(store, format!("{prefix}/ids.bfi"), &IdIndex { ids }).await?,
    );
    crate::ann::task_stage(t0, "seg ids put", &id);
    let mut body = vec![];
    let mut dir = Directory::default();
    let filterable: Vec<&String> = schema
        .iter()
        .filter(|(name, cfg)| *name == "id" || cfg.filterable == Some(true))
        .map(|(name, _)| name)
        .collect();
    // Each filterable column is independent: build and encode them across the pool.
    let encoded = parallel(|| {
        use rayon::prelude::*;
        filterable
            .par_iter()
            .map(|name| encode(&filter_values(&rows, name)))
            .collect::<Vec<_>>()
    });
    for (name, encoded) in filterable.into_iter().zip(encoded) {
        let b = block(&mut body, &encoded?);
        dir.columns.insert(
            name.clone(),
            Column {
                compressed: false,
                blocks: vec![b],
                vector: None,
                vector_i8: false,
            },
        );
    }
    crate::ann::task_stage(t0, "seg filters built", &id);
    let (bytes, meta) = finish(body, &dir)?;
    files.insert(
        "filters".into(),
        put_file(store, format!("{prefix}/filter.bfx"), bytes, meta).await?,
    );
    for (column, (name, config)) in schema.iter().enumerate() {
        if config.fuzzy == Some(true) || config.regex == Some(true) || config.glob == Some(true) {
            files.insert(
                format!("trigram:{name}"),
                put_value_bytes(
                    store,
                    format!("{prefix}/trigram.{column}.bfx"),
                    &crate::pattern::TrigramFile::build(docs, name).to_binary()?,
                )
                .await?,
            );
        }
    }
    crate::ann::task_stage(t0, "seg filters put+trigram", &id);
    crate::sparse::build(store, &prefix, schema, docs, &mut files).await?;
    crate::ann::task_stage(t0, "seg sparse", &id);
    // Await each index and upload it as soon as it is ready, all of them at once.
    let mut uploads = Vec::new();
    for (name, column, job) in ann_jobs {
        let (store, prefix, sid) = (store.clone(), prefix.clone(), id.clone());
        uploads.push(Box::pin(async move {
            let (bytes, meta) = job.await.map_err(index_error)?.map_err(index_error)?;
            crate::ann::task_stage(t0, "seg ann job joined", &sid);
            let file = put_file(&store, format!("{prefix}/ann.{column}.bfa"), bytes, meta).await?;
            Ok::<_, ApiError>(vec![(format!("annv2:{name}"), file)])
        })
            as std::pin::Pin<
                Box<dyn Future<Output = Result<Vec<(String, SegmentFile)>, ApiError>> + Send>,
            >);
    }
    for (name, column, job) in fts_jobs {
        let (store, prefix, sid) = (store.clone(), prefix.clone(), id.clone());
        let counts = counts.cloned();
        uploads.push(Box::pin(async move {
            let ((bytes, metadata_len, header), field) = job.await.map_err(index_error)??;
            if let (Some(sink), Some(field)) = (&counts, field) {
                sink.add(&name, field);
            }
            crate::ann::task_stage(t0, "seg fts job joined", &sid);
            let mut file = put_file(
                &store,
                format!("{prefix}/fts.{column}.bft"),
                bytes,
                metadata_len,
            )
            .await?;
            file.text_header = header;
            Ok::<_, ApiError>(vec![(format!("fts:{name}"), file)])
        }));
    }
    // The live-rows object does not depend on any index: write it alongside them.
    let (uploaded, live) = futures::future::try_join(
        futures::future::try_join_all(uploads),
        put_value(
            store,
            format!("{prefix}/live.00000000000000000000.bfl"),
            &(0..row_count).collect::<RoaringBitmap>(),
        ),
    )
    .await?;
    files.extend(uploaded.into_iter().flatten());
    crate::ann::task_stage(t0, "seg uploads done", &id);

    Ok(Segment {
        id,
        wal_start: start,
        wal_end: end,
        row_count,
        schema: schema.clone(),
        files,
        live,
        live_generation: 0,
        consecutive_ids_from,
        id_range,
    })
}
/// Every row of a segment at live generation 0, which the segment's own build wrote as the full
/// range: no object holds it, so no read is needed.
pub(crate) fn all_live(segment: &Segment) -> RoaringBitmap {
    let mut rows = RoaringBitmap::new();
    rows.insert_range(0..segment.row_count);
    rows
}
pub(crate) async fn live(store: &Storage, segment: &Segment) -> Result<RoaringBitmap, ApiError> {
    if segment.live_generation == 0 {
        return Ok(all_live(segment));
    }
    let live: Arc<RoaringBitmap> = get_value(store, &segment.live).await?;
    if live.max().is_some_and(|row| row >= segment.row_count) {
        return Err(corrupt());
    }
    Ok((*live).clone())
}
/// The live rows of a segment that has a live generation, shared with the cache (no copy).
pub(crate) async fn live_shared(
    store: &Storage,
    segment: &Segment,
) -> Result<Arc<RoaringBitmap>, ApiError> {
    let live: Arc<RoaringBitmap> = get_value(store, &segment.live).await?;
    if live.max().is_some_and(|row| row >= segment.row_count) {
        return Err(corrupt());
    }
    Ok(live)
}
pub(crate) async fn set_live(
    store: &Storage,
    ns: &str,
    segment: &mut Segment,
    rows: &RoaringBitmap,
) -> Result<(), ApiError> {
    segment.live_generation += 1;
    let prefix = format!("ns/{ns}/segments/{}", segment.id);
    // UUID distinguishes concurrent builders before either one wins publication.
    segment.live = put_value(
        store,
        format!(
            "{prefix}/live.{}-{}.bfl",
            segment.live_generation,
            uuid::Uuid::new_v4()
        ),
        rows,
    )
    .await?;
    Ok(())
}
/// The first ID when `ids` (strictly ascending, as a segment's are) are exactly the unsigned
/// integers `first, first + 1, ...`: with no gap and no string ID, so row `r` holds `first + r`.
/// The lowest and highest ID the segment was built with (a superset of its live IDs), from the
/// manifest alone. `None` for a segment built before the range was recorded and that is not a
/// consecutive run: such a segment could hold anything.
pub(crate) fn id_range(segment: &Segment) -> Option<(Id, Id)> {
    if let Some(range) = &segment.id_range {
        return Some(range.clone());
    }
    let first = segment.consecutive_ids_from?;
    let last = first.checked_add(u64::from(segment.row_count).checked_sub(1)?)?;
    Some((Id::Uint(first), Id::Uint(last)))
}
pub(crate) fn consecutive_run(ids: &[Id]) -> Option<u64> {
    let Id::Uint(first) = ids.first()? else {
        return None;
    };
    // The range check keeps the walk below from overflowing.
    first.checked_add(ids.len() as u64 - 1)?;
    ids.iter()
        .enumerate()
        .all(|(row, id)| *id == Id::Uint(first + row as u64))
        .then_some(*first)
}
/// True when this segment's ID list is already in the cache, which only validated lists enter:
/// strictly ascending, so row order is ID order. Reads nothing.
pub(crate) fn ids_validated(segment: &Segment) -> bool {
    segment.files.get("ids").is_some_and(|file| {
        read_cache::get::<IdIndex>(&format!("validated:{}", file.key), file.size).is_some()
    })
}
pub(crate) async fn ids(store: &Storage, segment: &Segment) -> Result<Arc<IdIndex>, ApiError> {
    let file = segment.files.get("ids").ok_or_else(corrupt)?;
    let key = format!("validated:{}", file.key);
    if let Some(index) = read_cache::get(&key, file.size) {
        return Ok(index);
    }
    let mut reader = ObjectReader::new(store, file);
    let bytes = reader.read(0..file.size).await.map_err(index_error)?;
    let dir = decode_directory(&reader, &bytes, 0)?;
    reader.prefetched = Some((0, bytes));
    let b = dir
        .columns
        .get("value")
        .and_then(|c| c.blocks.first())
        .ok_or_else(corrupt)?;
    let index: IdIndex = decode(&read_block(&reader, b).await?)?;
    if index.ids.len() != segment.row_count as usize || index.ids.windows(2).any(|w| w[0] >= w[1]) {
        return Err(corrupt());
    }
    Ok(read_cache::insert(
        &key,
        (index.ids.capacity() * std::mem::size_of::<Id>()
            + index
                .ids
                .iter()
                .map(|id| match id {
                    Id::String(value) => value.capacity(),
                    _ => 0,
                })
                .sum::<usize>()) as u64,
        index,
    ))
}
/// Whether every ID of the segment is the same kind (all integers or all strings), so row order
/// is also the order the query engine ranks IDs in.
pub(crate) async fn uniform_ids(store: &Storage, segment: &Segment) -> Result<bool, ApiError> {
    if segment.consecutive_ids_from.is_some() {
        return Ok(true);
    }
    if let Some((lo, hi)) = &segment.id_range {
        return Ok(std::mem::discriminant(lo) == std::mem::discriminant(hi));
    }
    let ids = ids(store, segment).await?;
    Ok(match (ids.first(), ids.last()) {
        (Some(a), Some(b)) => std::mem::discriminant(a) == std::mem::discriminant(b),
        _ => true,
    })
}
/// The IDs of the given rows of a segment, in row order.
pub(crate) async fn row_ids(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
) -> Result<Vec<Id>, ApiError> {
    if let Some(first) = segment.consecutive_ids_from {
        return rows
            .iter()
            .map(|row| {
                if row >= segment.row_count {
                    return Err(corrupt());
                }
                Ok(Id::Uint(first + u64::from(row)))
            })
            .collect();
    }
    let ids = ids(store, segment).await?;
    rows.iter()
        .map(|row| ids.get(row as usize).cloned().ok_or_else(corrupt))
        .collect()
}
/// A sorted set of IDs that [`lookup_many`] can probe: an ordinary `BTreeSet`, or the persistent
/// set a namespace's tail keeps its shadowed IDs in (which is borrowed, never copied, per query).
pub(crate) trait IdSet {
    fn is_empty(&self) -> bool;
    fn ids_between<'a>(&'a self, lo: &Id, hi: &Id) -> Box<dyn Iterator<Item = &'a Id> + 'a>;
    fn ids<'a>(&'a self) -> Box<dyn Iterator<Item = &'a Id> + 'a>;
}
impl IdSet for std::collections::BTreeSet<Id> {
    fn is_empty(&self) -> bool {
        Self::is_empty(self)
    }
    fn ids_between<'a>(&'a self, lo: &Id, hi: &Id) -> Box<dyn Iterator<Item = &'a Id> + 'a> {
        Box::new(self.range(lo..=hi))
    }
    fn ids<'a>(&'a self) -> Box<dyn Iterator<Item = &'a Id> + 'a> {
        Box::new(self.iter())
    }
}
impl IdSet for imbl::OrdSet<Id> {
    fn is_empty(&self) -> bool {
        Self::is_empty(self)
    }
    fn ids_between<'a>(&'a self, lo: &Id, hi: &Id) -> Box<dyn Iterator<Item = &'a Id> + 'a> {
        Box::new(self.range(lo.clone()..=hi.clone()))
    }
    fn ids<'a>(&'a self) -> Box<dyn Iterator<Item = &'a Id> + 'a> {
        Box::new(self.iter())
    }
}
pub(crate) async fn lookup_many<S: IdSet>(
    store: &Storage,
    segment: &Segment,
    wanted: &S,
) -> Result<RoaringBitmap, ApiError> {
    if wanted.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    // A consecutive run holds an ID at row `id - first`: no filter or ID list to read, and only
    // the IDs inside its range are visited (a wide ID set is not walked once per segment).
    if let Some(first) = segment.consecutive_ids_from {
        // Inclusive last ID: a run may end at `u64::MAX`, where `first + row_count` overflows.
        let Some(last) = u64::from(segment.row_count)
            .checked_sub(1)
            .and_then(|span| first.checked_add(span))
        else {
            return Ok(RoaringBitmap::new());
        };
        return Ok(wanted
            .ids_between(&Id::Uint(first), &Id::Uint(last))
            .filter_map(|id| match id {
                Id::Uint(n) => Some((n - first) as u32),
                Id::String(_) => None,
            })
            .collect());
    }
    // The small filter first: most segments hold none of the wanted IDs, and then their (large)
    // ID lists are never read.
    let narrowed: Option<Vec<Id>> = match id_filter(store, segment).await? {
        Some(filter) => {
            let found = filter.candidates(wanted);
            if found.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            Some(found)
        }
        None => None,
    };
    let index = ids(store, segment).await?;
    let mut rows = RoaringBitmap::new();
    let mut probe = |id: &Id| {
        if let Ok(row) = index.ids.binary_search(id) {
            rows.insert(row as u32);
        }
    };
    match &narrowed {
        Some(list) => list.iter().for_each(&mut probe),
        None => wanted.ids().for_each(&mut probe),
    }
    Ok(rows)
}
pub(crate) async fn documents(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
) -> Result<BTreeMap<Id, Document>, ApiError> {
    projected_documents(store, segment, rows, None).await
}
pub(crate) async fn projected_documents(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    columns: Option<&std::collections::BTreeSet<String>>,
) -> Result<BTreeMap<Id, Document>, ApiError> {
    if rows.is_empty() {
        return Ok(BTreeMap::new());
    }
    if columns.is_some_and(|c| c.iter().all(|name| name == "id")) {
        if let Some(first) = segment.consecutive_ids_from {
            return rows
                .iter()
                .map(|row| {
                    if row >= segment.row_count {
                        return Err(corrupt());
                    }
                    let id = Id::Uint(first + u64::from(row));
                    let doc = Document::from_iter([(
                        "id".into(),
                        serde_json::to_value(&id).map_err(index_error)?,
                    )]);
                    Ok((id, doc))
                })
                .collect();
        }
        let ids = ids(store, segment).await?;
        return rows
            .iter()
            .map(|row| {
                let id = ids.get(row as usize).ok_or_else(corrupt)?.clone();
                let doc = Document::from_iter([(
                    "id".into(),
                    serde_json::to_value(&id).map_err(index_error)?,
                )]);
                Ok((id, doc))
            })
            .collect();
    }
    let rows_docs = projected_rows(store, segment, rows, columns).await?;
    rows_docs
        .into_values()
        .map(|doc| {
            let id = serde_json::from_value(doc.get("id").ok_or_else(corrupt)?.clone())
                .map_err(index_error)?;
            Ok((id, doc))
        })
        .collect()
}
/// Write an ID index object, as a segment build does.
#[cfg(test)]
pub(crate) async fn put_ids(
    store: &Storage,
    key: String,
    ids: Vec<Id>,
) -> Result<SegmentFile, ApiError> {
    put_value(store, key, &IdIndex { ids }).await
}
/// A segment's IDs in row order as packed little-endian `u64`s, built from the bytes of its ID
/// index for a local stage. `None` when any ID is not an unsigned integer.
pub(crate) fn packed_numeric_ids(
    store: &Storage,
    file: &SegmentFile,
    rows: u32,
    bytes: Bytes,
) -> Result<Option<Vec<u8>>, ApiError> {
    let reader = ObjectReader::new(store, file);
    let dir = decode_directory(&reader, &bytes, 0)?;
    let b = dir
        .columns
        .get("value")
        .and_then(|c| c.blocks.first())
        .ok_or_else(corrupt)?;
    let data = bytes
        .get(b.offset as usize..b.offset.checked_add(b.length).ok_or_else(corrupt)? as usize)
        .ok_or_else(corrupt)?;
    if crc32fast::hash(data) != b.crc {
        return Err(corrupt());
    }
    let index: IdIndex = decode(data)?;
    if index.ids.len() != rows as usize || index.ids.windows(2).any(|w| w[0] >= w[1]) {
        return Err(corrupt());
    }
    let mut packed = Vec::with_capacity(index.ids.len() * 8);
    for id in &index.ids {
        match id {
            Id::Uint(n) => packed.extend_from_slice(&n.to_le_bytes()),
            Id::String(_) => return Ok(None),
        }
    }
    Ok(Some(packed))
}
/// Rows for hydrating search winners. Verified staged row-to-ID maps supply IDs for
/// every projection; absent or unhealthy maps retain the ordinary document-column fallback.
pub(crate) async fn hydrated_rows(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    columns: &std::collections::BTreeSet<String>,
) -> Result<BTreeMap<u32, Document>, ApiError> {
    projected_rows(store, segment, rows, Some(columns)).await
}
pub(crate) async fn projected_rows(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    columns: Option<&std::collections::BTreeSet<String>>,
) -> Result<BTreeMap<u32, Document>, ApiError> {
    projected_rows_with(store, segment, rows, columns, false).await
}
/// [`projected_rows`], optionally reading through the block caches without filling them.
pub(crate) async fn projected_rows_with(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    columns: Option<&std::collections::BTreeSet<String>>,
    bypass: bool,
) -> Result<BTreeMap<u32, Document>, ApiError> {
    if rows.is_empty() {
        return Ok(BTreeMap::new());
    }
    // A consecutive run holds the ID `first + row` at each row, so an ID-only projection needs no
    // read at all (a projection that also reads columns keeps reading the `id` column beside them,
    // which verifies it); otherwise a stage's derived row-to-ID map may hold the IDs.
    let ids_only = columns.is_some_and(|c| c.iter().all(|name| name == "id"));
    let staged_ids = (!bypass)
        .then(|| {
            if ids_only && let Some(first) = segment.consecutive_ids_from {
                return rows
                    .iter()
                    .map(|row| {
                        (row < segment.row_count)
                            .then(|| first.checked_add(u64::from(row)))
                            .flatten()
                    })
                    .collect::<Option<Vec<u64>>>();
            }
            let file = segment.files.get("ids")?;
            crate::local_ann::staged_row_ids(&file.key, rows)
        })
        .flatten();
    let have_ids = staged_ids.is_some();
    let mut docs: BTreeMap<u32, Document> = rows.iter().map(|row| (row, Document::new())).collect();
    if let Some(ids) = staged_ids {
        for (doc, id) in docs.values_mut().zip(ids) {
            doc.insert("id".into(), Value::from(id));
        }
        if columns.is_some_and(|c| c.iter().all(|name| name == "id")) {
            return Ok(docs);
        }
    }
    let docs_file = segment.files.get("docs").ok_or_else(corrupt)?;
    let docs_key = &docs_file.key;
    let mut reader = ObjectReader::new(store, docs_file);
    if bypass {
        reader = reader.bypass_cache();
    }
    let trace_start = crate::ann::trace_stages().then(std::time::Instant::now);
    let dir = directory(&reader).await?;
    trace_hydration(trace_start, docs_key, "directory", rows.len());
    let trace_start = crate::ann::trace_stages().then(std::time::Instant::now);
    let blocks: std::collections::BTreeSet<_> =
        rows.iter().map(|row| row as usize / BLOCK_ROWS).collect();
    let indices: Vec<_> = blocks.iter().copied().collect();
    // Columns are independent: read them all concurrently.
    let reader = &reader;
    let indices = &indices;
    let fetched = futures::future::try_join_all(
        dir.columns
            .iter()
            .filter(|(name, _)| {
                if *name == "id" {
                    !have_ids
                } else {
                    columns.is_none_or(|c| c.contains(*name))
                }
            })
            .map(|(name, col)| async move {
                let mut found: Vec<(u32, Value)> = Vec::new();
                if !bypass && col.compressed && col.vector.is_none() && *name != "id" {
                    for (row, cell) in
                        cached_rows(reader, docs_key, name, col, rows, segment).await?
                    {
                        if let Some(value) = cell.into_value() {
                            found.push((row, value));
                        }
                    }
                    return Ok::<_, ApiError>((name, found));
                }
                if !bypass {
                    let decoded =
                        decoded_blocks(reader, docs_key, name, col, indices, segment).await?;
                    for (&i, values) in indices.iter().zip(&decoded) {
                        let first = (i * BLOCK_ROWS) as u32;
                        let last = first
                            .saturating_add(BLOCK_ROWS as u32)
                            .min(segment.row_count);
                        for row in rows.range(first..last) {
                            if let Some(value) = &values[(row - first) as usize] {
                                found.push((row, value.clone()));
                            }
                        }
                    }
                    return Ok::<_, ApiError>((name, found));
                }
                // A maintenance scan reads through the block caches without filling them: two
                // bounded scans retain at most the previous 32-block batch in aggregate, and
                // decode only the rows asked for.
                for batch in indices.chunks(32) {
                    let descriptors = batch
                        .iter()
                        .map(|&i| col.blocks.get(i).ok_or_else(corrupt))
                        .collect::<Result<Vec<_>, _>>()?;
                    let ranges = descriptors
                        .iter()
                        .map(|b| b.offset..b.offset + b.length)
                        .collect();
                    let data = reader.read_batch(ranges).await.map_err(index_error)?;
                    for ((&i, b), data) in batch.iter().zip(descriptors).zip(data) {
                        if crc32fast::hash(&data) != b.crc {
                            return Err(corrupt());
                        }
                        let first = (i * BLOCK_ROWS) as u32;
                        let last = first
                            .saturating_add(BLOCK_ROWS as u32)
                            .min(segment.row_count);
                        if col.vector.is_none() {
                            found.extend(decode_selected_column(
                                &data,
                                col,
                                b,
                                first,
                                (last - first) as usize,
                                rows,
                            )?);
                            continue;
                        }
                        let (dims, f16) = col.vector.expect("checked above");
                        let values = upgrade::decode_vectors(
                            &data,
                            (last - first) as usize,
                            dims,
                            f16,
                            col.vector_i8,
                        )?;
                        if values.len() != (last - first) as usize {
                            return Err(corrupt());
                        }
                        for row in rows.range(first..last) {
                            if let Some(value) = &values[(row - first) as usize] {
                                found.push((row, value.clone()));
                            }
                        }
                    }
                }
                Ok::<_, ApiError>((name, found))
            }),
    )
    .await?;
    for (name, found) in fetched {
        for (row, value) in found {
            docs.get_mut(&row).unwrap().insert(name.clone(), value);
        }
    }
    for (name, &(dims, f16, i8)) in &dir.vectors {
        if columns.is_some_and(|c| !c.contains(name)) {
            continue;
        }
        let (present, packed) = read_ann_packed(store, segment, rows, name, bypass).await?;
        let dtype = if i8 {
            bf_vector::VectorType::I8
        } else if f16 {
            bf_vector::VectorType::F16
        } else {
            bf_vector::VectorType::F32
        };
        let width = dims * dtype.width();
        for (row, bytes) in present.into_iter().zip(packed.chunks_exact(width)) {
            let value = if i8 {
                serde_json::json!(bytes.iter().map(|x| *x as i8).collect::<Vec<_>>())
            } else {
                let vector: Vec<f32> = if f16 {
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|x| half::f16::from_le_bytes(*x).to_f32())
                        .collect()
                } else {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|x| f32::from_le_bytes(*x))
                        .collect()
                };
                Value::String(bf_types::encode_vector(&vector, false))
            };
            docs.get_mut(&row)
                .ok_or_else(corrupt)?
                .insert(name.clone(), value);
        }
    }
    trace_hydration(trace_start, docs_key, "data", rows.len());
    Ok(docs)
}
/// The decoded values of the blocks `indices` of one column, in that order, through the decoded
/// block cache (a warm top-10 query hydrates about ten blocks of 256 rows, and parsing them again
/// from JSON cost about a fifth of its CPU). Missing blocks are read in one batch, checked
/// against their CRCs, decoded, and kept in the cache.
async fn decoded_blocks(
    reader: &ObjectReader,
    docs_key: &str,
    name: &str,
    col: &Column,
    indices: &[usize],
    segment: &Segment,
) -> Result<Vec<Arc<Vec<Option<Value>>>>, ApiError> {
    let block_key = |i: usize| format!("{docs_key}#{name}#{i}");
    let context = read_cache::context();
    let mut decoded: Vec<Option<Arc<Vec<Option<Value>>>>> = indices
        .iter()
        .map(|&i| {
            let b = col.blocks.get(i)?;
            let hit = context.as_ref()?.cache.column(&block_key(i))?;
            context.as_ref()?.stats.record_memory_hit(b.length);
            Some(hit)
        })
        .collect();
    let missing: Vec<usize> = (0..indices.len())
        .filter(|n| decoded[*n].is_none())
        .collect();
    for batch in missing.chunks(64) {
        let descriptors = batch
            .iter()
            .map(|n| col.blocks.get(indices[*n]).ok_or_else(corrupt))
            .collect::<Result<Vec<_>, _>>()?;
        let ranges = descriptors
            .iter()
            .map(|b| b.offset..b.offset + b.length)
            .collect();
        // Returned attributes are sparse in the document object, and must not fetch the
        // megabytes around their blocks; ID blocks share a compact column, so the ordinary
        // cache coalesces nearby ID lookups into one GET.
        let data = if name == "id" {
            reader.read_batch(ranges).await
        } else {
            reader.read_batch_sparse(ranges).await
        }
        .map_err(index_error)?;
        for ((&n, b), data) in batch.iter().zip(descriptors).zip(data) {
            let i = indices[n];
            if crc32fast::hash(&data) != b.crc {
                return Err(corrupt());
            }
            let first = (i * BLOCK_ROWS) as u32;
            let last = first
                .saturating_add(BLOCK_ROWS as u32)
                .min(segment.row_count);
            let values: Vec<Option<Value>> = if let Some((dims, f16)) = col.vector {
                upgrade::decode_vectors(&data, (last - first) as usize, dims, f16, col.vector_i8)?
            } else {
                decode_column(&data, col, b)?
            };
            if values.len() != (last - first) as usize {
                return Err(corrupt());
            }
            let values = Arc::new(values);
            if let Some(c) = &context {
                c.cache.insert_column(&block_key(i), values.clone());
            }
            decoded[n] = Some(values);
        }
    }
    decoded
        .into_iter()
        .map(|values| values.ok_or_else(corrupt))
        .collect()
}

/// The cache key of one row of a compressed column.
pub(crate) fn row_key(docs_key: &str, name: &str, row: u32) -> String {
    format!("{docs_key}#{name}\0{row}")
}

/// One row's value of a compressed JSON column: shared with the row cache, or owned when the
/// block was too dense to be worth caching row by row (its whole block is cached instead).
pub(crate) enum Cell {
    /// A cached row (`None` inside when the row has no value).
    Shared(Arc<Option<Value>>),
    /// A value cloned out of a cached whole block.
    Owned(Value),
}
impl Cell {
    /// The value, moved out of an owned cell and cloned out of a shared one.
    pub(crate) fn into_value(self) -> Option<Value> {
        match self {
            Cell::Shared(v) => v.as_ref().clone(),
            Cell::Owned(v) => Some(v),
        }
    }
    pub(crate) fn get(&self) -> Option<&Value> {
        match self {
            Cell::Shared(v) => v.as_ref().as_ref(),
            Cell::Owned(v) => Some(v),
        }
    }
}

/// The values at `rows` of a compressed JSON column, in row order (a row with no value may be
/// absent from the result or present as `None`). Hydration wants one or two rows of a 256-row
/// block, and decoding the whole block (a zstd frame of about 135 KB of JSON for NQ text) to keep
/// 500 bytes of it would cache about 140 KB for them. So for a block with few wanted rows the
/// cache holds the rows themselves, each charged at its real size, and a miss reads the block
/// (the range cache already keeps the compressed bytes), checks its CRC, and parses only the
/// wanted rows, skipping the others.
///
/// A block with many wanted rows (a full scorer, an ordinal scan chunk) takes the whole-block
/// path instead (`decoded_blocks`, as before the row cache): one lookup and one insert for the
/// block, not a key, a lookup, and an insert for each of its rows under the one cache lock. A
/// block is *sparse* (read by rows) only when both hold:
/// - fewer than half its rows are wanted. A wanted row costs about what parsing a row does (a key,
///   a lookup, an insert, and an `Arc`), and the row path saves that parse only for the unwanted
///   rows, so it breaks even at half the block (measured: level at 128 of 256 rows, 1.3 times
///   faster cold and 4 to 30 times faster warm at 64 and fewer);
/// - the wanted rows' entry overhead (two copies of the key plus the entry's bookkeeping,
///   `read_cache::row_entry_overhead`) is below the block's compressed length, which lower-bounds
///   the decoded charge the block takes whole. For a small column (a couple of KB per block) that
///   is about 8 rows, and past it the rows cost more to keep than the block.
async fn cached_rows(
    reader: &ObjectReader,
    docs_key: &str,
    name: &str,
    col: &Column,
    rows: &RoaringBitmap,
    segment: &Segment,
) -> Result<Vec<(u32, Cell)>, ApiError> {
    let (Some(lowest), Some(highest)) = (rows.min(), rows.max()) else {
        return Ok(Vec::new());
    };
    if highest >= segment.row_count {
        return Err(corrupt());
    }
    let context = read_cache::context();
    // Each wanted block: its number and whether it is read by rows.
    struct Wanted {
        block: usize,
        sparse: bool,
    }
    let mut wanted: Vec<Wanted> = Vec::new();
    for block in lowest as usize / BLOCK_ROWS..=highest as usize / BLOCK_ROWS {
        let first = (block * BLOCK_ROWS) as u32;
        let last = first.saturating_add(BLOCK_ROWS as u32);
        let count = rows.range_cardinality(first..last);
        if count == 0 {
            continue;
        }
        let b = col.blocks.get(block).ok_or_else(corrupt)?;
        let key_len = row_key(docs_key, name, first).len();
        let sparse = count * 2 < BLOCK_ROWS as u64
            && count.saturating_mul(read_cache::row_entry_overhead(key_len)) < b.length;
        wanted.push(Wanted { block, sparse });
    }
    let mut out: Vec<(u32, Cell)> = Vec::new();
    // Rows still to read, per block.
    let mut missing: std::collections::BTreeMap<usize, RoaringBitmap> = Default::default();
    let mut keyed: Vec<(usize, u32, String)> = Vec::new();
    for w in wanted.iter().filter(|w| w.sparse) {
        let first = (w.block * BLOCK_ROWS) as u32;
        let last = first.saturating_add(BLOCK_ROWS as u32);
        keyed.extend(
            rows.range(first..last)
                .map(|row| (w.block, row, row_key(docs_key, name, row))),
        );
    }
    if !keyed.is_empty() {
        let keys: Vec<String> = keyed.iter().map(|(_, _, key)| key.clone()).collect();
        let hits = context
            .as_ref()
            .map(|c| c.cache.rows(&keys))
            .unwrap_or_else(|| vec![None; keys.len()]);
        for ((block, row, _), hit) in keyed.iter().zip(hits) {
            match hit {
                Some(value) => out.push((*row, Cell::Shared(value))),
                None => {
                    missing.entry(*block).or_default().insert(*row);
                }
            }
        }
        // A block served wholly from the cache is one hit, at the block's length, as a
        // whole-block lookup would have recorded: hits and misses stay in the same units.
        if let Some(c) = &context {
            for w in wanted.iter().filter(|w| w.sparse) {
                if !missing.contains_key(&w.block) {
                    c.stats.record_memory_hit(col.blocks[w.block].length);
                }
            }
        }
    }
    let dense: Vec<usize> = wanted
        .iter()
        .filter(|w| !w.sparse)
        .map(|w| w.block)
        .collect();
    if !dense.is_empty() {
        let decoded = decoded_blocks(reader, docs_key, name, col, &dense, segment).await?;
        for (&i, values) in dense.iter().zip(&decoded) {
            let first = (i * BLOCK_ROWS) as u32;
            let last = first.saturating_add(BLOCK_ROWS as u32);
            for row in rows.range(first..last) {
                if let Some(value) = values.get((row - first) as usize).ok_or_else(corrupt)? {
                    out.push((row, Cell::Owned(value.clone())));
                }
            }
        }
    }
    let blocks: Vec<usize> = missing.keys().copied().collect();
    let mut admitted = Vec::new();
    for batch in blocks.chunks(64) {
        let descriptors = batch
            .iter()
            .map(|&i| col.blocks.get(i).ok_or_else(corrupt))
            .collect::<Result<Vec<_>, _>>()?;
        let ranges = descriptors
            .iter()
            .map(|b| b.offset..b.offset + b.length)
            .collect();
        // Returned attributes are sparse in the document object, and must not fetch the
        // megabytes around their blocks (see `decoded_blocks`). The `id` column never comes
        // here: it is cached as whole blocks (`segment_id_filter` reads it that way too).
        let data = reader
            .read_batch_sparse(ranges)
            .await
            .map_err(index_error)?;
        for ((&i, b), data) in batch.iter().zip(descriptors).zip(data) {
            if crc32fast::hash(&data) != b.crc {
                return Err(corrupt());
            }
            let first = (i * BLOCK_ROWS) as u32;
            let last = first
                .saturating_add(BLOCK_ROWS as u32)
                .min(segment.row_count);
            let asked = &missing[&i];
            let mut found =
                decode_selected_column(&data, col, b, first, (last - first) as usize, asked)?
                    .into_iter()
                    .peekable();
            for row in asked.iter() {
                let value = match found.peek() {
                    Some((r, _)) if *r == row => found.next().map(|(_, v)| v),
                    _ => None,
                };
                let value = Arc::new(value);
                admitted.push((row_key(docs_key, name, row), value.clone()));
                out.push((row, Cell::Shared(value)));
            }
        }
    }
    if let Some(c) = &context
        && !admitted.is_empty()
    {
        c.cache.insert_rows(admitted);
    }
    out.sort_unstable_by_key(|(row, _)| *row);
    Ok(out)
}

/// A decoded block of one column: a value per row, `None` where the row has none.
type DecodedBlock = Arc<Vec<Option<Value>>>;

/// Decoded column blocks that cover some rows, for reading single values with no per-row
/// document (the typed query path).
pub(crate) struct RowColumns {
    /// Per requested column: the decoded blocks by block number (empty when the segment has no
    /// such column: every row is then missing it).
    columns: Vec<ColumnValues>,
}
/// What one requested column holds: decoded blocks, or (for a compressed column) just the
/// requested rows.
enum ColumnValues {
    Blocks(Vec<(usize, DecodedBlock)>),
    Rows(Vec<(u32, Cell)>),
}
impl RowColumns {
    /// The value of column `column` (by position in the request) at segment row `row`, or `None`
    /// when the row has no value there.
    pub(crate) fn value(&self, column: usize, row: u32) -> Option<&Value> {
        match &self.columns[column] {
            ColumnValues::Blocks(blocks) => {
                let block = row as usize / BLOCK_ROWS;
                let at = blocks.binary_search_by_key(&block, |(i, _)| *i).ok()?;
                blocks[at].1.get(row as usize % BLOCK_ROWS)?.as_ref()
            }
            ColumnValues::Rows(rows) => {
                let at = rows.binary_search_by_key(&row, |(r, _)| *r).ok()?;
                rows[at].1.get()
            }
        }
    }
}

/// The values of the named (non-vector) columns at `rows` of a segment: whole decoded blocks for
/// uncompressed or vector columns, and just the wanted rows for compressed JSON columns.
pub(crate) async fn row_columns(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    names: &[&str],
) -> Result<RowColumns, ApiError> {
    let docs_file = segment.files.get("docs").ok_or_else(corrupt)?;
    let reader = ObjectReader::new(store, docs_file);
    let dir = directory(&reader).await?;
    let indices: Vec<usize> = rows
        .iter()
        .map(|row| row as usize / BLOCK_ROWS)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let (reader, indices, dir) = (&reader, &indices, &dir);
    let columns = futures::future::try_join_all(names.iter().map(|name| async move {
        let Some(col) = dir.columns.get(*name) else {
            return Ok(ColumnValues::Blocks(Vec::new()));
        };
        if col.compressed && col.vector.is_none() && *name != "id" {
            let values = cached_rows(reader, &docs_file.key, name, col, rows, segment).await?;
            return Ok(ColumnValues::Rows(values));
        }
        let blocks = decoded_blocks(reader, &docs_file.key, name, col, indices, segment).await?;
        Ok::<_, ApiError>(ColumnValues::Blocks(
            indices.iter().copied().zip(blocks).collect(),
        ))
    }))
    .await?;
    Ok(RowColumns { columns })
}

/// One scalar column of a segment as `f64`s, the way `Attribute` reads it: the rows with a numeric
/// value and those values in row order. Every other row (no value, null, or not a number) reads as 0.
pub(crate) struct NumericColumn {
    /// The rows that hold a number.
    pub present: RoaringBitmap,
    /// Their values, in row order.
    pub values: Vec<f64>,
}

/// A scalar column's numeric values (see `NumericColumn`; a column the segment lacks has none), or
/// `None` as soon as the values read so far, at 8 bytes each, would take more than `max_bytes`. The
/// blocks are decoded one after another with no per-row document, and nothing is added to the
/// decoded block cache: a whole column would evict the blocks other queries share.
pub(crate) async fn numeric_column(
    store: &Storage,
    segment: &Segment,
    attribute: &str,
    max_bytes: u64,
) -> Result<Option<NumericColumn>, ApiError> {
    let docs_file = segment.files.get("docs").ok_or_else(corrupt)?;
    let reader = ObjectReader::new(store, docs_file);
    let dir = directory(&reader).await?;
    let rows = segment.row_count as usize;
    let mut out = NumericColumn {
        present: RoaringBitmap::new(),
        values: Vec::new(),
    };
    let Some(col) = dir.columns.get(attribute).filter(|c| c.vector.is_none()) else {
        return Ok(Some(out));
    };
    let mut seen = 0usize;
    for batch in col.blocks.chunks(64) {
        let ranges = batch
            .iter()
            .map(|b| b.offset..b.offset + b.length)
            .collect();
        let data = reader.read_batch(ranges).await.map_err(index_error)?;
        for (b, data) in batch.iter().zip(data) {
            if crc32fast::hash(&data) != b.crc {
                return Err(corrupt());
            }
            for value in decode_column(&data, col, b)? {
                if let Some(x) = value.as_ref().and_then(Value::as_f64) {
                    out.present.insert(seen as u32);
                    out.values.push(x);
                }
                seen += 1;
            }
            if out.values.len() as u64 * 8 > max_bytes {
                return Ok(None);
            }
        }
    }
    if seen != rows {
        return Err(corrupt());
    }
    Ok(Some(out))
}
/// Diagnostic boundaries distinguish dependent directory and data waves, including cache hits.
fn trace_hydration(start: Option<std::time::Instant>, key: &str, phase: &str, rows: u64) {
    if let Some(start) = start {
        eprintln!(
            "HYDRATION {key} {phase} {rows} {} {}",
            start.elapsed().as_micros(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_micros())
        );
    }
}
/// A segment's rows for compaction: documents without the `strip` columns (vector attributes,
/// read separately) keyed by ID, plus each stripped column's present values as packed bytes
/// (the ID of each present row, in row order, and their stored-precision bytes). Reads bypass the
/// block caches. A vector costs its stored width here (2 KB at 1,024 dimensions in f16) rather
/// than a 5.5 KB base64 string plus JSON value overhead.
pub(crate) type SegmentVectors = BTreeMap<String, PackedPart>;
/// The IDs of a segment's present vectors, in row order, and their packed bytes.
pub(crate) type PackedPart = (Vec<Id>, Vec<u8>);
pub(crate) async fn compaction_rows(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    strip: &std::collections::BTreeSet<String>,
    delegated: &std::collections::BTreeSet<String>,
) -> Result<(BTreeMap<Id, Document>, SegmentVectors), ApiError> {
    if rows.is_empty() {
        return Ok((BTreeMap::new(), BTreeMap::new()));
    }
    let columns: std::collections::BTreeSet<String> = segment
        .schema
        .keys()
        .filter(|name| !strip.contains(*name))
        .cloned()
        .collect();
    let docs = projected_rows_with(store, segment, rows, Some(&columns), true).await?;
    let docs: BTreeMap<Id, Document> = docs
        .into_values()
        .map(|doc| {
            let id = serde_json::from_value(doc.get("id").ok_or_else(corrupt)?.clone())
                .map_err(index_error)?;
            Ok((id, doc))
        })
        .collect::<Result<_, ApiError>>()?;
    let mut vectors = SegmentVectors::new();
    let ids = ids(store, segment).await?;
    for name in strip {
        if !segment.schema.contains_key(name) || delegated.contains(name) {
            // The immutable tier remains the vector source through the published lineage.
            // Rehydrating these vectors would rebuild an index retired in the same publication.
            continue;
        }
        let (present, data) = read_packed(store, segment, rows, name).await?;
        let ids: Vec<Id> = present
            .iter()
            .map(|row| ids.get(*row as usize).cloned().ok_or_else(corrupt))
            .collect::<Result<_, _>>()?;
        vectors.insert(name.clone(), (ids, data));
    }
    Ok((docs, vectors))
}
/// The stored-precision bytes of one vector column for the requested rows: which of them have a
/// vector (ascending), and those vectors back to back. Reads block by block, bypassing the caches.
pub(crate) async fn read_packed(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    attribute: &str,
) -> Result<(Vec<u32>, Vec<u8>), ApiError> {
    read_ann_packed(store, segment, rows, attribute, true).await
}

/// Resident ANN metadata for projection and vector-width accounting. No vector payload is read.
pub(crate) async fn projection_directory(
    store: &Storage,
    segment: &Segment,
    file: &SegmentFile,
    bypass: bool,
) -> Result<Arc<bf_vector::Directory>, ApiError> {
    let reader = ObjectReader::new(store, file);
    let reader = if bypass {
        reader.bypass_cache()
    } else {
        reader
    };
    let key = format!("projection-directory:{}", file.key);
    let dir = if let Some(dir) = read_cache::get::<bf_vector::Directory>(&key, file.metadata_len) {
        dir
    } else {
        let metadata = reader
            .read(0..file.metadata_len)
            .await
            .map_err(index_error)?;
        let fragment = bf_vector::Fragment::decode(&metadata).map_err(index_error)?;
        let bytes = bf_vector::Directory::build(&[(
            segment.id.clone(),
            file.key.clone(),
            file.key.clone(),
            fragment,
        )])
        .map_err(index_error)?
        .ok_or_else(corrupt)?;
        let dir = bf_vector::Directory::decode(&bytes).map_err(index_error)?;
        read_cache::insert(&key, dir.resident_bytes(), dir)
    };
    Ok(dir)
}

async fn read_ann_packed(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    attribute: &str,
    bypass: bool,
) -> Result<(Vec<u32>, Vec<u8>), ApiError> {
    if crate::upgrade::files(segment, attribute).is_none()
        && let Some(sources) = read_cache::context()
            .and_then(|c| c.vectors)
            .filter(|s| s.covers(segment, attribute))
    {
        return sources.read(store, segment, rows, attribute, bypass).await;
    }
    read_own_ann_packed(store, segment, rows, attribute, bypass).await
}

pub(crate) async fn read_own_ann_packed(
    store: &Storage,
    segment: &Segment,
    rows: &RoaringBitmap,
    attribute: &str,
    bypass: bool,
) -> Result<(Vec<u32>, Vec<u8>), ApiError> {
    let Some(file) = segment.files.get(&format!("annv2:{attribute}")) else {
        if let Some(file) = segment.files.get(&format!("ann:{attribute}")) {
            let reader = ObjectReader::new(store, file);
            let reader = if bypass {
                reader.bypass_cache()
            } else {
                reader
            };
            let index = bf_vector::Index::open_with_metadata_len(reader, file.metadata_len)
                .await
                .map_err(index_error)?;
            return index.read_packed_rows(rows).await.map_err(index_error);
        }
        // While D1 is pending, the document-v1 column remains a safe source at every
        // checkpoint. It disappears only after the current ANN object is published.
        return upgrade::read_packed(store, segment, rows, attribute).await;
    };
    let mut reader = ObjectReader::new(store, file);
    if bypass {
        reader = reader.bypass_cache();
    }
    let dir = projection_directory(store, segment, file, bypass).await?;
    let (dims, dtype) = segment
        .schema
        .get(attribute)
        .and_then(dense_type)
        .ok_or_else(corrupt)?;
    let mut partial = dir.partial_index(0, reader.clone()).map_err(index_error)?;
    if dir.dims() != dims || partial.index().vector_type() != dtype {
        return Err(corrupt());
    }
    let membership =
        crate::ann_dir::memberships(store, std::slice::from_ref(segment), &dir, attribute)
            .await?
            .pop()
            .flatten();
    let counts = membership
        .as_ref()
        .map(|m| m.counts(rows, dir.segments()[0].clusters));
    // Sparse vector columns and flat objects do not have a row-to-cluster map. Their leaf
    // row sets supply membership instead, including the distinction between null and present.
    let entries: Vec<_> = dir
        .entries()
        .iter()
        .filter(|e| counts.as_ref().is_none_or(|c| c[e.cluster] > 0))
        .collect();
    let clusters = read_cache::context()
        .filter(|_| !bypass)
        .map(|c| c.cache.clusters(&file.key));
    for batch in entries.chunks(16) {
        let decoded: Vec<_> = batch
            .iter()
            .map(|entry| {
                clusters
                    .as_ref()
                    .and_then(|(cache, key)| cache.get(&(key.clone(), entry.cluster as u32)))
            })
            .collect();
        let blobs = reader
            .read_batch(
                batch
                    .iter()
                    .zip(&decoded)
                    .filter(|(_, d)| d.is_none())
                    .map(|(e, _)| e.blob_range())
                    .collect(),
            )
            .await
            .map_err(index_error)?;
        let mut blobs = blobs.iter();
        for (entry, known) in batch.iter().zip(decoded) {
            let decoded = match known {
                Some(decoded) => decoded,
                None => {
                    let decoded = partial
                        .decode(blobs.next().ok_or_else(corrupt)?)
                        .map_err(index_error)?;
                    if let Some((cache, key)) = &clusters {
                        cache.insert((key.clone(), entry.cluster as u32), decoded.clone());
                    }
                    decoded
                }
            };
            partial
                .install_decoded(entry.cluster, &decoded)
                .map_err(index_error)?;
        }
    }
    partial
        .index()
        .read_packed_rows(rows)
        .await
        .map_err(index_error)
}
/// Join the per-segment packed vectors of a compaction into one column per attribute in the
/// order of `docs` (the merged documents, by ID).
pub(crate) fn merge_packed<D>(
    schema: &Schema,
    docs: &BTreeMap<Id, D>,
    parts: BTreeMap<String, Vec<PackedPart>>,
) -> Result<BTreeMap<String, PackedColumn>, ApiError> {
    let mut out = BTreeMap::new();
    for (name, parts) in parts {
        let (dims, dtype) = schema.get(&name).and_then(dense_type).ok_or_else(corrupt)?;
        let width = dims * dtype.width();
        let mut at: BTreeMap<&Id, (usize, usize)> = BTreeMap::new();
        for (p, (ids, data)) in parts.iter().enumerate() {
            if data.len() != ids.len() * width {
                return Err(corrupt());
            }
            for (k, id) in ids.iter().enumerate() {
                at.insert(id, (p, k));
            }
        }
        let mut column = PackedColumn::new(dims, dtype);
        column.data.reserve(at.len() * width);
        for (row, id) in docs.keys().enumerate() {
            if let Some(&(p, k)) = at.get(id) {
                column.rows.push(row as u32);
                column
                    .data
                    .extend_from_slice(&parts[p].1[k * width..(k + 1) * width]);
            }
        }
        out.insert(name, column);
    }
    Ok(out)
}
/// The predicate-cache key of `f` over `segment`.
fn filter_live_key(segment: &Segment, f: &Filter, schema: &Schema) -> Result<String, ApiError> {
    // Object keys name immutable bytes, so the file keys, sizes, and live generation identify the
    // segment. The bulky dictionary chunk indexes they carry derive from those objects and are
    // left out, since serializing them on every query cost about a fifth of a selective filter's CPU.
    let files: Vec<_> = segment
        .files
        .iter()
        .map(|(name, file)| (name, &file.key, file.size, file.metadata_len))
        .collect();
    let identity = (
        &segment.id,
        segment.wal_start,
        segment.wal_end,
        segment.row_count,
        &segment.schema,
        files,
        (
            &segment.live.key,
            segment.live.size,
            segment.live.metadata_len,
        ),
        segment.live_generation,
    );
    let key =
        serde_json::to_string(&("filter-live-v2", identity, f, schema)).map_err(index_error)?;
    Ok(key)
}
/// Cache a predicate over one immutable live generation, before applying WAL shadows. Snapshot
/// prefetch and query planning share this result, rather than decoding and scanning a large
/// value dictionary twice on every query. Schema and file keys also fence schema-only changes.
pub(crate) async fn filter_live(
    store: &Storage,
    segment: &Segment,
    f: &Filter,
    schema: &Schema,
) -> Result<Arc<RoaringBitmap>, ApiError> {
    let key = filter_live_key(segment, f, schema)?;
    if let Some(rows) = read_cache::predicate(&key) {
        return Ok(rows);
    }
    let trace = crate::ann::trace_stages().then(std::time::Instant::now);
    // Generation 0 has every row live and needs no read. A later generation's set is one object:
    // load it while the filter reads its own objects. The filter runs over every row and the
    // result is intersected with the set, which gives the same rows for each operator (`Not` and
    // `NotEq` subtract from the rows they are given).
    let all = all_live(segment);
    let rows = if segment.live_generation == 0 {
        filter_rows(store, segment, f, schema, &all).await?
    } else {
        let (live, rows) = futures::future::join(
            live(store, segment),
            filter_rows(store, segment, f, schema, &all),
        )
        .await;
        rows? & live?
    };
    if let Some(trace) = trace {
        crate::ann::task_stage(trace, "filter_evaluated", &segment.id);
    }
    Ok(read_cache::insert_predicate(&key, rows))
}

/// Evaluate scalar, array, range, and boolean filters over sorted value dictionaries.
/// A filterable attribute's sorted value dictionary: each distinct value with the rows holding it,
/// optionally without keeping a freshly decoded one in the general cache.
/// A big dictionary (a million distinct values) is tens of megabytes decoded, and admitting it
/// evicts the text and column blocks that queries share.
async fn filter_dictionary(
    store: &Storage,
    segment: &Segment,
    attribute: &str,
    keep: bool,
) -> Result<Option<Arc<Vec<(Value, RoaringBitmap)>>>, ApiError> {
    let Some(file) = segment.files.get("filters") else {
        return Ok(None);
    };
    let reader = ObjectReader::new(store, file);
    let dir = directory(&reader).await?;
    match dir.columns.get(attribute) {
        Some(col) => dictionary(&reader, col, attribute, keep).await.map(Some),
        None => Ok(None),
    }
}
/// Each row's group under `limit.per` for one scalar attribute: the dictionary's value index, with
/// rows holding no value (missing or null) sharing one group, as the document path's `[null]` key.
pub(crate) struct GroupCodes {
    pub codes: Vec<u16>,
    pub groups: usize,
}
/// The most distinct values a [`GroupCodes`] array distinguishes.
const MAX_GROUPS: usize = u16::MAX as usize;
/// [`GroupCodes`] of a filterable scalar attribute, built once per segment by inverting its filter
/// dictionary and charged to the decoded cache. `None` when the attribute has no dictionary here, is
/// not a plain scalar (an array puts a row under several values), has too many values, or a row
/// appears under two.
pub(crate) async fn group_codes(
    store: &Storage,
    segment: &Segment,
    schema: &Schema,
    attribute: &str,
    rows: usize,
) -> Result<Option<Arc<GroupCodes>>, ApiError> {
    use bf_types::ScalarType::*;
    let groupable = matches!(
        schema.get(attribute).and_then(|s| s.data_type.as_ref()),
        Some(AttributeType::Scalar(
            String | Int | Uint | Bool | Uuid | Datetime
        ))
    );
    invert_codes(store, segment, attribute, rows, groupable).await
}
/// [`group_codes`] for a numeric attribute a boost term reads, floats included: the code is the
/// dictionary's entry, which is all that caller needs (grouping by float is not offered).
pub(crate) async fn entry_codes(
    store: &Storage,
    segment: &Segment,
    schema: &Schema,
    attribute: &str,
    rows: usize,
) -> Result<Option<Arc<GroupCodes>>, ApiError> {
    use bf_types::ScalarType::*;
    let numeric = matches!(
        schema.get(attribute).and_then(|s| s.data_type.as_ref()),
        Some(AttributeType::Scalar(Int | Uint | Float))
    );
    invert_codes(store, segment, attribute, rows, numeric).await
}
async fn invert_codes(
    store: &Storage,
    segment: &Segment,
    attribute: &str,
    rows: usize,
    groupable: bool,
) -> Result<Option<Arc<GroupCodes>>, ApiError> {
    let Some(file) = segment.files.get("filters") else {
        return Ok(None);
    };
    if !groupable || attribute == "id" {
        return Ok(None);
    }
    let key = format!("{}:{attribute}:group-codes", file.key);
    if let Some(codes) = read_cache::get::<GroupCodes>(&key, rows as u64 * 2) {
        return Ok(Some(codes));
    }
    let Some(values) = filter_dictionary(store, segment, attribute, true).await? else {
        return Ok(None);
    };
    let null = values.iter().position(|(v, _)| v.is_null());
    let groups = values.len() + usize::from(null.is_none());
    if groups > MAX_GROUPS {
        return Ok(None);
    }
    let missing = null.unwrap_or(values.len()) as u16;
    let mut codes = vec![missing; rows];
    let mut seen = RoaringBitmap::new();
    for (code, (value, set)) in values.iter().enumerate() {
        if value.is_null() {
            continue;
        }
        if seen.intersection_len(set) != 0 || set.max().is_some_and(|m| m as usize >= rows) {
            return Ok(None);
        }
        seen |= set;
        for row in set {
            codes[row as usize] = code as u16;
        }
    }
    let bytes = rows as u64 * 2;
    Ok(Some(read_cache::insert(
        &key,
        bytes,
        GroupCodes { codes, groups },
    )))
}
/// The largest values of a filterable attribute with their rows, for streams that list rows from the
/// top. `values` keeps the dictionary's layout (a null entry first, then numbers ascending) but only
/// the last `TOP_VALUES` numbers, so a large dictionary does not have to stay decoded in memory.
pub(crate) struct TopValues {
    pub values: Vec<(Value, RoaringBitmap)>,
    /// Smaller numbers exist beyond `values`.
    pub truncated: bool,
}
/// Numbers kept per attribute and segment by [`filter_top`].
const TOP_VALUES: usize = 1 << 15;
/// [`TopValues`] of an attribute, kept in a small process-wide map. `None` when the segment has no
/// filter column for it.
pub(crate) async fn filter_top(
    store: &Storage,
    segment: &Segment,
    attribute: &str,
) -> Result<Option<Arc<TopValues>>, ApiError> {
    let Some(file) = segment.files.get("filters") else {
        return Ok(None);
    };
    // Object keys name immutable bytes, so entries never go stale. A slice is at most
    // `TOP_VALUES` numbers, and a process-wide map keeps them out of the shared cache's churn.
    static TOP: std::sync::LazyLock<
        std::sync::Mutex<std::collections::HashMap<String, Arc<TopValues>>>,
    > = std::sync::LazyLock::new(Default::default);
    let key = format!("{}:{attribute}", file.key);
    if let Some(top) = TOP.lock().expect("top values lock").get(&key) {
        return Ok(Some(top.clone()));
    }
    let Some(full) = filter_dictionary(store, segment, attribute, false).await? else {
        return Ok(None);
    };
    let nulls = usize::from(full.first().is_some_and(|(v, _)| v.is_null()));
    let from = full.len().saturating_sub(TOP_VALUES).max(nulls);
    let mut values: Vec<(Value, RoaringBitmap)> = full[..nulls].to_vec();
    values.extend(full[from..].iter().cloned());
    let top = Arc::new(TopValues {
        values,
        truncated: from > nulls,
    });
    let mut map = TOP.lock().expect("top values lock");
    if map.len() >= 4096 {
        map.clear();
    }
    map.insert(key, top.clone());
    Ok(Some(top))
}
async fn dictionary(
    reader: &ObjectReader,
    col: &Column,
    attribute: &str,
    keep: bool,
) -> Result<Arc<Vec<(Value, RoaringBitmap)>>, ApiError> {
    let key = format!("{}:{attribute}", reader.file.key);
    if let Some(values) = read_cache::get(&key, col.blocks[0].length) {
        return Ok(values);
    }
    let bytes = read_block(reader, &col.blocks[0]).await?;
    // Keep reads concurrent, and bound only their CPU-heavy dictionary
    // decodes. Busy queries perform their own work without a handoff.
    let value = crate::ann_dir::on_worker(async move { decode(&bytes) }).await?;
    if !keep {
        return Ok(Arc::new(value));
    }
    let charge = decoded_bytes(&value);
    Ok(read_cache::insert(&key, charge, value))
}
/// The heap and inline bytes a decoded dictionary holds, from the layout of what it allocates: a
/// `(Value, RoaringBitmap)` pair per distinct value, the value's strings and arrays, and each
/// bitmap's serialized size (its containers are about that).
fn decoded_bytes(values: &[(Value, RoaringBitmap)]) -> u64 {
    fn heap(value: &Value) -> usize {
        match value {
            Value::String(s) => s.capacity(),
            Value::Array(items) => {
                items.capacity() * size_of::<Value>() + items.iter().map(heap).sum::<usize>()
            }
            Value::Object(map) => map
                .iter()
                .map(|(k, v)| k.capacity() + size_of::<Value>() + heap(v))
                .sum(),
            _ => 0,
        }
    }
    let inline = size_of_val(values);
    let held: usize = values
        .iter()
        .map(|(value, rows)| heap(value) + rows.serialized_size())
        .sum();
    (inline + held) as u64
}
/// How many glob and regex predicates each path has answered, per segment, since the process
/// began: the dictionary before the trigram index opened, the dictionary after it, and
/// verification of the index's candidates. Read by tests through [`pattern_paths`], so a test can
/// assert which path ran instead of inferring it from the answer, which is the same on all three.
static PATTERN_PATHS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// `[dictionary without the index, dictionary after the index, verified candidates]`: see
/// [`PATTERN_PATHS`].
#[doc(hidden)]
pub fn pattern_paths() -> [u64; 3] {
    PATTERN_PATHS
        .each_ref()
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}
/// Waves of candidate verification the id-ordered path has run, per segment, since the process
/// began. Read by tests through [`pattern_waves`] to bound the sequential reads of a rare pattern.
static PATTERN_WAVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// How many verification waves [`ordered_pattern_rows`] has run: see [`PATTERN_WAVES`].
#[doc(hidden)]
pub fn pattern_waves() -> u64 {
    PATTERN_WAVES.load(std::sync::atomic::Ordering::Relaxed)
}
/// A filterable attribute's value dictionary in one segment, which a glob or regex predicate can
/// match once per distinct value instead of once per candidate row.
///
/// One unit prices every choice below: **bytes of JSON decoded**. The dictionary's block is stored
/// raw, so it costs its stored length; a docs block is zstd-compressed, so it costs its
/// uncompressed length (what verifying a row decodes). Only the trigram index is priced in bytes
/// read, because that is all it costs to open. A dictionary already decoded costs no bytes, and is
/// priced in matcher runs against matcher runs instead.
struct PatternDictionary {
    reader: ObjectReader,
    column: Column,
    attribute: String,
    /// What the dictionary costs to read and decode (its block's stored bytes).
    bytes: u64,
}
/// Decoded bytes an entry takes at most, per stored byte, for the decision to buy a dictionary
/// before it is read. A decoded entry is a 56-byte pair plus its string and bitmap; the shortest
/// stored entry (`["",[0]],`) is 9 bytes, so no stored byte decodes to more than 8. Measured
/// (round PD1b), 200,000-row dictionaries decode to 0.4 to 2.5 times their stored size. The charge
/// a decoded dictionary actually takes is its measured size ([`decoded_bytes`]).
const DECODED_PER_STORED: u64 = 8;
impl PatternDictionary {
    fn key(&self) -> String {
        format!("{}:{}", self.reader.file.key, self.attribute)
    }
    /// The decoded dictionary when the cache already holds it. A look: it does not refresh the
    /// entry, because a decision must not keep alive what it only asks about.
    fn resident(&self) -> Option<Arc<Vec<(Value, RoaringBitmap)>>> {
        read_cache::peek(&self.key())
    }
    /// Whether the cache would keep this dictionary once decoded. One it would refuse (or evict
    /// at once) is read and decoded again by every query that wants it, so it is never bought.
    fn holdable(&self) -> bool {
        read_cache::can_hold(self.bytes.saturating_mul(DECODED_PER_STORED))
    }
    /// Rows holding a value that passes the pattern `f` (or, for a negated pattern, that fails
    /// it) among those of `scope`, matching each distinct value once. A row's value is its whole
    /// attribute, so a row of several strings is in the bitmap of its one array, which passes
    /// when any string does, as in [`filter::matches`]. Rows with no value are `Null`'s.
    async fn rows(
        &self,
        f: &Filter,
        schema: &Schema,
        scope: &RoaringBitmap,
    ) -> Result<RoaringBitmap, ApiError> {
        let values = dictionary(&self.reader, &self.column, &self.attribute, true).await?;
        let mut out = RoaringBitmap::new();
        for (value, rows) in values.iter() {
            let passes = match filter::pattern_matches_value(f, value) {
                Some(passes) => passes?,
                None => {
                    let doc = Document::from_iter([(self.attribute.clone(), value.clone())]);
                    filter::matches(f, Some(&doc), None, schema)?
                }
            };
            if passes {
                out |= rows;
            }
        }
        Ok(out & scope)
    }
}
/// The segment's dictionary for `attribute`, when the attribute is filterable and has one.
async fn pattern_dictionary(
    store: &Storage,
    segment: &Segment,
    schema: &Schema,
    attribute: &str,
) -> Result<Option<PatternDictionary>, ApiError> {
    if schema.get(attribute).and_then(|cfg| cfg.filterable) != Some(true) {
        return Ok(None);
    }
    let Some(file) = segment.files.get("filters") else {
        return Ok(None);
    };
    let reader = ObjectReader::new(store, file);
    let dir = directory(&reader).await?;
    let Some(column) = dir.columns.get(attribute) else {
        return Ok(None);
    };
    let Some(bytes) = column.blocks.first().map(|b| b.length) else {
        return Ok(None);
    };
    Ok(Some(PatternDictionary {
        column: column.clone(),
        reader,
        attribute: attribute.to_owned(),
        bytes,
    }))
}
/// Bytes of JSON that verifying the rows `rows` decodes: their docs blocks, each once, at their
/// uncompressed length. Stops counting at `limit`, which is all a comparison needs.
fn verify_bytes(col: &Column, rows: &RoaringBitmap, limit: u64) -> Result<u64, ApiError> {
    let (mut bytes, mut iter) = (0u64, rows.iter());
    while let Some(row) = iter.next() {
        let block = row as usize / BLOCK_ROWS;
        let b = col.blocks.get(block).ok_or_else(corrupt)?;
        bytes += b.uncompressed_length.map_or(b.length, |n| n as u64);
        if bytes >= limit {
            break;
        }
        // The rest of this block is the same bytes.
        match u32::try_from((block + 1) * BLOCK_ROWS) {
            Ok(next) => iter.advance_to(next),
            Err(_) => break,
        }
    }
    Ok(bytes)
}
/// The docs column of `attribute`, which verifying rows reads.
async fn docs_column(
    store: &Storage,
    segment: &Segment,
    attribute: &str,
) -> Result<Option<Column>, ApiError> {
    let Some(docs) = segment.files.get("docs") else {
        return Ok(None);
    };
    let dir = directory(&ObjectReader::new(store, docs)).await?;
    Ok(dir.columns.get(attribute).cloned())
}
/// Bytes scanned or verified that a bought dictionary would have saved, kept in the decoded
/// cache (a cold cache starts it again at zero). `bought` is set when the counter paid for a
/// dictionary, so a later query that finds none resident knows it was evicted (or refused), and
/// starts the rental again instead of buying it at the first candidate block.
#[derive(Default)]
struct Rental {
    spent: std::sync::atomic::AtomicU64,
    bought: std::sync::atomic::AtomicBool,
}
/// The shared `verify-spend` rental of one dictionary, as `dictionary_cheaper` keeps it, for a
/// caller that verifies candidates in several steps: each step reports the block bytes it will
/// decode, and the rental says when they add up to the dictionary's cost, which is when to buy.
struct VerifyRental {
    shared: Option<Arc<Rental>>,
    /// Spent by this query alone, used when nothing is remembered between queries.
    local: std::cell::Cell<u64>,
    cost: u64,
}
impl VerifyRental {
    fn open(dict: &PatternDictionary) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        let key = format!("verify-spend:{}:{}", dict.reader.file.key, dict.attribute);
        let shared = read_cache::shared(&key, Rental::default);
        if let Some(spend) = &shared
            && spend.bought.swap(false, Relaxed)
        {
            // Bought, and gone: the dictionary was evicted. Start the rental over.
            spend.spent.store(0, Relaxed);
        }
        Self {
            shared,
            local: std::cell::Cell::new(0),
            cost: dict.bytes,
        }
    }
    /// The bytes still to spend before the dictionary is cheaper.
    fn remaining(&self) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        let spent = match &self.shared {
            Some(s) => s.spent.load(Relaxed),
            None => self.local.get(),
        };
        self.cost.saturating_sub(spent)
    }
    /// Record a step that decodes `bytes` (counted up to `remaining`); true when the dictionary
    /// is now the cheaper choice, which is remembered as bought.
    fn spend(&self, bytes: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if bytes >= self.remaining() {
            if let Some(s) = &self.shared {
                s.bought.store(true, Relaxed);
            }
            return true;
        }
        match &self.shared {
            Some(s) => s.spent.fetch_add(bytes, Relaxed),
            None => self.local.replace(self.local.get() + bytes),
        };
        false
    }
}
/// Whether a pattern predicate over `live` rows should match the segment's value dictionary
/// without opening its trigram index at all. Before the index is open, the query can see two
/// prices: opening the index reads all `index.size` bytes, once, and then serves every query from
/// memory; the dictionary reads its own bytes once, but every query then scans them. That is ski
/// rental: scan the dictionary while the bytes scanned in total stay under the index's size, then
/// open the index, which never pays more than twice the better choice and needs no tuned
/// constant. Around that:
/// - An open index is not rented against: [`dictionary_cheaper`] decides with its candidates.
/// - Verifying every live row decodes `verify_bytes(live)`; a dictionary that costs more than that
///   is never cheaper, so a narrow `live` (an `And` that narrowed it first) goes to the index.
/// - A dictionary already decoded costs no bytes: matcher runs decide, one per distinct value
///   against one per live row.
/// - With no counter that outlives the query (no cache, or a disk warm), nothing is remembered, so
///   the two reads are compared directly: the dictionary when it is the smaller.
async fn rent_dictionary(
    store: &Storage,
    segment: &Segment,
    index: &SegmentFile,
    dict: &PatternDictionary,
    live: &RoaringBitmap,
) -> Result<bool, ApiError> {
    // Looking, not reading: the query that uses the index records its own hit.
    if read_cache::peek::<crate::pattern::Trigrams>(&index.key).is_some() {
        return Ok(false);
    }
    if let Some(values) = dict.resident() {
        return Ok(values.len() as u64 <= live.len());
    }
    if let Some(col) = docs_column(store, segment, &dict.attribute).await?
        && verify_bytes(&col, live, dict.bytes)? < dict.bytes
    {
        return Ok(false);
    }
    let Some(rent) = read_cache::shared(&format!("dictionary-rent:{}", index.key), Rental::default)
    else {
        return Ok(dict.bytes <= index.size);
    };
    let spent = rent.spent.load(std::sync::atomic::Ordering::Relaxed);
    if spent.saturating_add(dict.bytes) > index.size {
        return Ok(false);
    }
    rent.spent
        .fetch_add(dict.bytes, std::sync::atomic::Ordering::Relaxed);
    Ok(true)
}
/// Whether, with the trigram index open and `candidates` its rows, matching the dictionary is
/// cheaper than verifying those rows' stored text. Verifying reads and decodes the docs blocks
/// the candidates sit in, every query; the dictionary reads and decodes its own block once, and
/// then the cache has it. A dictionary already decoded costs no read, so it is compared in
/// matcher runs: one per distinct value against one per candidate. One not yet decoded is ski
/// rental in bytes of JSON decoded: verify while all the block bytes decoded that way (this
/// query's and the earlier ones') stay under the dictionary's size, then decode it, which never
/// pays more than twice the better choice. A first query whose candidates alone span more block
/// bytes than the dictionary decodes it at once.
///
/// The rental restarts whenever a bought dictionary is not resident later (evicted, or the cache
/// refused it), so the two-times bound holds across evictions. A dictionary the cache could not
/// hold is never bought.
async fn dictionary_cheaper(
    store: &Storage,
    segment: &Segment,
    dict: &PatternDictionary,
    candidates: &RoaringBitmap,
) -> Result<bool, ApiError> {
    if candidates.is_empty() {
        return Ok(false);
    }
    if let Some(values) = dict.resident() {
        return Ok(values.len() as u64 <= candidates.len());
    }
    if !dict.holdable() {
        return Ok(false);
    }
    let Some(col) = docs_column(store, segment, &dict.attribute).await? else {
        return Ok(false);
    };
    let rental = VerifyRental::open(dict);
    Ok(rental.spend(verify_bytes(&col, candidates, rental.remaining())?))
}
/// Whether `f` is a plain glob, case-insensitive glob, or regex over one attribute: the shapes
/// [`ordered_pattern_rows`] serves.
pub(crate) fn is_ordered_pattern(f: &Filter) -> bool {
    matches!(
        f,
        Filter::Compare {
            op: bf_types::FilterOp::Regex | bf_types::FilterOp::Glob | bf_types::FilterOp::IGlob,
            ..
        }
    )
}
/// The first rows, in ID order, that a glob or regex predicate keeps, found without evaluating the
/// predicate across the whole segment: the trigram index narrows the rows, and the survivors'
/// stored text is verified in at most three sequential waves of 256-row blocks until `k` rows
/// match: one block, then enough blocks (by the first wave's hit rate, doubled) to finish, then
/// every candidate left. A rare pattern therefore costs two round trips more than verifying all
/// its candidates in one round, the old path.
///
/// `live` holds the rows the query may return (live and not shadowed by the WAL tail). The answer
/// holds every match in the waves read, at least the `k` first in ID order (`desc` reverses it)
/// unless fewer than `k` match; later matches are simply not looked for. `None` means the shape is
/// not served here (not a plain glob or regex, no trigram index, or the full result is already
/// cached), and the caller evaluates the predicate in full.
///
/// The dictionary rules are the full path's: the index is not opened when the rental says to
/// scan the dictionary, a resident dictionary is compared in matcher runs first, and each wave's
/// block bytes go to the same `verify-spend` counter as [`dictionary_cheaper`]'s, so the waves
/// and the full path share one rental. When it reaches the dictionary's cost, the dictionary is
/// matched against the candidates (at most twice the cost of choosing it at once).
pub(crate) async fn ordered_pattern_rows(
    store: &Storage,
    segment: &Segment,
    f: &Filter,
    schema: &Schema,
    live: &RoaringBitmap,
    desc: bool,
    k: usize,
) -> Result<Option<RoaringBitmap>, ApiError> {
    let Filter::Compare { attribute, .. } = f else {
        return Ok(None);
    };
    if !is_ordered_pattern(f) || k == 0 {
        return Ok(None);
    }
    let Some(file) = segment.files.get(&format!("trigram:{attribute}")) else {
        return Ok(None);
    };
    if read_cache::predicate(&filter_live_key(segment, f, schema)?).is_some() {
        return Ok(None);
    }
    // Race the trigram plan against the first block of live rows: when that block alone holds
    // `k` matches, they are the first `k` of the segment and the plan's reads are dropped.
    // The block is read once the plan has opened the index, not at once: a pattern the index
    // rules out (absent, or nearly so) ends within a read or two of the open, and would otherwise
    // pay a block read per segment for nothing.
    let (opened, wait) = tokio::sync::oneshot::channel();
    let plan = Box::pin(ordered_pattern_plan(
        store, segment, f, schema, live, desc, k, attribute, file, opened,
    ));
    let Some(spec) = speculative_block(store, segment, f, schema, live, desc, k, attribute, wait)
    else {
        return plan.await;
    };
    PATTERN_RACES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let spec = Box::pin(spec);
    match futures::future::select(plan, spec).await {
        futures::future::Either::Left((answer, _)) => answer,
        futures::future::Either::Right((Some(rows), _)) => {
            PATTERN_RACES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Some(rows))
        }
        futures::future::Either::Right((None, plan)) => plan.await,
    }
}
/// `[races started, races the block won]`: see [`ordered_pattern_rows`].
static PATTERN_RACES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// How many id-ordered pattern races started and how many the first block won, since the process
/// began. Read by tests.
#[doc(hidden)]
pub fn pattern_races() -> [u64; 2] {
    PATTERN_RACES
        .each_ref()
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}
/// The first block's worth of live rows in the order asked, verified while the trigram plan reads. `None`
/// when it cannot prove the page (fewer than `k` live rows in the block, so even all matching
/// could not fill it, or the block has fewer than `k` matches, or a read failed: the plan then
/// answers and reports its own error). Otherwise the block's matches, which are the segment's
/// first matches in the order asked: no earlier block holds a live row.
#[allow(clippy::too_many_arguments)]
fn speculative_block<'a>(
    store: &'a Storage,
    segment: &'a Segment,
    f: &'a Filter,
    schema: &'a Schema,
    live: &'a RoaringBitmap,
    desc: bool,
    k: usize,
    attribute: &'a str,
    opened: tokio::sync::oneshot::Receiver<()>,
) -> Option<impl std::future::Future<Output = Option<RoaringBitmap>> + Send + 'a> {
    // The first block's worth of live rows in the order asked (a prefix of the live rows, so
    // `k` matches in it are the first `k` of the segment). It spans one block, or two when the
    // first block holds fewer live rows than that (a segment's last block is usually short).
    let mut selected = RoaringBitmap::new();
    let (mut blocks, mut last) = (0, None);
    let mut rows: Box<dyn Iterator<Item = u32> + Send + '_> = if desc {
        Box::new(live.iter().rev())
    } else {
        Box::new(live.iter())
    };
    for row in rows.by_ref() {
        let block = row as usize / BLOCK_ROWS;
        if last != Some(block) {
            if blocks == 2 {
                break;
            }
            blocks += 1;
            last = Some(block);
        }
        selected.insert(row);
        if selected.len() as usize == BLOCK_ROWS {
            break;
        }
    }
    if (selected.len() as usize) < k {
        return None;
    }
    Some(async move {
        // A plan that ends without opening the index (a dictionary answer) drops the sender.
        opened.await.ok()?;
        let columns = std::collections::BTreeSet::from([attribute.to_string()]);
        let docs = projected_rows(store, segment, &selected, Some(&columns))
            .await
            .ok()?;
        let mut out = RoaringBitmap::new();
        for row in &selected {
            if filter::matches(f, docs.get(&row), None, schema).ok()? {
                out.insert(row);
            }
        }
        (out.len() >= k as u64).then_some(out)
    })
}
#[allow(clippy::too_many_arguments)]
async fn ordered_pattern_plan(
    store: &Storage,
    segment: &Segment,
    f: &Filter,
    schema: &Schema,
    live: &RoaringBitmap,
    desc: bool,
    k: usize,
    attribute: &str,
    file: &SegmentFile,
    opened: tokio::sync::oneshot::Sender<()>,
) -> Result<Option<RoaringBitmap>, ApiError> {
    let dict = pattern_dictionary(store, segment, schema, attribute).await?;
    if let Some(dict) = &dict
        && rent_dictionary(store, segment, file, dict, live).await?
    {
        PATTERN_PATHS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Ok(Some(dict.rows(f, schema, live).await?));
    }
    let index = trigram_index(store, file).await?;
    // Release the first block's read: see `ordered_pattern_rows`.
    let _ = opened.send(());
    let candidates = index.candidates(store, f, live).await?;
    if candidates.is_empty() {
        return Ok(Some(candidates));
    }
    // The dictionary and its rental, exactly as `dictionary_cheaper` has them: a resident
    // dictionary is compared in matcher runs, one that cannot be held is never bought, and the
    // rest is ski rental on the shared `verify-spend` counter, which these waves feed.
    let mut rental = None;
    let mut column = None;
    if let Some(dict) = &dict {
        if let Some(values) = dict.resident() {
            if values.len() as u64 <= candidates.len() {
                PATTERN_PATHS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(Some(dict.rows(f, schema, &candidates).await?));
            }
        } else if dict.holdable() {
            column = docs_column(store, segment, attribute).await?;
            if column.is_some() {
                rental = Some(VerifyRental::open(dict));
            }
        }
    }
    PATTERN_PATHS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let ids = ids(store, segment).await?;
    let columns = std::collections::BTreeSet::from([attribute.to_string()]);
    let mut out = RoaringBitmap::new();
    let mut rows: Box<dyn Iterator<Item = u32> + Send> = if desc {
        Box::new(candidates.iter().rev())
    } else {
        Box::new(candidates.iter())
    };
    let mut pending = rows.next();
    let (mut wave, mut blocks_done, mut round) = (1usize, 0usize, 0usize);
    while pending.is_some() {
        // Take `wave` blocks of candidates.
        let mut selected = RoaringBitmap::new();
        let (mut blocks, mut last) = (0, None);
        while let Some(row) = pending {
            let block = row as usize / BLOCK_ROWS;
            if last != Some(block) {
                if blocks == wave {
                    break;
                }
                blocks += 1;
                last = Some(block);
            }
            selected.insert(row);
            pending = rows.next();
        }
        blocks_done += blocks;
        PATTERN_WAVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let (Some(dict), Some(col), Some(rental)) = (&dict, &column, &rental)
            && out.len() < k as u64
            && rental.spend(verify_bytes(col, &selected, rental.remaining())?)
        {
            // Verifying cost what the dictionary does: match it against the candidates.
            PATTERN_PATHS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(Some(dict.rows(f, schema, &candidates).await?));
        }
        let docs = projected_documents(store, segment, &selected, Some(&columns)).await?;
        for row in &selected {
            if filter::matches(f, docs.get(&ids[row as usize]), None, schema)? {
                out.insert(row);
            }
        }
        if out.len() >= k as u64 {
            break;
        }
        round += 1;
        wave = if round == 1 {
            // Size the second wave from the first one's hit rate, twice over so it usually
            // finishes the job. No hit at all means a rare pattern: read the rest at once.
            match (k as u64 - out.len()).checked_mul(2 * blocks_done as u64) {
                Some(n) if !out.is_empty() => (n.div_ceil(out.len()) as usize).max(2),
                _ => usize::MAX,
            }
        } else {
            // Three sequential reads at most (one block, a sized wave, the rest): a rare pattern
            // costs two round trips more than verifying every candidate at once, the old path.
            usize::MAX
        };
    }
    Ok(Some(out))
}
pub(crate) fn filter_rows<'a>(
    store: &'a Storage,
    segment: &'a Segment,
    f: &'a Filter,
    schema: &'a Schema,
    live: &'a RoaringBitmap,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<RoaringBitmap, ApiError>> + Send + 'a>>
{
    Box::pin(async move {
        match f {
            Filter::And(fs) => {
                let mut out = live.clone();
                for f in fs {
                    out &= filter_rows(store, segment, f, schema, &out).await?;
                }
                Ok(out)
            }
            Filter::Or(fs) => {
                let mut out = RoaringBitmap::new();
                for f in fs {
                    out |= filter_rows(store, segment, f, schema, live).await?;
                }
                Ok(out)
            }
            Filter::Not(f) => Ok(live - filter_rows(store, segment, f, schema, live).await?),
            Filter::Compare {
                attribute,
                op,
                value,
                params,
            } => {
                if attribute == "id"
                    && let Some(rows) =
                        id_predicate::evaluate(store, segment, *op, value, schema, live).await?
                {
                    return Ok(rows);
                }
                if matches!(
                    op,
                    bf_types::FilterOp::ContainsAllTokens
                        | bf_types::FilterOp::ContainsAnyToken
                        | bf_types::FilterOp::ContainsTokenSequence
                ) && seg_text_matches(segment, schema, attribute)
                    && let Some(file) = segment.files.get(&format!("fts:{attribute}"))
                {
                    let cfg = schema[attribute].text_config().expect("validated FTS");
                    let query = bf_text::Query::new(
                        crate::text::tokens(value, &cfg),
                        crate::text::prefix(params.as_ref()),
                    );
                    let reader = text_index(store, file).await?;
                    let rows = match op {
                        bf_types::FilterOp::ContainsAllTokens => {
                            reader.contains_all_tokens(&query).await
                        }
                        bf_types::FilterOp::ContainsAnyToken => {
                            reader.contains_any_token(&query).await
                        }
                        _ => reader.contains_token_sequence(&query).await,
                    }
                    .map_err(index_error)?;
                    return Ok(rows & live);
                }
                if matches!(
                    op,
                    bf_types::FilterOp::Fuzzy
                        | bf_types::FilterOp::Regex
                        | bf_types::FilterOp::Glob
                        | bf_types::FilterOp::NotGlob
                        | bf_types::FilterOp::IGlob
                        | bf_types::FilterOp::NotIGlob
                ) && let Some(file) = segment.files.get(&format!("trigram:{attribute}"))
                {
                    // A glob or regex over a filterable attribute can be matched once per
                    // distinct value instead of once per row (fuzzy cannot: it has no dictionary).
                    let dict = if *op == bf_types::FilterOp::Fuzzy {
                        None
                    } else {
                        pattern_dictionary(store, segment, schema, attribute).await?
                    };
                    if let Some(dict) = &dict
                        && rent_dictionary(store, segment, file, dict, live).await?
                    {
                        PATTERN_PATHS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return dict.rows(f, schema, live).await;
                    }
                    let index = trigram_index(store, file).await?;
                    let candidates = index.candidates(store, f, live).await?;
                    if let Some(dict) = &dict
                        && dictionary_cheaper(store, segment, dict, &candidates).await?
                    {
                        // A negated pattern passes the rows the positive one does not match, which
                        // the candidates (a superset of the positive matches) do not bound.
                        let negated = matches!(
                            op,
                            bf_types::FilterOp::NotGlob | bf_types::FilterOp::NotIGlob
                        );
                        PATTERN_PATHS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return dict
                            .rows(f, schema, if negated { live } else { &candidates })
                            .await;
                    }
                    PATTERN_PATHS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let columns = std::collections::BTreeSet::from([attribute.clone()]);
                    let docs =
                        projected_documents(store, segment, &candidates, Some(&columns)).await?;
                    let ids = ids(store, segment).await?;
                    let mut out = RoaringBitmap::new();
                    for row in &candidates {
                        if filter::matches(f, docs.get(&ids[row as usize]), None, schema)? {
                            out.insert(row);
                        }
                    }
                    return Ok(
                        if matches!(
                            op,
                            bf_types::FilterOp::NotGlob | bf_types::FilterOp::NotIGlob
                        ) {
                            live - (candidates - out)
                        } else {
                            out
                        },
                    );
                }
                let reader =
                    ObjectReader::new(store, segment.files.get("filters").ok_or_else(corrupt)?);
                let dir = directory(&reader).await?;
                let Some(col) = dir.columns.get(attribute) else {
                    let columns = std::collections::BTreeSet::from([attribute.clone()]);
                    let docs = projected_documents(store, segment, live, Some(&columns)).await?;
                    let ids = ids(store, segment).await?;
                    let mut out = RoaringBitmap::new();
                    for row in live {
                        if filter::matches(f, docs.get(&ids[row as usize]), None, schema)? {
                            out.insert(row);
                        }
                    }
                    return Ok(out);
                };
                let values = dictionary(&reader, col, attribute, true).await?;
                let mut out = RoaringBitmap::new();
                // Sorted dictionary runs permit binary seeks for scalar ranges.
                // Canonicalization preserves datetime, UUID, and exact integer ordering.
                use bf_types::FilterOp::*;
                if matches!(op, Eq | NotEq | Lt | Lte | Gt | Gte) {
                    let operand =
                        if let Some(t) = schema.get(attribute).and_then(|s| s.data_type.as_ref()) {
                            crate::write::normalize_value(value, t)?
                        } else {
                            value.clone()
                        };
                    let low = values.partition_point(|(v, _)| filter::compare(v, &operand).is_lt());
                    let high =
                        values.partition_point(|(v, _)| !filter::compare(v, &operand).is_gt());
                    let range = match op {
                        Eq | NotEq => low..high,
                        Lt => 0..low,
                        Lte => 0..high,
                        Gt => high..values.len(),
                        Gte => low..values.len(),
                        _ => unreachable!(),
                    };
                    for (_, rows) in &values[range] {
                        out |= rows;
                    }
                    return Ok(if *op == NotEq { live - out } else { out & live });
                }
                for (value, rows) in values.iter() {
                    let doc = Document::from_iter([(attribute.clone(), value.clone())]);
                    if filter::matches(f, Some(&doc), None, schema)? {
                        out |= rows;
                    }
                }
                Ok(out & live)
            }
        }
    })
}

fn segment_id() -> String {
    const ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
    let random = uuid::Uuid::new_v4().as_u128() & ((1u128 << 80) - 1);
    let mut bits = ((chrono::Utc::now().timestamp_millis() as u128) << 80) | random;
    let mut out = [b'0'; 26];
    for ch in out.iter_mut().rev() {
        *ch = ALPHABET[(bits & 31) as usize];
        bits >>= 5;
    }
    String::from_utf8(out.to_vec()).expect("ASCII ULID")
}

pub(crate) fn vector_metric(metric: bf_types::DistanceMetric) -> bf_vector::Metric {
    match metric {
        bf_types::DistanceMetric::CosineDistance => bf_vector::Metric::CosineDistance,
        bf_types::DistanceMetric::EuclideanSquared => bf_vector::Metric::EuclideanSquared,
    }
}
impl bf_vector::RangeRead for ObjectReader {
    async fn read_batch(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        ObjectReader::read_batch(self, ranges).await
    }
    async fn read_batch_sparse(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        ObjectReader::read_batch_sparse(self, ranges).await
    }
    async fn read_batch_rows(
        &self,
        ranges: Vec<Range<u64>>,
        unit: usize,
    ) -> io::Result<Vec<Bytes>> {
        ObjectReader::read_batch_rows(self, ranges, unit).await
    }
    async fn read_batch_exact(
        &self,
        ranges: Vec<Range<u64>>,
        gap: u64,
        max: u64,
    ) -> io::Result<Vec<Bytes>> {
        ObjectReader::read_batch_exact(self, ranges, gap, max).await
    }
    fn len(&self) -> u64 {
        self.file.size
    }
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        ObjectReader::read(self, range).await
    }
    fn caches_blocks(&self) -> bool {
        true
    }
}

#[async_trait::async_trait]
impl bf_text::RangeRead for ObjectReader {
    async fn read_batch(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        ObjectReader::read_batch(self, ranges).await
    }
    fn len(&self) -> u64 {
        self.file.size
    }
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        ObjectReader::read(self, range).await
    }
}
/// Whether a segment's text configuration for `attribute` is the namespace's. The same stored
/// value parses to the same configuration, and a query asks this once per segment and clause, so
/// the stored values are compared first and only differing ones are parsed.
pub(crate) fn seg_text_matches(segment: &Segment, schema: &Schema, attribute: &str) -> bool {
    let (own, current) = (segment.schema.get(attribute), schema.get(attribute));
    if let (Some(own), Some(current)) = (own, current)
        && own.full_text_search == current.full_text_search
    {
        return true;
    }
    own.and_then(|s| s.text_config()) == current.and_then(|s| s.text_config())
}

#[cfg(test)]
mod id_filter_tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn filter_round_trips_and_has_a_tiny_false_positive_rate() {
        let ids: Vec<Id> = (0..50_000u64).map(|n| Id::Uint(n * 3 + 1_000)).collect();
        let filter = IdFilter::build(&ids);
        let again = IdFilter::from_bytes(&filter.to_bytes()).expect("decodes");
        assert_eq!((&again.min, &again.max), (&ids[0], ids.last().unwrap()));
        let present: BTreeSet<Id> = ids.iter().step_by(7).cloned().collect();
        assert_eq!(
            again.candidates(&present).len(),
            present.len(),
            "no false negatives"
        );
        // IDs outside the range never reach the Bloom filter; inside it, almost none pass.
        let outside: BTreeSet<Id> = (0..1_000u64).map(Id::Uint).collect();
        assert!(again.candidates(&outside).is_empty());
        let absent: BTreeSet<Id> = (0..200_000u64).map(|n| Id::Uint(n * 3 + 1_001)).collect();
        let false_positives = again.candidates(&absent).len();
        assert!(
            false_positives < 20,
            "{false_positives} false positives in 200,000"
        );
        assert!(IdFilter::from_bytes(b"BFIF0001").is_none());
    }

    #[test]
    fn string_ids_and_corrupt_bytes() {
        let mut ids: Vec<Id> = (0..1_000)
            .map(|n| Id::String(format!("doc-{n:05}")))
            .collect();
        ids.sort();
        let filter = IdFilter::from_bytes(&IdFilter::build(&ids).to_bytes()).unwrap();
        let wanted: BTreeSet<Id> = ids.iter().cloned().collect();
        assert_eq!(filter.candidates(&wanted).len(), 1_000);
        assert!(IdFilter::from_bytes(&[0u8; 40]).is_none());
    }
}

#[cfg(test)]
#[path = "document_tests.rs"]
mod document_tests;

#[cfg(test)]
mod build_parallel_tests {
    use super::*;
    use serde_json::json;

    /// The column build before typed keys: a `BTreeMap` keyed by each value's JSON text.
    fn filter_values_reference(rows: &[&Document], name: &str) -> Vec<(Value, RoaringBitmap)> {
        let mut values: BTreeMap<String, (Value, RoaringBitmap)> = BTreeMap::new();
        for (row, doc) in rows.iter().enumerate() {
            let value = doc.get(name).unwrap_or(&Value::Null);
            values
                .entry(value.to_string())
                .or_insert_with(|| (value.clone(), RoaringBitmap::new()))
                .1
                .insert(row as u32);
        }
        let mut values: Vec<_> = values.into_values().collect();
        values.sort_by(|a, b| filter::compare(&a.0, &b.0));
        values
    }

    fn docs(values: Vec<Value>) -> Vec<Document> {
        values
            .into_iter()
            .map(|v| {
                let mut d = Document::new();
                d.insert("a".into(), v);
                d
            })
            .collect()
    }

    #[test]
    fn typed_filter_keys_encode_the_same_bytes_as_text_keys() {
        let mut values = vec![
            json!(null),
            json!(true),
            json!(false),
            json!(0),
            json!(0.0),
            json!(-0.0),
            json!(1),
            json!(1.0),
            json!(-1),
            json!(-1.5),
            json!(u64::MAX),
            json!(i64::MIN),
            json!(2.5e300),
            json!("1"),
            json!("null"),
            json!("a\"b"),
            json!(""),
            json!([1, 2]),
            json!([1.0, 2.0]),
            json!(["x"]),
            json!({"k": 1}),
            json!([]),
        ];
        // Repeats, in a scrambled order, so rows share values.
        let base = values.clone();
        for i in 0..200 {
            values.push(base[(i * 7 + i / 3) % base.len()].clone());
        }
        let rows = docs(values);
        let refs: Vec<&Document> = rows.iter().collect();
        let want = encode(&filter_values_reference(&refs, "a")).unwrap();
        let got = encode(&filter_values(&refs, "a")).unwrap();
        assert_eq!(
            String::from_utf8_lossy(&want),
            String::from_utf8_lossy(&got)
        );
        // A column absent from every document is all null.
        let want = encode(&filter_values_reference(&refs, "missing")).unwrap();
        assert_eq!(want, encode(&filter_values(&refs, "missing")).unwrap());
    }

    #[test]
    fn parallel_packing_matches_a_serial_loop_and_reports_the_first_bad_row() {
        let dims = 8;
        let dtype = bf_vector::VectorType::F16;
        let mut rows: Vec<Document> = (0..1500)
            .map(|i| {
                let mut d = Document::new();
                if i % 11 != 0 {
                    let v: Vec<f32> = (0..dims)
                        .map(|k| ((i * 13 + k) % 17) as f32 * 0.25)
                        .collect();
                    d.insert("vector".into(), json!(v));
                }
                d
            })
            .collect();
        let refs: Vec<&Document> = rows.iter().collect();
        let mut serial = PackedColumn::new(dims, dtype);
        for (i, row) in refs.iter().enumerate() {
            if let Some(v) = row.get("vector").filter(|v| !v.is_null()) {
                serial
                    .push(i as u32, &bf_types::decode_vector(v).unwrap())
                    .unwrap();
            }
        }
        let got = pack_documents(&refs, "vector", dims, dtype).unwrap();
        assert_eq!((got.rows, got.data), (serial.rows, serial.data));
        // Two bad rows in different chunks: the lower row's error comes back.
        rows[300].insert("vector".into(), json!([1.0, 2.0, 3.0]));
        rows[1200].insert("vector".into(), json!("!!not base64!!"));
        let refs: Vec<&Document> = rows.iter().collect();
        let err = pack_documents(&refs, "vector", dims, dtype).err().unwrap();
        assert_ne!(err.to_string(), "invalid base64 vector");
    }
}
