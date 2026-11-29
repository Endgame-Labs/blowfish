use std::{future::Future, io, ops::Range};

use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream};

/// Immutable object range reader. Implementations must return exactly the
/// requested bytes, or an error. An index assumes its object never changes.
/// The default batch implementation reads up to 32 ranges concurrently.
pub trait RangeRead: Send + Sync {
    /// Object length, already known from segment metadata or an object HEAD.
    fn len(&self) -> u64;
    /// Whether the source contains no bytes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Fetch an exclusive byte range.
    fn read(&self, range: Range<u64>) -> impl Future<Output = io::Result<Bytes>> + Send;
    /// Whether every byte comes from a local immutable file mapped in memory, never from the network
    /// or a block cache. An index then checks each stored vector row's checksum when it first
    /// reads the row, and not on every later read: what the first check cannot see is a flip in
    /// memory, or a change to the file, after it. Sources that fetch bytes (object storage, a disk
    /// cache) return `false` and keep a checksum on every read.
    fn local_immutable(&self) -> bool {
        false
    }
    /// Fetch ranges in input order. Override to coalesce or share cache misses.
    fn read_batch(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> impl Future<Output = io::Result<Vec<Bytes>>> + Send {
        async move {
            stream::iter(ranges.into_iter().map(|range| self.read(range)))
                .buffered(32)
                .try_collect()
                .await
        }
    }
    /// Whether the reader serves ranges from a block cache that fetches whole blocks and
    /// coalesces missing ones itself. Callers then pass ranges as they are instead of merging
    /// nearby ones: merging saves no request, and a merged range spanning several cached blocks
    /// is copied, where a range inside one block is a slice of it.
    fn caches_blocks(&self) -> bool {
        false
    }
    /// Fetch ranges in input order for a scan that will not read their neighbors: a caching
    /// reader fetches and caches exactly these ranges (merging ranges at most `gap` bytes
    /// apart into reads of at most `max` bytes) instead of whole blocks. Others read them as
    /// [`RangeRead::read_batch`] does.
    fn read_batch_exact(
        &self,
        ranges: Vec<Range<u64>>,
        gap: u64,
        max: u64,
    ) -> impl Future<Output = io::Result<Vec<Bytes>>> + Send {
        let _ = (gap, max);
        self.read_batch(ranges)
    }
    /// Fetch ranges that are small and scattered in the object (a rerank's vectors), in
    /// input order. A caching reader can fetch them in smaller blocks than it uses for scans.
    fn read_batch_sparse(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> impl Future<Output = io::Result<Vec<Bytes>>> + Send {
        self.read_batch(ranges)
    }
}

impl RangeRead for Bytes {
    fn len(&self) -> u64 {
        Bytes::len(self) as u64
    }
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        let range = checked_range(range, Bytes::len(self))?;
        Ok(self.slice(range))
    }
}
impl RangeRead for Vec<u8> {
    fn len(&self) -> u64 {
        Vec::len(self) as u64
    }
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        Ok(Bytes::copy_from_slice(
            &self[checked_range(range, Vec::len(self))?],
        ))
    }
}
impl<R: RangeRead + ?Sized> RangeRead for std::sync::Arc<R> {
    fn len(&self) -> u64 {
        (**self).len()
    }
    fn read(&self, range: Range<u64>) -> impl Future<Output = io::Result<Bytes>> + Send {
        (**self).read(range)
    }
    fn read_batch(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> impl Future<Output = io::Result<Vec<Bytes>>> + Send {
        (**self).read_batch(ranges)
    }
    fn read_batch_sparse(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> impl Future<Output = io::Result<Vec<Bytes>>> + Send {
        (**self).read_batch_sparse(ranges)
    }
    fn caches_blocks(&self) -> bool {
        (**self).caches_blocks()
    }
    fn local_immutable(&self) -> bool {
        (**self).local_immutable()
    }
    fn read_batch_exact(
        &self,
        ranges: Vec<Range<u64>>,
        gap: u64,
        max: u64,
    ) -> impl Future<Output = io::Result<Vec<Bytes>>> + Send {
        (**self).read_batch_exact(ranges, gap, max)
    }
}
fn checked_range(range: Range<u64>, len: usize) -> io::Result<Range<usize>> {
    if range.start > range.end || range.end > len as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "range exceeds object",
        ));
    }
    Ok(range.start as usize..range.end as usize)
}
