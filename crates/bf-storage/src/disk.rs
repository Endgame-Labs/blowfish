//! Disposable, checksummed, file-per-block LRU storage. All calls run on blocking workers.
use bytes::Bytes;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

/// Magic (8 bytes) followed by a CRC-32 of the payload and four reserved bytes.
const HEADER: usize = 16;
const MAGIC: &[u8; 8] = b"BFCACHE2";

pub(crate) fn digest(input: impl AsRef<[u8]>) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(input.as_ref()) {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 15) as usize] as char);
    }
    out
}

/// Read and verify one cache file. Runs without any lock held. The buffer is allocated
/// at its exact size, so the returned `Bytes` retains no spare capacity.
pub(crate) fn read_block(path: &Path, expected: usize) -> Option<Bytes> {
    let mut file = File::open(path).ok()?;
    let mut bytes = vec![0u8; HEADER + expected];
    file.read_exact(&mut bytes).ok()?;
    // A longer file is corrupt: it cannot be a block of the expected size.
    let mut extra = [0u8; 1];
    if file.read(&mut extra).ok()? != 0 {
        return None;
    }
    let crc = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    (&bytes[..8] == MAGIC && crc32fast::hash(&bytes[HEADER..]) == crc)
        .then(|| Bytes::from(bytes).slice(HEADER..))
}

pub(crate) struct Disk {
    dir: PathBuf,
    budget: u64,
    bytes: u64,
    reported: u64,
    clock: u64,
    entries: HashMap<String, (u64, u64)>,
    order: BTreeSet<(u64, String)>,
    /// Names whose files are being written outside the lock. Their bytes are already in `bytes`,
    /// and lookups cannot see them until `commit`.
    inflight: HashSet<String>,
    /// Reservations dropped without `commit` (a panic between reserve and commit). Their `Drop`
    /// cannot take the index lock, so it parks them here and the next call settles them.
    abandoned: Arc<Mutex<Vec<(String, u64)>>>,
    _lock: File,
}

/// A block's place in the cache, reserved under the index lock. The file is written with
/// [`Reservation::write`] and no lock held, then published with [`Disk::commit`].
pub(crate) struct Reservation {
    name: String,
    size: u64,
    tmp: PathBuf,
    path: PathBuf,
    done: bool,
    abandoned: Arc<Mutex<Vec<(String, u64)>>>,
}

impl Drop for Reservation {
    /// An uncommitted reservation gives its bytes and name back (at the next index call) and
    /// removes its temp file, and its renamed file if `write` finished: the name is reserved, so
    /// no published entry can own that path, and an untracked file would hold disk the budget no
    /// longer counts.
    fn drop(&mut self) {
        if !self.done {
            let _ = fs::remove_file(&self.tmp);
            let _ = fs::remove_file(&self.path);
            self.abandoned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((self.name.clone(), self.size));
        }
    }
}

impl Reservation {
    /// Create, fill, and rename the file. A reader can only find the block after `commit`, and the
    /// rename is atomic, so nobody sees a partial file.
    pub(crate) fn write(&self, value: &Bytes) -> io::Result<()> {
        let result = (|| {
            let mut file = File::create(&self.tmp)?;
            file.write_all(MAGIC)?;
            file.write_all(&crc32fast::hash(value).to_le_bytes())?;
            file.write_all(&[0u8; 4])?;
            file.write_all(value)?;
            file.flush()?;
            fs::rename(&self.tmp, &self.path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&self.tmp);
        }
        result
    }
}

impl Disk {
    pub(crate) fn open(dir: &Path, namespace: &str, budget: u64) -> io::Result<Self> {
        let dir = dir.join(digest(namespace));
        fs::create_dir_all(&dir)?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("lock"))?;
        lock.try_lock().map_err(io::Error::other)?;
        let mut disk = Self {
            dir,
            budget,
            bytes: 0,
            reported: 0,
            clock: 0,
            entries: HashMap::new(),
            order: BTreeSet::new(),
            inflight: HashSet::new(),
            abandoned: Arc::default(),
            _lock: lock,
        };
        let mut files = Vec::new();
        for entry in fs::read_dir(&disk.dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".tmp") {
                fs::remove_file(entry.path())?;
            } else if name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit()) {
                let meta = entry.metadata()?;
                if meta.is_file() {
                    files.push((meta.modified()?, name, meta.len()));
                }
            }
        }
        files.sort();
        for (_, name, size) in files {
            disk.track(name, size);
        }
        disk.evict(0)?;
        disk.publish_bytes();
        Ok(disk)
    }

    fn publish_bytes(&mut self) {
        metrics::gauge!("blowfish_cache_bytes", "tier" => "disk")
            .increment(self.bytes as f64 - self.reported as f64);
        self.reported = self.bytes;
    }

    fn track(&mut self, name: String, size: u64) {
        self.clock += 1;
        self.entries.insert(name.clone(), (size, self.clock));
        self.order.insert((self.clock, name));
        self.bytes += size;
    }

    /// Settle reservations that were dropped without `commit`.
    fn settle_abandoned(&mut self) {
        let dropped =
            std::mem::take(&mut *self.abandoned.lock().unwrap_or_else(|e| e.into_inner()));
        for (name, size) in dropped {
            if self.inflight.remove(&name) {
                self.bytes -= size;
            }
        }
        if self.bytes != self.reported {
            self.publish_bytes();
        }
    }

    fn remove(&mut self, name: &str) -> io::Result<()> {
        match fs::remove_file(self.dir.join(name)) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        if let Some((size, clock)) = self.entries.remove(name) {
            self.order.remove(&(clock, name.to_owned()));
            self.bytes -= size;
        }
        Ok(())
    }

    fn evict(&mut self, incoming: u64) -> io::Result<()> {
        while self.bytes.saturating_add(incoming) > self.budget {
            let Some((_, name)) = self.order.first().cloned() else {
                break;
            };
            self.remove(&name)?;
            metrics::counter!("blowfish_cache_evictions_total", "tier" => "disk").increment(1);
        }
        Ok(())
    }

    /// Delete every cached block (bench cold-cache runs).
    pub(crate) fn clear(&mut self) {
        let names: Vec<String> = self.entries.keys().cloned().collect();
        for name in names {
            let _ = self.remove(&name);
        }
        self.publish_bytes();
    }

    /// Path of a tracked block, without touching the file.
    pub(crate) fn locate(&self, name: &str) -> Option<PathBuf> {
        self.entries.contains_key(name).then(|| self.dir.join(name))
    }

    /// Record a successful read (LRU touch) or drop a block that failed verification.
    pub(crate) fn finish_read(&mut self, name: &str, ok: bool) {
        if ok {
            if let Some(&(size, clock)) = self.entries.get(name) {
                self.order.remove(&(clock, name.to_owned()));
                self.clock += 1;
                self.order.insert((self.clock, name.to_owned()));
                self.entries.insert(name.to_owned(), (size, self.clock));
            }
        } else if !self.inflight.contains(name) {
            // A name in flight was evicted and is being re-filled: the failed read saw the old
            // file, and the new one must not be unlinked.
            let _ = self.remove(name);
            self.publish_bytes();
        }
    }

    /// Make room for a block and claim its name, or `None` if it is too big, already cached, or
    /// already being written. Evicts under the lock (an unlink is cheap), but writes nothing.
    pub(crate) fn reserve(&mut self, name: &str, len: usize) -> Option<Reservation> {
        self.settle_abandoned();
        let size = (HEADER + len) as u64;
        if size > self.budget || self.entries.contains_key(name) || self.inflight.contains(name) {
            return None;
        }
        // A failed eviction only means the cache may run over budget for a moment: skip the write.
        let evicted = self.evict(size);
        self.publish_bytes();
        // Reserved bytes cannot be evicted, so once committed blocks run out the block does not
        // fit: peak use never passes the budget.
        if evicted.is_err() || self.bytes + size > self.budget {
            return None;
        }
        self.bytes += size;
        self.inflight.insert(name.to_owned());
        self.publish_bytes();
        Some(Reservation {
            name: name.to_owned(),
            size,
            tmp: self.dir.join(format!("{name}.tmp")),
            path: self.dir.join(name),
            done: false,
            abandoned: self.abandoned.clone(),
        })
    }

    /// Publish a written block (`ok`) or give its bytes back.
    pub(crate) fn commit(&mut self, mut r: Reservation, ok: bool) {
        self.settle_abandoned();
        r.done = true;
        self.inflight.remove(&r.name);
        if ok {
            self.clock += 1;
            self.entries.insert(r.name.clone(), (r.size, self.clock));
            self.order.insert((self.clock, r.name.clone()));
        } else {
            self.bytes -= r.size;
        }
        self.publish_bytes();
    }

    /// Reserve, write, and commit one block while holding the lock (tests and simple callers).
    #[cfg(test)]
    pub(crate) fn insert(&mut self, name: &str, value: &Bytes) -> io::Result<()> {
        let Some(r) = self.reserve(name, value.len()) else {
            return Ok(());
        };
        let result = r.write(value);
        self.commit(r, result.is_ok());
        result
    }
}
impl Drop for Disk {
    fn drop(&mut self) {
        metrics::gauge!("blowfish_cache_bytes", "tier" => "disk").decrement(self.reported as f64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    fn block(i: usize) -> Bytes {
        Bytes::from(vec![(i % 251) as u8; 4000])
    }

    fn tmp() -> tempfile::TempDir {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch/c53b-tests");
        fs::create_dir_all(&root).unwrap();
        tempfile::tempdir_in(root).unwrap()
    }

    fn open(dir: &Path, budget: u64) -> Disk {
        Disk::open(dir, "ns", budget).unwrap()
    }

    /// Writers fill blocks outside the lock while readers look them up and read them: a located
    /// block is always complete and correct, and every filled block is found afterwards.
    #[test]
    fn concurrent_fills_and_reads_never_see_a_partial_file() {
        let dir = tmp();
        let disk = Arc::new(Mutex::new(open(dir.path(), 1 << 30)));
        let done = Arc::new(AtomicBool::new(false));
        let total = 400;
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let (disk, done) = (disk.clone(), done.clone());
                std::thread::spawn(move || {
                    let mut seen = 0usize;
                    while !done.load(Ordering::SeqCst) {
                        for i in 0..total {
                            let name = digest(i.to_string());
                            let path = disk.lock().unwrap().locate(&name);
                            if let Some(path) = path {
                                let got = read_block(&path, 4000)
                                    .unwrap_or_else(|| panic!("partial or corrupt block {i}"));
                                assert_eq!(got, block(i));
                                seen += 1;
                            }
                        }
                    }
                    seen
                })
            })
            .collect();
        let writers: Vec<_> = (0..4)
            .map(|w| {
                let disk = disk.clone();
                std::thread::spawn(move || {
                    for i in (w..total).step_by(4) {
                        let name = digest(i.to_string());
                        let r = disk.lock().unwrap().reserve(&name, 4000);
                        let r = r.expect("fresh block reserves");
                        let ok = r.write(&block(i)).is_ok();
                        disk.lock().unwrap().commit(r, ok);
                    }
                })
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        done.store(true, Ordering::SeqCst);
        for r in readers {
            r.join().unwrap();
        }
        let disk = disk.lock().unwrap();
        for i in 0..total {
            let path = disk
                .locate(&digest(i.to_string()))
                .expect("filled block is tracked");
            assert_eq!(read_block(&path, 4000).unwrap(), block(i));
        }
        assert_eq!(disk.bytes, total as u64 * (HEADER as u64 + 4000));
        assert!(
            fs::read_dir(&disk.dir).unwrap().all(|e| !e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".tmp"))
        );
    }

    #[test]
    fn a_reserved_block_is_invisible_until_commit_and_not_reserved_twice() {
        let dir = tmp();
        let mut disk = open(dir.path(), 1 << 20);
        let name = digest("a");
        let r = disk.reserve(&name, 100).unwrap();
        assert!(disk.locate(&name).is_none());
        assert!(
            disk.reserve(&name, 100).is_none(),
            "an in-flight name is not reserved again"
        );
        r.write(&Bytes::from(vec![7u8; 100])).unwrap();
        assert!(
            disk.locate(&name).is_none(),
            "written but not yet published"
        );
        disk.commit(r, true);
        assert!(disk.locate(&name).is_some());
        assert!(
            disk.reserve(&name, 100).is_none(),
            "a cached name is not reserved again"
        );
    }

    #[test]
    fn a_failed_write_returns_its_bytes_and_leaves_no_file() {
        let dir = tmp();
        let mut disk = open(dir.path(), 1 << 20);
        let name = digest("b");
        let r = disk.reserve(&name, 100).unwrap();
        assert_eq!(disk.bytes, HEADER as u64 + 100);
        fs::remove_dir_all(&disk.dir).unwrap(); // the write fails: its directory is gone
        let ok = r.write(&Bytes::from(vec![1u8; 100])).is_ok();
        assert!(!ok);
        disk.commit(r, ok);
        assert_eq!(disk.bytes, 0);
        assert!(disk.locate(&name).is_none());
    }

    #[test]
    fn reservations_count_against_the_budget_and_evict_old_blocks() {
        let dir = tmp();
        let size = HEADER as u64 + 1000;
        let mut disk = open(dir.path(), 2 * size);
        let value = Bytes::from(vec![3u8; 1000]);
        for n in ["x", "y", "z"] {
            disk.insert(&digest(n), &value).unwrap();
        }
        assert!(disk.locate(&digest("x")).is_none(), "oldest block evicted");
        assert!(disk.locate(&digest("y")).is_some() && disk.locate(&digest("z")).is_some());
        // Two reservations in flight fill the budget; a third evicts the committed blocks first.
        let a = disk.reserve(&digest("p"), 1000).unwrap();
        let b = disk.reserve(&digest("q"), 1000).unwrap();
        assert!(disk.bytes <= 2 * size);
        a.write(&value).unwrap();
        b.write(&value).unwrap();
        disk.commit(a, true);
        disk.commit(b, true);
        assert_eq!(disk.bytes, 2 * size);
        assert!(disk.locate(&digest("y")).is_none());
    }

    #[test]
    fn reservations_never_push_peak_use_past_the_budget() {
        let dir = tmp();
        let size = HEADER as u64 + 1000;
        let mut disk = open(dir.path(), 2 * size);
        let value = Bytes::from(vec![5u8; 1000]);
        let mut batch = Vec::new();
        for i in 0..5 {
            if let Some(r) = disk.reserve(&digest(format!("b{i}")), 1000) {
                batch.push(r);
            }
            assert!(disk.bytes <= 2 * size, "{} over the budget", disk.bytes);
        }
        assert_eq!(
            batch.len(),
            2,
            "the rest do not fit while those are in flight"
        );
        for r in &batch {
            r.write(&value).unwrap();
        }
        for r in batch {
            disk.commit(r, true);
        }
        assert_eq!(disk.entries.len(), 2);
        assert!(disk.bytes <= 2 * size);
    }

    #[test]
    fn a_dropped_reservation_gives_back_its_bytes_name_and_temp_file() {
        let dir = tmp();
        let mut disk = open(dir.path(), 1 << 20);
        let name = digest("d");
        let r = disk.reserve(&name, 100).unwrap();
        let tmp_path = r.tmp.clone();
        fs::write(&tmp_path, b"partial").unwrap();
        drop(r);
        assert!(!tmp_path.exists());
        let again = disk.reserve(&name, 100).expect("name is free again");
        assert_eq!(
            disk.bytes,
            HEADER as u64 + 100,
            "bytes returned, then re-reserved"
        );
        disk.commit(again, false);
        assert_eq!(disk.bytes, 0);
        assert!(disk.inflight.is_empty());
    }

    #[test]
    fn open_removes_stray_tmp_and_tracks_renamed_but_uncommitted_files() {
        let dir = tmp();
        let (a, b) = (digest("a"), digest("b"));
        {
            let mut disk = open(dir.path(), 1 << 20);
            let ra = disk.reserve(&a, 100).unwrap();
            ra.write(&Bytes::from(vec![1u8; 100])).unwrap(); // renamed, never committed
            let rb = disk.reserve(&b, 100).unwrap();
            let stray = rb.tmp.clone();
            fs::write(&stray, b"half").unwrap();
            std::mem::forget(rb);
            std::mem::forget(ra);
        }
        let disk = open(dir.path(), 1 << 20);
        let path = disk.locate(&a).expect("a complete renamed file is adopted");
        assert_eq!(read_block(&path, 100).unwrap(), Bytes::from(vec![1u8; 100]));
        assert!(disk.locate(&b).is_none());
        assert_eq!(disk.bytes, HEADER as u64 + 100);
        assert!(!disk.dir.join(format!("{b}.tmp")).exists());
    }

    #[test]
    fn two_threads_filling_one_name_write_it_once() {
        let dir = tmp();
        let disk = Arc::new(Mutex::new(open(dir.path(), 1 << 20)));
        let name = digest("same");
        let wins: usize = (0..2)
            .map(|_| {
                let (disk, name) = (disk.clone(), name.clone());
                std::thread::spawn(move || {
                    let r = disk.lock().unwrap().reserve(&name, 100);
                    r.map(|r| {
                        let ok = r.write(&Bytes::from(vec![9u8; 100])).is_ok();
                        disk.lock().unwrap().commit(r, ok);
                    })
                    .is_some() as usize
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .sum();
        assert!(wins >= 1);
        let disk = disk.lock().unwrap();
        assert_eq!(disk.bytes, HEADER as u64 + 100);
        assert!(read_block(&disk.locate(&name).unwrap(), 100).is_some());
    }

    #[test]
    fn a_reader_of_a_file_being_evicted_fails_cleanly_and_a_refill_survives() {
        let dir = tmp();
        let size = HEADER as u64 + 1000;
        let mut disk = open(dir.path(), size);
        let value = Bytes::from(vec![4u8; 1000]);
        let name = digest("old");
        disk.insert(&name, &value).unwrap();
        let path = disk.locate(&name).unwrap();
        disk.insert(&digest("new"), &value).unwrap(); // evicts "old"
        assert!(
            read_block(&path, 1000).is_none(),
            "the reader finds it gone"
        );
        // The name is re-filled and in flight when the stale reader reports its failure.
        let r = disk.reserve(&name, 1000).unwrap();
        r.write(&value).unwrap();
        disk.finish_read(&name, false);
        assert!(r.path.exists(), "the fresh file is not unlinked");
        disk.commit(r, true);
        assert!(read_block(&disk.locate(&name).unwrap(), 1000).is_some());
    }
}
