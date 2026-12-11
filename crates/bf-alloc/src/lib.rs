//! The process allocator.
//!
//! glibc malloc keeps freed memory in per-thread arenas, so a server that builds large indexes on
//! worker threads holds several times its live heap as resident memory. Linking this crate installs
//! jemalloc with background threads that return unused pages to the OS within a few seconds, and
//! exposes jemalloc's own accounting so resident memory can be split into live heap, allocator
//! overhead, and cached pages.
//!
//! Tuning lives in the `malloc_conf` below; `_RJEM_MALLOC_CONF` overrides it at run time.

#[cfg(not(target_env = "msvc"))]
mod imp {
    use tikv_jemalloc_ctl::{epoch, stats};
    use tikv_jemallocator::Jemalloc;

    #[global_allocator]
    static GLOBAL: Jemalloc = Jemalloc;

    /// Background purge threads, an 8-arena cap (default is 4 per CPU, which fragments small boxes),
    /// and 1 s decay for dirty and muzzy pages so freed build buffers leave RSS quickly.
    #[unsafe(export_name = "_rjem_malloc_conf")]
    pub static MALLOC_CONF: &[u8] =
        b"background_thread:true,narenas:4,dirty_decay_ms:1000,muzzy_decay_ms:1000\0";

    /// Set the dirty and muzzy decay of every arena (and of arenas made later), in milliseconds.
    ///
    /// Arenas are set one by one. Never use the `MALLCTL_ARENAS_ALL` (4096) shortcut here: jemalloc 5.3 accepts it
    /// for `arena.<i>.*_decay_ms` but then reads `arenas[4096]`, one past the end of its 4,095-entry array. That slot
    /// is the start of `arenas_lock`, whose first word counts the time threads waited for the lock, so after any
    /// contention jemalloc treats that count as an arena pointer and crashes (issue #2: a segfault half a second
    /// after start, when the decay thread first ran). Where the lock was never contended it returns `EFAULT`.
    pub fn set_decay_ms(ms: isize) {
        let report = |name: &[u8], e: tikv_jemalloc_ctl::Error| {
            eprintln!(
                "bf-alloc: setting {} failed: {e}",
                String::from_utf8_lossy(name)
            );
        };
        // SAFETY: these mallctl names take a `ssize_t` (`isize`), and `arenas.narenas` an `unsigned` (`u32`).
        unsafe {
            for name in [&b"arenas.dirty_decay_ms\0"[..], b"arenas.muzzy_decay_ms\0"] {
                if let Err(e) = tikv_jemalloc_ctl::raw::write(name, ms) {
                    report(name, e);
                }
            }
            let narenas = tikv_jemalloc_ctl::raw::read::<u32>(b"arenas.narenas\0").unwrap_or(0);
            for i in 0..narenas {
                for kind in ["dirty", "muzzy"] {
                    let name = format!("arena.{i}.{kind}_decay_ms\0");
                    // Arenas that haven't been initialized yet answer `EFAULT`; they pick up `arenas.*` when created.
                    let _ = tikv_jemalloc_ctl::raw::write(name.as_bytes(), ms);
                }
            }
        }
    }

    /// The dirty decay of arena 0 (for tests).
    #[cfg(test)]
    pub fn arena0_dirty_decay_ms() -> Option<isize> {
        // SAFETY: the name takes a `ssize_t`.
        unsafe { tikv_jemalloc_ctl::raw::read::<isize>(b"arena.0.dirty_decay_ms\0").ok() }
    }

    pub fn stats() -> Option<super::Stats> {
        epoch::advance().ok()?;
        Some(super::Stats {
            allocated: stats::allocated::read().ok()? as u64,
            active: stats::active::read().ok()? as u64,
            resident: stats::resident::read().ok()? as u64,
            retained: stats::retained::read().ok()? as u64,
        })
    }
}

#[cfg(target_env = "msvc")]
mod imp {
    pub fn set_decay_ms(_ms: isize) {}

    pub fn stats() -> Option<super::Stats> {
        None
    }
}

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Work in flight that allocates and frees large buffers in bursts (writes, segment builds,
/// compaction, and `recluster`).
static BUSY: AtomicUsize = AtomicUsize::new(0);
/// Milliseconds since the first use of this clock at which work was last seen in flight.
static LAST_BUSY_MS: AtomicU64 = AtomicU64::new(0);
static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

fn now_ms() -> u64 {
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Marks work in flight until dropped. While any exists, and for a while after, the allocator
/// returns freed pages to the OS quickly (see [`adaptive_decay`]).
pub struct BusyGuard(());

impl Drop for BusyGuard {
    fn drop(&mut self) {
        LAST_BUSY_MS.store(now_ms(), Ordering::Relaxed);
        BUSY.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Mark the start of write or index-build work; hold the guard until it ends.
pub fn busy() -> BusyGuard {
    LAST_BUSY_MS.store(now_ms(), Ordering::Relaxed);
    BUSY.fetch_add(1, Ordering::Relaxed);
    BusyGuard(())
}

/// How long freed pages linger before returning to the OS while writes and builds run
/// (`BF_BUSY_DECAY_MS`, default 1,000) and while only queries run (`BF_IDLE_DECAY_MS`, default
/// 30,000). Each query reads about 100 MB of fresh buffers, and a short decay turns every one into
/// page faults; writes and builds hold gigabytes that must leave RSS quickly on a small machine.
/// `BF_DECAY_LINGER_MS` (default 15,000) is how long the short decay stays after the last write or
/// build ends.
#[derive(Clone, Copy, Debug)]
pub struct DecayPolicy {
    pub busy_ms: u64,
    pub idle_ms: u64,
    pub linger_ms: u64,
}

impl DecayPolicy {
    /// The defaults, overridden by `BF_BUSY_DECAY_MS`, `BF_IDLE_DECAY_MS`, and `BF_DECAY_LINGER_MS`.
    pub fn from_env() -> Self {
        let get = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        Self {
            busy_ms: get("BF_BUSY_DECAY_MS", 1_000),
            idle_ms: get("BF_IDLE_DECAY_MS", 30_000),
            linger_ms: get("BF_DECAY_LINGER_MS", 15_000),
        }
    }
}

/// Start (once per process) the thread that switches jemalloc's decay between the busy and idle
/// settings of [`DecayPolicy::from_env`]. An explicit `_RJEM_MALLOC_CONF` that sets a decay is
/// left alone. The process starts in the busy setting (the `malloc_conf`) and settles to the idle
/// one once nothing has been busy for the linger time.
pub fn adaptive_decay() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        if std::env::var("_RJEM_MALLOC_CONF").is_ok_and(|v| v.contains("decay_ms"))
            || cfg!(target_env = "msvc")
        {
            return;
        }
        let policy = DecayPolicy::from_env();
        let _ = std::thread::Builder::new()
            .name("bf-decay".into())
            .spawn(move || {
                let mut current = u64::MAX;
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let busy = BUSY.load(Ordering::Relaxed) > 0
                        || now_ms().saturating_sub(LAST_BUSY_MS.load(Ordering::Relaxed))
                            < policy.linger_ms;
                    let want = if busy { policy.busy_ms } else { policy.idle_ms };
                    if want != current {
                        imp::set_decay_ms(want as isize);
                        current = want;
                    }
                }
            });
    });
}

/// jemalloc's accounting, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    /// Bytes the program has allocated and not freed (the live heap).
    pub allocated: u64,
    /// Bytes in pages with at least one live allocation (live heap plus size-class rounding and
    /// partly used pages).
    pub active: u64,
    /// Bytes in physically resident pages the allocator maps (active plus not-yet-purged dirty pages).
    pub resident: u64,
    /// Virtual bytes retained for reuse that are not resident.
    pub retained: u64,
}

/// Current allocator statistics, or `None` where jemalloc is not in use.
pub fn stats() -> Option<Stats> {
    imp::stats()
}

/// Memory the kernel will not take back from this process under pressure, read at most every
/// 100 ms (cheap enough to consult on every write): the cgroup's anonymous pages plus its
/// shared-memory pages (a memory-backed temporary directory counts), which is what the
/// out-of-memory killer weighs. Page cache is left out, since reclaim frees it. The cgroup is
/// read only when it has a limit of its own, a number at or below the host's RAM: a cgroup with
/// `memory.max = max` also holds every other process on the host, whose memory says nothing
/// about this one. Otherwise it is the allocator's `allocated` bytes, and `None` where that is
/// not available either.
pub fn committed_bytes() -> Option<u64> {
    static AT_MS: AtomicU64 = AtomicU64::new(u64::MAX);
    static VALUE: AtomicU64 = AtomicU64::new(0);
    let now = now_ms();
    let at = AT_MS.load(Ordering::Acquire);
    if at != u64::MAX && now.saturating_sub(at) < 100 {
        return Some(VALUE.load(Ordering::Relaxed));
    }
    let used = cgroup_unreclaimable_bytes().or_else(|| stats().map(|s| s.allocated))?;
    VALUE.store(used, Ordering::Relaxed);
    AT_MS.store(now, Ordering::Release);
    Some(used)
}

/// Whether a cgroup with this `memory.max` (`None` for `max` or unreadable) bounds this process
/// alone, so its `memory.stat` is the process's own accounting.
#[cfg(any(target_os = "linux", test))]
fn cgroup_is_limited(limit: Option<u64>, host: u64) -> bool {
    limit.is_some_and(|l| l <= host)
}

fn cgroup_unreclaimable_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        static LIMITED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let limited = *LIMITED.get_or_init(|| {
            cgroup_is_limited(
                cgroup_limit_bytes(),
                host_memory_bytes().unwrap_or(u64::MAX),
            )
        });
        if !limited {
            return None;
        }
        let stat = cgroup_file("memory.stat")?;
        let field = |name: &str| {
            stat.lines().find_map(|l| {
                let (k, v) = l.split_once(' ')?;
                (k == name).then(|| v.trim().parse::<u64>().ok())?
            })
        };
        Some(field("anon")?.saturating_add(field("shmem").unwrap_or(0)))
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// Mirror the statistics into the `metrics` gauges `blowfish_alloc_bytes{kind}`.
pub fn publish_gauges() {
    if let Some(s) = stats() {
        for (kind, v) in [
            ("allocated", s.allocated),
            ("active", s.active),
            ("resident", s.resident),
            ("retained", s.retained),
        ] {
            metrics::gauge!("blowfish_alloc_bytes", "kind" => kind).set(v as f64);
        }
    }
}

/// Start the optional background monitor, driven by the environment:
/// - `BF_MEM_LOG_SECS=N` prints one line of allocator statistics and process RSS to stderr every N seconds.
/// - `BF_HEAP_DUMP_DIR=DIR` (with `BF_HEAP_DUMP_SECS=N`, default 30) writes a jemalloc heap profile
///   `DIR/heap.<seq>.heap` every N seconds. It needs the `heap-profile` feature and
///   `_RJEM_MALLOC_CONF=prof:true,lg_prof_sample:19`; read them with `jeprof`.
pub fn start_monitor() {
    let secs = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v > 0)
    };
    if let Some(n) = secs("BF_MEM_LOG_SECS") {
        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            loop {
                std::thread::sleep(std::time::Duration::from_secs(n));
                let rss = std::fs::read_to_string("/proc/self/statm")
                    .ok()
                    .and_then(|s| s.split_whitespace().nth(1)?.parse::<u64>().ok())
                    .map_or(0, |pages| pages * 4096);
                let mb = |b: u64| b >> 20;
                match stats() {
                    Some(s) => eprintln!(
                        "mem t={}s rss={}MB allocated={}MB active={}MB resident={}MB retained={}MB",
                        start.elapsed().as_secs(),
                        mb(rss),
                        mb(s.allocated),
                        mb(s.active),
                        mb(s.resident),
                        mb(s.retained)
                    ),
                    None => eprintln!("mem t={}s rss={}MB", start.elapsed().as_secs(), mb(rss)),
                }
            }
        });
    }
    #[cfg(all(feature = "heap-profile", not(target_env = "msvc")))]
    if let Ok(dir) = std::env::var("BF_HEAP_DUMP_DIR") {
        let n = secs("BF_HEAP_DUMP_SECS").unwrap_or(30);
        std::thread::spawn(move || {
            for seq in 0u64.. {
                std::thread::sleep(std::time::Duration::from_secs(n));
                let path = std::ffi::CString::new(format!("{dir}/heap.{seq:05}.heap"))
                    .expect("dump path has no NUL");
                // SAFETY: `prof.dump` takes a NUL-terminated path pointer.
                let r = unsafe { tikv_jemalloc_ctl::raw::write(b"prof.dump\0", path.as_ptr()) };
                if let Err(e) = r {
                    eprintln!("heap dump failed: {e}");
                    return;
                }
            }
        });
    }
}

#[cfg(all(test, not(target_env = "msvc")))]
mod tests {
    /// Decay is process-wide, so tests that set it run one at a time.
    static DECAY: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn decay_switches_for_existing_arenas() {
        let _decay = DECAY.lock().unwrap_or_else(|e| e.into_inner());
        let _x = vec![1u8; 1 << 20]; // make sure arena 0 exists
        super::imp::set_decay_ms(30_000);
        assert_eq!(super::imp::arena0_dirty_decay_ms(), Some(30_000));
        super::imp::set_decay_ms(1_000);
        assert_eq!(super::imp::arena0_dirty_decay_ms(), Some(1_000));
    }

    /// Issue #2: after threads contend for jemalloc's `arenas_lock`, the old `arena.4096.*` write dereferenced
    /// the lock's wait-time counter as an arena and segfaulted (11 of 20 runs at 16 threads). Setting decay must
    /// survive that state.
    #[test]
    fn decay_survives_contended_arena_creation() {
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(16));
        let threads: Vec<_> = (0..16)
            .map(|_| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    for _ in 0..4 {
                        // SAFETY: `arenas.create` returns the new arena's index as an `unsigned`.
                        let _ = unsafe { tikv_jemalloc_ctl::raw::read::<u32>(b"arenas.create\0") };
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        let _decay = DECAY.lock().unwrap_or_else(|e| e.into_inner());
        super::imp::set_decay_ms(30_000);
        super::imp::set_decay_ms(1_000);
    }
}

/// Memory this process may use, in bytes: the host's RAM or its cgroup's limit, whichever is
/// smaller. On Linux the process's own cgroup (a systemd scope or a container) wins over the root
/// file; macOS reads `hw.memsize`. Every memory-sized default reads this one function, and it
/// assumes 4 GiB when nothing can be read.
pub fn memory_limit_bytes() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let host = host_memory_bytes().unwrap_or(4 << 30);
        cgroup_limit_bytes().map_or(host, |limit| host.min(limit))
    })
}

#[cfg(target_os = "macos")]
fn host_memory_bytes() -> Option<u64> {
    let out = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse().ok()
}

#[cfg(not(target_os = "macos"))]
fn host_memory_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = meminfo.lines().find_map(|l| {
        l.strip_prefix("MemTotal:")?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
    })?;
    Some(kb.saturating_mul(1024))
}

/// This process's cgroup (v2) directory, read once.
fn own_cgroup_dir() -> Option<&'static str> {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok()?;
        let path = cgroup.lines().find_map(|l| l.strip_prefix("0::"))?;
        Some(format!("/sys/fs/cgroup{}", path.trim_end()))
    })
    .as_deref()
}

/// A cgroup file's contents: this process's cgroup's, else the root cgroup's.
fn cgroup_file(name: &str) -> Option<String> {
    own_cgroup_dir()
        .and_then(|dir| std::fs::read_to_string(format!("{dir}/{name}")).ok())
        .or_else(|| std::fs::read_to_string(format!("/sys/fs/cgroup/{name}")).ok())
}

fn cgroup_limit_bytes() -> Option<u64> {
    cgroup_file("memory.max").and_then(|s| s.trim().parse::<u64>().ok())
}

#[cfg(test)]
mod memory_tests {
    /// With jemalloc's statistics or a cgroup, the committed figure exists and is not absurd.
    #[test]
    #[cfg(target_os = "linux")]
    fn committed_bytes_counts_live_memory() {
        let held = vec![1u8; 64 << 20];
        let used = super::committed_bytes().expect("linux reads memory.stat or the allocator");
        assert!(used >= 1 << 20, "{used}");
        assert!(used < (1 << 44), "{used}");
        std::hint::black_box(&held);
    }

    /// A cgroup is this process's own accounting only with a numeric limit at or below host RAM.
    #[test]
    fn shared_cgroup_is_not_the_process() {
        let host = 32 << 30;
        assert!(super::cgroup_is_limited(Some(10 << 30), host));
        assert!(super::cgroup_is_limited(Some(host), host));
        assert!(!super::cgroup_is_limited(None, host), "memory.max = max");
        assert!(!super::cgroup_is_limited(Some(host + 1), host));
    }

    #[test]
    fn memory_limit_reads_the_host() {
        let limit = super::memory_limit_bytes();
        assert!(limit >= 64 << 20, "implausible memory limit {limit}");
        assert!(
            super::host_memory_bytes().is_some(),
            "host RAM unreadable on this OS"
        );
        assert!(limit <= super::host_memory_bytes().unwrap());
    }
}
