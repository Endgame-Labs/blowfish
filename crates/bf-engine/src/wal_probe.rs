//! Sharing the "is there a WAL entry after my snapshot" probe among concurrent strong queries.
//!
//! A strong query may answer from the resident snapshot only after it learns that the next WAL
//! entry does not exist. Each query used to issue its own `head`, and on a local-disk store each
//! one is a stat on the tokio blocking pool: a task spawn, a thread wakeup, and (under sixteen
//! busy HTTP reactors) a spin on the pool's one mutex. At thousands of queries a second that
//! hop cost about a tenth of the server's CPU.
//!
//! Queries now share probes without weakening the guarantee. At most one probe per namespace
//! runs at a time. A query that arrives while one is in flight cannot use it (the probe may have
//! looked before the query began, and a write acknowledged in between would be missed), so it
//! joins the next round, which starts only after the running one ends and therefore after every
//! joiner arrived. A query that finds no probe running starts one. So every query is answered
//! by a probe that began after it did, exactly as when it ran its own.
//!
//! Serial sharing only pays when a probe is cheap: with a 10 ms `HEAD` it doubles every query's
//! latency. A joiner therefore waits at most [`SHARE_BELOW`] for the running probe. A store whose
//! probes keep taking longer than that (an object store over a network) is recognized after
//! [`SLOW_RUN`] probes, and from then on a query probes for itself while fewer than
//! [`SHARE_FROM`] queries are waiting on probes (each probe overlaps the search, and a few
//! requests in flight cost little), and past that probes start on a tick.
//!
//! On a tick, a probe starts at most once every [`TICK`] and any number may be in flight, so a
//! query never waits for another probe to finish. A query that arrives once a tick has passed
//! since the last start probes at once, for itself and for every query that joined while it was
//! too soon. A query that arrives sooner joins the round that starts next, and a timer starts that
//! round if no other query does first. A round closes to joiners the moment its probe starts, so
//! the probe began after every member arrived: the rule above holds. Without this each query sent
//! its own `HEAD`, thousands a second on one prefix, which costs request CPU, TLS work, and S3's
//! per-prefix rate limit. A query on an idle namespace waits for nothing; under load it waits
//! less than one tick.
use bf_storage::{Error, Storage};
use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Notify;

/// A probe that finishes within this is cheap enough to share.
const SHARE_BELOW: Duration = Duration::from_millis(2);
/// How many slow probes in a row make a store count as remote.
const SLOW_RUN: u32 = 8;
/// On a store whose probes are slow, this many queries waiting on probes make the next one share.
const SHARE_FROM: usize = 24;
/// The least time between two probe starts once queries share on a slow store.
const TICK: Duration = Duration::from_micros(600);

/// What one probe found. `Failed` keeps the backend error behind an `Arc`, since a round has
/// many readers.
#[derive(Clone)]
enum Outcome {
    /// The object exists.
    Present,
    /// The object does not exist.
    Missing,
    /// The probe failed.
    Failed(Arc<Error>),
    /// The query that ran the probe went away before it finished; joiners start over.
    Abandoned,
}

struct Round {
    key: String,
    outcome: OnceLock<Outcome>,
}

impl Round {
    fn new(key: &str) -> Arc<Self> {
        Arc::new(Self {
            key: key.to_owned(),
            outcome: OnceLock::new(),
        })
    }
}

/// A probe that starts for every query that joined before it did.
struct TickRound {
    key: String,
    /// Whether the probe has started (set under the state lock); no member joins after.
    started: AtomicBool,
    outcome: OnceLock<Outcome>,
    done: Notify,
}

impl TickRound {
    fn new(key: &str) -> Arc<Self> {
        Arc::new(Self {
            key: key.to_owned(),
            started: AtomicBool::new(false),
            outcome: OnceLock::new(),
            done: Notify::new(),
        })
    }
}

/// What a query on a tick does.
enum Part {
    /// Start the probe now.
    Run(Arc<TickRound>),
    /// Start the probe at the deadline unless another query has.
    Timer(Arc<TickRound>, tokio::time::Instant),
    /// Wait for the round's probe.
    Join(Arc<TickRound>),
}

#[derive(Default)]
struct State {
    /// The probe in flight.
    running: Option<Arc<Round>>,
    /// The next round: its members arrived while `running` was in flight.
    waiting: Option<Arc<Round>>,
    /// The tick round still open to joiners (remote stores).
    open: Option<Arc<TickRound>>,
    /// When the latest tick probe started.
    last_start: Option<tokio::time::Instant>,
}

/// One namespace's probe sharing.
pub(crate) struct WalProbe {
    state: Mutex<State>,
    /// Woken when a round finishes or the running slot frees.
    changed: Notify,
    /// Whether probes are cheap enough to share: false after [`SLOW_RUN`] slow probes in a row,
    /// true again at the first fast one (one stall, such as a descheduled thread, changes nothing).
    cheap: AtomicBool,
    slow: AtomicU32,
    /// Queries now waiting on a probe on a slow store.
    waiting: AtomicUsize,
    /// Test hook run as a tick round's guard starts to drop, before it looks at the round.
    #[cfg(test)]
    before_abandon: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
}

impl Default for WalProbe {
    fn default() -> Self {
        Self {
            state: Mutex::default(),
            changed: Notify::new(),
            cheap: AtomicBool::new(true),
            slow: AtomicU32::new(0),
            waiting: AtomicUsize::new(0),
            #[cfg(test)]
            before_abandon: Mutex::new(None),
        }
    }
}

/// Finishes a round the leader dropped without completing, so nothing waits on it forever.
struct Lead<'a> {
    probe: &'a WalProbe,
    round: Arc<Round>,
}
impl Drop for Lead<'_> {
    fn drop(&mut self) {
        // A completed round already holds its outcome; this does nothing then.
        let _ = self.round.outcome.set(Outcome::Abandoned);
        self.probe.release(&self.round);
    }
}

/// Finishes a tick round its runner or timer dropped before the answer, so joiners start over.
struct TickLead<'a> {
    probe: &'a WalProbe,
    round: Arc<TickRound>,
    /// A timer's guard only covers the wait: once the probe has started, its runner owns the round.
    timer: bool,
}
impl Drop for TickLead<'_> {
    fn drop(&mut self) {
        #[cfg(test)]
        self.probe.hook_before_abandon();
        // Look at `started` and mark the round under the state lock: a query that arrives in
        // between starts the round under the same lock, so its probe's answer is never thrown away.
        let mut state = self.probe.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.timer && self.round.started.load(Ordering::Relaxed) {
            return;
        }
        let _ = self.round.outcome.set(Outcome::Abandoned);
        if state
            .open
            .as_ref()
            .is_some_and(|open| Arc::ptr_eq(open, &self.round))
        {
            state.open = None;
        }
        drop(state);
        self.round.done.notify_waiters();
    }
}

impl WalProbe {
    /// Whether the object at `key` exists, as `Storage::head` would say it, from a probe that
    /// began after this call did.
    pub(crate) async fn exists(&self, store: &Storage, key: &str) -> Result<bool, Error> {
        if !self.cheap.load(Ordering::Relaxed) {
            return self
                .exists_remote(key, || self.run(store, key))
                .await
                .map(|found| found.is_some());
        }
        loop {
            let step = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match (&state.running, &state.waiting) {
                    (None, _) => {
                        let round = Round::new(key);
                        state.running = Some(round.clone());
                        Some((round, true))
                    }
                    (Some(_), Some(next)) if next.key == key => Some((next.clone(), false)),
                    (Some(running), None) if running.key == key => {
                        let round = Round::new(key);
                        state.waiting = Some(round.clone());
                        Some((round, false))
                    }
                    // Another key (the namespace moved to a new WAL entry): probe alone.
                    _ => None,
                }
            };
            let Some((round, mut lead)) = step else {
                return self.run(store, key).await.map(|found| found.is_some());
            };
            // A joiner waits only as long as a cheap probe takes; past that it probes alone, so a
            // slow store (until the gate notices) never makes queries queue behind each other.
            let deadline = (!lead).then(|| tokio::time::Instant::now() + SHARE_BELOW);
            loop {
                if lead {
                    let guard = Lead {
                        probe: self,
                        round: round.clone(),
                    };
                    let outcome = match self.run(store, key).await {
                        Ok(Some(())) => Outcome::Present,
                        Ok(None) => Outcome::Missing,
                        Err(error) => Outcome::Failed(Arc::new(error)),
                    };
                    let _ = round.outcome.set(outcome);
                    drop(guard);
                }
                // Register for the next change before looking, so none is missed.
                let changed = self.changed.notified();
                tokio::pin!(changed);
                changed.as_mut().enable();
                match round.outcome.get() {
                    Some(Outcome::Present) => return Ok(true),
                    Some(Outcome::Missing) => return Ok(false),
                    Some(Outcome::Failed(error)) => return Err(Error::Shared(error.clone())),
                    Some(Outcome::Abandoned) => break,
                    None => {}
                }
                // The round before ours ended: ours runs next, led by whoever gets here first.
                lead = {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if state.running.is_none()
                        && state
                            .waiting
                            .as_ref()
                            .is_some_and(|next| Arc::ptr_eq(next, &round))
                    {
                        state.running = state.waiting.take();
                        true
                    } else {
                        false
                    }
                };
                if !lead
                    && let Some(deadline) = deadline
                    && tokio::time::timeout_at(deadline, changed.as_mut())
                        .await
                        .is_err()
                {
                    return self.run(store, key).await.map(|found| found.is_some());
                }
            }
        }
    }

    /// One `probe` for `key` on a store whose probes are slow: the caller's own while fewer than
    /// [`SHARE_FROM`] queries are waiting, and otherwise one shared on a tick.
    async fn exists_remote<F, Fut>(&self, key: &str, probe: F) -> Result<Option<()>, Error>
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = Result<Option<()>, Error>>,
    {
        struct Waiting<'a>(&'a AtomicUsize);
        impl Drop for Waiting<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let waiting = self.waiting.fetch_add(1, Ordering::Relaxed);
        let _waiting = Waiting(&self.waiting);
        if waiting < SHARE_FROM {
            return probe().await;
        }
        self.exists_on_tick(key, probe).await
    }

    /// One `probe` for `key` that starts at most once per [`TICK`], after the caller arrived and
    /// shared with every caller that arrived before it started. `Some` when the object exists.
    async fn exists_on_tick<F, Fut>(&self, key: &str, probe: F) -> Result<Option<()>, Error>
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = Result<Option<()>, Error>>,
    {
        loop {
            let part = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let now = tokio::time::Instant::now();
                let ready = state.last_start.is_none_or(|last| now >= last + TICK);
                let open = state
                    .open
                    .clone()
                    .filter(|open| open.key == key && open.outcome.get().is_none());
                match (open, ready) {
                    (Some(open), true) => {
                        open.started.store(true, Ordering::Relaxed);
                        state.open = None;
                        state.last_start = Some(now);
                        Part::Run(open)
                    }
                    (Some(open), false) => Part::Join(open),
                    (None, true) => {
                        let round = TickRound::new(key);
                        round.started.store(true, Ordering::Relaxed);
                        state.last_start = Some(now);
                        Part::Run(round)
                    }
                    (None, false) => {
                        let round = TickRound::new(key);
                        state.open = Some(round.clone());
                        let at = state.last_start.map_or(now, |last| last + TICK);
                        Part::Timer(round, at)
                    }
                }
            };
            let round = match part {
                Part::Run(round) => {
                    self.run_round(&round, &probe).await;
                    round
                }
                Part::Timer(round, at) => {
                    let _guard = TickLead {
                        probe: self,
                        round: round.clone(),
                        timer: true,
                    };
                    tokio::time::sleep_until(at).await;
                    let start = {
                        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        let first = !round.started.swap(true, Ordering::Relaxed);
                        if first {
                            if state
                                .open
                                .as_ref()
                                .is_some_and(|open| Arc::ptr_eq(open, &round))
                            {
                                state.open = None;
                            }
                            state.last_start = Some(tokio::time::Instant::now());
                        }
                        first
                    };
                    // Otherwise a query's arrival started the round while this one slept.
                    if start {
                        self.run_round(&round, &probe).await;
                    }
                    round
                }
                Part::Join(round) => round,
            };
            loop {
                let done = round.done.notified();
                tokio::pin!(done);
                done.as_mut().enable();
                match round.outcome.get() {
                    Some(Outcome::Present) => return Ok(Some(())),
                    Some(Outcome::Missing) => return Ok(None),
                    Some(Outcome::Failed(error)) => return Err(Error::Shared(error.clone())),
                    Some(Outcome::Abandoned) => break,
                    None => done.await,
                }
            }
        }
    }

    /// Run `probe` for `round`, whose members all joined before it started, and publish the answer.
    async fn run_round<F, Fut>(&self, round: &Arc<TickRound>, probe: &F)
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = Result<Option<()>, Error>>,
    {
        let guard = TickLead {
            probe: self,
            round: round.clone(),
            timer: false,
        };
        let outcome = match probe().await {
            Ok(Some(())) => Outcome::Present,
            Ok(None) => Outcome::Missing,
            Err(error) => Outcome::Failed(Arc::new(error)),
        };
        let _ = round.outcome.set(outcome);
        drop(guard);
    }

    #[cfg(test)]
    fn hook_before_abandon(&self) {
        if let Some(hook) = self.before_abandon.lock().unwrap().as_ref() {
            hook();
        }
    }

    /// Record how long a probe took.
    fn note(&self, elapsed: Duration) {
        if elapsed < SHARE_BELOW {
            self.slow.store(0, Ordering::Relaxed);
            self.cheap.store(true, Ordering::Relaxed);
        } else if self.slow.fetch_add(1, Ordering::Relaxed) + 1 >= SLOW_RUN {
            self.cheap.store(false, Ordering::Relaxed);
        }
    }

    /// One `head`: `Some` when the object exists.
    async fn run(&self, store: &Storage, key: &str) -> Result<Option<()>, Error> {
        let started = Instant::now();
        let result = store.head(key).await;
        self.note(started.elapsed());
        match result {
            Ok(_) => Ok(Some(())),
            Err(Error::NotFound) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Free the running slot after `round` and wake everyone.
    fn release(&self, round: &Arc<Round>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state
            .running
            .as_ref()
            .is_some_and(|running| Arc::ptr_eq(running, round))
        {
            state.running = None;
        }
        drop(state);
        self.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    async fn store() -> Storage {
        Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap()
    }

    #[test]
    fn a_remote_store_stops_sharing_and_a_stall_does_not_stop_it() {
        let probe = WalProbe::default();
        let slow = SHARE_BELOW * 5;
        for _ in 0..SLOW_RUN - 1 {
            probe.note(slow);
        }
        assert!(
            probe.cheap.load(Ordering::Relaxed),
            "a stall is not a slow store"
        );
        probe.note(Duration::from_micros(50));
        for _ in 0..SLOW_RUN - 1 {
            probe.note(slow);
        }
        assert!(
            probe.cheap.load(Ordering::Relaxed),
            "a fast probe resets the run"
        );
        probe.note(slow);
        assert!(
            !probe.cheap.load(Ordering::Relaxed),
            "a run of slow probes means remote"
        );
        probe.note(Duration::from_micros(50));
        assert!(
            probe.cheap.load(Ordering::Relaxed),
            "one fast probe restores sharing"
        );
    }

    #[tokio::test]
    async fn answers_like_head_and_sees_a_new_object() {
        let store = store().await;
        let probe = WalProbe::default();
        assert!(!probe.exists(&store, "wal/1").await.unwrap());
        store.put("wal/1", "x").await.unwrap();
        assert!(probe.exists(&store, "wal/1").await.unwrap());
        // A different key never shares the first one's round.
        assert!(!probe.exists(&store, "wal/2").await.unwrap());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_queries_share_probes_and_every_probe_follows_its_caller() {
        let store = store().await;
        let probe = Arc::new(WalProbe::default());
        let started = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..64 {
            let (store, probe, started) = (store.clone(), probe.clone(), started.clone());
            tasks.push(tokio::spawn(async move {
                for _ in 0..50 {
                    started.fetch_add(1, Ordering::SeqCst);
                    assert!(!probe.exists(&store, "wal/9").await.unwrap());
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(started.load(Ordering::SeqCst), 3200);
        let state = probe.state.lock().unwrap();
        assert!(state.running.is_none() && state.waiting.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_write_acknowledged_before_the_query_is_never_missed() {
        // The object appears while queries keep probing; a query that starts after the put
        // returned must see it, however many probes are in flight.
        let store = store().await;
        let probe = Arc::new(WalProbe::default());
        let stop = Arc::new(AtomicBool::new(false));
        let noise: Vec<_> = (0..8)
            .map(|_| {
                let (store, probe, stop) = (store.clone(), probe.clone(), stop.clone());
                tokio::spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        let _ = probe.exists(&store, "wal/5").await;
                    }
                })
            })
            .collect();
        for _ in 0..200 {
            tokio::task::yield_now().await;
        }
        store.put("wal/5", "x").await.unwrap();
        for _ in 0..200 {
            assert!(probe.exists(&store, "wal/5").await.unwrap());
        }
        stop.store(true, Ordering::Relaxed);
        for task in noise {
            task.await.unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_leader_does_not_strand_joiners() {
        let store = store().await;
        let probe = Arc::new(WalProbe::default());
        for _ in 0..200 {
            let mut racers = Vec::new();
            for _ in 0..4 {
                let (store, probe) = (store.clone(), probe.clone());
                racers.push(tokio::spawn(async move {
                    probe.exists(&store, "wal/3").await.unwrap()
                }));
            }
            // Abort some mid-flight; the rest must still finish.
            racers[0].abort();
            racers[1].abort();
            for racer in racers.into_iter().skip(2) {
                assert!(!racer.await.unwrap());
            }
        }
    }

    /// A stand-in for a remote store: the answer is what the object looked like when the probe
    /// started, and the reply takes `latency`, so probes overlap and a late one cannot help.
    struct Remote {
        object: AtomicBool,
        latency: Duration,
        starts: Mutex<Vec<Instant>>,
        flying: AtomicUsize,
        most_flying: AtomicUsize,
    }
    impl Remote {
        fn new(latency: Duration) -> Arc<Self> {
            Arc::new(Self {
                object: AtomicBool::new(false),
                latency,
                starts: Mutex::default(),
                flying: AtomicUsize::new(0),
                most_flying: AtomicUsize::new(0),
            })
        }
        async fn head(&self) -> Result<Option<()>, Error> {
            let seen = self.object.load(Ordering::SeqCst);
            self.starts.lock().unwrap().push(Instant::now());
            let now = self.flying.fetch_add(1, Ordering::SeqCst) + 1;
            self.most_flying.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(self.latency).await;
            self.flying.fetch_sub(1, Ordering::SeqCst);
            Ok(seen.then_some(()))
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn on_a_tick_a_write_acknowledged_before_the_query_is_always_seen() {
        let remote = Remote::new(Duration::from_millis(8));
        let probe = Arc::new(WalProbe::default());
        let stop = Arc::new(AtomicBool::new(false));
        let noise: Vec<_> = (0..32)
            .map(|_| {
                let (remote, probe, stop) = (remote.clone(), probe.clone(), stop.clone());
                tokio::spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        let _ = probe.exists_on_tick("wal/5", || remote.head()).await;
                    }
                })
            })
            .collect();
        tokio::time::sleep(Duration::from_millis(40)).await;
        // Acknowledge the write; every query that starts after this must see it.
        remote.object.store(true, Ordering::SeqCst);
        for _ in 0..50 {
            let found = probe.exists_on_tick("wal/5", || remote.head()).await;
            assert!(
                found.unwrap().is_some(),
                "a query missed an acknowledged write"
            );
        }
        stop.store(true, Ordering::Relaxed);
        for task in noise {
            task.await.unwrap();
        }
        assert!(
            remote.most_flying.load(Ordering::SeqCst) > 1,
            "probes were meant to overlap"
        );
    }

    /// Runs on a paused clock: time advances only when every task waits, so a loaded host cannot
    /// stretch a wait (the bounds below once failed whenever the machine was merely slow). A wait
    /// is then the ticks and probe latencies the queries really queued behind.
    #[tokio::test(start_paused = true)]
    async fn probes_start_at_most_once_per_tick_and_queries_share_them() {
        let remote = Remote::new(Duration::from_millis(8));
        let probe = Arc::new(WalProbe::default());
        let began = tokio::time::Instant::now();
        let mut tasks = Vec::new();
        for _ in 0..64 {
            let (remote, probe) = (remote.clone(), probe.clone());
            tasks.push(tokio::spawn(async move {
                for _ in 0..20 {
                    let started = tokio::time::Instant::now();
                    assert!(
                        probe
                            .exists_on_tick("wal/9", || remote.head())
                            .await
                            .unwrap()
                            .is_none()
                    );
                    // Waiting for a tick adds at most one tick to the probe itself (and a query
                    // that just missed a round waits for the next one: two ticks at most).
                    assert!(
                        started.elapsed() <= TICK * 2 + Duration::from_millis(8),
                        "a query waited {:?}",
                        started.elapsed()
                    );
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        let elapsed = began.elapsed();
        let starts = remote.starts.lock().unwrap().clone();
        assert!(
            starts.len() < 1280 / 4,
            "{} probes for 1,280 queries",
            starts.len()
        );
        // At most one start per tick over the run. (A per-pair gap check is not used: a start is
        // stamped inside `head()`, after the round starts, so a preempted task can stamp two
        // starts close together on a loaded machine.)
        assert!(
            starts.len() as u128 <= elapsed.as_micros() / TICK.as_micros() + 2,
            "{} probe starts in {:?}",
            starts.len(),
            elapsed
        );
        let state = probe.state.lock().unwrap();
        assert!(state.open.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_few_queries_each_probe_for_themselves_and_a_crowd_shares() {
        // Fewer than SHARE_FROM at once: every query sends its own probe, with no wait for a tick.
        let remote = Remote::new(Duration::from_millis(8));
        let probe = Arc::new(WalProbe::default());
        let few = SHARE_FROM;
        let mut tasks = Vec::new();
        for _ in 0..few {
            let (remote, probe) = (remote.clone(), probe.clone());
            tasks.push(tokio::spawn(async move {
                for _ in 0..10 {
                    probe
                        .exists_remote("wal/4", || remote.head())
                        .await
                        .unwrap();
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(remote.starts.lock().unwrap().len(), few * 10);
        assert_eq!(probe.waiting.load(Ordering::Relaxed), 0);
        // A crowd of four times as many shares.
        let remote = Remote::new(Duration::from_millis(8));
        let mut tasks = Vec::new();
        for _ in 0..few * 4 {
            let (remote, probe) = (remote.clone(), probe.clone());
            tasks.push(tokio::spawn(async move {
                for _ in 0..10 {
                    probe
                        .exists_remote("wal/4", || remote.head())
                        .await
                        .unwrap();
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        let probes = remote.starts.lock().unwrap().len();
        assert!(probes < few * 4 * 10 / 2, "{probes} probes for a crowd");
        assert_eq!(probe.waiting.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn an_idle_namespace_probes_at_once() {
        let remote = Remote::new(Duration::from_millis(1));
        let probe = WalProbe::default();
        for _ in 0..3 {
            let started = Instant::now();
            probe
                .exists_on_tick("wal/1", || remote.head())
                .await
                .unwrap();
            assert!(started.elapsed() < Duration::from_millis(40));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_tick_leader_does_not_strand_joiners() {
        let remote = Remote::new(Duration::from_millis(3));
        let probe = Arc::new(WalProbe::default());
        for _ in 0..200 {
            let mut racers = Vec::new();
            for _ in 0..4 {
                let (remote, probe) = (remote.clone(), probe.clone());
                racers.push(tokio::spawn(async move {
                    probe
                        .exists_on_tick("wal/3", || remote.head())
                        .await
                        .unwrap()
                        .is_some()
                }));
            }
            // The first racer leads; abort it and another, before or during the wait or probe.
            racers[0].abort();
            racers[1].abort();
            for racer in racers.into_iter().skip(2) {
                assert!(!racer.await.unwrap());
            }
        }
        let state = probe.state.lock().unwrap();
        assert!(state.open.is_none());
    }

    #[tokio::test]
    async fn a_new_key_does_not_join_the_old_keys_round() {
        let remote = Remote::new(Duration::from_millis(2));
        let probe = Arc::new(WalProbe::default());
        let old = {
            let (remote, probe) = (remote.clone(), probe.clone());
            tokio::spawn(async move { probe.exists_on_tick("wal/1", || remote.head()).await })
        };
        tokio::task::yield_now().await;
        remote.object.store(true, Ordering::SeqCst);
        let new = probe
            .exists_on_tick("wal/2", || remote.head())
            .await
            .unwrap();
        assert!(new.is_some(), "the later key saw the object");
        old.await.unwrap().unwrap();
    }

    /// A probe that fails, after `latency`, with the time it was sent in the message.
    fn failing_head(
        base: Instant,
        latency: Duration,
    ) -> impl std::future::Future<Output = Result<Option<()>, Error>> {
        let sent = base.elapsed().as_nanos();
        async move {
            tokio::time::sleep(latency).await;
            Err(Error::Io(std::io::Error::other(sent.to_string())))
        }
    }

    /// The send time (nanoseconds after the test's base) a failed probe carried.
    fn sent_at(error: &Error) -> u128 {
        match error {
            Error::Shared(inner) => sent_at(inner),
            Error::Io(io) => io.to_string().parse().unwrap(),
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_failed_tick_probe_fails_every_member_and_never_says_missing() {
        let probe = Arc::new(WalProbe::default());
        let base = Instant::now();
        let mut tasks = Vec::new();
        for _ in 0..48 {
            let probe = probe.clone();
            tasks.push(tokio::spawn(async move {
                let mut results = Vec::new();
                for _ in 0..10 {
                    results.push(
                        probe
                            .exists_on_tick("wal/6", || {
                                failing_head(base, Duration::from_millis(3))
                            })
                            .await,
                    );
                }
                results
            }));
        }
        for task in tasks {
            for result in task.await.unwrap() {
                assert!(
                    matches!(result, Err(Error::Shared(_) | Error::Io(_))),
                    "a failed probe must fail its members, got {result:?}"
                );
            }
        }
        let state = probe.state.lock().unwrap();
        assert!(state.open.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn every_query_uses_a_probe_sent_after_it_arrived() {
        let probe = Arc::new(WalProbe::default());
        let base = Instant::now();
        let mut tasks = Vec::new();
        for _ in 0..64 {
            let probe = probe.clone();
            tasks.push(tokio::spawn(async move {
                let mut checked = 0;
                for _ in 0..40 {
                    let arrived = base.elapsed().as_nanos();
                    let result = probe
                        .exists_on_tick("wal/8", || failing_head(base, Duration::from_millis(2)))
                        .await;
                    let sent = sent_at(&result.expect_err("the probe carries its send time"));
                    assert!(
                        sent >= arrived,
                        "a query that arrived at {arrived} used a probe sent at {sent}"
                    );
                    checked += 1;
                }
                checked
            }));
        }
        let mut total = 0;
        for task in tasks {
            total += task.await.unwrap();
        }
        assert_eq!(total, 64 * 40);
    }

    type Later =
        std::pin::Pin<Box<dyn std::future::Future<Output = Result<Option<()>, Error>> + Send>>;

    #[tokio::test]
    async fn a_timer_dropped_as_a_query_starts_its_round_wastes_no_probe() {
        let remote = Remote::new(Duration::from_millis(1));
        let probe = Arc::new(WalProbe::default());
        // A recent start makes the next arrival wait for the tick.
        probe
            .exists_on_tick("wal/1", || remote.head())
            .await
            .unwrap();
        let before = remote.starts.lock().unwrap().len();
        // The last start is far enough ahead that the next arrival must wait for the tick however
        // slowly the timer task is first polled (a wall-clock tick could pass before then).
        probe.state.lock().unwrap().last_start =
            Some(tokio::time::Instant::now() + Duration::from_secs(3600));
        let timer = {
            let (remote, probe) = (remote.clone(), probe.clone());
            tokio::spawn(async move { probe.exists_on_tick("wal/1", || remote.head()).await })
        };
        // Let the timer register as the open round.
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
        assert!(probe.state.lock().unwrap().open.is_some());
        // A second query arrives, once the tick has passed, exactly as the timer's guard starts to
        // drop: it is polled once from the hook, which starts the open round and its probe.
        let later: Arc<Mutex<Option<Later>>> = Arc::new(Mutex::new(Some(Box::pin({
            let (remote, probe) = (remote.clone(), probe.clone());
            async move { probe.exists_on_tick("wal/1", || remote.head()).await }
        }))));
        let started = later.clone();
        let clock = probe.clone();
        *probe.before_abandon.lock().unwrap() = Some(Box::new(move || {
            let mut slot = started.lock().unwrap();
            if let Some(mut query) = slot.take() {
                // The tick has passed, by the test's own clock.
                clock.state.lock().unwrap().last_start =
                    Some(tokio::time::Instant::now() - TICK * 2);
                let waker = std::task::Waker::noop();
                let mut cx = std::task::Context::from_waker(waker);
                assert!(query.as_mut().poll(&mut cx).is_pending());
                *slot = Some(query);
            }
        }));
        timer.abort();
        assert!(timer.await.unwrap_err().is_cancelled());
        let query = later.lock().unwrap().take().expect("the query ran");
        assert!(query.await.unwrap().is_none());
        assert_eq!(
            remote.starts.lock().unwrap().len() - before,
            1,
            "the query's round was abandoned and its probe repeated"
        );
        assert!(probe.state.lock().unwrap().open.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn exists_switching_between_cheap_and_tick_paths_never_misses_an_acknowledged_write() {
        let store = store().await;
        let probe = Arc::new(WalProbe::default());
        // Force one tick-path probe in a known state (a crowd waiting, the cheap path off), so the
        // assertion at the end does not depend on how the tasks below happen to be scheduled.
        probe.waiting.store(SHARE_FROM, Ordering::Relaxed);
        probe.cheap.store(false, Ordering::Relaxed);
        assert!(!probe.exists(&store, "wal/6").await.unwrap());
        assert!(
            probe.state.lock().unwrap().last_start.is_some(),
            "the forced probe did not take the tick path"
        );
        probe.cheap.store(true, Ordering::Relaxed);
        let stop = Arc::new(AtomicBool::new(false));
        let acked = Arc::new(AtomicBool::new(false));
        let noise: Vec<_> = (0..64)
            .map(|_| {
                let (store, probe, stop, acked) =
                    (store.clone(), probe.clone(), stop.clone(), acked.clone());
                tokio::spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        let write_was_acked = acked.load(Ordering::SeqCst);
                        let found = probe.exists(&store, "wal/7").await.unwrap();
                        assert!(
                            found || !write_was_acked,
                            "a query that began after the acknowledgment missed the write"
                        );
                    }
                })
            })
            .collect();
        // A crowd of queries is always waiting, so the slow path takes the tick whenever it is on.
        probe.waiting.store(SHARE_FROM, Ordering::Relaxed);
        let toggler = {
            let (probe, stop) = (probe.clone(), stop.clone());
            tokio::spawn(async move {
                let mut flips = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    probe
                        .cheap
                        .store(flips.is_multiple_of(2), Ordering::Relaxed);
                    flips += 1;
                    tokio::task::yield_now().await;
                }
            })
        };
        tokio::time::sleep(Duration::from_millis(50)).await;
        store.put("wal/7", "x").await.unwrap();
        acked.store(true, Ordering::SeqCst);
        for _ in 0..300 {
            assert!(probe.exists(&store, "wal/7").await.unwrap());
        }
        stop.store(true, Ordering::Relaxed);
        toggler.await.unwrap();
        for task in noise {
            task.await.unwrap();
        }
        assert_eq!(probe.waiting.load(Ordering::Relaxed), SHARE_FROM);
    }
}
