//! Poll query plans on CPU workers; yielded plans retain their state and use async I/O.
use bf_types::ApiError;
use std::{
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
    pin::Pin,
    sync::OnceLock,
    task::{Context, Poll},
};
use tokio::sync::oneshot;

thread_local! {
    static IO_RUNTIME: std::cell::RefCell<Option<tokio::runtime::Handle>> = const { std::cell::RefCell::new(None) };
}

/// Run an independent single-thread HTTP reactor, retaining a shared runtime for I/O
/// continuations. The future must occupy this thread for its entire lifetime.
pub async fn on_query_reactor<F: Future>(runtime: tokio::runtime::Handle, future: F) -> F::Output {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            IO_RUNTIME.with(|slot| *slot.borrow_mut() = None);
        }
    }
    assert_eq!(
        tokio::runtime::Handle::current().runtime_flavor(),
        tokio::runtime::RuntimeFlavor::CurrentThread
    );
    IO_RUNTIME.with(|slot| {
        assert!(slot.borrow().is_none());
        *slot.borrow_mut() = Some(runtime);
    });
    let _reset = Reset;
    future.await
}

static BLOCKING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn stopping() -> &'static tokio::sync::watch::Sender<bool> {
    static STOP: OnceLock<tokio::sync::watch::Sender<bool>> = OnceLock::new();
    STOP.get_or_init(|| tokio::sync::watch::channel(false).0)
}

/// Counts one blocking thread that drives a query future with `Handle::block_on`. Such a thread
/// polls the runtime's I/O and timer drivers, and panics ("A Tokio 1.x context was found, but it
/// is being shutdown") if the runtime begins to shut down underneath it. Hold the guard for the
/// thread's whole run so [`drain_blocking`] can wait for it before the runtime is dropped.
pub(crate) struct BlockingGuard;
impl BlockingGuard {
    pub(crate) fn new() -> Self {
        BLOCKING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}
impl Drop for BlockingGuard {
    fn drop(&mut self) {
        BLOCKING.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

/// Begin stopping query work: every yielded query running on a blocking thread is cancelled at
/// its next await point. Call [`drain_blocking`] next, and drop the runtime only after it.
pub fn stop_queries() {
    stopping().send_replace(true);
}

/// Re-arm the stop switch for a new serve in the same process (tests and embedders). Call it
/// before serving, never while another serve is shutting down.
pub fn reset_stop_queries() {
    stopping().send_replace(false);
}

/// Drive `future` to completion with `Handle::block_on` on a blocking thread that
/// [`drain_blocking`] counts, and that gives up at its next await point once [`stop_queries`]
/// has been called. Yields `None` when the stop switch ended it, or when it was already set.
/// Every blocking thread that polls the runtime's drivers must go through here (or `run_io`).
pub(crate) fn block_on_guarded<F>(
    runtime: tokio::runtime::Handle,
    future: F,
) -> tokio::task::JoinHandle<Option<F::Output>>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    let mut stop = stopping().subscribe();
    let guard = BlockingGuard::new();
    let worker_runtime = runtime.clone();
    runtime.spawn_blocking(move || {
        let _guard = guard;
        if *stop.borrow() {
            return None;
        }
        worker_runtime.block_on(async move {
            tokio::select! {
                biased;
                _ = stop.wait_for(|stopping| *stopping) => None,
                value = future => Some(value),
            }
        })
    })
}

/// A [`block_on_guarded`] run that its awaiting caller owns: dropping this handle (the caller
/// was cancelled, or a speculative run was aborted) ends the future at its next await point.
/// A bare blocking `JoinHandle` detaches instead, which left a cancelled query's fan-out shares
/// running past their query (holding CPU after the worker permit was released, and polling the
/// runtime's drivers after the runtime began to drop). Yields `None` when the stop switch or an
/// abort ended it.
pub(crate) struct Owned<T> {
    join: tokio::task::JoinHandle<Option<Result<T, futures::future::Aborted>>>,
    abort: futures::future::AbortHandle,
}

impl<T> Future for Owned<T> {
    type Output = Result<Option<T>, tokio::task::JoinError>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.join)
            .poll(cx)
            .map(|done| done.map(|value| value.and_then(Result::ok)))
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        self.abort.abort();
    }
}

/// [`block_on_guarded`] for a caller that awaits the result and must not leave the work running
/// if it stops waiting (see [`Owned`]).
pub(crate) fn block_on_owned<F>(runtime: tokio::runtime::Handle, future: F) -> Owned<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    let (abort, registration) = futures::future::AbortHandle::new_pair();
    let join = block_on_guarded(
        runtime,
        futures::future::Abortable::new(future, registration),
    );
    Owned { join, abort }
}

/// Wait up to `grace` for the blocking threads that drive queries to finish. Returns whether all
/// did. A thread that is still running (a long CPU-bound step) is the caller's to abandon by
/// exiting the process instead of shutting the runtime down.
pub async fn drain_blocking(grace: std::time::Duration) -> bool {
    let deadline = tokio::time::Instant::now() + grace;
    while BLOCKING.load(std::sync::atomic::Ordering::Acquire) > 0 {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    true
}

/// Background work belongs to the shared runtime, including work created by a first query.
pub(crate) fn shared_runtime() -> tokio::runtime::Handle {
    IO_RUNTIME
        .with(|slot| slot.borrow().clone())
        .unwrap_or_else(tokio::runtime::Handle::current)
}

pub(crate) fn is_reactor() -> bool {
    IO_RUNTIME.with(|slot| slot.borrow().is_some())
}

enum Work<F: Future> {
    Ready(F::Output),
    Yielded(Pin<Box<F>>),
    Panicked,
}

/// Shared CPU pool for query execution and fan-out after an I/O continuation.
pub(crate) fn workers() -> &'static rayon::ThreadPool {
    static WORKERS: OnceLock<rayon::ThreadPool> = OnceLock::new();
    WORKERS.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        // Leave capacity for WAL completions and response delivery under sustained CPU
        // load. Small hosts retain every compute worker; their spare-core cost is larger.
        let workers = if cpus >= 8 { cpus - 1 } else { cpus };
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|i| format!("bf-query-{i}"))
            .build()
            .expect("query worker pool")
    })
}

/// A resident plan completes on its CPU worker without entering `block_on`. A yielded plan
/// keeps its partially polled future, including I/O and locks, rather than executing twice.
/// Its blocking-pool continuation cannot exhaust the fixed CPU workers while waiting for I/O.
pub(crate) async fn run<F>(future: F, inline: bool) -> Result<F::Output, ApiError>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    if inline && let Some(runtime) = IO_RUNTIME.with(|slot| slot.borrow().clone()) {
        let mut future = Box::pin(future);
        let work = catch_unwind(AssertUnwindSafe(|| {
            let mut context = Context::from_waker(futures::task::noop_waker_ref());
            future.as_mut().poll(&mut context)
        }));
        return match work {
            Ok(Poll::Ready(value)) => {
                metrics::counter!("blowfish_query_cpu_dispatch_total", "path" => "inline")
                    .increment(1);
                Ok(value)
            }
            Ok(Poll::Pending) => {
                metrics::counter!("blowfish_query_cpu_dispatch_total", "path" => "inline_yielded")
                    .increment(1);
                run_io(runtime, future).await
            }
            Err(_) => Err(ApiError::new(500, "query worker panicked")),
        };
    }
    let pool = workers();
    let runtime = shared_runtime();
    let worker_runtime = runtime.clone();
    let (send, receive) = oneshot::channel();
    let guard = BlockingGuard::new();
    pool.spawn_fifo(move || {
        let _guard = guard;
        if send.is_closed() {
            return;
        }
        let work = catch_unwind(AssertUnwindSafe(|| {
            let _runtime = worker_runtime.enter();
            let mut future = Box::pin(future);
            let mut context = Context::from_waker(futures::task::noop_waker_ref());
            match future.as_mut().poll(&mut context) {
                Poll::Ready(value) => Work::Ready(value),
                Poll::Pending => Work::Yielded(future),
            }
        }))
        .unwrap_or(Work::Panicked);
        let _ = send.send(work);
    });
    match receive
        .await
        .map_err(|_| ApiError::new(500, "query worker stopped"))?
    {
        Work::Ready(value) => {
            metrics::counter!("blowfish_query_cpu_dispatch_total", "path" => "ready").increment(1);
            Ok(value)
        }
        Work::Yielded(future) => {
            metrics::counter!("blowfish_query_cpu_dispatch_total", "path" => "yielded")
                .increment(1);
            run_io(runtime, future).await
        }
        Work::Panicked => Err(ApiError::new(500, "query worker panicked")),
    }
}

/// Cold snapshots retain the original dispatch; yielded warm plans continue from their
/// saved suspension point with the same blocking-pool I/O capacity. Dropping the caller
/// aborts the plan at its next await point, for every caller.
pub(crate) async fn run_io<F>(
    runtime: tokio::runtime::Handle,
    future: F,
) -> Result<F::Output, ApiError>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    let runtime = IO_RUNTIME
        .with(|slot| slot.borrow().clone())
        .unwrap_or(runtime);
    // Dropping the caller aborts the async plan, so it releases its permits and pending I/O at
    // its next await.
    block_on_owned(runtime, future)
        .await
        .map_err(crate::segment::index_error)?
        .ok_or_else(|| ApiError::new(503, "server is shutting down"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    tokio::task_local! { static VALUE: usize; }
    async fn run<F>(future: F) -> Result<F::Output, ApiError>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        super::run(future, true).await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn independent_reactor_polls_inline_and_preserves_a_yielded_plan() {
        let io = tokio::runtime::Handle::current();
        tokio::task::spawn_blocking(move || {
            tokio::runtime::Builder::new_current_thread()
                .thread_name("reactor-blocking")
                .enable_all()
                .build()
                .unwrap()
                .block_on(on_query_reactor(io, async {
                    let thread = std::thread::current().id();
                    assert_eq!(
                        shared_runtime()
                            .spawn(async { tokio::runtime::Handle::current().runtime_flavor() })
                            .await
                            .unwrap(),
                        tokio::runtime::RuntimeFlavor::MultiThread
                    );
                    assert!(
                        super::run(
                            async {
                                assert_eq!(
                                    tokio::runtime::Handle::current().runtime_flavor(),
                                    tokio::runtime::RuntimeFlavor::MultiThread
                                );
                                std::thread::current()
                                    .name()
                                    .unwrap()
                                    .starts_with("bf-query-")
                            },
                            false
                        )
                        .await
                        .unwrap()
                    );
                    assert_eq!(
                        run(async move { std::thread::current().id() })
                            .await
                            .unwrap(),
                        thread
                    );
                    let polls = Arc::new(AtomicUsize::new(0));
                    let seen = polls.clone();
                    let result = run(VALUE.scope(
                        29,
                        std::future::poll_fn(move |_| {
                            assert_eq!(VALUE.get(), 29);
                            if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                                assert_eq!(std::thread::current().id(), thread);
                                Poll::Pending
                            } else {
                                assert_ne!(std::thread::current().id(), thread);
                                assert_ne!(std::thread::current().name(), Some("reactor-blocking"));
                                Poll::Ready(42)
                            }
                        }),
                    ))
                    .await
                    .unwrap();
                    assert_eq!(result, 42);
                    assert_eq!(polls.load(Ordering::SeqCst), 2);
                    assert_eq!(
                        run(async { panic!("reactor panic") })
                            .await
                            .unwrap_err()
                            .status,
                        500
                    );
                    assert_eq!(run(async { 7 }).await.unwrap(), 7);
                    assert_eq!(
                        run(async {
                            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                            8
                        })
                        .await
                        .unwrap(),
                        8
                    );
                }));
        })
        .await
        .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cold_reactor_refresh_keeps_backend_accounting_and_a_writable_handle() {
        use crate::{Engine, EngineConfig};
        use bf_storage::{Storage, StorageConfig};
        use serde_json::json;
        let directory = tempfile::tempdir().unwrap();
        let storage = Storage::open(&StorageConfig {
            url: format!("file://{}", directory.path().display()),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            ..Default::default()
        };
        let writer = Engine::with_config(storage.clone(), config.clone());
        writer
            .write(
                "reactor",
                serde_json::from_value(json!({
                    "distance_metric":"cosine_distance", "upsert_rows":[{"id":1,"vector":[1.,0.]}]
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        let reader = Engine::with_config(storage, config);
        let io = tokio::runtime::Handle::current();
        tokio::task::spawn_blocking(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(on_query_reactor(io, async move {
                    let (response, diagnostics) = reader
                        .query_with_diagnostics(
                            "reactor",
                            serde_json::from_value(json!({
                                "rank_by":["vector","ANN",[1.,0.]], "top_k":1
                            }))
                            .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.result.rows.as_ref().unwrap()[0]["id"], json!(1));
                    assert!(
                        diagnostics
                            .backend
                            .iter()
                            .any(|measurement| measurement.stage == "snapshot"
                                && measurement.requests > 0)
                    );
                    reader
                        .write(
                            "reactor",
                            serde_json::from_value(json!({
                                "upsert_rows":[{"id":2,"vector":[0.,1.]}]
                            }))
                            .unwrap(),
                        )
                        .await
                        .unwrap();
                    let response = reader
                        .query(
                            "reactor",
                            serde_json::from_value(json!({
                                "rank_by":["id","asc"], "top_k":10
                            }))
                            .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.result.rows.as_ref().unwrap().len(), 2);
                    assert!(reader.shutdown(std::time::Duration::from_secs(5)).await);
                }));
        })
        .await
        .unwrap();
        assert!(writer.shutdown(std::time::Duration::from_secs(5)).await);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ready_work_uses_a_cpu_worker_and_keeps_its_task_local_context() {
        let result = run(VALUE.scope(17, async {
            assert!(
                std::thread::current()
                    .name()
                    .unwrap()
                    .starts_with("bf-query-")
            );
            VALUE.get()
        }))
        .await
        .unwrap();
        assert_eq!(result, 17);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_yielded_future_is_resumed_without_restarting_or_losing_context() {
        let polls = Arc::new(AtomicUsize::new(0));
        let seen = polls.clone();
        let result = run(VALUE.scope(
            23,
            std::future::poll_fn(move |_| {
                assert_eq!(VALUE.get(), 23);
                if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                    Poll::Pending
                } else {
                    Poll::Ready(42)
                }
            }),
        ))
        .await
        .unwrap();
        assert_eq!(result, 42);
        assert_eq!(polls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pending_io_does_not_occupy_cpu_workers() {
        let count = std::thread::available_parallelism().map_or(1, usize::from) + 2;
        let started = Arc::new(tokio::sync::Barrier::new(count + 1));
        let finish = Arc::new(tokio::sync::Semaphore::new(0));
        let mut tasks = Vec::new();
        for _ in 0..count {
            let (started, finish) = (started.clone(), finish.clone());
            tasks.push(tokio::spawn(run(async move {
                started.wait().await;
                finish.acquire().await.unwrap().forget();
            })));
        }
        tokio::time::timeout(std::time::Duration::from_secs(10), started.wait())
            .await
            .unwrap();
        assert_eq!(run(async { 7 }).await.unwrap(), 7);
        for task in &tasks {
            assert!(!task.is_finished());
        }
        finish.add_permits(count);
        for task in tasks {
            task.await.unwrap().unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_panicking_plan_does_not_kill_the_pool() {
        assert_eq!(
            run(async { panic!("test query panic") })
                .await
                .unwrap_err()
                .status,
            500
        );
        assert_eq!(run(async { 7 }).await.unwrap(), 7);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn timers_created_on_cpu_workers_resume_on_the_io_path() {
        assert_eq!(
            run(async {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                7
            })
            .await
            .unwrap(),
            7
        );
        assert_eq!(
            run_io(
                tokio::runtime::Handle::current(),
                VALUE.scope(19, async {
                    assert!(
                        !std::thread::current()
                            .name()
                            .unwrap()
                            .starts_with("bf-query-")
                    );
                    VALUE.get()
                })
            )
            .await
            .unwrap(),
            19
        );
    }
    /// A dropped caller must not leave its blocked plan running with its permits held.
    #[test]
    fn dropping_the_caller_aborts_a_plan_waiting_on_io() {
        // A detached plan would block a normal runtime's shutdown, so fail cleanly instead.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
            runtime.block_on(dropped_caller_releases_its_plan())
        }));
        runtime.shutdown_background();
        outcome.unwrap();
    }

    async fn dropped_caller_releases_its_plan() {
        struct Held(Arc<AtomicUsize>);
        impl Drop for Held {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let permits = Arc::new(tokio::sync::Semaphore::new(1));
        let released = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Notify::new());
        let (p, r, s) = (permits.clone(), released.clone(), started.clone());
        let caller = tokio::spawn(run_io(tokio::runtime::Handle::current(), async move {
            let _permit = p.acquire_owned().await.unwrap();
            let _held = Held(r);
            s.notify_one();
            std::future::pending::<()>().await; // an I/O backend that never answers
        }));
        started.notified().await;
        assert_eq!(permits.available_permits(), 0);
        caller.abort();
        let _ = caller.await;
        let freed = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            permits.clone().acquire_owned(),
        )
        .await;
        assert!(
            freed.is_ok(),
            "the plan kept its permit after its caller was dropped"
        );
        assert_eq!(released.load(Ordering::SeqCst), 1);
    }

    /// A query first polled inline on a reactor hands its worker-pool step to a blocking thread
    /// (`ann_dir::on_worker`, and the segment fan-out in `indexed.rs`). That thread must not
    /// capture the reactor's own runtime: a reactor whose drain failed drops (or leaks) that
    /// runtime, and a slow read finishing afterwards would poll its dead timer driver and panic.
    /// The step here parks on a gate, outlives the reactor's runtime, and finishes with a timer.
    #[test]
    fn worker_step_started_inline_on_a_reactor_survives_the_reactor_runtime() {
        let panics = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let previous = std::panic::take_hook();
        std::panic::set_hook({
            let panics = panics.clone();
            Box::new(move |info| {
                // Tests share this process: keep only the dead-driver panic this test guards
                // against, not another test's injected one.
                let text = info.to_string();
                if text.contains("shutdown")
                    || text.contains("shut down")
                    || text.contains("shutting down")
                {
                    panics.lock().unwrap().push(text);
                }
                previous(info);
            })
        });
        let shared = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let engine = shared.block_on(async {
            let store = bf_storage::Storage::from_backend(
                Arc::new(object_store::memory::InMemory::new()),
                object_store::path::Path::default(),
                false,
                false,
            )
            .await
            .unwrap();
            crate::Engine::with_config(
                store,
                crate::EngineConfig {
                    indexing: false,
                    ..Default::default()
                },
            )
        });
        let context = crate::read_cache::ReadContext::new(engine.0.read_cache.clone());
        let gate = Arc::new(tokio::sync::Notify::new());
        let parked = Arc::new(AtomicUsize::new(0));
        let finished = Arc::new(AtomicUsize::new(0));
        let handle = shared.handle().clone();
        let reactor = std::thread::spawn({
            let (gate, parked, finished) = (gate.clone(), parked.clone(), finished.clone());
            move || {
                let reactor = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                reactor.block_on(on_query_reactor(handle, async move {
                    let step = crate::read_cache::scope(
                        context,
                        crate::ann_dir::on_worker(async move {
                            let wait = gate.notified();
                            parked.fetch_add(1, Ordering::SeqCst);
                            wait.await;
                            // The response arrives over the network: it needs a timer driver.
                            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                            finished.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        }),
                    );
                    // Poll inline until the step is parked on its blocking thread, then abandon
                    // it, as a reactor does to the requests it drops past the grace period.
                    let _ = tokio::time::timeout(std::time::Duration::from_millis(300), step).await;
                }));
                // The reactor's runtime goes away under the still-parked step.
                drop(reactor);
            }
        });
        let began = std::time::Instant::now();
        while parked.load(Ordering::SeqCst) == 0 {
            assert!(
                began.elapsed() < std::time::Duration::from_secs(20),
                "the worker step never started (fan_out declined?)"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // Release shortly after the reactor's runtime starts to drop.
        let releaser = std::thread::spawn({
            let gate = gate.clone();
            move || {
                std::thread::sleep(std::time::Duration::from_millis(500));
                gate.notify_waiters();
            }
        });
        reactor.join().unwrap();
        releaser.join().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while finished.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = std::panic::take_hook();
        shared.shutdown_timeout(std::time::Duration::from_secs(1));
        let panics = panics.lock().unwrap().clone();
        // The step is owned by its caller, which the reactor abandoned, so it may end at its
        // next await without ever finishing (`finished == 0`) or may have finished first
        // (`finished == 1`). What this guards is that it never polls a dead timer driver.
        assert!(finished.load(Ordering::SeqCst) <= 1);
        assert!(panics.is_empty(), "a worker step panicked: {panics:#?}");
    }
    /// Dropping the awaiting caller must end a blocking run that is parked on something that
    /// never arrives (a fan-out share whose query was aborted), not leave it running. A bare
    /// `block_on_guarded` handle detaches, so this future is never dropped and the oneshot
    /// below never fires (it hung the cb1_sum_ids runtime drop, 1 run in ~30 under load).
    #[test]
    fn dropping_an_owned_run_ends_it_at_its_next_await() {
        // A detached run would block a normal runtime's drop forever, so fail cleanly instead.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
            runtime.block_on(dropped_owned_run_ends())
        }));
        runtime.shutdown_background();
        outcome.unwrap();
    }

    async fn dropped_owned_run_ends() {
        struct Dropped(Option<oneshot::Sender<()>>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                let _ = self.0.take().unwrap().send(());
            }
        }
        let (started_send, started) = oneshot::channel();
        let (dropped_send, dropped) = oneshot::channel();
        let run = block_on_owned(tokio::runtime::Handle::current(), async move {
            let _dropped = Dropped(Some(dropped_send));
            let _ = started_send.send(());
            std::future::pending::<()>().await;
        });
        started.await.unwrap();
        drop(run);
        tokio::time::timeout(std::time::Duration::from_secs(30), dropped)
            .await
            .expect("the dropped caller's run never ended")
            .unwrap();
    }

    /// A finished run still yields its value through the owning handle.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_owned_run_yields_its_value() {
        let value = block_on_owned(tokio::runtime::Handle::current(), async { 7 })
            .await
            .unwrap();
        assert_eq!(value, Some(7));
    }
}
