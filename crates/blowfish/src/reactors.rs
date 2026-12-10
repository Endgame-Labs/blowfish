//! Independent HTTP reactors with round-robin connection ownership.
use axum::{
    Router,
    extract::{Request, State},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    serve::Listener,
};
use std::{
    future::Future,
    io,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{mpsc, watch},
};

async fn dispatch(
    State(runtime): State<tokio::runtime::Handle>,
    request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path();
    if request.method() == axum::http::Method::POST
        && (path.starts_with("/v1/namespaces/") || path.starts_with("/v2/namespaces/"))
        && path.ends_with("/query")
    {
        return next.run(request).await;
    }
    // Writes, administration, and maintenance never execute CPU work on a query reactor.
    // Dropping the connection cancels its request driver while durable commit workers retain
    // their existing cancellation semantics.
    let mut work = tokio::task::JoinSet::new();
    work.spawn_on(next.run(request), &runtime);
    match work.join_next().await {
        Some(Ok(response)) => response,
        _ => {
            crate::HttpError(bf_types::ApiError::new(500, "request worker stopped")).into_response()
        }
    }
}

/// HTTP/2 streams one connection may have open. hyper's default is 200; 64 keeps the connection
/// window below at a modest 64 MiB while each stream keeps hyper's default window. A client that
/// wants more requests in flight queues the rest itself, as it already does past any server's limit.
const H2_MAX_STREAMS: u32 = 64;
/// HTTP/2 flow-control window of one stream: hyper's default of 1 MiB, so a single upload is not
/// held to a smaller window per round trip (window / RTT: 1 MiB at 20 ms is 52 MB/s, where the
/// 256 KiB window of BB1c capped it at 12.8 MB/s). It is also the most that a stream whose body
/// is not being read (queued on the read-ahead pool) buffers.
const H2_STREAM_WINDOW: u32 = 1 << 20;
/// The connection window is every stream's window together. Streams that are not being read can
/// then never exhaust it, so a small write on the same connection always has credit to send its
/// body. Worst case, a connection buffers `H2_MAX_STREAMS * H2_STREAM_WINDOW` = 64 MiB of unread
/// bytes, and only a peer that fills all 64 streams reaches it. The number of connections is not
/// bounded here, so the total is not either; the bodies main would hold for the same uploads are
/// whole requests, up to the request limit each. BDP-based `adaptive_window` is not used: it
/// grows the windows without a bound that this derivation could state.
const H2_CONNECTION_WINDOW: u32 = H2_MAX_STREAMS * H2_STREAM_WINDOW;

/// Accept connections and serve `app` on each (HTTP/1.1, or HTTP/2 with prior knowledge) until
/// `shutdown` resolves, then let the connections in flight finish. Dropping the future drops them.
async fn serve_connections(
    mut listener: Connections,
    app: Router,
    shutdown: impl Future<Output = ()>,
) -> io::Result<()> {
    use hyper_util::{
        rt::{TokioExecutor, TokioIo, TokioTimer},
        server::conn::auto::Builder,
        service::TowerToHyperService,
    };
    let (closing, _) = watch::channel(false);
    let mut connections = tokio::task::JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            () = &mut shutdown => break,
            (io, _peer) = listener.accept() => {
                let service = TowerToHyperService::new(app.clone());
                let mut closing = closing.subscribe();
                connections.spawn(async move {
                    let mut builder = Builder::new(TokioExecutor::new());
                    // Upgrades and the CONNECT protocol are intentionally off: no route uses them.
                    // The timer gives HTTP/1 hyper's 30 s header-read timeout, so a client that
                    // stalls while sending headers is dropped.
                    builder.http1().timer(TokioTimer::new());
                    builder
                        .http2()
                        .max_concurrent_streams(H2_MAX_STREAMS)
                        .initial_stream_window_size(H2_STREAM_WINDOW)
                        .initial_connection_window_size(H2_CONNECTION_WINDOW);
                    let connection = builder.serve_connection(TokioIo::new(io), service);
                    let mut connection = std::pin::pin!(connection);
                    tokio::select! {
                        _ = connection.as_mut() => {}
                        () = async { let _ = closing.wait_for(|value| *value).await; } => {
                            connection.as_mut().graceful_shutdown();
                            let _ = connection.as_mut().await;
                        }
                    }
                });
            }
            Some(_) = connections.join_next(), if !connections.is_empty() => {}
        }
    }
    let _ = closing.send(true);
    while connections.join_next().await.is_some() {}
    Ok(())
}

struct Connections {
    incoming: mpsc::Receiver<(std::net::TcpStream, SocketAddr)>,
    address: SocketAddr,
}
impl Listener for Connections {
    type Io = TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (TcpStream, SocketAddr) {
        loop {
            let Some((socket, peer)) = self.incoming.recv().await else {
                return std::future::pending().await;
            };
            match TcpStream::from_std(socket) {
                Ok(socket) => return (socket, peer),
                Err(error) => tracing::warn!(%error, "registering HTTP connection"),
            }
        }
    }
    fn local_addr(&self) -> io::Result<SocketAddr> {
        Ok(self.address)
    }
}

/// Serve each connection on one independent single-thread runtime. Warm searches receive
/// their first poll on that reactor; yielded searches continue on the caller's I/O runtime.
/// Shutdown stops acceptance and drains every reactor's existing connections.
pub async fn serve(
    listener: TcpListener,
    app: Router,
    shutdown: impl Future<Output = ()> + Send,
) -> io::Result<()> {
    let count = std::thread::available_parallelism().map_or(1, usize::from);
    serve_count(listener, app, shutdown, count, Arc::default()).await
}

/// The longest [`Reactors`]' drop waits for reactor threads to exit before leaving them behind.
const JOIN_DEADLINE: Duration = Duration::from_secs(5);

/// Serve until `signal` resolves, then shut down in an order that leaves nothing running on the
/// caller's runtime: stop accepting connections and begin stopping background jobs, give requests
/// in flight and the jobs one `grace` period, drop the connections of any request still running
/// and join the reactor threads, cancel queries on blocking threads and wait for those, and
/// return. Acknowledged writes are already durable in the WAL; whatever is interrupted is
/// crash-safe. Drop the runtime only after this returns, and `drained` says whether it is safe
/// to: when `false`, a blocking thread is still running, and the process should exit instead.
pub async fn serve_graceful(
    listener: TcpListener,
    app: Router,
    engine: bf_engine::Engine,
    signal: impl Future<Output = ()> + Send,
    grace: std::time::Duration,
) -> io::Result<Shutdown> {
    // A new serve starts with the query stop switch re-armed, so a second serve in this process
    // (tests, embedders) is not born cancelled.
    bf_engine::reset_stop_queries();
    let stuck = Arc::new(AtomicBool::new(false));
    let signalled = std::sync::Arc::new(tokio::sync::Notify::new());
    let count = std::thread::available_parallelism().map_or(1, usize::from);
    let server = serve_count(
        listener,
        app,
        {
            let (signalled, engine) = (signalled.clone(), engine.clone());
            async move {
                signal.await;
                tracing::info!("shutting down");
                signalled.notify_one();
                engine.begin_shutdown();
            }
        },
        count,
        stuck.clone(),
    );
    let mut server = Box::pin(server);
    // An error from the server does not skip the drain below: threads that outlive it would
    // still hit a runtime that is shutting down.
    let mut failure = None;
    let mut grace_expired = false;
    let deadline = tokio::select! {
        served = &mut server => {
            failure = served.err();
            tokio::time::Instant::now() + grace
        }
        () = signalled.notified() => {
            let deadline = tokio::time::Instant::now() + grace;
            if tokio::time::timeout_at(deadline, &mut server).await.is_err() {
                tracing::warn!("requests still in flight at shutdown were dropped");
                grace_expired = true;
            }
            deadline
        }
    };
    // Past the grace period, cancel queries on blocking threads before the reactors are joined:
    // each reactor waits briefly for those threads, and a read that was still slow after that
    // would poll a runtime that is gone.
    if grace_expired {
        bf_engine::stop_queries();
    }
    // Dropping the unfinished server future drops its reactors and joins their threads.
    drop(server);
    let remaining = |deadline: tokio::time::Instant| {
        deadline.saturating_duration_since(tokio::time::Instant::now())
    };
    let background_stopped = engine.shutdown(remaining(deadline)).await;
    bf_engine::stop_queries();
    let queries_stopped =
        bf_engine::drain_blocking(remaining(deadline).max(std::time::Duration::from_millis(500)))
            .await;
    if !queries_stopped {
        tracing::warn!("query threads still running at shutdown");
    }
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(Shutdown {
        background_stopped,
        drained: queries_stopped && background_stopped && !stuck.load(Ordering::Acquire),
    })
}

/// How [`serve_graceful`] ended.
#[derive(Debug, Clone, Copy)]
pub struct Shutdown {
    /// Every background job (indexing, compaction, GC, and so on) stopped within the grace period.
    pub background_stopped: bool,
    /// No blocking thread was still driving a query, so dropping the runtime is safe.
    pub drained: bool,
}

async fn serve_count(
    listener: TcpListener,
    app: Router,
    shutdown: impl Future<Output = ()> + Send,
    count: usize,
    stuck: Arc<AtomicBool>,
) -> io::Result<()> {
    let address = listener.local_addr()?;
    let io_runtime = tokio::runtime::Handle::current();
    let app = app.layer(middleware::from_fn_with_state(io_runtime.clone(), dispatch));
    let (stop, stopped) = watch::channel(false);
    let (abort, aborted) = watch::channel(false);
    let mut threads = Reactors {
        stuck: stuck.clone(),
        abort,
        handles: Vec::with_capacity(count),
    };
    let mut senders = Vec::with_capacity(count);
    let mut completions = tokio::task::JoinSet::new();
    for core in 0..count {
        let (sender, incoming) = mpsc::channel(128);
        senders.push(sender);
        let (app, mut stopped, io_runtime) = (app.clone(), stopped.clone(), io_runtime.clone());
        let stuck = stuck.clone();
        let mut aborted = aborted.clone();
        let (done, finished) = tokio::sync::oneshot::channel();
        let handle = std::thread::Builder::new()
            .name(format!("bf-http-{core}"))
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build();
                let result = runtime.and_then(|runtime| {
                    let (result, drained) =
                        runtime.block_on(bf_engine::on_query_reactor(io_runtime, async move {
                            let serving = serve_connections(
                                Connections { incoming, address },
                                app,
                                async move {
                                    let _ = stopped.wait_for(|value| *value).await;
                                },
                            );
                            // Past the caller's deadline, drop the connections and their requests
                            // instead of draining them.
                            let result = tokio::select! {
                                result = serving => result,
                                _ = aborted.wait_for(|value| *value) => Ok(()),
                            };
                            // A request that began on this reactor can have timers and sockets
                            // registered with its runtime, and a blocking thread may still be
                            // polling it (a dropped request is cancelled at its next await). Wait
                            // for those threads before this runtime goes away under them.
                            let drained =
                                bf_engine::drain_blocking(std::time::Duration::from_secs(2)).await;
                            (result, drained)
                        }));
                    if !drained {
                        // A thread is still polling this runtime's drivers: dropping it would
                        // panic that thread. Leak it, and tell the caller to exit the process.
                        stuck.store(true, Ordering::Release);
                        std::mem::forget(runtime);
                    }
                    result
                });
                let _ = done.send(result);
            })?;
        threads.handles.push(handle);
        completions.spawn(async move {
            finished
                .await
                .unwrap_or_else(|_| Err(io::Error::other("HTTP reactor stopped")))
        });
    }
    tokio::pin!(shutdown);
    let mut next = 0;
    let accepted = loop {
        tokio::select! {
            () = &mut shutdown => break Ok(()),
            finished = completions.join_next() => {
                break finished.unwrap().map_err(io::Error::other).and_then(|result| result);
            }
            connection = listener.accept() => {
                match connection {
                    Ok((socket, peer)) => {
                        let socket = socket.into_std()?;
                        if senders[next].send((socket, peer)).await.is_err() {
                            break Err(io::Error::other("HTTP reactor stopped accepting"));
                        }
                        next = (next + 1) % count;
                    }
                    Err(error) => {
                        tracing::warn!(%error, "accepting HTTP connection");
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    }
                }
            }
        }
    };
    let _ = stop.send(true);
    drop(senders);
    accepted?;
    while let Some(result) = completions.join_next().await {
        result.map_err(io::Error::other)??;
    }
    Ok(())
}

/// The reactor threads. Dropping this (the caller gave up waiting for the drain, or the future
/// was dropped) abandons whatever the reactors are still serving and joins their threads, so
/// that no request is polling on a thread of its own once the caller's runtime shuts down.
struct Reactors {
    /// Set when a reactor thread did not exit within [`JOIN_DEADLINE`].
    stuck: Arc<AtomicBool>,
    abort: watch::Sender<bool>,
    handles: Vec<std::thread::JoinHandle<()>>,
}
impl Drop for Reactors {
    fn drop(&mut self) {
        let _ = self.abort.send(true);
        // Join from a helper thread so a reactor stuck in a long CPU step cannot hold shutdown
        // up: past the deadline the threads are left running and `stuck` tells the caller not
        // to drop the runtime under them.
        let handles = std::mem::take(&mut self.handles);
        if handles.is_empty() {
            return;
        }
        let (done, joined) = std::sync::mpsc::channel();
        let helper = std::thread::Builder::new()
            .name("bf-http-join".into())
            .spawn(move || {
                for handle in handles {
                    let _ = handle.join();
                }
                let _ = done.send(());
            });
        let finished = helper.is_ok() && joined.recv_timeout(JOIN_DEADLINE).is_ok();
        if !finished {
            tracing::warn!("HTTP reactor threads still running at shutdown");
            self.stuck.store(true, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};

    /// POST the query route on an open keep-alive connection and return the response body.
    async fn raw_query(connection: &mut tokio::io::BufReader<TcpStream>) -> String {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};
        connection
            .write_all(
                b"POST /v2/namespaces/test/query HTTP/1.1\r\nHost: test\r\nContent-Length: 0\r\n\r\n",
            )
            .await
            .unwrap();
        let mut length = None;
        loop {
            let mut line = String::new();
            assert_ne!(connection.read_line(&mut line).await.unwrap(), 0);
            let line = line.trim_end().to_ascii_lowercase();
            if line.is_empty() {
                break;
            }
            if let Some(value) = line.strip_prefix("content-length:") {
                length = Some(value.trim().parse::<usize>().unwrap());
            }
        }
        let mut body = vec![0; length.expect("a content-length response")];
        connection.read_exact(&mut body).await.unwrap();
        String::from_utf8(body).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn connections_have_distinct_reactors_and_shutdown_drains() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/v2/namespaces/test/query",
            post(|| async {
                assert_eq!(
                    tokio::runtime::Handle::current().runtime_flavor(),
                    tokio::runtime::RuntimeFlavor::CurrentThread
                );
                std::thread::current().name().unwrap().to_owned()
            }),
        );
        async fn panicking() -> &'static str {
            panic!("test request panic");
        }
        let app = app.route("/panic", get(panicking));
        let app = app.route(
            "/write",
            get(|| async {
                assert_eq!(
                    tokio::runtime::Handle::current().runtime_flavor(),
                    tokio::runtime::RuntimeFlavor::MultiThread
                );
                "shared"
            }),
        );
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let serving = tokio::spawn(serve_count(
            listener,
            app,
            async {
                let _ = stopped.await;
            },
            2,
            Arc::default(),
        ));
        // Connection ownership is the property under test, so hold each connection ourselves:
        // an HTTP client's pool may open a second socket when a request follows the previous
        // response closely (the connection returns to the pool a moment after its body ends),
        // and a new socket is legitimately owned by the next reactor in the rotation.
        let mut connections = Vec::new();
        for _ in 0..2 {
            connections.push(tokio::io::BufReader::new(
                TcpStream::connect(address).await.unwrap(),
            ));
        }
        let mut names = Vec::new();
        for connection in &mut connections {
            names.push(raw_query(connection).await);
        }
        assert_eq!(names, ["bf-http-0", "bf-http-1"]);
        for (connection, expected) in connections.iter_mut().zip(names) {
            assert_eq!(raw_query(connection).await, expected);
        }
        let clients = [reqwest::Client::new()];
        assert_eq!(
            clients[0]
                .get(format!("http://{address}/write"))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap(),
            "shared"
        );
        let failed = clients[0]
            .get(format!("http://{address}/panic"))
            .send()
            .await
            .unwrap();
        assert_eq!(
            failed.status(),
            axum::http::StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(failed.headers()["x-should-retry"], "false");
        assert_eq!(
            failed.json::<serde_json::Value>().await.unwrap()["status"],
            "error"
        );
        stop.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), serving)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}
