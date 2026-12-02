//! Independent HTTP reactors with round-robin connection ownership.
use axum::{
    Router,
    extract::{Request, State},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    serve::Listener,
};
use std::{future::Future, io, net::SocketAddr};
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
    serve_count(listener, app, shutdown, count).await
}

async fn serve_count(
    listener: TcpListener,
    app: Router,
    shutdown: impl Future<Output = ()> + Send,
    count: usize,
) -> io::Result<()> {
    let address = listener.local_addr()?;
    let io_runtime = tokio::runtime::Handle::current();
    let app = app.layer(middleware::from_fn_with_state(io_runtime.clone(), dispatch));
    let (stop, stopped) = watch::channel(false);
    let mut senders = Vec::with_capacity(count);
    let mut completions = tokio::task::JoinSet::new();
    for core in 0..count {
        let (sender, incoming) = mpsc::channel(128);
        senders.push(sender);
        let (app, mut stopped, io_runtime) = (app.clone(), stopped.clone(), io_runtime.clone());
        let (done, finished) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name(format!("bf-http-{core}"))
            .spawn(move || {
                let result = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .and_then(|runtime| {
                        runtime.block_on(bf_engine::on_query_reactor(io_runtime, async move {
                            axum::serve(Connections { incoming, address }, app)
                                .with_graceful_shutdown(async move {
                                    let _ = stopped.wait_for(|value| *value).await;
                                })
                                .await
                        }))
                    });
                let _ = done.send(result);
            })?;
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
