use super::*;
use crate::{ServerOptions, app, app_state};
use axum::http::{Request, StatusCode};
use bf_auth::KeyStore;
use bf_engine::{Engine, EngineConfig};
use flate2::{Compression, write::GzEncoder};
use futures::{StreamExt, stream};
use serde_json::{Value, json};
use std::{convert::Infallible, io::Write, net::SocketAddr, sync::Arc};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::oneshot,
    task::JoinHandle,
    time::{sleep, timeout},
};
use tower::ServiceExt;

const BUDGET: u64 = 128 << 10;
const BODY_LIMIT: usize = 512 << 10;
const PROGRESS: Duration = Duration::from_secs(3);

async fn server() -> (axum::Router, Arc<BodyBudget>) {
    server_with_limit(BODY_LIMIT).await
}

async fn server_with_limit(limit: usize) -> (axum::Router, Arc<BodyBudget>) {
    let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    server_with_store(store, limit).await
}

async fn server_with_store(
    store: bf_storage::Storage,
    limit: usize,
) -> (axum::Router, Arc<BodyBudget>) {
    let keys = KeyStore::from_storage(store.clone(), None, Duration::from_secs(5))
        .await
        .unwrap();
    let engine = Engine::with_config(
        store,
        EngineConfig {
            max_unindexed_bytes: BUDGET,
            indexing: false,
            ..Default::default()
        },
    );
    let state = app_state(engine, keys, ServerOptions::default(), limit);
    let budget = state.write_bodies.clone();
    (app(state), budget)
}

async fn listen(app: axum::Router) -> (SocketAddr, oneshot::Sender<()>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel();
    let serving = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    (address, stop, serving)
}

async fn upload(address: SocketAddr, route: &str, headers: &str) -> TcpStream {
    let mut socket = TcpStream::connect(address).await.unwrap();
    let head = format!(
        "POST {route} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{headers}\r\n"
    );
    socket.write_all(head.as_bytes()).await.unwrap();
    socket
}

async fn until(mut progressed: impl FnMut() -> bool) {
    timeout(PROGRESS, async {
        while !progressed() {
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the server stopped making progress");
}

fn payload(size: usize) -> Vec<u8> {
    let mut bytes = br#"{"upsert_rows":[{"id":1,"title":"sample"}]}"#.to_vec();
    bytes.resize(size, b' ');
    bytes
}

fn write(namespace: &str) -> axum::http::request::Builder {
    Request::post(format!("/v2/namespaces/{namespace}")).header("content-type", "application/json")
}

#[tokio::test(start_paused = true)]
async fn idle_gzip_upload_releases_its_charge_and_closes_the_connection() {
    let (app, budget) = server().await;
    let mut gzip = GzEncoder::new(Vec::new(), Compression::fast());
    gzip.write_all(&payload(4096)).unwrap();
    gzip.flush().unwrap();
    // Send a valid prefix without the gzip footer or the rest of the declared wire body.
    let prefix = Ok::<_, Infallible>(Bytes::copy_from_slice(gzip.get_ref()));
    let body = Body::from_stream(stream::iter([prefix]).chain(stream::pending()));
    let sent = TokioInstant::now();
    let response = app
        .oneshot(
            write("idle")
                .header("content-encoding", "gzip")
                .header("content-length", "4096")
                .body(body)
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sent.elapsed(), BODY_IDLE_TIMEOUT);
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(response.headers()["connection"], "close");
    assert_eq!(budget.permits.available_permits(), budget.capacity);
}

#[tokio::test(start_paused = true)]
async fn slow_upload_may_take_longer_than_the_idle_timeout() {
    let (app, budget) = server().await;
    let raw = payload(1024);
    let frames = raw
        .chunks(256)
        .map(Bytes::copy_from_slice)
        .collect::<Vec<_>>();
    let stream = stream::iter(frames).then(|frame| async move {
        sleep(Duration::from_secs(25)).await;
        Ok::<_, Infallible>(frame)
    });
    let start = TokioInstant::now();
    let response = app
        .oneshot(write("slow").body(Body::from_stream(stream)).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(start.elapsed() > BODY_IDLE_TIMEOUT);
    assert_eq!(budget.permits.available_permits(), budget.capacity);
}

#[tokio::test]
async fn full_reserve_rejects_expect_continue_without_reading_its_body() {
    let (app, budget) = server().await;
    let project = Request::post("/_blowfish/v1/projects")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"id":"other-project","name":"Other project"}"#,
        ))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(project).await.unwrap().status(),
        StatusCode::CREATED
    );

    let (address, stop, serving) = listen(app).await;
    let fully_charged = BUDGET as usize / RECEIVE_PER_BYTE;
    let held = upload(
        address,
        "/v2/namespaces/stalled",
        &format!("Content-Length: {fully_charged}\r\n"),
    )
    .await;
    until(|| budget.permits.available_permits() == 0).await;

    let mut other = upload(
        address,
        "/v2/namespaces/other",
        "X-Blowfish-Project: other-project\r\nContent-Length: 128\r\nExpect: 100-continue\r\nConnection: close\r\n",
    )
    .await;
    let mut response = String::new();
    timeout(PROGRESS, other.read_to_string(&mut response))
        .await
        .expect("429 must arrive without waiting for anyone to upload")
        .unwrap();
    let (headers, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("HTTP/1.1 429 "), "{headers}");
    assert!(headers.contains("\r\nretry-after: 1\r\n"), "{headers}");
    assert!(headers.contains("\r\nretry-after-ms:"), "{headers}");
    assert!(
        headers.contains("\r\nx-should-retry: true\r\n"),
        "{headers}"
    );
    assert_eq!(
        serde_json::from_str::<Value>(body).unwrap(),
        json!({"status":"error","error":"in-flight writes exceed write memory reserve"})
    );
    assert_eq!(budget.permits.available_permits(), 0);

    drop(held);
    until(|| budget.permits.available_permits() == budget.capacity).await;
    stop.send(()).unwrap();
    serving.await.unwrap();
}

#[tokio::test]
async fn gzip_and_chunked_uploads_charge_decoded_bytes() {
    let (app, budget) = server().await;
    let raw = payload(BUDGET as usize + 1);
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&raw).unwrap();
    let gzip = encoder.finish().unwrap();

    let (address, stop, serving) = listen(app.clone()).await;
    for limited in [true, false] {
        let held = limited.then(|| budget.reserve(3 * budget.capacity / 4, None).unwrap());
        let expected = if limited {
            StatusCode::TOO_MANY_REQUESTS
        } else {
            StatusCode::OK
        };
        let response = app
            .clone()
            .oneshot(
                write("gzip")
                    .header("content-encoding", "gzip")
                    .header("content-length", gzip.len())
                    .body(Body::from(gzip.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);

        let mut chunked = upload(
            address,
            "/v2/namespaces/chunked",
            "Transfer-Encoding: chunked\r\nConnection: close\r\n",
        )
        .await;
        let mut wire = Vec::new();
        for data in raw.chunks(513) {
            write!(&mut wire, "{:x}\r\n", data.len()).unwrap();
            wire.extend_from_slice(data);
            wire.extend_from_slice(b"\r\n");
        }
        wire.extend_from_slice(b"0\r\n\r\n");
        chunked.write_all(&wire).await.unwrap();
        let mut response = String::new();
        timeout(PROGRESS, chunked.read_to_string(&mut response))
            .await
            .unwrap()
            .unwrap();
        assert!(
            response.starts_with(&format!("HTTP/1.1 {} ", expected.as_u16())),
            "{response}"
        );
        drop(held);
        assert_eq!(budget.permits.available_permits(), budget.capacity);
    }
    stop.send(()).unwrap();
    serving.await.unwrap();
}

#[tokio::test]
async fn disconnect_releases_a_partial_chunked_body() {
    let (app, budget) = server().await;
    let (address, stop, serving) = listen(app).await;
    let mut socket = upload(
        address,
        "/v1/namespaces/cancelled",
        "Transfer-Encoding: chunked\r\n",
    )
    .await;
    socket.write_all(b"80\r\n").await.unwrap();
    socket.write_all(&[b' '; 128]).await.unwrap();
    socket.write_all(b"\r\n").await.unwrap();
    until(|| budget.permits.available_permits() < budget.capacity).await;
    drop(socket);
    until(|| budget.permits.available_permits() == budget.capacity).await;
    stop.send(()).unwrap();
    serving.await.unwrap();
}

#[tokio::test]
async fn a_body_larger_than_the_reserve_is_admitted_alone() {
    let (app, budget) = server().await;
    let raw = payload(BUDGET as usize + 1);
    let (address, stop, serving) = listen(app.clone()).await;
    let first = upload(
        address,
        "/v2/namespaces/exclusive",
        &format!("Content-Length: {}\r\nConnection: close\r\n", raw.len()),
    )
    .await;
    until(|| budget.permits.available_permits() == 0).await;
    for length in [None, Some(raw.len()), Some(128)] {
        let mut request = write("blocked");
        if let Some(length) = length {
            request = request.header("content-length", length);
        }
        let response = app
            .clone()
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    }
    let mut first = first;
    first.write_all(&raw).await.unwrap();
    let mut response = String::new();
    timeout(PROGRESS, first.read_to_string(&mut response))
        .await
        .unwrap()
        .unwrap();
    assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
    assert_eq!(budget.permits.available_permits(), budget.capacity);
    stop.send(()).unwrap();
    serving.await.unwrap();
}

#[tokio::test]
async fn declared_body_larger_than_socket_buffers_receives_a_429() {
    let (app, budget) = server_with_limit(16 << 20).await;
    let _held = budget.reserve(budget.capacity, None).unwrap();
    let (address, stop, serving) = listen(app).await;
    let response = reqwest::Client::builder()
        .http1_only()
        .timeout(PROGRESS)
        .build()
        .unwrap()
        .post(format!("http://{address}/v2/namespaces/declared"))
        .header("content-type", "application/json")
        .body(payload(8 << 20))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(response.headers().contains_key("retry-after-ms"));
    drop(response);
    stop.send(()).unwrap();
    serving.await.unwrap();
}

#[tokio::test]
async fn midstream_refusals_drain_large_chunked_and_gzip_uploads() {
    let (app, budget) = server_with_limit(16 << 20).await;
    let (address, stop, serving) = listen(app).await;
    let raw = payload(8 << 20);
    let mut gzip = GzEncoder::new(Vec::new(), Compression::none());
    gzip.write_all(&raw).unwrap();
    let gzip = gzip.finish().unwrap();
    for compressed in [false, true] {
        let _held = budget.reserve(3 * budget.capacity / 4, None).unwrap();
        let headers = if compressed {
            format!(
                "Content-Encoding: gzip\r\nContent-Length: {}\r\n",
                gzip.len()
            )
        } else {
            "Transfer-Encoding: chunked\r\n".to_owned()
        };
        let mut socket = upload(
            address,
            "/v2/namespaces/midstream",
            &format!("{headers}Connection: close\r\n"),
        )
        .await;
        timeout(PROGRESS, async {
            if compressed {
                socket.write_all(&gzip).await.unwrap();
            } else {
                for chunk in raw.chunks(64 << 10) {
                    socket
                        .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                        .await
                        .unwrap();
                    socket.write_all(chunk).await.unwrap();
                    socket.write_all(b"\r\n").await.unwrap();
                }
                socket.write_all(b"0\r\n\r\n").await.unwrap();
            }
            let mut response = String::new();
            socket.read_to_string(&mut response).await.unwrap();
            assert!(response.starts_with("HTTP/1.1 429 "), "{response}");
            assert!(response.contains("\r\nretry-after-ms: "), "{response}");
        })
        .await
        .unwrap();
        // Exercise the second encoding from a fresh turn.
        *budget.next_large.lock().unwrap() = None;
    }
    stop.send(()).unwrap();
    serving.await.unwrap();
}

async fn send_write(app: &axum::Router, namespace: &str, raw: Vec<u8>) -> Response {
    app.clone()
        .oneshot(
            write(namespace)
                .header("content-length", raw.len())
                .body(Body::from(raw))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn an_exclusive_write_gets_the_next_turn_under_steady_small_load() {
    let (app, budget) = server().await;
    let first_small = budget.reserve(1, None).unwrap();
    let oversized = payload(BUDGET as usize + 1);
    let first = send_write(&app, "large", oversized.clone()).await;
    assert_eq!(first.status(), StatusCode::TOO_MANY_REQUESTS);
    for _ in 0..8 {
        let small = send_write(&app, "small", payload(128)).await;
        assert_eq!(small.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_ne!(
            small.headers()["retry-after-ms"],
            first.headers()["retry-after-ms"]
        );
    }
    drop(first_small);
    // New small requests keep arriving between attempts. None can take the last
    // permit the claimant needs, even after prior traffic has drained.
    for _ in 0..8 {
        assert_eq!(
            send_write(&app, "small", payload(128)).await.status(),
            StatusCode::TOO_MANY_REQUESTS
        );
    }
    let mut another = oversized.clone();
    another[33] = b'b';
    assert_eq!(
        send_write(&app, "large", another).await.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "a competing upload has the same route, length, and principal"
    );
    assert_eq!(
        send_write(&app, "large", oversized).await.status(),
        StatusCode::OK
    );
    assert_eq!(
        send_write(&app, "small", payload(128)).await.status(),
        StatusCode::OK
    );
}

#[tokio::test(start_paused = true)]
async fn an_abandoned_turn_expires() {
    let (app, budget) = server().await;
    let held = budget.reserve(1, None).unwrap();
    let large = send_write(&app, "large", payload(BUDGET as usize + 1)).await;
    assert_eq!(large.status(), StatusCode::TOO_MANY_REQUESTS);
    drop(held);
    let hint = large.headers()["retry-after"]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    let bound = Duration::from_secs(hint) * 4;
    tokio::time::advance(bound - Duration::from_millis(1)).await;
    assert_eq!(
        send_write(&app, "small", payload(128)).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    tokio::time::advance(Duration::from_millis(1)).await;
    assert_eq!(
        send_write(&app, "small", payload(128)).await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn the_legacy_tree_has_its_own_memory_charge() {
    let (app, budget) = server().await;
    let raw = format!(
        r#"{{"upsert_rows":[{{"id":1,"scores":[{}]}}]}}"#,
        "0,".repeat(500) + "0"
    )
    .into_bytes();
    let packed = budget.units(shape::working_set(&raw, raw.len(), false));
    let legacy = budget.units(shape::working_set(&raw, raw.len(), true));
    assert!(legacy > packed);
    let _held = budget.reserve(budget.capacity - packed, None).unwrap();
    let response = app
        .clone()
        .oneshot(
            Request::post("/v1/namespaces/legacy")
                .header("content-type", "application/json")
                .header("content-length", raw.len())
                .body(Body::from(raw.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(send_write(&app, "v2", raw).await.status(), StatusCode::OK);
}

#[tokio::test]
async fn writes_reserve_for_the_working_set_after_receiving_the_body() {
    let ids = (0..48).map(|id| id.to_string()).collect::<Vec<_>>();
    let rows = ids
        .iter()
        .map(|id| format!(r#"{{"id":{id},"x":0,"y":1,"z":[]}}"#))
        .collect::<Vec<_>>();
    for raw in [
        format!(
            r#"{{"schema":{{"z":"[]int"}},"upsert_rows":[{}]}}"#,
            rows.join(",")
        ),
        format!(r#"{{"upsert_colu\u006dns":{{"id":[{}]}}}}"#, ids.join(",")),
        format!(
            r#"{{"schema":{{"text":{{"type":"string","filterable":false}}}},
                "upsert_rows":[{{"id":1,"text":"{}"}}]}}"#,
            "a".repeat(6_000),
        ),
    ] {
        let (app, budget) = server().await;
        let held = budget.reserve(3 * budget.capacity / 4, None).unwrap();
        let raw = raw.into_bytes();
        let response = send_write(&app, "expanded", raw.clone()).await;
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        drop(held);
        assert_eq!(
            send_write(&app, "expanded", raw).await.status(),
            StatusCode::OK
        );
    }
}

#[tokio::test]
async fn a_compact_upload_can_claim_a_large_turn_when_refused_at_receive() {
    let (app, budget) = server().await;
    let ids = (0..48).map(|id| id.to_string()).collect::<Vec<_>>();
    let raw = format!(r#"{{"upsert_columns":{{"id":[{}]}}}}"#, ids.join(",")).into_bytes();
    let receive = budget.units(raw.len() * RECEIVE_PER_BYTE);
    let expanded = budget.units(shape::working_set(&raw, raw.len(), false));
    assert!(receive < budget.capacity / 2);
    assert!(expanded > budget.capacity / 2);
    let held = budget.reserve(budget.capacity, None).unwrap();
    assert_eq!(
        send_write(&app, "columns", raw.clone()).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    drop(held);
    let claimed = budget.next_large.lock().unwrap().unwrap().units;
    assert!(claimed >= expanded);
    assert!(
        budget
            .reserve(budget.capacity - claimed + 1, None)
            .is_none()
    );
    assert_eq!(
        send_write(&app, "columns", raw).await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn the_request_limit_applies_to_wire_and_decoded_bodies() {
    let (app, budget) = server().await;
    let _full = budget.reserve(budget.capacity, None).unwrap();
    let response = app
        .clone()
        .oneshot(
            write("too-large")
                .header("content-length", BODY_LIMIT + 1)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    drop(_full);

    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&payload(BODY_LIMIT + 1)).unwrap();
    let gzip = encoder.finish().unwrap();
    let response = app
        .oneshot(
            write("too-large")
                .header("content-encoding", "gzip")
                .header("content-length", gzip.len())
                .body(Body::from(gzip))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(budget.permits.available_permits(), budget.capacity);
}

mod queued {
    use super::*;
    use futures::stream::BoxStream;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult,
        memory::InMemory, path::Path as ObjectPath,
    };
    use std::fmt;
    use tokio::sync::Notify;

    #[derive(Debug, Default)]
    struct CommitGate {
        inner: InMemory,
        entered: Notify,
        release: Notify,
    }

    impl fmt::Display for CommitGate {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("write admission test store")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CommitGate {
        async fn put_opts(
            &self,
            path: &ObjectPath,
            payload: PutPayload,
            options: PutOptions,
        ) -> StoreResult<PutResult> {
            if path.as_ref().contains("/held/wal/") {
                self.entered.notify_one();
                self.release.notified().await;
            }
            self.inner.put_opts(path, payload, options).await
        }

        async fn put_multipart_opts(
            &self,
            path: &ObjectPath,
            options: PutMultipartOptions,
        ) -> StoreResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(path, options).await
        }

        async fn get_opts(&self, path: &ObjectPath, options: GetOptions) -> StoreResult<GetResult> {
            self.inner.get_opts(path, options).await
        }

        fn delete_stream(
            &self,
            paths: BoxStream<'static, StoreResult<ObjectPath>>,
        ) -> BoxStream<'static, StoreResult<ObjectPath>> {
            self.inner.delete_stream(paths)
        }

        fn list(&self, prefix: Option<&ObjectPath>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> StoreResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: CopyOptions,
        ) -> StoreResult<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    async fn gated_server() -> (axum::Router, Arc<BodyBudget>, Arc<CommitGate>) {
        let gate = Arc::new(CommitGate::default());
        let storage = bf_storage::Storage::from_backend(
            gate.clone(),
            ObjectPath::from("body-budget"),
            false,
            false,
        )
        .await
        .unwrap();
        let (app, budget) = server_with_store(storage, BODY_LIMIT).await;
        (app, budget, gate)
    }

    #[tokio::test]
    async fn disconnect_does_not_release_a_queued_writes_charge() {
        let (app, budget, gate) = gated_server().await;
        let handler = tokio::spawn({
            let app = app.clone();
            async move { send_write(&app, "held", payload(BUDGET as usize)).await }
        });
        timeout(PROGRESS, gate.entered.notified()).await.unwrap();
        handler.abort();
        assert!(handler.await.unwrap_err().is_cancelled());
        assert_eq!(budget.permits.available_permits(), 0);
        assert_eq!(
            send_write(&app, "second", payload(128)).await.status(),
            StatusCode::TOO_MANY_REQUESTS,
        );
        gate.release.notify_one();
        until(|| budget.permits.available_permits() == budget.capacity).await;
        assert_eq!(
            send_write(&app, "second", payload(128)).await.status(),
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn an_async_copy_owns_the_reservation_after_the_202() {
        let (app, budget, gate) = gated_server().await;
        assert_eq!(
            send_write(&app, "source", payload(128)).await.status(),
            StatusCode::OK
        );
        let mut body = br#"{"copy_from_namespace":"source"}"#.to_vec();
        body.resize(BUDGET as usize, b' ');
        let accepted = send_write(&app, "held/async", body).await;
        assert_eq!(accepted.status(), StatusCode::ACCEPTED);
        timeout(PROGRESS, gate.entered.notified()).await.unwrap();
        assert_eq!(budget.permits.available_permits(), 0);
        assert_eq!(
            send_write(&app, "second", payload(128)).await.status(),
            StatusCode::TOO_MANY_REQUESTS,
        );
        gate.release.notify_one();
        until(|| budget.permits.available_permits() == budget.capacity).await;
        assert_eq!(
            send_write(&app, "second", payload(128)).await.status(),
            StatusCode::OK
        );
    }
}
