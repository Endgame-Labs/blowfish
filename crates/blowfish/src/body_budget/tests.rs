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
    server_with_store(test_store().await, limit, None).await
}

async fn test_store() -> bf_storage::Storage {
    bf_storage::Storage::open(&bf_storage::StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap()
}

async fn server_with_store(
    store: bf_storage::Storage,
    limit: usize,
    key: Option<&str>,
) -> (axum::Router, Arc<BodyBudget>) {
    let keys = KeyStore::from_storage(store.clone(), key, Duration::from_secs(5))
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
    let state = app_state(
        engine,
        keys,
        ServerOptions {
            auth_enabled: key.is_some(),
            ..Default::default()
        },
        limit,
    );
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
        let held = limited.then(|| hold(&budget, 3 * budget.capacity / 4));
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
    let _held = hold(&budget, budget.capacity);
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
        let _held = hold(&budget, 3 * budget.capacity / 4);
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
        *budget.claim.lock().unwrap() = None;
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

fn hold(budget: &BodyBudget, units: usize) -> OwnedSemaphorePermit {
    budget.reserve(units, 0, Admission::Write).unwrap()
}

#[tokio::test(start_paused = true)]
async fn an_exclusive_write_gets_the_next_turn_under_steady_small_load() {
    let (app, budget) = server().await;
    let mut held = Some(hold(&budget, 1));
    let mut oversized = payload(BUDGET as usize + 1);
    let mut retries = 0;
    loop {
        // A small write arrives before every attempt. Once the first large
        // refusal records the claim, small commits cannot refill the reserve.
        let small = send_write(&app, "small", payload(128)).await;
        assert_eq!(
            small.status(),
            if retries == 0 {
                StatusCode::OK
            } else {
                StatusCode::TOO_MANY_REQUESTS
            },
        );
        let response = send_write(&app, "large", oversized.clone()).await;
        if response.status() == StatusCode::OK {
            break;
        }
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        retries += 1;
        assert!(retries <= 2);
        assert_ne!(
            small.headers().get("retry-after-ms"),
            response.headers().get("retry-after-ms")
        );
        if retries == 2 {
            drop(held.take());
            // The turn depends on size, so a different body can take it.
            oversized[33] = b'b';
        }
        tokio::time::advance(Duration::from_millis(250)).await;
    }
    assert_eq!(retries, 2);
    assert!(budget.claim.lock().unwrap().is_none());
    assert_eq!(
        send_write(&app, "small", payload(128)).await.status(),
        StatusCode::OK
    );
}

async fn send_gzip(app: &axum::Router, raw: &[u8]) -> Response {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(raw).unwrap();
    let compressed = encoder.finish().unwrap();
    app.clone()
        .oneshot(
            write("shared")
                .header("authorization", "Bearer same-principal")
                .header("content-encoding", "gzip")
                .header("content-length", compressed.len())
                .body(Body::from(compressed))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test(start_paused = true)]
async fn a_same_route_gzip_write_fits_beside_an_unrelated_claim() {
    let (app, budget) =
        server_with_store(test_store().await, BODY_LIMIT, Some("same-principal")).await;
    let held = hold(&budget, 85);
    let large = payload(13 << 10);
    let small = payload(128);
    assert_eq!(
        send_gzip(&app, &large).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    let claim = budget.claim.lock().unwrap().unwrap();
    assert!(claim.units > budget.capacity / 2);
    let small_charge = budget.units(shape::working_set(&small, small.len(), false));
    assert!(claim.units + small_charge < budget.capacity);
    assert_eq!(
        send_gzip(&app, &small).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    drop(held);
    assert_eq!(send_gzip(&app, &small).await.status(), StatusCode::OK);
    assert_eq!(budget.claim.lock().unwrap().unwrap().units, claim.units);
    assert_eq!(send_gzip(&app, &large).await.status(), StatusCode::OK);
    assert!(budget.claim.lock().unwrap().is_none());
    assert_eq!(send_gzip(&app, &small).await.status(), StatusCode::OK);
}

#[tokio::test]
async fn a_chunked_retry_can_take_the_claim_with_different_frames() {
    let (app, budget) = server().await;
    let held = hold(&budget, 85);
    let raw = payload(13 << 10);
    let frames = raw
        .chunks(7 << 10)
        .map(|chunk| Ok::<_, Infallible>(Bytes::copy_from_slice(chunk)))
        .collect::<Vec<_>>();
    let response = app
        .clone()
        .oneshot(
            write("shared")
                .body(Body::from_stream(stream::iter(frames)))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let claim = budget.claim.lock().unwrap().unwrap();
    assert_eq!(
        claim.units,
        budget.units(shape::working_set(&raw, raw.len(), false))
    );
    drop(held);
    let response = app
        .oneshot(write("shared").body(Body::from(raw)).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(budget.claim.lock().unwrap().is_none());
}

#[tokio::test(start_paused = true)]
async fn an_abandoned_turn_expires_even_with_repeated_small_refusals() {
    let (app, budget) = server().await;
    let held = hold(&budget, 1);
    let large = send_write(&app, "large", payload(BUDGET as usize + 1)).await;
    assert_eq!(large.status(), StatusCode::TOO_MANY_REQUESTS);
    drop(held);
    tokio::time::advance(CLAIM_TTL - Duration::from_millis(1)).await;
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
    let held = hold(&budget, budget.capacity - packed);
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
    drop(held);
    assert_eq!(send_write(&app, "v2", raw).await.status(), StatusCode::OK);
}

#[tokio::test]
async fn writes_reserve_for_the_working_set_after_receiving_the_body() {
    let ids = (0..48).map(|id| id.to_string()).collect::<Vec<_>>();
    let rows = ids
        .iter()
        .map(|id| format!(r#"{{"id":{id},"x":0,"y":1,"z":[]}}"#))
        .collect::<Vec<_>>();
    let mut wide = serde_json::Map::from_iter([("id".into(), json!([0, 1, 2, 3, 4, 5, 6, 7]))]);
    for column in 0..16 {
        wide.insert(format!("attr_{column}"), json!([0, 0, 0, 0, 0, 0, 0, 0]));
    }
    for raw in [
        format!(
            r#"{{"schema":{{"z":"[]int"}},"upsert_rows":[{}]}}"#,
            rows.join(",")
        ),
        format!(r#"{{"upsert_colu\u006dns":{{"id":[{}]}}}}"#, ids.join(",")),
        json!({"upsert_columns": wide}).to_string(),
        format!(
            r#"{{"schema":{{"text":{{"type":"string","filterable":false}}}},
                "upsert_rows":[{{"id":1,"text":"{}"}}]}}"#,
            "a".repeat(6_000),
        ),
    ] {
        let (app, budget) = server().await;
        let held = hold(&budget, 3 * budget.capacity / 4);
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
async fn a_compact_upload_can_grow_its_claim_after_refusal_at_receive() {
    let (app, budget) = server().await;
    let ids = (0..48).map(|id| id.to_string()).collect::<Vec<_>>();
    let raw = format!(r#"{{"upsert_columns":{{"id":[{}]}}}}"#, ids.join(",")).into_bytes();
    let receive = budget.units(raw.len() * RECEIVE_PER_BYTE);
    let expanded = budget.units(shape::working_set(&raw, raw.len(), false));
    assert!(receive < budget.capacity / 2);
    assert!(expanded > budget.capacity / 2);
    let full = hold(&budget, budget.capacity);
    assert_eq!(
        send_write(&app, "columns", raw.clone()).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    drop(full);
    let partial = hold(&budget, budget.capacity - expanded + 1);
    assert_eq!(
        send_write(&app, "columns", raw.clone()).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    drop(partial);
    assert_eq!(budget.claim.lock().unwrap().unwrap().units, expanded);
    assert_eq!(
        send_write(&app, "columns", raw).await.status(),
        StatusCode::OK
    );
    assert!(budget.claim.lock().unwrap().is_none());
}

#[tokio::test]
async fn the_request_limit_applies_to_wire_and_decoded_bodies() {
    let (app, budget) = server().await;
    let _full = hold(&budget, budget.capacity);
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
    for full in [false, true] {
        let held = full.then(|| hold(&budget, budget.capacity));
        let response = app
            .clone()
            .oneshot(
                write("too-large")
                    .header("content-encoding", "gzip")
                    .header("content-length", gzip.len())
                    .body(Body::from(gzip.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(budget.claim.lock().unwrap().is_none());
        drop(held);
        assert_eq!(budget.permits.available_permits(), budget.capacity);
    }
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
        let (app, budget) = server_with_store(storage, BODY_LIMIT, None).await;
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
