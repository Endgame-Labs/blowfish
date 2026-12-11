use super::*;
use crate::{ServerOptions, app, app_state};
use axum::http::{Request, StatusCode};
use bf_auth::KeyStore;
use bf_engine::{Engine, EngineConfig};
use flate2::{Compression, write::GzEncoder};
use futures::{StreamExt, future::join_all, poll, stream};
use serde_json::json;
use std::{convert::Infallible, io::Write, net::SocketAddr, pin::pin, sync::Arc};
use tokio::{
    io::AsyncWriteExt,
    net::{TcpListener, TcpStream},
    sync::oneshot,
    task::JoinHandle,
    time::{Instant as TokioInstant, sleep, timeout},
};
use tower::ServiceExt;

const BUDGET: u64 = 128 << 10;
const BODY_LIMIT: usize = 512 << 10;
const PROGRESS: Duration = Duration::from_secs(3);

async fn server() -> (axum::Router, Arc<BodyBudget>) {
    server_with_limit(BODY_LIMIT).await
}

async fn server_with_limit(limit: usize) -> (axum::Router, Arc<BodyBudget>) {
    server_with_store(test_store().await, limit).await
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
        crate::reactors::serve(listener, app, async {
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
async fn idle_gzip_upload_closes_the_connection() {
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
async fn a_stalled_upload_holds_no_reserve() {
    let (app, budget) = server().await;
    let prefix = Ok::<_, Infallible>(Bytes::from_static(b"{"));
    let body = Body::from_stream(stream::iter([prefix]).chain(stream::pending()));
    let mut stalled = pin!(
        app.clone().oneshot(
            write("stalled")
                .header("content-length", BUDGET)
                .body(body)
                .unwrap(),
        )
    );
    assert!(poll!(&mut stalled).is_pending());
    assert_eq!(budget.permits.available_permits(), budget.capacity);
    // Small writes have their own read-ahead pool, so the stalled upload cannot hold them.
    assert_eq!(
        send_write(&app, "small", payload(128)).await.status(),
        StatusCode::OK
    );
    assert!(poll!(&mut stalled).is_pending());
}

#[tokio::test(start_paused = true)]
async fn a_stalled_big_upload_gives_up_its_unread_bytes_after_the_lease() {
    let (app, budget) = server().await;
    let prefix = Ok::<_, Infallible>(Bytes::from_static(b"{"));
    let body = Body::from_stream(stream::iter([prefix]).chain(stream::pending()));
    let mut stalled = pin!(
        app.clone().oneshot(
            write("stalled")
                .header("content-length", BUDGET)
                .body(body)
                .unwrap(),
        )
    );
    assert!(poll!(&mut stalled).is_pending());
    assert_eq!(budget.large_pool.available_permits(), 0);
    // A second big write waits at the sender: its body is not polled while the pool is empty.
    let polled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = polled.clone();
    let frames = stream::once(async move {
        seen.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok::<_, Infallible>(Bytes::from(payload(BUDGET as usize + 1)))
    });
    let mut waiting = pin!(
        app.clone().oneshot(
            write("waiting")
                .header("content-length", BUDGET + 1)
                .body(Body::from_stream(frames))
                .unwrap(),
        )
    );
    assert!(poll!(&mut waiting).is_pending());
    assert!(!polled.load(std::sync::atomic::Ordering::SeqCst));
    // The stalled sender gives its whole charge back when its lease runs out.
    let response = timeout(Duration::from_secs(10), async {
        tokio::select! {
            r = &mut waiting => r,
            _ = &mut stalled => unreachable!("the stalled upload never finishes"),
        }
    })
    .await
    .unwrap();
    assert_eq!(response.unwrap().status(), StatusCode::OK);
    assert!(polled.load(std::sync::atomic::Ordering::SeqCst));
}

#[tokio::test]
async fn read_ahead_bytes_are_returned_once_the_body_holds_its_reserve() {
    let (app, budget) = server().await;
    assert_eq!(
        send_write(&app, "pool", payload(BUDGET as usize + 1))
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(budget.large_pool.available_permits(), budget.pool_capacity);
    assert_eq!(budget.small_pool.available_permits(), budget.pool_capacity);
    assert_eq!(budget.permits.available_permits(), budget.capacity);
}

/// A body fully received while the reserve is busy gives back its read-ahead charge at the end of
/// its lease, so a new small write is admitted, and it still gets the reserve once it frees up.
#[tokio::test(start_paused = true)]
async fn a_body_queued_for_the_reserve_releases_its_charge_at_the_lease() {
    let (app, budget) = server().await;
    let busy = hold(&budget, budget.capacity);
    let mut queued = pin!(
        app.clone().oneshot(
            write("queued")
                .header("content-length", 1000)
                .body(Body::from(payload(1000)))
                .unwrap(),
        )
    );
    for _ in 0..5 {
        assert!(poll!(&mut queued).is_pending());
        tokio::task::yield_now().await;
    }
    assert!(budget.small_pool.available_permits() < budget.pool_capacity);
    let mut next = pin!(
        app.clone().oneshot(
            write("next")
                .header("content-length", 1000)
                .body(Body::from(payload(1000)))
                .unwrap(),
        )
    );
    assert!(poll!(&mut next).is_pending());
    tokio::time::sleep(READ_AHEAD_LEASE + Duration::from_secs(1)).await;
    assert!(poll!(&mut queued).is_pending());
    assert!(poll!(&mut next).is_pending());
    assert_eq!(budget.small_pool.available_permits(), budget.pool_capacity);
    // A third small write is admitted at once.
    let mut third = pin!(
        app.clone().oneshot(
            write("third")
                .header("content-length", 1000)
                .body(Body::from(payload(1000)))
                .unwrap(),
        )
    );
    assert!(poll!(&mut third).is_pending());
    assert!(budget.small_pool.available_permits() < budget.pool_capacity);
    drop(busy);
    assert_eq!(third.await.unwrap().status(), StatusCode::OK);
    assert_eq!(queued.await.unwrap().status(), StatusCode::OK);
    assert_eq!(next.await.unwrap().status(), StatusCode::OK);
}

#[tokio::test]
async fn a_body_bigger_than_the_pool_still_makes_progress_and_queued_bodies_wait_unread() {
    // Four bodies, each bigger than the whole pool, queue behind a held reserve. Only the first
    // is read: the others are not polled until it hands back its read-ahead bytes.
    let (app, budget) = server().await;
    let held = hold(&budget, budget.capacity);
    let polled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut requests = Vec::new();
    for client in 0..4 {
        let seen = polled.clone();
        let size = budget.pool_capacity * UNIT * 2;
        let frames = stream::once(async move {
            seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok::<_, Infallible>(Bytes::from(payload(size)))
        });
        requests.push(Box::pin(
            app.clone().oneshot(
                write(&format!("queued-{client}"))
                    .header("content-length", size)
                    .body(Body::from_stream(frames))
                    .unwrap(),
            ),
        ));
    }
    let mut all = pin!(join_all(requests));
    assert!(poll!(&mut all).is_pending());
    assert_eq!(polled.load(std::sync::atomic::Ordering::SeqCst), 1);
    drop(held);
    for response in timeout(PROGRESS, all).await.unwrap() {
        assert_eq!(response.unwrap().status(), StatusCode::OK);
    }
    assert_eq!(polled.load(std::sync::atomic::Ordering::SeqCst), 4);
}

#[tokio::test]
async fn gzip_and_chunked_uploads_wait_for_their_decoded_charge() {
    let (app, budget) = server().await;
    let raw = payload(BUDGET as usize + 1);
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&raw).unwrap();
    let gzip = encoder.finish().unwrap();
    let request = write("gzip")
        .header("content-encoding", "gzip")
        .header("content-length", gzip.len())
        .body(Body::from(gzip))
        .unwrap();

    let frames = raw
        .chunks(513)
        .map(|chunk| Ok::<_, Infallible>(Bytes::copy_from_slice(chunk)))
        .collect::<Vec<_>>();
    let chunked = write("chunked")
        .body(Body::from_stream(stream::iter(frames)))
        .unwrap();
    for request in [request, chunked] {
        let held = hold(&budget, 1);
        let mut waiting = pin!(app.clone().oneshot(request));
        assert!(poll!(&mut waiting).is_pending());
        assert_eq!(budget.permits.available_permits(), 0);
        drop(held);
        assert_eq!(waiting.await.unwrap().status(), StatusCode::OK);
        assert_eq!(budget.permits.available_permits(), budget.capacity);
    }
}

/// Many bodies whose decoded size is not declared (gzip, chunked) cannot read ahead without a
/// charge: with the write reserve held, the bytes read stay near the pool, not near
/// the sum of the bodies. Before BB1d, bodies grew uncharged once the pool was full.
#[tokio::test]
async fn many_gzip_and_chunked_bodies_read_only_what_the_pool_charges() {
    const BODIES: usize = 40;
    const FRAME: usize = 1024;
    let (app, budget) = server().await;
    let raw = payload(200 << 10);
    let mut encoder = GzEncoder::new(Vec::new(), Compression::none());
    encoder.write_all(&raw).unwrap();
    let gzip = encoder.finish().unwrap();
    for (name, wire) in [("gzip", Some(gzip.clone())), ("chunked", None)] {
        let held = hold(&budget, budget.capacity);
        let polled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut requests = Vec::new();
        for client in 0..BODIES {
            let source = wire.clone().unwrap_or_else(|| raw.clone());
            let seen = polled.clone();
            let frames = stream::iter(
                source
                    .chunks(FRAME)
                    .map(Bytes::copy_from_slice)
                    .collect::<Vec<_>>(),
            )
            .map(move |frame| {
                seen.fetch_add(frame.len(), std::sync::atomic::Ordering::SeqCst);
                Ok::<_, Infallible>(frame)
            });
            let mut request = write(&format!("{name}-{client}"));
            if wire.is_some() {
                request = request
                    .header("content-encoding", "gzip")
                    .header("content-length", source.len());
            }
            requests.push(Box::pin(
                app.clone()
                    .oneshot(request.body(Body::from_stream(frames)).unwrap()),
            ));
        }
        let mut all = pin!(join_all(requests));
        for _ in 0..50 {
            assert!(poll!(&mut all).is_pending());
            tokio::task::yield_now().await;
        }
        // The pool is 16 KiB. A body that outgrows its whole pool continues alone; a lone gzip body
        // reads at most its own wire size, and chunked bodies read a frame beyond their charge each.
        let read = polled.load(std::sync::atomic::Ordering::SeqCst);
        let bound = budget.pool_capacity * UNIT + BODIES * FRAME + raw.len();
        assert!(
            read <= bound,
            "{name}: read {read} bytes, more than the bound {bound}"
        );
        assert!(read < BODIES * raw.len() / 4, "{name}: read {read} bytes");
        drop(held);
        for response in timeout(Duration::from_secs(40), all).await.unwrap() {
            assert_eq!(response.unwrap().status(), StatusCode::OK);
        }
        assert_eq!(budget.large_pool.available_permits(), budget.pool_capacity);
        assert_eq!(budget.small_pool.available_permits(), budget.pool_capacity);
    }
}

/// A chunked body that sends one tiny frame every 3 s holds its charge for one lease and no
/// longer: the pool is whole again after 6 s, and a large write queued behind it proceeds.
#[tokio::test(start_paused = true)]
async fn a_slow_chunked_body_returns_the_pool_within_the_lease() {
    let (app, budget) = server().await;
    let frames = stream::unfold(0, |sent| async move {
        if sent >= 10 {
            return None;
        }
        sleep(Duration::from_secs(3)).await;
        Some((Ok::<_, Infallible>(Bytes::from_static(b" ")), sent + 1))
    });
    let slow = tokio::spawn({
        let app = app.clone();
        async move {
            let _ = app
                .oneshot(write("slow").body(Body::from_stream(frames)).unwrap())
                .await;
        }
    });
    sleep(Duration::from_secs(1)).await;
    assert!(budget.large_pool.available_permits() < budget.pool_capacity);
    let large = tokio::spawn({
        let app = app.clone();
        async move {
            send_write(&app, "large", payload(BUDGET as usize + 1))
                .await
                .status()
        }
    });
    let started = TokioInstant::now();
    assert_eq!(
        timeout(Duration::from_secs(10), large)
            .await
            .unwrap()
            .unwrap(),
        StatusCode::OK
    );
    assert!(started.elapsed() <= READ_AHEAD_LEASE + Duration::from_secs(1));
    assert!(!slow.is_finished());
    assert_eq!(budget.large_pool.available_permits(), budget.pool_capacity);
    slow.abort();
}

/// A body that queues to grow late in its lease keeps its charge until the lease ends, and reads
/// nothing uncharged before then.
#[tokio::test(start_paused = true)]
async fn a_body_waiting_to_grow_keeps_its_charge_until_the_lease_ends() {
    let (app, budget) = server().await;
    let held = budget
        .large_pool
        .clone()
        .try_acquire_many_owned(budget.pool_capacity as u32 - 1)
        .unwrap();
    let third = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = third.clone();
    let frames = stream::unfold(0, move |step| {
        let seen = seen.clone();
        async move {
            match step {
                0 => Some((Ok::<_, Infallible>(Bytes::from_static(b" ")), 1)),
                1 => {
                    sleep(Duration::from_secs(4)).await;
                    Some((Ok(Bytes::from(vec![b' '; 8 * UNIT])), 2))
                }
                2 => {
                    seen.store(true, std::sync::atomic::Ordering::SeqCst);
                    None
                }
                _ => None,
            }
        }
    });
    let body = tokio::spawn({
        let app = app.clone();
        async move {
            let _ = app
                .oneshot(write("late").body(Body::from_stream(frames)).unwrap())
                .await;
        }
    });
    sleep(Duration::from_secs(5)).await;
    assert_eq!(
        budget.large_pool.available_permits(),
        0,
        "the charge is kept"
    );
    assert!(
        !third.load(std::sync::atomic::Ordering::SeqCst),
        "nothing is read uncharged yet"
    );
    sleep(Duration::from_millis(1500)).await;
    assert_eq!(
        budget.large_pool.available_permits(),
        1,
        "the lease released the charge"
    );
    sleep(Duration::from_secs(1)).await;
    assert!(third.load(std::sync::atomic::Ordering::SeqCst));
    drop(held);
    body.abort();
}

/// A small gzip body decodes to a few chunks and stays in the small lane, so it never queues
/// behind big uploads in the large pool.
#[tokio::test(start_paused = true)]
async fn a_small_gzip_body_stays_in_the_small_lane() {
    let (app, budget) = server().await;
    let mut gzip = GzEncoder::new(Vec::new(), Compression::none());
    gzip.write_all(&payload(300)).unwrap();
    gzip.flush().unwrap();
    let prefix = Ok::<_, Infallible>(Bytes::copy_from_slice(gzip.get_ref()));
    let body = Body::from_stream(stream::iter([prefix]).chain(stream::pending()));
    let request = tokio::spawn({
        let app = app.clone();
        async move {
            let _ = app
                .oneshot(
                    write("small-gzip")
                        .header("content-encoding", "gzip")
                        .header("content-length", "600")
                        .body(body)
                        .unwrap(),
                )
                .await;
        }
    });
    sleep(Duration::from_secs(1)).await;
    assert_eq!(
        budget.small_pool.available_permits(),
        budget.pool_capacity - 1
    );
    assert_eq!(budget.large_pool.available_permits(), budget.pool_capacity);
    request.abort();
}

#[tokio::test]
async fn a_disconnected_waiter_leaves_the_queue_intact() {
    let (app, budget) = server().await;
    let held = hold(&budget, 1);
    let (address, stop, serving) = listen(app.clone()).await;
    let raw = payload(BUDGET as usize + 1);
    let mut cancelled = upload(
        address,
        "/v2/namespaces/cancelled",
        &format!("Content-Length: {}\r\n", raw.len()),
    )
    .await;
    cancelled.write_all(&raw).await.unwrap();
    // The head waiter has collected every available permit and still needs one.
    until(|| budget.permits.available_permits() == 0).await;
    let mut next = pin!(send_write(&app, "next", payload(128)));
    assert!(poll!(&mut next).is_pending());
    drop(cancelled);
    // The following write needs less than the remaining capacity and can proceed.
    assert_eq!(
        timeout(PROGRESS, next).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(budget.permits.available_permits(), budget.capacity - 1);
    let cancelled = Request::get("/v2/namespaces/cancelled/metadata")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.clone().oneshot(cancelled).await.unwrap().status(),
        StatusCode::NOT_FOUND
    );
    drop(held);
    stop.send(()).unwrap();
    serving.await.unwrap();
}

#[tokio::test]
async fn a_sixteen_by_fifty_mb_burst_needs_no_retries() {
    // Share the immutable input between requests. Each still receives, waits,
    // parses, and commits independently through the router.
    const WRITE_BYTES: usize = 50_000_000;
    let (app, budget) = server_with_limit(WRITE_BYTES).await;
    let body = Bytes::from(payload(WRITE_BYTES));
    let held = hold(&budget, budget.capacity);
    let mut burst = pin!(join_all((0..16).map(|client| {
        let request = write(&format!("burst-{client}"))
            .header("content-length", WRITE_BYTES)
            .body(Body::from(body.clone()))
            .unwrap();
        app.clone().oneshot(request)
    })));
    assert!(poll!(&mut burst).is_pending());
    drop(held);
    for response in burst.await {
        assert_eq!(response.unwrap().status(), StatusCode::OK);
    }
    assert_eq!(budget.permits.available_permits(), budget.capacity);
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
    budget
        .permits
        .clone()
        .try_acquire_many_owned(units as u32)
        .unwrap()
}

#[tokio::test]
async fn the_legacy_tree_has_its_own_memory_charge() {
    let (app, budget) = server().await;
    let raw = format!(
        r#"{{"upsert_rows":[{{"id":1,"scores":[{}]}}]}}"#,
        "0,".repeat(500) + "0"
    )
    .into_bytes();
    let packed = shape::working_set(&raw, raw.len(), false).div_ceil(UNIT);
    let legacy = shape::working_set(&raw, raw.len(), true).div_ceil(UNIT);
    assert!(legacy > packed);
    let held = hold(&budget, budget.capacity - packed);
    let request = Request::post("/v1/namespaces/legacy")
        .header("content-type", "application/json")
        .header("content-length", raw.len())
        .body(Body::from(raw.clone()))
        .unwrap();
    assert_eq!(send_write(&app, "v2", raw).await.status(), StatusCode::OK);
    let mut waiting = pin!(app.oneshot(request));
    assert!(poll!(&mut waiting).is_pending());
    drop(held);
    assert_eq!(waiting.await.unwrap().status(), StatusCode::OK);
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
        let mut waiting = pin!(send_write(&app, "expanded", raw.into_bytes()));
        assert!(poll!(&mut waiting).is_pending());
        drop(held);
        assert_eq!(waiting.await.status(), StatusCode::OK);
    }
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
        let (app, budget) = server_with_store(storage, BODY_LIMIT).await;
        (app, budget, gate)
    }

    #[tokio::test]
    async fn an_oversized_write_gets_the_next_turn_under_steady_small_load() {
        let (app, budget, gate) = gated_server().await;
        let held = hold(&budget, 1);
        for _ in 0..4 {
            assert_eq!(
                send_write(&app, "small", payload(128)).await.status(),
                StatusCode::OK
            );
        }
        let mut large = pin!(send_write(&app, "held", payload(BUDGET as usize + 1)));
        assert!(poll!(&mut large).is_pending());
        let mut small = pin!(join_all((0..16).map(|_| send_write(
            &app,
            "small",
            payload(128)
        ))));
        assert!(poll!(&mut small).is_pending());
        drop(held);

        // The oversized write reaches the WAL first and holds the whole reserve there.
        tokio::select! {
            response = &mut large => panic!("write finished before the WAL gate: {}", response.status()),
            entered = timeout(PROGRESS, gate.entered.notified()) => entered.unwrap(),
        }
        assert!(poll!(&mut small).is_pending());
        gate.release.notify_one();
        assert_eq!(
            timeout(PROGRESS, large).await.unwrap().status(),
            StatusCode::OK
        );
        for response in timeout(PROGRESS, small).await.unwrap() {
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert_eq!(budget.permits.available_permits(), budget.capacity);
    }

    #[tokio::test]
    async fn disconnect_does_not_release_a_submitted_writes_charge() {
        let (app, budget, gate) = gated_server().await;
        let handler = tokio::spawn({
            let app = app.clone();
            async move { send_write(&app, "held", payload(BUDGET as usize)).await }
        });
        timeout(PROGRESS, gate.entered.notified()).await.unwrap();
        handler.abort();
        assert!(handler.await.unwrap_err().is_cancelled());
        assert_eq!(budget.permits.available_permits(), 0);
        let mut second = pin!(send_write(&app, "second", payload(128)));
        assert!(poll!(&mut second).is_pending());
        gate.release.notify_one();
        assert_eq!(
            timeout(PROGRESS, second).await.unwrap().status(),
            StatusCode::OK
        );
        assert_eq!(budget.permits.available_permits(), budget.capacity);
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
        let mut second = pin!(send_write(&app, "second", payload(128)));
        assert!(poll!(&mut second).is_pending());
        gate.release.notify_one();
        assert_eq!(
            timeout(PROGRESS, second).await.unwrap().status(),
            StatusCode::OK
        );
        assert_eq!(budget.permits.available_permits(), budget.capacity);
    }
}

/// HTTP/2 (h2c with prior knowledge): a large upload that sits on the read-ahead pool pauses
/// its own stream, and a small write on the same connection still completes.
mod http2 {
    use super::*;
    use axum::http::Request as HttpRequest;
    use h2::client::{self, SendRequest};

    /// Send `data` on a stream, waiting for flow-control capacity as needed.
    async fn push(stream: &mut h2::SendStream<Bytes>, mut data: Bytes, end: bool) {
        while !data.is_empty() {
            stream.reserve_capacity(data.len());
            let granted = std::future::poll_fn(|cx| stream.poll_capacity(cx))
                .await
                .expect("stream open")
                .unwrap();
            stream
                .send_data(data.split_to(granted.min(data.len())), false)
                .unwrap();
        }
        if end {
            stream.send_data(Bytes::new(), true).unwrap();
        }
    }

    async fn start(
        send: &mut SendRequest<Bytes>,
        namespace: &str,
        length: usize,
    ) -> (h2::client::ResponseFuture, h2::SendStream<Bytes>) {
        let request = HttpRequest::post(format!("http://localhost/v2/namespaces/{namespace}"))
            .header("content-type", "application/json")
            .header("content-length", length)
            .body(())
            .unwrap();
        send.clone().ready().await.unwrap();
        send.send_request(request, false).unwrap()
    }

    #[tokio::test]
    async fn a_paused_big_upload_does_not_hold_up_a_small_write_on_the_same_connection() {
        let (app, budget) = server().await;
        let (address, stop, serving) = listen(app).await;
        let tcp = TcpStream::connect(address).await.unwrap();
        let (mut send, connection) = client::handshake(tcp).await.unwrap();
        tokio::spawn(connection);
        let big = 4 * budget.pool_capacity * UNIT;

        // Stream A: a big upload that sends part of its body and then stalls, holding the pool.
        let (a_response, mut a_stream) = start(&mut send, "a", big).await;
        let body = Bytes::from(payload(big));
        push(&mut a_stream, body.slice(..4096), false).await;
        until(|| budget.large_pool.available_permits() == 0).await;

        // Stream B: a second big upload, sent in full. It queues for the pool and is not read.
        let (b_response, mut b_stream) = start(&mut send, "b", big).await;
        let b_body = body.clone();
        let b_sender = tokio::spawn(async move { push(&mut b_stream, b_body, true).await });

        // Stream C: a small write on the same connection completes while A holds the pool.
        let (c_response, mut c_stream) = start(&mut send, "c", 128).await;
        push(&mut c_stream, Bytes::from(payload(128)), true).await;
        let c = timeout(PROGRESS, c_response)
            .await
            .expect("a small write on the same connection must not wait for the pool")
            .unwrap();
        assert_eq!(c.status(), StatusCode::OK);

        // B is still waiting for the pool, because A has not finished.
        let mut b_response = pin!(b_response);
        assert!(
            timeout(Duration::from_millis(300), &mut b_response)
                .await
                .is_err()
        );

        // A finishes, gives the pool back, and then B is read and both complete.
        push(&mut a_stream, body.slice(4096..), true).await;
        let a = timeout(PROGRESS, a_response).await.unwrap().unwrap();
        assert_eq!(a.status(), StatusCode::OK);
        let b = timeout(PROGRESS, b_response).await.unwrap().unwrap();
        assert_eq!(b.status(), StatusCode::OK);
        b_sender.await.unwrap();
        let _ = stop.send(());
        serving.await.unwrap();
    }

    /// Several big uploads queue on the pool with their stream windows full. Their unread bytes
    /// cannot spend the whole connection window, so a small write on the same connection still
    /// sends its body and completes promptly, well before the stalled holder's lease ends.
    #[tokio::test]
    async fn stalled_big_uploads_on_one_connection_do_not_delay_a_small_write() {
        let (app, budget) = server_with_limit(16 << 20).await;
        let (address, stop, serving) = listen(app).await;
        let tcp = TcpStream::connect(address).await.unwrap();
        let (mut send, connection) = client::handshake(tcp).await.unwrap();
        tokio::spawn(connection);
        let big = 8 << 20;
        let body = Bytes::from(payload(big));
        let (a_response, mut a_stream) = start(&mut send, "a", big).await;
        push(&mut a_stream, body.slice(..4096), false).await;
        until(|| budget.large_pool.available_permits() == 0).await;
        let mut senders = Vec::new();
        let mut responses = Vec::new();
        for name in ["b", "c", "d", "e", "f"] {
            let (response, mut stream) = start(&mut send, name, big).await;
            let body = body.clone();
            senders.push(tokio::spawn(
                async move { push(&mut stream, body, true).await },
            ));
            responses.push(response);
        }
        sleep(Duration::from_millis(500)).await;
        let started = std::time::Instant::now();
        let (small_response, mut small_stream) = start(&mut send, "small", 128).await;
        push(&mut small_stream, Bytes::from(payload(128)), true).await;
        let small = timeout(Duration::from_secs(1), small_response)
            .await
            .expect("the small write must not wait for stalled uploads")
            .unwrap();
        assert_eq!(small.status(), StatusCode::OK);
        let waited = started.elapsed();
        assert!(waited < Duration::from_secs(1), "waited {waited:?}");
        drop((a_response, a_stream, responses, senders));
        let _ = stop.send(());
        serving.abort();
    }
}
