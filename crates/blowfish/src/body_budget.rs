//! Nonblocking, process-wide admission for decoded namespace writes.

use crate::{HttpError, body_read_error, body_too_large};
use axum::{
    body::{Body, Bytes},
    extract::Request,
    middleware::Next,
    response::Response,
};
use bf_types::ApiError;
use http_body_util::BodyExt;
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, SemaphorePermit};
use tower_http::timeout::TimeoutBody;

/// A permit accounts for a KiB, rounded up once per request.
const UNIT: usize = 1024;
/// In release allocation measurements, input plus the compact parser peaked at 1.84 times
/// decoded bytes for vector rows, 2.48 for mixed attributes, and 3.19 for compact numeric
/// attributes. Round the worst shape up to 4, about 26% headroom. See SF7d in docs/benchmarks.md.
const MEMORY_PER_BODY_BYTE: usize = 4;
/// Bound silence between upload frames. Hyper's 30-second header timeout ends before the
/// body, and axum supplies no body idle timeout. Use the Python SDK's 60-second
/// default write timeout for this phase.
const BODY_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
/// Match the SDK's initial backoff scale. A quarter second kept the reserve busy in the
/// 16-writer release benchmark (SF7c in docs/benchmarks.md).
const BODY_RETRY_AFTER_MS: u64 = 250;

/// Measure idle time between wire frames, before gzip can consume input without emitting data.
pub(crate) async fn limit_idle(req: Request, next: Next) -> Response {
    let req = if crate::is_write_body(&req) {
        req.map(|body| Body::new(TimeoutBody::new(BODY_IDLE_TIMEOUT, body)))
    } else {
        req
    };
    next.run(req).await
}

/// The write reserve is shared by all projects and held through parse and commit.
pub(crate) struct BodyBudget {
    permits: Semaphore,
    capacity: usize,
    limit: usize,
}

/// Time spent receiving a write body.
#[derive(Clone, Copy)]
pub(crate) struct ReceiveTime(pub Duration);

impl BodyBudget {
    pub(crate) fn new(bytes: u64, limit: usize) -> Self {
        let max_permits = Semaphore::MAX_PERMITS.min(u32::MAX as usize);
        let capacity = (bytes / UNIT as u64).clamp(1, max_permits as u64) as usize;
        Self {
            permits: Semaphore::new(capacity),
            capacity,
            limit,
        }
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    fn check_size(&self, size: usize) -> Result<(), HttpError> {
        if size > self.limit {
            return Err(body_too_large());
        }
        Ok(())
    }

    // A request larger than an empty reserve takes every permit. Keep at least one permit
    // even before an unknown-length body arrives so an exclusive writer excludes it too.
    fn units(&self, bytes: usize) -> usize {
        bytes.div_ceil(UNIT).clamp(1, self.capacity)
    }

    fn try_reserve(&self, units: usize) -> Option<SemaphorePermit<'_>> {
        if units > self.capacity {
            return None;
        }
        self.permits.try_acquire_many(units as u32).ok()
    }

    /// Read decoded bytes without waiting for space. The caller holds the returned charge
    /// until the write is answered or abandoned.
    pub(crate) async fn receive(
        &self,
        mut body: Body,
        exact: Option<usize>,
    ) -> Result<(Bytes, ReceiveTime, SemaphorePermit<'_>), HttpError> {
        let start = Instant::now();
        let declared = exact.unwrap_or_default();
        self.check_size(declared)?;
        let mut charge = self
            .try_reserve(self.units(declared.saturating_mul(MEMORY_PER_BODY_BYTE)))
            .ok_or_else(exhausted)?;
        let mut chunk = match next_data(&mut body).await? {
            Some(data) if exact == Some(data.len()) => {
                if next_data(&mut body).await?.is_some() {
                    return Err(length_mismatch());
                }
                return Ok((data, ReceiveTime(start.elapsed()), charge));
            }
            chunk => chunk,
        };

        let mut bytes = Vec::with_capacity(declared);
        while let Some(data) = chunk {
            let size = bytes.len().saturating_add(data.len());
            if let Some(declared) = exact {
                if size > declared {
                    return Err(length_mismatch());
                }
            } else {
                self.check_size(size)?;
                self.grow(&mut bytes, &mut charge, size)?;
            }
            bytes.extend_from_slice(&data);
            drop(data);
            chunk = next_data(&mut body).await?;
        }
        if exact.is_some_and(|declared| declared != bytes.len()) {
            return Err(length_mismatch());
        }
        Ok((Bytes::from(bytes), ReceiveTime(start.elapsed()), charge))
    }

    fn grow<'a>(
        &'a self,
        bytes: &mut Vec<u8>,
        charge: &mut SemaphorePermit<'a>,
        size: usize,
    ) -> Result<(), HttpError> {
        let current = bytes.capacity();
        let needed = size.max(current);
        // A speculative buffer allocation must not enter exclusive admission when the
        // bytes received so far still fit in the shared reserve.
        let working_set = size.saturating_mul(MEMORY_PER_BODY_BYTE - 1);
        let preferred = if size > current {
            let headroom = self
                .capacity
                .saturating_mul(UNIT)
                .saturating_sub(working_set);
            let max_capacity = if needed > headroom {
                self.limit
            } else {
                headroom.min(self.limit)
            };
            needed.max(current.saturating_mul(2).min(max_capacity))
        } else {
            current
        };
        // During a growth copy, the old capacity is smaller than the new decoded size.
        // The working-set share covers that transient allocation before parsing starts.
        let capacity = if self.try_grow(charge, preferred.saturating_add(working_set)) {
            preferred
        } else if preferred != needed && self.try_grow(charge, needed.saturating_add(working_set)) {
            needed
        } else {
            return Err(exhausted());
        };
        if capacity > current {
            bytes.reserve_exact(capacity - bytes.len());
        }
        Ok(())
    }

    fn try_grow<'a>(&'a self, charge: &mut SemaphorePermit<'a>, bytes: usize) -> bool {
        let growth = self.units(bytes).saturating_sub(charge.num_permits());
        if growth > 0 {
            let Some(permit) = self.try_reserve(growth) else {
                return false;
            };
            charge.merge(permit);
        }
        true
    }
}

async fn next_data(body: &mut Body) -> Result<Option<Bytes>, HttpError> {
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame.map_err(|error| body_read_error(&error))?.into_data()
            && !data.is_empty()
        {
            return Ok(Some(data));
        }
    }
    Ok(None)
}

fn exhausted() -> HttpError {
    HttpError(
        ApiError::new(429, "in-flight writes exceed write memory reserve")
            .with_retry_after_ms(BODY_RETRY_AFTER_MS),
    )
}

fn length_mismatch() -> HttpError {
    HttpError(ApiError::new(
        422,
        "request body does not match Content-Length",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ServerOptions, app, app_state};
    use axum::http::{Request, StatusCode};
    use bf_auth::KeyStore;
    use bf_engine::{Engine, EngineConfig};
    use flate2::{Compression, write::GzEncoder};
    use serde_json::{Value, json};
    use std::{io::Write, net::SocketAddr, sync::Arc};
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
        let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let keys = KeyStore::from_storage(store.clone(), None, Duration::from_secs(5))
            .await
            .unwrap();
        let engine = Engine::with_config(
            store,
            EngineConfig {
                max_unindexed_bytes: BUDGET,
                ..Default::default()
            },
        );
        let state = app_state(engine, keys, ServerOptions::default(), BODY_LIMIT);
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
        Request::post(format!("/v2/namespaces/{namespace}"))
            .header("content-type", "application/json")
    }

    #[tokio::test]
    async fn idle_gzip_upload_releases_its_charge_and_closes_the_connection() {
        let (app, budget) = server().await;
        let (address, stop, serving) = listen(app).await;
        let mut socket = upload(
            address,
            "/v2/namespaces/idle",
            "Content-Encoding: gzip\r\nContent-Length: 4096\r\n",
        )
        .await;
        let mut gzip = GzEncoder::new(Vec::new(), Compression::fast());
        gzip.write_all(&payload(4096)).unwrap();
        gzip.flush().unwrap();
        // Send a valid prefix without the gzip footer or the rest of the declared wire body.
        let sent = Instant::now();
        socket.write_all(gzip.get_ref()).await.unwrap();
        until(|| budget.permits.available_permits() < budget.capacity).await;

        let mut response = String::new();
        timeout(
            BODY_IDLE_TIMEOUT + PROGRESS,
            socket.read_to_string(&mut response),
        )
        .await
        .expect("the stalled connection must close")
        .unwrap();
        assert!(sent.elapsed() >= BODY_IDLE_TIMEOUT);
        assert!(response.starts_with("HTTP/1.1 408 "), "{response}");
        assert!(response.contains("connection: close\r\n"), "{response}");
        assert_eq!(budget.permits.available_permits(), budget.capacity);
        stop.send(()).unwrap();
        serving.await.unwrap();
    }

    #[tokio::test]
    async fn full_reserve_rejects_another_project_before_reading_its_body() {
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
        let fully_charged = BUDGET as usize / MEMORY_PER_BODY_BYTE;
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
            "X-Blowfish-Project: other-project\r\nContent-Length: 128\r\nConnection: close\r\n",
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
        assert!(headers.contains("\r\nretry-after-ms: 250\r\n"), "{headers}");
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
            let held = limited.then(|| budget.try_reserve(3 * budget.capacity / 4).unwrap());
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
    async fn the_request_limit_applies_to_wire_and_decoded_bodies() {
        let (app, budget) = server().await;
        let _full = budget.try_reserve(budget.capacity).unwrap();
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
}
