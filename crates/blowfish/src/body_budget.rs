//! Admit writes as decoded bytes arrive, then account for their parsing and commit working set.
//! A reader never waits for more RAM while holding part of a body. If the receive pool fills, it
//! moves its prefix to an anonymous temporary file. Only completed uploads queue for execution.
//! This breaks the cycle in which every reader can hold bytes that another reader needs to finish.

use crate::{HttpError, body_read_error, body_too_large};
use axum::body::{Body, Bytes, HttpBody};
use bf_types::ApiError;
use http_body_util::BodyExt;
use std::{
    io,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    fs::File,
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt, BufWriter},
    sync::{OwnedSemaphorePermit, Semaphore},
};

/// A permit accounts for a KiB, rounded up once per request.
const UNIT: usize = 1024;
/// The buffered input and write working set peaked at 3.5 to 3.8 times the decoded bytes for
/// vector rows (see "In-flight write bodies" in docs/benchmarks.md).
const MEMORY_PER_BODY_BYTE: usize = 4;
/// Leave one input-sized share for transport, decompression, and allocator overhead.
const BUDGET_PARTS: usize = MEMORY_PER_BODY_BYTE + 1;
/// A small write fits in one default HTTP/2 DATA frame.
const SMALL_BODY_BYTES: usize = 16 * 1024;

struct Pool {
    permits: Arc<Semaphore>,
    capacity: u32,
}

impl Pool {
    fn new(capacity: u32) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(capacity as usize)),
            capacity,
        }
    }

    fn try_grow(&self, charge: &mut Option<OwnedSemaphorePermit>, bytes: usize) -> bool {
        let units = bytes.div_ceil(UNIT);
        if units > self.capacity as usize {
            return false;
        }
        let growth = units - charge.as_ref().map_or(0, OwnedSemaphorePermit::num_permits);
        if growth == 0 {
            return true;
        }
        let Ok(permit) = self.permits.clone().try_acquire_many_owned(growth as u32) else {
            return false;
        };
        match charge {
            Some(held) => held.merge(permit),
            None => *charge = Some(permit),
        }
        true
    }

    async fn acquire(&self, bytes: usize) -> OwnedSemaphorePermit {
        // A request that exceeds the pool uses it exclusively.
        let units = bytes.div_ceil(UNIT).min(self.capacity as usize) as u32;
        if let Ok(permit) = self.permits.clone().try_acquire_many_owned(units) {
            return permit;
        }
        let started = Instant::now();
        let permit = self
            .permits
            .clone()
            .acquire_many_owned(units)
            .await
            .expect("the body budget is never closed");
        metrics::histogram!("blowfish_write_body_wait_seconds").record(started.elapsed());
        permit
    }
}

/// Process-wide admission for namespace writes.
pub(crate) struct BodyBudget {
    receive: Pool,
    small_receive: Pool,
    small: Pool,
    large: Pool,
    spill: Pool,
    spill_dir: PathBuf,
    limit: usize,
}

/// Time spent receiving the body before admission to execution.
#[derive(Clone, Copy)]
pub(crate) struct ReceiveTime(pub Duration);

/// The input and working-set charges remain in scope until the write is answered or abandoned.
pub(crate) struct Admission {
    _input: Option<OwnedSemaphorePermit>,
    _execution: OwnedSemaphorePermit,
}

enum Upload {
    Buffered {
        bytes: Vec<u8>,
        charge: Option<OwnedSemaphorePermit>,
    },
    Spilled {
        file: BufWriter<File>,
        charge: OwnedSemaphorePermit,
    },
}

impl BodyBudget {
    pub(crate) fn new(bytes: u64, limit: usize, spill_dir: PathBuf) -> Self {
        let max_permits = Semaphore::MAX_PERMITS.min(u32::MAX as usize);
        let total = (bytes / UNIT as u64).clamp(BUDGET_PARTS as u64, max_permits as u64) as u32;
        // One part of the measured footprint is the received body. Reserve room for one
        // small write per HTTP reactor in receive and execution, including when disk queues.
        let receive = total / BUDGET_PARTS as u32;
        let reactors = std::thread::available_parallelism().map_or(1, usize::from);
        let small_bytes = reactors.saturating_mul(SMALL_BODY_BYTES);
        let frame_units = SMALL_BODY_BYTES.div_ceil(UNIT);
        let small_receive =
            (small_bytes / UNIT).min((receive as usize).saturating_sub(frame_units)) as u32;
        let small =
            (small_bytes.saturating_mul(MEMORY_PER_BODY_BYTE) / UNIT).min(receive as usize) as u32;
        // A stalled spill can hold at most one maximum-size reservation. Leave room for
        // another such upload, or a memory budget's worth of smaller uploads if that is larger.
        let body_units = limit.div_ceil(UNIT);
        let disk = body_units
            .saturating_add(body_units.max(total as usize))
            .min(max_permits);
        Self {
            receive: Pool::new(receive - small_receive),
            small_receive: Pool::new(small_receive),
            small: Pool::new(small),
            large: Pool::new(total - 2 * receive - small),
            spill: Pool::new(disk as u32),
            spill_dir,
            limit,
        }
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    /// Read the decoded body, then acquire FIFO capacity for its working set.
    pub(crate) async fn receive(
        &self,
        mut body: Body,
    ) -> Result<(Bytes, ReceiveTime, Admission), HttpError> {
        let start = Instant::now();
        let upper = body
            .size_hint()
            .upper()
            .and_then(|bytes| usize::try_from(bytes).ok());
        let spill_bound = upper.unwrap_or(self.limit).min(self.limit);
        let input = if spill_bound <= SMALL_BODY_BYTES && self.small_receive.capacity > 0 {
            &self.small_receive
        } else {
            &self.receive
        };
        let mut upload = Upload::Buffered {
            bytes: Vec::new(),
            charge: None,
        };
        let mut size = 0_usize;
        while let Some(frame) = body.frame().await {
            let Ok(chunk) = frame.map_err(|error| body_read_error(&error))?.into_data() else {
                continue;
            };
            if chunk.is_empty() {
                continue;
            }
            size = size.saturating_add(chunk.len());
            if size > self.limit {
                return Err(body_too_large());
            }
            self.push(&mut upload, chunk, size, input, spill_bound)
                .await?;
        }
        drop(body);
        let received = ReceiveTime(start.elapsed());

        // The receive pool still counts buffered input. A file-backed body uses execution
        // permits for the input too, since its bytes will come back into RAM after admission.
        let factor = if matches!(upload, Upload::Buffered { .. }) {
            MEMORY_PER_BODY_BYTE - 1
        } else {
            MEMORY_PER_BODY_BYTE
        };
        let weight = size.saturating_mul(factor);
        let pool =
            if size <= SMALL_BODY_BYTES && weight.div_ceil(UNIT) <= self.small.capacity as usize {
                &self.small
            } else {
                &self.large
            };
        let execution = pool.acquire(weight).await;
        let (bytes, input) = match upload {
            Upload::Buffered { bytes, charge } => (Bytes::from(bytes), charge),
            Upload::Spilled { mut file, charge } => {
                file.flush().await.map_err(spill_error)?;
                let mut file = file.into_inner();
                file.rewind().await.map_err(spill_error)?;
                let mut bytes = vec![0; size];
                file.read_exact(&mut bytes).await.map_err(spill_error)?;
                drop(file);
                drop(charge);
                (Bytes::from(bytes), None)
            }
        };
        Ok((
            bytes,
            received,
            Admission {
                _input: input,
                _execution: execution,
            },
        ))
    }

    async fn push(
        &self,
        upload: &mut Upload,
        chunk: Bytes,
        size: usize,
        input: &Pool,
        spill_bound: usize,
    ) -> Result<(), HttpError> {
        let (mut file, charge) = match upload {
            Upload::Buffered { bytes, charge } => {
                if input.buffer(bytes, charge, &chunk, size, spill_bound) {
                    return Ok(());
                }
                // Reserve disk space before opening a file so every spooled upload can
                // finish independently. A disk waiter holds only its already charged prefix.
                let disk_charge = self.spill.acquire(spill_bound).await;
                let dir = self.spill_dir.clone();
                let file = tokio::task::spawn_blocking(move || tempfile::tempfile_in(dir))
                    .await
                    .map_err(|error| spill_error(io::Error::other(error)))?
                    .map_err(spill_error)?;
                let mut file = BufWriter::new(File::from_std(file));
                file.write_all(bytes).await.map_err(spill_error)?;
                (file, disk_charge)
            }
            Upload::Spilled { file, .. } => {
                return file.write_all(&chunk).await.map_err(spill_error);
            }
        };
        file.write_all(&chunk).await.map_err(spill_error)?;
        *upload = Upload::Spilled { file, charge };
        Ok(())
    }
}

impl Pool {
    /// Buffer in one allocation regardless of HTTP frame count. Charge reserved capacity as
    /// well as payload bytes. Grow geometrically while there is room, and otherwise fit only
    /// the currently received bytes before falling back to disk.
    fn buffer(
        &self,
        bytes: &mut Vec<u8>,
        charge: &mut Option<OwnedSemaphorePermit>,
        chunk: &Bytes,
        size: usize,
        upper: usize,
    ) -> bool {
        if size > bytes.capacity() {
            let old_capacity = bytes.capacity();
            let needed = size.div_ceil(UNIT) * UNIT;
            let growth_ceiling = upper.div_ceil(UNIT) * UNIT;
            let preferred = needed.max(old_capacity.saturating_mul(2).min(growth_ceiling));
            // A reallocation can hold both allocations until the copy finishes.
            let capacity = if self.try_grow(charge, preferred.saturating_add(old_capacity)) {
                preferred
            } else if preferred != needed
                && self.try_grow(charge, needed.saturating_add(old_capacity))
            {
                needed
            } else {
                return false;
            };
            bytes.reserve_exact(capacity - bytes.len());
            if old_capacity > 0 {
                let prior = charge
                    .as_mut()
                    .expect("a buffered write owns its receive charge")
                    .split(old_capacity.div_ceil(UNIT));
                drop(prior);
            }
        }
        bytes.extend_from_slice(chunk);
        true
    }
}

fn spill_error(error: io::Error) -> HttpError {
    tracing::warn!(%error, "write body staging failed");
    HttpError(ApiError::new(503, "write body staging is unavailable"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ServerOptions, app, app_state};
    use axum::http::{Request, StatusCode};
    use bf_auth::KeyStore;
    use bf_engine::{Engine, EngineConfig};
    use flate2::{Compression, write::GzEncoder};
    use std::{
        future::{Future, poll_fn},
        net::SocketAddr,
        task::Poll,
    };
    use tokio::{
        net::{TcpListener, TcpStream},
        sync::oneshot,
        time::{sleep, timeout},
    };
    use tower::ServiceExt;

    const PROGRESS: Duration = Duration::from_secs(5);
    const BODY_LIMIT: usize = 512 << 10;
    const BUDGET: u64 = 1 << 20;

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
        // Keep the ordinary receive pool at 256 KiB regardless of the machine's small reserve.
        let reactors = std::thread::available_parallelism().map_or(1, usize::from);
        let max_unindexed_bytes =
            ((reactors * SMALL_BODY_BYTES + (256 << 10)) * BUDGET_PARTS) as u64;
        let engine = Engine::with_config(
            store,
            EngineConfig {
                max_unindexed_bytes,
                ..Default::default()
            },
        );
        let state = app_state(engine, keys, ServerOptions::default(), BODY_LIMIT);
        let budget = state.write_bodies.clone();
        (app(state), budget)
    }

    fn request(namespace: &str) -> axum::http::request::Builder {
        Request::builder()
            .method("POST")
            .uri(format!("/v2/namespaces/{namespace}"))
            .header("content-type", "application/json")
    }

    fn payload(size: usize) -> Vec<u8> {
        let mut bytes = br#"{"upsert_rows":[{"id":1,"title":"sample"}]}"#.to_vec();
        bytes.resize(size, b' ');
        bytes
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

    async fn connect(
        app: axum::Router,
    ) -> (SocketAddr, oneshot::Sender<()>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel();
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = stopped.await;
                })
                .await
                .unwrap();
        });
        (address, stop, server)
    }

    async fn stalled_upload(address: SocketAddr, prefix: usize) -> TcpStream {
        let mut socket = TcpStream::connect(address).await.unwrap();
        let header = format!(
            "POST /v2/namespaces/stalled HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {BODY_LIMIT}\r\n\r\n"
        );
        socket.write_all(header.as_bytes()).await.unwrap();
        socket.write_all(&vec![b' '; prefix]).await.unwrap();
        socket
    }

    #[tokio::test]
    async fn another_large_write_finishes_while_an_upload_is_stalled() {
        let (app, budget) = server().await;
        let project = Request::builder()
            .method("POST")
            .uri("/_blowfish/v1/projects")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"id":"other-project","name":"Other project"}"#,
            ))
            .unwrap();
        let created = app.clone().oneshot(project).await.unwrap();
        assert_eq!(created.status(), StatusCode::CREATED);
        let (address, stop, serving) = connect(app).await;
        let stalled = stalled_upload(address, UNIT).await;
        until(|| {
            budget.receive.permits.available_permits() == budget.receive.capacity as usize - 1
        })
        .await;
        assert_eq!(
            budget.large.permits.available_permits(),
            budget.large.capacity as usize
        );
        // Larger than the small-write lane. The stalled peer has declared the maximum body size
        // and stays connected until this independent client's durable write completes.
        let response = timeout(
            PROGRESS,
            reqwest::Client::builder()
                .no_proxy()
                .build()
                .unwrap()
                .post(format!("http://{address}/v2/namespaces/other"))
                .header("content-type", "application/json")
                .header("x-blowfish-project", "other-project")
                .body(payload(128 << 10))
                .send(),
        )
        .await
        .expect("the other uploader must make progress")
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop(stalled);
        stop.send(()).unwrap();
        timeout(PROGRESS, serving).await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn disconnect_during_body_read_returns_receive_and_spill_capacity() {
        let (app, budget) = server().await;
        let (address, stop, serving) = connect(app).await;
        for spilled in [false, true] {
            let capacity = budget.receive.capacity as usize;
            let prefix = if spilled { capacity + 8 } else { 8 };
            let stalled = if spilled {
                stalled_upload(address, prefix * UNIT).await
            } else {
                let mut socket = TcpStream::connect(address).await.unwrap();
                let header = format!(
                    "POST /v1/namespaces/stalled HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
                    prefix * UNIT
                );
                socket.write_all(header.as_bytes()).await.unwrap();
                socket.write_all(&vec![b' '; prefix * UNIT]).await.unwrap();
                socket.write_all(b"\r\n").await.unwrap();
                socket
            };
            if spilled {
                until(|| {
                    budget.spill.permits.available_permits()
                        == budget.spill.capacity as usize - BODY_LIMIT / UNIT
                        && budget.receive.permits.available_permits() == capacity
                })
                .await;
            } else {
                until(|| {
                    let charged = capacity - budget.receive.permits.available_permits();
                    (prefix..2 * prefix).contains(&charged)
                })
                .await;
            }
            drop(stalled);
            until(|| {
                budget.receive.permits.available_permits() == capacity
                    && budget.spill.permits.available_permits() == budget.spill.capacity as usize
            })
            .await;
        }
        stop.send(()).unwrap();
        timeout(PROGRESS, serving).await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn oversized_declared_body_is_rejected_while_execution_is_full() {
        let (app, budget) = server().await;
        let _full = budget.large.acquire(usize::MAX).await;
        let response = timeout(
            PROGRESS,
            app.oneshot(
                request("oversized")
                    .header("content-length", BODY_LIMIT + 1)
                    .body(Body::from(payload(128 << 10)))
                    .unwrap(),
            ),
        )
        .await
        .expect("413 must bypass write admission")
        .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            budget.receive.permits.available_permits(),
            budget.receive.capacity as usize
        );
    }

    #[tokio::test]
    async fn gzip_is_charged_for_decoded_bytes_and_waits_in_the_large_lane() {
        let (app, budget) = server().await;
        let full = budget.large.acquire(usize::MAX).await;
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        let raw = payload(128 << 10);
        std::io::Write::write_all(&mut encoder, &raw).unwrap();
        let gzip = encoder.finish().unwrap();
        assert!(raw.len() / gzip.len() > 100);
        let mut response = Box::pin(
            app.oneshot(
                request("gzip")
                    .header("content-encoding", "gzip")
                    .header("content-length", gzip.len())
                    .body(Body::from(gzip))
                    .unwrap(),
            ),
        );
        // Poll until admission queues on the full lane, with the actual decoded body charged.
        tokio::select! {
            done = &mut response => panic!("the compressed write bypassed the full lane: {done:?}"),
            () = until(|| budget.receive.permits.available_permits()
                == budget.receive.capacity as usize - raw.len().div_ceil(UNIT)) => {}
        }
        assert_eq!(
            budget.small.permits.available_permits(),
            budget.small.capacity as usize
        );
        drop(full);
        let response = timeout(PROGRESS, response).await.unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            budget.receive.permits.available_permits(),
            budget.receive.capacity as usize
        );
    }

    #[tokio::test]
    async fn dropping_the_first_waiter_returns_its_partial_grant_to_the_next() {
        let lane = Pool::new(4);
        let held = lane.acquire(3 * UNIT).await;
        let mut first = Box::pin(lane.acquire(4 * UNIT));
        assert!(
            poll_fn(|cx| Poll::Ready(first.as_mut().poll(cx)))
                .await
                .is_pending()
        );
        assert_eq!(
            lane.permits.available_permits(),
            0,
            "one permit is reserved by the waiter"
        );

        let mut next = Box::pin(lane.acquire(UNIT));
        assert!(
            poll_fn(|cx| Poll::Ready(next.as_mut().poll(cx)))
                .await
                .is_pending()
        );
        drop(first);
        let granted = timeout(PROGRESS, next).await.unwrap();
        assert_eq!(granted.num_permits(), 1);
        drop(granted);
        drop(held);
        assert_eq!(lane.permits.available_permits(), 4);
    }

    #[test]
    fn tiny_frames_use_only_the_charged_buffer_capacity() {
        let budget = BodyBudget::new(BUDGET, BODY_LIMIT, std::env::temp_dir());
        let mut buffered = Vec::new();
        let mut charge = None;
        let frame = Bytes::from_static(b" ");
        let size = 8 * UNIT;
        for received in 1..=size {
            assert!(
                budget
                    .receive
                    .buffer(&mut buffered, &mut charge, &frame, received, size)
            );
        }
        assert_eq!(buffered.len(), size);
        assert_eq!(buffered.capacity(), charge.unwrap().num_permits() * UNIT);
        assert_eq!(buffered.capacity(), size);
    }

    #[test]
    fn a_buffer_grows_only_with_room_for_both_allocations() {
        let pool = Pool::new(3);
        let mut bytes = Vec::new();
        let mut charge = None;
        let first = Bytes::from(vec![b' '; 2 * UNIT]);
        assert!(pool.buffer(&mut bytes, &mut charge, &first, 2 * UNIT, 3 * UNIT));
        let last = Bytes::from_static(b" ");
        assert!(!pool.buffer(&mut bytes, &mut charge, &last, 2 * UNIT + 1, 3 * UNIT));
        assert_eq!(bytes.len(), 2 * UNIT);
        assert_eq!(charge.unwrap().num_permits(), 2);
    }

    #[tokio::test]
    async fn a_full_receive_pool_spills_and_completed_writes_still_make_progress() {
        let (app, budget) = server().await;
        let held = budget.receive.acquire(usize::MAX).await;
        let requests = (0..4)
            .map(|n| {
                tokio::spawn(
                    app.clone().oneshot(
                        request(&format!("spilled-{n}"))
                            .body(Body::from(payload(128 << 10)))
                            .unwrap(),
                    ),
                )
            })
            .collect::<Vec<_>>();
        for upload in requests {
            let response = timeout(PROGRESS, upload).await.unwrap().unwrap().unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert_eq!(
            budget.spill.permits.available_permits(),
            budget.spill.capacity as usize
        );
        drop(held);
    }

    #[tokio::test]
    async fn a_small_write_bypasses_the_queue_in_the_large_lane() {
        let (app, budget) = server().await;
        let held = budget.large.acquire(usize::MAX).await;
        let _receiving = budget.receive.acquire(usize::MAX).await;
        let _spooling = budget.spill.acquire(usize::MAX).await;
        let mut queued = Box::pin(budget.large.acquire(128 << 10));
        assert!(
            poll_fn(|cx| Poll::Ready(queued.as_mut().poll(cx)))
                .await
                .is_pending()
        );
        let response = timeout(
            PROGRESS,
            app.oneshot(request("small").body(Body::from(payload(UNIT))).unwrap()),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop(held);
        drop(timeout(PROGRESS, queued).await.unwrap());
    }
}
