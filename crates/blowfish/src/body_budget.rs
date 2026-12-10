//! Process-wide FIFO admission for fully received namespace writes.

mod shape;

use crate::{HttpError, body_read_error, body_too_large};
use axum::{
    body::{Body, Bytes},
    extract::Request,
    middleware::Next,
    response::Response,
};
use bf_types::ApiError;
use http_body_util::BodyExt;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    time::timeout_at,
};
use tower_http::timeout::TimeoutBody;

/// A permit accounts for a KiB, rounded up once per request.
const UNIT: usize = 1024;
/// Bound silence between wire frames, including while decoding gzip uploads.
const BODY_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// A sender may hold read-ahead bytes for this long, a tenth of the idle timeout. After that it
/// gives all of them back and reads on without a charge (a sender that slow adds memory at its
/// own slow rate), so a slow upload cannot keep a fast one waiting for the idle timeout.
const READ_AHEAD_LEASE: Duration = Duration::from_secs(6);
/// The read-ahead pool is an eighth of the write reserve. A pool bigger than a few bodies keeps the
/// reader far enough ahead of parse and commit, and anything more is memory that waits in RSS.
const POOL_SHARE: u64 = 8;
/// Bodies of at most 1/32 of the pool have a pool of their own, so a stalled big upload cannot
/// hold up small writes. The same 1/32 is the first charge of a body with no declared length.
const SMALL_SHARE: usize = 32;

/// The Content-Length on the wire, recorded before decompression removes it.
#[derive(Clone, Copy)]
pub(crate) struct WireLength(pub usize);

/// Measure idle time between wire frames, before gzip can consume input without emitting data,
/// and note the wire Content-Length for the charge of a body that is decoded later.
pub(crate) async fn limit_idle(mut req: Request, next: Next) -> Response {
    let req = if crate::is_write_body(&req) {
        if let Some(length) = req
            .headers()
            .get(axum::http::header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok()?.parse().ok())
        {
            req.extensions_mut().insert(WireLength(length));
        }
        req.map(|body| Body::new(TimeoutBody::new(BODY_IDLE_TIMEOUT, body)))
    } else {
        req
    };
    next.run(req).await
}

/// The write reserve is shared by all projects and held through parse and commit.
pub(crate) struct BodyBudget {
    permits: Arc<Semaphore>,
    capacity: usize,
    limit: usize,
    /// Bytes the server reads ahead of the reserve, for large bodies and for small ones.
    large_pool: Arc<Semaphore>,
    small_pool: Arc<Semaphore>,
    pool_capacity: usize,
    small_limit: usize,
}

/// The read-ahead bytes one body holds from the moment the server starts polling it until it
/// holds its reserve. A body never waits for read-ahead bytes while it holds some (it takes its
/// whole charge before the first poll, and the charge only shrinks), so the pool cannot deadlock.
struct ReadAhead {
    permit: Option<OwnedSemaphorePermit>,
    pool: Arc<Semaphore>,
    /// The sender keeps its unread charge until this moment.
    lease_ends: tokio::time::Instant,
    /// A body with no declared length grows its charge as bytes arrive, when the pool has room.
    grows: bool,
}

impl ReadAhead {
    fn held(&self) -> usize {
        self.permit.as_ref().map_or(0, |p| p.num_permits())
    }

    /// Charge the bytes read so far. A body with no declared decoded length starts with a small
    /// charge, so its growth is charged here: from the pool if it has room, otherwise the body
    /// stops reading (the sender is held back) and queues for a fresh charge of the whole size,
    /// in the large pool. It gives up its old charge first, so two growing bodies cannot wait on
    /// each other. A body bigger than the pool takes the whole pool and no more.
    async fn grow_to(&mut self, read: usize, large: &Arc<Semaphore>, capacity: usize) {
        let need = read.div_ceil(UNIT).min(capacity);
        let held = self.held();
        if !self.grows || self.permit.is_none() || need <= held {
            return;
        }
        // Growth belongs to the large lane: a small-lane body that outgrows its lane moves over.
        if Arc::ptr_eq(&self.pool, large)
            && let Ok(more) = self
                .pool
                .clone()
                .try_acquire_many_owned((need - held) as u32)
        {
            if let Some(permit) = self.permit.as_mut() {
                permit.merge(more);
            }
            return;
        }
        self.permit = None;
        self.pool = large.clone();
        // Waiting is bounded by the lease of the bodies ahead; this body's own lease ends the wait.
        match timeout_at(
            self.lease_ends,
            large.clone().acquire_many_owned(need as u32),
        )
        .await
        {
            Ok(permit) => self.permit = Some(permit.expect("the read-ahead pool is never closed")),
            Err(_) => self.grows = false,
        }
    }

    /// The lease has run out. A body of declared length gives back everything. A decoded body
    /// keeps the charge for what it has read, which is memory it really holds, because its
    /// decoded size can far exceed the wire rate that makes it slow.
    fn expire(&mut self, read: usize) {
        if self.grows
            && let Some(permit) = self.permit.as_mut()
        {
            let keep = read.div_ceil(UNIT).min(permit.num_permits());
            if let Some(extra) = permit.split(permit.num_permits() - keep) {
                drop(extra);
            }
            self.lease_ends = tokio::time::Instant::now() + READ_AHEAD_LEASE;
            return;
        }
        self.permit = None;
        self.grows = false;
    }
}

/// Time spent receiving a write body.
#[derive(Clone, Copy)]
pub(crate) struct ReceiveTime(pub Duration);

/// Held by the request up to submission and by the commit worker until the write finishes.
#[derive(Clone)]
pub(crate) struct Reservation(pub Arc<OwnedSemaphorePermit>);

impl BodyBudget {
    pub(crate) fn new(bytes: u64, limit: usize) -> Self {
        let max_permits = Semaphore::MAX_PERMITS.min(u32::MAX as usize);
        let capacity = (bytes / UNIT as u64).clamp(1, max_permits as u64) as usize;
        let pool_capacity = (capacity / POOL_SHARE as usize).max(1);
        Self {
            permits: Arc::new(Semaphore::new(capacity)),
            capacity,
            limit,
            large_pool: Arc::new(Semaphore::new(pool_capacity)),
            small_pool: Arc::new(Semaphore::new(pool_capacity)),
            pool_capacity,
            small_limit: (pool_capacity * UNIT / SMALL_SHARE).max(UNIT),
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

    /// Take the read-ahead bytes a body needs before the server polls it. Waiting here leaves the
    /// bytes at the sender: no frame is polled, so TCP (or the HTTP/2 stream window) pushes back.
    /// A body bigger than its pool takes the whole pool, so it still makes progress.
    ///
    /// A body that is decoded has no declared decoded length, but its wire length (when it has
    /// one) is the least it can decode to, so the wire length picks the lane and the first charge.
    async fn admit_read(&self, exact: Option<usize>, wire: Option<usize>) -> ReadAhead {
        let (pool, units, grows) = match exact.or(wire) {
            Some(size) if size <= self.small_limit => {
                (&self.small_pool, size.div_ceil(UNIT).max(1), false)
            }
            Some(size) => (
                &self.large_pool,
                size.div_ceil(UNIT).clamp(1, self.pool_capacity),
                false,
            ),
            None => (
                &self.large_pool,
                (self.small_limit / UNIT).clamp(1, self.pool_capacity),
                true,
            ),
        };
        let grows = grows || (exact.is_none() && wire.is_some());
        let permit = pool
            .clone()
            .acquire_many_owned(units as u32)
            .await
            .expect("the read-ahead pool is never closed");
        ReadAhead {
            permit: Some(permit),
            pool: pool.clone(),
            lease_ends: tokio::time::Instant::now() + READ_AHEAD_LEASE,
            grows,
        }
    }

    /// Read up to the decoded request limit, then queue for the parse and commit reserve.
    pub(crate) async fn receive(
        &self,
        body: Body,
        exact: Option<usize>,
        wire: Option<usize>,
        legacy: bool,
    ) -> Result<(Bytes, ReceiveTime, Reservation), HttpError> {
        let start = Instant::now();
        let mut ahead = self.admit_read(exact, wire).await;
        let (bytes, capacity) = self.collect(body, exact, &mut ahead).await?;
        let received = ReceiveTime(start.elapsed());
        let reservation = self
            .reserve(shape::working_set(&bytes, capacity, legacy))
            .await;
        drop(ahead);
        Ok((bytes, received, reservation))
    }

    async fn collect(
        &self,
        mut body: Body,
        exact: Option<usize>,
        ahead: &mut ReadAhead,
    ) -> Result<(Bytes, usize), HttpError> {
        let declared = exact.unwrap_or_default();
        self.check_size(declared)?;
        let mut chunk = match next_leased(&mut body, ahead, 0).await? {
            Some(data) if exact == Some(data.len()) => {
                if next_leased(&mut body, ahead, data.len()).await?.is_some() {
                    return Err(length_mismatch());
                }
                let size = data.len();
                return Ok((data, size));
            }
            chunk => chunk,
        };

        let mut bytes = Vec::with_capacity(declared);
        while let Some(data) = chunk {
            let size = bytes.len().saturating_add(data.len());
            self.check_size(size)?;
            ahead
                .grow_to(size, &self.large_pool, self.pool_capacity)
                .await;
            if let Some(declared) = exact {
                if size > declared {
                    return Err(length_mismatch());
                }
            } else if size > bytes.capacity() {
                let capacity = size.max(bytes.capacity().saturating_mul(2).min(self.limit));
                bytes.reserve_exact(capacity - bytes.len());
            }
            bytes.extend_from_slice(&data);
            drop(data);
            chunk = next_leased(&mut body, ahead, bytes.len()).await?;
        }
        if exact.is_some_and(|declared| declared != bytes.len()) {
            return Err(length_mismatch());
        }
        let capacity = bytes.capacity();
        Ok((Bytes::from(bytes), capacity))
    }

    async fn reserve(&self, bytes: usize) -> Reservation {
        // Tokio queues acquire_many in FIFO order. A write bigger than the reserve
        // takes it whole, and later small writes cannot get ahead of it.
        let units = bytes.div_ceil(UNIT).clamp(1, self.capacity);
        let permit = self
            .permits
            .clone()
            .acquire_many_owned(units as u32)
            .await
            .expect("the write reserve is never closed");
        Reservation(Arc::new(permit))
    }
}

/// Poll the next chunk, giving up the sender's charge when its lease runs out.
async fn next_leased(
    body: &mut Body,
    ahead: &mut ReadAhead,
    read: usize,
) -> Result<Option<Bytes>, HttpError> {
    if ahead.permit.is_none() {
        return next_data(body).await;
    }
    match timeout_at(ahead.lease_ends, next_data(body)).await {
        Ok(data) => data,
        Err(_) => {
            ahead.expire(read);
            next_data(body).await
        }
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

fn length_mismatch() -> HttpError {
    HttpError(ApiError::new(
        422,
        "request body does not match Content-Length",
    ))
}

#[cfg(test)]
mod tests;
