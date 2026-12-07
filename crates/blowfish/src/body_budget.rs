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
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tower_http::timeout::TimeoutBody;

/// A permit accounts for a KiB, rounded up once per request.
const UNIT: usize = 1024;
/// Bound silence between wire frames, including while decoding gzip uploads.
const BODY_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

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
    permits: Arc<Semaphore>,
    capacity: usize,
    limit: usize,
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
        Self {
            permits: Arc::new(Semaphore::new(capacity)),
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

    /// Read up to the decoded request limit, then queue for the parse and commit reserve.
    pub(crate) async fn receive(
        &self,
        body: Body,
        exact: Option<usize>,
        legacy: bool,
    ) -> Result<(Bytes, ReceiveTime, Reservation), HttpError> {
        let start = Instant::now();
        let (bytes, capacity) = self.collect(body, exact).await?;
        let received = ReceiveTime(start.elapsed());
        let reservation = self
            .reserve(shape::working_set(&bytes, capacity, legacy))
            .await;
        Ok((bytes, received, reservation))
    }

    async fn collect(
        &self,
        mut body: Body,
        exact: Option<usize>,
    ) -> Result<(Bytes, usize), HttpError> {
        let declared = exact.unwrap_or_default();
        self.check_size(declared)?;
        let mut chunk = match next_data(&mut body).await? {
            Some(data) if exact == Some(data.len()) => {
                if next_data(&mut body).await?.is_some() {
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
            chunk = next_data(&mut body).await?;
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
