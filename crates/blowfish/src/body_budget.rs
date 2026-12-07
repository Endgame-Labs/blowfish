//! Nonblocking, process-wide admission for decoded namespace writes.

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
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    time::Instant as TokioInstant,
};
use tower_http::timeout::TimeoutBody;

/// A permit accounts for a KiB, rounded up once per request.
const UNIT: usize = 1024;
/// The input buffer and one input-sized share for copying it during growth.
const RECEIVE_PER_BYTE: usize = 2;
/// Bound silence between wire frames, including while decoding or discarding gzip uploads.
const BODY_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
/// Four whole-second retry hints. Only a strictly larger refusal starts a new turn.
const CLAIM_TTL: Duration = Duration::from_secs(4);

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
    claim: Mutex<Option<Claim>>,
    retry_sequence: AtomicU64,
}

#[derive(Clone, Copy)]
struct Claim {
    units: usize,
    expires: TokioInstant,
}

#[derive(PartialEq, Eq)]
enum Admission {
    Receive,
    Write,
}

/// Information needed to receive a decoded write body.
pub(crate) struct Upload {
    pub exact: Option<usize>,
    pub expect_continue: bool,
    pub legacy: bool,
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
            claim: Mutex::new(None),
            retry_sequence: AtomicU64::new(0),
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

    fn reserve(&self, units: usize, held: usize, stage: Admission) -> Option<OwnedSemaphorePermit> {
        let mut next = self.claim.lock().expect("large write claim");
        let now = TokioInstant::now();
        if next.is_some_and(|claim| claim.expires <= now) {
            *next = None;
        }
        // Include the request's existing permits when deciding whether its full
        // charge fits. Other requests cannot acquire permits during this check.
        let free = self.permits.available_permits() + held;
        if units > free {
            if stage == Admission::Write {
                remember_claim(&mut next, units, now);
            }
            return None;
        }
        if let Some(claim) = *next {
            if units < claim.units && free - units < claim.units {
                // Before the body is available, its final charge is unknown. Once
                // the claimed space has drained, let an upload reach sizing with
                // its normal receive charge. Enforce the claim before parsing.
                if stage == Admission::Write || free < claim.units {
                    return None;
                }
            } else if stage == Admission::Write && units >= claim.units {
                *next = None;
            }
        }
        self.permits
            .clone()
            .try_acquire_many_owned(units.saturating_sub(held) as u32)
            .ok()
    }

    fn retry_ms(&self) -> u64 {
        // Permute the millisecond delays so successive refusals spread across the window.
        175 + self
            .retry_sequence
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(37)
            % 151
    }

    async fn refuse(
        &self,
        mut body: Body,
        units: usize,
        mut size: usize,
        skip_upload: bool,
    ) -> HttpError {
        // Polling a fresh Expect request would tell the client to send an upload we
        // already refused. Everyone else needs the body consumed before the final status.
        if !skip_upload {
            loop {
                match next_data(&mut body).await {
                    Ok(Some(data)) => {
                        size = size.saturating_add(data.len());
                        if let Err(error) = self.check_size(size) {
                            return error;
                        }
                    }
                    Ok(None) => break,
                    Err(error) => return error,
                }
            }
        }
        // The exact structural charge is only known when the body is buffered.
        // The decoded byte floor also accounts for uploads refused early in receipt.
        let units = units.max(self.units(shape::minimum_working_set(size)));
        remember_claim(
            &mut self.claim.lock().expect("large write claim"),
            units,
            TokioInstant::now(),
        );
        exhausted(self.retry_ms())
    }

    /// Read decoded bytes without waiting for space. A refused upload is discarded frame
    /// by frame under the same idle timeout.
    pub(crate) async fn receive(
        &self,
        mut body: Body,
        upload: Upload,
    ) -> Result<(Bytes, ReceiveTime, Reservation), HttpError> {
        let start = Instant::now();
        let exact = upload.exact;
        let declared = exact.unwrap_or_default();
        self.check_size(declared)?;
        let units = self.units(declared.saturating_mul(RECEIVE_PER_BYTE));
        let Some(mut charge) = self.reserve(units, 0, Admission::Receive) else {
            return Err(self
                .refuse(
                    body,
                    units,
                    if upload.expect_continue { declared } else { 0 },
                    upload.expect_continue,
                )
                .await);
        };
        let mut chunk = match next_data(&mut body).await? {
            Some(data) if exact == Some(data.len()) => {
                if next_data(&mut body).await?.is_some() {
                    return Err(length_mismatch());
                }
                let reservation =
                    self.finish_receiving(charge, upload.legacy, &data, data.len())?;
                return Ok((data, ReceiveTime(start.elapsed()), reservation));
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
                if let Err(units) = self.grow(&mut bytes, &mut charge, size) {
                    drop(bytes);
                    drop(data);
                    drop(charge);
                    return Err(self.refuse(body, units, size, false).await);
                }
            }
            bytes.extend_from_slice(&data);
            drop(data);
            chunk = next_data(&mut body).await?;
        }
        if exact.is_some_and(|declared| declared != bytes.len()) {
            return Err(length_mismatch());
        }
        if exact.is_none() {
            // Frame sizes can change on retry. Release buffer slack so the final
            // charge depends on the decoded body. The receive charge covers a copy.
            bytes.shrink_to_fit();
        }
        let reservation = self.finish_receiving(charge, upload.legacy, &bytes, bytes.capacity())?;
        Ok((
            Bytes::from(bytes),
            ReceiveTime(start.elapsed()),
            reservation,
        ))
    }

    fn finish_receiving(
        &self,
        mut charge: OwnedSemaphorePermit,
        legacy: bool,
        bytes: &[u8],
        capacity: usize,
    ) -> Result<Reservation, HttpError> {
        let units = self.units(shape::working_set(bytes, capacity, legacy));
        let held = charge.num_permits();
        let extra = self
            .reserve(units, held, Admission::Write)
            .ok_or_else(|| exhausted(self.retry_ms()))?;
        charge.merge(extra);
        drop(charge.split(held.saturating_sub(units)));
        Ok(Reservation(Arc::new(charge)))
    }

    fn grow(
        &self,
        bytes: &mut Vec<u8>,
        charge: &mut OwnedSemaphorePermit,
        size: usize,
    ) -> Result<(), usize> {
        let current = bytes.capacity();
        let needed = size.max(current);
        // A speculative buffer allocation must not enter exclusive admission when the
        // bytes received so far still fit in the shared reserve.
        let working_set = size.saturating_mul(RECEIVE_PER_BYTE - 1);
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
        let held = charge.num_permits();
        let required = self.units(needed.saturating_add(working_set));
        let preferred_units = self.units(preferred.saturating_add(working_set));
        let (capacity, permit) = if preferred_units <= held {
            (preferred, None)
        } else if let Some(permit) = self.reserve(preferred_units, held, Admission::Receive) {
            (preferred, Some(permit))
        } else if required <= held {
            (needed, None)
        } else if required != preferred_units
            && let Some(permit) = self.reserve(required, held, Admission::Receive)
        {
            (needed, Some(permit))
        } else {
            return Err(required);
        };
        if let Some(permit) = permit {
            charge.merge(permit);
        }
        if capacity > current {
            bytes.reserve_exact(capacity - bytes.len());
        }
        Ok(())
    }
}

fn remember_claim(next: &mut Option<Claim>, units: usize, now: TokioInstant) {
    if next.is_none_or(|claim| units > claim.units || claim.expires <= now) {
        *next = Some(Claim {
            units,
            expires: now + CLAIM_TTL,
        });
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

fn exhausted(retry_ms: u64) -> HttpError {
    HttpError(
        ApiError::new(429, "in-flight writes exceed write memory reserve")
            .with_retry_after_ms(retry_ms),
    )
}

fn length_mismatch() -> HttpError {
    HttpError(ApiError::new(
        422,
        "request body does not match Content-Length",
    ))
}

#[cfg(test)]
mod tests;
