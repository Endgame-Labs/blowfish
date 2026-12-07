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
use sha2::{Digest, Sha256};
use std::{
    hash::{Hash, RandomState},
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
    owner_hash: RandomState,
    next_large: Mutex<Option<Claim>>,
    retry_sequence: AtomicU64,
}

#[derive(Clone, Copy)]
struct Claim {
    owner: Owner,
    units: usize,
    expires: TokioInstant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Owner {
    metadata: u64,
    // Expect: 100-continue can refuse an upload before the client sends its bytes.
    body: Option<[u8; 32]>,
}

/// A retry's admission identity, derived from stable request metadata.
pub(crate) struct Upload {
    pub owner: u64,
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
            owner_hash: RandomState::new(),
            next_large: Mutex::new(None),
            retry_sequence: AtomicU64::new(0),
        }
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    pub(crate) fn owner(&self, metadata: impl Hash) -> u64 {
        use std::hash::BuildHasher as _;
        self.owner_hash.hash_one(metadata)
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

    fn reserve(
        &self,
        units: usize,
        metadata: Option<u64>,
    ) -> Option<(OwnedSemaphorePermit, Option<Owner>)> {
        let mut next = self.next_large.lock().expect("large write claim");
        expire(&mut next);
        let claimant = next.as_ref().filter(|c| metadata == Some(c.owner.metadata));
        let wanted = claimant.map_or(units, |c| units.max(c.units));
        let permit = self.acquire(wanted, *next, claimant.map(|c| c.owner))?;
        Some((permit, claimant.map(|c| c.owner)))
    }

    fn acquire(
        &self,
        units: usize,
        next: Option<Claim>,
        turn: Option<Owner>,
    ) -> Option<OwnedSemaphorePermit> {
        if next.is_some_and(|c| {
            turn != Some(c.owner)
                && units.saturating_add(c.units) > self.permits.available_permits()
        }) {
            return None;
        }
        self.permits
            .clone()
            .try_acquire_many_owned(units as u32)
            .ok()
    }

    fn claim(&self, owner: Owner, units: usize, retry_ms: u64, turn: Option<Owner>) {
        if units <= self.capacity / 2 {
            return;
        }
        let mut next = self.next_large.lock().expect("large write claim");
        expire(&mut next);
        if next
            .as_ref()
            .is_none_or(|claim| claim.owner == owner || turn == Some(claim.owner))
        {
            // Allow four whole-second retry hints so clients using either header get a turn.
            let retry = Duration::from_secs(retry_ms.div_ceil(1000));
            let units = next.as_ref().map_or(units, |c| units.max(c.units));
            *next = Some(Claim {
                owner,
                units,
                expires: TokioInstant::now() + retry * 4,
            });
        }
    }

    fn take_turn(&self, turn: Owner) {
        let mut next = self.next_large.lock().expect("large write claim");
        if next.as_ref().is_some_and(|claim| claim.owner == turn) {
            *next = None;
        }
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
        upload: &Upload,
        prefix: Option<DiscardedBody>,
    ) -> HttpError {
        let retry_ms = self.retry_ms();
        let mut owner = Owner {
            metadata: upload.owner,
            body: None,
        };
        // Polling a fresh Expect request would tell the client to send an upload we
        // already refused. Everyone else needs the body consumed before the final status.
        let estimate = if prefix.is_some() || !upload.expect_continue {
            let mut discard = prefix.unwrap_or_default();
            loop {
                match next_data(&mut body).await {
                    Ok(Some(data)) => {
                        discard.add(&data);
                        if let Err(error) = self.check_size(discard.size) {
                            return error;
                        }
                    }
                    Ok(None) => break,
                    Err(error) => return error,
                }
            }
            // A compact body can expand into an exclusive write. Estimate even when the
            // upload was refused at its smaller receive charge, so that case gets a turn.
            owner.body = Some(discard.hash.finalize().into());
            discard
                .shape
                .working_set(discard.size, discard.size, upload.legacy, None)
        } else {
            shape::minimum_working_set(upload.exact.unwrap_or_default())
        };
        self.claim(owner, self.units(estimate), retry_ms, None);
        exhausted(retry_ms)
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
        let Some((mut charge, turn)) = self.reserve(units, Some(upload.owner)) else {
            return Err(self.refuse(body, &upload, None).await);
        };
        let mut chunk = match next_data(&mut body).await? {
            Some(data) if exact == Some(data.len()) => {
                if next_data(&mut body).await?.is_some() {
                    return Err(length_mismatch());
                }
                let reservation =
                    self.finish_receiving(charge, turn, &upload, &data, data.len())?;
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
                if !self.grow(&mut bytes, &mut charge, size, turn) {
                    // Hash the received prefix before dropping its buffer and reservation.
                    let mut prefix = DiscardedBody::default();
                    prefix.add(&bytes);
                    prefix.add(&data);
                    drop(bytes);
                    drop(data);
                    drop(charge);
                    return Err(self.refuse(body, &upload, Some(prefix)).await);
                }
            }
            bytes.extend_from_slice(&data);
            drop(data);
            chunk = next_data(&mut body).await?;
        }
        if exact.is_some_and(|declared| declared != bytes.len()) {
            return Err(length_mismatch());
        }
        let reservation = self.finish_receiving(charge, turn, &upload, &bytes, bytes.capacity())?;
        Ok((
            Bytes::from(bytes),
            ReceiveTime(start.elapsed()),
            reservation,
        ))
    }

    fn finish_receiving(
        &self,
        mut charge: OwnedSemaphorePermit,
        turn: Option<Owner>,
        upload: &Upload,
        bytes: &[u8],
        capacity: usize,
    ) -> Result<Reservation, HttpError> {
        let estimate = shape::working_set(bytes, capacity, upload.legacy);
        let expected = turn.and_then(|turn| turn.body);
        let digest = expected.map(|_| <[u8; 32]>::from(Sha256::digest(bytes)));
        if expected != digest {
            return Err(exhausted(self.retry_ms()));
        }
        if !self.try_grow(&mut charge, estimate, turn) {
            let retry_ms = self.retry_ms();
            let units = self.units(estimate);
            if units > self.capacity / 2 {
                let owner = Owner {
                    metadata: upload.owner,
                    body: Some(digest.unwrap_or_else(|| Sha256::digest(bytes).into())),
                };
                self.claim(owner, units, retry_ms, turn);
            }
            return Err(exhausted(retry_ms));
        }
        if let Some(turn) = turn {
            self.take_turn(turn);
        }
        // A discarded columnar upload used an upper bound on its row count. Now
        // that the ID column is available, return any excess from that reservation.
        let excess = charge.num_permits().saturating_sub(self.units(estimate));
        drop(charge.split(excess));
        Ok(Reservation(Arc::new(charge)))
    }

    fn grow(
        &self,
        bytes: &mut Vec<u8>,
        charge: &mut OwnedSemaphorePermit,
        size: usize,
        turn: Option<Owner>,
    ) -> bool {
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
        let capacity = if self.try_grow(charge, preferred.saturating_add(working_set), turn) {
            preferred
        } else if preferred != needed
            && self.try_grow(charge, needed.saturating_add(working_set), turn)
        {
            needed
        } else {
            return false;
        };
        if capacity > current {
            bytes.reserve_exact(capacity - bytes.len());
        }
        true
    }

    fn try_grow(
        &self,
        charge: &mut OwnedSemaphorePermit,
        bytes: usize,
        turn: Option<Owner>,
    ) -> bool {
        let growth = self.units(bytes).saturating_sub(charge.num_permits());
        if growth > 0 {
            let mut next = self.next_large.lock().expect("large write claim");
            expire(&mut next);
            let Some(permit) = self.acquire(growth, *next, turn) else {
                return false;
            };
            charge.merge(permit);
        }
        true
    }
}

#[derive(Default)]
struct DiscardedBody {
    size: usize,
    hash: Sha256,
    shape: shape::Shape,
}

impl DiscardedBody {
    fn add(&mut self, bytes: &[u8]) {
        self.size = self.size.saturating_add(bytes.len());
        self.hash.update(bytes);
        self.shape.add(bytes);
    }
}

fn expire(next: &mut Option<Claim>) {
    if next
        .as_ref()
        .is_some_and(|c| c.expires <= TokioInstant::now())
    {
        *next = None;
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
