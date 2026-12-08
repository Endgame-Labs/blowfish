//! Exact scoring of resident WAL documents, with reusable quantized screens and decoded vectors.
use bf_types::{ApiError, DistanceMetric, Document, decode_vector};
use bf_vector::{CosineNorm, CosineQuery};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

type Key = (usize, Arc<str>);

/// An immutable decoded tail vector with everything a query would otherwise recompute for
/// every row: whether it is a valid vector (nonempty and finite), whether it is all zeros, and
/// its squared norm in the exact distance kernel's accumulation order.
///
/// A weak reference reserves the source document allocation's identity without keeping
/// obsolete documents alive. It prevents pointer reuse from aliasing a newer document's vector.
pub(crate) struct Vector {
    _source: Weak<Document>,
    values: Box<[f32]>,
    valid: bool,
    zero: bool,
    norm: Option<CosineNorm>,
    attribute_bytes: usize,
}
/// The most coordinates a screened vector may have: `bf_vector::warm_graph::dot_i8` sums `i32`.
pub(crate) const SCREEN_MAX_DIMS: usize = 4096;
/// The tail size at which a single vector scan may occupy several query workers.
pub(crate) const PARALLEL_MIN_ROWS: usize = 2048;
/// A float vector as `scale * codes`, with its real norm and the norm of the quantization error.
/// Both are bounds, rounded up, so the lower bound on a distance below is never too high.
pub(crate) struct Screen {
    metric: DistanceMetric,
    pub(crate) codes: Vec<i8>,
    pub(crate) scale: f64,
    pub(crate) norm: f64,
    pub(crate) error: f64,
}
#[derive(Default)]
struct ScreenBounds {
    scale: f64,
    norm: f64,
    error: f64,
}
impl ScreenBounds {
    fn scale(values: &[f32]) -> Option<f64> {
        let mut largest = 0f32;
        for x in values {
            if !x.is_finite() {
                return None;
            }
            largest = largest.max(x.abs());
        }
        // In this range, the exact kernel's f32 norm and dot cannot overflow, and
        // subnormal products contribute less than the screen's distance slack.
        if !(1e-17..=1e17).contains(&largest) {
            return None;
        }
        Some(f64::from(largest) / 127.)
    }

    fn encode<const MEASURE_ERROR: bool>(values: &[f32], codes: &mut [i8]) -> Option<Self> {
        let scale = Self::scale(values)?;
        let inverse = 1. / scale;
        let mut norm = 0f64;
        let mut error = 0f64;
        for (&x, code) in values.iter().zip(codes) {
            let x = f64::from(x);
            // The offset puts [-127, 127] in the positive range before truncation.
            *code = ((x * inverse + 128.5) as i32 - 128) as i8;
            norm += x * x;
            if MEASURE_ERROR {
                let residual = x - scale * f64::from(*code);
                error += residual * residual;
            }
        }
        // Rounding costs at most half a step in each coordinate. Round the Euclidean
        // error bound up to cover the reciprocal, multiplication, and addition in f64.
        Some(Self {
            scale,
            norm: norm.sqrt() * (1. + 1e-9),
            error: if MEASURE_ERROR {
                error.sqrt() * (1. + 1e-9) + 1e-300
            } else {
                scale * 0.501 * (values.len() as f64).sqrt()
            },
        })
    }
}
impl Screen {
    pub(crate) fn supports(values: &[f32]) -> bool {
        !values.is_empty()
            && values.len() <= SCREEN_MAX_DIMS
            && ScreenBounds::scale(values).is_some()
    }
    /// An upper bound on `<q, p>` for the vector `p` with the given codes, scale, and bounds. With `q'`
    /// and `p'` the decoded codes, `<q, p> - <q', p'> = <q - q', p> + <q', p - p'>` is at most
    /// `|q - q'||p| + |q'||p - p'|` (Cauchy-Schwarz), and `|q'| <= |q| + |q - q'|`.
    fn dot_upper(&self, codes: &[i8], scale: f64, norm: f64, error: f64) -> f64 {
        let approx =
            self.scale * scale * f64::from(bf_vector::warm_graph::dot_i8(&self.codes, codes));
        approx + (self.error * norm + (self.norm + self.error) * error) * 1.001
    }
    /// A value no greater than the cosine distance between this vector and another with the
    /// given codes, scale, and bounds (see [`Scorer::lower_bound`] for the derivation). The one
    /// formula behind every screen: the unindexed tail and the resident scan of small segments.
    pub(crate) fn lower_bound(&self, codes: &[i8], scale: f64, norm: f64, error: f64) -> f64 {
        1. - self.dot_upper(codes, scale, norm, error) / (self.norm * norm) - screen_slack()
    }
    /// Whether the screen proves a vector is farther than `worst` (the current `k`th distance), so
    /// it could not enter the top `k`. Vectors at exactly `worst` are never excluded.
    pub(crate) fn excludes(
        &self,
        codes: &[i8],
        scale: f64,
        norm: f64,
        error: f64,
        worst: f64,
    ) -> bool {
        let out = match self.metric {
            DistanceMetric::CosineDistance => {
                worst < 2.0 && self.lower_bound(codes, scale, norm, error) > worst
            }
            DistanceMetric::EuclideanSquared => {
                self.euclidean_excludes(codes, scale, norm, error, worst)
            }
        };
        #[cfg(test)]
        if out {
            SCREENED_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        out
    }
    /// Euclidean-squared screen. `|q - p|^2 = |q|^2 + |p|^2 - 2<q, p>` and `|q - p|^2 >= (|q| - |p|)^2`
    /// give two lower bounds: the norm gap, which reads no codes, and the one from [`Self::dot_upper`].
    /// Both are on the real distance, so each is lowered by what separates it from the exact kernel's
    /// `f32` result, which this proves farther than `worst` only when the bound still clears it:
    ///
    /// * the kernel's relative error: it sums squared differences `(q_i - p_i)^2`, all non-negative,
    ///   so its error is relative to the distance itself, never to the norms, and stays under
    ///   `(n + 3)` roundings of `2^-24` in any summation order, with or without fused multiply-adds;
    ///   `(n + 4) * 2^-23` covers that twice over;
    /// * the stored norms are rounded up by `1e-9` relative, which moves `|q|^2 + |p|^2` and the
    ///   gap's square by under `3e-9 (|q|^2 + |p|^2)`, and the f64 sums cancel at most that scale
    ///   times `1e-15`: together under `1e-8 (|q|^2 + |p|^2)`;
    /// * squares below `f32::MIN_POSITIVE` round as subnormals: `n * f32::MIN_POSITIVE` bounds that loss.
    fn euclidean_excludes(
        &self,
        codes: &[i8],
        scale: f64,
        norm: f64,
        error: f64,
        worst: f64,
    ) -> bool {
        let dims = self.codes.len() as f64;
        let kernel = 1. - (dims + 4.) * f64::powi(2., -23);
        let squares = self.norm * self.norm + norm * norm;
        let slack = 1e-8 * squares + dims * f64::from(f32::MIN_POSITIVE);
        let gap = self.norm - norm;
        if (gap * gap) * kernel - slack > worst {
            return true;
        }
        let lower = squares - 2. * self.dot_upper(codes, scale, norm, error);
        lower * kernel - slack > worst
    }
    /// `None` when the vector cannot be screened within the bound of the exact kernel.
    pub(crate) fn new(values: &[f32]) -> Option<Self> {
        Self::for_metric(DistanceMetric::CosineDistance, values)
    }
    /// A screen for `metric`: cosine or Euclidean-squared distances to other screened vectors.
    pub(crate) fn for_metric(metric: DistanceMetric, values: &[f32]) -> Option<Self> {
        if values.is_empty() || values.len() > SCREEN_MAX_DIMS {
            return None;
        }
        let mut codes = vec![0; values.len()];
        let ScreenBounds { scale, norm, error } = ScreenBounds::encode::<true>(values, &mut codes)?;
        Some(Self {
            metric,
            codes,
            scale,
            norm,
            error,
        })
    }
}
impl Vector {
    fn new(doc: &Arc<Document>, attribute: &str) -> Result<Self, ApiError> {
        let values = decode_vector(&doc[attribute])?;
        let valid = !values.is_empty() && values.iter().all(|x| x.is_finite());
        Ok(Self {
            _source: Arc::downgrade(doc),
            zero: values.iter().all(|x| *x == 0.0),
            norm: valid.then(|| CosineNorm::new(&values).ok()).flatten(),
            valid,
            values: values.into_boxed_slice(),
            attribute_bytes: attribute.len(),
        })
    }
}

/// A cached prepared vector or a query-local decode when admission is disabled.
pub(crate) enum Values {
    Resident(Arc<Vector>),
    Transient(Vec<f32>),
}
impl AsRef<[f32]> for Values {
    fn as_ref(&self) -> &[f32] {
        match self {
            Self::Resident(v) => &v.values,
            Self::Transient(v) => v,
        }
    }
}

/// One query's scorer over tail vectors: bit-identical to `query::distance`, but a resident
/// vector costs one dot product (cosine) or one squared-distance pass (Euclidean) instead of
/// two validation passes and a three-sum pass.
pub(crate) struct Scorer<'a> {
    metric: DistanceMetric,
    query: &'a [f32],
    cosine: Option<CosineQuery<'a>>,
    query_zero: bool,
    query_finite: bool,
    screen: Option<Screen>,
}
/// How far below its true value, in cosine distance, a screen's bound may sit for reasons the
/// bound itself does not cover: the exact kernel accumulates its dot product and norms in `f32`
/// (relative error under 1e-4 at the supported sizes, and in practice about 1e-6).
pub(crate) const SCREEN_SLACK: f64 = 2e-4;
/// The slack a screen applies (a test can override it for its thread, to show that the slack matters).
fn screen_slack() -> f64 {
    #[cfg(test)]
    if let Some(slack) = SLACK_OVERRIDE.with(std::cell::Cell::get) {
        return slack;
    }
    SCREEN_SLACK
}
#[cfg(test)]
thread_local! {
    pub(crate) static SLACK_OVERRIDE: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}
/// Rows a screen skipped (tests check that it skips, not only that it is right).
#[cfg(test)]
pub(crate) static SCREENED_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
impl<'a> Scorer<'a> {
    pub(crate) fn new(metric: DistanceMetric, query: &'a [f32]) -> Self {
        Self {
            screen: Screen::for_metric(metric, query),
            metric,
            query,
            cosine: (metric == DistanceMetric::CosineDistance)
                .then(|| CosineQuery::new(query).ok())
                .flatten(),
            query_zero: query.iter().all(|x| *x == 0.0),
            query_finite: query.iter().all(|x| x.is_finite()),
        }
    }
    pub(crate) fn distance(&self, values: &Values) -> f64 {
        match values {
            Values::Resident(vector) => self.resident(vector),
            Values::Transient(values) => crate::query::distance(values, self.query, self.metric),
        }
    }
    /// The query's screen for the top-k scan. With `q'` and `p'` the decoded codes and `|.|` the real norms,
    /// `q.p - q'.p' = (q - q').p + q'.(p - p')` is at most `|q - q'||p| + |q'||p - p'|` (Cauchy-
    /// Schwarz), so `1 - (q'.p' + bound) / (|q||p|)` is a lower bound on the cosine distance.
    pub(crate) fn screen(&self) -> Option<&Screen> {
        self.screen.as_ref()
    }
    pub(crate) fn resident(&self, p: &Vector) -> f64 {
        let comparable = p.valid && p.values.len() == self.query.len();
        match (self.metric, &self.cosine, p.norm) {
            (DistanceMetric::CosineDistance, _, _) if self.query_zero || p.zero => 1.0,
            (DistanceMetric::CosineDistance, Some(query), Some(norm)) if comparable => {
                query.distance(&p.values, norm) as f64
            }
            (DistanceMetric::EuclideanSquared, _, _) if comparable && self.query_finite => {
                bf_vector::Metric::EuclideanSquared.distance_unchecked(&p.values, self.query) as f64
            }
            _ => crate::query::distance(&p.values, self.query, self.metric),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    Screen,
    Exact,
}

enum SlabRows {
    Screen {
        bounds: Box<[ScreenBounds]>,
        codes: Box<[i8]>,
    },
    Exact(Box<[Option<Vector>]>),
}

/// Immutable prepared rows. A weak pointer keeps each source identity
/// unambiguous, including when copy-on-write replaces a document or reuses an ID.
struct Slab {
    sources: Box<[Weak<Document>]>,
    rows: SlabRows,
    _lease: Lease,
}
const SLAB_ROWS: usize = 4096;
impl Slab {
    fn build(docs: &[(usize, &Arc<Document>)], slot: &Slot, lease: Lease, parallel: bool) -> Self {
        let rows = match slot.layout {
            Layout::Screen => Self::encode(docs, &slot.attribute, slot.dims, parallel),
            Layout::Exact => {
                let decode = |&(_, doc): &(usize, &Arc<Document>)| {
                    doc.contains_key(slot.attribute.as_ref())
                        .then(|| Vector::new(doc, &slot.attribute).ok())
                        .flatten()
                        .filter(|vector| vector.values.len() == slot.dims)
                };
                let rows = if parallel {
                    docs.par_iter().with_min_len(256).map(decode).collect()
                } else {
                    docs.iter().map(decode).collect()
                };
                SlabRows::Exact(rows)
            }
        };
        Self {
            sources: docs.iter().map(|(_, doc)| Arc::downgrade(doc)).collect(),
            rows,
            _lease: lease,
        }
    }

    fn encode(
        docs: &[(usize, &Arc<Document>)],
        attribute: &str,
        dims: usize,
        parallel: bool,
    ) -> SlabRows {
        let mut codes = vec![0; docs.len() * dims].into_boxed_slice();
        let mut bounds: Box<[ScreenBounds]> = std::iter::repeat_with(ScreenBounds::default)
            .take(docs.len())
            .collect();
        let encode = |((_, doc), (bound, codes)): (&(_, &Arc<Document>), (&mut _, &mut [i8]))| {
            if let Some(values) = doc.get(attribute).and_then(|v| decode_vector(v).ok())
                && values.len() == dims
                && let Some(screen) = ScreenBounds::encode::<false>(&values, codes)
            {
                *bound = screen;
            }
        };
        if parallel && docs.len() >= 512 {
            docs.par_iter()
                .zip(bounds.par_iter_mut().zip(codes.par_chunks_exact_mut(dims)))
                .with_min_len(256)
                .for_each(encode);
        } else {
            docs.iter()
                .zip(bounds.iter_mut().zip(codes.chunks_exact_mut(dims)))
                .for_each(encode);
        }
        SlabRows::Screen { bounds, codes }
    }
}

#[derive(Clone, Copy)]
struct Position {
    slab: usize,
    row: usize,
}

/// Positions in one snapshot's document order. New snapshots reuse the slabs of still-live
/// documents, including after a checkpoint removes a prefix or an append interleaves IDs.
pub(crate) struct Block {
    version: (u64, u64),
    positions: Box<[Option<Position>]>,
    slabs: Vec<Arc<Slab>>,
    _lease: Lease,
}
impl Block {
    fn row(&self, index: usize, doc: &Arc<Document>) -> Option<(&SlabRows, usize)> {
        let at = self.positions.get(index).copied().flatten()?;
        let slab = &self.slabs[at.slab];
        (slab.sources[at.row].as_ptr() == Arc::as_ptr(doc)).then_some((&slab.rows, at.row))
    }

    pub(crate) fn exact(&self, index: usize, doc: &Arc<Document>) -> Option<&Vector> {
        let (SlabRows::Exact(rows), row) = self.row(index, doc)? else {
            return None;
        };
        rows[row].as_ref()
    }

    /// The query may skip this exact distance only when the document's identity matches and
    /// the bound is strictly greater than the current kth distance.
    pub(crate) fn excludes(
        &self,
        index: usize,
        doc: &Arc<Document>,
        query: &Screen,
        worst: f64,
    ) -> bool {
        let Some((SlabRows::Screen { bounds, codes }, row)) = self.row(index, doc) else {
            return false;
        };
        let bounds = &bounds[row];
        let dims = query.codes.len();
        bounds.scale != 0.
            && query.excludes(
                &codes[row * dims..(row + 1) * dims],
                bounds.scale,
                bounds.norm,
                bounds.error,
                worst,
            )
    }

    fn reuse<'a, I: Iterator<Item = &'a Arc<Document>>>(
        &self,
        docs: impl Fn() -> I,
        positions: &mut [Option<Position>],
        slabs: &mut Vec<Arc<Slab>>,
    ) -> Vec<(usize, &'a Arc<Document>)> {
        let mut prior = self.positions.iter().copied();
        let mut remap = vec![None; self.slabs.len()];
        let mut live = Vec::with_capacity(self.slabs.len());
        let mut sources = None;
        let mut missing = Vec::new();
        for (index, (doc, position)) in docs().zip(&mut *positions).enumerate() {
            let source = Arc::as_ptr(doc);
            let at = if let Some(sources) = &sources {
                HashMap::get(sources, &source).copied()
            } else if let Some(next) = prior.next() {
                if next.is_some_and(|at| self.slabs[at.slab].sources[at.row].as_ptr() == source) {
                    next
                } else {
                    // Monotonically appended IDs share all earlier positions. A checkpoint,
                    // an interleaved insertion, or a replacement needs an identity lookup.
                    let mut by_source = HashMap::with_capacity_and_hasher(
                        self.positions.len(),
                        foldhash::fast::RandomState::default(),
                    );
                    for at in self.positions.iter().flatten() {
                        by_source.insert(self.slabs[at.slab].sources[at.row].as_ptr(), *at);
                    }
                    let at = by_source.get(&source).copied();
                    sources = Some(by_source);
                    at
                }
            } else {
                None
            };
            if let Some(at) = at {
                let slab = *remap[at.slab].get_or_insert_with(|| {
                    let index = slabs.len();
                    slabs.push(self.slabs[at.slab].clone());
                    live.push(0);
                    index
                });
                live[slab] += 1;
                *position = Some(Position { slab, row: at.row });
            } else {
                missing.push((index, doc));
            }
        }
        // Below half live, repacking the survivors costs fewer row bytes than it frees.
        // Release these slabs before reserving space for new rows or evicting other slots.
        if slabs
            .iter()
            .zip(&live)
            .any(|(slab, &live)| live * 2 < slab.sources.len())
        {
            let mut remap = Vec::with_capacity(slabs.len());
            let mut kept = Vec::new();
            for (slab, live) in slabs.drain(..).zip(live) {
                if live * 2 < slab.sources.len() {
                    remap.push(None);
                } else {
                    remap.push(Some(kept.len()));
                    kept.push(slab);
                }
            }
            *slabs = kept;
            missing.clear();
            for (index, (doc, position)) in docs().zip(positions).enumerate() {
                *position = position.and_then(|at| {
                    Some(Position {
                        slab: remap[at.slab]?,
                        row: at.row,
                    })
                });
                if position.is_none() {
                    missing.push((index, doc));
                }
            }
        }
        missing
    }
}

/// Charges slab bytes through the last query that holds them, even after eviction.
struct Budget {
    limit: u64,
    used: AtomicU64,
}
impl Budget {
    fn reserve(self: &Arc<Self>, bytes: u64) -> Option<Lease> {
        self.used
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|&next| next <= self.limit)
            })
            .ok()?;
        Some(Lease {
            budget: self.clone(),
            bytes,
        })
    }
}
struct Lease {
    budget: Arc<Budget>,
    bytes: u64,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

struct Slot {
    identity: Arc<()>,
    attribute: Arc<str>,
    dims: usize,
    layout: Layout,
    latest: tokio::sync::Mutex<Option<Arc<Block>>>,
}

/// The WAL's share of the existing decoded cache. Screens and exact vectors have
/// separate allowances within it. Writes make no allocations for the cache.
#[derive(Clone)]
pub(crate) struct VectorCache {
    cache: Arc<crate::read_cache::ClockCache<Arc<Vector>, Key>>,
    decoded_bytes: u64,
    budget: Arc<Budget>,
    slots: Arc<Mutex<VecDeque<Arc<Slot>>>>,
    fence: crate::read_cache::Fence,
}

fn weigh(value: &Vector) -> u64 {
    (value.values.len() * size_of::<f32>() + value.attribute_bytes + 256) as u64
}

impl VectorCache {
    const LATEST: usize = 16;
    /// Bytes of decoded vectors resident in the cache.
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.cache.resident_bytes()
    }
    // A weak reference holds the Arc allocation, even after the document's fields are dropped.
    const SOURCE_BYTES: usize =
        size_of::<Weak<Document>>() + size_of::<Document>() + 2 * size_of::<usize>();
    const SLAB_BYTES: usize = size_of::<Slab>() + 2 * size_of::<usize>();
    const BLOCK_BYTES: usize = size_of::<Block>() + 2 * size_of::<usize>();
    // Include capacity for the slab pointers and their snapshot-order positions.
    const POSITION_BYTES: usize = size_of::<Option<Position>>() + 2 * size_of::<Arc<Slab>>();

    pub(crate) fn new(bytes: u64, fence: crate::read_cache::Fence) -> Self {
        let decoded_bytes = bytes / 4;
        Self {
            cache: Arc::new(
                crate::read_cache::ClockCache::new(decoded_bytes, |value: &Arc<Vector>| {
                    weigh(value)
                })
                .fenced(fence.clone()),
            ),
            decoded_bytes,
            budget: Arc::new(Budget {
                limit: bytes - decoded_bytes,
                used: AtomicU64::new(0),
            }),
            slots: Default::default(),
            fence,
        }
    }

    pub(crate) fn clear(&self) {
        self.cache.clear();
        self.slots.lock().expect("tail slots").clear();
    }

    /// Avoid admitting on scans whose exact working set would churn the cache.
    pub(crate) fn fits(&self, rows: usize, dimensions: usize, attribute_bytes: usize) -> bool {
        let per_row = (dimensions as u64)
            .saturating_mul(size_of::<f32>() as u64)
            .saturating_add(attribute_bytes as u64)
            .saturating_add(256);
        rows as u64 <= self.decoded_bytes / per_row
    }

    fn fits_exact_block(&self, rows: usize, dimensions: usize, attribute_bytes: usize) -> bool {
        let per_row = (dimensions as u64)
            .saturating_mul((size_of::<f32>() + 1) as u64)
            .saturating_add(attribute_bytes as u64)
            .saturating_add(256);
        rows as u64 <= (self.decoded_bytes + self.budget.limit) / 2 / per_row
    }

    /// Document Arcs are immutable. Schema changes use copy-on-write, and replacements
    /// allocate a new Arc, so neither can return a stale cached vector.
    pub(crate) fn get(
        &self,
        doc: &Arc<Document>,
        attribute: &Arc<str>,
        admit: bool,
    ) -> Result<Values, ApiError> {
        let key = (Arc::as_ptr(doc) as usize, attribute.clone());
        if !admit {
            if let Some(vector) = self.cache.get(&key) {
                return Ok(Values::Resident(vector));
            }
            return Ok(Values::Transient(decode_vector(&doc[attribute.as_ref()])?));
        }
        let vector = self
            .cache
            .get_or_try_insert(key, || Vector::new(doc, attribute).map(Arc::new))?;
        Ok(Values::Resident(vector))
    }

    fn slot(
        &self,
        identity: &Arc<()>,
        attribute: &Arc<str>,
        dims: usize,
        layout: Layout,
    ) -> Option<Arc<Slot>> {
        let mut slots = self.slots.lock().expect("tail slots");
        let existing = slots.iter().position(|slot| {
            Arc::ptr_eq(&slot.identity, identity)
                && slot.attribute == *attribute
                && slot.dims == dims
                && slot.layout == layout
        });
        let slot = if let Some(at) = existing {
            slots.remove(at).expect("existing tail slot")
        } else {
            if slots.len() == Self::LATEST {
                let idle = slots
                    .iter()
                    .position(|other| Arc::strong_count(other) == 1)?;
                slots.remove(idle);
            }
            Arc::new(Slot {
                identity: identity.clone(),
                attribute: attribute.clone(),
                dims,
                layout,
                latest: Default::default(),
            })
        };
        slots.push_back(slot.clone());
        Some(slot)
    }

    fn reserve(&self, bytes: usize) -> Option<Lease> {
        let bytes = bytes as u64;
        if bytes > self.budget.limit {
            return None;
        }
        loop {
            if let Some(lease) = self.budget.reserve(bytes) {
                return Some(lease);
            }
            let evicted = {
                let mut slots = self.slots.lock().expect("tail slots");
                let at = slots.iter_mut().position(|other| {
                    // Only an idle slot exclusively owned by the list can release space.
                    // An older snapshot may still hold some slabs, but this block's
                    // position table is guaranteed to be released.
                    Arc::get_mut(other)
                        .and_then(|other| other.latest.get_mut().as_ref())
                        .is_some_and(|block| Arc::strong_count(block) == 1)
                })?;
                slots.remove(at)
            };
            drop(evicted);
        }
    }

    /// Prepare this snapshot's documents once per version. Cosine can screen a bounded
    /// prefix of an oversized tail. Exact blocks are only useful when the tail fits.
    pub(crate) async fn block(
        &self,
        state: &crate::NamespaceState,
        attribute: &Arc<str>,
        dims: usize,
        layout: Layout,
        parallel: bool,
    ) -> Option<Arc<Block>> {
        if self.fence.stale() || state.docs.is_empty() {
            return None;
        }
        let version = (state.seq, state.indexed_through);
        let row_bytes = Self::SOURCE_BYTES
            + match layout {
                Layout::Screen => dims + size_of::<ScreenBounds>(),
                Layout::Exact => dims * size_of::<f32>() + size_of::<Option<Vector>>(),
            };
        // Preserve the exact path's original admission limit. An oversized scan uses
        // transient decodes without building a large intermediate snapshot.
        if layout == Layout::Exact
            && !self.fits_exact_block(state.docs.len(), dims, attribute.len())
        {
            return None;
        }
        let per_row = row_bytes + Self::POSITION_BYTES + Self::SLAB_BYTES.div_ceil(SLAB_ROWS);
        // Include one partial slab as well as the per-row charge for whole slabs.
        let payload_bytes =
            (self.budget.limit as usize).saturating_sub(Self::BLOCK_BYTES + Self::SLAB_BYTES);
        let rows = state.docs.len().min(payload_bytes / per_row);
        if rows == 0 {
            return None;
        }
        let slot = self.slot(&state.tail_identity, attribute, dims, layout)?;
        // A Rayon worker may poll a second query during an install or join. Waiting
        // asynchronously gives the worker back to the builder even in that case.
        let mut latest = slot.latest.lock().await;
        if self.fence.stale() {
            return None;
        }
        if let Some(old) = latest.as_ref()
            && (old.version > version || (old.version == version && old.positions.len() == rows))
        {
            // A late arrival can use the matching rows of a newer block. Preparing
            // its own older version would hold room for rows we already replaced.
            return Some(old.clone());
        }
        let mut positions = vec![None; rows].into_boxed_slice();
        let mut slabs = Vec::new();
        let docs = || state.docs.values().take(rows);
        let missing = match latest.as_ref() {
            Some(old) => old.reuse(docs, &mut positions, &mut slabs),
            None => docs().enumerate().collect(),
        };
        *latest = None;
        let lease = self.reserve(Self::BLOCK_BYTES + rows * Self::POSITION_BYTES)?;
        let mut jobs = Vec::with_capacity(missing.len().div_ceil(SLAB_ROWS));
        for chunk in missing.chunks(SLAB_ROWS) {
            let Some(reserved) = self.reserve(Self::SLAB_BYTES + chunk.len() * row_bytes) else {
                break;
            };
            let slab = slabs.len() + jobs.len();
            for (row, &(index, _)) in chunk.iter().enumerate() {
                positions[index] = Some(Position { slab, row });
            }
            jobs.push((chunk, reserved));
        }
        let build = |(docs, reserved)| Arc::new(Slab::build(docs, &slot, reserved, parallel));
        if parallel && !jobs.is_empty() {
            // After storage I/O the caller may be on a blocking thread. A segment
            // build on global Rayon should not hold up preparation of the query's screens.
            let built: Vec<_> = crate::query_worker::workers()
                .install(|| jobs.into_par_iter().map(build).collect());
            slabs.extend(built);
        } else {
            slabs.extend(jobs.into_iter().map(build));
        }
        let block = Arc::new(Block {
            version,
            positions,
            slabs,
            _lease: lease,
        });
        if layout == Layout::Screen && tracing::enabled!(tracing::Level::DEBUG) {
            tracing::debug!(
                rows = state.docs.len(),
                prepared = block.positions.iter().flatten().count(),
                charged_bytes = self.budget.used.load(Ordering::Relaxed),
                "prepared WAL screen"
            );
        }
        *latest = Some(block.clone());
        Some(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reuses_immutable_vectors_and_tracks_replacements_and_copy_on_write() {
        let cache = VectorCache::new(1 << 20, crate::read_cache::Fence::default());
        let attribute: Arc<str> = "vector".into();
        let mut doc = Arc::new(
            serde_json::from_value(json!({"id":1,"vector":[1.0,2.0],"other":[3.0,4.0]})).unwrap(),
        );
        let old = cache.get(&doc, &attribute, true).unwrap();
        assert!(std::ptr::eq(
            old.as_ref(),
            cache.get(&doc, &attribute, true).unwrap().as_ref()
        ));
        assert_eq!(
            cache.get(&doc, &Arc::from("other"), true).unwrap().as_ref(),
            &[3.0, 4.0]
        );
        assert_eq!(
            Arc::strong_count(&doc),
            1,
            "cache must not retain document contents"
        );
        let snapshot = doc.clone();
        Arc::make_mut(&mut doc).insert("vector".into(), json!([5.0, 6.0]));
        assert_eq!(
            cache.get(&doc, &attribute, true).unwrap().as_ref(),
            &[5.0, 6.0]
        );
        assert!(std::ptr::eq(
            old.as_ref(),
            cache.get(&snapshot, &attribute, true).unwrap().as_ref()
        ));
        drop(snapshot);
        // With only a weak cache reference left, make_mut still dissociates it and gives
        // the edited document a new identity.
        Arc::make_mut(&mut doc).insert("vector".into(), json!([7.0, 8.0]));
        assert_eq!(
            cache.get(&doc, &attribute, true).unwrap().as_ref(),
            &[7.0, 8.0]
        );
    }

    /// The prepared scorer must return the reference distance's exact bits for ordinary,
    /// zero, denormal, huge, and mismatched-length vectors, for both metrics.
    #[test]
    fn prepared_scorer_is_bit_identical_to_the_reference_distance() {
        let cache = VectorCache::new(8 << 20, crate::read_cache::Fence::default());
        let attribute: Arc<str> = "vector".into();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
        };
        for dims in [1usize, 3, 15, 16, 17, 64, 100, 1024] {
            let shaped = |scale: f32, zero: bool, next: &mut dyn FnMut() -> f32| -> Vec<f32> {
                (0..dims)
                    .map(|_| if zero { 0.0 } else { next() * scale })
                    .collect()
            };
            let mut vectors = vec![];
            for (scale, zero) in [
                (1.0, false),
                (1.0, true),
                (f32::MAX, false),
                (f32::from_bits(1), false),
                (1e-20, false),
                (3e19, false),
            ] {
                for _ in 0..4 {
                    vectors.push(shaped(scale, zero, &mut next));
                }
            }
            vectors.push(vec![1.0; dims + 1]);
            for metric in [
                DistanceMetric::CosineDistance,
                DistanceMetric::EuclideanSquared,
            ] {
                for query in vectors.iter().filter(|q| q.len() == dims) {
                    let scorer = Scorer::new(metric, query);
                    for candidate in &vectors {
                        if candidate.len() != dims {
                            continue;
                        }
                        let doc: Arc<Document> = Arc::new(
                            serde_json::from_value(json!({"id":1,"vector":candidate})).unwrap(),
                        );
                        let values = cache.get(&doc, &attribute, true).unwrap();
                        let expected = crate::query::distance(candidate, query, metric);
                        let got = scorer.distance(&values);
                        assert_eq!(got.to_bits(), expected.to_bits(), "{metric:?} d={dims}");
                    }
                }
            }
        }
    }

    /// The screen's bound never exceeds the exact distance, for ordinary vectors, vectors with a
    /// few huge coordinates, sparse and nearly duplicate vectors, tiny and large magnitudes.
    #[test]
    fn screen_lower_bound_never_exceeds_the_exact_distance() {
        let attribute: Arc<str> = "vector".into();
        let cache = VectorCache::new(64 << 20, crate::read_cache::Fence::default());
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
        };
        let mut checked = 0;
        for dims in [2usize, 7, 16, 64, 300, 1024, 4096] {
            let shaped = |kind: usize, next: &mut dyn FnMut() -> f32| -> Vec<f32> {
                (0..dims)
                    .map(|i| match kind {
                        0 => next(),
                        1 => next() * 1e-6,
                        2 => next() * 1e6,
                        3 => {
                            if i % 97 == 0 {
                                next() * 1000.
                            } else {
                                next() * 0.01
                            }
                        }
                        4 => {
                            if i % 13 == 0 {
                                next()
                            } else {
                                0.0
                            }
                        }
                        _ => 1.0 + next() * 1e-3,
                    })
                    .collect()
            };
            let queries: Vec<Vec<f32>> = (0..6).map(|k| shaped(k, &mut next)).collect();
            for q in &queries {
                let scorer = Scorer::new(DistanceMetric::CosineDistance, q);
                for kind in 0..6 {
                    for _ in 0..8 {
                        let mut v = shaped(kind, &mut next);
                        if kind == 5 {
                            // A nearly duplicate vector, so the distance is nearly zero.
                            v = q.iter().map(|x| x + next() * 1e-4 * x.abs()).collect();
                        }
                        let doc: Arc<Document> =
                            Arc::new(serde_json::from_value(json!({"id":1,"vector":v})).unwrap());
                        let Values::Resident(p) = cache.get(&doc, &attribute, true).unwrap() else {
                            unreachable!()
                        };
                        let exact = scorer.resident(&p);
                        if let (Some(query), Some(row)) = (scorer.screen(), Screen::new(&v)) {
                            let bound =
                                query.lower_bound(&row.codes, row.scale, row.norm, row.error);
                            assert!(
                                bound <= exact,
                                "d={dims} kind={kind}: bound {bound} above exact {exact}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 1000, "the screen declined too much: {checked}");
    }

    /// Proof-style check for the Euclidean screen: it never excludes a row whose exact distance is
    /// the current `k`th (`worst` equal to the exact `f32` distance), across magnitudes, norm gaps,
    /// duplicates, and near duplicates, and it does exclude rows far past `worst`.
    #[test]
    fn euclidean_screen_never_excludes_a_row_at_its_exact_distance() {
        let attribute: Arc<str> = "vector".into();
        let cache = VectorCache::new(64 << 20, crate::read_cache::Fence::default());
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
        };
        let (mut checked, mut pruned) = (0, 0);
        for dims in [1usize, 2, 7, 16, 64, 300, 1024, 4096] {
            let shaped = |kind: usize, next: &mut dyn FnMut() -> f32| -> Vec<f32> {
                (0..dims)
                    .map(|i| match kind {
                        0 => next(),
                        1 => next() * 1e-6,
                        2 => next() * 1e6,
                        3 => {
                            if i % 97 == 0 {
                                next() * 1000.
                            } else {
                                next() * 0.01
                            }
                        }
                        4 => {
                            if i % 13 == 0 {
                                next()
                            } else {
                                0.0
                            }
                        }
                        5 => next() * 1e15,
                        6 => next() * 1e-15,
                        _ => 1.0 + next() * 1e-3,
                    })
                    .collect()
            };
            let queries: Vec<Vec<f32>> = (0..8).map(|k| shaped(k, &mut next)).collect();
            for q in &queries {
                let scorer = Scorer::new(DistanceMetric::EuclideanSquared, q);
                let Some(query) = scorer.screen() else {
                    continue;
                };
                for kind in 0..8 {
                    for round in 0..8 {
                        let mut v = shaped(kind, &mut next);
                        if kind == 7 || round == 0 {
                            // A duplicate, or nearly one, so the distance is near zero.
                            let wobble = if round == 0 { 0.0 } else { 1e-4 };
                            v = q.iter().map(|x| x + next() * wobble * x.abs()).collect();
                        } else if round == 1 {
                            // Same direction, another norm: only the norm gap tells them apart.
                            let factor = 10f32.powf(next() * 3.);
                            v = q.iter().map(|x| x * factor).collect();
                        }
                        let doc: Arc<Document> =
                            Arc::new(serde_json::from_value(json!({"id":1,"vector":v})).unwrap());
                        let Values::Resident(p) = cache.get(&doc, &attribute, true).unwrap() else {
                            unreachable!()
                        };
                        let exact = scorer.resident(&p);
                        let Some(row) = Screen::new(&v) else {
                            continue;
                        };
                        assert!(
                            !query.excludes(&row.codes, row.scale, row.norm, row.error, exact),
                            "d={dims} kind={kind} round={round}: excluded a row at its own distance {exact}"
                        );
                        // Slightly below `worst` too: a bound within the kernel's rounding of the
                        // exact distance must not cross it either.
                        assert!(
                            !query.excludes(
                                &row.codes,
                                row.scale,
                                row.norm,
                                row.error,
                                exact * (1. + 1e-3)
                            ),
                            "d={dims} kind={kind} round={round}: excluded a row nearer than worst"
                        );
                        checked += 1;
                        pruned += u32::from(query.excludes(
                            &row.codes,
                            row.scale,
                            row.norm,
                            row.error,
                            exact / 4.,
                        ));
                    }
                }
            }
        }
        assert!(checked > 1000, "the screen declined too much: {checked}");
        assert!(pruned > 0, "the screen never excluded anything");
    }

    /// An Euclidean screened scan equals the unscreened one bit for bit on awkward data: rows of
    /// wildly different norms, duplicates, zero vectors, huge and tiny magnitudes, a `k` above the
    /// row count, a seeded bound, and a filter.
    #[tokio::test]
    async fn euclidean_screened_scan_equals_the_exact_scan_on_awkward_data() {
        use crate::indexed::{HitKey, offer, score_tail};
        let cache = VectorCache::new(256 << 20, crate::read_cache::Fence::default());
        let mut seed = 0x5851_f42d_4c95_7f2du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
        };
        let dims = 64;
        let filter = bf_types::Filter::parse(json!(["n", "Gt", 3])).unwrap();
        for rows in [40usize, 5000] {
            let mut state = crate::NamespaceState {
                metric: DistanceMetric::EuclideanSquared,
                ..Default::default()
            };
            let query: Vec<f32> = (0..dims).map(|_| next()).collect();
            for id in 0..rows as u64 {
                let factor = 10f32.powf(next() * 3.);
                let v: Vec<f32> = match id % 11 {
                    0 => query.iter().map(|x| x + next() * 0.1).collect(),
                    1 => query.clone(),
                    2 => vec![0.0; dims],
                    3 => (0..dims).map(|_| next() * 1e15).collect(),
                    4 => (0..dims).map(|_| next() * 1e-15).collect(),
                    5 => query.iter().map(|x| x * factor).collect(),
                    _ => (0..dims).map(|_| next() * factor).collect(),
                };
                state.docs.insert(
                    bf_types::Id::Uint(id),
                    Arc::new(
                        serde_json::from_value(json!({"id":id,"n":id % 9,"vector":v})).unwrap(),
                    ),
                );
            }
            for k in [1usize, 10, 100, rows + 5] {
                for (seeded, filtered) in [(false, false), (true, false), (false, true)] {
                    let run = async |screened: bool| {
                        let mut heap: std::collections::BinaryHeap<HitKey> = Default::default();
                        if seeded {
                            for i in 0..k.min(20) as u64 {
                                offer(
                                    &mut heap,
                                    &bf_types::Id::Uint(1_000_000 + i),
                                    0.5 + i as f64 * 0.1,
                                    false,
                                    k,
                                );
                            }
                        }
                        score_tail(
                            &state,
                            filtered.then_some(&filter),
                            "vector",
                            &query,
                            false,
                            k,
                            screened.then_some((&cache, true)),
                            &mut heap,
                            &mut Default::default(),
                        )
                        .await
                        .unwrap();
                        let mut out: Vec<_> = heap.into_vec();
                        out.sort_unstable();
                        out.into_iter()
                            .map(|hit| (hit.id, hit.score.to_bits()))
                            .collect::<Vec<_>>()
                    };
                    let before = SCREENED_OUT.load(std::sync::atomic::Ordering::Relaxed);
                    let screened = run(true).await;
                    let skipped = SCREENED_OUT.load(std::sync::atomic::Ordering::Relaxed) - before;
                    assert_eq!(
                        screened,
                        run(false).await,
                        "rows {rows} k {k} seeded {seeded} filtered {filtered}"
                    );
                    if rows == 5000 && k <= 10 && !filtered {
                        assert!(skipped > rows as u64 / 2, "skipped only {skipped}");
                    }
                }
            }
        }
    }

    /// A screened scan of a tail returns exactly the rows and distance bits of an unscreened one,
    /// in the serial and the parallel branch, with a seeded bound, and it skips most rows.
    #[tokio::test]
    async fn screened_tail_scan_returns_the_same_top_k_as_the_exact_scan() {
        use crate::indexed::{HitKey, offer, score_tail};
        let attribute = "vector";
        let cache = VectorCache::new(256 << 20, crate::read_cache::Fence::default());
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
        };
        let dims = 96;
        // The large case spans four 2,048-row screened chunks.
        for rows in [300usize, 7000] {
            let mut state = crate::NamespaceState {
                metric: DistanceMetric::CosineDistance,
                ..Default::default()
            };
            let query: Vec<f32> = (0..dims).map(|_| next()).collect();
            for id in 0..rows as u64 {
                // A fifth of the rows lie close to the query, with ties among copies.
                let v: Vec<f32> = if id % 5 == 0 {
                    query.iter().map(|x| x + next() * 0.2).collect()
                } else if id % 50 == 1 {
                    query.clone()
                } else {
                    (0..dims).map(|_| next()).collect()
                };
                state.docs.insert(
                    bf_types::Id::Uint(id),
                    Arc::new(serde_json::from_value(json!({"id":id,"vector":v})).unwrap()),
                );
            }
            for k in [1usize, 10, 100] {
                for seeded in [false, true] {
                    let run = async |screened: bool| {
                        let mut heap: std::collections::BinaryHeap<HitKey> = Default::default();
                        if seeded {
                            // Rows from "the index", some better than any tail row.
                            for i in 0..k as u64 {
                                offer(
                                    &mut heap,
                                    &bf_types::Id::Uint(1_000_000 + i),
                                    0.05 + i as f64 * 0.01,
                                    false,
                                    k,
                                );
                            }
                        }
                        score_tail(
                            &state,
                            None,
                            attribute,
                            &query,
                            false,
                            k,
                            screened.then_some((&cache, true)),
                            &mut heap,
                            &mut Default::default(),
                        )
                        .await
                        .unwrap();
                        let mut out: Vec<_> = heap.into_vec();
                        out.sort_unstable();
                        out.into_iter()
                            .map(|hit| (hit.id, hit.score.to_bits()))
                            .collect::<Vec<_>>()
                    };
                    let before = SCREENED_OUT.load(std::sync::atomic::Ordering::Relaxed);
                    let screened = run(true).await;
                    let skipped = SCREENED_OUT.load(std::sync::atomic::Ordering::Relaxed) - before;
                    assert_eq!(
                        screened,
                        run(false).await,
                        "rows {rows} k {k} seeded {seeded}"
                    );
                    if rows == 7000 && k <= 10 {
                        assert!(
                            skipped > rows as u64 / 2,
                            "skipped only {skipped} of {rows}"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn same_version_screen_cannot_exclude_a_replaced_document() {
        use crate::{NamespaceState, OrdMapExt};
        let attribute: Arc<str> = "vector".into();
        let cache = VectorCache::new(1 << 20, crate::read_cache::Fence::default());
        let mut state = NamespaceState {
            seq: 4,
            indexed_through: 1,
            docs: crate::shared(
                serde_json::from_value::<Vec<Document>>(json!([
                    {"id":0,"vector":[1.0,1.0]},
                    {"id":1,"vector":[-1.0,0.0]}
                ]))
                .unwrap()
                .into_iter()
                .enumerate()
                .map(|(id, doc)| (bf_types::Id::Uint(id as u64), doc))
                .collect(),
            ),
            ..Default::default()
        };
        let prepare = async |state: &NamespaceState| {
            cache
                .block(state, &attribute, 2, Layout::Screen, false)
                .await
                .unwrap()
        };
        let original = prepare(&state).await;
        let query = [1.0, 0.0];
        let screen = Screen::new(&query).unwrap();
        assert!(original.excludes(1, state.docs.values().next_back().unwrap(), &screen, 0.3));
        state.docs.each_value_mut(|doc| {
            if doc["id"] == 1 {
                Arc::make_mut(doc).insert("vector".into(), json!(query));
            }
        });
        assert!(Arc::ptr_eq(&original, &prepare(&state).await));
        let top = async |cache| {
            let mut heap = Default::default();
            crate::indexed::score_tail(
                &state,
                None,
                &attribute,
                &query,
                false,
                1,
                cache,
                &mut heap,
                &mut Default::default(),
            )
            .await
            .unwrap();
            let winner = heap.pop().unwrap();
            (winner.id, winner.score.to_bits())
        };
        let exact = top(None).await;
        assert_eq!(exact, (bf_types::Id::Uint(1), 0f64.to_bits()));
        assert_eq!(top(Some((&cache, true))).await, exact);
    }

    #[tokio::test]
    async fn same_version_query_waits_for_screen_publication() {
        let attribute: Arc<str> = "vector".into();
        let cache = VectorCache::new(1 << 20, crate::read_cache::Fence::default());
        let mut state = crate::NamespaceState::default();
        state.docs.insert(
            bf_types::Id::Uint(0),
            Arc::new(serde_json::from_value(json!({"id":0,"vector":[1.0,0.0]})).unwrap()),
        );
        let prepare = || cache.block(&state, &attribute, 2, Layout::Screen, false);
        let original = prepare().await.unwrap();
        let slot = cache
            .slot(&state.tail_identity, &attribute, 2, Layout::Screen)
            .unwrap();
        let mut latest = slot.latest.lock().await;
        // Pause publication at the point where the builder owns the slot.
        *latest = None;
        let mut second = std::pin::pin!(prepare());
        assert!(futures::poll!(second.as_mut()).is_pending());
        *latest = Some(original.clone());
        drop(latest);
        assert!(Arc::ptr_eq(&original, &second.await.unwrap()));
    }

    #[tokio::test]
    async fn overwrite_replaces_mostly_dead_slabs_and_preserves_coverage() {
        use bf_types::Id;
        let attribute: Arc<str> = "vector".into();
        let cache = VectorCache::new(1 << 20, crate::read_cache::Fence::default());
        let mut state = crate::NamespaceState::default();
        let prepare = async |state: &crate::NamespaceState| {
            cache
                .block(state, &attribute, 64, Layout::Screen, false)
                .await
                .unwrap()
        };
        let doc = |id, value| {
            Arc::new(serde_json::from_value(json!({"id":id,"vector":vec![value;64]})).unwrap())
        };
        for id in 0..SLAB_ROWS as u64 {
            state.docs.insert(Id::Uint(id), doc(id, 1.0));
        }
        let mut block = prepare(&state).await;
        let pristine = cache.budget.used.load(Ordering::Relaxed);
        for version in 1..=8 {
            let previous = Arc::downgrade(&block.slabs[0]);
            drop(block);
            state.seq = version;
            // Rotate the overwrite so some original live rows remain in each published snapshot.
            for i in 0..SLAB_ROWS as u64 * 3 / 4 {
                let id = (version * 997 + i) % SLAB_ROWS as u64;
                state
                    .docs
                    .insert(Id::Uint(id), doc(id, version as f32 + 1.0));
            }
            block = prepare(&state).await;
            assert!(previous.upgrade().is_none());
            assert!(block.positions.iter().all(Option::is_some));
            assert_eq!(cache.budget.used.load(Ordering::Relaxed), pristine);
        }
    }

    #[tokio::test]
    async fn budget_pressure_does_not_evict_slots_that_cannot_release_bytes() {
        let attribute: Arc<str> = "vector".into();
        let cache = VectorCache::new(1 << 16, crate::read_cache::Fence::default());
        let mut state = crate::NamespaceState::default();
        state.docs.insert(
            bf_types::Id::Uint(0),
            Arc::new(serde_json::from_value(json!({"id":0,"vector":[1.0,0.0]})).unwrap()),
        );
        let mut held = Vec::new();
        for _ in 0..3 {
            state.tail_identity = Arc::new(());
            held.push(
                cache
                    .block(&state, &attribute, 2, Layout::Screen, false)
                    .await
                    .unwrap(),
            );
        }
        let limit = cache.budget.limit as usize;
        assert!(cache.reserve(limit).is_none());
        assert_eq!(cache.slots.lock().unwrap().len(), 3);
        drop(held);
        assert!(cache.reserve(limit).is_some());
        assert!(cache.slots.lock().unwrap().is_empty());
    }

    #[test]
    fn byte_budget_zero_budget_and_nonadmitting_reads() {
        let attribute: Arc<str> = "vector".into();
        let cache = VectorCache::new(64 * 1024, crate::read_cache::Fence::default());
        assert!(cache.fits(3, 1024, 6));
        assert!(!cache.fits(100, 1024, 6));
        let docs: Vec<Arc<Document>> = (0..1000)
            .map(|id| {
                Arc::new(serde_json::from_value(json!({"id":id,"vector":[1.0,2.0]})).unwrap())
            })
            .collect();
        for doc in &docs {
            cache.get(doc, &attribute, true).unwrap();
        }
        assert!(cache.cache.resident_bytes() <= 64 * 1024);
        cache.clear();
        assert_eq!(cache.cache.resident_bytes(), 0);
        cache.get(&docs[0], &attribute, false).unwrap();
        assert_eq!(cache.cache.resident_bytes(), 0);
        let disabled = VectorCache::new(0, crate::read_cache::Fence::default());
        disabled.get(&docs[0], &attribute, true).unwrap();
        assert_eq!(disabled.cache.resident_bytes(), 0);
    }

    #[tokio::test]
    async fn blocks_and_cached_vectors_stay_within_one_budget() {
        use bf_types::Id;
        let attribute: Arc<str> = "vector".into();
        let budget = 256 * 1024u64;
        let cache = VectorCache::new(budget, crate::read_cache::Fence::default());
        let doc = |id| {
            Arc::new(serde_json::from_value(json!({"id":id,"vector":vec![1.0f32;64]})).unwrap())
        };
        let check = || {
            let charged = cache.budget.used.load(Ordering::Relaxed);
            assert!(charged + cache.cache.resident_bytes() <= budget);
        };
        let mut state = crate::NamespaceState::default();
        for id in (0..800).step_by(2) {
            let row = doc(id);
            cache.get(&row, &attribute, true).unwrap();
            state.docs.insert(Id::Uint(id), row);
        }
        let before = cache
            .block(&state, &attribute, 64, Layout::Screen, false)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(
            &before,
            &cache
                .block(&state, &attribute, 64, Layout::Screen, false)
                .await
                .unwrap()
        ));
        // A checkpoint drops an ID, and the following write inserts between existing IDs
        // and replaces a document. Only the new allocations need new codes.
        state.indexed_through += 1;
        state.seq += 2;
        state.docs.remove(&Id::Uint(0));
        state.docs.insert(Id::Uint(3), doc(3));
        state.docs.insert(Id::Uint(4), doc(4));
        let after = cache
            .block(&state, &attribute, 64, Layout::Screen, false)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&before.slabs[0], &after.slabs[0]));
        assert_eq!(after.slabs[1].sources.len(), 2);
        check();
        // Other namespaces put the first slot under pressure while both queries still hold it.
        for salt in 0..40 {
            let mut other = crate::NamespaceState::default();
            for id in 0..1000 {
                other.docs.insert(Id::Uint(id), doc(id + salt * 1000));
            }
            cache
                .block(&other, &attribute, 64, Layout::Screen, false)
                .await;
            check();
        }
        cache.clear();
        assert!(cache.budget.used.load(Ordering::Relaxed) > 0);
        drop(before);
        drop(after);
        assert_eq!(cache.budget.used.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn a_tail_larger_than_the_screen_budget_scores_its_uncached_suffix() {
        use bf_types::Id;
        let attribute: Arc<str> = "vector".into();
        let cache = VectorCache::new(4 << 10, crate::read_cache::Fence::default());
        let mut state = crate::NamespaceState {
            metric: DistanceMetric::CosineDistance,
            ..Default::default()
        };
        let query = vec![1.0f32; 64];
        for id in 0..32 {
            let value = if id == 31 { 1.0f32 } else { -1.0 };
            state.docs.insert(
                Id::Uint(id),
                Arc::new(serde_json::from_value(json!({"id":id,"vector":vec![value;64]})).unwrap()),
            );
        }
        let block = cache
            .block(&state, &attribute, query.len(), Layout::Screen, false)
            .await
            .unwrap();
        assert!(block.positions.len() < state.docs.len());
        assert!(block.positions.iter().any(Option::is_some));
        let mut heap = Default::default();
        crate::indexed::score_tail(
            &state,
            None,
            &attribute,
            &query,
            false,
            1,
            Some((&cache, true)),
            &mut heap,
            &mut Default::default(),
        )
        .await
        .unwrap();
        let hit = heap.pop().unwrap();
        assert_eq!(hit.id, Id::Uint(31));
        assert_eq!(hit.score.to_bits(), 0);
    }

    #[tokio::test]
    async fn tail_top_k_preserves_ties_zeros_missing_vectors_and_diversification() {
        use crate::*;
        for metric in [
            DistanceMetric::CosineDistance,
            DistanceMetric::EuclideanSquared,
        ] {
            let store = Storage::open(&bf_storage::StorageConfig {
                url: "memory://".into(),
                ..Default::default()
            })
            .await
            .unwrap();
            let config = EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                ..Default::default()
            };
            let engine = Engine::with_config(store.clone(), config.clone());
            let rows: Vec<_> = (0..96)
                .map(|id| {
                    let mut doc = json!({"id":format!("row{id:03}"),"group":id%4});
                    doc["vector"] = if id % 3 == 0 {
                        json!([0.0, 0.0, 0.0])
                    } else {
                        json!([1.0, 0.0, 0.0])
                    };
                    doc
                })
                .collect();
            engine.write("tail",serde_json::from_value(json!({"distance_metric":metric,"schema":{"vector":{"type":"[3]f16"}},"upsert_rows":rows})).unwrap()).await.unwrap();
            let (mut state, _) = engine.snapshot("tail", &Consistency::Strong).await.unwrap();
            // Historical rows can lack a vector attribute introduced after their write.
            let mut i = 0;
            state.docs.each_value_mut(|doc| {
                if i % 5 == 0 {
                    Arc::make_mut(doc).remove("vector");
                }
                i += 1;
            });
            let context = read_cache::ReadContext::new(engine.0.read_cache.clone());
            read_cache::scope(context, async {
                for vector in [json!([1.0, 0.0, 0.0]), json!([0.0, 0.0, 0.0])] {
                    for limit in [
                        json!({"total":9}),
                        json!({"total":9,"per":{"attributes":["group"],"limit":3}}),
                    ] {
                        let request: QueryRequest = serde_json::from_value(
                            json!({"rank_by":["vector","ANN",vector],"limit":limit,"offset":4,
                            "include_attributes":true,"filters":["group","In",[0,1,2]]}),
                        )
                        .unwrap();
                        let expected = query::execute(&state, &request).unwrap().result.rows;
                        for _ in 0..2 {
                            let got = indexed::execute(&store, &state, &request, &config, false)
                                .await
                                .unwrap()
                                .result
                                .rows;
                            assert_eq!(got, expected, "{metric:?}, {request:?}");
                        }
                    }
                }
            })
            .await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn strong_queries_see_acknowledged_local_and_remote_tail_writes() {
        use crate::*;
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let config = EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            ..Default::default()
        };
        let reader = Engine::with_config(store.clone(), config.clone());
        let peer = Engine::with_config(store, config);
        let target = vec![1.0; 64];
        let other = vec![-1.0; 64];
        reader
            .write(
                "tail",
                serde_json::from_value(json!({
                    "schema":{"vector":{"type":"[64]f16"},"version":{"type":"uint"}},
                    "distance_metric":"cosine_distance",
                    "upsert_rows":(0..2050).map(|id| json!({"id":id,"vector":other})).collect::<Vec<_>>()
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        let query: QueryRequest = serde_json::from_value(json!({
            "rank_by":["vector","ANN",target],
            "top_k":1,
            "include_attributes":["version"],
            "consistency":{"level":"strong"}
        }))
        .unwrap();
        reader.query("tail", query.clone()).await.unwrap();
        for (version, writer) in [&reader, &peer, &reader, &peer].into_iter().enumerate() {
            writer
                .write(
                    "tail",
                    serde_json::from_value(json!({
                        "upsert_rows":[{"id":2049,"version":version,"vector":target}]
                    }))
                    .unwrap(),
                )
                .await
                .unwrap();
            let response = reader.query("tail", query.clone()).await.unwrap();
            let rows = response.result.rows.unwrap();
            assert_eq!(rows[0]["id"], 2049);
            assert_eq!(rows[0]["version"], version);
            assert_eq!(rows[0]["$dist"].as_f64().unwrap().to_bits(), 0);
        }
    }

    /// A prepared block is shared by queries on one snapshot, and its slabs survive changes. After
    /// every kind of tail change (overwrite, delete, patch, schema-less new row), vector,
    /// filtered, `top_k` 10, and `top_k` 100 queries return the reference's ordered IDs and
    /// exact distance values, for both metrics and both storage types.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prepared_block_matches_the_reference_across_tail_changes() {
        use crate::*;
        for metric in [
            DistanceMetric::CosineDistance,
            DistanceMetric::EuclideanSquared,
        ] {
            for dtype in ["[64]f32", "[64]f16"] {
                let store = Storage::open(&bf_storage::StorageConfig {
                    url: "memory://".into(),
                    ..Default::default()
                })
                .await
                .unwrap();
                let config = EngineConfig {
                    indexing: false,
                    recall_sample_rate: 0.0,
                    ..Default::default()
                };
                let engine = Engine::with_config(store.clone(), config.clone());
                let row = |id: u64, step: u64| {
                    let mut vector: Vec<f32> = (0..64)
                        .map(|d| ((id * 31 + d * 7 + step * 13) % 97) as f32 / 97.0 - 0.4)
                        .collect();
                    if id.is_multiple_of(41) {
                        vector = vec![0.0; 64];
                    }
                    json!({"id":id,"group":id % 5,"vector":vector})
                };
                engine
                    .write(
                        "tail",
                        serde_json::from_value(
                            json!({"distance_metric":metric,"schema":{"vector":{"type":dtype}},
                    "upsert_rows":(0..2300).map(|id| row(id, 0)).collect::<Vec<_>>()}),
                        )
                        .unwrap(),
                    )
                    .await
                    .unwrap();
                for step in 0..4u64 {
                    if step > 0 {
                        engine.write("tail", serde_json::from_value(json!({
                            "upsert_rows":(0..40).map(|i| row(step * 100 + i * 3, step)).chain([row(5000 + step, step)]).collect::<Vec<_>>(),
                            "deletes":[step * 7, step * 7 + 1],
                            "patch_rows":[{"id":step * 11 + 2,"group":9}]})).unwrap()).await.unwrap();
                    }
                    let (state, _) = engine.snapshot("tail", &Consistency::Strong).await.unwrap();
                    let context = read_cache::ReadContext::new(engine.0.read_cache.clone());
                    read_cache::scope(context, async {
                        for query in [json!([0.9, 0.1, 0.2]), json!(row(77, 0)["vector"]), json!(vec![0.0f32; 64])] {
                            let query = if query.as_array().unwrap().len() == 3 { json!((0..64).map(|d| (d % 3) as f32 * 0.3 + 0.1).collect::<Vec<f32>>()) } else { query };
                            for total in [10, 100] {
                                for filters in [None, Some(json!(["group", "In", [0, 1, 2]]))] {
                                    let mut body = json!({"rank_by":["vector","ANN",query],"limit":{"total":total},"include_attributes":["group"]});
                                    if let Some(f) = filters { body["filters"] = f; }
                                    let request: QueryRequest = serde_json::from_value(body).unwrap();
                                    let expected = query::execute(&state, &request).unwrap().result.rows;
                                    for _ in 0..2 {
                                        let got = indexed::execute(&store, &state, &request, &config, false).await.unwrap().result.rows;
                                        assert_eq!(got, expected, "{metric:?} {dtype} step {step} top_k {total}");
                                    }
                                }
                            }
                        }
                    }).await;
                }
            }
        }
    }

    /// How long the concurrent tail test may go without finishing one consistency point.
    const STALL_WINDOW: std::time::Duration = std::time::Duration::from_secs(120);

    /// Score the optimized and exhaustive plans from exactly the same captured snapshot
    /// while a writer replaces, patches, and deletes rows and an indexer publishes segments.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_tail_queries_equal_the_same_snapshot_reference() {
        use crate::*;
        // The writer and the evaluators step in lock-step over channels, so the test needs no
        // timing. Only a stall (no consistency point evaluated for a whole window) fails it: a
        // total wall-clock cap failed it whenever a loaded host was merely slow.
        let progress = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let body = async {
            for metric in [
                DistanceMetric::CosineDistance,
                DistanceMetric::EuclideanSquared,
            ] {
                for (dimensions, count, updates, rounds) in [(17, 192, 8, 32), (65, 4096, 2304, 8)]
                {
                    for dtype in [format!("[{dimensions}]f32"), format!("[{dimensions}]f16")] {
                        let store = Storage::open(&bf_storage::StorageConfig {
                            url: "memory://".into(),
                            ..Default::default()
                        })
                        .await
                        .unwrap();
                        let config = EngineConfig {
                            indexing: false,
                            recall_sample_rate: 0.0,
                            lease_duration: std::time::Duration::ZERO,
                            ..Default::default()
                        };
                        let engine = Engine::with_config(store.clone(), config.clone());
                        let row = move |id: u64, step: u64| {
                            json!({"id":id,"group":id%4,"version":step,
                            "vector":(0..dimensions).map(|d| match d { 0=>1.0, 1=>((id%17) as f32+1.0+step as f32/97.0)/16.0, _=>d as f32*0.001 }).collect::<Vec<_>>()})
                        };
                        engine.write("tail", serde_json::from_value(json!({"schema":{"vector":{"type":dtype}},"distance_metric":metric,
                            "upsert_rows":(0..count).map(|id|row(id,0)).collect::<Vec<_>>() })).unwrap()).await.unwrap();
                        engine.index_namespace("tail", true).await.unwrap();
                        let writer = engine.clone();
                        let (ready, mut steps) = tokio::sync::mpsc::channel(1);
                        let proceed = Arc::new(tokio::sync::Notify::new());
                        let next = proceed.clone();
                        let task = tokio::spawn(async move {
                            for step in 1..=rounds {
                                writer.write("tail",serde_json::from_value(json!({
                                    "upsert_rows":(0..updates).map(|i|row((step*11+i)%(count-64), step)).collect::<Vec<_>>(),
                                    "deletes":[count-64+step%32],
                                    "patch_rows":[{"id":count-32+step%32,"version":step+100}]
                                })).unwrap()).await.unwrap();
                                if step % 5 == 0 {
                                    writer.index_namespace("tail", true).await.unwrap();
                                }
                                ready.send(step).await.unwrap();
                                next.notified().await;
                            }
                        });
                        let context = read_cache::ReadContext::new(engine.0.read_cache.clone());
                        read_cache::scope(context, async {
                            for round in 0..rounds {
                                steps.recv().await.expect("writer committed this consistency point");
                                let (state, _) = engine.snapshot("tail", &Consistency::Strong).await.unwrap();
                                // The next write/index publication runs while both evaluators use
                                // this captured consistency point. No timing assumptions are needed.
                                proceed.notify_one();
                                let full = snapshot::materialize(&store, &state).await.unwrap();
                                let vector: Vec<f32> = (0..dimensions).map(|d| if d==0 {1.0}else{0.0}).collect();
                                let request: QueryRequest = serde_json::from_value(json!({
                                    "rank_by":["vector","ANN",vector],"top_k":9,"offset":3,
                                    "include_attributes":["version","group","vector"],
                                    "filters":match round%3 {0=>json!(["group","In",[0,2]]),1=>json!(["id","Gte",0]),_=>serde_json::Value::Null}
                                })).unwrap();
                                let got = indexed::execute(&store,&state,&request,&config,true).await.unwrap().result.rows.unwrap();
                                let expected = query::execute(&full,&request).unwrap().result.rows.unwrap();
                                assert_eq!(got.iter().map(|d|&d["id"]).collect::<Vec<_>>(),expected.iter().map(|d|&d["id"]).collect::<Vec<_>>(),"{dtype}, {metric:?}, seq={}",state.seq);
                                for (mut actual,mut reference) in got.into_iter().zip(expected) {
                                    let a=actual.remove("$dist").unwrap().as_f64().unwrap();
                                    let b=reference.remove("$dist").unwrap().as_f64().unwrap();
                                    assert!((a-b).abs()<=1e-5*b.abs().max(1.0));
                                    assert_eq!(actual,reference);
                                }
                                tokio::task::yield_now().await;
                                progress.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }).await;
                        task.await.unwrap();
                    }
                }
            }
        };
        let stalled = async {
            let mut seen = u64::MAX;
            loop {
                tokio::time::sleep(STALL_WINDOW).await;
                let now = progress.load(std::sync::atomic::Ordering::Relaxed);
                if now == seen {
                    return;
                }
                seen = now;
            }
        };
        tokio::select! {
            () = body => {}
            () = stalled => panic!("no consistency point was evaluated for {STALL_WINDOW:?}: the writer and the evaluators are stuck"),
        }
    }
}
