//! The typed query path: a plain approximate vector query that the resident warm graph serves,
//! answered from the graph's `(row, distance)` hits straight into the response's bytes, with no
//! `Document`, per-row attribute map, or second pass of the general result evaluator. It
//! is an exact shortcut: whenever any condition of the general path is not plainly met,
//! [`Engine::query_ids_or_ticket`] declines and the caller runs [`Engine::query_declined`], which
//! produces the same answer by the long way (the tests compare the two byte for byte).
//!
//! **Which shapes it takes.** An approximate vector `rank_by` with `top_k` from 1 to 256, no
//! `limit`, `offset`, `exclude_attributes`, `compute_attributes`, `aggregate_by`, `group_by`,
//! `queries`, `rerank_by`, `distance_metric`, or unknown fields, and
//! - `filters`: none, or any filter (one tier of the namespace's graph answers it, by the code
//!   scan or the post-filter walk, from the allowed rows the general path computes and caches);
//! - `include_attributes`: none, `false`, or at most [`MAX_COLUMNS`] distinct names, each `id` or a
//!   non-vector column of the schema. `true`, a vector column, and a name the schema lacks (the
//!   general path reports it) take the general path.
//!
//! A query with no filter and no attribute but `id` answers from the graph's resident ID table
//! (several tiers and small uncovered segments included). Every other taken shape needs a single
//! tier covering every segment, and hydrates the `k` winners' attributes from the decoded column
//! blocks the general path shares. Any winner that comes from the unindexed tail declines.
use crate::{Engine, NamespaceState, lineage, query_worker, storage_error, warm_graph};
use bf_types::{
    ApiError, Consistency, DistanceMetric, Filter, Id, IdRef, IncludeAttributes, QueryPerformance,
    QueryRequest, RankBy,
};
use std::{
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

/// The answer of [`Engine::query_ids_or_ticket`]: the rows and the measured performance. Write it with
/// [`IdsAnswer::write_json`].
pub struct IdsAnswer {
    pub(crate) rows: Rows,
    pub(crate) performance: QueryPerformance,
}
/// What a strong typed query's WAL probe found, kept when the typed search then declines so the
/// general path does not probe the same slot again. It is consumed by exactly one function,
/// [`Engine::fresh_state`] (reached from [`Engine::query_declined`]).
///
/// **Linearizability.** A strong answer must reflect every write acknowledged before the query
/// arrived. A write is acknowledged only after its WAL slot exists, so such a write is either in
/// the state already (the state's `seq` covers it) or sits in slot `seq + 1`, or a later slot,
/// which can only exist if slot `seq + 1` does (slots are appended in order). The ticket records
/// that the probe of slot `seq + 1` found it missing, and that the probe was *called* at
/// `probed_at` (the probe sharing in `wal_probe` starts a probe only after the caller joined, so a
/// probe's `Missing` holds for every instant after the call). Therefore at `probed_at` no
/// acknowledged write was missing from the state of `seq`.
///
/// **Contract.** The ticket answers for the request that received it and no other: the handler
/// takes its own `arrival` instant before calling [`Engine::query_ids_or_ticket`], and hands the
/// same instant, with the ticket by value, to [`Engine::query_declined`], which accepts the ticket
/// only when `probed_at >= arrival`. A ticket is not `Clone`, so one request cannot spend it twice,
/// and a ticket kept from an earlier request fails the arrival check: a write acknowledged
/// between that request's probe and this one's arrival would otherwise be missed. The consumer
/// also accepts the ticket only when the key is the slot it would
/// probe itself, the namespace handle is the same incarnation (same handle and `created_at`, so
/// a deleted and recreated namespace never matches), and the published state still has the
/// same `seq` and `manifest_seq` (a state that moved is re-probed from scratch). Any failure
/// means the consumer probes as before.
pub struct DeclineTicket {
    handle: Arc<crate::Handle>,
    created_at: chrono::DateTime<chrono::Utc>,
    key: Arc<str>,
    probed_at: Instant,
    seq: u64,
    manifest_seq: u64,
}
impl DeclineTicket {
    /// The ticket, when its probe was called at or after `arrival` (the consumer's own request
    /// arrival); an older probe proves nothing about writes acknowledged since.
    pub(crate) fn arrived_by(self, arrival: Instant) -> Option<Self> {
        (self.probed_at >= arrival).then_some(self)
    }
    /// Whether the probe may stand in for one of the general path's own, given the namespace's
    /// `handle` and published `state` now and the slot `key` it would probe.
    pub(crate) fn valid(
        &self,
        handle: &Arc<crate::Handle>,
        state: &NamespaceState,
        key: &str,
    ) -> bool {
        Arc::ptr_eq(&self.handle, handle)
            && self.created_at == state.created_at
            && self.seq == state.seq
            && self.manifest_seq == state.manifest_seq
            && *self.key == *key
    }
    /// Test hooks: change exactly one recorded fact.
    #[cfg(test)]
    pub(crate) fn tamper(&mut self, f: impl FnOnce(&mut u64, &mut u64)) {
        f(&mut self.seq, &mut self.manifest_seq)
    }
    #[cfg(test)]
    pub(crate) fn tamper_key(&mut self, key: &str) {
        self.key = key.into();
    }
    #[cfg(test)]
    pub(crate) fn tamper_created_at(&mut self, at: chrono::DateTime<chrono::Utc>) {
        self.created_at = at;
    }
    #[cfg(test)]
    pub(crate) fn probed_at(&self) -> Instant {
        self.probed_at
    }
}
/// The outcome of [`Engine::query_ids_or_ticket`].
pub enum Typed {
    /// The typed path answered.
    Answer(IdsAnswer),
    /// The caller runs the general path; the ticket, when present, carries a probe the
    /// general path may reuse (see [`DeclineTicket`]).
    Declined(Option<DeclineTicket>),
}
/// The rows of an [`IdsAnswer`].
pub(crate) enum Rows {
    /// `(ID, distance)` pairs, nearest first.
    Ids(Vec<(IdRef, f64)>),
    /// Rows already written as JSON objects separated by commas.
    Json { bytes: Vec<u8>, count: usize },
}
impl IdsAnswer {
    /// How many rows the answer has.
    pub fn row_count(&self) -> usize {
        match &self.rows {
            Rows::Ids(hits) => hits.len(),
            Rows::Json { count, .. } => *count,
        }
    }
    /// The measured performance.
    pub fn performance(&self) -> &QueryPerformance {
        &self.performance
    }
    /// Append the response body: the bytes [`Engine::query`]'s response serializes to.
    /// `false` (with `out` unchanged) when a distance is not a finite number.
    pub fn write_json(&self, out: &mut Vec<u8>) -> bool {
        match &self.rows {
            Rows::Ids(hits) => bf_types::QueryResponse::write_id_rows(out, hits, &self.performance),
            Rows::Json { bytes, .. } => {
                bf_types::QueryResponse::write_rows_with(out, &self.performance, |out| {
                    out.extend_from_slice(bytes);
                    true
                })
            }
        }
    }
}

/// The most tiers (a base and its deltas) the typed path merges.
const MAX_TIERS: usize = 4;
/// The most attributes besides `id` a typed query may return.
const MAX_COLUMNS: usize = 8;

/// The parts of a plain request the typed path reads.
struct Shape<'a> {
    attribute: &'a str,
    vector: &'a [f32],
    k: usize,
    filter: Option<&'a Filter>,
    /// The distinct attributes besides `id` to return, sorted.
    columns: Vec<&'a str>,
}

/// One field of a typed row, in the order the general path's sorted map writes them.
enum Field {
    Dist,
    Id,
    Column(usize),
}

/// The typed shape of a request, or `None` when it takes the general path (see the module docs).
fn plain_shape<'a>(state: &NamespaceState, request: &'a QueryRequest) -> Option<Shape<'a>> {
    let Some(RankBy::Vector {
        attribute,
        exact: false,
        vector,
        ..
    }) = &request.rank_by
    else {
        return None;
    };
    let k = request.top_k?;
    // `["id"]` (and `[]`, and `["id", "id"]`) project the ID the response always has, so they
    // answer as no attribute does.
    let mut columns: Vec<&str> = match &request.include_attributes {
        None | Some(IncludeAttributes::All(false)) => Vec::new(),
        Some(IncludeAttributes::Names(names)) => names
            .iter()
            .map(String::as_str)
            .filter(|n| *n != "id")
            .collect(),
        Some(IncludeAttributes::All(true)) => return None,
    };
    columns.sort_unstable();
    columns.dedup();
    if columns.len() > MAX_COLUMNS
        || !columns.iter().all(|name| {
            // The general path reports a name the schema lacks, and `$dist` is the row's own key.
            *name != "$dist"
                && state.schema.get(*name).is_some_and(|cfg| {
                    cfg.data_type
                        .as_ref()
                        .is_none_or(|t| t.dimensions().is_none() && !t.is_vector())
                })
        })
    {
        return None;
    }
    ((1..=256).contains(&k)
        && request.limit.is_none()
        && request.offset == 0
        && request.exclude_attributes.is_none()
        && request.compute_attributes.is_none()
        && request.aggregate_by.is_none()
        && request.group_by.is_none()
        && request.queries.is_none()
        && request.rerank_by.is_none()
        && request.distance_metric.is_none()
        && request.extra.is_empty()
        // `vector_encoding` names how returned vectors are encoded, and no vector is returned.
        && match request.consistency {
            Consistency::Strong => true,
            // The general path rejects any other bound; it reports the error.
            Consistency::Eventual { max_staleness_seconds } => {
                (1..=3600).contains(&max_staleness_seconds)
            }
        })
    .then_some(Shape {
        attribute: attribute.as_str(),
        vector: vector.as_slice(),
        k,
        filter: request.filters.as_ref(),
        columns,
    })
}

/// The best `k` of the graph's rows and the state's tail documents that pass `filter`, in the
/// general path's order (distance, then ID). `None` on a tail error (the general path reports it).
fn tail_winners(
    state: &NamespaceState,
    filter: Option<&Filter>,
    attribute: &str,
    vector: &[f32],
    k: usize,
    hits: impl Iterator<Item = (Id, f64)>,
    tail: &crate::tail::VectorCache,
) -> Option<Vec<crate::indexed::HitKey>> {
    debug_assert!(
        filter.is_none() || !query_worker::is_reactor(),
        "filtered tail scoring belongs to the columnar worker"
    );
    let mut heap = std::collections::BinaryHeap::new();
    for (id, distance) in hits {
        crate::indexed::offer(&mut heap, &id, distance, false, k);
    }
    crate::indexed::score_tail(
        state,
        filter,
        attribute,
        vector,
        false,
        k,
        Some((tail, true)),
        &mut heap,
        &mut std::collections::BTreeMap::new(),
    )
    .ok()?;
    let mut winners = heap.into_vec();
    winners.sort_unstable();
    Some(winners)
}

/// The best `k` of the graph's rows and the state's tail documents, as the general path's
/// `merge_tail` and result evaluator order them (distance, then ID). `None` when the answer is
/// not plain: a tail error (the general path reports it), a winner whose ID is a string that is not a canonical UUID in an answer of UUIDs,
/// or an ID twice.
fn merge_tail(
    state: &NamespaceState,
    attribute: &str,
    vector: &[f32],
    k: usize,
    hits: Vec<(IdRef, f64)>,
    tail: &crate::tail::VectorCache,
) -> Option<Vec<(IdRef, f64)>> {
    // A table of strings that are not all UUIDs keeps every string as text, tail included.
    let text = hits.iter().any(|(id, _)| matches!(id, IdRef::Str(_)));
    let winners = tail_winners(
        state,
        None,
        attribute,
        vector,
        k,
        hits.into_iter()
            .map(|(id, distance)| (id.to_id(), distance)),
        tail,
    )?;
    let merged = winners
        .into_iter()
        .map(|hit| {
            if text {
                Some((IdRef::from_id_text(&hit.id), hit.score))
            } else {
                IdRef::from_id(&hit.id).map(|id| (id, hit.score))
            }
        })
        .collect::<Option<Vec<_>>>()?;
    (!duplicate_ids(merged.iter().map(|(id, _)| id))).then_some(merged)
}

/// Candidates ordered by distance can repeat an ID at different distances.
pub(super) fn duplicate_ids<'a, T: Ord + 'a>(ids: impl Iterator<Item = &'a T>) -> bool {
    let mut ids: Vec<_> = ids.collect();
    ids.sort_unstable();
    ids.windows(2).any(|w| w[0] == w[1])
}

/// `last_included_write_at` for a state, formatted once per timestamp on each thread.
fn write_stamp(at: chrono::DateTime<chrono::Utc>) -> String {
    thread_local! {
        static LAST: std::cell::RefCell<Option<(chrono::DateTime<chrono::Utc>, String)>> =
            const { std::cell::RefCell::new(None) };
    }
    LAST.with(|last| {
        let mut last = last.borrow_mut();
        match last.as_ref() {
            Some((when, text)) if *when == at => text.clone(),
            _ => {
                let text = at.to_rfc3339_opts(chrono::SecondsFormat::Nanos, true);
                *last = Some((at, text.clone()));
                text
            }
        }
    })
}

/// One winning row of a columnar query, located in its segment.
struct TypedHit {
    id: Id,
    distance: f64,
    segment: usize,
    row: u32,
}
/// The winners of a columnar query, nearest first, and the decoded column blocks that hold their
/// values: column 0 is `id`, then the request's columns in order.
struct Hydrated {
    hits: Vec<TypedHit>,
    blocks: std::collections::BTreeMap<usize, crate::segment::RowColumns>,
}

/// Write the winners as the rows the general path serializes: each row's keys in sorted order
/// (`$dist`, `id`, and the attributes by name), a value the row lacks left out.
fn render(shape: &Shape, found: &Hydrated) -> Option<(Vec<u8>, usize)> {
    let mut fields: Vec<(&str, Field)> = vec![("$dist", Field::Dist), ("id", Field::Id)];
    fields.extend(
        shape
            .columns
            .iter()
            .enumerate()
            .map(|(i, name)| (*name, Field::Column(i + 1))),
    );
    fields.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let keys: Vec<Vec<u8>> = fields
        .iter()
        .map(|(name, _)| {
            let mut key = serde_json::to_vec(name).expect("a string serializes");
            key.push(b':');
            key
        })
        .collect();
    let mut out = Vec::with_capacity(found.hits.len() * (64 + 48 * shape.columns.len()));
    for (n, hit) in found.hits.iter().enumerate() {
        if !hit.distance.is_finite() {
            return None;
        }
        out.push(if n == 0 { b'{' } else { b',' });
        if n > 0 {
            out.push(b'{');
        }
        let mut first = true;
        for ((_, field), key) in fields.iter().zip(&keys) {
            let value = match field {
                Field::Dist | Field::Id => None,
                Field::Column(c) => match found.blocks[&hit.segment].value(*c, hit.row) {
                    Some(value) => Some(value),
                    None => continue,
                },
            };
            if !first {
                out.push(b',');
            }
            first = false;
            out.extend_from_slice(key);
            match (field, value) {
                (Field::Dist, _) => serde_json::to_writer(&mut out, &hit.distance),
                (Field::Id, _) => serde_json::to_writer(&mut out, &hit.id),
                (_, Some(value)) => serde_json::to_writer(&mut out, value),
                (_, None) => unreachable!("a missing value skips its key above"),
            }
            .expect("a value serializes");
        }
        out.push(b'}');
    }
    Some((out, found.hits.len()))
}

impl Engine {
    /// Answer a supported approximate vector query through its warm graph and serialize its rows
    /// without building documents. Declines (`Typed::Declined`) when [`Engine::query`] should
    /// handle the request, for example when no graph can serve it or a columnar answer needs a
    /// winning tail document. A decline after a strong probe found the next WAL slot missing
    /// hands back a [`DeclineTicket`] for [`Engine::query_declined`].
    ///
    /// `arrival` is the handler's own arrival instant for this request, taken before this call.
    ///
    /// The entry point runs on an HTTP reactor. Columnar search, tail scoring, and serialization
    /// run in one CPU-worker dispatch.
    pub async fn query_ids_or_ticket(
        &self,
        ns: &str,
        request: &QueryRequest,
        arrival: Instant,
    ) -> Result<Typed, ApiError> {
        let none = || Ok(Typed::Declined(None));
        if !query_worker::is_reactor() {
            return none();
        }
        let start = Instant::now();
        let Some(handle) = self.0.namespaces.load().get(ns).cloned() else {
            return none();
        };
        let state = handle.state.load();
        let Some(shape) = plain_shape(&state, request) else {
            return none();
        };
        let (attribute, vector, k) = (shape.attribute, shape.vector, shape.k);
        // Filtered and projected queries read attributes of one tier's rows.
        let columnar = shape.filter.is_some() || !shape.columns.is_empty();
        let fresh = |state: &NamespaceState| {
            state.exists
                && state.seq > 0
                && state.checkpoint_refreshed.elapsed() < self.0.config.retention.div_f64(2.0)
        };
        if !fresh(&state)
            || state.metric != DistanceMetric::CosineDistance
            || state.segments.is_empty()
        {
            return none();
        }
        // One tier, or a base and its delta tiers: each answers from its own ready graph, and the
        // union of their top `k` is the answer. Every tier's graph must be ready and usable before
        // the first walk, or a tier without one would waste the others' work.
        let Some(sets) = state
            .ann_tiers
            .get(attribute)
            .map(Vec::as_slice)
            .filter(|sets| (1..=MAX_TIERS).contains(&sets.len()))
            .filter(|sets| !columnar || sets.len() == 1)
        else {
            return none();
        };
        // Readiness and the graph's k limits are independent of placement and masks.
        if columnar
            && !self.0.hot_graph.columnar_ready(
                ns,
                &state,
                &sets[0],
                attribute,
                vector,
                k,
                shape.filter.is_some(),
            )
        {
            return none();
        }
        // Freshness follows `snapshot_hinted`: an eventual query answers from the state while it
        // is within its staleness bound and its tail is within the scan cap, with no probe (else
        // the general path refreshes); a strong query on a trusted sole writer needs no probe
        // either; any other strong query probes for the next WAL slot while the search runs, and
        // the search is valid only if the namespace did not move meanwhile.
        let needs_probe = match &request.consistency {
            Consistency::Strong => !self.sole_writer_current(&state),
            Consistency::Eventual {
                max_staleness_seconds,
            } => {
                let age = state.refreshed.elapsed();
                if age.as_secs() >= *max_staleness_seconds
                    || age >= self.0.config.retention.div_f64(2.0)
                    || state.tail_bytes > self.0.config.eventual_tail_bytes
                {
                    return none();
                }
                false
            }
        };
        // Leave the WAL check to the general path if we already know the typed search will
        // decline. A single cold tier would otherwise wait for its own HEAD before falling back.
        if !columnar
            && (needs_probe || sets.len() > 1)
            && !self.0.hot_graph.serves(ns, &state, request)
        {
            return none();
        }
        // The slot's key and the instant just before its probe is called: the ticket's evidence.
        let mut evidence = None;
        let probe = async {
            if !needs_probe {
                return Ok(true);
            }
            let key = handle.wal_key(&self.0.store, ns, state.seq + 1)?;
            let called = Instant::now();
            debug_assert!(
                called >= arrival,
                "arrival is taken before the query starts"
            );
            evidence = Some((key.clone(), called));
            match handle.wal_probe.exists(&self.0.store, &key).await {
                Ok(false) => {
                    let current = handle.state.load();
                    Ok(current.seq == state.seq
                        && current.manifest_seq == state.manifest_seq
                        && fresh(&current))
                }
                Ok(true) => Ok(false),
                Err(error) => Err(storage_error(error)),
            }
        };
        // Columnar work runs on the CPU workers. The read context accounts for their polls,
        // any fan-out, and the vector stage's own cost. The ID-table path stays inline.
        let context =
            columnar.then(|| crate::read_cache::ReadContext::new(self.0.read_cache.clone()));
        let cpu = context
            .as_ref()
            .map_or_else(Arc::default, |c| c.cpu_nanos.clone());
        let search = async {
            if let Some(context) = &context {
                self.dispatch_columnar(ns, &state, request, &sets[0], context.clone())
                    .await
            } else {
                warm_graph::measure_cpu(cpu.clone(), self.inline_ids(ns, &state, &shape, sets))
                    .await
            }
        };
        let (probed, found) = tokio::join!(probe, search);
        let probed = probed?;
        let (true, Some((rows, graph_answers))) = (probed, found) else {
            // A late decline after a probe that found the slot missing and the state unmoved:
            // the general path may reuse that probe.
            let ticket = match evidence {
                Some((key, probed_at)) if probed => Some(DeclineTicket {
                    handle: handle.clone(),
                    created_at: state.created_at,
                    key,
                    probed_at,
                    seq: state.seq,
                    manifest_seq: state.manifest_seq,
                }),
                _ => None,
            };
            return Ok(Typed::Declined(ticket));
        };
        self.0.hot_graph.record_answers(graph_answers);
        // Which shapes the typed path answers (a filtered or projected query that misses it
        // shows in the general path's counters instead).
        static SHAPES: std::sync::OnceLock<[metrics::Counter; 3]> = std::sync::OnceLock::new();
        SHAPES.get_or_init(|| {
            ["ids", "projected", "filtered"]
                .map(|shape| metrics::counter!("blowfish_typed_queries_total", "shape" => shape))
        })[match (shape.filter.is_some(), shape.columns.is_empty()) {
            (true, _) => 2,
            (false, false) => 1,
            (false, true) => 0,
        }]
        .increment(1);
        if !columnar {
            static INLINE: std::sync::OnceLock<metrics::Counter> = std::sync::OnceLock::new();
            INLINE
                .get_or_init(
                    || metrics::counter!("blowfish_query_cpu_dispatch_total", "path" => "inline"),
                )
                .increment(1);
        }
        let seconds = cpu.load(Ordering::Relaxed) as f64 / 1e9;
        let stats = if let Some(context) = context {
            warm_graph::Cache::observe(
                self,
                ns,
                &state,
                request,
                seconds,
                &context.tier_costs.lock().unwrap_or_else(|e| e.into_inner()),
            );
            context.stats.snapshot()
        } else {
            warm_graph::Cache::observe(self, ns, &state, request, seconds, &[]);
            bf_storage::CacheStats::default().snapshot()
        };
        self.sample_recall(&state, request, || {
            Some(warm_graph::Scope::new(self.0.hot_graph.clone(), ns))
        });
        let elapsed = start.elapsed().as_millis() as u64;
        let performance = QueryPerformance {
            cache_hit_ratio: stats.cache_hit_ratio(),
            cache_temperature: stats.temperature().into(),
            server_total_ms: elapsed,
            query_execution_ms: elapsed,
            exhaustive_search_count: state.docs.len() as u64,
            approx_namespace_size: state.stats.rows + state.docs.len() as u64,
            last_included_write_at: Some(write_stamp(state.updated_at)),
            embedding_tokens: None,
            embedding_ms: None,
            rerank_ms: None,
        };
        Ok(Typed::Answer(IdsAnswer { rows, performance }))
    }

    async fn inline_ids(
        &self,
        ns: &str,
        state: &NamespaceState,
        shape: &Shape<'_>,
        sets: &[bf_wal::SlabSet],
    ) -> Option<(Rows, u64)> {
        let (attribute, vector, k) = (shape.attribute, shape.vector, shape.k);
        let mut covered = vec![false; state.segments.len()];
        let mut found: Vec<(IdRef, f32)> = Vec::new();
        let mut parts = Vec::with_capacity(sets.len());
        for set in sets {
            let at = lineage::place_memoized(&self.0.store, state, set)
                .await
                .ok()??;
            for i in at.positions() {
                covered[i] = true;
            }
            let mask = crate::ann::tier_mask(&self.0.store, state, set, &at)
                .await
                .ok()?;
            // The walk hides the rows the unindexed tail shadows (overwritten or
            // deleted IDs) while still navigating through them, as the general
            // path's does.
            let navigate = crate::ann::graph_mask(&self.0.store, state, set, &at, mask.as_ref())
                .await
                .ok()?;
            parts.push((set, at, mask, navigate));
        }
        // A plan of several stitched tiers answers from one walk (Round G50); until
        // its bridges are built, each tier answers from its own graph.
        let whole = if sets.len() > 1 {
            warm_graph::search_ids_plan(
                &self.0.hot_graph,
                ns,
                state,
                attribute,
                sets,
                &parts.iter().map(|p| &*p.1).collect::<Vec<_>>(),
                vector,
                &parts.iter().map(|p| p.2.as_ref()).collect::<Vec<_>>(),
                &parts.iter().map(|p| p.3.as_ref()).collect::<Vec<_>>(),
                k,
            )
            .await
        } else {
            None
        };
        let graph_answers = if let Some(whole) = whole {
            found = whole;
            1
        } else {
            for (set, at, mask, navigate) in &parts {
                let hits = warm_graph::search_ids(
                    &self.0.hot_graph,
                    ns,
                    state,
                    attribute,
                    set,
                    at,
                    vector,
                    mask.as_ref(),
                    navigate.as_ref(),
                    k,
                )
                .await?;
                if found.is_empty() {
                    found = hits;
                } else {
                    found.extend(hits);
                }
            }
            sets.len() as u64
        };
        // Segments no tier covers (the indexer's recent flushes) are scored exactly from
        // resident blocks; any other uncovered segment declines.
        let outside: Vec<&bf_wal::Segment> = state
            .segments
            .iter()
            .zip(&covered)
            .filter(|(_, c)| !**c)
            .map(|(s, _)| s)
            .collect();
        let scanned = !outside.is_empty();
        if scanned {
            if !outside
                .iter()
                .all(|s| crate::uncovered::small(s, attribute))
            {
                return None;
            }
            let context = crate::read_cache::ReadContext::new(self.0.read_cache.clone());
            let extra = crate::read_cache::scope(
                context,
                crate::uncovered::ids(&self.0.store, state, &outside, attribute, vector, k),
            )
            .await
            .ok()??;
            let text = found.iter().any(|(id, _)| matches!(id, IdRef::Str(_)));
            for (id, distance) in extra {
                let id = if text {
                    IdRef::from_id_text(&id)
                } else {
                    IdRef::from_id(&id)?
                };
                found.push((id, distance));
            }
        }
        if sets.len() > 1 || scanned {
            // The general path keys candidates by ID, so an ID in two tiers declines.
            found.sort_unstable_by(|a, b| {
                f64::from(a.1)
                    .total_cmp(&f64::from(b.1))
                    .then(a.0.cmp(&b.0))
            });
            if duplicate_ids(found.iter().map(|(id, _)| id)) {
                return None;
            }
            found.truncate(k);
        }
        let hits = found
            .into_iter()
            .map(|(id, distance)| (id, f64::from(distance)))
            .collect();
        let hits = if state.docs.is_empty() {
            hits
        } else {
            merge_tail(
                state,
                attribute,
                vector,
                k,
                hits,
                &self.0.read_cache.tail_vectors,
            )?
        };
        Some((Rows::Ids(hits), graph_answers))
    }

    async fn dispatch_columnar(
        &self,
        ns: &str,
        state: &NamespaceState,
        request: &QueryRequest,
        set: &bf_wal::SlabSet,
        context: crate::read_cache::ReadContext,
    ) -> Option<(Rows, u64)> {
        let permit = self.0.queries.clone().acquire_owned().await.ok()?;
        let (engine, ns, state, request, set) = (
            self.clone(),
            ns.to_owned(),
            state.clone(),
            request.clone(),
            set.clone(),
        );
        let work = Box::pin(async move {
            let _permit = permit;
            let _in_flight = crate::InFlight::enter(false);
            warm_graph::measure_cpu(
                context.cpu_nanos.clone(),
                crate::read_cache::scope(context, async {
                    let shape = plain_shape(&state, &request)?;
                    engine.columnar(&ns, &state, &shape, &set).await
                }),
            )
            .await
        });
        query_worker::run(work, false).await.ok()?
    }

    /// Rank, hydrate, and serialize winners from one tier. Decline when any segment lies outside
    /// the tier or a winning tail row needs hydration by the general path.
    async fn columnar(
        &self,
        ns: &str,
        state: &NamespaceState,
        shape: &Shape<'_>,
        set: &bf_wal::SlabSet,
    ) -> Option<(Rows, u64)> {
        let store = &self.0.store;
        let cache = &*self.0.hot_graph;
        let (attribute, vector, k) = (shape.attribute, shape.vector, shape.k);
        let at = lineage::place_memoized(store, state, set).await.ok()??;
        let mut covered = vec![false; state.segments.len()];
        for i in at.positions() {
            covered[i] = true;
        }
        if covered.contains(&false) {
            return None;
        }
        // The rows the graph ranks, the rows it may return, and how many make the answer whole.
        let (rows, live, need, graph_answers) = match shape.filter {
            Some(filter) => {
                // The general path validates before it reads any index; a failure is its to report.
                crate::filter::validate(filter, &state.schema, false).ok()?;
                crate::pattern::ready(filter, &state.schema, &state.segments).ok()?;
                // The filter is evaluated once, here, and cached by `live_masks` for the next query.
                let allowed = crate::ann_dir::live_masks(store, state, Some(filter))
                    .await
                    .ok()?;
                let mask = crate::ann::filtered_tier_mask(set, &at, &allowed);
                if mask.is_empty() {
                    (Vec::new(), None, 0, 0)
                } else {
                    let live = crate::ann::graph_mask(store, state, set, &at, Some(&mask))
                        .await
                        .ok()??;
                    let (rows, need) = warm_graph::meter_tier(
                        0,
                        Some(mask.len()),
                        warm_graph::filtered_rows(
                            cache, ns, state, attribute, set, vector, &mask, &live, k,
                        ),
                    )
                    .await?;
                    (rows, Some(live), need, 1)
                }
            }
            None => {
                let mask = crate::ann::tier_mask(store, state, set, &at).await.ok()?;
                let navigate = crate::ann::graph_mask(store, state, set, &at, mask.as_ref())
                    .await
                    .ok()?;
                let rows = warm_graph::meter_tier(
                    0,
                    None,
                    warm_graph::search_rows(
                        cache,
                        ns,
                        state,
                        attribute,
                        set,
                        vector,
                        mask.as_ref(),
                        navigate.as_ref(),
                        k,
                    ),
                )
                .await?;
                (rows, navigate, k, 1)
            }
        };
        let mut located = Vec::with_capacity(rows.len());
        let mut wanted: std::collections::BTreeMap<usize, bf_vector::RoaringBitmap> =
            std::collections::BTreeMap::new();
        for (row, distance) in rows {
            if live.as_ref().is_some_and(|m| !m.contains(row)) {
                continue;
            }
            let (segment, local) = at.real(&set.covered, row)?;
            wanted.entry(segment).or_default().insert(local);
            located.push((distance, segment, local));
        }
        if located.len() < need {
            return None;
        }
        let mut names = Vec::with_capacity(shape.columns.len() + 1);
        names.push("id");
        names.extend(shape.columns.iter().copied());
        let names = &names;
        let blocks =
            futures::future::try_join_all(wanted.iter().map(|(&segment, rows)| async move {
                crate::segment::row_columns(store, &state.segments[segment], rows, names)
                    .await
                    .map(|columns| (segment, columns))
            }))
            .await
            .ok()?
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut hits = Vec::with_capacity(located.len());
        for (distance, segment, row) in located {
            let id = match blocks[&segment].value(0, row)? {
                serde_json::Value::Number(n) => Id::Uint(n.as_u64()?),
                serde_json::Value::String(text) => Id::String(text.clone()),
                _ => return None,
            };
            hits.push(TypedHit {
                id,
                distance: f64::from(distance),
                segment,
                row,
            });
        }
        // The general path orders by distance, then ID, and keys its candidates by ID: an ID on
        // two rows would collapse to one.
        hits.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
        if duplicate_ids(hits.iter().map(|hit| &hit.id)) {
            return None;
        }
        if !state.docs.is_empty() {
            let winners = tail_winners(
                state,
                shape.filter,
                attribute,
                vector,
                k,
                hits.iter().map(|hit| (hit.id.clone(), hit.distance)),
                &self.0.read_cache.tail_vectors,
            )?;
            if winners.iter().any(|hit| state.docs.contains_key(&hit.id)) {
                return None;
            }
        }
        let (bytes, count) = render(shape, &Hydrated { hits, blocks })?;
        Some((Rows::Json { bytes, count }, graph_answers))
    }
}
