//! The typed query path: a plain approximate vector query that the resident warm graph serves,
//! answered from the graph's `(row, distance)` hits straight into the response's bytes, with no
//! `Document`, attribute map, request clone, or second pass of the general result evaluator. It
//! is an exact shortcut: whenever any condition of the general path is not plainly met,
//! [`Engine::query_ids`] returns `None` and the caller runs [`Engine::query`], which produces the
//! same answer by the long way (the tests compare the two byte for byte).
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
use std::{sync::Arc, time::Instant};

/// The answer of [`Engine::query_ids`]: the rows and the measured performance. Write it with
/// [`IdsAnswer::write_json`].
pub struct IdsAnswer {
    pub(crate) rows: Rows,
    pub(crate) performance: QueryPerformance,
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
    let mut ids: Vec<&IdRef> = merged.iter().map(|(id, _)| id).collect();
    ids.sort_unstable();
    (!ids.windows(2).any(|w| w[0] == w[1])).then_some(merged)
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

/// What a search found: the graph's ID-only hits, or attribute-bearing hits.
enum Found {
    Ids(Vec<(IdRef, f32)>),
    Columns(Hydrated),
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
    /// Answer a plain ID-only approximate vector query from the resident warm graph without
    /// building documents, or `None` when this path does not apply and [`Engine::query`] must run
    /// (another request shape, a namespace with an unindexed tail or deleted rows still shadowing
    /// the index, a graph that is not ready or not yet holding its ID table, a changed
    /// snapshot, or any decline). Never returns a different answer from `query`.
    ///
    /// It runs only on an HTTP reactor, where graph queries already run inline.
    pub async fn query_ids(
        &self,
        ns: &str,
        request: &QueryRequest,
    ) -> Result<Option<IdsAnswer>, ApiError> {
        if !query_worker::is_reactor() {
            return Ok(None);
        }
        let start = Instant::now();
        let Some(handle) = self.0.namespaces.load().get(ns).cloned() else {
            return Ok(None);
        };
        let state = handle.state.load();
        let Some(shape) = plain_shape(&state, request) else {
            return Ok(None);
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
            return Ok(None);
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
            return Ok(None);
        };
        if sets.len() > 1 && !self.0.hot_graph.serves(ns, &state, request) {
            return Ok(None);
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
                    return Ok(None);
                }
                false
            }
        };
        let probe = async {
            if !needs_probe {
                return Ok(true);
            }
            let key = handle.wal_key(&self.0.store, ns, state.seq + 1)?;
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
        let cpu = Arc::new(std::sync::atomic::AtomicU64::new(0));
        // A columnar query reads through its own context, so its performance counts what it read.
        let context =
            columnar.then(|| crate::read_cache::ReadContext::new(self.0.read_cache.clone()));
        let stats = context.as_ref().map(|c| c.stats.clone());
        let search = {
            let mut context = context;
            let cpu = cpu.clone();
            let state = &state;
            async move {
                let started = warm_graph::thread_cpu();
                let result = async {
                    if let Some(context) = context.take() {
                        // A filtered or projected query reads column blocks and may scan codes:
                        // it runs on the fixed CPU workers, counted in flight, as the general
                        // path runs it (so the scan's fan-out and the query limit see it).
                        let (engine, ns, state, request) =
                            (self.clone(), ns.to_owned(), state.clone(), request.clone());
                        let set = sets[0].clone();
                        let permit = self.0.queries.clone().acquire_owned().await.ok()?;
                        let cpu = cpu.clone();
                        let work = Box::pin(async move {
                            let _permit = permit;
                            let _in_flight = crate::InFlight::enter();
                            let shape = plain_shape(&state, &request)?;
                            warm_graph::measure_cpu(
                                cpu,
                                crate::read_cache::scope(
                                    context,
                                    engine.columnar(&ns, &state, &shape, &set),
                                ),
                            )
                            .await
                        });
                        return crate::query_worker::run(work, false)
                            .await
                            .ok()?
                            .map(Found::Columns);
                    }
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
                        let navigate =
                            crate::ann::graph_mask(&self.0.store, state, set, &at, mask.as_ref())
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
                    if let Some(whole) = whole {
                        found = whole;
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
                    }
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
                        let context =
                            crate::read_cache::ReadContext::new(self.0.read_cache.clone());
                        let extra = crate::read_cache::scope(
                            context,
                            crate::uncovered::ids(
                                &self.0.store,
                                state,
                                &outside,
                                attribute,
                                vector,
                                k,
                            ),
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
                        let mut ids: Vec<&IdRef> = found.iter().map(|(id, _)| id).collect();
                        ids.sort_unstable();
                        if ids.windows(2).any(|w| w[0] == w[1]) {
                            return None;
                        }
                        found.truncate(k);
                    }
                    Some(Found::Ids(found))
                }
                .await;
                let seconds = (warm_graph::thread_cpu() - started).max(0.);
                cpu.fetch_add((seconds * 1e9) as u64, std::sync::atomic::Ordering::Relaxed);
                result
            }
        };
        let (probed, found) = tokio::join!(probe, search);
        let (true, Some(hits)) = (probed?, found) else {
            return Ok(None);
        };
        // The unindexed tail: every live tail document is scored with the general path's
        // kernel and competes with the graph's rows, in the evaluator's order.
        let tail = self.0.read_cache.tail_vectors.clone();
        let rows = match hits {
            Found::Ids(hits) => {
                let hits: Vec<(IdRef, f64)> = hits
                    .into_iter()
                    .map(|(id, distance)| (id, f64::from(distance)))
                    .collect();
                Rows::Ids(if state.docs.is_empty() {
                    hits
                } else {
                    let Some(merged) = merge_tail(&state, attribute, vector, k, hits, &tail) else {
                        return Ok(None);
                    };
                    merged
                })
            }
            Found::Columns(found) => {
                // A winner from the tail has no column blocks to read: the general path builds it.
                if !state.docs.is_empty() {
                    let Some(winners) = tail_winners(
                        &state,
                        shape.filter,
                        attribute,
                        vector,
                        k,
                        found.hits.iter().map(|hit| (hit.id.clone(), hit.distance)),
                        &tail,
                    ) else {
                        return Ok(None);
                    };
                    if winners.iter().any(|hit| state.docs.contains_key(&hit.id)) {
                        return Ok(None);
                    }
                }
                let Some((bytes, count)) = render(&shape, &found) else {
                    return Ok(None);
                };
                Rows::Json { bytes, count }
            }
        };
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
        static INLINE: std::sync::OnceLock<metrics::Counter> = std::sync::OnceLock::new();
        INLINE
            .get_or_init(
                || metrics::counter!("blowfish_query_cpu_dispatch_total", "path" => "inline"),
            )
            .increment(1);
        warm_graph::Cache::observe(
            self,
            ns,
            &state,
            request,
            cpu.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
            &[],
        );
        self.sample_recall(&state, request, || {
            Some(warm_graph::Scope::new(self.0.hot_graph.clone(), ns))
        });
        let stats = match stats {
            Some(stats) => stats.snapshot(),
            None => bf_storage::CacheStats::default().snapshot(),
        };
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
        Ok(Some(IdsAnswer { rows, performance }))
    }

    /// The winners of a filtered or projected query from one tier's ready graph, with the column
    /// blocks that hold their values. `None` when the graph cannot serve it, or when some segment
    /// lies outside the tier (the general path scans it). Runs inside the query's read context.
    async fn columnar(
        &self,
        ns: &str,
        state: &NamespaceState,
        shape: &Shape<'_>,
        set: &bf_wal::SlabSet,
    ) -> Option<Hydrated> {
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
        let (rows, live, need) = match shape.filter {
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
                    (Vec::new(), None, 0)
                } else {
                    let live = crate::ann::graph_mask(store, state, set, &at, Some(&mask))
                        .await
                        .ok()??;
                    let (rows, need) = warm_graph::filtered_rows(
                        cache, ns, state, attribute, set, vector, &mask, &live, k,
                    )
                    .await?;
                    (rows, Some(live), need)
                }
            }
            None => {
                let mask = crate::ann::tier_mask(store, state, set, &at).await.ok()?;
                let navigate = crate::ann::graph_mask(store, state, set, &at, mask.as_ref())
                    .await
                    .ok()?;
                let rows = warm_graph::search_rows(
                    cache,
                    ns,
                    state,
                    attribute,
                    set,
                    vector,
                    mask.as_ref(),
                    navigate.as_ref(),
                    k,
                )
                .await?;
                (rows, navigate, k)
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
        if hits.windows(2).any(|w| w[0].id == w[1].id) {
            return None;
        }
        Some(Hydrated { hits, blocks })
    }
}
