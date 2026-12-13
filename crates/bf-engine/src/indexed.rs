//! Per-segment candidate search, tail scoring, and reference-compatible result assembly.
use crate::OrdMapExt as _;
use crate::sum_text::{self, sum_of_text};
use crate::{EngineConfig, NamespaceState, filter, query, segment, snapshot};
use bf_storage::Storage;
use bf_types::*;
use futures::{FutureExt, StreamExt, TryStreamExt};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

pub(crate) fn rank_key(rank: &RankBy) -> Vec<u8> {
    match rank {
        RankBy::Vector {
            attribute,
            exact,
            vector,
            ..
        } => {
            // An invalid JSON prefix separates binary vector keys from every other rank.
            // Attribute length and every float bit preserve exact identity, without hashing.
            let mut key = Vec::with_capacity(10 + attribute.len() + vector.len() * 4);
            key.extend_from_slice(&[0xff, u8::from(*exact)]);
            key.extend_from_slice(&(attribute.len() as u64).to_le_bytes());
            key.extend_from_slice(attribute.as_bytes());
            for x in vector.iter() {
                key.extend_from_slice(&x.to_bits().to_le_bytes());
            }
            key
        }
        _ => rank.value().to_string().into_bytes(),
    }
}

/// Stored columns a leg's ranking reads off the merged candidate documents: order keys,
/// `Attribute` terms, and `Filter` terms anywhere in the expression, plus the leg's own filter.
/// (Text and vector scores arrive in the score maps, not from document columns.)
fn rank_columns(rank: &RankBy, columns: &mut BTreeSet<String>) {
    match rank {
        RankBy::Order(keys) => {
            columns.extend(keys.iter().map(|k| k.attribute.clone()));
        }
        RankBy::Attribute(name) => {
            columns.insert(name.clone());
        }
        RankBy::Filter(filter) => filter_columns(filter, columns),
        RankBy::Sum(xs) | RankBy::Max(xs) => {
            for x in xs {
                rank_columns(x, columns);
            }
        }
        RankBy::Product { expr, .. }
        | RankBy::Saturate { expr, .. }
        | RankBy::Decay { expr, .. }
        | RankBy::Dist { expr, .. } => rank_columns(expr, columns),
        _ => {}
    }
}
/// The legs of a multi-query request as the merge needs them read. Every leg's candidates are
/// ranked again over the union of all legs' candidates, so each candidate must carry every column
/// any leg's ranking reads (an order key, an attribute term, a filter), whichever leg found it
/// and whatever the user projects: output projection is applied later from the original request.
/// `None` when the legs already read what the merge needs (or the request has no legs).
pub(crate) fn merge_legs(request: &QueryRequest) -> Option<Vec<QueryRequest>> {
    let legs = request.queries.as_deref()?;
    let mut need = BTreeSet::new();
    for leg in legs {
        if let Some(rank) = &leg.rank_by {
            rank_columns(rank, &mut need);
        }
        if let Some(filter) = &leg.filters {
            filter_columns(filter, &mut need);
        }
        if let Some(per) = leg.limit.as_ref().and_then(Limit::per) {
            need.extend(per.attributes.iter().cloned());
        }
    }
    need.remove("id");
    if need.is_empty() {
        return None;
    }
    Some(
        legs.iter()
            .map(|leg| {
                let mut leg = leg.clone();
                if let Some(excluded) = &mut leg.exclude_attributes {
                    excluded.retain(|name| !need.contains(name));
                } else {
                    match &mut leg.include_attributes {
                        Some(IncludeAttributes::All(true)) => {}
                        Some(IncludeAttributes::Names(names)) => {
                            for name in &need {
                                if !names.contains(name) {
                                    names.push(name.clone());
                                }
                            }
                        }
                        _ => {
                            leg.include_attributes =
                                Some(IncludeAttributes::Names(need.iter().cloned().collect()));
                        }
                    }
                }
                leg
            })
            .collect(),
    )
}

fn filter_columns(filter: &Filter, columns: &mut BTreeSet<String>) {
    match filter {
        Filter::And(filters) | Filter::Or(filters) => {
            for filter in filters {
                filter_columns(filter, columns);
            }
        }
        Filter::Not(filter) => filter_columns(filter, columns),
        Filter::Compare { attribute, .. } => {
            if attribute != "id" {
                columns.insert(attribute.clone());
            }
        }
    }
}

pub(crate) fn execute<'a>(
    store: &'a Storage,
    state: &'a NamespaceState,
    request: &'a QueryRequest,
    config: &'a EngineConfig,
    force_exact: bool,
) -> futures::future::BoxFuture<'a, Result<QueryResponse, ApiError>> {
    crate::vector_locator::scope(
        state,
        execute_inner(store, state, request, config, force_exact),
    )
}

async fn execute_inner(
    store: &Storage,
    state: &NamespaceState,
    request: &QueryRequest,
    config: &EngineConfig,
    force_exact: bool,
) -> Result<QueryResponse, ApiError> {
    // Boosted subqueries over one clause (a sweep of weights) score each text window once.
    if let Some(queries) = &request.queries
        && request.rerank_by.is_none()
        && let Some(share) =
            crate::boosted::TextShare::of_queries(queries, config.search_concurrency)
        && let Some(mut context) = crate::read_cache::context()
    {
        context.boost_share = Some(share);
        return crate::read_cache::scope_hints(
            context,
            execute_body(store, state, request, config, force_exact),
        )
        .await;
    }
    execute_body(store, state, request, config, force_exact).await
}
async fn execute_body(
    store: &Storage,
    state: &NamespaceState,
    request: &QueryRequest,
    config: &EngineConfig,
    force_exact: bool,
) -> Result<QueryResponse, ApiError> {
    // Validate the complete request before touching index files, preserving M1 errors.
    query::validate(state, request)?;
    if let Some(names) = fused_attributes(request) {
        return execute_fused(store, state, request, &names, config, force_exact).await;
    }
    execute_validated(store, state, request, config, force_exact).await
}
/// [`execute_body`] after validation and with no deferred hydration.
async fn execute_validated(
    store: &Storage,
    state: &NamespaceState,
    request: &QueryRequest,
    config: &EngineConfig,
    force_exact: bool,
) -> Result<QueryResponse, ApiError> {
    if crate::streaming::supports(request) {
        return crate::streaming::execute(store, state, request).await;
    }
    // Independent subqueries can each stream without building a union of all candidates.
    if let Some(queries) = &request.queries
        && request.rerank_by.is_none()
    {
        let results = futures::future::try_join_all(queries.iter().map(|q| async move {
            let mut q = q.clone();
            q.vector_encoding = request.vector_encoding;
            Ok::<_, ApiError>(execute(store, state, &q, config, force_exact).await?.result)
        }))
        .await?;
        return Ok(QueryResponse {
            result: Default::default(),
            results: Some(results),
            performance: Default::default(),
            billing: Default::default(),
        });
    }
    // Computed BM25 scores can use terms absent from the retrieval rank.
    let projected_ranks: Vec<_> = request
        .queries
        .as_deref()
        .unwrap_or(std::slice::from_ref(request))
        .iter()
        .flat_map(|q| q.compute_attributes.iter().flat_map(|attrs| attrs.values()))
        .filter_map(|value| RankBy::parse(value.clone()).ok())
        .collect();
    let mut clauses = vec![];
    for q in request
        .queries
        .as_deref()
        .unwrap_or(std::slice::from_ref(request))
    {
        if let Some(rank) = &q.rank_by {
            text_clauses(rank, &mut clauses);
        }
    }
    for rank in &projected_ranks {
        text_clauses(rank, &mut clauses);
    }
    let mut terms = crate::text::QueryTerms::new();
    if !clauses.is_empty() {
        for clause in &clauses {
            if let RankBy::Bm25 {
                attribute, query, ..
            } = clause
                && let Some(cfg) = state.schema.get(attribute).and_then(|s| s.text_config())
            {
                terms
                    .entry(attribute.clone())
                    .or_default()
                    .extend(crate::text::tokens(query, &cfg).into_iter().map(|t| t.text));
            }
        }
    }
    // Only text subqueries wait for corpus statistics. In a cold RRF request,
    // ANN can start its directory and scan reads while those chunks arrive.
    let statistics = async {
        let started = std::time::Instant::now();
        let result = crate::text::global_stats(store, state, &terms).await;
        if !clauses.is_empty() {
            crate::ann::stage(started, "bm25 global stats");
        }
        result
    }
    .shared();
    let outer = Outer::of(request);
    let mut candidates = result_state(state);
    let fork_ann = outer.contends();
    // Subqueries (for example the ANN and BM25 halves of a hybrid query) read independent
    // files, so they run concurrently. Results merge in request order.
    let merged_legs = merge_legs(request);
    let parts = futures::future::try_join_all(
        merged_legs
            .as_deref()
            .or(request.queries.as_deref())
            .unwrap_or(std::slice::from_ref(request))
            .iter()
            .map(|q| {
                let statistics = statistics.clone();
                // Submit the ANN leg before polling the text leg, whose reader setup can
                // do substantial decode work without yielding. Both retain one snapshot.
                let ann = if fork_ann
                    && matches!(q.rank_by, Some(RankBy::Vector { exact: false, .. }))
                    && let Some(context) = crate::read_cache::context()
                {
                    let (store, state, q, config) =
                        (store.clone(), state.clone(), q.clone(), config.clone());
                    Some(crate::query_worker::block_on_owned(
                        crate::query_worker::shared_runtime(),
                        async move {
                            crate::warm_graph::measure_cpu(
                                context.cpu_nanos.clone(),
                                crate::read_cache::scope(
                                    context,
                                    prepare(&store, &state, &q, &config, force_exact, outer),
                                ),
                            )
                            .await
                        },
                    ))
                } else {
                    None
                };
                async move {
                    if let Some(ann) = ann {
                        return ann
                            .await
                            .map_err(segment::index_error)?
                            .ok_or_else(|| ApiError::new(503, "server is shutting down"))?;
                    }
                    let mut text = Vec::new();
                    if let Some(rank) = &q.rank_by {
                        text_clauses(rank, &mut text);
                    }
                    if text.is_empty() {
                        prepare(store, state, q, config, force_exact, outer).await
                    } else {
                        let mut prepared = state.clone();
                        let stats = statistics.await?;
                        prepared.corpus = stats.corpus;
                        let work = prepare(store, &prepared, q, config, force_exact, outer);
                        if (stats.shadowed.is_some() || stats.tail.is_some())
                            && let Some(mut context) = crate::read_cache::context()
                        {
                            context.text_shadowed = stats.shadowed;
                            context.text_tail = stats.tail;
                            context.text_registry = stats.registry;
                            crate::read_cache::scope(context, work).await
                        } else {
                            work.await
                        }
                    }
                }
            }),
    )
    .await?;
    // RRF clauses can project different fields on overlapping candidates.
    // Keep their common candidate hydration intact when merging the clauses.
    for part in parts {
        for (id, doc) in part.docs {
            merge_doc(&mut candidates.docs, id, doc);
        }
        for (rank, scores) in part.scores {
            candidates.scores.entry(rank).or_default().extend(scores);
        }
    }
    if !clauses.is_empty() {
        candidates.corpus = statistics.await?.corpus;
    }
    let started = std::time::Instant::now();
    let result = query::execute(&candidates, request);
    if !clauses.is_empty() {
        crate::ann::stage(started, "bm25 merge");
    }
    result
}
/// The named attributes of a fused multi-query request whose rows can be hydrated after the
/// fusion: an `RRF` of at least two plain legs (no filter, exclusion, computed value, or
/// per-group limit) that all name the same attributes, under a top level that adds none of
/// those either. Every candidate a leg returns would read those attributes, but only the fused
/// top `limit` rows reach the response (10 of about 100 for 50 candidates a leg). `None` for any
/// other request, which hydrates in its legs as before.
fn fused_attributes(request: &QueryRequest) -> Option<Vec<String>> {
    let legs = request.queries.as_deref().filter(|legs| legs.len() >= 2)?;
    if !request
        .rerank_by
        .as_ref()
        .and_then(serde_json::Value::as_array)
        .is_some_and(|a| a.first().is_some_and(|name| name == "RRF"))
        || request.rank_by.is_some()
        || request.filters.is_some()
        || request.include_attributes.is_some()
        || request.exclude_attributes.is_some()
        || request.compute_attributes.is_some()
        || request.limit.as_ref().and_then(Limit::per).is_some()
    {
        return None;
    }
    let mut names: Option<Vec<String>> = None;
    for leg in legs {
        let Some(IncludeAttributes::Names(leg_names)) = &leg.include_attributes else {
            return None;
        };
        if leg.queries.is_some()
            || leg.rerank_by.is_some()
            || leg.filters.is_some()
            || leg.exclude_attributes.is_some()
            || leg.compute_attributes.is_some()
            || leg.limit.as_ref().and_then(Limit::per).is_some()
        {
            return None;
        }
        // `id` is in every row already, so legs naming it and legs not naming it still agree.
        let mut leg_names = leg_names.clone();
        leg_names.retain(|name| name != "id");
        leg_names.sort();
        leg_names.dedup();
        match &names {
            Some(have) if *have != leg_names => return None,
            _ => names = Some(leg_names),
        }
    }
    names.filter(|names| !names.is_empty())
}
/// A fused request with its legs ID-only, then the winners' attributes read in one by-ID
/// query over the same snapshot. The legs rank candidates exactly as before (an attribute
/// they would have projected is not read by the ranking), so the rows are the same rows with
/// the same attributes.
async fn execute_fused(
    store: &Storage,
    state: &NamespaceState,
    request: &QueryRequest,
    names: &[String],
    config: &EngineConfig,
    force_exact: bool,
) -> Result<QueryResponse, ApiError> {
    let mut ids_only = request.clone();
    for leg in ids_only.queries.iter_mut().flatten() {
        leg.include_attributes = None;
    }
    let mut response = execute_validated(store, state, &ids_only, config, force_exact).await?;
    let Some(rows) = response
        .results
        .as_mut()
        .and_then(|results| results.first_mut())
        .and_then(|result| result.rows.as_mut())
        .filter(|rows| !rows.is_empty())
    else {
        return Ok(response);
    };
    let ids: Vec<serde_json::Value> = rows
        .iter()
        .filter_map(|row| row.get("id").cloned())
        .collect();
    let by_id = QueryRequest {
        rank_by: Some(RankBy::parse(serde_json::json!(["id", "asc"]))?),
        filters: Some(Filter::Compare {
            attribute: "id".into(),
            op: FilterOp::In,
            value: serde_json::Value::Array(ids.clone()),
            params: None,
        }),
        limit: Some(Limit::Total(ids.len())),
        include_attributes: Some(IncludeAttributes::Names(names.to_vec())),
        vector_encoding: request.vector_encoding,
        consistency: request.consistency.clone(),
        ..Default::default()
    };
    let found = execute(store, state, &by_id, config, force_exact).await?;
    let mut found: std::collections::HashMap<String, Document> = found
        .result
        .rows
        .unwrap_or_default()
        .into_iter()
        .filter_map(|row| Some((row.get("id")?.to_string(), row)))
        .collect();
    for row in rows.iter_mut() {
        let Some(id) = row.get("id").map(serde_json::Value::to_string) else {
            continue;
        };
        let doc = found.remove(&id);
        debug_assert!(
            doc.is_some(),
            "fused winner {id} missing from the by-ID read"
        );
        if let Some(mut doc) = doc {
            doc.remove("$dist");
            for (name, value) in doc {
                row.entry(name).or_insert(value);
            }
        }
    }
    Ok(response)
}
/// Add a leg's candidate document, keeping every attribute either leg read for the row. Legs
/// project different columns (an ANN leg naming no attributes reads none), and each leg is ranked
/// again over these documents: replacing a document with the other leg's narrower one would drop
/// the attributes a filter or a boost reads.
fn merge_doc(
    docs: &mut imbl::OrdMap<Id, std::sync::Arc<Document>>,
    id: Id,
    doc: std::sync::Arc<Document>,
) {
    match docs.get(&id) {
        Some(have) if doc.keys().any(|k| !have.contains_key(k)) => {
            let mut merged = (**have).clone();
            for (name, value) in doc.iter() {
                merged.entry(name.clone()).or_insert_with(|| value.clone());
            }
            docs.insert(id, std::sync::Arc::new(merged));
        }
        Some(_) => {}
        None => {
            docs.insert(id, doc);
        }
    }
}
/// Candidate assembly needs only the evaluator's inputs. Copying the resident documents,
/// shadow set, and replay history here only to clear them multiplies tail work per query.
fn result_state(state: &NamespaceState) -> NamespaceState {
    NamespaceState {
        schema: state.schema.clone(),
        metric: state.metric,
        segments: state.segments.clone(),
        corpus: state.corpus.clone(),
        ..Default::default()
    }
}
#[derive(Clone)]
pub(crate) struct HitKey {
    pub(crate) score: f64,
    pub(crate) id: Id,
    descending: bool,
}
impl PartialEq for HitKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for HitKey {}
impl PartialOrd for HitKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HitKey {
    fn cmp(&self, other: &Self) -> Ordering {
        let cmp = self.score.total_cmp(&other.score);
        (if self.descending { cmp.reverse() } else { cmp }).then(self.id.cmp(&other.id))
    }
}
/// What one chunk of the unindexed tail contributes to a BM25 query.
#[derive(Default)]
struct TailPart {
    /// The chunk's best rows, when only the top `k` are kept.
    best: BinaryHeap<HitKey>,
    /// Every row's score per clause, when all of them are kept: (clause, id, score).
    scores: Vec<(usize, Id, f64)>,
    docs: Vec<(Id, std::sync::Arc<Document>)>,
}
/// Offer one exact score without cloning the ID of a noncompetitive row.
pub(crate) fn offer(
    heap: &mut BinaryHeap<HitKey>,
    id: &Id,
    score: f64,
    descending: bool,
    k: usize,
) {
    let competitive = heap.len() < k
        || heap
            .peek()
            .is_some_and(|worst| improves(id, score, descending, worst));
    if competitive {
        if heap.len() == k {
            heap.pop();
        }
        heap.push(HitKey {
            score,
            id: id.clone(),
            descending,
        });
    }
}
fn improves(id: &Id, score: f64, descending: bool, worst: &HitKey) -> bool {
    let cmp = score.total_cmp(&worst.score);
    (if descending { cmp.reverse() } else { cmp })
        .then(id.cmp(&worst.id))
        .is_lt()
}

fn tighten_tail_bound(bound: &std::sync::atomic::AtomicU64, distance: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let _ = bound.try_update(Relaxed, Relaxed, |old| {
        (distance < f64::from_bits(old)).then(|| distance.to_bits())
    });
}

#[cfg(test)]
#[test]
fn shared_tail_bound_can_tighten_below_zero() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let bound = AtomicU64::new(f64::INFINITY.to_bits());
    for distance in [0.15, -1e-8, -1e-7, -1e-9, 0.0] {
        tighten_tail_bound(&bound, distance);
    }
    assert_eq!(f64::from_bits(bound.load(Relaxed)), -1e-7);
}
/// Keep only the globally competitive candidates while merging segment-local top-k lists.
fn trim_candidates(state: &mut NamespaceState, q: &QueryRequest) {
    if state.scores.is_empty() {
        return;
    }
    if q.limit.as_ref().and_then(Limit::per).is_some() {
        return;
    }
    let Some(rank @ (RankBy::Vector { .. } | RankBy::Bm25 { .. })) = &q.rank_by else {
        return;
    };
    let Some(scores) = state.scores.get(&rank_key(rank)) else {
        return;
    };
    let k = q.total().unwrap_or(10) + q.offset;
    let mut heap = BinaryHeap::new();
    for (id, score) in scores {
        offer(
            &mut heap,
            id,
            *score,
            matches!(rank, RankBy::Bm25 { .. }),
            k,
        );
    }
    let keep: BTreeSet<_> = heap.into_iter().map(|hit| hit.id).collect();
    state.docs.retain(|id, _| keep.contains(id));
    for scores in state.scores.values_mut() {
        scores.retain(|id, _| keep.contains(id));
    }
}
async fn prepare(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    config: &EngineConfig,
    force_exact: bool,
    outer: Outer,
) -> Result<NamespaceState, ApiError> {
    let no_per = q.limit.as_ref().and_then(Limit::per).is_none();
    let threshold = if matches!(q.rank_by, Some(RankBy::Bm25 { .. })) && no_per {
        Some(std::sync::Arc::new(Floors::new(
            q.total().unwrap_or(10) + q.offset,
            vec![vec![]],
        )))
    } else if no_per
        && q.rank_by
            .as_ref()
            .is_some_and(|r| crate::boosted::Boost::of(r).is_some())
    {
        // Segments of a `Sum(BM25, boost)` share the `k`th best total (see `boosted::select`).
        Some(std::sync::Arc::new(Floors::new(
            q.total().unwrap_or(10000) + q.offset,
            vec![vec![]],
        )))
    } else if max_of_text(q.rank_by.as_ref()) && no_per {
        // The same `k` as `prepare_scalar` uses for its lists.
        sum_text::clause_weights(q.rank_by.as_ref()).map(|weights| {
            std::sync::Arc::new(Floors::new(q.total().unwrap_or(10000) + q.offset, weights))
        })
    } else {
        None
    };
    if matches!(q.rank_by, Some(RankBy::MultiVector { .. })) {
        return snapshot::materialize(store, state).await;
    }
    if matches!(q.rank_by, Some(RankBy::Order(_))) {
        return crate::streaming::order_candidates(store, state, q).await;
    }
    if let Some(
        rank @ RankBy::Vector {
            attribute,
            vector,
            exact,
            ..
        },
    ) = &q.rank_by
        && !*exact
        && !force_exact
        && q.limit.as_ref().and_then(Limit::per).is_none()
        && !state.segments.is_empty()
        && !(state.metric == DistanceMetric::CosineDistance && vector.iter().all(|x| *x == 0.0))
    {
        let k = q.total().unwrap_or(10) + q.offset;
        let columns = projection_columns(state, q, outer);
        if let Some((scores, docs)) =
            crate::ann::search(store, state, q, attribute, vector, config, k, &columns).await?
        {
            let mut out = result_state(state);
            out.docs = crate::shared(docs);
            let scores = merge_tail(state, q, attribute, vector, false, scores, &mut out).await?;
            out.scores.insert(rank_key(rank), scores);
            return Ok(out);
        }
    }
    // A `Sum` of BM25 clauses over several segments is decided once, against the global `k`th
    // total (see `sum_finish`), not by one independent proof per segment: a segment's rows only
    // need to beat the rows every other segment found, so far fewer segments grow their lists,
    // and only the global winners are hydrated.
    if state.segments.len() > 1
        && no_per
        && threshold.is_none()
        && sum_of_text(q.rank_by.as_ref())
        && sum_text::first_list(q.total().unwrap_or(10000) + q.offset, false).is_some()
    {
        let mut clauses = vec![];
        if let Some(rank) = &q.rank_by {
            text_clauses(rank, &mut clauses);
        }
        if let Some(segments) = sum_prepare(store, state, q, &clauses).await? {
            #[cfg(feature = "test-hooks")]
            let schedule = config.sum_schedule;
            #[cfg(not(feature = "test-hooks"))]
            let schedule = {
                let _ = config;
                crate::indexer::SumSchedule::Auto
            };
            let parallel = match schedule {
                crate::indexer::SumSchedule::Auto => {
                    crate::fan_out() && crate::read_cache::context().is_some()
                }
                crate::indexer::SumSchedule::Parallel => crate::read_cache::context().is_some(),
                crate::indexer::SumSchedule::Sequential => false,
            };
            // When the rounds cannot prove the answer, a parallel query hands back to the
            // per-segment fan-out below (the full scorer overlaps segments on worker threads).
            let declined = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let mut out = prepare_one(
                store,
                state,
                q,
                config,
                force_exact,
                outer,
                None,
                Some(GlobalSum {
                    segments,
                    parallel,
                    declined: declined.clone(),
                }),
            )
            .await?;
            if !declined.load(std::sync::atomic::Ordering::Relaxed) {
                trim_candidates(&mut out, q);
                return Ok(out);
            }
        }
    }
    let fan_out = state.segments.len() > 1 && (threshold.is_none() || crate::fan_out());
    let Some(context) = crate::read_cache::context()
        .filter(|c| fan_out || (!state.segments.is_empty() && c.boost_share.is_some()))
    else {
        let mut out = prepare_one(
            store,
            state,
            q,
            config,
            force_exact,
            outer,
            threshold.as_deref(),
            None,
        )
        .await?;
        trim_candidates(&mut out, q);
        return Ok(out);
    };
    let mut base = state.without_docs();
    base.segments.clear();
    let base = std::sync::Arc::new(base);
    // Shared boosted text scores (`TextShare`) stay deadlock free only because every subquery of a
    // sweep enters every `docs` segment through this stream, `buffer_unordered` starts segments in order
    // with the same width for every subquery, and siblings are cancelled together (`try_join_all`
    // in the callers). A new path that skips this stream, or drops one subquery alone, must leave
    // its sweep first, or its siblings can wait forever on the in-flight cap.
    let parts = futures::stream::iter(state.segments.iter().cloned().map(|segment| {
        let context = context.clone();
        let store = store.clone();
        let config = config.clone();
        let q = q.clone();
        let base = base.clone();
        let threshold = threshold.clone();
        async move {
            let share_lease = if let Some(share) = &context.boost_share
                && let Some(docs) = segment.files.get("docs")
            {
                share.enter(&docs.key, &q).await
            } else {
                None
            };
            if !fan_out {
                let _share_lease = share_lease;
                let mut state = (*base).clone();
                state.segments.push(segment);
                return prepare_one(
                    &store,
                    &state,
                    &q,
                    &config,
                    force_exact,
                    outer,
                    threshold.as_deref(),
                    None,
                )
                .await;
            }
            let permit = context
                .cache
                .workers
                .clone()
                .acquire_owned()
                .await
                .map_err(segment::index_error)?;
            let cpu = context.cpu_nanos.clone();
            // Counted and stoppable, on the shared runtime (never a reactor's own, which a
            // query first polled inline would otherwise capture).
            crate::query_worker::block_on_owned(crate::query_worker::shared_runtime(), async move {
                let _permit = permit;
                let _share_lease = share_lease;
                let mut state = (*base).clone();
                state.segments.push(segment);
                crate::warm_graph::measure_cpu(
                    cpu,
                    crate::read_cache::scope(
                        context,
                        prepare_one(
                            &store,
                            &state,
                            &q,
                            &config,
                            force_exact,
                            outer,
                            threshold.as_deref(),
                            None,
                        ),
                    ),
                )
                .await
            })
            .await
            .map_err(segment::index_error)?
            .ok_or_else(|| ApiError::new(503, "server is shutting down"))?
        }
    }))
    .buffer_unordered(config.search_concurrency.max(1));
    let mut out = (*base).clone();
    futures::pin_mut!(parts);
    while let Some(part) = parts.try_next().await? {
        out.docs.extend(part.docs);
        for (rank, scores) in part.scores {
            out.scores.entry(rank).or_default().extend(scores);
        }
        trim_candidates(&mut out, q);
    }
    let mut tail = state.clone();
    tail.segments.clear();
    let part = prepare_one(
        store,
        &tail,
        q,
        config,
        force_exact,
        outer,
        threshold.as_deref(),
        None,
    )
    .await?;
    out.docs.extend(part.docs);
    for (rank, scores) in part.scores {
        out.scores.entry(rank).or_default().extend(scores);
    }
    trim_candidates(&mut out, q);
    Ok(out)
}
fn projection_columns(state: &NamespaceState, q: &QueryRequest, outer: Outer) -> BTreeSet<String> {
    let mut columns: BTreeSet<String> = state
        .schema
        .iter()
        .filter(|(name, cfg)| {
            cfg.data_type
                .as_ref()
                .is_none_or(|t| t.dimensions().is_none())
                || q.compute_attributes.is_some()
                || match &q.include_attributes {
                    Some(IncludeAttributes::All(true)) => true,
                    Some(IncludeAttributes::Names(names)) => names.contains(name),
                    _ => q
                        .exclude_attributes
                        .as_ref()
                        .is_some_and(|names| !names.contains(name)),
                }
        })
        .map(|(name, _)| name.clone())
        .collect();
    // The attributes the response projects: none, or the named ones. Any other projection
    // (all attributes, exclusions, computed values, or per-group limits) keeps every column.
    let projected: Option<BTreeSet<&String>> = match &q.include_attributes {
        // `false` asks for no attributes, the same as leaving the field out.
        None | Some(IncludeAttributes::All(false)) => Some(BTreeSet::new()),
        Some(IncludeAttributes::Names(names)) => Some(names.iter().collect()),
        Some(_) => None,
    };
    if let Some(projected) = projected
        && q.exclude_attributes.is_none()
        && q.compute_attributes.is_none()
        && q.limit.as_ref().and_then(Limit::per).is_none()
        && !outer.groups
    {
        match &q.filters {
            // Scoring already supplied distances: only the projected attributes need reading
            // (a top-10 query naming `id` used to parse every text column of its results).
            None => columns.retain(|name| projected.contains(name)),
            Some(filter) if outer.narrow && q.extra.is_empty() => {
                // The filter needs its attributes' document values too.
                let mut needed = BTreeSet::new();
                filter_columns(filter, &mut needed);
                columns.retain(|name| needed.contains(name) || projected.contains(name));
            }
            _ => {}
        }
    }
    // IDs are intrinsic to every hydrated row, rather than an optional attribute.
    // Naming `id` must leave the same attribute set as the default ID-only request.
    columns.remove("id");
    columns
}
#[allow(clippy::too_many_arguments)]
async fn prepare_one(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    config: &EngineConfig,
    force_exact: bool,
    outer: Outer,
    threshold: Option<&Floors>,
    sum: Option<GlobalSum>,
) -> Result<NamespaceState, ApiError> {
    let Some(
        rank @ RankBy::Vector {
            attribute,
            vector,
            exact,
            ..
        },
    ) = &q.rank_by
    else {
        return prepare_scalar(store, state, q, outer, threshold, sum).await;
    };
    if state.metric == DistanceMetric::CosineDistance && vector.iter().all(|x| *x == 0.0) {
        return snapshot::materialize(store, state).await;
    }
    // Diversification can need arbitrarily deep candidates from each segment.
    let all = q.limit.as_ref().and_then(Limit::per).is_some();
    let k = q.total().unwrap_or(10) + q.offset;
    let mut out = result_state(state);
    let mut scores = BTreeMap::new();
    let columns = projection_columns(state, q, outer);
    for seg in &state.segments {
        let file = seg.files.get(&format!("annv2:{attribute}"));
        let (allowed, index, ids) = tokio::try_join!(
            snapshot::allowed(store, state, seg, q.filters.as_ref()),
            async {
                match file {
                    Some(file) => segment::vector_index(store, file).await.map(Some),
                    None => Ok(None),
                }
            },
            segment::ids(store, seg),
        )?;
        if allowed.is_empty() {
            continue;
        }
        let Some(index) = index else {
            if crate::read_cache::context()
                .and_then(|c| c.vectors)
                .is_some_and(|s| s.covers(seg, attribute))
            {
                let top = if all { allowed.len() as usize } else { k };
                let hits = crate::vector_locator::exact(
                    store,
                    seg,
                    &allowed,
                    attribute,
                    vector,
                    top,
                    state.metric,
                )
                .await?;
                let rows = hits.iter().map(|(row, _)| *row).collect();
                for (row, score) in hits {
                    scores.insert(ids[row as usize].clone(), score as f64);
                }
                out.docs.extend(crate::shared(
                    segment::projected_documents(store, seg, &rows, Some(&columns)).await?,
                ));
                continue;
            }

            // Version-one document-only segments remain readable during rollout.
            if let Some(context) = crate::read_cache::context() {
                context
                    .document_scan_rows
                    .fetch_add(allowed.len(), std::sync::atomic::Ordering::Relaxed);
            }
            let docs = segment::documents(store, seg, &allowed).await?;
            for (id, mut doc) in docs {
                doc.retain(|name, _| state.schema.contains_key(name));
                if let Some(v) = doc.get(attribute) {
                    scores.insert(
                        id.clone(),
                        query::distance(&decode_vector(v)?, vector, state.metric),
                    );
                    out.docs.insert(id, std::sync::Arc::new(doc));
                }
            }
            continue;
        };
        let top = if all { allowed.len() as usize } else { k };
        let hits = if *exact || force_exact || all {
            index.exact_search(vector, top, Some(&allowed)).await
        } else {
            index
                .search(
                    vector,
                    top,
                    bf_vector::SearchParams {
                        nprobe: config.ann_nprobe,
                        rerank_factor: config.ann_rerank_factor,
                    },
                    Some(&allowed),
                )
                .await
        }
        .map_err(segment::index_error)?;
        let rows: RoaringBitmap = hits.iter().map(|(row, _)| *row).collect();
        for (row, score) in hits {
            scores.insert(ids[row as usize].clone(), score as f64);
        }
        out.docs.extend(crate::shared(
            segment::projected_documents(store, seg, &rows, Some(&columns)).await?,
        ));
    }
    let scores = merge_tail(state, q, attribute, vector, all, scores, &mut out).await?;
    out.scores.insert(rank_key(rank), scores);
    Ok(out)
}

/// Every live tail vector is scored with the reference kernel. The heap retains the best
/// `k + offset` from the union with indexed hits, using the same ID tie-break as the evaluator.
/// Dropped rows therefore cannot change top-k. Diversified limits retain every candidate.
#[allow(clippy::too_many_arguments)]
async fn merge_tail(
    state: &NamespaceState,
    q: &QueryRequest,
    attribute: &str,
    vector: &[f32],
    all: bool,
    mut scores: BTreeMap<Id, f64>,
    out: &mut NamespaceState,
) -> Result<BTreeMap<Id, f64>, ApiError> {
    let start = std::time::Instant::now();
    let k = q.total().unwrap_or(10) + q.offset;
    let mut heap = BinaryHeap::new();
    if !all {
        for (id, score) in &scores {
            offer(&mut heap, id, *score, false, k);
        }
    }
    let context = crate::read_cache::context();
    let tail = context.as_ref().map(|c| (&c.cache.tail_vectors, c.admit));
    score_tail(
        state,
        q.filters.as_ref(),
        attribute,
        vector,
        all,
        k,
        tail,
        &mut heap,
        &mut scores,
    )
    .await?;
    if !all {
        scores = heap.into_iter().map(|hit| (hit.id, hit.score)).collect();
    }
    out.docs.retain(|id, _| scores.contains_key(id));
    for id in scores.keys() {
        if let Some(doc) = state.docs.get(id) {
            out.docs.insert(id.clone(), doc.clone());
        }
    }
    crate::ann::stage(start, "tail score+merge");
    Ok(scores)
}

/// Score every live tail document against `vector` and offer it to `heap`, which keeps the best
/// `k` under the evaluator's order (distance, then ID); with `all`, every score goes to `scores`
/// instead. `tail` is the decoded-vector cache and whether this work may admit into it
/// (without one, each vector is decoded for this query only). Shared by the document path's
/// [`merge_tail`] and the typed ID-only path, so both score the tail with the same kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn score_tail(
    state: &NamespaceState,
    filters: Option<&Filter>,
    attribute: &str,
    vector: &[f32],
    all: bool,
    k: usize,
    tail: Option<(&crate::tail::VectorCache, bool)>,
    heap: &mut BinaryHeap<HitKey>,
    scores: &mut BTreeMap<Id, f64>,
) -> Result<(), ApiError> {
    if state.docs.is_empty() {
        return Ok(());
    }
    let attribute_key: std::sync::Arc<str> = attribute.into();
    let admit = tail.is_some_and(|(cache, admit)| {
        admit && cache.fits(state.docs.len(), vector.len(), attribute.len())
    });
    let scorer = crate::tail::Scorer::new(state.metric, vector);
    let parallel = !all
        && filters.is_none()
        && state.docs.len() >= crate::tail::PARALLEL_MIN_ROWS
        && vector.len() >= 64
        && crate::fan_out()
        && rayon::current_num_threads() > 1;
    let screen = scorer.screen().filter(|_| !all);
    let layout = if screen.is_some() {
        crate::tail::Layout::Screen
    } else {
        crate::tail::Layout::Exact
    };
    let block = if let Some((cache, true)) = tail {
        cache
            .block(state, &attribute_key, vector.len(), layout, parallel)
            .await
    } else {
        None
    };
    // `worst` is the distance the top `k` must beat. A row the eight-bit screen proves is
    // farther than that is not scored exactly and is not offered, as it could not enter.
    let score = |index: usize,
                 doc: &std::sync::Arc<Document>,
                 key: &std::sync::Arc<str>,
                 worst: Option<f64>|
     -> Result<Option<f64>, ApiError> {
        if let Some(block) = &block {
            if let Some(screen) = screen {
                if worst.is_some_and(|worst| block.excludes(index, doc, screen, worst)) {
                    return Ok(None);
                }
            } else if let Some(row) = block.exact(index, doc) {
                return Ok(Some(scorer.resident(row)));
            }
        }
        doc.get(attribute)
            .map(|v| {
                let values = match tail {
                    Some((cache, _)) => cache.get(doc, key, admit)?,
                    None => crate::tail::Values::Transient(decode_vector(v)?),
                };
                Ok(scorer.distance(&values))
            })
            .transpose()
    };
    if parallel {
        use std::sync::atomic::{AtomicU64, Ordering};

        let rows: Vec<_> = state.docs.iter().collect();
        let bound = heap.peek().filter(|_| heap.len() == k);
        let shared = screen
            .filter(|_| block.is_some())
            .map(|_| AtomicU64::new(bound.map_or(f64::INFINITY, |worst| worst.score).to_bits()));
        let chunk_rows = if shared.is_some() { 2048 } else { 512 };
        // Each chunk retains its best k rows with the evaluator's identical total order.
        // A discarded row has k better rows in its own chunk, so it cannot win globally.
        // For a screened cosine scan, any completed chunk with k hits can lower the bound
        // other chunks use to rule out candidates. The screen keeps every tie. Compare
        // distances as floats because rounding can make a cosine distance slightly negative.
        let scan = || {
            rows.par_chunks(chunk_rows)
                .enumerate()
                .map(|(chunk, rows)| {
                    // Separate key allocations avoid a contended Arc counter on cache lookups.
                    let key = std::sync::Arc::<str>::from(attribute);
                    let mut local: BinaryHeap<HitKey> = BinaryHeap::new();
                    let before = shared
                        .as_ref()
                        .map(|limit| f64::from_bits(limit.load(Ordering::Relaxed)))
                        .filter(|limit| limit.is_finite())
                        .or_else(|| bound.map(|hit| hit.score));
                    for (offset, (id, doc)) in rows.iter().enumerate() {
                        let local_worst = local.peek().filter(|_| local.len() == k);
                        let worst = match (before, local_worst) {
                            (Some(a), Some(b)) => Some(a.min(b.score)),
                            (Some(a), None) => Some(a),
                            (None, Some(b)) => Some(b.score),
                            (None, None) => None,
                        };
                        if let Some(distance) =
                            score(chunk * chunk_rows + offset, doc, &key, worst)?
                            && bound.is_none_or(|worst| improves(id, distance, false, worst))
                        {
                            offer(&mut local, id, distance, false, k);
                        }
                    }
                    if let Some(shared) = &shared
                        && let Some(worst) = local.peek().filter(|_| local.len() == k)
                    {
                        tighten_tail_bound(shared, worst.score);
                    }
                    Ok(local)
                })
                .collect::<Result<Vec<_>, ApiError>>()
        };
        let chunks = if shared.is_some() {
            crate::query_worker::workers().install(scan)
        } else {
            scan()
        };
        for chunk in chunks? {
            for hit in chunk {
                offer(heap, &hit.id, hit.score, false, k);
            }
        }
    } else {
        for (index, (id, doc)) in state.docs.iter().enumerate() {
            let worst = (!all)
                .then(|| heap.peek().filter(|_| heap.len() == k))
                .flatten()
                .map(|hit| hit.score);
            if filters
                .map(|f| filter::matches(f, Some(doc), None, &state.schema))
                .transpose()?
                .unwrap_or(true)
                && let Some(distance) = score(index, doc, &attribute_key, worst)?
            {
                if all {
                    scores.insert(id.clone(), distance);
                } else {
                    offer(heap, id, distance, false, k);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn recall(ann: &QueryResponse, exact: &QueryResponse) -> f64 {
    let ann: BTreeSet<_> = ann
        .result
        .rows
        .iter()
        .flatten()
        .map(|row| row["id"].to_string())
        .collect();
    let exact: BTreeSet<_> = exact
        .result
        .rows
        .iter()
        .flatten()
        .map(|row| row["id"].to_string())
        .collect();
    if exact.is_empty() {
        1.0
    } else {
        ann.intersection(&exact).count() as f64 / exact.len() as f64
    }
}

/// Calibration truth without an exhaustive scan: the exact-distance top `k` of the union of
/// several approximate answers. Every answer was reranked with exact distances, so a row any of
/// them found is ranked correctly against the others; only a true neighbor that every answer
/// missed is absent. `None` when a row has no distance (the caller then falls back to the
/// exhaustive scan).
pub(crate) fn union_truth(answers: &[&QueryResponse]) -> Option<QueryResponse> {
    let k = answers
        .iter()
        .map(|a| a.result.rows.as_ref().map_or(0, Vec::len))
        .max()?;
    let mut seen = BTreeMap::new();
    for row in answers
        .iter()
        .filter_map(|a| a.result.rows.as_ref())
        .flatten()
    {
        let dist = row.get("$dist")?.as_f64()?;
        seen.entry(row["id"].to_string()).or_insert((dist, row));
    }
    let mut ranked = seen.into_iter().collect::<Vec<_>>();
    ranked.sort_by(|a, b| a.1.0.total_cmp(&b.1.0).then_with(|| a.0.cmp(&b.0)));
    let mut out = answers[0].clone();
    out.result.rows = Some(
        ranked
            .into_iter()
            .take(k)
            .map(|(_, (_, r))| r.clone())
            .collect(),
    );
    Some(out)
}

/// Score floors shared by the segments of one top-k query, so a segment that finishes early
/// (or runs ahead) lets the others skip rows that cannot enter the answer.
///
/// Each clause has a floor on its raw BM25 score. A plain BM25 query publishes its own `k`th
/// scores. A `Max` of weighted clauses also keeps the `k` best combined scores found so far
/// (each row's best scaled clause score among the lists seen, never above its true maximum):
/// a row whose every scaled clause score is strictly below the `k`th of those has `k` rows
/// ahead of it, so each clause may skip rows below that score divided by its weight.
pub(crate) struct Floors {
    clauses: Vec<bf_text::SearchThreshold>,
    weights: Vec<sum_text::Chain>,
    best: std::sync::Mutex<BinaryHeap<std::cmp::Reverse<ScoreBits>>>,
}
/// A nonnegative finite `f64` ordered by its bits.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct ScoreBits(u64);
impl Floors {
    fn new(k: usize, weights: Vec<sum_text::Chain>) -> Self {
        Self {
            clauses: weights
                .iter()
                .map(|_| bf_text::SearchThreshold::new(k))
                .collect(),
            weights,
            best: Default::default(),
        }
    }
    fn clause(&self, i: usize) -> &bf_text::SearchThreshold {
        &self.clauses[i]
    }
    /// Keep the `k` best of `scores` among all offered so far; the `k`th best once `k` are known.
    fn push_best(&self, scores: impl Iterator<Item = f64>) -> Option<f64> {
        let k = self.clauses[0].k();
        if k == 0 {
            return None;
        }
        let mut best = self.best.lock().expect("floors lock");
        for score in scores.filter(|s| s.is_finite() && *s > 0.0) {
            if best.len() < k {
                best.push(std::cmp::Reverse(ScoreBits(score.to_bits())));
            } else if best.peek().is_some_and(|m| score.to_bits() > m.0.0) {
                best.pop();
                best.push(std::cmp::Reverse(ScoreBits(score.to_bits())));
            }
        }
        (best.len() == k).then(|| f64::from_bits(best.peek().expect("full").0.0))
    }
    /// Offer the totals of rows a `Sum(BM25, boost)` segment scored (each row once); returns the
    /// `k`th best total among every segment's offers so far, which no row below it can reach.
    pub(crate) fn offer_totals(&self, totals: impl Iterator<Item = f64>) -> Option<f64> {
        self.push_best(totals)
    }
    /// Offer a segment's rows' best scaled scores; raise every clause's floor once `k` are known.
    fn offer(&self, scores: impl Iterator<Item = f64>) {
        let kth = self.push_best(scores);
        let Some(kth) = kth else { return };
        for (clause, weights) in self.clauses.iter().zip(&self.weights) {
            // A transform that rounds unequal scores together (`Saturate`) cannot be undone
            // safely, so its clause keeps its own floor.
            if sum_text::lossy(weights) {
                continue;
            }
            // Undo the weights outermost first, then back off two f32 steps so rounding can
            // never skip a row whose scaled score reaches the `k`th.
            let raw = weights.iter().rev().fold(kth, |s, step| match step {
                sum_text::Step::Mul(w) => s / w,
                sum_text::Step::Saturate { .. } => unreachable!("lossy chains are skipped"),
            }) as f32;
            clause.raise(f32::from_bits(raw.to_bits().saturating_sub(2)));
        }
    }
}
/// ID indexes above this size are not read whole by BM25 queries.
pub(crate) const RANGED_IDS_BYTES: u64 = 128 << 10;
/// A plain BM25 query whose response needs only IDs and scores.
fn text_ids_only(q: &QueryRequest, outer: Outer) -> bool {
    (matches!(q.rank_by, Some(RankBy::Bm25 { .. })) || max_of_text(q.rank_by.as_ref()))
        && ids_response(q, outer)
}
/// What the request around a leg needs for projection and CPU scheduling. A single query is its
/// own request. A multi-query request's top-level merge (`rerank_by` with `limit.per`) reads
/// attributes of every candidate, which no leg's own projection names.
#[derive(Clone, Copy)]
pub(crate) struct Outer {
    /// The filter of a leg may narrow its columns (only a single query has no outer merge).
    pub(crate) narrow: bool,
    /// The outer merge groups rows by attributes read from the candidate documents.
    pub(crate) groups: bool,
    /// Number of legs sharing cores with an ANN query.
    cpu_shares: usize,
}
impl Outer {
    /// The one predicate for the legs of a hybrid request running on separate cores: more than
    /// one leg, and cores to spare (`crate::fan_out`: at most half the process's CPUs are busy
    /// with queries, counting this one, so each query can have two cores). Both the ANN leg's
    /// fork onto its own blocking thread and the division of cores between the legs use it.
    /// It is decided once, when the request starts, so the fork and the split agree. Under
    /// saturation the legs run one after the other on the query's own thread, which keeps
    /// throughput; a lone query, warm or cold, gets `max(legs)` and not their sum.
    fn contends(self) -> bool {
        self.cpu_shares > 1
    }
    pub(crate) fn of(request: &QueryRequest) -> Self {
        let multi = request.queries.is_some();
        Self {
            narrow: !multi,
            groups: multi && request.limit.as_ref().and_then(Limit::per).is_some(),
            cpu_shares: request
                .queries
                .as_ref()
                .filter(|legs| {
                    legs.iter()
                        .any(|leg| matches!(leg.rank_by, Some(RankBy::Vector { exact: false, .. })))
                })
                .filter(|_| crate::fan_out())
                .map_or(1, Vec::len),
        }
    }
}
/// The one IDs-only decision of a leg: the winners are hydrated without any attribute column.
/// Execution and the cold open's prefetch hint both call it, so neither warms what the other skips.
pub(crate) fn ids_only(q: &QueryRequest, outer: Outer) -> bool {
    text_ids_only(q, outer) || sum_text_ids_only(q, outer)
}
/// A `Sum` of BM25 clauses and nothing else (no bonus filter, attribute term, or distance) whose
/// response needs only IDs and scores: the winners are hydrated without any attribute column.
fn sum_text_ids_only(q: &QueryRequest, outer: Outer) -> bool {
    sum_text::sum_of_text(q.rank_by.as_ref())
        && sum_text::shape_of(q.rank_by.as_ref())
            .is_some_and(|s| s.bonuses.is_empty() && s.docs.is_empty() && s.dist.is_none())
        && ids_response(q, outer)
}
/// A response of IDs and scores alone: no attribute, filter, exclusion, computed value, or grouping.
fn ids_response(q: &QueryRequest, outer: Outer) -> bool {
    let ids = match &q.include_attributes {
        None | Some(IncludeAttributes::All(false)) => true,
        Some(IncludeAttributes::Names(names)) => names.iter().all(|name| name == "id"),
        _ => false,
    };
    ids && !outer.groups
        && q.filters.is_none()
        && q.exclude_attributes.is_none()
        && q.compute_attributes.is_none()
        && q.limit.as_ref().and_then(Limit::per).is_none()
}
/// `["Max", [...]]` whose clauses are all plain BM25, each under constant positive weights (a
/// strictly increasing map, so each clause's order and ties are kept). Each clause then needs only its own top
/// `k + offset` rows (plus ties at the cutoff): a row outside every clause's top list has a
/// maximum below at least `k + offset` other rows' maxima. `Sum` has no such bound.
pub(crate) fn max_of_text(rank: Option<&RankBy>) -> bool {
    matches!(rank, Some(RankBy::Max(_))) && sum_text::clause_weights(rank).is_some()
}
/// True when `hits` (best first, from a search for `top > k` rows) hold every row scoring at
/// least the `k`th hit's score: the list is the whole result, or ends strictly below that score.
/// Scores are compared after the clause's transforms, which may round unequal scores together.
fn ties_complete(
    hits: &[bf_text::SearchHit],
    k: usize,
    top: usize,
    chain: &[sum_text::Step],
) -> bool {
    k == 0
        || hits.len() < top
        || hits.last().is_some_and(|last| {
            sum_text::scaled(chain, last.score) < sum_text::scaled(chain, hits[k - 1].score)
        })
}
pub(crate) fn text_clauses<'a>(rank: &'a RankBy, clauses: &mut Vec<&'a RankBy>) {
    match rank {
        RankBy::Bm25 { .. } => clauses.push(rank),
        RankBy::Sum(xs) | RankBy::Max(xs) => {
            for x in xs {
                text_clauses(x, clauses);
            }
        }
        RankBy::Product { expr, .. }
        | RankBy::Saturate { expr, .. }
        | RankBy::Decay { expr, .. }
        | RankBy::Dist { expr, .. } => text_clauses(expr, clauses),
        _ => {}
    }
}
/// One segment's contribution to a scalar or BM25 query: scores and hydrated documents, in a
/// state of their own so segments run concurrently.
#[allow(clippy::too_many_arguments)]
async fn prepare_segment(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    seg: &bf_wal::Segment,
    clauses: &[&RankBy],
    all: bool,
    clause_top: bool,
    k: usize,
    columns: &BTreeSet<String>,
    threshold: Option<&Floors>,
    preset: Option<Preset>,
    mut out: NamespaceState,
) -> Result<NamespaceState, ApiError> {
    let open_text = async {
        futures::future::try_join_all(clauses.iter().filter_map(|clause| {
            let RankBy::Bm25 { attribute, .. } = clause else {
                return None;
            };
            if !segment::seg_text_matches(seg, &state.schema, attribute) {
                return None;
            }
            let file = seg.files.get(&format!("fts:{attribute}"))?;
            Some(async move {
                Ok::<_, ApiError>((attribute.clone(), segment::text_index(store, file).await?))
            })
        }))
        .await
        .map(|entries| entries.into_iter().collect::<BTreeMap<_, _>>())
    };
    // The ID index is read whole. For a big one, BM25 hits take their IDs from the
    // (ranged) `id` column of the documents file instead, for the winning rows only (one
    // more sequential read, but bytes that no longer grow with the segment). Segments
    // whose text index cannot be used still score through documents and need the index.
    let big_ids = seg
        .files
        .get("ids")
        .is_some_and(|f| f.size > RANGED_IDS_BYTES);
    let use_keys =
        columns.is_empty() && !all && !clauses.is_empty() && crate::text_keys::inline(seg);
    let (allowed, indexes, whole_ids, keys) = tokio::try_join!(
        snapshot::allowed(store, state, seg, q.filters.as_ref()),
        open_text,
        async {
            if clauses.is_empty() || big_ids || use_keys {
                Ok(None)
            } else {
                segment::ids(store, seg).await.map(Some)
            }
        },
        async {
            if use_keys {
                crate::text_keys::load(store, seg).await.map(Some)
            } else {
                Ok(None)
            }
        },
    )?;
    if allowed.is_empty() {
        return Ok(out);
    }
    // Row order is ID order when this segment's ID list was just validated as strictly
    // ascending (loaded whole or already cached) or its inline keys are. A ranged-ID segment that
    // was never loaded has no such proof, and keeps the tie widening.
    let id_ordered = whole_ids.is_some()
        || keys.as_ref().is_some_and(|k| k.ascending())
        || segment::ids_validated(seg);
    let ids = if whole_ids.is_none()
        && clauses.iter().any(
            |c| matches!(c, RankBy::Bm25 { attribute, .. } if !indexes.contains_key(attribute)),
        ) {
        Some(segment::ids(store, seg).await?)
    } else {
        whole_ids
    };
    let chains = if clause_top {
        sum_text::clause_weights(q.rank_by.as_ref()).unwrap_or_default()
    } else {
        vec![]
    };
    let mut bm25_hits = Vec::new();
    // An all-rows rank over clauses, constants, and numeric attributes picks its contenders by row
    // ordinal (see `ordinal_scan`) and hydrates only them.
    let streaming = all
        && preset.is_none()
        && q.rank_by
            .as_ref()
            .is_some_and(crate::ordinal_scan::eligible);
    // A `limit.per` over one clause searches for just the rows its groups need (see `GroupedSearch`).
    let grouped = if streaming && !clause_top {
        crate::ordinal_scan::GroupedSearch::plan(store, state, q, seg, clauses).await?
    } else {
        None
    };
    let mut selected = if all && !streaming {
        allowed.clone()
    } else {
        RoaringBitmap::new()
    };
    // `Sum(BM25, boost of one attribute)` opens only the text windows that can reach the `k`th total.
    let mut boosted = false;
    if streaming
        && !clause_top
        && grouped.is_none()
        && q.limit.as_ref().and_then(Limit::per).is_none()
        && let Some(rank) = q.rank_by.as_ref()
        && let Some(boost) = crate::boosted::Boost::of(rank)
        && let RankBy::Bm25 {
            attribute,
            query,
            params,
        } = boost.clause
        && let Some(reader) = indexes.get(attribute)
    {
        let cfg = state.schema[attribute]
            .text_config()
            .expect("validated FTS");
        let query = bf_text::Query::new(
            crate::text::tokens(query, &cfg),
            crate::text::prefix(params.as_ref()),
        );
        let fallback = bf_text::CorpusStats::default();
        let stats = state.corpus.get(attribute).unwrap_or(&fallback);
        let share = crate::read_cache::context()
            .and_then(|c| c.boost_share)
            .zip(seg.files.get("docs"))
            .and_then(|(share, docs)| share.segment(&docs.key, q));
        if let Some(found) = crate::boosted::select(
            store,
            state,
            seg,
            reader,
            &boost,
            &query,
            stats,
            &cfg,
            &allowed,
            k,
            threshold,
            share.as_deref(),
        )
        .await?
        {
            boosted = true;
            selected = found.rows;
            bm25_hits.push((rank_key(boost.clause), found.hits));
        }
    }
    // A `Sum` that already chose its winners hydrates just those rows.
    let searched: &[&RankBy] = if preset.is_some() || boosted {
        &[]
    } else {
        clauses
    };
    let chosen = preset.is_some();
    if let Some((hits, rows)) = preset {
        // The winners include rows that match no text (a bonus alone puts them in).
        selected = rows;
        bm25_hits = hits;
    }
    for (clause_index, &clause) in searched.iter().enumerate() {
        let RankBy::Bm25 {
            attribute,
            query,
            params,
        } = clause
        else {
            unreachable!()
        };
        let cfg = state.schema[attribute]
            .text_config()
            .expect("validated FTS");
        let query = bf_text::Query::new(
            crate::text::tokens(query, &cfg),
            crate::text::prefix(params.as_ref()),
        );
        let fallback = bf_text::CorpusStats::default();
        let stats = state.corpus.get(attribute).unwrap_or(&fallback);
        let top = if all { allowed.len() as usize } else { k };
        let chain: &[sum_text::Step] = chains.get(clause_index).map_or(&[], Vec::as_slice);
        let hits = if let Some(reader) = indexes.get(attribute) {
            if clause_top && id_ordered && k > 0 && !sum_text::lossy(chain) {
                // Rows are in ID order here, and a list keeps the lower row among equal scores:
                // every row it drops loses the final ID tie-break to `k` rows in the list.
                match threshold {
                    Some(floors) => {
                        reader
                            .search_prefetched_shared(
                                &query,
                                stats,
                                &cfg,
                                Some(&allowed),
                                floors.clause(clause_index),
                            )
                            .await
                    }
                    None => {
                        reader
                            .search_prefetched(&query, stats, &cfg, k, Some(&allowed))
                            .await
                    }
                }
            } else if clause_top {
                // Exact cutoff ties: widen until the list ends strictly below the kth score,
                // so a tied row that wins the final ID tie-break is never dropped.
                let mut top = top + 1;
                loop {
                    let hits = reader
                        .search_prefetched(&query, stats, &cfg, top, Some(&allowed))
                        .await;
                    if hits
                        .as_ref()
                        .map_or(true, |hits| ties_complete(hits, k, top, chain))
                    {
                        break hits;
                    }
                    top = top.saturating_mul(2);
                }
            } else if let Some(grouped) = &grouped {
                grouped
                    .hits(&allowed, |k| {
                        reader.search_prefetched(&query, stats, &cfg, k, Some(&allowed))
                    })
                    .await
            } else if let Some(threshold) = threshold {
                reader
                    .search_prefetched_shared(
                        &query,
                        stats,
                        &cfg,
                        Some(&allowed),
                        threshold.clause(0),
                    )
                    .await
            } else {
                reader
                    .search_prefetched(&query, stats, &cfg, top, Some(&allowed))
                    .await
            }
            .map_err(segment::index_error)?
        } else {
            let columns = BTreeSet::from([attribute.clone()]);
            let docs = segment::projected_documents(store, seg, &allowed, Some(&columns)).await?;
            let mut hits = vec![];
            for row in &allowed {
                let value = docs[&ids.as_ref().expect("text IDs")[row as usize]]
                    .get(attribute)
                    .unwrap_or(&serde_json::Value::Null);
                let score =
                    bf_text::score_document(&crate::text::tokens(value, &cfg), &query, stats, &cfg);
                if score > 0.0 {
                    hits.push(bf_text::SearchHit { row, score });
                }
            }
            hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.row.cmp(&b.row)));
            if !clause_top {
                hits.truncate(top);
            }
            hits
        };
        for hit in &hits {
            selected.insert(hit.row);
        }
        bm25_hits.push((rank_key(clause), hits));
    }
    if streaming && !boosted {
        selected =
            crate::ordinal_scan::select(store, state, q, seg, clauses, &bm25_hits, &allowed, k)
                .await?;
        for (_, hits) in &mut bm25_hits {
            hits.retain(|h| selected.contains(h.row));
        }
    }
    if let (true, true, Some(floors)) = (clause_top, id_ordered, threshold) {
        // Each listed row's best scaled clause score: a lower bound on its true maximum.
        let weights = sum_text::clause_weights(q.rank_by.as_ref()).expect("weighted clauses");
        let mut best: std::collections::HashMap<u32, f64> = Default::default();
        for ((_, hits), weights) in bm25_hits.iter().zip(&weights) {
            for hit in hits {
                let scaled = sum_text::scaled(weights, hit.score);
                let entry = best.entry(hit.row).or_insert(0.0);
                *entry = entry.max(scaled);
            }
        }
        floors.offer(best.into_values());
    }
    // A `Sum` that chose its winners needs predicate scores for just those rows.
    let predicate_rows = if chosen { &selected } else { &allowed };
    if let Some(rows) =
        crate::pattern::segment_scores(store, seg, q.rank_by.as_ref(), predicate_rows, &mut out)
            .await?
    {
        selected &= rows;
    }
    crate::sparse::segment_scores(store, seg, q.rank_by.as_ref(), &allowed, &mut out).await?;
    if let Some(keys) = keys {
        for (key, hits) in bm25_hits {
            let scores = out.scores.entry(key).or_default();
            for hit in hits {
                let id = keys.id(hit.row)?;
                scores.insert(id.clone(), hit.score as f64);
                out.docs.entry(id.clone()).or_insert_with(|| {
                    std::sync::Arc::new(Document::from_iter([("id".into(), id.value())]))
                });
            }
        }
        if chosen {
            for row in &selected {
                let id = keys.id(row)?;
                out.docs.entry(id.clone()).or_insert_with(|| {
                    std::sync::Arc::new(Document::from_iter([("id".into(), id.value())]))
                });
            }
        }
        return Ok(out);
    }
    if let Some(ids) = &ids {
        for (key, hits) in bm25_hits {
            let scores = out.scores.entry(key).or_default();
            for hit in hits {
                scores.insert(ids[hit.row as usize].clone(), hit.score as f64);
            }
        }
        out.docs.extend(crate::shared(
            segment::projected_documents(store, seg, &selected, Some(columns)).await?,
        ));
        return Ok(out);
    }
    let rows = segment::projected_rows(store, seg, &selected, Some(columns)).await?;
    let mut row_ids = BTreeMap::new();
    let mut docs = BTreeMap::new();
    for (row, doc) in rows {
        let id: Id = serde_json::from_value(doc.get("id").ok_or_else(segment::corrupt)?.clone())
            .map_err(segment::index_error)?;
        row_ids.insert(row, id.clone());
        docs.insert(id, doc);
    }
    for (key, hits) in bm25_hits {
        let scores = out.scores.entry(key).or_default();
        for hit in hits {
            if let Some(id) = row_ids.get(&hit.row) {
                scores.insert(id.clone(), hit.score as f64);
            }
        }
    }
    out.docs.extend(crate::shared(docs));
    Ok(out)
}
/// Open every segment for a `Sum` of BM25 clauses. `None` when any cannot answer from lists.
/// A `Sum` whose segments were opened for one decision across all of them.
struct GlobalSum {
    segments: Vec<sum_text::SegmentSum>,
    /// Each round's per-segment work fans out over threads (see `parallel_round`).
    parallel: bool,
    /// Set when a parallel query could not be decided from the lists and left the full scoring
    /// to the caller (whose per-segment fan-out does it on worker threads).
    declined: std::sync::Arc<std::sync::atomic::AtomicBool>,
}
async fn sum_prepare(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    clauses: &[&RankBy],
) -> Result<Option<Vec<sum_text::SegmentSum>>, ApiError> {
    let plan = sum_clauses(state, q, clauses);
    let opened = futures::future::try_join_all(
        state
            .segments
            .iter()
            .enumerate()
            .map(|(i, seg)| sum_text::open(store, state, q, i, seg, &plan)),
    )
    .await?;
    Ok(opened.into_iter().collect())
}
fn sum_clauses<'a>(
    state: &'a NamespaceState,
    q: &'a QueryRequest,
    clauses: &[&'a RankBy],
) -> sum_text::SumPlan<'a> {
    static FALLBACK: std::sync::LazyLock<bf_text::CorpusStats> =
        std::sync::LazyLock::new(Default::default);
    let shape = sum_text::shape_of(q.rank_by.as_ref()).expect("list-path shape");
    let mut plan = sum_text::SumPlan {
        clauses: vec![],
        bonuses: shape
            .bonuses
            .into_iter()
            .map(|(filter, weights)| sum_text::Bonus { filter, weights })
            .collect(),
        docs: shape.docs,
        pair_doc: shape.expr.pair_with_doc(),
        expr: shape.expr,
        decreasing: shape.decreasing,
        dist: shape.dist,
    };
    for clause in clauses {
        let RankBy::Bm25 {
            attribute,
            query,
            params,
        } = clause
        else {
            unreachable!()
        };
        let cfg = state.schema[attribute]
            .text_config()
            .expect("validated FTS");
        plan.clauses.push(sum_text::Clause {
            attribute,
            key: rank_key(clause),
            query: bf_text::Query::new(
                crate::text::tokens(query, &cfg),
                crate::text::prefix(params.as_ref()),
            ),
            cfg,
            stats: state.corpus.get(attribute).unwrap_or(&FALLBACK),
        });
    }
    debug_assert_eq!(plan.clauses.len(), shape.texts);
    plan
}
/// A segment's chosen winners: per clause, its rank key and the winning rows' hits.
type Preset = (Vec<(Vec<u8>, Vec<bf_text::SearchHit>)>, RoaringBitmap);
/// Score and hydrate every segment (`preset` carries a `Sum`'s chosen winners per segment).
#[allow(clippy::too_many_arguments)]
async fn hydrate_segments(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    clauses: &[&RankBy],
    all: bool,
    clause_top: bool,
    k: usize,
    columns: &BTreeSet<String>,
    threshold: Option<&Floors>,
    mut out: NamespaceState,
    mut preset: Option<Vec<Preset>>,
) -> Result<NamespaceState, ApiError> {
    let parts = futures::future::try_join_all(state.segments.iter().enumerate().map(|(i, seg)| {
        let preset = preset.as_mut().map(|p| std::mem::take(&mut p[i]));
        prepare_segment(
            store,
            state,
            q,
            seg,
            clauses,
            if preset.is_some() {
                false
            } else {
                all && !clause_top
            },
            clause_top,
            k,
            columns,
            threshold,
            preset,
            out.clone(),
        )
    }))
    .await?;
    for part in parts {
        out.docs.extend(part.docs);
        for (rank, scores) in part.scores {
            out.scores.entry(rank).or_default().extend(scores);
        }
    }
    Ok(out)
}
/// Decide a `Sum` from the lists (growing them a bounded number of times), and hydrate the
/// winning rows. Falls back to scoring every row when no list length proves the answer.
#[allow(clippy::too_many_arguments)]
async fn sum_finish(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    clauses: &[&RankBy],
    segments: Vec<sum_text::SegmentSum>,
    k: usize,
    columns: &BTreeSet<String>,
    threshold: Option<&Floors>,
    parallel: bool,
    outer: Outer,
    declined: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    out: NamespaceState,
) -> Result<NamespaceState, ApiError> {
    let plan = sum_clauses(state, q, clauses);
    let segments = std::sync::Arc::new(segments);
    // The rounds of a parallel query run on threads that own a copy of the state's schema and
    // layout, but not its WAL tail (which only this function reads).
    let skeleton = std::sync::Arc::new(state.for_write());
    // Tail documents are already scored (every clause, in `out`); their totals take part too.
    let mut tail: Vec<(Id, f64)> = vec![];
    if let Some(first) = clauses.first().and_then(|c| out.scores.get(&rank_key(c))) {
        for id in first.keys() {
            let bonus = plan
                .bonuses
                .iter()
                .map(|b| {
                    let hit = state.docs.get(id).map_or(Ok(false), |doc| {
                        filter::matches(b.filter, Some(doc), None, &state.schema)
                    })?;
                    Ok::<_, ApiError>(sum_text::scaled(&b.weights, f32::from(u8::from(hit))))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let doc_values = plan
                .docs
                .iter()
                .map(|d| {
                    state
                        .docs
                        .get(id)
                        .map_or(Ok(0.0), |doc| crate::query::score(state, doc, d.rank))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let t = plan.total(
                &|i| {
                    out.scores
                        .get(&rank_key(clauses[i]))
                        .and_then(|m| m.get(id))
                        .copied()
                        .unwrap_or(0.0)
                },
                &bonus,
                &|j| doc_values[j],
            );
            tail.push((id.clone(), t));
        }
    }
    let mut n = sum_text::first_list(k, plan.loose());
    // Whether rounds are staged (see `SharedRound`): the same for every round of the query.
    let mut staged = segments.len() > 1
        && plan.shares()
        && segments.iter().all(|s| s.can_stage(&plan))
        && sum_text::first_shared_list(k).is_some();
    if staged {
        n = sum_text::first_shared_list(k);
    }
    // ANN and BM25 contend for cores while independently fetching and decoding
    // remote data. Give the text round one share of the query's compute capacity.
    let threads = if parallel {
        let cpus = std::thread::available_parallelism().map_or(2, usize::from);
        let shares = if outer.contends() {
            outer.cpu_shares
        } else {
            1
        };
        cpus.div_ceil(shares).min(segments.len()).max(1)
    } else {
        1
    };
    let mut round = 0;
    let started = std::time::Instant::now();
    while let Some(list) = n {
        // A two-clause `Sum` over several segments runs as a staged round: the segments share one
        // floor per clause, so each prunes against the namespace's best rows, not its own (see
        // `SharedRound`).
        let shared = staged && list != sum_text::ALL_MATCHES;
        if shared {
            sum_text::STAGED_ROUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let rounds = if parallel && segments.len() > 1 {
            sum_text::PARALLEL_ROUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            parallel_round(
                &segments,
                &skeleton,
                q,
                list,
                k,
                round > 0,
                shared.then_some(&tail),
                threads,
            )
            .await?
        } else if shared {
            sum_text::SEQUENTIAL_ROUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let tail_totals: Vec<f64> = tail.iter().map(|(_, t)| *t).collect();
            let round = sum_text::SharedRound::new(&plan, segments.len(), 1, list, k, tail_totals);
            // One worker drives every segment at once, so their I/O overlaps.
            round.work(&segments, state, &plan, segments.len()).await?;
            round.results()?.into_iter().map(Some).collect()
        } else {
            sum_text::SEQUENTIAL_ROUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // The segments' I/O overlaps on this thread: a cold store costs one round trip per
            // round, not one per segment.
            futures::future::try_join_all(
                segments
                    .iter()
                    .map(|s| s.candidates(state, &plan, list, k, round > 0)),
            )
            .await?
        };
        crate::ann::stage(started, &format!("sum round {round} list {list}"));
        // A segment that cannot prove its boosted rows needs the full scorer.
        let Some(rounds) = rounds.into_iter().collect::<Option<Vec<_>>>() else {
            break;
        };
        let mut totals: Vec<f64> = tail.iter().map(|(_, t)| *t).collect();
        let mut bound = 0f64;
        let mut at_least = 0f64;
        let mut exhaustive = true;
        for r in &rounds {
            totals.extend(r.rows.iter().map(|(_, t)| *t));
            bound = bound.max(r.bound);
            at_least = at_least.max(r.at_least);
            exhaustive &= r.exhaustive;
        }
        if let Some(floor) = sum_text::accept(&mut totals, k, bound, at_least, exhaustive) {
            sum_text::record(Some(round));
            let presets =
                futures::future::try_join_all(segments.iter().zip(&rounds).map(|(s, r)| {
                    let plan = &plan;
                    async move {
                        // Rows above the floor win. Rows that tie at it compete on ID, and a
                        // segment's `k` lowest IDs among them are all it can contribute, so a huge
                        // tie (every matching row scoring alike) never hydrates every row.
                        let mut rows: RoaringBitmap = r
                            .rows
                            .iter()
                            .filter(|(_, t)| *t > floor)
                            .map(|(row, _)| *row)
                            .collect();
                        let mut tied: Vec<u32> = r
                            .rows
                            .iter()
                            .filter(|(_, t)| *t > 0.0 && *t == floor)
                            .map(|(row, _)| *row)
                            .collect();
                        if tied.len() > k {
                            s.ensure_id_order(state).await?;
                            tied.sort_unstable();
                            tied.truncate(k);
                        }
                        rows.extend(tied);
                        Ok::<_, ApiError>((s.winners(plan, &rows).await?, rows))
                    }
                }))
                .await?;
            return hydrate_segments(
                store,
                state,
                q,
                clauses,
                false,
                false,
                k,
                columns,
                threshold,
                out,
                Some(presets),
            )
            .await;
        }
        n = sum_text::next_list(list, plan.docs.iter().any(|d| d.stream.is_some()));
        if shared && !plan.docs.is_empty() {
            // A staged round bounds a row-wise term by its attribute's largest value, which cannot
            // prove an answer the term rivals the text in. The ladder's streams list the rows with
            // the largest values instead, so a failed staged round hands the query to the ladder.
            staged = false;
            n = sum_text::first_list(k, plan.loose());
        }
        // Several streams that no depth the ladder reaches can make enough (boosts that offset each
        // other, so every row stays near the same total) would only repeat rounds the scan then
        // repeats: go straight to it.
        if let Some(kth) = sum_text::kth_total(&mut totals, k)
            && let Some(bounds) = rounds
                .iter()
                .map(|r| r.depth_bounds)
                .collect::<Option<Vec<_>>>()
            && !(0..sum_text::DEPTHS.len()).any(|i| bounds.iter().all(|b| b[i] < kth))
        {
            n = None;
        }
        // Scoring every matching row proves a row-wise term's rows only when the bound for rows
        // that match no text stays under the `k`th total already found, which it cannot when a
        // boost dominates the text (then the all-rows scorer is cheaper).
        if n == Some(sum_text::ALL_MATCHES)
            && plan.docs.iter().any(|d| d.stream.is_some())
            && sum_text::kth_total(&mut totals, k).is_none_or(|kth| kth <= plan.unmatched_bound())
        {
            n = None;
        }
        round += 1;
    }
    sum_text::record(None);
    if parallel && let Some(declined) = declined {
        declined.store(true, std::sync::atomic::Ordering::Relaxed);
        return Ok(out);
    }
    hydrate_segments(
        store, state, q, clauses, true, false, k, columns, threshold, out, None,
    )
    .await
}
/// One round of a `Sum` over several segments, fanned out: a worker permit, one blocking thread,
/// and scoped threads that each take a share of the segments (their I/O overlaps within a
/// thread, their CPU across threads). Costs are charged to the query as on the worker pool.
/// A `shared` round is one fan-out whose segments meet at the barriers of a `SharedRound`; every
/// segment is driven at once (a thread drives its share of them together).
#[allow(clippy::too_many_arguments)]
async fn parallel_round(
    segments: &std::sync::Arc<Vec<sum_text::SegmentSum>>,
    skeleton: &std::sync::Arc<NamespaceState>,
    q: &QueryRequest,
    list: usize,
    k: usize,
    streams: bool,
    shared: Option<&Vec<(Id, f64)>>,
    threads: usize,
) -> Result<Vec<Option<sum_text::Candidates>>, ApiError> {
    let context = crate::read_cache::context().expect("parallel rounds run under a read context");
    let permit = context
        .cache
        .workers
        .clone()
        .acquire_owned()
        .await
        .map_err(segment::index_error)?;
    // One counted, stoppable blocking thread per share of the segments, on the shared runtime
    // (never a reactor's own, which a query first polled inline would otherwise capture): their
    // I/O overlaps within a thread, their CPU across threads.
    let _permit = permit;
    let runtime = crate::query_worker::shared_runtime();
    let q = std::sync::Arc::new(q.clone());
    // A staged round is one `SharedRound` that every share's segments meet at.
    let round = shared.map(|tail| {
        let mut clauses = vec![];
        if let Some(rank) = &q.rank_by {
            text_clauses(rank, &mut clauses);
        }
        let plan = sum_clauses(skeleton, &q, &clauses);
        let tail_totals: Vec<f64> = tail.iter().map(|(_, t)| *t).collect();
        std::sync::Arc::new(sum_text::SharedRound::new(
            &plan,
            segments.len(),
            threads,
            list,
            k,
            tail_totals,
        ))
    });
    let shares: Vec<_> = (0..threads)
        .map(|t| {
            let (segments, skeleton, q, context, round) = (
                segments.clone(),
                skeleton.clone(),
                q.clone(),
                context.clone(),
                round.clone(),
            );
            crate::query_worker::block_on_owned(runtime.clone(), async move {
                if let Some(round) = &round {
                    round.share_started();
                }
                let mut clauses = vec![];
                if let Some(rank) = &q.rank_by {
                    text_clauses(rank, &mut clauses);
                }
                let plan = sum_clauses(&skeleton, &q, &clauses);
                // A staged round's shares claim segments from the round's queue; the others take a
                // fixed stripe.
                if let Some(round) = &round {
                    // The most segments a thread's stage keeps waiting on I/O at once is the
                    // stripe a thread used to own.
                    let window = segments.len().div_ceil(threads);
                    let work = round.work(&segments, &skeleton, &plan, window);
                    let done = crate::warm_graph::measure_cpu(
                        context.cpu_nanos.clone(),
                        crate::read_cache::scope(context.clone(), work),
                    )
                    .await;
                    if let Err(e) = done {
                        round.fail(e);
                    }
                    return vec![];
                }
                let mine: Vec<usize> = (t..segments.len()).step_by(threads).collect();
                let work = futures::future::join_all(mine.iter().map(|&i| {
                    let (plan, skeleton) = (&plan, &skeleton);
                    let segment = &segments[i];
                    async move { segment.candidates(skeleton, plan, list, k, streams).await }
                }));
                let done = crate::warm_graph::measure_cpu(
                    context.cpu_nanos.clone(),
                    crate::read_cache::scope(context.clone(), work),
                )
                .await;
                mine.into_iter().zip(done).collect::<Vec<_>>()
            })
        })
        .collect();
    let mut slots: Vec<Option<Result<Option<sum_text::Candidates>, ApiError>>> =
        (0..segments.len()).map(|_| None).collect();
    let watch = async {
        if let Some(round) = &round {
            round.watch_starts().await;
        }
    };
    let (shares, ()) = futures::future::join(futures::future::join_all(shares), watch).await;
    for share in shares {
        let share = share
            .map_err(segment::index_error)?
            .ok_or_else(|| ApiError::new(503, "server is shutting down"))?;
        for (i, result) in share {
            slots[i] = Some(result);
        }
    }
    if let Some(round) = &round {
        // A round whose every segment finished stands, even if a late share's start watch
        // failed it afterwards: the queue no longer needs that share. Otherwise `results`
        // reports the round's failure.
        return Ok(round.results()?.into_iter().map(Some).collect());
    }
    slots
        .into_iter()
        .map(|slot| slot.expect("every segment ran"))
        .collect::<Result<Vec<_>, _>>()
}
async fn prepare_scalar(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    outer: Outer,
    threshold: Option<&Floors>,
    global: Option<GlobalSum>,
) -> Result<NamespaceState, ApiError> {
    let mut clauses = vec![];
    if let Some(rank) = &q.rank_by {
        text_clauses(rank, &mut clauses);
    }
    let plain_text = matches!(q.rank_by, Some(RankBy::Bm25 { .. }));
    let k = q.total().unwrap_or(10000) + q.offset;
    let per = q.limit.as_ref().and_then(Limit::per).is_some();
    let all = !plain_text || per;
    // The segments of a `Max` of BM25 clauses return each clause's top list, not every row.
    // The WAL tail still scores every live tail document under every clause.
    let clause_top = max_of_text(q.rank_by.as_ref()) && !per;
    let mut out = result_state(state);
    let mut columns: BTreeSet<_> = state
        .schema
        .iter()
        .filter(|(name, cfg)| {
            cfg.data_type
                .as_ref()
                .is_none_or(|t| t.dimensions().is_none())
                || q.compute_attributes.is_some()
                || match &q.include_attributes {
                    Some(IncludeAttributes::All(true)) => true,
                    Some(IncludeAttributes::Names(names)) => names.contains(name),
                    _ => q
                        .exclude_attributes
                        .as_ref()
                        .is_some_and(|names| !names.contains(name)),
                }
        })
        .map(|(name, _)| name.clone())
        .collect();
    if ids_only(q, outer) {
        columns.clear();
    }
    for clause in &clauses {
        out.scores.entry(rank_key(clause)).or_default();
    }
    let segment_started = std::time::Instant::now();
    // A `Sum` of BM25 clauses is decided from short per-clause lists when they prove the answer
    // (see `sum_text`); the segments are hydrated after the tail has scored its documents.
    let (sum_plan, parallel, declined) = if let Some(global) = global {
        (
            Some(global.segments),
            global.parallel,
            Some(global.declined),
        )
    } else if sum_of_text(q.rank_by.as_ref()) && !per && sum_text::first_list(k, false).is_some() {
        let opened = sum_prepare(store, state, q, &clauses).await?;
        crate::ann::stage(segment_started, "sum prepare");
        (opened, false, None)
    } else {
        (None, false, None)
    };
    if sum_plan.is_none() {
        out = hydrate_segments(
            store, state, q, &clauses, all, clause_top, k, &columns, threshold, out, None,
        )
        .await?;
    }
    crate::ann::stage(segment_started, "bm25 segments+hydrate");
    if plain_text && state.docs.is_empty() {
        return Ok(out);
    }
    let tail_started = std::time::Instant::now();
    let analyzer = crate::text_tail::Analyzer::new(&state.schema);
    let prepared_queries: Vec<_> = clauses
        .iter()
        .map(|clause| {
            let RankBy::Bm25 {
                attribute,
                query,
                params,
            } = clause
            else {
                unreachable!()
            };
            let cfg = state.schema[attribute]
                .text_config()
                .expect("validated FTS");
            (
                attribute,
                rank_key(clause),
                bf_text::Query::new(
                    crate::text::tokens(query, &cfg),
                    crate::text::prefix(params.as_ref()),
                ),
                cfg,
            )
        })
        .collect();
    let fallback = bf_text::CorpusStats::default();
    let registry = crate::read_cache::context().and_then(|context| context.text_registry);
    let scorers: Vec<_> = prepared_queries
        .iter()
        .map(|(attribute, key, query, cfg)| {
            let mut scorer = bf_text::PreparedQuery::new(
                query,
                state.corpus.get(*attribute).unwrap_or(&fallback),
                cfg,
            );
            if let Some(registry) = &registry {
                registry.bind(attribute, &mut scorer);
            }
            (attribute, key, scorer)
        })
        .collect();
    // A plain BM25 rank needs only its global k + offset winners. Keeping every
    // tail score also cloned the rank key and allocated tree entries for misses.
    let top_key = (!all).then(|| rank_key(q.rank_by.as_ref().expect("plain BM25")));
    let mut best = BinaryHeap::new();
    if let Some(scores) = top_key.as_ref().and_then(|key| out.scores.get(key)) {
        for (id, score) in scores {
            offer(&mut best, id, *score, true, k);
        }
    }
    // Scoring walks every tail row, so it fans out over the query pool like the analysis does.
    // Each chunk keeps its own k best (the heap's order is total, ties broken by id), and the
    // chunks' winners are offered to the global heap, so the result does not depend on the split.
    let rows: Vec<(&Id, &std::sync::Arc<Document>)> = state.docs.iter().collect();
    let score_chunk =
        |first: usize, chunk: &[(&Id, &std::sync::Arc<Document>)]| -> Result<TailPart, ApiError> {
            let mut part = TailPart::default();
            for (offset, &(id, doc)) in chunk.iter().enumerate() {
                if !q
                    .filters
                    .as_ref()
                    .map(|f| filter::matches(f, Some(doc), None, &state.schema))
                    .transpose()?
                    .unwrap_or(true)
                {
                    continue;
                }
                let summary = (!scorers.is_empty()).then(|| analyzer.tail_at(first + offset, doc));
                for (index, (attribute, _, scorer)) in scorers.iter().enumerate() {
                    let score = summary
                        .as_ref()
                        .expect("text clause")
                        .fields
                        .get(**attribute)
                        .map_or(0.0, |terms| {
                            scorer.score(terms, || analyzer.tokens_of(doc, attribute))
                        }) as f64;
                    if top_key.is_some() {
                        if score > 0.0 {
                            offer(&mut part.best, id, score, true, k);
                        }
                    } else {
                        part.scores.push((index, id.clone(), score));
                    }
                }
                if all {
                    part.docs.push((id.clone(), doc.clone()));
                }
            }
            Ok(part)
        };
    // Fan out once serial scoring costs milliseconds. Round TW3 measured 0.65 to 1.3 us a row on
    // one thread (195 to 385 ms over 300,000 rows), so 4,096 rows is 3 to 5 ms, two orders of
    // magnitude above a pool dispatch, while tails under it (a few milliseconds at most) stay on
    // the calling thread.
    let parts: Vec<TailPart> = if rows.len() >= 4096 && crate::fan_out() {
        // Capture the pool explicitly: async reads can resume on an I/O worker, and global
        // Rayon would spend CPU the query pool's budget does not cover.
        let pool = crate::query_worker::workers();
        let chunks = pool.current_num_threads().saturating_sub(1).max(1);
        let size = rows.len().div_ceil(chunks);
        pool.install(|| {
            rows.par_chunks(size)
                .enumerate()
                .map(|(n, chunk)| score_chunk(n * size, chunk))
                .collect::<Result<_, _>>()
        })?
    } else {
        vec![score_chunk(0, &rows)?]
    };
    for part in parts {
        for hit in part.best {
            offer(&mut best, &hit.id, hit.score, true, k);
        }
        for (index, id, score) in part.scores {
            out.scores
                .entry(scorers[index].1.clone())
                .or_default()
                .insert(id, score);
        }
        out.docs.extend(part.docs);
    }
    if let Some(key) = top_key {
        let scores: BTreeMap<_, _> = best.into_iter().map(|hit| (hit.id, hit.score)).collect();
        out.docs.retain(|id, _| scores.contains_key(id));
        for id in scores.keys() {
            if let Some(doc) = state.docs.get(id) {
                out.docs.insert(id.clone(), doc.clone());
            }
        }
        out.scores.insert(key, scores);
    }
    if let Some(plan) = sum_plan {
        let started = std::time::Instant::now();
        out = sum_finish(
            store, state, q, &clauses, plan, k, &columns, threshold, parallel, outer, declined, out,
        )
        .await?;
        crate::ann::stage(started, "bm25 sum lists+hydrate");
    }
    crate::ann::stage(tail_started, "bm25 tail total");
    crate::sparse::tail_scores(q.rank_by.as_ref(), &state.docs, &mut out);
    crate::pattern::tail_scores(q.rank_by.as_ref(), &state.docs, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod floors_tests {
    use super::sum_text::Step::Mul;
    use super::*;

    #[test]
    fn combined_kth_raises_every_clause_floor_divided_by_its_weights_and_never_overshoots() {
        // Clause 0 is weighted 2 then 3 (scaled = 3 * (2 * s)), clause 1 is plain.
        let floors = Floors::new(2, vec![vec![Mul(2.0), Mul(3.0)], vec![]]);
        floors.offer([9.0, 7.0].into_iter());
        assert!(floors.clause(1).floor() <= 7.0 && floors.clause(1).floor() > 6.99);
        assert!(floors.clause(0).floor() <= 7.0 / 6.0 && floors.clause(0).floor() > 1.16);
        // Fewer than k rows known: nothing is raised.
        let early = Floors::new(3, vec![vec![]]);
        early.offer([9.0, 7.0].into_iter());
        assert_eq!(early.clause(0).floor(), 0.0);
        // A later, lower batch never lowers a floor; a higher one raises it.
        floors.offer([1.0, 2.0].into_iter());
        assert!(floors.clause(1).floor() > 6.99);
        floors.offer([20.0, 30.0].into_iter());
        assert!(floors.clause(1).floor() > 19.9);
        // Every score that reaches the kth survives the floor (ties included).
        let f = floors.clause(0).floor();
        assert!(sum_text::scaled(&[Mul(2.0), Mul(3.0)], f) <= 20.0);
    }
}

#[cfg(test)]
mod ties_tests {
    use super::*;
    fn hits(scores: &[f32]) -> Vec<bf_text::SearchHit> {
        scores
            .iter()
            .enumerate()
            .map(|(row, &score)| bf_text::SearchHit {
                row: row as u32,
                score,
            })
            .collect()
    }
    #[test]
    fn cutoff_ties_are_complete_only_when_the_list_ends_below_the_kth_score() {
        // k = 2, asked for 3: the third hit ties the second, so more rows may tie too.
        assert!(!ties_complete(&hits(&[5.0, 4.0, 4.0]), 2, 3, &[]));
        // The third hit is strictly lower: every row tied with the second is already present.
        assert!(ties_complete(&hits(&[5.0, 4.0, 3.0]), 2, 3, &[]));
        // Fewer hits than asked for: the clause is exhausted.
        assert!(ties_complete(&hits(&[5.0, 4.0, 4.0]), 2, 4, &[]));
        assert!(ties_complete(&hits(&[]), 2, 3, &[]));
        // A widened list that ends below the tie is complete, and one that ends on it is not.
        assert!(ties_complete(
            &hits(&[5.0, 4.0, 4.0, 4.0, 1.0, 1.0]),
            2,
            6,
            &[]
        ));
        assert!(!ties_complete(&hits(&[4.0; 6]), 2, 6, &[]));
        assert!(ties_complete(&hits(&[4.0]), 0, 1, &[]));
    }
}

#[cfg(test)]
mod rank_key_tests {
    use super::*;

    /// A multi-leg request with an ANN leg forks and divides cores while cores are spare, warm or
    /// cold and on any store; under saturation, and for a single-leg request, it does neither.
    #[test]
    fn hybrid_requests_contend_only_while_cores_are_spare() {
        use std::sync::atomic::Ordering::Relaxed;
        let leg = |rank: serde_json::Value| serde_json::json!({"rank_by": rank});
        let hybrid: QueryRequest = serde_json::from_value(serde_json::json!({
            "queries": [leg(serde_json::json!(["text", "BM25", "a"])),
                        leg(serde_json::json!(["vector", "ANN", [0.0, 1.0]]))],
            "rerank_by": ["RRF", {"rank_constant": 60}],
        }))
        .unwrap();
        let single: QueryRequest =
            serde_json::from_value(leg(serde_json::json!(["vector", "ANN", [0.0, 1.0]]))).unwrap();
        // Queries in flight are process-wide: add enough to saturate, then take them back.
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let before = crate::QUERIES_IN_FLIGHT.load(Relaxed);
        let spare = Outer::of(&hybrid).contends();
        let single_leg = Outer::of(&single).contends();
        crate::QUERIES_IN_FLIGHT.fetch_add(cpus + 1, Relaxed);
        let saturated = Outer::of(&hybrid).contends();
        crate::QUERIES_IN_FLIGHT.fetch_sub(cpus + 1, Relaxed);
        // Concurrent tests may hold permits of their own, so `spare` is only checked when none do.
        if before == 0 {
            assert!(spare, "a lone hybrid request forks");
        }
        assert!(!single_leg, "a single-leg request has nothing to fork");
        assert!(!saturated, "a saturated server runs the legs inline");
    }

    #[test]
    fn named_id_projects_the_same_attributes_as_default_ids_only() {
        let state = NamespaceState {
            schema: serde_json::from_value(serde_json::json!({
                "id": {"type": "uint"},
                "text": {"type": "string"},
                "vector": {"type": "[2]f16", "ann": true}
            }))
            .unwrap(),
            ..Default::default()
        };
        let default: QueryRequest = serde_json::from_value(serde_json::json!({
            "rank_by": ["vector", "ANN", [0.1, 0.2]], "top_k": 10
        }))
        .unwrap();
        let mut named = default.clone();
        named.include_attributes = Some(IncludeAttributes::Names(vec!["id".into()]));
        let mut none = default.clone();
        none.include_attributes = Some(IncludeAttributes::All(false));
        for narrow in [false, true] {
            assert!(
                projection_columns(
                    &state,
                    &none,
                    Outer {
                        narrow,
                        groups: false,
                        cpu_shares: 1,
                    }
                )
                .is_empty()
            );
            assert!(
                projection_columns(
                    &state,
                    &default,
                    Outer {
                        narrow,
                        groups: false,
                        cpu_shares: 1,
                    }
                )
                .is_empty()
            );
            assert_eq!(
                projection_columns(
                    &state,
                    &default,
                    Outer {
                        narrow,
                        groups: false,
                        cpu_shares: 1,
                    }
                ),
                projection_columns(
                    &state,
                    &named,
                    Outer {
                        narrow,
                        groups: false,
                        cpu_shares: 1,
                    }
                )
            );
        }
        named.include_attributes = Some(IncludeAttributes::Names(vec!["id".into(), "text".into()]));
        assert_eq!(
            projection_columns(
                &state,
                &named,
                Outer {
                    narrow: true,
                    groups: false,
                    cpu_shares: 1,
                }
            ),
            BTreeSet::from(["text".into()])
        );
    }

    #[test]
    fn vector_keys_preserve_float_bits_and_unambiguous_rank_identity() {
        let values = [0.0f32, -0.0, 1.5, -3.25e-7, f32::MAX, 7.0e-45];
        let rank: RankBy =
            serde_json::from_value(serde_json::json!(["vector", "ANN", values])).unwrap();
        let key = rank_key(&rank);
        assert_eq!(&key[..2], &[0xff, 0]);
        assert_eq!(&key[2..10], &6u64.to_le_bytes());
        assert_eq!(&key[10..16], b"vector");
        let decoded: Vec<u32> = key[16..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(decoded, values.map(f32::to_bits));
        let shapes = [
            serde_json::json!(["v", "ANN", [0.0]]),
            serde_json::json!(["v", "ANN", [-0.0]]),
            serde_json::json!(["v", "kNN", [0.0]]),
            serde_json::json!(["v:", "ANN", [0.0]]),
            serde_json::json!(["v", "ANN", [0.0, 0.0]]),
            serde_json::json!(["id", "asc"]),
            serde_json::json!(["text", "BM25", "v"]),
        ];
        let keys: BTreeSet<_> = shapes
            .iter()
            .map(|shape| rank_key(&serde_json::from_value(shape.clone()).unwrap()))
            .collect();
        assert_eq!(keys.len(), shapes.len());
        assert_eq!(rank_key(&rank.clone()), key);
    }
}

#[cfg(test)]
mod union_truth_tests {
    use super::*;
    fn answer(rows: &[(&str, f64)]) -> QueryResponse {
        let mut r: QueryResponse = serde_json::from_value(serde_json::json!({
            "rows": [], "performance": {"cache_hit_ratio":0.0,"cache_temperature":"cold",
            "server_total_ms":0,"query_execution_ms":0,"exhaustive_search_count":0,
            "approx_namespace_size":0},
            "billing": {"billable_logical_bytes_queried":0,"billable_logical_bytes_returned":0}
        }))
        .unwrap();
        r.result.rows = Some(
            rows.iter()
                .map(|(id, d)| {
                    let mut row = Document::new();
                    row.insert("id".into(), serde_json::json!(id));
                    row.insert("$dist".into(), serde_json::json!(d));
                    row
                })
                .collect(),
        );
        r
    }
    fn ids(r: &QueryResponse) -> Vec<String> {
        r.result
            .rows
            .iter()
            .flatten()
            .map(|r| r["id"].to_string())
            .collect()
    }
    #[test]
    fn union_truth_is_the_exact_top_k_of_everything_any_answer_found() {
        let graph = answer(&[("a", 0.1), ("c", 0.3), ("d", 0.4)]);
        let ivf = answer(&[("a", 0.1), ("b", 0.2), ("e", 0.5)]);
        let truth = union_truth(&[&graph, &ivf]).unwrap();
        assert_eq!(ids(&truth), ["\"a\"", "\"b\"", "\"c\""]);
        // The graph missed `b`, which the other answer found: it loses recall; IVF misses `c`.
        assert!((recall(&graph, &truth) - 2. / 3.).abs() < 1e-12);
        assert!((recall(&ivf, &truth) - 2. / 3.).abs() < 1e-12);
    }
    #[test]
    fn ties_break_by_id_and_a_row_without_a_distance_declines() {
        let a = answer(&[("b", 0.1), ("a", 0.1)]);
        assert_eq!(ids(&union_truth(&[&a]).unwrap()), ["\"a\"", "\"b\""]);
        let mut bad = answer(&[("a", 0.1)]);
        bad.result.rows.as_mut().unwrap()[0].remove("$dist");
        assert!(union_truth(&[&bad]).is_none());
    }
}

#[cfg(test)]
mod fused_tests {
    use super::*;
    use serde_json::json;

    fn request(body: serde_json::Value) -> QueryRequest {
        serde_json::from_value(body).unwrap()
    }
    fn leg(include: serde_json::Value) -> serde_json::Value {
        json!({"rank_by": ["title", "BM25", "x"], "limit": 50, "include_attributes": include})
    }

    #[test]
    fn same_names_on_every_leg_defer_hydration() {
        let r = request(
            json!({"queries": [leg(json!(["title", "text"])), leg(json!(["text", "title"]))],
                               "rerank_by": ["RRF"], "limit": 10}),
        );
        assert_eq!(
            fused_attributes(&r),
            Some(vec!["text".into(), "title".into()])
        );
    }

    #[test]
    fn everything_else_hydrates_in_the_legs() {
        let two = |a: serde_json::Value, b: serde_json::Value, extra: serde_json::Value| {
            let mut body = json!({"queries": [a, b], "rerank_by": ["RRF"], "limit": 10});
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            request(body)
        };
        let same = || (leg(json!(["title"])), leg(json!(["title"])));
        // Different names, ID only, and no projection.
        assert!(
            fused_attributes(&two(leg(json!(["title"])), leg(json!(["text"])), json!({})))
                .is_none()
        );
        assert!(
            fused_attributes(&two(leg(json!(["id"])), leg(json!(["id"])), json!({}))).is_none()
        );
        assert!(fused_attributes(&two(leg(json!(false)), leg(json!(false)), json!({}))).is_none());
        // Groups at the top level, a top-level projection, and no rerank.
        let (a, b) = same();
        assert!(
            fused_attributes(&two(
                a,
                b,
                json!({"limit": {"total": 10, "per": {"attributes": ["n"], "limit": 1}}})
            ))
            .is_none()
        );
        let (a, b) = same();
        assert!(fused_attributes(&two(a, b, json!({"include_attributes": ["title"]}))).is_none());
        let (a, b) = same();
        assert!(fused_attributes(&two(a, b, json!({"rerank_by": null}))).is_none());
        // A leg with a filter keeps every column anyway.
        let mut filtered = leg(json!(["title"]));
        filtered["filters"] = json!(["n", "Gt", 1]);
        assert!(fused_attributes(&two(filtered, leg(json!(["title"])), json!({}))).is_none());
        let (a, b) = same();
        assert!(fused_attributes(&two(a, b, json!({}))).is_some());
    }
}
