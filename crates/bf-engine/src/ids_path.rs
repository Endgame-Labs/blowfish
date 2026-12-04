//! The typed ID-only query path: a plain approximate vector query that the resident warm graph
//! serves, answered from the graph's `(row, distance)` hits to the response's `(ID, distance)`
//! pairs with no `Document`, attribute map, request clone, or second pass of the general result
//! evaluator. It is an exact shortcut: whenever any condition of the general path is not
//! plainly met, [`Engine::query_ids`] returns `None` and the caller runs [`Engine::query`], which
//! produces the same answer by the long way (the tests compare the two byte for byte).
use crate::{Engine, NamespaceState, lineage, query_worker, storage_error, warm_graph};
use bf_types::{
    ApiError, Consistency, DistanceMetric, IdRef, IncludeAttributes, QueryPerformance,
    QueryRequest, RankBy,
};
use std::{sync::Arc, time::Instant};

/// The answer of [`Engine::query_ids`]: the rows and the measured performance. Write it with
/// [`IdsAnswer::write_json`].
pub struct IdsAnswer {
    pub(crate) hits: Vec<(IdRef, f64)>,
    pub(crate) performance: QueryPerformance,
}
impl IdsAnswer {
    /// The `(ID, distance)` of every row, nearest first.
    pub fn rows(&self) -> &[(IdRef, f64)] {
        &self.hits
    }
    /// The measured performance.
    pub fn performance(&self) -> &QueryPerformance {
        &self.performance
    }
    /// Append the response body: the bytes [`Engine::query`]'s response serializes to.
    /// `false` (with `out` unchanged) when a distance is not a finite number.
    pub fn write_json(&self, out: &mut Vec<u8>) -> bool {
        bf_types::QueryResponse::write_id_rows(out, &self.hits, &self.performance)
    }
}

/// The most tiers (a base and its deltas) the typed path merges.
const MAX_TIERS: usize = 4;

/// The parts of a plain ID-only request the typed path reads: `(attribute, vector, k)`.
fn plain_shape(request: &QueryRequest) -> Option<(&str, &[f32], usize)> {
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
    // answer as no attribute does; any other name returns a column and takes the general path.
    let ids_only = match &request.include_attributes {
        None | Some(IncludeAttributes::All(false)) => true,
        Some(IncludeAttributes::Names(names)) => names.iter().all(|name| name == "id"),
        Some(IncludeAttributes::All(true)) => false,
    };
    (ids_only
        && (1..=256).contains(&k)
        && request.limit.is_none()
        && request.offset == 0
        && request.filters.is_none()
        && request.exclude_attributes.is_none()
        && request.compute_attributes.is_none()
        && request.aggregate_by.is_none()
        && request.group_by.is_none()
        && request.queries.is_none()
        && request.rerank_by.is_none()
        && request.distance_metric.is_none()
        && request.extra.is_empty()
        // `vector_encoding` names how returned vectors are encoded, and an ID-only answer returns none.
        && match request.consistency {
            Consistency::Strong => true,
            // The general path rejects any other bound; it reports the error.
            Consistency::Eventual { max_staleness_seconds } => {
                (1..=3600).contains(&max_staleness_seconds)
            }
        })
    .then_some((attribute.as_str(), vector.as_slice(), k))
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
    let mut heap = std::collections::BinaryHeap::new();
    // A table of strings that are not all UUIDs keeps every string as text, tail included.
    let text = hits.iter().any(|(id, _)| matches!(id, IdRef::Str(_)));
    for (id, distance) in hits {
        crate::indexed::offer(&mut heap, &id.to_id(), distance, false, k);
    }
    crate::indexed::score_tail(
        state,
        None,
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
        let Some((attribute, vector, k)) = plain_shape(request) else {
            return Ok(None);
        };
        if !query_worker::is_reactor() {
            return Ok(None);
        }
        let start = Instant::now();
        let Some(handle) = self.0.namespaces.load().get(ns).cloned() else {
            return Ok(None);
        };
        let state = handle.state.load();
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
        let search = {
            let cpu = cpu.clone();
            let state = &state;
            async move {
                let started = warm_graph::thread_cpu();
                let result = async {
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
                    Some(found)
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
        let hits: Vec<(IdRef, f64)> = hits
            .into_iter()
            .map(|(id, distance)| (id, f64::from(distance)))
            .collect();
        // The unindexed tail: every live tail document is scored with the general path's
        // kernel and competes with the graph's rows, in the evaluator's order.
        let hits = if state.docs.is_empty() {
            hits
        } else {
            let tail = self.0.read_cache.tail_vectors.clone();
            let Some(merged) = merge_tail(&state, attribute, vector, k, hits, &tail) else {
                return Ok(None);
            };
            merged
        };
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
        let stats = bf_storage::CacheStats::default().snapshot();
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
        Ok(Some(IdsAnswer { hits, performance }))
    }
}
