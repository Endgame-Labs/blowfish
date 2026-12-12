//! Round G50: one walk across a base and its delta tiers.
//!
//! A plan of several tiers (a recluster's base and the delta slabs after it) used to walk each
//! tier's graph and rerank each tier's shortlist. A delta of a few percent of the rows walked
//! nearly the base's beam, so it cost nearly as much (Round G49: 45 to 49 percent of the walk
//! and rerank). [`Stitched`] joins the tiers' graphs with bridges (`bf_vector::warm_graph::Stitch`)
//! so one beam, one shortlist, and one exact rerank answer for the whole plan.
//!
//! A `Stitched` is derived and disposable: it is a function of the ordered member graphs. It lives
//! in the hub's entry (the largest graph), so it goes with the hub, and a replaced member leaves it
//! stale: the weak pointers no longer match the plan, and the per-tier walk serves until a new one
//! is built. Rows the plan shadows are not baked in: each query passes its tiers' live masks.
use super::*;
use bf_vector::warm_graph::Stitch;

/// The graphs of a plan joined by bridges, with the walk scratch for the union.
pub(super) struct Stitched {
    /// The members' entries in stitch order (the hub first), held weakly: a replaced member makes
    /// this stale, and must not stay alive for it.
    members: Vec<std::sync::Weak<Entry>>,
    stitch: Stitch,
    scratch: Mutex<Vec<HotScratch>>,
    /// What the bridges and one-bit codes cost: shared with the stitch this one was reused from
    /// (Round G52), so the bytes stay charged while either holds them.
    _bridges: Arc<Reservation>,
    /// The walk scratch this stitch retains.
    _scratch: Reservation,
}
/// A shortlisted row's cluster, ordinal, and norm in its slab.
type Located = (usize, usize, bf_vector::CosineNorm);
/// A plan's entries in stitch order, each with its index in the plan's tier order.
pub(super) type Ordered = Vec<(usize, Arc<Entry>)>;

/// The entries of a plan in stitch order: the largest graph first (it is the hub every delta is
/// bridged to), ties in tier order.
pub(super) fn ordered(entries: Vec<Arc<Entry>>) -> Ordered {
    let mut ordered: Ordered = entries.into_iter().enumerate().collect();
    ordered.sort_by(|a, b| b.1.graph.len().cmp(&a.1.graph.len()).then(a.0.cmp(&b.0)));
    ordered
}
impl Stitched {
    fn matches(&self, ordered: &Ordered) -> bool {
        self.members.len() == ordered.len()
            && self
                .members
                .iter()
                .zip(ordered)
                .all(|(weak, (_, entry))| std::sync::Weak::as_ptr(weak) == Arc::as_ptr(entry))
    }
    /// Whether every member is a ready graph of the cache: the plan that serves, as opposed to
    /// one a replay is verifying with a candidate graph that is not swapped in yet.
    fn serving(&self, ready: &[*const Entry]) -> bool {
        self.members
            .iter()
            .all(|m| ready.contains(&std::sync::Weak::as_ptr(m)))
    }
    fn stale(&self) -> bool {
        self.members.iter().any(|m| m.strong_count() == 0)
    }
    #[cfg(test)]
    pub(super) fn members_match(&self, ordered: &Ordered) -> bool {
        self.matches(ordered)
    }
    /// Bytes this stitch holds: the bridges, the deltas' one-bit codes, and its scratch.
    #[cfg(test)]
    pub(super) fn reserved(&self) -> u64 {
        self._bridges.0 + self._scratch.0
    }
    /// Whether the two stitches hold the same bridge bytes (one reused from the other).
    #[cfg(test)]
    pub(super) fn shares_bridges_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self._bridges, &other._bridges)
    }
    #[cfg(test)]
    pub(super) fn resident_bytes(&self) -> u64 {
        self.stitch.resident_bytes()
    }
}
/// The most stitches a hub holds: the plan that serves and the plan a replay is verifying.
const SLOTS: usize = 2;
/// The diagnostics of the stitches a hub entry holds, for the status endpoint.
pub(super) fn status(attribute: &str, hub: &Entry) -> Vec<serde_json::Value> {
    let slot = hub.stitched.lock().unwrap_or_else(|e| e.into_inner());
    slot.iter()
        .filter(|s| !s.stale())
        .map(|s| {
            serde_json::json!({
                "attribute": attribute,
                "tiers": s.members.len(),
                "resident_bytes": s.stitch.resident_bytes(),
                "reserved_bytes": s._bridges.0 + s._scratch.0,
            })
        })
        .collect()
}
/// Drop the stitches of `hub` that have a replaced or evicted member: their bridges point at
/// nothing, and the charge goes now.
pub(super) fn sweep(hub: &Entry) {
    let mut slot = hub.stitched.lock().unwrap_or_else(|e| e.into_inner());
    slot.retain(|s| !s.stale());
}
/// The stitch of exactly these entries, if one is built.
pub(super) fn find(ordered: &Ordered) -> Option<Arc<Stitched>> {
    let hub = &ordered.first()?.1;
    let mut slot = hub.stitched.lock().unwrap_or_else(|e| e.into_inner());
    slot.retain(|s| !s.stale());
    slot.iter().find(|s| s.matches(ordered)).cloned()
}
/// Whether a stitch of exactly these entries was refused for good (see [`refuse`]).
fn refused(ordered: &Ordered) -> bool {
    let mut slot = ordered[0]
        .1
        .stitch_refused
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    slot.retain(|set| set.iter().all(|m| m.strong_count() > 0));
    slot.iter().any(|set| {
        set.len() == ordered.len()
            && set
                .iter()
                .zip(ordered)
                .all(|(weak, (_, entry))| std::sync::Weak::as_ptr(weak) == Arc::as_ptr(entry))
    })
}
/// Remember that a stitch of these entries is refused: the same set is never built again.
fn refuse(ordered: &Ordered) {
    ordered[0]
        .1
        .stitch_refused
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(ordered.iter().map(|(_, e)| Arc::downgrade(e)).collect());
}
/// A failed stitch build: remembered and counted when the graphs cannot be joined at all, and
/// forgotten when it was only cancelled (a cancelled build is retried; this is not that).
fn record_failure(ordered: &Ordered, error: &bf_vector::Error) {
    if matches!(error, bf_vector::Error::Io(e) if e.kind() == std::io::ErrorKind::Interrupted) {
        return;
    }
    refuse(ordered);
    metrics::counter!("blowfish_warm_graph_stitch_refused_total").increment(1);
    tracing::info!(
        tiers = ordered.len(),
        %error,
        "warm graph tiers cannot be stitched; each tier keeps its own walk"
    );
}
#[cfg(test)]
pub(super) fn record_failure_for_test(ordered: &Ordered, error: &bf_vector::Error) {
    record_failure(ordered, error)
}
#[cfg(test)]
pub(super) fn refused_for_test(ordered: &Ordered) -> bool {
    refused(ordered)
}
#[cfg(test)]
pub(super) fn refuse_for_test(ordered: &Ordered) {
    refuse(ordered)
}
/// What a stitch of `ordered` is charged: `(retained, peak)` (see [`Stitch::reservation`]).
fn reservation(ordered: &Ordered, workers: usize, threads: usize) -> (u64, u64) {
    let hub = ordered[0].1.graph.len();
    let total: usize = ordered.iter().map(|(_, e)| e.graph.len()).sum();
    Stitch::reservation(
        hub,
        total - hub,
        ordered[0].1.graph.dims(),
        ordered[0].1.graph.euclidean(),
        workers,
        threads,
    )
}
/// Stitch a plan, unless one is built or memory does not allow it: from the bridges of a stitch
/// whose graphs this plan's replace when they cannot differ (see [`reuse`]), else by building them.
/// Builds run one at a time. `true` when the plan has a stitch on return. `candidate` is the graph
/// a replay is verifying in its tier's place (see [`install`] for the windows that restart).
pub(super) async fn ensure(
    engine: &Engine,
    ordered: &Ordered,
    candidate: Option<&Arc<Entry>>,
) -> bool {
    if ordered.len() < 2 {
        return false;
    }
    if find(ordered).is_some() {
        return true;
    }
    let cache = &engine.0.hot_graph;
    // Bridges that cannot differ need no build: no lock, no memory check, no pool.
    if reuse(engine, ordered, candidate) {
        return true;
    }
    let _building = cache.stitching.lock().await;
    if find(ordered).is_some() {
        return true;
    }
    if refused(ordered) {
        return false;
    }
    let workers = engine.0.config.query_concurrency.max(1);
    let threads = stitch_pool().current_num_threads();
    let (_, peak) = reservation(ordered, workers, threads);
    let limit = bf_alloc::memory_limit_bytes();
    let cap = limit.saturating_mul(4) / 5;
    if !memory_available(peak.saturating_add(build_floor(limit))) {
        return false;
    }
    let Some(mut reserved) =
        Reservation::new(peak, cap.saturating_sub(FOREGROUND.load(Ordering::Acquire)))
    else {
        return false;
    };
    let members: Vec<Arc<Entry>> = ordered.iter().map(|(_, e)| e.clone()).collect();
    let stop = engine.0.stop.clone();
    let running = engine.0.stop.track();
    let started = Instant::now();
    let built = tokio::task::spawn_blocking(move || {
        let _running = running;
        stitch_pool().install(|| {
            let _busy = bf_alloc::busy();
            let graphs: Vec<&HotGraph> = members.iter().map(|e| &e.graph).collect();
            Stitch::new(&graphs, &|| stop.stopping() || overcommitted())
        })
    })
    .await;
    let (stitch, stats) = match built {
        Ok(Ok(built)) => built,
        // The graphs cannot be joined (a cancelled build is retried; this is not that).
        Ok(Err(error)) => {
            record_failure(ordered, &error);
            return false;
        }
        Err(_) => return false,
    };
    let total: usize = ordered.iter().map(|(_, e)| e.graph.len()).sum();
    let scratch = workers as u64 * Stitch::scratch_bytes(total);
    let actual = HotGraph::with_margin(stitch.resident_bytes() + scratch + (1 << 20));
    // Charged exactly, even past the estimate (the memory is allocated: the next admission sees it).
    reserved.set(actual);
    let scratch = reserved.split(scratch.min(actual));
    install(
        cache,
        ordered,
        candidate,
        Stitched {
            members: ordered.iter().map(|(_, e)| Arc::downgrade(e)).collect(),
            stitch,
            scratch: Mutex::new(Vec::new()),
            _bridges: Arc::new(reserved),
            _scratch: scratch,
        },
    );
    tracing::info!(
        tiers = ordered.len(),
        rows = total,
        seconds = started.elapsed().as_secs_f64(),
        down_links = stats.down_links,
        up_links = stats.up_links,
        own_frame_tiers = stats.own_frame_deltas,
        max_coarsening = stats.max_coarsening,
        reserved_bytes = actual,
        "warm graph tiers stitched"
    );
    true
}
/// Make a stitch of `ordered` out of one already held for the same hub, when only the deltas'
/// own links differ (Round G52): a delta's first-pass graph and its finished graph carry the same
/// codes in the same row order, and bridges are a function of the hub and those codes, so the
/// finished graph's plan is stitched at once, with no build and no pool. `true` when it is.
/// Anything else (another hub, a repack, a reorder, another slab) is `false`: build instead.
fn reuse(engine: &Engine, ordered: &Ordered, candidate: Option<&Arc<Entry>>) -> bool {
    let cache = &engine.0.hot_graph;
    let sources: Vec<Arc<Stitched>> = {
        let slot = ordered[0]
            .1
            .stitched
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        slot.iter().filter(|s| !s.stale()).cloned().collect()
    };
    for source in sources {
        if source.members.len() != ordered.len() {
            continue;
        }
        let Some(old): Option<Vec<Arc<Entry>>> = source
            .members
            .iter()
            .map(std::sync::Weak::upgrade)
            .collect()
        else {
            continue;
        };
        if !Arc::ptr_eq(&old[0], &ordered[0].1) {
            continue;
        }
        let old_graphs: Vec<&HotGraph> = old.iter().map(|e| &e.graph).collect();
        let new_graphs: Vec<&HotGraph> = ordered.iter().map(|(_, e)| &e.graph).collect();
        let Some(stitch) = source.stitch.reuse(&old_graphs, &new_graphs) else {
            continue;
        };
        let workers = engine.0.config.query_concurrency.max(1);
        let total: usize = new_graphs.iter().map(|g| g.len()).sum();
        let limit = bf_alloc::memory_limit_bytes();
        let cap = limit.saturating_mul(4) / 5;
        // Only the walk scratch is new memory: the bridges are the source's, and stay charged.
        let Some(scratch) = Reservation::new(
            workers as u64 * Stitch::scratch_bytes(total),
            cap.saturating_sub(FOREGROUND.load(Ordering::Acquire)),
        ) else {
            return false;
        };
        install(
            cache,
            ordered,
            candidate,
            Stitched {
                members: ordered.iter().map(|(_, e)| Arc::downgrade(e)).collect(),
                stitch,
                scratch: Mutex::new(Vec::new()),
                _bridges: source._bridges.clone(),
                _scratch: scratch,
            },
        );
        tracing::info!(
            tiers = ordered.len(),
            rows = total,
            "warm graph tiers stitched by reusing the bridges of the graphs they replace"
        );
        return true;
    }
    false
}
/// Put a finished stitch in its hub's slots and restart the windows of the controllers whose plan
/// it changes.
///
/// The windows of the controllers whose plan changes restart: every member's for the serving plan
/// (`candidate` is `None`, or a candidate already swapped in), and only the candidate's for a plan
/// a replay is verifying, so installing it leaves the serving controller's samples alone.
fn install(cache: &Cache, ordered: &Ordered, candidate: Option<&Arc<Entry>>, stitched: Stitched) {
    let ready = cache.ready_entries();
    let serves = ordered.iter().all(|(_, e)| ready.contains(&Arc::as_ptr(e)));
    // The plan the controller measured is not the plan that will serve: its window restarts, so
    // the next samples measure the stitched walk. A plan that serves (a candidate already swapped
    // in counts) restarts every member's, the hub's shared controller included, so a window never
    // mixes per-tier and stitched samples.
    for (_, entry) in ordered {
        if !serves && candidate.is_some_and(|c| !Arc::ptr_eq(c, entry)) {
            continue;
        }
        entry
            .calibration
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .quality
            .restart_window();
    }
    // Another plan's stitch stays. When the hub is full, a stitch that is not the serving
    // plan's goes first (the oldest of them), so verifying two candidates at once never
    // pushes the serving stitch out; with none, the oldest goes.
    let mut slot = ordered[0]
        .1
        .stitched
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    slot.retain(|s| !s.stale());
    while slot.len() >= SLOTS {
        let at = slot.iter().position(|s| !s.serving(&ready)).unwrap_or(0);
        slot.remove(at);
    }
    slot.push(Arc::new(stitched));
}
/// The nearest `k` rows of the whole plan, exactly reranked, as `(tier, row, distance)` with the
/// tier's index in the plan's order, nearest first. `None` when the plan cannot answer.
pub(super) async fn ranked(
    vector: &[f32],
    k: usize,
    ef: usize,
    ordered: &Ordered,
    stitched: &Stitched,
    navigates: &[Option<&RoaringBitmap>],
) -> Result<Option<Vec<(usize, u32, f32)>>, ApiError> {
    let hub = &ordered[0].1;
    hub.searches.fetch_add(1, Ordering::Relaxed);
    let navigation_started = thread_cpu();
    let graphs: Vec<&HotGraph> = ordered.iter().map(|(_, e)| &e.graph).collect();
    let live: Vec<Option<&RoaringBitmap>> = ordered.iter().map(|(i, _)| navigates[*i]).collect();
    let mut scratch = stitched
        .scratch
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_else(|| stitched.stitch.scratch(&graphs));
    let (ef, shortlist) = plan(k, ef);
    let walked =
        stitched
            .stitch
            .candidates_with_norms(&graphs, vector, ef, shortlist, &live, &mut scratch);
    stitched
        .scratch
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(scratch);
    let (hits, _) = walked.map_err(segment::index_error)?;
    hub.phase_cpu[0].fetch_add(
        ((thread_cpu() - navigation_started).max(0.) * 1e9) as u64,
        Ordering::Relaxed,
    );
    // One shortlist for the plan, grouped by the slab each row lives in.
    let mut by_source: BTreeMap<(usize, usize), Vec<Located>> = BTreeMap::new();
    for (member, row, norm) in hits {
        let entry = &ordered[member].1;
        let [slab, cluster, ordinal] = entry.locations.get(row).ok_or_else(segment::corrupt)?;
        by_source.entry((member, slab as usize)).or_default().push((
            cluster as usize,
            ordinal as usize,
            norm,
        ));
    }
    let prepared = CosineQuery::new(vector).map_err(segment::index_error)?;
    let mut exact: Vec<(usize, u32, f32)> = measure_phase(
        &hub.phase_cpu[1],
        futures::future::try_join_all(by_source.into_iter().map(|((member, slab), locations)| {
            let prepared = &prepared;
            let entry = &ordered[member].1;
            let plan_index = ordered[member].0;
            async move {
                entry.sources[slab]
                    .rerank_graph_candidates(prepared, k, locations)
                    .await
                    .map(|rows| {
                        rows.into_iter()
                            .map(|(row, distance)| (plan_index, row, distance))
                            .collect::<Vec<_>>()
                    })
                    .map_err(segment::index_error)
            }
        })),
    )
    .await?
    .into_iter()
    .flatten()
    .collect();
    exact.sort_unstable_by(|a, b| a.2.total_cmp(&b.2).then((a.0, a.1).cmp(&(b.0, b.1))));
    exact.truncate(k);
    Ok((exact.len() >= k).then_some(exact))
}

/// A plan's entries in tier order: for each tier, the candidate graph the scope is verifying in
/// its place (Round G41b) or else its ready graph. `None` when a tier has none.
fn plan_entries(
    cache: &Cache,
    ns: &str,
    state: &NamespaceState,
    attribute: &str,
    sets: &[SlabSet],
    candidate: Option<&(Key, Arc<Entry>)>,
) -> Option<Vec<Arc<Entry>>> {
    sets.iter()
        .map(|set| {
            let key = KeyRef::new(ns, state, attribute, set);
            match candidate {
                Some((candidate_key, entry)) if *candidate_key == key.owned() => {
                    Some(entry.clone())
                }
                _ => cache.ready(ns, state, attribute, set),
            }
        })
        .collect()
}
/// The plan of `sets` when every tier has a graph, they are stitched, and one walk may answer a
/// query of `k` rows from `vector`.
pub(super) struct Plan {
    pub(super) ordered: Ordered,
    pub(super) stitched: Arc<Stitched>,
    pub(super) ef: usize,
}
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_for(
    cache: &Cache,
    ns: &str,
    state: &NamespaceState,
    attribute: &str,
    sets: &[SlabSet],
    vector: &[f32],
    k: usize,
    scope: Option<&Scope>,
) -> Option<Plan> {
    if sets.len() < 2 || overcommitted() {
        return None;
    }
    let trial = scope.is_some_and(|s| s.trial);
    let entries = plan_entries(
        cache,
        ns,
        state,
        attribute,
        sets,
        scope.and_then(|s| s.candidate.as_ref()),
    )?;
    let ordered = ordered(entries);
    let hub = &ordered[0].1;
    let total: usize = ordered.iter().map(|(_, e)| e.graph.len()).sum();
    if k == 0
        || k > MAX_K
        || total < k
        || vector.len() != hub.graph.dims()
        || !HotGraph::accepts_query(hub.graph.euclidean(), vector)
    {
        return None;
    }
    // One effort serves the plan. A scope verifying a candidate walks at the candidate's trial
    // (its controller is the one the samples feed); otherwise the hub's controller leads.
    let leader = scope
        .and_then(|s| s.candidate.as_ref())
        .and_then(|(_, c)| ordered.iter().find(|(_, e)| Arc::ptr_eq(e, c)))
        .map_or(&ordered[0].1, |(_, e)| e);
    for (_, entry) in &ordered {
        if !trial
            && !entry
                .calibration
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .usable
        {
            return None;
        }
    }
    let ef = {
        let c = leader.calibration.lock().unwrap_or_else(|e| e.into_inner());
        if trial {
            c.quality.trial
        } else {
            c.quality.serving.unwrap_or(c.quality.trial)
        }
    };
    let stitched = find(&ordered)?;
    Some(Plan {
        ordered,
        stitched,
        ef,
    })
}
/// Whether one stitched walk can answer this unfiltered query for the tiers of `sets`.
pub(crate) fn serves_plan(
    state: &NamespaceState,
    attribute: &str,
    sets: &[SlabSet],
    vector: &[f32],
    k: usize,
) -> bool {
    let Some(scope) = current() else {
        return false;
    };
    plan_for(
        &scope.cache,
        &scope.namespace,
        state,
        attribute,
        sets,
        vector,
        k,
        Some(&scope),
    )
    .is_some()
}
/// Answer an unfiltered query from one walk across every tier of `sets`, as `(scores, documents)`
/// of the `k` nearest live rows. `None` when it cannot (no stitch, a tier's graph gone or not
/// usable, fewer than `k` live rows), so the caller takes the per-tier path. `masks` are the
/// tiers' live rows and `navigates` those less the rows the tail shadows, as in [`search`].
#[allow(clippy::too_many_arguments)]
pub(crate) async fn search_plan(
    store: &Storage,
    state: &NamespaceState,
    attribute: &str,
    sets: &[SlabSet],
    ats: &[Arc<Placement>],
    vector: &[f32],
    masks: &[Option<Arc<RoaringBitmap>>],
    navigates: &[Option<Arc<RoaringBitmap>>],
    k: usize,
    columns: &BTreeSet<String>,
) -> Result<Option<Found>, ApiError> {
    let Some(scope) = current() else {
        return Ok(None);
    };
    let Some(plan) = plan_for(
        &scope.cache,
        &scope.namespace,
        state,
        attribute,
        sets,
        vector,
        k,
        Some(&scope),
    ) else {
        return Ok(None);
    };
    if sets
        .iter()
        .zip(masks)
        .any(|(set, mask)| !mask_eligible(state, attribute, set, mask.as_ref(), k))
    {
        return Ok(None);
    }
    let mut permits = Vec::with_capacity(plan.ordered.len());
    for (_, entry) in &plan.ordered {
        let Ok(permit) = entry.slots.try_acquire() else {
            return Ok(None);
        };
        permits.push(permit);
    }
    if columns.is_empty() {
        for (i, entry) in &plan.ordered {
            if entry.ids.get().is_none() && !entry.ids_started.swap(true, Ordering::AcqRel) {
                tokio::spawn(build_id_table(
                    store.clone(),
                    state.clone(),
                    sets[*i].clone(),
                    (*ats[*i]).clone(),
                    entry.clone(),
                ));
            }
        }
    }
    let live: Vec<Option<&RoaringBitmap>> = navigates.iter().map(|n| n.as_deref()).collect();
    let result: Result<Option<Found>, ApiError> = async {
        let Some(exact) = ranked(vector, k, plan.ef, &plan.ordered, &plan.stitched, &live).await?
        else {
            return Ok(None);
        };
        // Each tier hydrates its own rows; the plan's answer is the best `k` of them by distance,
        // an ID once (the general path keys candidates by ID).
        let mut ranked_docs: Vec<(f64, Id, Document)> = Vec::new();
        for (i, entry) in &plan.ordered {
            let rows: Vec<(u32, f32)> = exact
                .iter()
                .filter(|(tier, _, _)| tier == i)
                .map(|(_, row, distance)| (*row, *distance))
                .collect();
            if rows.is_empty() {
                continue;
            }
            let Some((scores, mut docs)) = hydrate(
                store, state, &sets[*i], &ats[*i], live[*i], columns, entry, &rows, 0, 0,
            )
            .await?
            else {
                return Ok(None);
            };
            for (id, score) in scores {
                if let Some(doc) = docs.remove(&id) {
                    ranked_docs.push((score, id, doc));
                }
            }
        }
        ranked_docs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut scores, mut documents) = (BTreeMap::new(), BTreeMap::new());
        for (score, id, doc) in ranked_docs {
            if let std::collections::btree_map::Entry::Vacant(e) = scores.entry(id.clone()) {
                e.insert(score);
                documents.insert(id, doc);
            }
        }
        // A row's ID in two tiers collapsed, so fewer than `k` is not a complete answer.
        Ok((scores.len() >= k).then_some((scores, documents)))
    }
    .await;
    drop(permits);
    match result {
        Ok(Some(found)) => {
            if let Some(used) = scope
                .used
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
            {
                for (i, entry) in &plan.ordered {
                    used.push((
                        KeyRef::new(&scope.namespace, state, attribute, &sets[*i]).owned(),
                        entry.clone(),
                    ));
                }
            }
            scope.cache.answers.fetch_add(1, Ordering::Relaxed);
            Ok(Some(found))
        }
        Ok(None) => Ok(None),
        Err(error) => {
            tracing::debug!(%error, "stitched warm graph declined; using IVF");
            Ok(None)
        }
    }
}
/// The typed ID-only answer of one stitched walk across the tiers of `sets`: `(ID, distance)` of
/// the `k` nearest live rows from the tiers' resident ID tables, or `None` (see [`search_ids`]).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn search_ids_plan(
    cache: &Cache,
    namespace: &str,
    state: &NamespaceState,
    attribute: &str,
    sets: &[SlabSet],
    ats: &[&Placement],
    vector: &[f32],
    masks: &[Option<&Arc<RoaringBitmap>>],
    navigates: &[Option<&Arc<RoaringBitmap>>],
    k: usize,
) -> Option<Vec<(IdRef, f32)>> {
    let plan = plan_for(cache, namespace, state, attribute, sets, vector, k, None)?;
    if sets
        .iter()
        .zip(masks)
        .any(|(set, mask)| !mask_eligible_in(cache, namespace, state, attribute, set, *mask, k))
    {
        return None;
    }
    let tables = plan
        .ordered
        .iter()
        .map(|(_, entry)| entry.ids.get())
        .collect::<Option<Vec<_>>>()?;
    let mut permits = Vec::with_capacity(plan.ordered.len());
    for (_, entry) in &plan.ordered {
        permits.push(entry.slots.try_acquire().ok()?);
    }
    let live: Vec<Option<&RoaringBitmap>> = navigates.iter().map(|n| n.map(|m| &**m)).collect();
    let exact = ranked(vector, k, plan.ef, &plan.ordered, &plan.stitched, &live)
        .await
        .ok()??;
    let mut hits: Vec<(IdRef, f32)> = Vec::with_capacity(exact.len());
    for ((i, _), table) in plan.ordered.iter().zip(tables) {
        let rows: Vec<(u32, f32)> = exact
            .iter()
            .filter(|(tier, _, _)| tier == i)
            .map(|(_, row, distance)| (*row, *distance))
            .collect();
        hits.extend(typed_ids(table, &rows, live[*i], &sets[*i], ats[*i])??);
    }
    drop(permits);
    if hits.len() < k {
        return None;
    }
    hits.sort_unstable_by(|a, b| {
        f64::from(a.1)
            .total_cmp(&f64::from(b.1))
            .then(a.0.cmp(&b.0))
    });
    if crate::ids_path::duplicate_ids(hits.iter().map(|(id, _)| id)) {
        return None;
    }
    Some(hits)
}
/// The plan of `sets` with this `entry` standing in for the tier `key` (a replay's), stitched in
/// the background of the replay so its queries walk it: a candidate in a staged swap has its own.
/// Does nothing when a tier has no graph yet.
pub(super) async fn prepare(
    engine: &Engine,
    ns: &str,
    state: &NamespaceState,
    key: &Key,
    entry: &Arc<Entry>,
) {
    let Some(sets) = state.ann_tiers.get(&key.attribute).filter(|s| s.len() > 1) else {
        return;
    };
    let candidate = (key.clone(), entry.clone());
    let Some(entries) = plan_entries(
        &engine.0.hot_graph,
        ns,
        state,
        &key.attribute,
        sets,
        Some(&candidate),
    ) else {
        return;
    };
    ensure(engine, &ordered(entries), Some(entry)).await;
}
/// Stitch a plan whose tiers all have graphs and that has none yet, in a task of its own (a
/// failed attempt waits before the next).
pub(super) fn schedule(engine: &Engine, ns: &str, entries: Vec<Arc<Entry>>) {
    let ordered = ordered(entries);
    if ordered.len() < 2 || find(&ordered).is_some() || refused(&ordered) {
        return;
    }
    let cache = &engine.0.hot_graph;
    {
        let mut next = cache.stitch_next.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        next.retain(|_, t| *t > now);
        if next.contains_key(ns) || cache.stitching.try_lock().is_err() {
            return;
        }
        next.insert(ns.to_string(), now + BUSY_RETRY);
    }
    let engine = engine.clone();
    let running = engine.0.stop.track();
    tokio::spawn(async move {
        let _running = running;
        ensure(&engine, &ordered, None).await;
    });
}
