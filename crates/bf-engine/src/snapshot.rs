//! Consistent segment checkpoints plus a bounded, newest-wins WAL overlay.
use crate::OrdMapExt as _;
use crate::{NamespaceState, Operation, filter, log_error, segment};
use bf_storage::Storage;
use bf_types::*;
use bf_wal::{Pending, Wal};
use futures::{FutureExt, TryFutureExt};
use roaring::RoaringBitmap;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Instant,
};

/// A reader's bounded WAL overlay, keyed by namespace in the decoded cache.
pub(crate) struct CappedSnapshot(pub(crate) Arc<NamespaceState>);
impl CappedSnapshot {
    pub(crate) fn reader(mut state: NamespaceState) -> Self {
        // Queries need the shadowed IDs and documents. Sequence marks and entries are
        // only used for WAL replay or checkpoint adoption on the resident state.
        state.marks = Default::default();
        state.entries = Vec::new();
        state.sole_verified = None;
        Self(Arc::new(state))
    }

    /// Recover a capped prefix from the resident WAL by omitting later entries whose
    /// effects are entirely in their own row marks. Reuse the original document Arcs.
    pub(crate) fn from_resident(current: &NamespaceState, cap: u64) -> Option<Self> {
        let first = current.entries.first()?;
        if first.seq != current.indexed_through + 1
            || current.entries.len() as u64 != current.seq.saturating_sub(current.indexed_through)
            || current.entries.iter().any(|entry| entry.copy)
        {
            return None;
        }
        let mut bytes = 0u64;
        let kept = current
            .entries
            .iter()
            .take_while(|entry| {
                let next = bytes.saturating_add(entry.bytes);
                if next > cap {
                    return false;
                }
                bytes = next;
                true
            })
            .count();
        let (prefix, suffix) = current.entries.split_at(kept);
        let last = prefix.last()?;
        if suffix.is_empty() || suffix.iter().any(|entry| !entry.can_omit) {
            return None;
        }

        let mut view = current.skeleton(Default::default());
        view.seq = last.seq;
        view.updated_at = last.updated_at;
        view.tail_since = Some(first.at);
        view.tail_bytes = bytes;
        for (id, _) in current.marks.iter().filter(|(_, seq)| **seq <= last.seq) {
            view.shadowed.insert(id.clone());
            if let Some(doc) = current.docs.get(id) {
                view.docs.insert(id.clone(), doc.clone());
            }
        }
        Some(Self::reader(view))
    }

    /// A storage replay may know about a checkpoint or WAL entries the resident has yet to see.
    /// WAL sequence numbers span namespace incarnations. A newer resident can invalidate the
    /// cached view by observing a deletion, a new incarnation, or a slot that fits the cap.
    pub(crate) fn is_usable_with(&self, current: &NamespaceState, cap: u64) -> bool {
        let view = &self.0;
        if current.manifest_seq > view.manifest_seq
            || current.indexed_through > view.indexed_through
        {
            return false;
        }
        if current.seq <= view.seq {
            return true;
        }
        current.exists
            && current.created_at == view.created_at
            && (current.indexed_through < view.indexed_through
                || current
                    .entries
                    .iter()
                    .find(|entry| entry.seq > view.seq)
                    .is_some_and(|entry| {
                        entry.seq == view.seq + 1
                            && entry.bytes > cap.saturating_sub(view.tail_bytes)
                    }))
    }

    /// Charge what this cache entry allocated. A resident-derived view has fresh B-tree
    /// nodes and owned keys, schema, and directories. Its document and checkpoint
    /// Arcs already belong to the resident. A storage replay owns those payloads as well.
    pub(crate) fn cache_bytes(&self, shares_payloads: bool) -> u64 {
        let state = &self.0;
        let rows = tree_slots::<Id>(state.shadowed.len())
            + tree_slots::<(Id, Arc<Document>)>(state.docs.len())
            // The set and map hold independent copies of string IDs, up to two per mark.
            + state
                .shadowed
                .iter()
                .map(|id| match id {
                    Id::Uint(_) => 0,
                    Id::String(s) => 2 * s.capacity(),
                })
                .sum::<usize>();
        let metadata = size_of::<NamespaceState>()
            + schema_bytes(&state.schema)
            + string_map_bytes(&state.ann_dirs, file_bytes);
        let owned_payloads = if shares_payloads {
            0
        } else {
            state
                .docs
                .values()
                .map(|doc| {
                    size_of::<Document>() + 2 * size_of::<usize>() + crate::document_bytes(doc)
                })
                .sum::<usize>()
                + checkpoint_bytes(state)
        };
        (rows + metadata + owned_payloads) as u64
    }
}

/// Estimate B-tree storage from the actual key and value slots, a pointer per slot for
/// tree links and node headers, and half occupancy to allow for node splits.
fn tree_slots<T>(len: usize) -> usize {
    2 * len * (size_of::<T>() + size_of::<usize>())
}

fn string_map_bytes<V>(map: &BTreeMap<String, V>, heap_bytes: impl Fn(&V) -> usize) -> usize {
    tree_slots::<(String, V)>(map.len())
        + map
            .iter()
            .map(|(k, v)| k.capacity() + heap_bytes(v))
            .sum::<usize>()
}

fn schema_bytes(schema: &Schema) -> usize {
    fn json_heap(value: &serde_json::Value) -> usize {
        match value {
            serde_json::Value::String(s) => s.capacity(),
            serde_json::Value::Array(a) => {
                a.capacity() * size_of::<serde_json::Value>()
                    + a.iter().map(json_heap).sum::<usize>()
            }
            serde_json::Value::Object(o) => {
                tree_slots::<(String, serde_json::Value)>(o.len())
                    + o.iter()
                        .map(|(k, v)| k.capacity() + json_heap(v))
                        .sum::<usize>()
            }
            _ => 0,
        }
    }
    string_map_bytes(schema, |attr| {
        [
            &attr.full_text_search,
            &attr.ann,
            &attr.embed,
            &attr.sparse_knn,
        ]
        .into_iter()
        .filter_map(Option::as_ref)
        .map(json_heap)
        .sum()
    })
}

fn file_bytes(file: &bf_wal::SegmentFile) -> usize {
    fn chunks_bytes(chunks: &Vec<(String, u64, u32, u32)>) -> usize {
        chunks.capacity() * size_of::<(String, u64, u32, u32)>()
            + chunks
                .iter()
                .map(|(term, ..)| term.capacity())
                .sum::<usize>()
    }
    file.key.capacity()
        + file.stats_index.as_ref().map_or(0, |index| {
            string_map_bytes(&index.fields, |field| chunks_bytes(&field.chunks))
        })
        + file.text_header.as_ref().map_or(0, |header| {
            header.footer.capacity() + chunks_bytes(&header.chunks)
        })
}

fn checkpoint_bytes(state: &NamespaceState) -> usize {
    fn segments_bytes(segments: &Vec<bf_wal::Segment>) -> usize {
        segments.capacity() * size_of::<bf_wal::Segment>()
            + segments
                .iter()
                .map(|seg| {
                    seg.id.capacity()
                        + schema_bytes(&seg.schema)
                        + string_map_bytes(&seg.files, file_bytes)
                        + file_bytes(&seg.live)
                })
                .sum::<usize>()
    }
    segments_bytes(&state.segments)
        + size_of::<bf_wal::NamespaceStats>()
        + string_map_bytes(&state.stats.text, |field| {
            string_map_bytes(&field.document_frequencies, |_| 0)
        })
        + string_map_bytes(&state.corpus, |field| {
            string_map_bytes(&field.document_frequencies, |_| 0)
        })
        + state.text_stats.as_deref().map_or(0, |file| {
            size_of::<bf_wal::SegmentFile>() + file_bytes(file)
        })
        + state.lineage.capacity() * size_of::<bf_wal::Lineage>()
        + state
            .lineage
            .iter()
            .map(|entry| {
                entry.source.capacity()
                    + entry.parts.capacity() * size_of::<bf_wal::LineagePart>()
                    + entry
                        .parts
                        .iter()
                        .map(|part| part.target.capacity() + file_bytes(&part.map))
                        .sum::<usize>()
            })
            .sum::<usize>()
        + string_map_bytes(&state.ann_tiers, |tiers| {
            tiers.capacity() * size_of::<bf_wal::SlabSet>()
                + tiers
                    .iter()
                    .map(|tier| {
                        tier.covered.capacity() * size_of::<bf_wal::SlabCover>()
                            + tier
                                .covered
                                .iter()
                                .map(|cover| cover.segment.capacity())
                                .sum::<usize>()
                            + segments_bytes(&tier.slabs)
                            + file_bytes(&tier.dir)
                            + tier.pages.as_ref().map_or(0, file_bytes)
                            + tier.coarse.as_ref().map_or(0, file_bytes)
                    })
                    .sum::<usize>()
        })
}

/// What a query will open, so a cold snapshot can fetch it in parallel with the WAL tail.
#[derive(Clone)]
pub(crate) struct OpenHint {
    /// A cold staged search is already opening these files; avoid duplicate prefetch work.
    pub(crate) searching: bool,
    context: crate::read_cache::ReadContext,
    ann: BTreeSet<String>,
    text: BTreeSet<String>,
    /// BM25 clauses `(attribute, query value, last_as_prefix)`: their terms are looked up (the
    /// dictionary chunks, term records, and corpus statistics chunks) in the snapshot wave.
    bm25: Vec<(String, serde_json::Value, bool)>,
    docs: bool,
    /// An ID lookup on a cold open: its ID seek and row hydration start in the snapshot wave,
    /// beside the WAL tail read, and are dropped if the tail shadows every requested ID (see
    /// [`crate::streaming::speculate`]).
    id_lookup: Option<Box<QueryRequest>>,
    /// A cold strong ANN or BM25 query: it runs once on the checkpoint alone in the snapshot wave,
    /// beside the WAL tail read, and the query's own run later finds its reads in the caches (see
    /// [`SearchSpec`]).
    search: Option<SearchSpec>,
    /// Every sub-query can return text hits using only compact row-to-ID maps.
    only_text_ids: bool,
    /// Filters of ANN sub-queries: their per-segment bitmaps are opened in the snapshot wave.
    filters: Vec<Filter>,
    /// A lone unfiltered ANN query `(attribute, vector, k)`: its scan reads start in the snapshot
    /// wave too, overlapping the WAL tail read.
    scan: Option<(String, std::sync::Arc<[f32]>, usize)>,
    config: crate::EngineConfig,
}
/// A cold strong ANN or BM25 query that runs on the checkpoint before the WAL tail is confirmed.
///
/// The checkpoint's files do not depend on the tail, and neither do most of the reads the search
/// makes: the leaf scan, the exact-vector rerank, the winners' documents, the posting windows. So
/// the snapshot wave runs the query itself on a checkpoint-only copy of the state and throws the
/// answer away. Every read goes through the same single-flighted, immutable-keyed caches the real
/// run reads, so the answer is identical by construction; a tail that shadows rows, or changes the
/// ranking statistics, wastes only the bytes of reads it no longer needs. The copy carries one
/// sentinel in its shadowed set so the planners take the tail-present plan (an ANN query then asks
/// for the extra winners it needs to drop shadowed rows, which is the pool the real run reads).
/// The run is bounded as one query is: it holds a query permit (and is skipped when none is
/// free) and a process-wide speculation slot (one at a time), it is a task the
/// request's context owns (aborted when the request ends), and its error is ignored. It is not
/// awaited: the snapshot ends when the tail read does, and the real run starts at once and shares
/// whatever the speculation has already read or has in flight (the caches are single-flighted).
/// Its context has fresh counters, no hot-graph scope, and no warm-tier admission.
#[derive(Clone)]
struct SearchSpec {
    request: Box<QueryRequest>,
    permits: std::sync::Arc<tokio::sync::Semaphore>,
    /// The engine's speculation slot (see below).
    slot: std::sync::Arc<tokio::sync::Semaphore>,
}
/// Speculative searches that may run at once in an engine (so in a server process): one. Not a correctness bound: WS3c
/// fixed the hang that overlapping speculations used to cause (a lost wakeup in the range
/// cache's shared fetches), and 36 paired runs with 16 cold clients (c7gn.2xlarge) showed no
/// stall in any arm. What the bound buys is tail latency: with it uncapped, filtered ANN p90 was
/// 6.2 to 6.3 s in 3 of 8 runs (1.6 to 1.9 s with the bound), because 16 speculations compete
/// with the real queries for the same bandwidth. A cold open that finds the slot taken goes
/// without. There is no setting for it.
/// The ID the speculative state shadows: no real row is named so.
pub(crate) const SENTINEL: &str = "\u{0}blowfish-speculative-tail";
/// Whether a cold open of `request` runs [`SearchSpec`]: one strong ANN or BM25 query.
pub(crate) fn speculates_search(request: &QueryRequest) -> bool {
    matches!(request.consistency, Consistency::Strong)
        && request.queries.is_none()
        && request.aggregate_by.is_none()
        && request.limit.as_ref().and_then(Limit::per).is_none()
        && match &request.rank_by {
            Some(RankBy::Vector { exact: false, .. }) => true,
            Some(rank) => {
                let mut clauses = vec![];
                crate::indexed::text_clauses(rank, &mut clauses);
                !clauses.is_empty()
            }
            None => false,
        }
}
/// Which part of the warm-up to run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    All,
    /// Everything except text segments, statistics, and the files they need.
    WithoutText,
    OnlyText,
}

fn tiers_cover_all(
    segments: &[bf_wal::Segment],
    lineage: &[bf_wal::Lineage],
    tiers: &[bf_wal::SlabSet],
) -> bool {
    if !crate::ann::tiers_usable(segments, lineage, tiers) {
        return false;
    }
    let sources: BTreeSet<&str> = tiers
        .iter()
        .flat_map(|set| set.covered.iter().map(|c| c.segment.as_str()))
        .collect();
    segments.iter().all(|segment| {
        sources.contains(segment.id.as_str())
            || lineage.iter().any(|entry| {
                sources.contains(entry.source.as_str())
                    && entry.parts.iter().any(|p| p.target == segment.id)
            })
    })
}
impl OpenHint {
    /// Whether the query ranks by text or filters on a text index, which read the segments' text
    /// headers from the manifest.
    pub(crate) fn wants_text(&self) -> bool {
        !self.text.is_empty() || !self.bm25.is_empty()
    }
    /// A hybrid query's ANN half needs only the directory (or the tier that replaces it), so it
    /// must not wait for the BM25 term lookups (they finish a few hundred milliseconds later on a
    /// cold namespace). Same test as `warm`'s `by_dir`: a fully covering, usable recluster tier
    /// answers for the segments, so a namespace with slabs and no segment directory splits too.
    fn splits_text(
        &self,
        dirs: &BTreeMap<String, bf_wal::SegmentFile>,
        tiers: &BTreeMap<String, Vec<bf_wal::SlabSet>>,
        segments: &[bf_wal::Segment],
        lineage: &[bf_wal::Lineage],
    ) -> bool {
        !self.ann.is_empty()
            && !self.text.is_empty()
            && self.ann.iter().all(|a| {
                crate::upgrade::directory_file(dirs, a).is_some()
                    || tiers
                        .get(a)
                        .is_some_and(|sets| tiers_cover_all(segments, lineage, sets))
            })
    }
    pub(crate) fn for_request(
        request: &QueryRequest,
        context: crate::read_cache::ReadContext,
        config: &crate::EngineConfig,
        prefetch_scan: bool,
    ) -> Self {
        let mut hint = Self {
            searching: false,
            config: config.clone(),
            scan: None,
            context,
            ann: BTreeSet::new(),
            text: BTreeSet::new(),
            bm25: Vec::new(),
            docs: false,
            // Only a cold open speculates: with a resident checkpoint the query searches
            // concurrently with the snapshot, and a second hydration would duplicate its work.
            id_lookup: (prefetch_scan && crate::streaming::speculates(request))
                .then(|| Box::new(request.clone())),
            search: None,
            only_text_ids: true,
            filters: Vec::new(),
        };
        let outer = crate::indexed::Outer::of(request);
        let mut vector_legs = Vec::new();
        for q in request
            .queries
            .as_deref()
            .unwrap_or(std::slice::from_ref(request))
        {
            match &q.rank_by {
                Some(RankBy::Vector {
                    attribute,
                    exact: false,
                    vector,
                    ..
                }) => {
                    vector_legs.push((q, attribute, vector));
                    hint.ann.insert(attribute.clone());
                    hint.filters.extend(q.filters.clone());
                }
                Some(rank) => {
                    let mut clauses = vec![];
                    crate::indexed::text_clauses(rank, &mut clauses);
                    for clause in clauses {
                        if let RankBy::Bm25 {
                            attribute,
                            query,
                            params,
                        } = clause
                        {
                            hint.text.insert(attribute.clone());
                            hint.bm25.push((
                                attribute.clone(),
                                query.clone(),
                                crate::text::prefix(params.as_ref()),
                            ));
                        }
                    }
                }
                None => {}
            }
            let text_ids = crate::indexed::ids_only(q, outer);
            hint.only_text_ids &= text_ids;
            hint.docs |= !text_ids
                && (outer.groups
                    || q.include_attributes.is_some()
                    || q.exclude_attributes.is_some()
                    || q.compute_attributes.is_some()
                    || q.filters.is_some());
        }
        // Exactly one approximate vector leg, with no filter and no per-group limit, gets its scan
        // started early: it is the query's lone scan, whether the request is that query or a
        // hybrid's one ANN leg (its own limit and offset, as the leg runs with). Several vector
        // legs share one hint slot, so they read in the query as before.
        if prefetch_scan && let [(q, attribute, vector)] = vector_legs.as_slice() {
            if q.filters.is_none() && q.limit.as_ref().and_then(Limit::per).is_none() {
                hint.scan = Some((
                    (*attribute).clone(),
                    (*vector).as_slice().into(),
                    q.total().unwrap_or(10) + q.offset,
                ));
            }
        }
        hint
    }
    /// Run `request` on the checkpoint during a cold open (see [`SearchSpec`]), holding `permits`.
    pub(crate) fn speculate_search(
        &mut self,
        request: &QueryRequest,
        permits: std::sync::Arc<tokio::sync::Semaphore>,
        slot: std::sync::Arc<tokio::sync::Semaphore>,
    ) {
        if speculates_search(request) {
            self.search = Some(SearchSpec {
                request: Box::new(request.clone()),
                permits,
                slot,
            });
        }
    }
    /// Open (and cache) segment metadata. Failures are ignored: the query reports them.
    #[allow(clippy::too_many_arguments)]
    async fn warm(
        &self,
        part: Part,
        store: &Storage,
        segments: &[bf_wal::Segment],
        text: Option<&bf_wal::SegmentFile>,
        dirs: &BTreeMap<String, bf_wal::SegmentFile>,
        tiers: &BTreeMap<String, Vec<bf_wal::SlabSet>>,
        lineage: &[bf_wal::Lineage],
        prefetched: &BTreeMap<String, crate::ann_dir::Prefetched>,
        schema: &Schema,
    ) {
        let (with_text, with_rest) = (part != Part::WithoutText, part != Part::OnlyText);
        let context = self.context.clone();
        crate::read_cache::scope(context, async {
            let trace_t0 = std::time::Instant::now();
            crate::ann::stage(trace_t0, "snapshot_warm_start");
            let mut queries: BTreeMap<&str, Vec<bf_text::Query>> = BTreeMap::new();
            let mut terms = crate::text::QueryTerms::new();
            for (attribute, value, prefix) in &self.bm25 {
                if let Some(cfg) = schema.get(attribute).and_then(|s| s.text_config()) {
                    let tokens = crate::text::tokens(value, &cfg);
                    terms
                        .entry(attribute.clone())
                        .or_default()
                        .extend(tokens.iter().map(|t| t.text.clone()));
                    queries
                        .entry(attribute)
                        .or_default()
                        .push(bf_text::Query::new(tokens, *prefix));
                }
            }
            let queries = &queries;
            let mut tasks = vec![];
            let mut tiered_predicates = false;
            // A fully covering, usable tier also replaces the segment directories. Legacy
            // source segments may have no namespace directory after tier installation.
            // A directory replaces opening every segment's ANN metadata, IDs, and docs footer.
            let by_dir = self.ann.iter().all(|a| {
                crate::upgrade::directory_file(dirs, a).is_some()
                    || tiers
                        .get(a)
                        .is_some_and(|sets| tiers_cover_all(segments, lineage, sets))
            });
            // Share predicate completion with tier warming. An empty filter never needs
            // memberships, and the query reuses these same immutable predicates.
            let (positive, present) = tokio::sync::watch::channel(false);
            let predicates = async move {
                let mut matching = false;
                let positive = &positive;
                let rows = futures::future::try_join_all(segments.iter().flat_map(|seg| {
                    self.filters.iter().map(move |f| async move {
                        crate::ann::task_stage(trace_t0, "warm_filter_start", &seg.id);
                        let result = segment::filter_live(store, seg, f, schema).await;
                        crate::ann::task_stage(trace_t0, "warm_filter_done", &seg.id);
                        crate::ann::stage(trace_t0, "warm_filter");
                        if result.as_ref().is_ok_and(|rows| !rows.is_empty()) {
                            positive.send_if_modified(|present| {
                                let changed = !*present;
                                *present = true;
                                changed
                            });
                        }
                        result
                    })
                }))
                .await?;
                for rows in rows {
                    matching |= !rows.is_empty();
                }
                crate::ann::stage(trace_t0, "warm_predicates_done");
                Ok::<_, ApiError>(matching)
            }
            .boxed()
            .shared();
            for attribute in self.ann.iter().filter(|_| with_rest) {
                // A lone unfiltered ANN query reads the block-layout directory when there is one.
                // A recluster's tiers take the scan of the rows they cover; the block-layout
                // directory is still loaded for the segments they don't.
                let tiered = tiers
                    .get(attribute)
                    .filter(|t| crate::ann::tiers_usable(segments, lineage, t));
                let covers_all = tiered.is_some_and(|t| tiers_cover_all(segments, lineage, t));
                for set in tiered.into_iter().flatten() {
                    let scan = self.scan.as_ref().filter(|(a, _, _)| a == attribute);
                    let filtered = !self.filters.is_empty();
                    let config = &self.config;
                    let name = crate::ann_dir::Layout::Slabs.dir_key(attribute);
                    let predicates = predicates.clone();
                    let mut present = present.clone();
                    tiered_predicates |= filtered;
                    tasks.push(
                        async move {
                            if filtered || scan.is_none() {
                                // The row maps need only the slabs, not the directory or the
                                // lineage: read them beside both. One positive segment proves
                                // the query is nonempty, so they start then, while the other
                                // predicates finish; only an empty query must wait for every
                                // segment before deciding.
                                let (dir, _, early) = tokio::try_join!(
                                    async {
                                        let dir =
                                            crate::ann_dir::load(store, &set.dir, None).await?;
                                        crate::ann::stage(trace_t0, "warm_slab_directory_loaded");
                                        Ok::<_, ApiError>(dir)
                                    },
                                    async {
                                        if filtered {
                                            // Translation needs these immutable maps too. Open
                                            // them alongside the directory and predicates.
                                            crate::lineage::place(store, segments, lineage, set)
                                                .await?;
                                            crate::ann::stage(trace_t0, "warm_slab_lineage_done");
                                        }
                                        Ok::<_, ApiError>(())
                                    },
                                    async {
                                        let matching = if filtered {
                                            tokio::select! {
                                                all = predicates => all?,
                                                first = present.wait_for(|found| *found) => first.is_ok(),
                                            }
                                        } else {
                                            false
                                        };
                                        if !matching {
                                            return Ok(None);
                                        }
                                        crate::ann::stage(trace_t0, "warm_slab_memberships_start");
                                        let loaded = crate::ann_dir::slab_memberships(
                                            store, &set.slabs, attribute,
                                        )
                                        .await?;
                                        crate::ann::stage(trace_t0, "warm_slab_maps_loaded");
                                        Ok::<_, ApiError>(Some(loaded))
                                    }
                                )?;
                                crate::ann::stage(trace_t0, "warm_slab_directory");
                                if let Some(loaded) = early {
                                    let members = crate::ann_dir::checked_memberships(
                                        store, &set.slabs, &dir, attribute, loaded,
                                    )
                                    .await?;
                                    if crate::ann_dir::covers(
                                        &dir,
                                        &set.slabs,
                                        attribute,
                                        crate::ann_dir::Layout::Slabs,
                                    ) {
                                        crate::read_cache::retain_memberships(
                                            &set.dir.key,
                                            members,
                                        );
                                    }
                                    crate::ann::stage(trace_t0, "warm_slab_memberships");
                                }
                                return Ok(());
                            }
                            let (_, vector, k) = scan.unwrap();
                            let (dir, warm) = crate::ann_dir::slab_directory(
                                store,
                                set,
                                prefetched.get(&name),
                                vector,
                                config,
                                attribute,
                                segments,
                            )
                            .await?;
                            // Everything this query touches is already in memory: the scan's
                            // reads would only copy cached bytes, and the query itself reads them.
                            if warm {
                                return Ok(());
                            }
                            crate::ann_dir::prefetch_scan(
                                store,
                                &set.slabs,
                                &dir,
                                attribute,
                                crate::ann_dir::Layout::Slabs,
                                vector,
                                *k,
                                config,
                            )
                            .await
                        }
                        .boxed(),
                    );
                }
                if covers_all {
                    continue;
                }
                let chosen = crate::upgrade::directory_file(dirs, attribute)
                    .map(|(file, hint_name)| (file, crate::ann_dir::Layout::Segments, hint_name));
                if let Some((file, layout, hint_name)) = chosen {
                    let filtered = !self.filters.is_empty();
                    // With tiers, only the uncovered segments are searched through the directory:
                    // a prefetch of its plan over every segment would read the wrong clusters.
                    let scan = self
                        .scan
                        .as_ref()
                        .filter(|(a, _, _)| a == attribute)
                        .filter(|_| tiered.is_none());
                    let config = &self.config;
                    tasks.push(
                        async move {
                            let dir = crate::ann_dir::load(store, file, prefetched.get(&hint_name))
                                .await?;
                            if filtered {
                                // Filtered queries also need each segment's row-to-cluster map.
                                crate::ann_dir::memberships(
                                    store,
                                    &segments
                                        .iter()
                                        .filter(|s| crate::upgrade::files(s, attribute).is_some())
                                        .cloned()
                                        .collect::<Vec<_>>(),
                                    &dir,
                                    attribute,
                                )
                                .await?;
                                crate::ann::stage(trace_t0, "warm_segment_memberships_done");
                            } else if let Some((_, vector, k)) = scan {
                                crate::ann_dir::prefetch_scan(
                                    store, segments, &dir, attribute, layout, vector, *k, config,
                                )
                                .await?;
                            }
                            Ok(())
                        }
                        .boxed(),
                    );
                }
            }
            // The tier tasks only race `predicates` against `present`: when `present` wins, they
            // drop their clones and the original would sit unpolled with its segment reads
            // half done, holding fetch permits the memberships in this same `join_all` need.
            // Poll one clone to completion so the reads finish (or are all dropped) either way.
            if with_rest && !self.filters.is_empty() && (by_dir || tiered_predicates) {
                tasks.push(predicates.clone().map_ok(drop).boxed());
            }
            for seg in segments {
                for attribute in self.ann.iter().filter(|_| !by_dir && with_rest) {
                    if let Some(file) = seg.files.get(&format!("annv2:{attribute}")) {
                        tasks.push(segment::vector_index(store, file).map_ok(drop).boxed());
                    }
                }
                let compact_ids = self.only_text_ids && crate::text_keys::inline(seg);
                if with_text && compact_ids {
                    tasks.push(
                        timed("text_keys", crate::text_keys::load(store, seg).map_ok(drop)).boxed(),
                    );
                }
                for attribute in self.text.iter().filter(|_| with_text) {
                    if let Some(file) = seg.files.get(&format!("fts:{attribute}")) {
                        tasks.push(
                            timed("text_index", async move {
                                let reader = segment::text_index(store, file).await?;
                                // The query's dictionary chunks and term records.
                                for q in queries.get(attribute.as_str()).into_iter().flatten() {
                                    reader
                                        .prefetch_plan(q, None)
                                        .await
                                        .map_err(segment::index_error)?;
                                }
                                Ok(())
                            })
                            .boxed(),
                        );
                    }
                }
                let small_ids = seg
                    .files
                    .get("ids")
                    .is_none_or(|f| f.size <= crate::indexed::RANGED_IDS_BYTES);
                if (with_rest && !self.ann.is_empty() && !by_dir)
                    || (with_text && !self.text.is_empty() && small_ids && !compact_ids)
                {
                    tasks.push(
                        timed("ids", segment::ids(store, seg))
                            .map(|r| r.map(drop))
                            .boxed(),
                    );
                }
                // Generation 0 has every row live: nothing to fetch.
                if seg.live_generation != 0
                    && ((with_rest && !self.ann.is_empty() && !by_dir)
                        || (with_text && !self.text.is_empty()))
                {
                    tasks.push(
                        segment::get_value::<RoaringBitmap>(store, &seg.live)
                            .map_ok(drop)
                            .boxed(),
                    );
                }
                if (with_rest
                    && self.docs
                    && !(by_dir && self.text.is_empty() && !self.ann.is_empty()))
                    || (with_text && !self.text.is_empty() && !small_ids && !compact_ids)
                {
                    tasks.push(segment::warm_docs(store, seg).map(|()| Ok(())).boxed());
                }
            }
            if with_text
                && !self.text.is_empty()
                && let Some(file) = text
            {
                tasks.push(
                    timed("corpus", crate::text::warm_corpus(store, file, &terms))
                        .map(|()| Ok(()))
                        .boxed(),
                );
            }
            futures::future::join_all(tasks).await;
            crate::ann::stage(trace_t0, "snapshot_warm_done");
        })
        .await;
    }
}

/// `BF_TRACE_STAGES=1` prints how long each warm-up task took (diagnostics only).
async fn timed<T>(label: &'static str, fut: impl std::future::Future<Output = T>) -> T {
    let start = Instant::now();
    let out = fut.await;
    if crate::ann::trace_stages() {
        eprintln!("WARM {label} {} ms", start.elapsed().as_millis());
    }
    out
}

pub(crate) async fn catch_up(
    wal: &Wal,
    state: &mut NamespaceState,
    cap: Option<u64>,
    store: &Storage,
) -> Result<(), ApiError> {
    catch_up_hinted(wal, state, cap, store, None).await
}
/// Catch up by a bounded prefix of the WAL: whole entries are replayed until the resident tail
/// would exceed `cap` bytes, except that an empty tail always takes one entry, so a single entry
/// larger than `cap` still makes progress. Returns whether entries remain beyond the prefix.
/// Memory held by the replay is about `cap` however long the backlog is (a restart after a
/// long outage, or a lagging indexer), where `catch_up` decodes all of it.
pub(crate) async fn catch_up_prefix(
    wal: &Wal,
    state: &mut NamespaceState,
    cap: u64,
    store: &Storage,
) -> Result<bool, ApiError> {
    // Boxed like `catch_up_hinted`: the inner future is large, and held inline it would swell
    // every caller's future (the indexer's) and overflow a worker's stack.
    catch_up_hinted_inner(wal, state, Some(cap), store, None, true)
        .boxed()
        .await
}
/// A manifest that republishes the checkpoint this state already holds (garbage collection and
/// epoch claims do) changes nothing the state depends on, so it must not discard the resident
/// tail: rebuilding would download every unindexed WAL payload again.
fn same_checkpoint(state: &NamespaceState, m: &bf_wal::Manifest) -> bool {
    state.exists
        && !m.deleted
        && m.indexed_through == state.indexed_through
        && state.segments.len() == m.segments.len()
        && state.segments.iter().zip(&m.segments).all(|(a, b)| {
            a.id == b.id
                    && a.live.key == b.live.key
                    // Upgrade batches can keep the checkpoint and directory set unchanged.
                    // Adopt every immutable file replacement before a query or publication.
                    && a.files.iter().map(|(k, f)| (k, &f.key))
                        .eq(b.files.iter().map(|(k, f)| (k, &f.key)))
        })
        && state.text_stats.as_ref().map(|f| &f.key) == m.text_stats.as_ref().map(|f| &f.key)
        && state.ann_dirs.len() == m.ann_dirs.len()
        && state
            .ann_dirs
            .iter()
            .all(|(k, f)| m.ann_dirs.get(k).is_some_and(|g| g.key == f.key))
        && state.lineage.len() == m.lineage.len()
        && state.lineage.iter().zip(&m.lineage).all(|(a, b)| {
            a.source == b.source
                && a.parts
                    .iter()
                    .map(|p| &p.map.key)
                    .eq(b.parts.iter().map(|p| &p.map.key))
        })
        && state.ann_tiers.len() == m.ann_tiers.len()
        && state.ann_tiers.iter().all(|(k, f)| {
            m.ann_tiers.get(k).is_some_and(|g| {
                g.len() == f.len()
                    && g.iter().zip(f.iter()).all(|(a, b)| {
                        // Upgrade batches can replace slab objects too.
                        a.dir.key == b.dir.key
                            && a.slabs.len() == b.slabs.len()
                            && a.slabs.iter().zip(&b.slabs).all(|(x, y)| {
                                x.files
                                    .iter()
                                    .map(|(k, f)| (k, &f.key))
                                    .eq(y.files.iter().map(|(k, f)| (k, &f.key)))
                            })
                    })
            })
        })
}
/// Wait until the current manifest proves that `attr` has no slab tier. A missing hint can
/// independently release the segment fallback, so a manifest listing a tier waits here.
async fn without_tier(
    layouts: &mut tokio::sync::watch::Receiver<Option<BTreeSet<String>>>,
    attr: &str,
) {
    loop {
        let tiered = layouts.borrow().as_ref().map(|attrs| attrs.contains(attr));
        match tiered {
            Some(false) => return,
            Some(true) => std::future::pending::<()>().await,
            None => {
                if layouts.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        }
    }
}

/// Writers and indexers nest snapshot refreshes deeply. Keep the cold read plan
/// pointer-sized in their futures, including its speculative branch.
pub(crate) fn catch_up_hinted<'a>(
    wal: &'a Wal,
    state: &'a mut NamespaceState,
    cap: Option<u64>,
    store: &'a Storage,
    hint: Option<&'a OpenHint>,
) -> futures::future::BoxFuture<'a, Result<(), ApiError>> {
    async move {
        catch_up_hinted_inner(wal, state, cap, store, hint, false)
            .await
            .map(|_| ())
    }
    .boxed()
}

async fn catch_up_hinted_inner(
    wal: &Wal,
    state: &mut NamespaceState,
    cap: Option<u64>,
    store: &Storage,
    hint: Option<&OpenHint>,
    prefix: bool,
) -> Result<bool, ApiError> {
    // Always refresh the manifest before reading a potentially reclaimed tail.
    // A concurrent GC can still race this read; one fresh checkpoint retry resolves it.
    for attempt in 0..3 {
        // A cold open reads the newest ANN directory's hint copy while it reads the manifest; the
        // directory's key inside it is checked against the manifest before use.
        // A query that needs no text header reads the compact reader copy of the manifest;
        // everything else (writers, indexers, text queries) wants the full one, which also
        // replaces a compact one this state holds.
        // A capped query view can serve the next query too, including one that needs text.
        let want_full = cap.is_some() || hint.is_none_or(OpenHint::wants_text);
        let (view, known) = if !want_full {
            (bf_wal::ManifestView::Reader, state.manifest_seq)
        } else if state.root_only {
            (
                bf_wal::ManifestView::Full,
                state.manifest_seq.saturating_sub(1),
            )
        } else {
            (bf_wal::ManifestView::Full, state.manifest_seq)
        };
        // The fresh manifest must confirm the advisory checkpoint before its tail is reused.
        let checkpoint = hint
            .filter(|h| {
                attempt == 0 && state.seq == 0 && cap.is_none() && (h.scan.is_some() || h.searching)
            })
            .and_then(|h| {
                h.context.cache.staging.as_ref().and_then(|manager| {
                    manager.checkpoint(&h.context.cache.key(""), wal.namespace())
                })
            });
        // A fully cold open (nothing resident, no staged checkpoint to start the tail early) lists
        // the WAL now, beside the manifest GET: the tail's first slot is not known until the
        // manifest returns, but the listing is advisory, and the slot reads that decide the
        // tail's end all begin after it.
        let mut prelisted =
            (attempt == 0 && state.seq == 0 && state.manifest_seq == 0 && checkpoint.is_none())
                .then(|| wal.list_tail());
        let mut speculative_tail = checkpoint.map(|c| {
            wal.tail_sized_bounded(c.indexed_through, u64::MAX)
                .boxed()
                .fuse()
        });
        let mut completed_tail = None;
        // The notice exists only for a cold unfiltered open; warm queries allocate nothing here.
        let (layouts_tx, layouts_rx) =
            if state.ann_dirs.is_empty() && hint.is_some_and(|hint| hint.scan.is_some()) {
                let (tx, rx) = tokio::sync::watch::channel(None);
                (Some(tx), Some(rx))
            } else {
                (None, None)
            };
        let manifest_read = async {
            let result = wal.manifest_view_after(known, view).await;
            if let Some(tx) = &layouts_tx {
                let tiers = result
                    .as_ref()
                    .ok()
                    .and_then(Option::as_ref)
                    .map_or(&*state.ann_tiers, |(_, m)| &m.ann_tiers);
                let attrs: BTreeSet<String> = tiers
                    .iter()
                    .filter(|(_, tiers)| !tiers.is_empty())
                    .map(|(attr, _)| attr.clone())
                    .collect();
                let _ = tx.send(Some(attrs));
            }
            result
        };
        let prefetch_read = async {
            let mut found = BTreeMap::new();
            if let Some(hint) = hint.filter(|h| state.ann_dirs.is_empty() && !h.searching) {
                let reads = hint.ann.iter().map(|a| {
                    let mut layouts = layouts_rx.clone();
                    async move {
                        // A lone unfiltered ANN query wants the block-layout directory: try its hint
                        // first, and the plain one when the namespace has none.
                        let mut got = Vec::new();
                        if hint.scan.is_some() {
                            let mut layouts =
                                layouts.take().expect("cold unfiltered layout notice");
                            // Race the paged and flat slab hints, in that priority order. A
                            // lossless upgrade also writes a segment-directory hint; downloading
                            // it here wastes megabytes when a tier answers the query. Fetch that
                            // fallback when both slab hints are absent, or as soon as the
                            // manifest proves there is no tier (preserving untiered read waves).
                            // Filtered queries still prefetch the segment hint directly.
                            let names = [
                                crate::ann_dir::paged_hint_name(a),
                                crate::ann_dir::Layout::Slabs.dir_key(a),
                            ];
                            let mut pending: Vec<futures::future::BoxFuture<'_, _>> = names
                                .iter()
                                .enumerate()
                                .map(|(i, n)| {
                                    async move {
                                        (
                                            i,
                                            crate::ann_dir::prefetch(store, wal.namespace(), n)
                                                .await,
                                        )
                                    }
                                    .boxed()
                                })
                                .collect();
                            let (force, forced) = tokio::sync::oneshot::channel();
                            let mut force = Some(force);
                            pending.push(
                                async move {
                                    tokio::select! {
                                        _ = forced => {},
                                        _ = without_tier(&mut layouts, a) => {},
                                    }
                                    (
                                        2,
                                        crate::ann_dir::prefetch(
                                            store,
                                            wal.namespace(),
                                            &crate::ann_dir::Layout::Segments.dir_key(a),
                                        )
                                        .await,
                                    )
                                }
                                .boxed(),
                            );
                            let mut results: [Option<Option<crate::ann_dir::Prefetched>>; 3] =
                                Default::default();
                            'priority: for want in 0..3 {
                                if want == 2
                                    && let Some(force) = force.take()
                                {
                                    let _ = force.send(());
                                }
                                while results[want].is_none() {
                                    let ((i, r), _, rest) =
                                        futures::future::select_all(pending).await;
                                    pending = rest;
                                    results[i] = Some(r);
                                }
                                if results[want].as_ref().is_some_and(Option::is_some) {
                                    break 'priority;
                                }
                            }
                            drop(pending);
                            // Readers look a hint up by the directory's own name.
                            let reader_names = [
                                crate::ann_dir::Layout::Slabs.dir_key(a),
                                crate::ann_dir::Layout::Slabs.dir_key(a),
                                crate::ann_dir::Layout::Segments.dir_key(a),
                            ];
                            let first = results
                                .into_iter()
                                .zip(reader_names)
                                .find_map(|(r, name)| r.flatten().map(|p| (name, p)));
                            if let Some((name, p)) = first {
                                // A paged slab directory's header says what the scan will read:
                                // start those reads now, while the manifest is still in flight.
                                if let Some((attribute, vector, k)) =
                                    hint.scan.as_ref().filter(|(s, _, _)| s == a)
                                {
                                    let (store, context, config) =
                                        (store.clone(), hint.context.clone(), hint.config.clone());
                                    let (attribute, vector, k, p) =
                                        (attribute.clone(), vector.clone(), *k, p.clone());
                                    tokio::spawn(crate::read_cache::scope(context, async move {
                                        crate::ann_dir::speculate_slab_scan(
                                            &store, p, &attribute, &vector, k, &config,
                                        )
                                        .await
                                    }));
                                }
                                got.push((name, p));
                                return got;
                            }
                        }
                        got.extend(
                            crate::ann_dir::prefetch(store, wal.namespace(), &format!("annv2:{a}"))
                                .await
                                .map(|p| (format!("annv2:{a}"), p)),
                        );
                        got
                    }
                });
                found.extend(
                    crate::read_cache::scope_hints(
                        hint.context.clone(),
                        futures::future::join_all(reads),
                    )
                    .await
                    .into_iter()
                    .flatten(),
                );
            }
            found
        };
        let (manifest, prefetched) = {
            let opening = async { tokio::join!(manifest_read, prefetch_read) };
            tokio::pin!(opening);
            if let Some(tail) = &mut speculative_tail {
                tokio::select! {
                    opened = &mut opening => opened,
                    entries = tail => {
                        completed_tail = Some(entries);
                        opening.await
                    }
                }
            } else {
                opening.await
            }
        };
        let reuse_tail = checkpoint.is_some_and(|checkpoint| {
            manifest
                .as_ref()
                .ok()
                .and_then(Option::as_ref)
                .is_some_and(|(generation, m)| {
                    !m.deleted
                        && *generation == checkpoint.generation
                        && m.indexed_through == checkpoint.indexed_through
                })
        });
        if !reuse_tail {
            // Cancel a stale scan immediately, even if its old tail is very large.
            speculative_tail = None;
            completed_tail = None;
        }
        crate::ann::stage(Instant::now(), "manifest_arrived");
        if let Some((generation, m)) = manifest.map_err(log_error)? {
            if let Some(hint) = hint
                && let Some(manager) = &hint.context.cache.staging
            {
                manager.note_checkpoint(
                    &hint.context.cache.key(""),
                    wal.namespace(),
                    (!m.deleted && m.indexed_through > 0).then_some(crate::local_ann::Checkpoint {
                        generation,
                        indexed_through: m.indexed_through,
                    }),
                );
                manager.retain_namespace(
                    &hint.context.cache.key(""),
                    wal.namespace(),
                    &m.ann_tiers,
                );
            }
            if m.indexed_through > 0
                && generation > state.manifest_seq
                && !same_checkpoint(state, &m)
            {
                // A maintenance publication can replace segments while retaining this checkpoint,
                // and remote indexing can advance through rows already in our resident overlay.
                // Preserve their Arcs instead of downloading and decoding the complete tail again.
                if !(cap.is_none() && state.fast_forward(&m, generation, m.indexed_through)) {
                    *state = if m.deleted {
                        NamespaceState {
                            seq: m.indexed_through,
                            indexed_through: m.indexed_through,
                            manifest_seq: generation,
                            ..Default::default()
                        }
                    } else {
                        NamespaceState {
                            seq: m.indexed_through,
                            exists: true,
                            schema: m.schema,
                            metric: m.distance_metric,
                            created_at: m.created_at,
                            updated_at: m.updated_at.unwrap_or(m.created_at),
                            segments: m.segments.into(),
                            root_only: m.root,
                            indexed_through: m.indexed_through,
                            manifest_seq: generation,
                            corpus: if m.text_stats.is_some() {
                                Default::default()
                            } else {
                                crate::text::checkpoint_corpus(&m.stats)
                            },
                            text_stats: m.text_stats.map(std::sync::Arc::new),
                            ann_dirs: m.ann_dirs,
                            ann_tiers: m.ann_tiers.into(),
                            lineage: m.lineage.into(),
                            bulk_load_at: m.bulk_load_at,
                            stats: m.stats.into(),
                            ..Default::default()
                        }
                    };
                }
            } else if state.root_only
                && !m.root
                && m.indexed_through > 0
                && same_checkpoint(state, &m)
            {
                // The same checkpoint in full: take the text headers the compact copy left out.
                state.segments = m.segments.into();
                state.root_only = false;
            }
            state.manifest_seq = generation.max(state.manifest_seq);
        }
        state.checkpoint_refreshed = Instant::now();
        if let Some(hint) = hint
            && let Some(manager) = &hint.context.cache.staging
        {
            manager.note_snapshot(&hint.context.cache.key(""), wal.namespace(), state);
        }
        let tail = async {
            if reuse_tail && checkpoint.is_some_and(|c| c.indexed_through == state.seq) {
                let result = match completed_tail {
                    Some(entries) => entries,
                    None => {
                        speculative_tail
                            .as_mut()
                            .expect("matching checkpoint probe")
                            .await
                    }
                };
                if let Ok(entries) = result {
                    let entries = (entries, false);
                    // The probe began after this query began. A slot committed after its
                    // first miss is a concurrent write, and can belong to the next snapshot.
                    // Writes acknowledged before the query are included by the normal WAL
                    // scan, including tombstones. No negative result survives this query.
                    metrics::counter!("blowfish_wal_speculation_total", "outcome" => "reused")
                        .increment(1);
                    return Ok(entries);
                }
            }
            // A changed checkpoint or a speculative error takes the existing serial path,
            // including its reclamation retry. Speculation cannot turn an error into a miss.
            if checkpoint.is_some() {
                metrics::counter!("blowfish_wal_speculation_total", "outcome" => "fallback")
                    .increment(1);
            }
            let budget = cap.unwrap_or(u64::MAX).saturating_sub(state.tail_bytes);
            if prefix {
                // An empty tail takes its first entry whatever the budget.
                wal.tail_sized_prefix_listed(
                    state.seq,
                    if state.tail_bytes == 0 {
                        budget.max(1)
                    } else {
                        budget
                    },
                    prelisted.take(),
                )
                .await
            } else {
                wal.tail_sized_bounded_listed(state.seq, budget, prelisted.take())
                    .await
                    .map(|e| (e, false))
            }
        };
        let tail = if let Some(hint) = hint.filter(|h| !state.segments.is_empty() && !h.searching) {
            // The checkpoint's files do not depend on the tail: open them meanwhile.
            let shadowed = tokio::sync::Notify::new();
            let (segments, text) = (state.segments.clone(), state.text_stats.clone());
            let dirs = state.ann_dirs.clone();
            let slabs = state.ann_tiers.clone();
            let lineage = state.lineage.clone();
            let schema = state.schema.clone();
            let splits = hint.splits_text(&dirs, &slabs, &segments, &lineage);
            if splits {
                // The text half keeps warming behind the query: its reads are single-flighted
                // with the query's own, so nothing is fetched twice.
                let (hint, store, segments, text, dirs, slabs, schema) = (
                    hint.clone(),
                    store.clone(),
                    segments.clone(),
                    text.clone(),
                    dirs.clone(),
                    slabs.clone(),
                    schema.clone(),
                );
                let none = BTreeMap::new();
                tokio::spawn(async move {
                    hint.warm(
                        Part::OnlyText,
                        &store,
                        &segments,
                        text.as_deref(),
                        &dirs,
                        &slabs,
                        &[],
                        &none,
                        &schema,
                    )
                    .await
                });
            }
            let part = if splits { Part::WithoutText } else { Part::All };
            // The ID speculation stops as soon as the confirmed tail shadows every requested ID.
            let spec = async {
                let Some(q) = hint.id_lookup.as_deref() else {
                    return;
                };
                let work = futures::future::join_all(
                    segments
                        .iter()
                        .map(|seg| crate::streaming::speculate(store, seg, &schema, q)),
                );
                tokio::select! {
                    _ = work => {}
                    () = shadowed.notified() => {}
                }
            };
            let spec_state = hint.search.as_ref().map(|_| {
                let mut copy = state.without_docs();
                copy.shadowed.insert(Id::String(SENTINEL.into()));
                std::sync::Arc::new(copy)
            });
            let search = async {
                let (Some(plan), Some(copy)) = (hint.search.as_ref(), spec_state) else {
                    return;
                };
                let Ok(permit) = plan.permits.clone().try_acquire_owned() else {
                    return;
                };
                // Speculation is spare work: a server full of cold opens keeps its CPU and
                // bandwidth for the queries themselves.
                let Ok(slot) = plan.slot.clone().try_acquire_owned() else {
                    return;
                };
                let (store, config, request) =
                    (store.clone(), hint.config.clone(), plan.request.clone());
                // The permit and the slot travel with the context, not with this run: they are
                // released when the last advisory task that carries the context has finished.
                let context = hint.context.speculative().holding((permit, slot));
                let run =
                    crate::query_worker::run_io(tokio::runtime::Handle::current(), async move {
                        crate::read_cache::scope(
                            context,
                            crate::indexed::execute(&store, &copy, &request, &config, false),
                        )
                        .await
                        .map(drop)
                    });
                // The run is not awaited: the snapshot (and so the real query) starts the moment
                // the tail is read, while the speculation keeps filling the single-flighted
                // caches the real run reads. The request's context owns it, so it ends with the
                // request (a speculation that finished earlier just drops its handle).
                let (handle, registration) = futures::future::AbortHandle::new_pair();
                tokio::spawn(futures::future::Abortable::new(run, registration));
                *hint
                    .context
                    .spec_guard
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) =
                    Some(crate::read_cache::AbortOnDrop(handle));
            };
            let tail = async {
                let result = tail.await;
                if let (Some(q), Ok((entries, _))) = (hint.id_lookup.as_deref(), &result)
                    && crate::streaming::tail_shadows_every_id(q, entries)
                {
                    shadowed.notify_one();
                }
                result
            };
            tokio::join!(
                tail,
                spec,
                search,
                hint.warm(
                    part,
                    store,
                    &segments,
                    text.as_deref(),
                    &dirs,
                    &slabs,
                    &lineage,
                    &prefetched,
                    &schema
                )
            )
            .0
        } else {
            tail.await
        };
        match tail {
            Ok((entries, mut truncated)) => {
                crate::ann::stage(Instant::now(), "snapshot tail and warm done");
                for (taken, sized) in entries.into_iter().enumerate() {
                    let bf_wal::SizedEntry {
                        seq,
                        entry,
                        bytes: size,
                    } = sized;
                    let first = prefix && state.tail_bytes == 0 && taken == 0;
                    if !first && cap.is_some_and(|cap| state.tail_bytes.saturating_add(size) > cap)
                    {
                        truncated = true;
                        break;
                    }
                    crate::branch::replay_sized(store, wal, seq, entry, size, state).await?;
                }
                state.refreshed = Instant::now();
                return Ok(truncated);
            }
            Err(bf_wal::Error::Pruned | bf_wal::Error::Format) if attempt < 2 => continue,
            Err(e) => return Err(log_error(e)),
        }
    }
    unreachable!()
}
/// Remove tail-shadowed IDs before searching any immutable segment.
pub(crate) async fn allowed(
    store: &Storage,
    state: &NamespaceState,
    seg: &bf_wal::Segment,
    f: Option<&Filter>,
) -> Result<RoaringBitmap, ApiError> {
    allowed_with(store, state, seg, f, true).await
}
/// `allowed`, optionally leaving tail-shadowed rows in (the directory ANN path drops them by
/// ID from its winners instead of opening the segment's ID index).
pub(crate) async fn allowed_with(
    store: &Storage,
    state: &NamespaceState,
    seg: &bf_wal::Segment,
    f: Option<&Filter>,
    unshadow: bool,
) -> Result<RoaringBitmap, ApiError> {
    let mut live = if let Some(f) = f {
        filter::validate(f, &state.schema, false)?;
        segment::filter_live(store, seg, f, &state.schema)
            .await?
            .as_ref()
            .clone()
    } else {
        segment::live(store, seg).await?
    };
    if unshadow && !state.shadowed.is_empty() {
        let prepared = crate::read_cache::context()
            .and_then(|context| context.text_shadowed)
            .and_then(|masks| masks.get(&seg.id).cloned());
        if let Some(rows) = prepared {
            live -= rows;
        } else {
            live -= segment::lookup_many(store, seg, &state.shadowed).await?;
        }
    }
    Ok(live)
}
pub(crate) async fn materialize(
    store: &Storage,
    state: &NamespaceState,
) -> Result<NamespaceState, ApiError> {
    crate::vector_locator::scope(state, materialize_inner(store, state)).await
}

async fn materialize_inner(
    store: &Storage,
    state: &NamespaceState,
) -> Result<NamespaceState, ApiError> {
    let mut full = state.clone();
    for seg in &state.segments {
        let live = allowed(store, state, seg, None).await?;
        full.docs
            .extend(crate::shared(segment::documents(store, seg, &live).await?));
    }
    // Schema drops apply immediately even while older segment columns remain on disk.
    full.docs.each_value_mut(|doc| {
        std::sync::Arc::make_mut(doc).retain(|name, _| state.schema.contains_key(name));
    });
    Ok(full)
}
/// The live rows matching any of a write's filters, as the query engine's filter evaluation finds
/// them: tail documents by ID and segment rows by ordinal (`rows[i]` belongs to `state.segments[i]`).
/// Tail-shadowed rows are excluded. No document is read.
struct Candidates {
    tail: BTreeSet<Id>,
    rows: Vec<RoaringBitmap>,
}

/// Parallel segment passes per filtered write.
const SEGMENT_WAVE: usize = 4;

async fn segment_candidates(
    store: &Storage,
    state: &NamespaceState,
    seg: &bf_wal::Segment,
    filters: &[&Filter],
) -> Result<RoaringBitmap, ApiError> {
    let mut rows = RoaringBitmap::new();
    for f in filters {
        rows |= allowed(store, state, seg, Some(f)).await?;
    }
    Ok(rows)
}

/// Documents of the rows a write hydrates in one segment: the named IDs that are live there,
/// plus the filter matches (already row ordinals). IDs in `live_only` (unconditional deletes, which
/// need to know a row exists but never read its values) come back as a list of IDs, found from the
/// ID list alone, unless a full document was also requested for them.
async fn segment_documents(
    store: &Storage,
    seg: &bf_wal::Segment,
    named: &BTreeSet<Id>,
    live_only: &BTreeSet<Id>,
    matched: Option<&RoaringBitmap>,
) -> Result<(std::collections::BTreeMap<Id, Document>, Vec<Id>), ApiError> {
    let mut rows = RoaringBitmap::new();
    let mut stubs = RoaringBitmap::new();
    if !named.is_empty() || !live_only.is_empty() {
        let live = segment::live(store, seg).await?;
        rows = segment::lookup_many(store, seg, named).await? & &live;
        stubs = segment::lookup_many(store, seg, live_only).await? & live;
    }
    if let Some(matched) = matched {
        rows |= matched;
    }
    stubs -= &rows;
    let docs = hydrate_rows(store, seg, &rows).await?;
    let stubs = if stubs.is_empty() {
        Vec::new()
    } else {
        segment::row_ids(store, seg, &stubs).await?
    };
    Ok((docs, stubs))
}

/// Row ordinals per hydration task (2,048, a multiple of the 256-row column block), and the rows below
/// which one task does all the work.
const HYDRATE_CHUNK_BITS: u32 = 11;
const HYDRATE_PARALLEL_MIN: u64 = 4096;
/// Hydration tasks in flight per segment.
const HYDRATE_TASKS: usize = 8;

/// [`segment::documents`], with the decoding of a large row set spread over runtime tasks (each
/// in this write's read context) in chunks of whole column blocks. A lone small write, or a
/// busy server (`fan_out`), reads on this task.
async fn hydrate_rows(
    store: &Storage,
    seg: &bf_wal::Segment,
    rows: &RoaringBitmap,
) -> Result<std::collections::BTreeMap<Id, Document>, ApiError> {
    if rows.len() < HYDRATE_PARALLEL_MIN || !crate::fan_out() {
        return segment::documents(store, seg, rows).await;
    }
    let mut chunks: std::collections::BTreeMap<u32, RoaringBitmap> = Default::default();
    for row in rows {
        chunks
            .entry(row >> HYDRATE_CHUNK_BITS)
            .or_default()
            .insert(row);
    }
    let context = crate::read_cache::context();
    let mut waiting = chunks.into_values();
    let mut set = tokio::task::JoinSet::new();
    let mut out = std::collections::BTreeMap::new();
    loop {
        while set.len() < HYDRATE_TASKS
            && let Some(chunk) = waiting.next()
        {
            let (store, seg, context) = (store.clone(), seg.clone(), context.clone());
            set.spawn(async move {
                let job = async { segment::documents(&store, &seg, &chunk).await };
                match context {
                    Some(context) => crate::read_cache::scope(context, job).await,
                    None => job.await,
                }
            });
        }
        let Some(joined) = set.join_next().await else {
            break;
        };
        out.extend(joined.map_err(segment::index_error)??);
    }
    Ok(out)
}

async fn filter_candidates(
    store: &Storage,
    state: &NamespaceState,
    filters: &[&Filter],
) -> Result<Candidates, ApiError> {
    let mut tail = BTreeSet::new();
    for f in filters {
        filter::validate(f, &state.schema, false)?;
        for (id, doc) in &state.docs {
            if filter::matches(f, Some(doc), None, &state.schema)? {
                tail.insert(id.clone());
            }
        }
    }
    let mut rows = Vec::with_capacity(state.segments.len());
    for wave in state.segments.chunks(SEGMENT_WAVE) {
        let mut jobs = Vec::with_capacity(wave.len());
        for seg in wave {
            jobs.push(segment_candidates(store, state, seg, filters));
        }
        rows.extend(futures::future::try_join_all(jobs).await?);
    }
    rows.shrink_to_fit();
    Ok(Candidates { tail, rows })
}

/// A write group's evaluation state, and for a pure `delete_by_filter` the sorted IDs it deletes.
pub(crate) struct ForWrites {
    pub state: NamespaceState,
    /// Set only for a group that is exactly one `delete_by_filter`: no row was loaded, and the
    /// validated ID set is the delete batch (`write::prepare_resolved`).
    pub resolved_deletes: Option<Vec<Id>>,
}

/// A request that only deletes by filter: nothing else in it reads or writes a document.
fn is_pure_delete(req: &PackedWriteRequest) -> bool {
    req.delete_by_filter.is_some()
        && req.upsert_rows.is_none()
        && req.upsert_columns.is_none()
        && req.patch_rows.is_none()
        && req.patch_columns.is_none()
        && req.deletes.is_none()
        && req.patch_by_filter.is_none()
        && req.upsert_condition.is_none()
        && req.patch_condition.is_none()
        && req.delete_condition.is_none()
        && req.schema.is_none()
        && req.copy_from_namespace.is_none()
        && req.branch_from_namespace.is_none()
}

/// Patches, conditions, and filtered writes hydrate only the rows they name or match;
/// unconditional replacements need no old documents.
pub(crate) async fn for_writes(
    store: &Storage,
    state: &NamespaceState,
    pending: &[Pending<Operation, Result<WriteResponse, ApiError>>],
    overlay: &[std::sync::Arc<bf_wal::WalEntry>],
) -> Result<ForWrites, ApiError> {
    crate::vector_locator::scope(state, for_writes_inner(store, state, pending, overlay)).await
}

async fn for_writes_inner(
    store: &Storage,
    state: &NamespaceState,
    pending: &[Pending<Operation, Result<WriteResponse, ApiError>>],
    overlay: &[std::sync::Arc<bf_wal::WalEntry>],
) -> Result<ForWrites, ApiError> {
    let mut stage = std::time::Instant::now();
    let mut wanted = BTreeSet::new();
    let mut hydrate = BTreeSet::new();
    // Unconditional deletes: only whether the row is live matters (a delete record carries IDs,
    // and `rows_affected` counts live rows), so these load an ID stub rather than the document.
    let mut live_only = BTreeSet::new();
    let mut filters: Vec<&Filter> = vec![];
    for p in pending {
        let Operation::Write(req, _, _activity, ..) = &p.request else {
            continue;
        };
        for f in req
            .delete_by_filter
            .iter()
            .chain(req.patch_by_filter.iter().map(|p| &p.filters))
        {
            filters.push(f);
        }
        // Replacements only read old values for a condition. Patches always need them.
        for (rows, columns, needs_old) in [
            (
                &req.upsert_rows,
                &req.upsert_columns,
                req.upsert_condition.is_some(),
            ),
            (&req.patch_rows, &req.patch_columns, true),
        ] {
            let column_ids = columns
                .as_ref()
                .and_then(|c| c.get("id"))
                .and_then(WriteValue::array);
            let row_ids = rows.iter().flatten().filter_map(|row| row.get("id"));
            for id in row_ids
                .chain(column_ids.into_iter().flatten())
                .filter_map(WriteValue::id)
            {
                if needs_old {
                    hydrate.insert(id.clone());
                }
                wanted.insert(id);
            }
        }
        // A request that also filters evaluates its filters over every loaded row, so its deletes
        // load whole documents (a stub would be judged on attributes it lacks).
        if req.delete_condition.is_some()
            || req.delete_by_filter.is_some()
            || req.patch_by_filter.is_some()
        {
            hydrate.extend(req.deletes.iter().flatten().cloned());
        } else {
            live_only.extend(req.deletes.iter().flatten().cloned());
        }
        wanted.extend(req.deletes.iter().flatten().cloned());
    }
    let mut found = None;
    if !filters.is_empty() {
        // A filtered write may touch any row that matches in the committed state, plus any row an
        // earlier write in this group names (already in `wanted`): every other row keeps its
        // stored values, so it matches exactly when it matches now. Filtered writes are commit
        // barriers (`is_barrier`), so no in-flight group (overlay) exists and the group is a single
        // request, but the state is still re-read on every commit retry, so the filter is never
        // resolved against a stale state. If the filter cannot be resolved, the full scan decides.
        debug_assert!(overlay.is_empty() && pending.len() == 1);
        match filter_candidates(store, state, &filters).await {
            Ok(c) => {
                let pure = overlay.is_empty()
                    && matches!(pending, [p] if matches!(&p.request,
                        Operation::Write(req, None, ..) if is_pure_delete(req)));
                if pure {
                    // The validated ID set is the delete batch: load nothing.
                    let mut ids = c.tail;
                    for (seg, rows) in state.segments.iter().zip(&c.rows) {
                        if rows.is_empty() {
                            continue;
                        }
                        let seg_ids = segment::ids(store, seg).await?;
                        for row in rows {
                            ids.insert(
                                seg_ids
                                    .get(row as usize)
                                    .ok_or_else(segment::corrupt)?
                                    .clone(),
                            );
                        }
                    }
                    return Ok(ForWrites {
                        state: state.for_write(),
                        resolved_deletes: Some(ids.into_iter().collect()),
                    });
                }
                wanted.extend(c.tail.iter().cloned());
                found = Some(c);
            }
            Err(_) => {
                return Ok(ForWrites {
                    state: materialize(store, state).await?,
                    resolved_deletes: None,
                });
            }
        }
    }
    if state.schema.get("id").and_then(|s| s.data_type.as_ref())
        == Some(&AttributeType::Scalar(ScalarType::Uuid))
    {
        for ids in [&mut wanted, &mut hydrate, &mut live_only] {
            *ids = std::mem::take(ids)
                .into_iter()
                .map(|id| match id {
                    Id::String(s) => uuid::Uuid::parse_str(&s)
                        .map(|id| Id::String(id.to_string()))
                        .unwrap_or(Id::String(s)),
                    id => id,
                })
                .collect();
        }
    }
    crate::record_stage(
        "for_writes_collect",
        std::mem::replace(&mut stage, std::time::Instant::now()),
    );
    // A write reads only the rows it names: tail rows by ID here, segment rows below.
    let mut full = state.for_write();
    for id in &wanted {
        if let Some(doc) = state.docs.get(id) {
            full.docs.insert(id.clone(), doc.clone());
        }
    }
    let hydrate = hydrate
        .into_iter()
        .filter(|id| !state.shadowed.contains(id))
        .collect::<BTreeSet<_>>();
    // A row some write in the group reads in full is not also a stub.
    live_only.retain(|id| !state.shadowed.contains(id) && !hydrate.contains(id));
    let found_rows = found.as_ref().map(|c| c.rows.as_slice());
    if !hydrate.is_empty() || !live_only.is_empty() || found_rows.is_some() {
        // Named rows are found by ID; filter matches already carry their segment and ordinal.
        let mut loaded = Vec::new();
        for (wave, base) in state
            .segments
            .chunks(SEGMENT_WAVE)
            .zip((0..).step_by(SEGMENT_WAVE))
        {
            let mut jobs = Vec::with_capacity(wave.len());
            for (i, seg) in wave.iter().enumerate() {
                let matched = found_rows.map(|rows| &rows[base + i]);
                jobs.push(segment_documents(store, seg, &hydrate, &live_only, matched));
            }
            loaded.extend(futures::future::try_join_all(jobs).await?);
        }
        crate::record_stage(
            "for_writes_segments",
            std::mem::replace(&mut stage, std::time::Instant::now()),
        );
        // Stubs share one empty document: a delete asks only whether a row is there.
        let empty = std::sync::Arc::new(Document::new());
        let mut stubs = Vec::new();
        for (docs, ids) in loaded {
            full.docs.extend(crate::shared(docs));
            stubs.extend(ids);
        }
        if full.docs.is_empty() {
            full.docs = stubs.into_iter().map(|id| (id, empty.clone())).collect();
        } else {
            full.docs
                .extend(stubs.into_iter().map(|id| (id, empty.clone())));
        }
        crate::record_stage(
            "for_writes_install",
            std::mem::replace(&mut stage, std::time::Instant::now()),
        );
    }
    // Groups that are staged but not yet committed come first in the log: a write must see their
    // effect on the rows it names (and their schema), without applying every in-flight document.
    for entry in overlay {
        for batch in &entry.batches {
            full.apply_filtered(batch, &wanted);
        }
    }
    crate::record_stage(
        "for_writes_overlay",
        std::mem::replace(&mut stage, std::time::Instant::now()),
    );
    full.docs.each_value_mut(|doc| {
        if !doc.is_empty() {
            std::sync::Arc::make_mut(doc).retain(|name, _| state.schema.contains_key(name));
        }
    });
    crate::record_stage("for_writes_retain", stage);
    Ok(ForWrites {
        state: full,
        resolved_deletes: None,
    })
}

/// Exact row and logical-byte totals without materializing unaffected segment rows.
pub(crate) async fn statistics(
    store: &Storage,
    state: &NamespaceState,
) -> Result<bf_wal::NamespaceStats, ApiError> {
    crate::vector_locator::scope(state, statistics_inner(store, state)).await
}

async fn statistics_inner(
    store: &Storage,
    state: &NamespaceState,
) -> Result<bf_wal::NamespaceStats, ApiError> {
    let mut stats = (*state.stats).clone();
    if !state.shadowed.is_empty() {
        for seg in &state.segments {
            let rows = segment::lookup_many(store, seg, &state.shadowed).await?
                & segment::live(store, seg).await?;
            let old = crate::statistics::rows(store, seg, &rows, &state.schema, false).await?;
            stats.rows = stats.rows.saturating_sub(old.rows);
            stats.logical_bytes = stats.logical_bytes.saturating_sub(old.logical_bytes);
        }
    }
    stats.rows += state.docs.len() as u64;
    stats.logical_bytes += state
        .docs
        .values()
        .map(|d| serde_json::to_vec(&**d).expect("document serializes").len() as u64)
        .sum::<u64>();
    Ok(stats)
}

#[cfg(test)]
mod cold_tier_tests {
    use super::*;
    use crate::{Engine, EngineConfig, ReclusterOptions, read_cache};

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tier_only_cold_open_skips_ids_but_uncovered_segments_keep_their_warmup() {
        let parent = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.scratch");
        std::fs::create_dir_all(&parent).unwrap();
        let work = tempfile::Builder::new()
            .prefix("cold-tier-")
            .tempdir_in(parent)
            .unwrap();
        let store = Storage::open(&bf_storage::StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let engine = Engine::with_config(
            store.clone(),
            EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                ..Default::default()
            },
        );
        let rows: Vec<_> = (0..4096u32)
            .map(|id| {
                serde_json::json!({
                    "id": id, "vector": [id as f32, (id % 17) as f32]
                })
            })
            .collect();
        engine
            .write(
                "t",
                serde_json::from_value(serde_json::json!({
                    "distance_metric": "euclidean_squared", "upsert_rows": rows
                }))
                .unwrap(),
            )
            .await
            .unwrap();
        engine.index_namespace("t", true).await.unwrap();
        engine
            .recluster(
                "t",
                &ReclusterOptions {
                    attribute: "vector".into(),
                    cells: 4,
                    cluster_rows: 200,
                    max_slab_rows: 2000,
                    scratch: work.path().join("build"),
                },
            )
            .await
            .unwrap();
        let query: QueryRequest = serde_json::from_value(serde_json::json!({
            "rank_by": ["vector", "ANN", [17., 0.]], "top_k": 1,
            "include_attributes": ["id"]
        }))
        .unwrap();
        let expected = engine.query("t", query.clone()).await.unwrap();
        let wal = Wal::new(store.clone(), "t").unwrap();
        let (seq, mut manifest) = wal.latest_manifest().await.unwrap().unwrap();
        let ids = manifest.segments[0].files["ids"].clone();
        manifest.ann_dirs.clear();
        wal.publish_fenced(seq, manifest.indexer_epoch, &manifest)
            .await
            .unwrap();
        engine.drop_caches().await;
        let actual = engine.query("t", query.clone()).await.unwrap();
        assert_eq!(
            serde_json::to_value(actual.result.rows).unwrap(),
            serde_json::to_value(expected.result.rows).unwrap()
        );
        let cached_ids = || {
            let context = read_cache::ReadContext::new(engine.0.read_cache.clone());
            let ids = ids.clone();
            async move {
                read_cache::scope(context, async move {
                    read_cache::get::<segment::IdIndex>(&format!("validated:{}", ids.key), 0)
                        .is_some()
                })
                .await
            }
        };
        assert!(
            !cached_ids().await,
            "a covering tier must not load the source ID dictionary"
        );

        let sets = &manifest.ann_tiers["vector"];
        let mut uncovered = manifest.segments.clone();
        let mut extra = uncovered[0].clone();
        extra.id = "uncovered".into();
        uncovered.push(extra);
        assert!(!tiers_cover_all(&uncovered, &manifest.lineage, sets));
        let mut stale = manifest.segments.clone();
        stale[0].row_count += 1;
        assert!(!tiers_cover_all(&stale, &manifest.lineage, sets));
        assert!(!tiers_cover_all(&manifest.segments, &manifest.lineage, &[]));
        let mut moved = manifest.segments.clone();
        let source = moved[0].id.clone();
        moved[0].id = "moved".into();
        let lineage = vec![bf_wal::Lineage {
            source,
            parts: vec![bf_wal::LineagePart {
                target: moved[0].id.clone(),
                rows: moved[0].row_count,
                map: ids.clone(),
            }],
        }];
        assert!(tiers_cover_all(&moved, &lineage, sets));
        assert!(!tiers_cover_all(&moved, &[], sets));

        let (seq, mut manifest) = wal.latest_manifest().await.unwrap().unwrap();
        manifest.ann_tiers.clear();
        wal.publish_fenced(seq, manifest.indexer_epoch, &manifest)
            .await
            .unwrap();
        engine.drop_caches().await;
        engine.query("t", query).await.unwrap();
        assert!(
            cached_ids().await,
            "an uncovered ANN query still warms its ID dictionary"
        );
        assert!(engine.shutdown(std::time::Duration::from_secs(5)).await);
    }
}
#[cfg(test)]
mod id_lookup_gate_tests {
    use super::*;

    /// Only a cold open (the same condition that prefetches an ANN scan) speculates an ID lookup:
    /// a warm open searches its resident checkpoint concurrently, so a second hydration would
    /// only duplicate decode and predicate work.
    #[test]
    fn a_warm_open_does_not_speculate_an_id_lookup() {
        let request: QueryRequest = serde_json::from_value(serde_json::json!(
            {"rank_by":["id","asc"],"filters":["id","In",[1,2]],"limit":{"total":5}}
        ))
        .unwrap();
        let context = crate::read_cache::ReadContext::new(std::sync::Arc::new(
            crate::read_cache::DecodedCache::new(1 << 20, 1),
        ));
        let config = crate::EngineConfig::default();
        let hint = |cold| OpenHint::for_request(&request, context.clone(), &config, cold);
        assert!(hint(true).id_lookup.is_some());
        assert!(hint(false).id_lookup.is_none());
    }
}
#[cfg(test)]
mod scan_hint_tests {
    use super::*;

    fn scan_of(request: serde_json::Value, cold: bool) -> Option<(String, usize)> {
        let request: QueryRequest = serde_json::from_value(request).unwrap();
        let context = crate::read_cache::ReadContext::new(std::sync::Arc::new(
            crate::read_cache::DecodedCache::new(1 << 20, 1),
        ));
        let config = crate::EngineConfig::default();
        OpenHint::for_request(&request, context, &config, cold)
            .scan
            .map(|(attribute, _, k)| (attribute, k))
    }
    fn ann(limit: usize) -> serde_json::Value {
        serde_json::json!({"rank_by":["vector","ANN",[0.5,0.5]],"limit":{"total":limit}})
    }
    fn bm25() -> serde_json::Value {
        serde_json::json!({"rank_by":["text","BM25","cat"],"limit":{"total":50}})
    }

    /// A hybrid's one unfiltered ANN leg starts its scan early with its own limit, as a lone
    /// query does; several vector legs, a filter, or a per-group limit leave the scan to the
    /// query, and a warm open never prefetches.
    #[test]
    fn a_hybrid_prefetches_its_one_unfiltered_vector_leg() {
        let hybrid = |legs: Vec<serde_json::Value>| serde_json::json!({ "queries": legs });
        assert_eq!(
            scan_of(ann(10), true),
            Some(("vector".to_string(), 10)),
            "lone query"
        );
        assert_eq!(
            scan_of(hybrid(vec![ann(50), bm25()]), true),
            Some(("vector".to_string(), 50))
        );
        assert_eq!(
            scan_of(hybrid(vec![bm25(), ann(50)]), true),
            Some(("vector".to_string(), 50))
        );
        assert_eq!(scan_of(hybrid(vec![ann(50), bm25()]), false), None);
        assert_eq!(scan_of(hybrid(vec![ann(50), ann(20), bm25()]), true), None);
        let mut filtered = ann(50);
        filtered["filters"] = serde_json::json!(["category", "Eq", 1]);
        assert_eq!(scan_of(hybrid(vec![filtered.clone(), bm25()]), true), None);
        assert_eq!(scan_of(filtered, true), None);
        let mut grouped = ann(50);
        grouped["limit"] =
            serde_json::json!({"total":50,"per":{"attributes":["category"],"limit":2}});
        assert_eq!(scan_of(hybrid(vec![grouped, bm25()]), true), None);
        let mut offset = ann(50);
        offset["offset"] = serde_json::json!(5);
        assert_eq!(
            scan_of(hybrid(vec![offset, bm25()]), true),
            Some(("vector".to_string(), 55))
        );
    }
}
