//! Bounded scalar scans: one column block, top-k rows, or aggregate states at a time.
use crate::{NamespaceState, filter, query, segment, snapshot};
use bf_storage::Storage;
use bf_types::*;
use serde_json::{Value, json};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap},
};

#[derive(Clone)]
struct RankKey {
    values: Vec<(Value, bool)>,
    id: Id,
}
impl PartialEq for RankKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for RankKey {}
impl PartialOrd for RankKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for RankKey {
    fn cmp(&self, other: &Self) -> Ordering {
        for ((a, desc), (b, _)) in self.values.iter().zip(&other.values) {
            let cmp = filter::compare(a, b);
            let cmp = if *desc { cmp.reverse() } else { cmp };
            if !cmp.is_eq() {
                return cmp;
            }
        }
        self.id.cmp(&other.id)
    }
}
struct Ranked {
    key: RankKey,
    doc: Document,
    group: String,
}
impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key.cmp(&other.key)
    }
}
impl std::borrow::Borrow<RankKey> for Ranked {
    fn borrow(&self) -> &RankKey {
        &self.key
    }
}

/// With diversification, both the global winners and each group contain at most k entries.
#[derive(Default)]
struct Winners {
    heap: BinaryHeap<Ranked>,
    ranked: BTreeSet<Ranked>,
    groups: HashMap<String, BTreeSet<RankKey>>,
}
impl Winners {
    fn insert(&mut self, row: Ranked, k: usize, per: Option<usize>) {
        let Some(per) = per else {
            if self.heap.len() < k {
                self.heap.push(row);
            } else if self.heap.peek().is_some_and(|worst| row < *worst) {
                self.heap.pop();
                self.heap.push(row);
            }
            return;
        };
        if let Some(group) = self.groups.get(&row.group)
            && group.len() >= per
        {
            let worst = group.last().expect("nonempty group").clone();
            if row.key >= worst {
                return;
            }
            let old = self.ranked.take(&worst).expect("group winner");
            self.remove_group(&old);
        }
        if self.ranked.len() == k {
            if self.ranked.last().is_some_and(|worst| row >= *worst) {
                return;
            }
            let old = self.ranked.pop_last().expect("full winners");
            self.remove_group(&old);
        }
        self.groups
            .entry(row.group.clone())
            .or_default()
            .insert(row.key.clone());
        self.ranked.insert(row);
    }
    fn remove_group(&mut self, row: &Ranked) {
        let group = self.groups.get_mut(&row.group).expect("winner group");
        group.remove(&row.key);
        if group.is_empty() {
            self.groups.remove(&row.group);
        }
    }
    /// The ID of the worst of `k` held rows, once `k` are held (only for a scan ordered by `id`
    /// alone, whose heap is ordered by ID in the direction asked).
    fn cutoff(&self, k: usize) -> Option<Id> {
        (self.heap.len() >= k && k > 0)
            .then(|| self.heap.peek().map(|worst| worst.key.id.clone()))
            .flatten()
    }
    fn len(&self) -> usize {
        self.heap.len()
    }
    fn documents(self) -> BTreeMap<Id, Document> {
        self.heap
            .into_iter()
            .chain(self.ranked)
            .map(|r| (r.key.id, r.doc))
            .collect()
    }
}
#[derive(Default)]
struct Accumulator {
    count: u64,
    integer: i128,
    integer_overflow: bool,
    float: f64,
    has_float: bool,
    extremum: Option<Value>,
}
impl Accumulator {
    fn add(&mut self, doc: &Document, agg: &Aggregate) {
        let value = agg
            .attribute
            .as_ref()
            .and_then(|a| doc.get(a))
            .filter(|v| !v.is_null());
        if agg.attribute.is_none() || value.is_some() {
            self.count += 1;
        }
        let Some(value) = value else {
            return;
        };
        match agg.op {
            AggregateOp::Count => {}
            AggregateOp::Sum => {
                self.has_float |= value.as_number().is_some_and(|v| v.is_f64());
                self.float += value.as_f64().unwrap_or(0.0);
                let n = value
                    .as_i64()
                    .map(i128::from)
                    .or_else(|| value.as_u64().map(i128::from))
                    .unwrap_or(0);
                if let Some(sum) = self.integer.checked_add(n) {
                    self.integer = sum;
                } else {
                    self.integer_overflow = true;
                }
            }
            AggregateOp::Min | AggregateOp::Max => {
                if self.extremum.as_ref().is_none_or(|old| {
                    let cmp = filter::compare(value, old);
                    if agg.op == AggregateOp::Min {
                        cmp.is_lt()
                    } else {
                        cmp.is_gt()
                    }
                }) {
                    self.extremum = Some(value.clone());
                }
            }
        }
    }
    fn finish(self, agg: &Aggregate) -> Result<Value, ApiError> {
        Ok(match agg.op {
            AggregateOp::Count => json!(self.count),
            AggregateOp::Min | AggregateOp::Max => self.extremum.unwrap_or(Value::Null),
            AggregateOp::Sum if self.has_float => {
                if !self.float.is_finite() {
                    return Err(ApiError::bad("aggregation sum overflow"));
                }
                json!(self.float)
            }
            AggregateOp::Sum => {
                if self.integer_overflow {
                    return Err(ApiError::bad("aggregation sum overflow"));
                }
                if let Ok(n) = i64::try_from(self.integer) {
                    json!(n)
                } else if let Ok(n) = u64::try_from(self.integer) {
                    json!(n)
                } else {
                    return Err(ApiError::bad("aggregation sum overflow"));
                }
            }
        })
    }
}
#[derive(Clone)]
struct GroupKey(Vec<Value>, String);
impl PartialEq for GroupKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for GroupKey {}
impl PartialOrd for GroupKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for GroupKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .iter()
            .zip(&other.0)
            .map(|(a, b)| filter::compare(a, b))
            .find(|c| !c.is_eq())
            .unwrap_or_else(|| self.1.cmp(&other.1))
    }
}
struct Scan<'a> {
    q: &'a QueryRequest,
    winners: Winners,
    groups: BTreeMap<GroupKey, Vec<Accumulator>>,
}
impl Scan<'_> {
    fn row(&mut self, id: Id, doc: Document) -> Result<(), ApiError> {
        let k = self.q.total().unwrap_or(10000) + self.q.offset;
        if let Some(RankBy::Order(keys)) = &self.q.rank_by {
            let key = RankKey {
                id,
                values: keys
                    .iter()
                    .map(|key| {
                        (
                            doc.get(&key.attribute).cloned().unwrap_or(Value::Null),
                            key.direction == Direction::Desc,
                        )
                    })
                    .collect(),
            };
            let per = self.q.limit.as_ref().and_then(Limit::per);
            let group = per
                .map(|p| {
                    serde_json::to_string(
                        &p.attributes
                            .iter()
                            .map(|a| doc.get(a).unwrap_or(&Value::Null))
                            .collect::<Vec<_>>(),
                    )
                    .expect("group serializes")
                })
                .unwrap_or_default();
            self.winners
                .insert(Ranked { key, doc, group }, k, per.map(|p| p.limit));
        } else {
            let values = query::group_values(&doc, self.q.group_by.as_deref().unwrap_or_default())?;
            self.group_keys(&doc, &values, 0, &mut Vec::new(), k);
        }
        Ok(())
    }
    // Generate each array-group product incrementally; never materialize its Cartesian product.
    fn group_keys(
        &mut self,
        doc: &Document,
        values: &[Vec<Value>],
        depth: usize,
        key: &mut Vec<Value>,
        k: usize,
    ) {
        if depth == values.len() {
            let key = GroupKey(
                key.clone(),
                serde_json::to_string(key).expect("group serializes"),
            );
            if !self.groups.contains_key(&key) && self.groups.len() == k {
                if self
                    .groups
                    .last_key_value()
                    .is_some_and(|(worst, _)| key >= *worst)
                {
                    return;
                }
                self.groups.pop_last();
            }
            let aggregates = self.q.aggregate_by.as_ref().expect("aggregate scan");
            let accumulators = self.groups.entry(key).or_insert_with(|| {
                (0..aggregates.len())
                    .map(|_| Accumulator::default())
                    .collect()
            });
            for (acc, agg) in accumulators.iter_mut().zip(aggregates.values()) {
                acc.add(doc, agg);
            }
            return;
        }
        for value in &values[depth] {
            key.push(value.clone());
            self.group_keys(doc, values, depth + 1, key, k);
            key.pop();
        }
    }
}
/// The columns a scan reads. Scalars stay bounded to one 256-row block. Requested vectors remain
/// opt-in.
fn scan_columns(schema: &Schema, q: &QueryRequest) -> BTreeSet<String> {
    schema
        .iter()
        .filter(|(name, cfg)| {
            cfg.data_type
                .as_ref()
                .is_none_or(|t| t.dimensions().is_none())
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
        .collect()
}
/// The most IDs of one `id In` list whose rows a cold open fetches before the tail is known.
const SPECULATED_IDS: usize = 256;
/// Whether `q` is an ID lookup (`id Eq` or a short `id In`, ordered, at either consistency) whose
/// segment work [`speculate`] can start before the WAL tail is confirmed.
pub(crate) fn speculates(q: &QueryRequest) -> bool {
    q.queries.is_none()
        && q.aggregate_by.is_none()
        && matches!(q.rank_by, Some(RankBy::Order(_)))
        && match &q.filters {
            Some(Filter::Compare {
                attribute,
                op: FilterOp::Eq,
                ..
            }) => attribute == "id",
            Some(Filter::Compare {
                attribute,
                op: FilterOp::In,
                value,
                ..
            }) => {
                attribute == "id"
                    && value
                        .as_array()
                        .is_some_and(|ids| ids.len() <= SPECULATED_IDS)
            }
            _ => false,
        }
}
/// The IDs an [`speculates`] query asks for.
fn requested_ids(q: &QueryRequest) -> Vec<Id> {
    let value = match &q.filters {
        Some(Filter::Compare { value, .. }) => value,
        _ => return vec![],
    };
    let one = std::slice::from_ref(value);
    let values = value.as_array().map_or(one, Vec::as_slice);
    values
        .iter()
        .filter_map(|v| serde_json::from_value(v.clone()).ok())
        .collect()
}
/// Whether the tail's upserts and deletes touch every ID `q` asks for, so the checkpoint rows the
/// speculation fetched would all be discarded. A wrong `true` or `false` only costs time.
pub(crate) fn tail_shadows_every_id(q: &QueryRequest, entries: &[bf_wal::SizedEntry]) -> bool {
    let wanted = requested_ids(q);
    if wanted.is_empty() {
        return false;
    }
    let mut touched = std::collections::BTreeSet::new();
    for e in entries {
        for b in &e.entry.batches {
            touched.extend(b.deletes.iter().cloned());
            touched.extend(
                b.upserts
                    .iter()
                    .filter_map(|d| d.get("id"))
                    .filter_map(|v| serde_json::from_value::<Id>(v.clone()).ok()),
            );
        }
    }
    wanted.iter().all(|id| touched.contains(id))
}
/// Run `scan`'s reads for one checkpoint segment ahead of the confirmed WAL tail: the ID seek, the
/// rows it finds, and the files the tail's shadow check will read. Every result lands in the
/// shared caches that `scan` reads through, so the scan that follows applies the confirmed tail to
/// identical bytes and returns the same rows as it would without this. A row the tail overwrites
/// or deletes was fetched for nothing (a wasted read, never a wrong answer); a tail that changes
/// the schema changes the cache keys, so the scan simply misses. Failures are ignored: the scan
/// reports them.
pub(crate) async fn speculate(
    store: &Storage,
    seg: &bf_wal::Segment,
    schema: &Schema,
    q: &QueryRequest,
) {
    let Some(f) = q.filters.as_ref() else {
        return;
    };
    if filter::validate(f, schema, false).is_err() {
        return;
    }
    let columns = scan_columns(schema, q);
    let seek = async {
        let Ok(live) = segment::filter_live(store, seg, f, schema).await else {
            return;
        };
        crate::ann::stage(std::time::Instant::now(), "speculate_seek_done");
        let mut blocks: BTreeMap<u32, roaring::RoaringBitmap> = BTreeMap::new();
        for row in live.iter() {
            blocks.entry(row / 256).or_default().insert(row);
        }
        let _ =
            futures::future::join_all(blocks.values().map(|selected| {
                segment::projected_documents(store, seg, selected, Some(&columns))
            }))
            .await;
        crate::ann::stage(std::time::Instant::now(), "speculate_hydrated");
    };
    futures::future::join(seek, segment::warm_shadow_check(store, seg)).await;
}
pub(crate) fn supports(q: &QueryRequest) -> bool {
    q.queries.is_none() && (q.aggregate_by.is_some() || matches!(q.rank_by, Some(RankBy::Order(_))))
}
async fn scan<'q>(
    store: &Storage,
    state: &NamespaceState,
    q: &'q QueryRequest,
) -> Result<Scan<'q>, ApiError> {
    let mut scan = Scan {
        q,
        winners: Winners::default(),
        groups: BTreeMap::new(),
    };
    let columns = scan_columns(&state.schema, q);
    let ordered = id_order(q);
    let k = q.total().unwrap_or(10000) + q.offset;
    let order = ordered
        .filter(|_| k > 0)
        .and_then(|desc| SegmentOrder::plan(&state.segments, desc));
    // With an ID order to prune by, the tail's rows come first: they are live rows that no segment
    // holds (tail-shadowed segment rows are masked out), so they count toward the cutoff.
    let scan_tail = |scan: &mut Scan<'q>| -> Result<(), ApiError> {
        for (id, doc) in &state.docs {
            if q.filters
                .as_ref()
                .map(|f| filter::matches(f, Some(doc), None, &state.schema))
                .transpose()?
                .unwrap_or(true)
            {
                scan.row(id.clone(), (**doc).clone())?;
            }
        }
        Ok(())
    };
    if order.is_some() {
        scan_tail(&mut scan)?;
    }
    let mut pending: Vec<usize> = (0..state.segments.len()).collect();
    if let Some(order) = &order {
        order.sort(&mut pending);
    }
    let (mut waves, mut opened_rows, mut found_rows) = (0usize, 0u64, 0u64);
    while !pending.is_empty() {
        let take = match &order {
            None => pending.len(),
            Some(order) => {
                // A segment whose whole ID range is past the k-th best ID held cannot add a row
                // to the answer. Its live rows are exactly those its own live bitmap holds: a
                // newer segment's replacement of an ID has already cleared the older row there
                // (the bitmap is written with the replacing segment), and the tail's replacements
                // are masked by `snapshot::allowed`. So a skipped segment never hides a newer
                // version and never lets an older one through.
                if let Some(cutoff) = scan.winners.cutoff(k) {
                    pending.retain(|&i| order.can_beat(i, &cutoff));
                }
                if pending.is_empty() {
                    break;
                }
                let held = scan.winners.cutoff(k).is_some();
                // At most three waves: the first overlapping group of ranges, a wave sized from
                // the first one's yield, then everything left.
                if waves >= 2 || (held && waves > 0) {
                    pending.len()
                } else if waves == 0 {
                    order.first_wave(&pending)
                } else {
                    let missing = k.saturating_sub(scan.winners.len()).max(1) as u64;
                    let need = (2 * missing)
                        .saturating_mul(opened_rows)
                        .checked_div(found_rows)
                        .unwrap_or(u64::MAX);
                    order.sized_wave(&state.segments, &pending, need)
                }
            }
        };
        waves += 1;
        let wave: Vec<usize> = pending.drain(..take).collect();
        // Each segment's rows are found at once, so the round trips of one segment's waves
        // overlap those of the others.
        let allowed = futures::future::try_join_all(wave.iter().map(|&i| {
            let seg = &state.segments[i];
            async move {
                // A segment's rows are in ID order, so its first `k` rows in the requested
                // direction hold every row it can contribute to the answer. Mixed integer and
                // string IDs order by type (integers first) in a segment but by their JSON value
                // in the answer, so those segments are read in full.
                let desc = match ordered {
                    Some(desc) if k > 0 && segment::uniform_ids(store, seg).await? => Some(desc),
                    _ => None,
                };
                let mut allowed = None;
                if let (Some(desc), Some(f)) = (desc, q.filters.as_ref())
                    && segment::is_ordered_pattern(f)
                {
                    filter::validate(f, &state.schema, false)?;
                    let base = snapshot::allowed(store, state, seg, None).await?;
                    allowed =
                        segment::ordered_pattern_rows(store, seg, f, &state.schema, &base, desc, k)
                            .await?;
                }
                let allowed = match allowed {
                    Some(rows) => rows,
                    None => snapshot::allowed(store, state, seg, q.filters.as_ref()).await?,
                };
                Ok::<_, ApiError>(match desc {
                    Some(true) => allowed.iter().rev().take(k).collect(),
                    Some(false) => allowed.iter().take(k).collect(),
                    None => allowed,
                })
            }
        }))
        .await?;
        for (&i, allowed) in wave.iter().zip(allowed) {
            let seg = &state.segments[i];
            opened_rows += u64::from(seg.row_count);
            found_rows += allowed.len();
            crate::ann::stage(std::time::Instant::now(), "scan_allowed_done");
            let mut rows = allowed.iter().peekable();
            while let Some(first) = rows.peek().copied() {
                let block = first / 256;
                let mut selected = roaring::RoaringBitmap::new();
                while rows.peek().is_some_and(|row| *row / 256 == block) {
                    selected.insert(rows.next().expect("peeked row"));
                }
                for (id, mut doc) in
                    segment::projected_documents(store, seg, &selected, Some(&columns)).await?
                {
                    doc.retain(|name, _| state.schema.contains_key(name));
                    scan.row(id, doc)?;
                }
                crate::ann::stage(std::time::Instant::now(), "scan_hydrated");
            }
        }
    }
    if order.is_none() {
        scan_tail(&mut scan)?;
    }
    Ok(scan)
}
/// The IDs of the segments an ID-ordered scan opens first, which are the only ones worth warming
/// ahead of the scan; `None` when every segment may be opened at once.
pub(crate) fn first_wave(
    segments: &[bf_wal::Segment],
    desc: bool,
) -> Option<std::collections::BTreeSet<String>> {
    let order = SegmentOrder::plan(segments, desc)?;
    let mut pending: Vec<usize> = (0..segments.len()).collect();
    order.sort(&mut pending);
    let take = order.first_wave(&pending);
    Some(
        pending[..take]
            .iter()
            .map(|&i| segments[i].id.clone())
            .collect(),
    )
}
fn kind_differs(a: &Id, b: &Id) -> bool {
    std::mem::discriminant(a) != std::mem::discriminant(b)
}
/// How an ID-ordered scan visits segments: by the lowest possible ID (highest for `desc`), so
/// that the rows held so far can rule out the rest by their ID ranges.
struct SegmentOrder {
    desc: bool,
    ranges: Vec<Option<(Id, Id)>>,
}
impl SegmentOrder {
    /// `None` unless every segment's range is known to be of one ID kind (or unknown, which can
    /// never be skipped): ranges of different kinds do not compare the way the answer orders them.
    fn plan(segments: &[bf_wal::Segment], desc: bool) -> Option<Self> {
        let ranges: Vec<_> = segments.iter().map(segment::id_range).collect();
        let kind = |id: &Id| std::mem::discriminant(id);
        let mut kinds = ranges
            .iter()
            .flatten()
            .flat_map(|(lo, hi)| [kind(lo), kind(hi)]);
        let first = kinds.next()?;
        kinds.all(|k| k == first).then_some(Self { desc, ranges })
    }
    /// Unknown ranges first (they can never be skipped), then by lowest ID (highest for `desc`).
    fn sort(&self, pending: &mut [usize]) {
        let desc = self.desc;
        pending.sort_by(|&a, &b| match (&self.ranges[a], &self.ranges[b]) {
            (None, None) => a.cmp(&b),
            (None, _) => std::cmp::Ordering::Less,
            (_, None) => std::cmp::Ordering::Greater,
            (Some(x), Some(y)) if desc => y.1.cmp(&x.1).then(a.cmp(&b)),
            (Some(x), Some(y)) => x.0.cmp(&y.0).then(a.cmp(&b)),
        });
    }
    /// Whether segment `i` could hold a row that sorts before `cutoff`.
    fn can_beat(&self, i: usize, cutoff: &Id) -> bool {
        match &self.ranges[i] {
            None => true,
            // The answer order compares values of different ID kinds as JSON text (strings before
            // integers), which is not the derived `Id` order, so a range of another kind than
            // the cutoff says nothing about it: never skip.
            Some((lo, hi)) if kind_differs(lo, cutoff) || kind_differs(hi, cutoff) => true,
            Some((lo, hi)) => {
                if self.desc {
                    hi > cutoff
                } else {
                    lo < cutoff
                }
            }
        }
    }
    /// The end of the run of ranges that overlap, from `start`, among the sorted `pending`.
    fn cluster_end(&self, pending: &[usize], start: usize) -> usize {
        let Some((lo, hi)) = self.ranges[pending[start]].as_ref() else {
            return start + 1;
        };
        let mut reach = if self.desc { lo.clone() } else { hi.clone() };
        let mut end = start + 1;
        while let Some((nlo, nhi)) = pending.get(end).and_then(|&i| self.ranges[i].as_ref()) {
            if self.desc {
                if *nhi < reach {
                    break;
                }
                reach = reach.min(nlo.clone());
            } else {
                if *nlo > reach {
                    break;
                }
                reach = reach.max(nhi.clone());
            }
            end += 1;
        }
        end
    }
    /// The first wave: every unknown range, and the first group of overlapping ranges.
    fn first_wave(&self, pending: &[usize]) -> usize {
        let unknown = pending
            .iter()
            .take_while(|&&i| self.ranges[i].is_none())
            .count();
        if unknown == pending.len() {
            unknown
        } else {
            self.cluster_end(pending, unknown)
        }
    }
    /// Whole groups of overlapping ranges until their rows reach `need`, at least one group.
    fn sized_wave(&self, segments: &[bf_wal::Segment], pending: &[usize], need: u64) -> usize {
        let mut end = 0;
        let mut rows = 0u64;
        while end < pending.len() && (end == 0 || rows < need) {
            let next = self.cluster_end(pending, end);
            rows += pending[end..next]
                .iter()
                .map(|&i| u64::from(segments[i].row_count))
                .sum::<u64>();
            end = next;
        }
        end
    }
}
/// The direction of a query that only orders by `id`, with no diversification: `Some(true)` for
/// descending.
pub(crate) fn id_order(q: &QueryRequest) -> Option<bool> {
    match &q.rank_by {
        Some(RankBy::Order(keys))
            if keys.len() == 1
                && keys[0].attribute == "id"
                && q.limit.as_ref().and_then(Limit::per).is_none() =>
        {
            Some(keys[0].direction == Direction::Desc)
        }
        _ => None,
    }
}
/// Scalar subqueries feeding RRF also retain only competitive rows.
pub(crate) async fn order_candidates(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
) -> Result<NamespaceState, ApiError> {
    let mut candidates = state.clone();
    candidates.docs = crate::shared(scan(store, state, q).await?.winners.documents());
    Ok(candidates)
}
pub(crate) async fn execute(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
) -> Result<QueryResponse, ApiError> {
    crate::ann::stage(std::time::Instant::now(), "scan_start");
    let mut scan = scan(store, state, q).await?;
    if q.rank_by.is_some() {
        let mut candidates = state.clone();
        candidates.docs = crate::shared(scan.winners.documents());
        return query::execute(&candidates, q);
    }
    let aggregates = q.aggregate_by.as_ref().expect("aggregate scan");
    if q.group_by.is_none() && scan.groups.is_empty() {
        scan.groups.insert(
            GroupKey(vec![], "[]".into()),
            (0..aggregates.len())
                .map(|_| Accumulator::default())
                .collect(),
        );
    }
    let mut rows = Vec::new();
    for (key, accumulators) in scan.groups {
        let mut row = Document::new();
        for (group, value) in q.group_by.iter().flatten().zip(key.0) {
            let label = match group {
                GroupBy::Attribute(name) => name,
                GroupBy::ForEachUnique { label, .. } => label,
            };
            row.insert(label.clone(), value);
        }
        for ((label, agg), acc) in aggregates.iter().zip(accumulators) {
            row.insert(label.clone(), acc.finish(agg)?);
        }
        rows.push(row);
    }
    Ok(QueryResponse {
        result: if q.group_by.is_some() {
            SingleQueryResult {
                aggregation_groups: Some(rows),
                ..Default::default()
            }
        } else {
            SingleQueryResult {
                aggregations: rows.pop().map(|row| row.into_iter().collect()),
                ..Default::default()
            }
        },
        results: None,
        performance: Default::default(),
        billing: Default::default(),
    })
}

#[cfg(test)]
mod speculation_tests {
    use super::*;

    fn request(body: Value) -> QueryRequest {
        serde_json::from_value(body).unwrap()
    }
    #[test]
    fn only_short_ordered_id_lookups_speculate() {
        let order = json!(["id", "asc"]);
        for (filters, expected) in [
            (json!(["id", "Eq", 7]), true),
            (json!(["id", "In", [1, 2, 3]]), true),
            (json!(["id", "In", (0..300).collect::<Vec<_>>()]), false),
            (json!(["id", "Gt", 7]), false),
            (json!(["n", "Eq", 7]), false),
            (json!(["And", [["id", "Eq", 7], ["n", "Eq", 1]]]), false),
        ] {
            let q = request(json!({"rank_by": order, "filters": filters, "limit": {"total": 5}}));
            assert_eq!(speculates(&q), expected, "{filters}");
        }
        assert!(!speculates(&request(
            json!({"rank_by": ["id", "asc"], "limit": {"total": 5}})
        )));
        assert!(!speculates(&request(
            json!({"rank_by": ["vector", "ANN", [1.0]], "filters": ["id", "Eq", 7], "top_k": 5})
        )));
    }
    fn entry(upserts: Vec<Value>, deletes: Vec<Id>) -> bf_wal::SizedEntry {
        let now = chrono::Utc::now();
        let batch = bf_wal::WriteBatch {
            upserts: upserts
                .into_iter()
                .map(|v| v.as_object().unwrap().clone())
                .collect(),
            deletes,
            schema: Default::default(),
            distance_metric: Default::default(),
            created_at: now,
            updated_at: now,
        };
        bf_wal::SizedEntry {
            seq: 1,
            entry: bf_wal::WalEntry::new(vec![batch]),
            bytes: 0,
        }
    }
    #[test]
    fn the_tail_shadows_every_id_only_when_it_touches_all_of_them() {
        let q = request(
            json!({"rank_by":["id","asc"],"filters":["id","In",[1,2,3]],"limit":{"total":5}}),
        );
        let one =
            request(json!({"rank_by":["id","asc"],"filters":["id","Eq",7],"limit":{"total":5}}));
        assert!(!tail_shadows_every_id(&q, &[]));
        // Upserts and deletes, across two entries, cover 1, 2, and 3.
        let tail = [
            entry(vec![json!({"id":1}), json!({"id":2})], vec![]),
            entry(vec![], vec![Id::Uint(3)]),
        ];
        assert!(tail_shadows_every_id(&q, &tail));
        assert!(!tail_shadows_every_id(&q, &tail[..1]));
        assert!(!tail_shadows_every_id(
            &q,
            &[entry(vec![json!({"id":9})], vec![Id::Uint(1)])]
        ));
        assert!(tail_shadows_every_id(
            &one,
            &[entry(vec![json!({"id":7})], vec![])]
        ));
        assert!(!tail_shadows_every_id(
            &one,
            &[entry(vec![json!({"id":"7"})], vec![])]
        ));
    }
    /// Writes refuse mixed ID kinds, so build the orders by hand: a cutoff of another kind than a
    /// segment's range must never rule the segment out, and `plan` refuses ranges of mixed kinds.
    #[test]
    fn mixed_id_kinds_are_never_skipped() {
        let uint = |lo: u64, hi: u64| Some((Id::Uint(lo), Id::Uint(hi)));
        let string = |lo: &str, hi: &str| Some((Id::String(lo.into()), Id::String(hi.into())));
        let (u, s) = (Id::Uint(5), Id::String("m".into()));
        for desc in [false, true] {
            let order = SegmentOrder {
                desc,
                ranges: vec![uint(100, 200), string("a", "z"), None],
            };
            // A string cutoff against an integer range, and the reverse, in both directions.
            assert!(order.can_beat(0, &s), "desc={desc}");
            assert!(order.can_beat(1, &u), "desc={desc}");
            assert!(order.can_beat(2, &u), "desc={desc}");
        }
        // The same kind still skips: nothing in 100..=200 sorts before 5 ascending.
        let order = SegmentOrder {
            desc: false,
            ranges: vec![uint(100, 200)],
        };
        assert!(!order.can_beat(0, &u));
        assert!(order.can_beat(0, &Id::Uint(150)));
        let order = SegmentOrder {
            desc: true,
            ranges: vec![uint(100, 200)],
        };
        assert!(!order.can_beat(0, &Id::Uint(300)));
        // Segments of different kinds, or one range of two kinds, are not planned at all.
        let segment = |range: Option<(Id, Id)>| bf_wal::Segment {
            id: "s".into(),
            wal_start: 0,
            wal_end: 0,
            row_count: 1,
            schema: Default::default(),
            files: Default::default(),
            live: bf_wal::SegmentFile {
                key: "live".into(),
                size: 0,
                metadata_len: 0,
                stats_index: None,
                text_header: None,
            },
            live_generation: 0,
            consecutive_ids_from: None,
            id_range: range,
        };
        let mixed = [segment(uint(1, 2)), segment(string("a", "b"))];
        assert!(SegmentOrder::plan(&mixed, false).is_none());
        let both = [segment(Some((Id::Uint(1), Id::String("a".into()))))];
        assert!(SegmentOrder::plan(&both, true).is_none());
        let same = [segment(uint(1, 2)), segment(None)];
        assert!(SegmentOrder::plan(&same, true).is_some());
    }
}
