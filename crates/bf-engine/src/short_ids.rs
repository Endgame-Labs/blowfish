//! An ANN query whose filter names at most `top_k` IDs has an exact answer: those rows (the
//! live ones that pass the rest of the filter), ordered by exact distance. No cluster plan, probe,
//! or rerank is needed, so the query reads the ID seek's rows and their vectors and nothing else.
use crate::{NamespaceState, ann_dir, segment, vector_locator};
use bf_storage::Storage;
use bf_types::*;
use bf_vector::RoaringBitmap;
use std::collections::{BTreeMap, BTreeSet};

/// Queries this path answered (tests check the plan is used).
#[cfg(test)]
pub(crate) static ANSWERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The most IDs a filter can match, when an `id Eq` or `id In` conjunct bounds it: the distinct
/// listed IDs of the smallest such conjunct, looking through `And`. `None` for any other shape
/// (`Or`, `Not`, or no ID conjunct), or a list that does not parse, which the ordinary path rejects.
pub(crate) fn id_bound(filter: &Filter, schema: &Schema) -> Option<usize> {
    match filter {
        Filter::And(parts) => parts.iter().filter_map(|f| id_bound(f, schema)).min(),
        Filter::Compare {
            attribute,
            op,
            value,
            ..
        } if attribute == "id" => match op {
            FilterOp::Eq => Some(1),
            FilterOp::In => {
                let t = schema.get("id").and_then(|s| s.data_type.as_ref());
                let mut items = Vec::new();
                for item in value.as_array()? {
                    items.push(match t {
                        Some(t) => crate::write::normalize_value(item, t).ok()?,
                        None => item.clone(),
                    });
                }
                items.sort_by(crate::filter::compare);
                items.dedup_by(|a, b| crate::filter::compare(a, b).is_eq());
                Some(items.len())
            }
            _ => None,
        },
        _ => None,
    }
}

/// The exact top `k` of the filter's matches in the indexed segments, as `(scores, documents)`,
/// or `None` when some segment cannot read its vectors this way. Tail-shadowed rows are dropped by
/// ID (the tail's own version is scored by the caller's tail merge).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn search(
    store: &Storage,
    state: &NamespaceState,
    q: &QueryRequest,
    attribute: &str,
    vector: &[f32],
    k: usize,
    columns: &BTreeSet<String>,
) -> Result<Option<(BTreeMap<Id, f64>, BTreeMap<Id, Document>)>, ApiError> {
    let masks = ann_dir::live_masks(store, state, q.filters.as_ref()).await?;
    let parts = futures::future::try_join_all(state.segments.iter().zip(&masks).map(
        |(seg, mask)| async move {
            let Some(allowed) = mask.as_ref().filter(|m| !m.is_empty()) else {
                return Ok::<_, ApiError>(vec![]);
            };
            // A segment without the vector column holds no vector to rank.
            if seg
                .schema
                .get(attribute)
                .and_then(segment::dense_type)
                .is_none()
            {
                return Ok(vec![]);
            }
            let hits =
                vector_locator::exact(store, seg, allowed, attribute, vector, k, state.metric)
                    .await?;
            let rows: RoaringBitmap = hits.iter().map(|(row, _)| *row).collect();
            let mut docs = segment::projected_rows(store, seg, &rows, Some(columns)).await?;
            let mut found = Vec::with_capacity(hits.len());
            for (row, score) in hits {
                let mut doc = docs.remove(&row).ok_or_else(segment::corrupt)?;
                let id: Id =
                    serde_json::from_value(doc.get("id").ok_or_else(segment::corrupt)?.clone())
                        .map_err(segment::index_error)?;
                doc.retain(|name, _| name == "id" || state.schema.contains_key(name));
                found.push((score as f64, id, doc));
            }
            Ok(found)
        },
    ))
    .await?;
    let mut ranked: Vec<_> = parts
        .into_iter()
        .flatten()
        .filter(|(_, id, _)| !state.shadowed.contains(id))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut scores = BTreeMap::new();
    let mut docs = BTreeMap::new();
    for (score, id, doc) in ranked {
        if scores.len() == k {
            break;
        }
        if let std::collections::btree_map::Entry::Vacant(e) = scores.entry(id.clone()) {
            e.insert(score);
            docs.insert(id, doc);
        }
    }
    #[cfg(test)]
    ANSWERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Some((scores, docs)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;
    use serde_json::json;

    fn schema_free() -> Schema {
        Schema::default()
    }
    fn filter(v: serde_json::Value) -> Filter {
        Filter::parse(v).unwrap()
    }

    #[test]
    fn the_bound_counts_distinct_listed_ids_through_and() {
        let s = schema_free();
        assert_eq!(id_bound(&filter(json!(["id", "Eq", 4])), &s), Some(1));
        assert_eq!(
            id_bound(&filter(json!(["id", "In", [3, 1, 3, 2]])), &s),
            Some(3)
        );
        assert_eq!(id_bound(&filter(json!(["id", "In", []])), &s), Some(0));
        let and = json!([
            "And",
            [["g", "Eq", 1], ["id", "In", [1, 2, 3]], ["id", "Eq", 9]]
        ]);
        assert_eq!(id_bound(&filter(and), &s), Some(1));
        for other in [
            json!(["Or", [["id", "In", [1]], ["g", "Eq", 1]]]),
            json!(["Not", ["id", "In", [1]]]),
            json!(["id", "NotIn", [1]]),
            json!(["id", "Lt", 5]),
            json!(["g", "In", [1]]),
        ] {
            assert_eq!(id_bound(&filter(other.clone()), &s), None, "{other}");
        }
    }

    /// Through the whole engine, over an indexed segment, WAL changes, and a second indexing that
    /// moves overwritten IDs to a newer segment: every short list must take this path and return
    /// the reference evaluator's ordered IDs and distances.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn short_id_lists_are_exact_over_segments_and_the_tail() {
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
            let vector: Vec<f32> = (0..16)
                .map(|d| ((id * 31 + d * 7 + step * 13) % 97) as f32 / 97.0 - 0.4)
                .collect();
            json!({"id":id,"group":(id + step) % 5,"vector":vector})
        };
        engine
            .write(
                "short",
                serde_json::from_value(json!({"distance_metric":"cosine_distance","schema":{"vector":{"type":"[16]f32"}},
                    "upsert_rows":(0..2300).map(|id| row(id, 0)).collect::<Vec<_>>()}))
                .unwrap(),
            )
            .await
            .unwrap();
        engine.index_namespace("short", true).await.unwrap();
        let before = ANSWERS.load(std::sync::atomic::Ordering::Relaxed);
        for step in 0..3u64 {
            if step >= 1 {
                // Overwrite 10 and 11, delete 12 and 2299, and add 5000 (step 1 stays in the
                // tail; step 2 indexes them, moving 20 and 21 to a newer segment).
                let rows = if step == 1 {
                    vec![row(10, 7), row(11, 8), row(5000, 1)]
                } else {
                    vec![row(20, 3), row(21, 4), row(5001, 2)]
                };
                engine
                    .write(
                        "short",
                        serde_json::from_value(json!({"upsert_rows":rows,
                            "deletes":if step == 1 { json!([12, 2299]) } else { json!([13]) }}))
                        .unwrap(),
                    )
                    .await
                    .unwrap();
            }
            if step == 2 {
                engine.index_namespace("short", true).await.unwrap();
                // A tail-only overwrite of an ID that now lives in the newer segment.
                engine
                    .write(
                        "short",
                        serde_json::from_value(json!({"upsert_rows":[row(20, 9)]})).unwrap(),
                    )
                    .await
                    .unwrap();
            }
            let (state, _) = engine
                .snapshot("short", &Consistency::Strong)
                .await
                .unwrap();
            let full = snapshot::materialize(&store, &state).await.unwrap();
            let context = read_cache::ReadContext::new(engine.0.read_cache.clone());
            read_cache::scope(context, async {
                let lists = [
                    json!([5]),
                    json!([5, 5, 5]),
                    json!([9, 10, 11, 12, 13]),
                    json!([2298, 2299, 2300, 5000, 5001, 123456]),
                    json!([20, 21, 22, 10]),
                    json!([100000, 100001]),
                    json!((0..30).map(|i| i * 70).collect::<Vec<_>>()),
                    json!([]),
                ];
                for list in lists {
                    for filters in [
                        json!(["id", "In", list]),
                        json!(["And", [["id", "In", list], ["group", "In", [0, 1]]]]),
                        json!(["And", [["id", "In", list], ["id", "Lt", 1000]]]),
                    ] {
                        for total in [40, 3] {
                            let request: QueryRequest = serde_json::from_value(json!({
                                "rank_by":["vector","ANN",[0.3,0.1,0.2,0.0,0.4,0.1,0.2,0.3,0.1,0.0,0.2,0.2,0.1,0.3,0.0,0.1]],
                                "limit":{"total":total},"include_attributes":["group"],"filters":filters}))
                            .unwrap();
                            let expected = query::execute(&full, &request).unwrap().result.rows;
                            let got = indexed::execute(&store, &state, &request, &config, false)
                                .await
                                .unwrap()
                                .result
                                .rows;
                            assert_eq!(got, expected, "step {step} {request:?}");
                        }
                    }
                }
                // `Eq` takes the same path.
                let request: QueryRequest = serde_json::from_value(json!({
                    "rank_by":["vector","ANN",[0.3,0.1,0.2,0.0,0.4,0.1,0.2,0.3,0.1,0.0,0.2,0.2,0.1,0.3,0.0,0.1]],
                    "limit":{"total":10},"filters":["id","Eq",21]}))
                .unwrap();
                let expected = query::execute(&full, &request).unwrap().result.rows;
                let got = indexed::execute(&store, &state, &request, &config, false)
                    .await
                    .unwrap()
                    .result
                    .rows;
                assert_eq!(got, expected);
            })
            .await;
        }
        assert!(ANSWERS.load(std::sync::atomic::Ordering::Relaxed) > before + 50);
    }
}
