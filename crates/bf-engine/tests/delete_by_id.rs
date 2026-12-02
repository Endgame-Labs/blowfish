//! Unconditional `deletes: [ids]` resolve from liveness alone (no document is read). Every round
//! runs the same operations against two engines: one with plain `deletes`, and one whose deletes
//! carry an always-true `delete_condition`, which still loads each row (the old path). Responses,
//! contents, BM25 scores (bit for bit), and filter results must match, before and after indexing.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::{Value, json};

async fn engine() -> Engine {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    Engine::with_config(
        store,
        EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            ..Default::default()
        },
    )
}

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

fn row(id: u64, salt: u64) -> Value {
    json!({"id":id,"n":(id + salt) as i64 % 50,"bucket":(id + salt) % 7,
        "text":format!("term{} term{} common word{}",(id + salt) % 11,(id * 3 + salt) % 17,id % 5)})
}

async fn write(e: &Engine, mut body: Value, old_path: bool) -> Value {
    body["return_affected_ids"] = json!(true);
    if old_path && body.get("deletes").is_some() {
        body["delete_condition"] = json!(["n", "Gte", 0]);
    }
    let r = e
        .write("t", serde_json::from_value(body).unwrap())
        .await
        .unwrap();
    let mut v = serde_json::to_value(r).unwrap();
    for k in ["performance", "billing"] {
        v.as_object_mut().unwrap().remove(k);
    }
    // The old path also bills a query (it has a condition); the rows are what must match.
    v
}

async fn query(e: &Engine, q: Value) -> Value {
    let r = e
        .query("t", serde_json::from_value(q).unwrap())
        .await
        .unwrap();
    serde_json::to_value(r.result.rows).unwrap()
}

async fn same(a: &Engine, b: &Engine, label: &str) {
    for q in [
        json!({"rank_by":["id","asc"],"top_k":10000,"include_attributes":true}),
        json!({"rank_by":["text","BM25","term3 common"],"top_k":10000}),
        json!({"rank_by":["text","BM25","term5 term9 word2"],"top_k":50,"include_attributes":["n"]}),
        json!({"rank_by":["id","asc"],"top_k":10000,"filters":["bucket","Eq",3]}),
        json!({"rank_by":["id","asc"],"top_k":10000,"filters":["n","Lt",20]}),
        json!({"rank_by":["id","asc"],"top_k":10000,"filters":["Not",["bucket","In",[1,2]]]}),
    ] {
        let (x, y) = (query(a, q.clone()).await, query(b, q.clone()).await);
        assert_eq!(x, y, "{label}: {q}");
    }
}

fn sorted_ids(v: &Value, key: &str) -> Vec<u64> {
    let mut ids: Vec<u64> = v[key]
        .as_array()
        .map(|a| a.iter().map(|x| x.as_u64().unwrap()).collect())
        .unwrap_or_default();
    ids.sort();
    ids
}

fn assert_same_response(x: &Value, y: &Value, label: &str) {
    for key in ["rows_affected", "rows_deleted", "rows_upserted"] {
        assert_eq!(x[key], y[key], "{label}: {key}");
    }
    assert_eq!(
        sorted_ids(x, "deleted_ids"),
        sorted_ids(y, "deleted_ids"),
        "{label}"
    );
    assert_eq!(
        sorted_ids(x, "upserted_ids"),
        sorted_ids(y, "upserted_ids"),
        "{label}"
    );
}

#[tokio::test]
async fn plain_deletes_match_conditional_deletes() {
    let (a, b) = (engine().await, engine().await);
    let mut rng = Rng(7);
    // Indexed segments (two, one with earlier deletes), then a WAL tail over the same IDs.
    for (i, first) in [0u64, 200, 400].into_iter().enumerate() {
        let rows: Vec<_> = (first..first + 200).map(|id| row(id, 0)).collect();
        let mut body = json!({"upsert_rows":rows});
        if i == 0 {
            body["schema"] = json!({"text":{"type":"string","full_text_search":true},
                "n":{"type":"int","filterable":true},"bucket":{"type":"int","filterable":true}});
        }
        for e in [&a, &b] {
            write(e, body.clone(), false).await;
            e.index_namespace("t", true).await.unwrap();
        }
    }
    for (e, old) in [(&a, false), (&b, true)] {
        // A delete that lands in a segment's live mask before the rounds start.
        write(e, json!({"deletes":[5,6,7,205,405]}), old).await;
        e.index_namespace("t", true).await.unwrap();
    }
    for round in 0..40u64 {
        // Disjoint ID blocks so concurrent groups never depend on arrival order.
        let mut requests = vec![];
        for block in 0..4u64 {
            let base = block * 200;
            let ids = |rng: &mut Rng, n: u64| -> Vec<u64> {
                let mut v: Vec<u64> = (0..n).map(|_| base + rng.next(200)).collect();
                v.sort();
                v.dedup();
                v
            };
            let n = 1 + rng.next(30);
            let deletes = ids(&mut rng, n);
            let n = rng.next(20);
            let upserts: Vec<_> = ids(&mut rng, n)
                .into_iter()
                .filter(|id| !deletes.contains(id))
                .map(|id| row(id, round))
                .collect();
            let mut body = json!({"deletes":deletes});
            if !upserts.is_empty() {
                body["upsert_rows"] = json!(upserts);
            }
            // Ids that never existed are deleted too (rows_affected must not count them).
            body["deletes"]
                .as_array_mut()
                .unwrap()
                .push(json!(10_000 + round * 10 + block));
            requests.push(body);
        }
        let run = |e: &Engine, old: bool, requests: Vec<Value>| {
            let e = e.clone();
            async move {
                futures::future::join_all(requests.into_iter().map(|r| {
                    let e = e.clone();
                    async move { write(&e, r, old).await }
                }))
                .await
            }
        };
        let (x, y) = (
            run(&a, false, requests.clone()).await,
            run(&b, true, requests).await,
        );
        for (i, (x, y)) in x.iter().zip(&y).enumerate() {
            assert_same_response(x, y, &format!("round {round} request {i}"));
        }
        // A delete straight after an upsert of the same IDs (sequential: in-flight or committed).
        let ids: Vec<u64> = (0..8)
            .map(|_| rng.next(800))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let upserts: Vec<_> = ids.iter().map(|id| row(*id, round + 100)).collect();
        let (x, y) = (
            write(&a, json!({"upsert_rows":upserts.clone()}), false).await,
            write(&b, json!({"upsert_rows":upserts}), true).await,
        );
        assert_same_response(&x, &y, "upsert");
        let (x, y) = (
            write(&a, json!({"deletes":ids}), false).await,
            write(&b, json!({"deletes":ids}), true).await,
        );
        assert_same_response(&x, &y, &format!("delete after upsert, round {round}"));
        // Delete twice: the second finds nothing.
        let (x, y) = (
            write(&a, json!({"deletes":ids}), false).await,
            write(&b, json!({"deletes":ids}), true).await,
        );
        assert_same_response(&x, &y, "second delete");
        assert_eq!(x["rows_affected"], json!(0));
        // An upsert after a delete re-creates the row.
        let (x, y) = (
            write(&a, json!({"upsert_rows":[row(ids[0], 3)]}), false).await,
            write(&b, json!({"upsert_rows":[row(ids[0], 3)]}), true).await,
        );
        assert_same_response(&x, &y, "reupsert");
        same(&a, &b, &format!("round {round}")).await;
        if round % 10 == 9 {
            for e in [&a, &b] {
                e.index_namespace("t", true).await.unwrap();
            }
            same(&a, &b, &format!("indexed after round {round}")).await;
        }
    }
}

/// Two requests in one group (a pipeline), where the second deletes what the first upserted, and
/// a patch, a conditional upsert, and a plain delete name the same row in turn.
#[tokio::test]
async fn deletes_see_in_flight_writes() {
    let e = engine().await;
    let rows: Vec<_> = (0..20).map(|id| row(id, 0)).collect();
    write(
        &e,
        json!({"upsert_rows":rows,"schema":{"n":{"type":"int","filterable":true}}}),
        false,
    )
    .await;
    e.index_namespace("t", true).await.unwrap();
    // Tail rows that shadow segment rows 0..4, and a fresh row 30.
    write(
        &e,
        json!({"upsert_rows":[row(0, 9), row(1, 9), row(30, 0)]}),
        false,
    )
    .await;
    let r = write(&e, json!({"deletes":[0, 1, 2, 30, 31, 99]}), false).await;
    assert_eq!(r["rows_affected"], json!(4));
    assert_eq!(sorted_ids(&r, "deleted_ids"), vec![0, 1, 2, 30]);
    let r = write(&e, json!({"deletes":[0, 1, 2, 30]}), false).await;
    assert_eq!(r["rows_affected"], json!(0));
    // Patch then delete, delete then patch (the patch finds no row), condition then delete.
    let r = write(
        &e,
        json!({"patch_rows":[{"id":3,"n":1}],"deletes":[4]}),
        false,
    )
    .await;
    assert_eq!(r["rows_affected"], json!(2));
    let r = write(
        &e,
        json!({"deletes":[3],"delete_condition":["n","Eq",99]}),
        false,
    )
    .await;
    assert_eq!(r["rows_affected"], json!(0));
    let r = write(&e, json!({"deletes":[3]}), false).await;
    assert_eq!(r["rows_affected"], json!(1));
    let r = write(&e, json!({"patch_rows":[{"id":3,"n":2}]}), false).await;
    assert_eq!(r["rows_affected"], json!(0));
    // A request with a filter and plain deletes: the deletes still load whole rows for the filter.
    let r = write(
        &e,
        json!({"delete_by_filter":["n","Eq",0],"deletes":[5, 6]}),
        false,
    )
    .await;
    let left = query(
        &e,
        json!({"rank_by":["id","asc"],"top_k":100,"filters":["n","Eq",0]}),
    )
    .await;
    assert_eq!(left, json!([]), "{r}");
}

/// A consecutive ID run that ends at `u64::MAX`: its last ID is deletable (its exclusive end
/// would overflow).
#[tokio::test]
async fn deletes_reach_the_largest_id() {
    let e = engine().await;
    let rows: Vec<_> = (u64::MAX - 2..=u64::MAX)
        .map(|id| json!({"id":id,"n":1}))
        .collect();
    write(&e, json!({"upsert_rows":rows}), false).await;
    e.index_namespace("t", true).await.unwrap();
    let r = write(&e, json!({"deletes":[u64::MAX]}), false).await;
    assert_eq!(r["rows_affected"], json!(1), "{r}");
    let left = query(&e, json!({"rank_by":["id","asc"],"top_k":10})).await;
    assert_eq!(left.as_array().unwrap().len(), 2, "{left}");
}

/// Concurrent requests that name the same IDs land in one write group, so plain deletes meet
/// in-flight upserts and patches of those IDs. Whatever order the group applies them in, each
/// ID's end state must agree with the responses.
#[tokio::test]
async fn concurrent_deletes_agree_with_in_flight_writes() {
    for round in 0..20u64 {
        let e = engine().await;
        let rows: Vec<_> = (0..40).map(|id| row(id, 0)).collect();
        write(&e, json!({"upsert_rows":rows}), false).await;
        if round % 2 == 0 {
            e.index_namespace("t", true).await.unwrap();
        }
        let (del, up, patch, del50) = tokio::join!(
            write(&e, json!({"deletes":[1, 2, 3]}), false),
            write(&e, json!({"upsert_rows":[row(2, 5), row(50, 0)]}), false),
            write(&e, json!({"patch_rows":[{"id":3,"n":7}]}), false),
            write(&e, json!({"deletes":[50]}), false),
        );
        let ids = |q: Value| async {
            let rows = query(&e, q).await;
            rows.as_array()
                .unwrap()
                .iter()
                .map(|r| (r["id"].as_u64().unwrap(), r["n"].clone()))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let live =
            ids(json!({"rank_by":["id","asc"],"top_k":100,"include_attributes":["n"]})).await;
        let label = format!("round {round}: {del} {up} {patch} {del50}");
        assert!(!live.contains_key(&1), "{label}");
        assert!(sorted_ids(&del, "deleted_ids").contains(&1), "{label}");
        // 2 was live before either write, so the delete always finds it; it survives only as
        // the upsert's new version (the upsert came second).
        assert!(sorted_ids(&del, "deleted_ids").contains(&2), "{label}");
        if let Some(n) = live.get(&2) {
            assert_eq!(*n, row(2, 5)["n"], "{label}");
        }
        // 3: patch then delete, or delete then a patch that finds nothing: gone either way.
        assert!(!live.contains_key(&3), "{label}");
        // 50 exists only through the upsert: it survives exactly when the delete found nothing.
        let found = del50["rows_affected"] == json!(1);
        assert_eq!(live.contains_key(&50), !found, "{label}");
        assert_eq!(
            live.len(),
            40 - 3 + usize::from(live.contains_key(&2)) + usize::from(live.contains_key(&50)),
            "{label}"
        );
    }
}
