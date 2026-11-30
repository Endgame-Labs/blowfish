//! A segment whose IDs are a consecutive run answers `id` lookups by arithmetic. Whatever happens
//! around it (overwrites that move a row to a later segment, deletes, a tail, a neighbor with a
//! gap, string IDs), every answer must equal the exhaustive reference evaluator's.
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use bf_types::{QueryRequest, WriteRequest};
use serde_json::{Value, json};

fn config() -> EngineConfig {
    EngineConfig {
        indexing: false,
        recall_sample_rate: 0.0,
        ..Default::default()
    }
}
async fn write(e: &Engine, body: Value) {
    e.write("ids", serde_json::from_value::<WriteRequest>(body).unwrap())
        .await
        .unwrap();
}
async fn engine() -> Engine {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    Engine::with_config(store, config())
}
fn rows(ids: impl Iterator<Item = u64>, tag: &str) -> Vec<Value> {
    ids.map(|id| json!({"id":id,"n":id%7,"text":format!("{tag} {id}")}))
        .collect()
}
/// A fresh (cold) engine's answer, compared with the reference, and returned.
async fn same_as_reference(e: &Engine, request: Value) -> Value {
    let cold = Engine::with_config(e.storage().clone(), config());
    let q: QueryRequest = serde_json::from_value(request.clone()).unwrap();
    let actual = cold.query("ids", q.clone()).await.unwrap();
    let expected = cold.query_exhaustive("ids", q).await.unwrap();
    let actual = serde_json::to_value(actual.result).unwrap();
    assert_eq!(
        actual,
        serde_json::to_value(expected.result).unwrap(),
        "{request}"
    );
    actual
}
/// Every lookup shape over `ids` (some present, some absent, some at the edges of runs).
async fn check_lookups(e: &Engine, eq_ids: &[Value], lists: &[Value]) -> Vec<Value> {
    let mut answers = vec![];
    for level in ["strong", "eventual"] {
        for include in [json!(true), json!(false), json!(["id"]), json!(["n"])] {
            for id in eq_ids {
                for order in ["asc", "desc"] {
                    answers.push(same_as_reference(e, json!({"rank_by":["id",order],"filters":["id","Eq",id],"limit":{"total":20},"include_attributes":include,"consistency":{"level":level}})).await);
                }
            }
            for list in lists {
                answers.push(same_as_reference(e, json!({"rank_by":["id","asc"],"filters":["id","In",list],"limit":{"total":50},"include_attributes":include,"consistency":{"level":level}})).await);
            }
        }
    }
    for op in ["NotEq", "Lt", "Lte", "Gt", "Gte"] {
        for id in eq_ids {
            answers.push(same_as_reference(e, json!({"rank_by":["id","asc"],"filters":["id",op,id],"limit":{"total":1000},"include_attributes":["n"]})).await);
        }
    }
    answers
}
fn eq_ids() -> Vec<Value> {
    // Both ends of the run (100 and 699), just outside it (99, 700), the middle, an overwritten
    // ID (300), a deleted one (150), a tail-touched one (400), another segment's, and a gap.
    [
        100, 699, 99, 700, 399, 300, 150, 400, 120, 1000, 1050, 1099, 1100, 0,
    ]
    .into_iter()
    .map(|n| json!(n))
    .collect()
}
fn lists() -> Vec<Value> {
    vec![
        json!([100, 699, 99, 700]),
        json!([300, 150, 400, 120, 5, 1050]),
        json!([101, 1000, 1049, 1051, 1099, 20000]),
        json!((100..160).collect::<Vec<u64>>()),
    ]
}

#[tokio::test]
async fn runs_overwrites_deletes_a_gap_neighbor_and_a_tail_match_the_reference() {
    let e = engine().await;
    // Segment one: the run 100..700. Segment two: 1000..1100 without 1050 (not a run).
    write(
        &e,
        json!({"schema":{"text":{"type":"string"}},"upsert_rows":rows(100..700, "run")}),
    )
    .await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    let mut gap = rows(1000..1100, "gap");
    gap.retain(|r| r["id"] != 1050);
    write(&e, json!({"upsert_rows":gap})).await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    let plain = check_lookups(&e, &eq_ids(), &lists()).await;
    assert_eq!(plain[0]["rows"][0]["text"], "run 100");
    // An overwrite moves 300 to a later segment, a delete removes 150; both checkpointed.
    write(
        &e,
        json!({"upsert_rows":[{"id":300,"n":99,"text":"moved"}],"deletes":[150]}),
    )
    .await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    check_lookups(&e, &eq_ids(), &lists()).await;
    // A tail on top: overwrite 400, delete 120, and add IDs just past both runs.
    write(
        &e,
        json!({"upsert_rows":[{"id":400,"n":5,"text":"tail"},{"id":700,"n":1,"text":"after"},{"id":99,"n":1,"text":"before"}],"deletes":[120]}),
    )
    .await;
    let answers = check_lookups(&e, &eq_ids(), &lists()).await;
    let text_of = |i: usize| answers[i]["rows"][0]["text"].clone();
    // The first level's `true` include is shapes 0.. in order of `eq_ids` (asc, desc each).
    let at = |id: u64| eq_ids().iter().position(|v| *v == json!(id)).unwrap() * 2;
    assert_eq!(text_of(at(300)), "moved");
    assert_eq!(text_of(at(400)), "tail");
    assert_eq!(text_of(at(700)), "after");
    assert_eq!(text_of(at(99)), "before");
    assert!(
        answers[at(150)]["rows"]
            .as_array()
            .is_none_or(Vec::is_empty)
    );
    assert!(
        answers[at(120)]["rows"]
            .as_array()
            .is_none_or(Vec::is_empty)
    );
    assert_eq!(text_of(at(699)), "run 699");
}

#[tokio::test]
async fn a_run_survives_compaction_and_a_run_broken_by_a_delete_still_answers() {
    let e = engine().await;
    for (from, to) in [(0u64, 200u64), (200, 400), (400, 600)] {
        let schema = if from == 0 {
            json!({"text":{"type":"string"}})
        } else {
            json!({})
        };
        write(
            &e,
            json!({"schema":schema,"upsert_rows":rows(from..to, "r")}),
        )
        .await;
        assert!(e.index_namespace("ids", true).await.unwrap());
    }
    // Deletes inside the run leave it a run (the live mask covers them).
    write(&e, json!({"deletes":[0, 199, 200, 399, 400, 599, 77]})).await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    let ids: Vec<Value> = [0, 1, 77, 199, 200, 201, 399, 400, 599, 600]
        .into_iter()
        .map(|n| json!(n))
        .collect();
    let lists = vec![
        json!([0, 77, 199, 200, 399, 400, 599, 600]),
        json!([1, 2, 3]),
    ];
    let answers = check_lookups(&e, &ids, &lists).await;
    assert_eq!(answers[2]["rows"][0]["text"], "r 1");
    assert!(answers[0]["rows"].as_array().is_none_or(Vec::is_empty));
}

#[tokio::test]
async fn string_ids_never_qualify_and_still_answer() {
    let e = engine().await;
    let docs: Vec<Value> = (0..300)
        .map(|i| json!({"id":format!("{i:04}"),"n":i%7,"text":format!("s {i}")}))
        .collect();
    write(
        &e,
        json!({"schema":{"text":{"type":"string"}},"upsert_rows":docs}),
    )
    .await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    for id in ["0000", "0299", "0300", "x", "0150"] {
        let a = same_as_reference(&e, json!({"rank_by":["id","asc"],"filters":["id","Eq",id],"limit":{"total":5},"include_attributes":true})).await;
        assert_eq!(
            a["rows"].as_array().map_or(0, Vec::len),
            usize::from(id < "0300" && id != "x")
        );
    }
    same_as_reference(&e, json!({"rank_by":["id","asc"],"filters":["id","In",["0001","0002","zzz"]],"limit":{"total":5},"include_attributes":true})).await;
}
