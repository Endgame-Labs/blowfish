//! A cold strong `id Eq` or `id In` lookup starts its ID seek and row hydration against the
//! checkpoint while the WAL tail is confirmed. Whatever the tail does to the requested IDs, the
//! answer must be the one the exhaustive reference evaluator gives over checkpoint plus tail.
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
/// A namespace of 600 indexed rows (3 blocks of 256) in one checkpoint segment.
async fn checkpointed() -> Engine {
    let store = Storage::open(&StorageConfig {
        url: "memory://".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let e = Engine::with_config(store, config());
    let rows: Vec<_> = (0..600)
        .map(|id| json!({"id":id,"n":id%7,"text":format!("row {id}")}))
        .collect();
    write(
        &e,
        json!({"schema":{"text":{"type":"string"}},"upsert_rows":rows}),
    )
    .await;
    assert!(e.index_namespace("ids", true).await.unwrap());
    e
}
/// Ask a fresh engine (a cold open: no resident state) and compare with the reference answer.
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
fn lookups() -> Vec<Value> {
    let ids = [json!([7]), json!([7, 300, 599, 1000, 5000])];
    let mut out = vec![];
    for strong in [json!({"level":"strong"}), json!({"level":"eventual"})] {
        out.push(json!({"rank_by":["id","asc"],"filters":["id","Eq",300],"limit":{"total":20},"include_attributes":true,"consistency":strong}));
        for list in &ids {
            out.push(json!({"rank_by":["id","asc"],"filters":["id","In",list],"limit":{"total":20},"include_attributes":true,"consistency":strong}));
        }
    }
    out.push(json!({"rank_by":["id","desc"],"filters":["id","In",[1,2,3,4,5,6,7,8,9,10]],"limit":{"total":5},"include_attributes":["n"]}));
    out
}
async fn all_lookups(e: &Engine) -> Vec<Value> {
    let mut answers = vec![];
    for q in lookups() {
        answers.push(same_as_reference(e, q).await);
    }
    answers
}

#[tokio::test]
async fn no_tail_and_untouched_tail_return_the_checkpoint_rows() {
    let e = checkpointed().await;
    let answers = all_lookups(&e).await;
    assert_eq!(answers[0]["rows"][0]["text"], "row 300");
    // A tail of brand-new IDs leaves every requested checkpoint row alone.
    write(&e, json!({"upsert_rows":[{"id":9000,"n":1,"text":"new"}]})).await;
    assert_eq!(all_lookups(&e).await[0]["rows"][0]["text"], "row 300");
}
#[tokio::test]
async fn tail_overwrites_deletes_and_patches_shadow_the_fetched_rows() {
    let e = checkpointed().await;
    write(
        &e,
        json!({"upsert_rows":[{"id":300,"n":99,"text":"overwritten"},{"id":7,"n":1,"text":"seven"}],"deletes":[599]}),
    )
    .await;
    write(&e, json!({"patch_rows":[{"id":300,"n":5}]})).await;
    let answers = all_lookups(&e).await;
    let row = &answers[0]["rows"][0];
    assert_eq!(
        (row["text"].as_str(), row["n"].as_i64()),
        (Some("overwritten"), Some(5))
    );
    let list = answers[1]["rows"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["text"], "seven");
    let list = answers[2]["rows"].as_array().unwrap();
    assert!(list.iter().all(|r| r["id"] != 599), "deleted row came back");
    // A later tail entry restores a deleted ID, and a delete then removes an overwritten one.
    write(&e, json!({"upsert_rows":[{"id":599,"n":0,"text":"back"}]})).await;
    write(&e, json!({"deletes":[300]})).await;
    let answers = all_lookups(&e).await;
    assert!(answers[0]["rows"].as_array().is_none_or(Vec::is_empty));
    assert!(
        answers[2]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["text"] == "back")
    );
}
#[tokio::test]
async fn tail_touching_every_requested_id_drops_the_fetched_rows() {
    let e = checkpointed().await;
    write(
        &e,
        json!({"upsert_rows":[
            {"id":7,"n":0,"text":"a"},{"id":300,"n":0,"text":"b"},{"id":599,"n":0,"text":"c"}]}),
    )
    .await;
    let answers = all_lookups(&e).await;
    let texts: Vec<_> = answers[2]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(texts, ["a", "b", "c"]);
}
#[tokio::test]
async fn conditional_writes_and_delete_by_filter_in_the_tail() {
    let e = checkpointed().await;
    write(
        &e,
        json!({"upsert_rows":[{"id":300,"n":1,"text":"cond"}],"upsert_condition":["n","Eq",300 % 7]}),
    )
    .await;
    write(&e, json!({"delete_by_filter":["n","Eq",0]})).await;
    write(
        &e,
        json!({"patch_by_filter":{"filters":["id","Eq",1000],"patch":{"n":3}}}),
    )
    .await;
    // delete_by_filter removed every n=0 row: 7, 300 (if n=0), 599 (599 % 7 = 4, stays).
    all_lookups(&e).await;
}
#[tokio::test]
async fn tail_that_switches_schema_matches_the_reference() {
    let e = checkpointed().await;
    // A schema change in the tail (a new column): the speculative reads used the checkpoint's
    // schema and must not leak into the answer. (The metric cannot change after creation.)
    write(
        &e,
        json!({"schema":{"text":{"type":"string"},"extra":{"type":"string"}},
            "upsert_rows":[{"id":300,"n":1,"text":"switched","extra":"x"}]}),
    )
    .await;
    let answers = all_lookups(&e).await;
    assert_eq!(answers[0]["rows"][0]["extra"], "x");
    // Dropping a column the checkpoint rows carry.
    write(
        &e,
        json!({"schema":{"n":{"drop":true}},"upsert_rows":[{"id":8,"text":"drop"}]}),
    )
    .await;
    let answers = same_as_reference(
        &e,
        json!({"rank_by":["id","asc"],"filters":["id","In",[8,300]],"limit":{"total":5},"include_attributes":true}),
    )
    .await;
    assert!(answers["rows"][0].get("n").is_none() && answers["rows"][1].get("n").is_none());
}
