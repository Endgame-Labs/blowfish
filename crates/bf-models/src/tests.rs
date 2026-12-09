use super::*;
use axum::{Json, Router, extract::State, http::StatusCode, routing::post};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Default)]
struct Fake {
    calls: Arc<AtomicUsize>,
    inputs: Arc<Mutex<Vec<Vec<String>>>>,
    fail_first: usize,
    status: u16,
}

async fn embeddings(State(f): State<Fake>, Json(b): Json<Value>) -> (StatusCode, Json<Value>) {
    let n = f.calls.fetch_add(1, Ordering::SeqCst);
    if f.status != 0 && n < f.fail_first {
        return (
            StatusCode::from_u16(f.status).unwrap(),
            Json(json!({"error":"secret detail"})),
        );
    }
    let inputs: Vec<String> = b["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect();
    f.inputs.lock().unwrap().push(inputs.clone());
    // Native 4 dimensions; the vector depends on the text length so truncation is visible.
    let data: Vec<_> = inputs
        .iter()
        .enumerate()
        .rev()
        .map(|(i, t)| json!({"index": i, "embedding": [t.len() as f64, 1.0, 2.0, 2.0]}))
        .collect();
    (
        StatusCode::OK,
        Json(json!({"data": data, "usage": {"prompt_tokens": inputs.len() * 3}})),
    )
}
async fn rerank(Json(b): Json<Value>) -> Json<Value> {
    let q = b["query"].as_str().unwrap();
    let results: Vec<_> = b["documents"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, d)| json!({"index": i, "relevance_score": if d.as_str().unwrap().contains(q) {0.9} else {0.1}}))
        .collect();
    Json(json!({"results": results}))
}

async fn systemone(State(f): State<Fake>, Json(b): Json<Value>) -> Json<Value> {
    f.calls.fetch_add(1, Ordering::SeqCst);
    let q = b["state"]["query"].as_str().unwrap();
    let docs = b["state"]["documents"].as_object().unwrap();
    let mut keys: Vec<_> = b["questions"].as_object().unwrap().keys().collect();
    assert_eq!(keys.len(), docs.len());
    keys.reverse();
    let answers: serde_json::Map<String, Value> = keys
        .into_iter()
        .map(|k| {
            let hit = docs[k].as_str().unwrap().contains(q);
            (
                k.clone(),
                json!({"type":"noul","noul": if hit {0.9} else {0.1}}),
            )
        })
        .collect();
    let chars: usize = docs
        .values()
        .map(|d| d.as_str().unwrap().len())
        .sum::<usize>()
        + b["state"]["query"].as_str().unwrap().len()
        + b["questions"]
            .as_object()
            .unwrap()
            .values()
            .map(|q| q["instructions"].as_str().unwrap().len())
            .sum::<usize>();
    f.inputs
        .lock()
        .unwrap()
        .push(vec![docs.len().to_string(), chars.to_string()]);
    Json(
        json!({"model":"jev-latest","answers":answers,"usage":{"input_tokens":docs.len()*10,"output_tokens":1}}),
    )
}

async fn serve(f: Fake) -> String {
    let app = Router::new()
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/v1/systemone", post(systemone))
        .with_state(f);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    format!("http://{addr}")
}
fn models(url: &str, extra: Value) -> Arc<Models> {
    let mut e = json!({"provider":"openai_embeddings","base_url":url,"dims":4,"allowed_dims":[2],
        "retries":2,"batch_size":2,"query_prefix":"Q:","document_prefix":"D:","max_input_tokens":2});
    e.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let config: ModelsConfig = serde_json::from_value(json!({
        "emb": e,
        "jev": {"provider":"jev","base_url":url,"model":"jev-latest","max_input_tokens":1300},
        "jev3": {"provider":"jev","base_url":url,"batch_size":3},
        "rr": {"provider":"rerank","base_url":url,"query_prefix":"","batch_size":2},
    }))
    .unwrap();
    Models::new(config).unwrap()
}

#[tokio::test]
async fn embeds_in_batches_with_prefixes_truncation_and_order() {
    let f = Fake::default();
    let m = models(&serve(f.clone()).await, json!({}));
    let texts: Vec<String> = vec!["a".into(), "bb".into(), "x".repeat(100)];
    let out = m
        .embed("emb", &texts, InputKind::Document, None)
        .await
        .unwrap();
    assert_eq!(out.vectors.len(), 3);
    assert_eq!(out.tokens, 2 * 3 + 3);
    // The provider answers in reverse order; indexes restore it. Length reveals prefix and truncation.
    assert_eq!(out.vectors[0][0], 3.0); // "D:a"
    assert_eq!(out.vectors[1][0], 4.0);
    assert_eq!(out.vectors[2][0], 2.0 + 6.0); // "D:" plus 2 tokens * 3 characters
    assert_eq!(f.calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn matryoshka_truncates_and_renormalizes() {
    let m = models(&serve(Fake::default()).await, json!({}));
    let out = m
        .embed("emb", &["a".into()], InputKind::Document, Some(2))
        .await
        .unwrap();
    let v = &out.vectors[0];
    assert_eq!(v.len(), 2);
    assert!((v.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-5);
    let err = m
        .embed("emb", &["a".into()], InputKind::Document, Some(3))
        .await
        .unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("2, 4"), "{}", err.message);
}

#[tokio::test]
async fn query_embeddings_are_cached_and_documents_are_not() {
    let f = Fake::default();
    let m = models(&serve(f.clone()).await, json!({}));
    let q = ["hello".to_string()];
    let first = m.embed("emb", &q, InputKind::Query, None).await.unwrap();
    let second = m.embed("emb", &q, InputKind::Query, None).await.unwrap();
    assert_eq!(first.vectors, second.vectors);
    assert_eq!((first.tokens, second.tokens), (3, 0));
    m.embed("emb", &q, InputKind::Document, None).await.unwrap();
    m.embed("emb", &q, InputKind::Document, None).await.unwrap();
    assert_eq!(f.calls.load(Ordering::SeqCst), 3);
    assert_eq!(f.inputs.lock().unwrap()[0], vec!["Q:hello"]);
}

#[tokio::test]
async fn retries_then_maps_errors() {
    let f = Fake {
        fail_first: 2,
        status: 429,
        ..Default::default()
    };
    let m = models(&serve(f.clone()).await, json!({}));
    m.embed("emb", &["a".into()], InputKind::Document, None)
        .await
        .unwrap();
    assert_eq!(f.calls.load(Ordering::SeqCst), 3);

    let f = Fake {
        fail_first: 99,
        status: 429,
        ..Default::default()
    };
    let m = models(&serve(f.clone()).await, json!({}));
    let e = m
        .embed("emb", &["a".into()], InputKind::Document, None)
        .await
        .unwrap_err();
    assert_eq!(e.status, 429);
    assert_eq!(f.calls.load(Ordering::SeqCst), 3);

    let f = Fake {
        fail_first: 99,
        status: 500,
        ..Default::default()
    };
    let m = models(&serve(f).await, json!({}));
    let e = m
        .embed("emb", &["a".into()], InputKind::Document, None)
        .await
        .unwrap_err();
    assert_eq!(e.status, 502);
    assert!(!e.message.contains("secret"));

    let f = Fake {
        fail_first: 99,
        status: 400,
        ..Default::default()
    };
    let m = models(&serve(f.clone()).await, json!({}));
    let e = m
        .embed("emb", &["a".into()], InputKind::Document, None)
        .await
        .unwrap_err();
    assert_eq!(e.status, 502);
    assert_eq!(
        f.calls.load(Ordering::SeqCst),
        1,
        "client errors are not retried"
    );

    let m = models("http://127.0.0.1:1", json!({"retries":0}));
    let e = m
        .embed("emb", &["a".into()], InputKind::Document, None)
        .await
        .unwrap_err();
    assert_eq!(e.status, 503);
}

#[tokio::test]
async fn unknown_and_mismatched_models_are_400() {
    let m = models("http://127.0.0.1:1", json!({}));
    assert_eq!(
        m.embed("nope", &[], InputKind::Query, None)
            .await
            .unwrap_err()
            .status,
        400
    );
    assert_eq!(
        m.embed("rr", &[], InputKind::Query, None)
            .await
            .unwrap_err()
            .status,
        400
    );
    assert_eq!(
        m.rerank("emb", "q", &["d".into()])
            .await
            .unwrap_err()
            .status,
        400
    );
}

#[tokio::test]
async fn reranks_across_batches() {
    let m = models(&serve(Fake::default()).await, json!({}));
    let docs: Vec<String> = ["no", "has fox", "none", "fox", "x"]
        .map(String::from)
        .to_vec();
    let r = m.rerank("rr", "fox", &docs).await.unwrap();
    assert_eq!(r.scores, vec![0.1, 0.9, 0.1, 0.9, 0.1]);
}

#[test]
fn configuration_validation_and_env_merge() {
    let bad: Result<ModelsConfig, _> = serde_json::from_value(
        json!({"m":{"provider":"openai_embeddings","base_url":"x","bogus":1}}),
    );
    assert!(bad.is_err());
    let no_dims: ModelsConfig =
        serde_json::from_value(json!({"m":{"provider":"openai_embeddings","base_url":"http://x"}}))
            .unwrap();
    assert!(Models::new(no_dims).unwrap_err().contains("dims"));
    let mut base = ModelsConfig::new();
    apply_env(
        &mut base,
        r#"{"m":{"provider":"rerank","base_url":"http://x"}}"#,
    )
    .unwrap();
    assert!(base.contains_key("m"));
    assert!(apply_env(&mut base, "[").is_err());
    let missing: ModelsConfig = serde_json::from_value(json!({"m":{"provider":"rerank","base_url":"http://x","api_key_env":"BF_MODELS_TEST_UNSET_KEY"}})).unwrap();
    assert!(Models::new(missing).unwrap_err().contains("not set"));
}

#[tokio::test]
async fn jev_scores_candidates_with_packed_batches() {
    let f = Fake::default();
    let m = models(&serve(f.clone()).await, json!({}));
    let docs: Vec<String> = ["no", "has fox", "none", "fox", "x"]
        .map(String::from)
        .to_vec();
    let r = m.rerank("jev3", "fox", &docs).await.unwrap();
    // Jev answers 0.1 or 0.9; each is averaged with the first-stage position score 1, 0.75, 0.5, 0.25, 0.
    let want = [0.1f32, 0.9, 0.1, 0.9, 0.1];
    for (i, (got, jev)) in r.scores.iter().zip(want).enumerate() {
        let blend = 0.5 * jev + 0.5 * (1.0 - i as f32 / 4.0);
        assert!((got - blend).abs() < 1e-6, "{i}: {got} vs {blend}");
    }
    // batch_size 3 caps candidates per request: 3 plus 2, ten tokens each from the usage field.
    assert_eq!(f.calls.load(Ordering::SeqCst), 2);
    assert_eq!(r.tokens, 50);
}

#[tokio::test]
async fn rerank_provider_scores_do_not_depend_on_candidate_order() {
    let m = models(&serve(Fake::default()).await, json!({}));
    let docs: Vec<String> = ["a fox", "dog", "fox fox", "cat", "the fox"]
        .map(String::from)
        .to_vec();
    let rev: Vec<String> = docs.iter().rev().cloned().collect();
    let a = m.rerank("rr", "fox", &docs).await.unwrap();
    let b = m.rerank("rr", "fox", &rev).await.unwrap();
    for (i, s) in a.scores.iter().enumerate() {
        assert!((s - b.scores[docs.len() - 1 - i]).abs() < 1e-6, "{i}");
    }
}

#[tokio::test]
async fn jev_blend_reorders_by_first_stage_position() {
    let m = models(&serve(Fake::default()).await, json!({}));
    let docs: Vec<String> = ["no", "fox", "none"].map(String::from).to_vec();
    let r = m.rerank("jev", "fox", &docs).await.unwrap();
    // Jev: 0.1, 0.9, 0.1; position: 1, 0.5, 0. Blend: 0.55, 0.70, 0.05.
    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by(|a, b| r.scores[*b].total_cmp(&r.scores[*a]));
    assert_eq!(order, vec![1, 0, 2]);
}

#[tokio::test]
async fn jev_derives_batch_size_from_the_context_limit() {
    let f = Fake::default();
    let m = models(&serve(f.clone()).await, json!({}));
    // max_input_tokens 1300: 292 tokens of framing and query, then about 229 per candidate
    // (600 characters of text at three per token, its question, and 24 of keys), so four fit (292 + 4 * 229 = 1208),
    // and a fifth would reach 1432.
    let docs: Vec<String> = (0..6)
        .map(|i| format!("doc {i} fox {}", "x".repeat(600)))
        .collect();
    let r = m.rerank("jev", "fox", &docs).await.unwrap();
    assert_eq!(r.scores.len(), 6);
    assert!(r.scores[0] > r.scores[5]);
    let sizes: Vec<usize> = f
        .inputs
        .lock()
        .unwrap()
        .iter()
        .map(|v| v[0].parse().unwrap())
        .collect();
    assert_eq!(sizes.iter().sum::<usize>(), 6);
    assert!(
        sizes.len() > 1 && sizes.iter().all(|&n| n <= 4),
        "{sizes:?}"
    );
}

#[tokio::test]
async fn jev_request_never_passes_the_context_limit() {
    let f = Fake::default();
    let url = serve(f.clone()).await;
    let config: ModelsConfig = serde_json::from_value(json!({
        "j": {"provider":"jev","base_url":url,"max_input_tokens":1300,
              "instructions":"q".repeat(900)},
    }))
    .unwrap();
    let m = Models::new(config).unwrap();
    // A huge query and a huge candidate: a one-candidate request still fits in the limit.
    let docs = vec!["d".repeat(100_000)];
    m.rerank("j", &"w".repeat(100_000), &docs).await.unwrap();
    let chars: usize = f.inputs.lock().unwrap()[0][1].parse().unwrap();
    // Fixed framing is 291 tokens and a candidate's keys 24; the rest is three characters per token.
    assert!(chars.div_ceil(3) + 291 + 24 <= 1300, "{chars}");
}

#[test]
fn jev_validation_rejects_bad_instructions_and_small_contexts() {
    let bad = |v: Value| Models::new(serde_json::from_value(json!({"m": v})).unwrap()).unwrap_err();
    let e = bad(json!({"provider":"rerank","base_url":"http://x","instructions":"Is it?"}));
    assert!(e.contains("only valid for the jev provider"), "{e}");
    let e = bad(
        json!({"provider":"jev","base_url":"http://x","max_input_tokens":1300,"instructions":"q".repeat(1500)}),
    );
    assert!(e.contains("quarter"), "{e}");
    let e = bad(json!({"provider":"jev","base_url":"http://x","max_input_tokens":500}));
    assert!(e.contains("at least"), "{e}");
}
