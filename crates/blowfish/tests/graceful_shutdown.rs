//! Shutting down against a store with S3-like latency, mid-query and mid-index, exits cleanly.
//!
//! Round FX1: on real S3, `blowfish serve` panicked on SIGTERM with "A Tokio 1.x context was
//! found, but it is being shutdown". A blocking thread that drives a yielded query with
//! `Handle::block_on` was still polling the runtime's I/O and timers when `main` dropped the
//! runtime. A local file store never waits on the timer or network drivers, so it never showed.
//! This test serves from a store that sleeps on the Tokio timer for every request (as S3's
//! network round trips do), shuts down while queries and indexing are in flight, then drops the
//! runtime exactly as `main` does and asserts that no thread panicked.
//!
//! The query-stop switch is process-wide, so this file holds a single test.
use bf_auth::KeyStore;
use bf_engine::{Engine, EngineConfig};
use bf_storage::Storage;
use blowfish::{ServerOptions, reactors, router};
use object_store::{
    memory::InMemory,
    path::Path,
    throttle::{ThrottleConfig, ThrottledStore},
};
use serde_json::json;
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

fn vector(id: usize) -> Vec<f32> {
    (0..8)
        .map(|d| ((id * 7919 + d * 104_729) as f64).sin() as f32)
        .collect()
}

#[test]
fn shutdown_under_store_latency_does_not_panic() {
    let panics = Arc::new(Mutex::new(Vec::<String>::new()));
    let previous = std::panic::take_hook();
    std::panic::set_hook({
        let panics = panics.clone();
        Box::new(move |info| {
            panics.lock().unwrap().push(info.to_string());
            previous(info);
        })
    });

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let (stop, signal) = tokio::sync::oneshot::channel::<()>();
    let (address, clients) = runtime.block_on(async {
        let latency = Duration::from_millis(300);
        let backend = Arc::new(ThrottledStore::new(
            InMemory::new(),
            ThrottleConfig {
                wait_get_per_call: latency,
                wait_put_per_call: latency,
                wait_list_per_call: latency,
                wait_delete_per_call: latency,
                ..Default::default()
            },
        ));
        let storage = Storage::from_backend(backend, Path::from("fx1"), false, false)
            .await
            .unwrap();
        let keys = KeyStore::from_storage(storage.clone(), None, Duration::from_secs(300))
            .await
            .unwrap();
        let engine = Engine::with_config(
            storage,
            EngineConfig {
                index_rows: 100,
                ..Default::default()
            },
        );
        // Keep every query cold, so each one waits on the store as it would on S3.
        tokio::spawn({
            let storage = engine.storage().clone();
            async move {
                loop {
                    storage.drop_caches();
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        });
        let app = router(
            engine.clone(),
            keys,
            ServerOptions {
                auth_enabled: false,
                storage_url: "memory://".into(),
            },
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(reactors::serve_graceful(
            listener,
            app,
            engine,
            async {
                let _ = signal.await;
            },
            Duration::from_millis(200),
        ));
        (address, server)
    });

    // Clients run on their own runtime, so they keep going while the server's runtime stops.
    let (ready, seeded) = std::sync::mpsc::channel();
    let driver = std::thread::spawn(move || {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .build()
                .unwrap();
            let base = format!("http://{address}/v2/namespaces/t");
            for batch in 0..4 {
                let rows: Vec<_> = (batch * 200..(batch + 1) * 200)
                    .map(|n| json!({"id": n, "vector": vector(n), "text": format!("row {n}")}))
                    .collect();
                client
                    .post(&base)
                    .json(&json!({
                        "distance_metric": "euclidean_squared",
                        "schema": {"text": {"type": "string", "full_text_search": true}},
                        "upsert_rows": rows,
                    }))
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap();
            }
            ready.send(()).unwrap();
            let mut tasks = Vec::new();
            for worker in 0..24 {
                let (client, base) = (client.clone(), base.clone());
                tasks.push(tokio::spawn(async move {
                    for n in 0.. {
                        let body = if n % 2 == 0 {
                            json!({"rank_by": ["vector", "ANN", vector(worker + n)], "top_k": 10})
                        } else {
                            json!({"rank_by": ["text", "BM25", "row"], "top_k": 10})
                        };
                        // Connection errors are expected once the server stops.
                        if client
                            .post(format!("{base}/query"))
                            .json(&body)
                            .send()
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                }));
            }
            for task in tasks {
                let _ = task.await;
            }
        });
    });

    // Let queries and indexing get going, then stop the server, as SIGTERM does.
    seeded.recv_timeout(Duration::from_secs(60)).unwrap();
    std::thread::sleep(Duration::from_millis(700));
    stop.send(()).unwrap();
    let outcome = runtime
        .block_on(clients)
        .unwrap()
        .expect("graceful shutdown returns");
    // Exactly what `main` does after `run` returns.
    if outcome.drained {
        runtime.shutdown_timeout(Duration::from_secs(1));
    } else {
        std::mem::forget(runtime);
    }
    driver.join().unwrap();
    // Give any straggling thread a moment to hit the dead runtime.
    std::thread::sleep(Duration::from_millis(500));
    // Copy out, so the panic hook can still lock when the assertion fails.
    let panics = panics.lock().unwrap().clone();
    assert!(panics.is_empty(), "threads panicked: {panics:#?}");
}
