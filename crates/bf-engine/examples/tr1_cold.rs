//! Round TR1: bytes, requests, and first-query latency of cold pattern queries (literal glob, iglob, regex alternation), then warm.
//! Usage: tr1_cold [--rows N] [--url URL] [--scratch DIR]
//! Builds a namespace (`name` is unique per row; every 10th contains "foo", every 10,000th "bar"),
//! indexes it, then runs each query on a fresh engine (cold) and again on the same engine (warm).
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::json;
use std::{error::Error, time::Instant};

fn argument(name: &str, default: &str) -> String {
    let args: Vec<_> = std::env::args().collect();
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.into())
}
/// Case-insensitive shapes of 8, 16, and 32 characters (TR3): a prefix of the rare word (which
/// `--rare-word` should make at least 32 characters), and the most frequent word of the docs that
/// long (the longest there is, if none is), then a `(?i)` alternation.
fn long_shapes(rare: &str, words: &[String]) -> Vec<(&'static str, serde_json::Value)> {
    let mut counts = std::collections::HashMap::<&str, usize>::new();
    for w in words {
        *counts.entry(w.as_str()).or_default() += 1;
    }
    let common = |want: usize| -> String {
        let best = counts
            .iter()
            .filter(|(w, _)| {
                w.is_ascii() && w.len() >= want && !w.contains(['*', '?', '[', '{', '\\'])
            })
            .max_by_key(|(w, n)| (**n, w.len()))
            .or_else(|| {
                counts
                    .iter()
                    .filter(|(w, _)| w.is_ascii() && !w.contains(['*', '?', '[', '{', '\\']))
                    .max_by_key(|(w, _)| w.len())
            })
            .map(|(w, _)| *w)
            .unwrap_or("the");
        best[..want.min(best.len())].to_uppercase()
    };
    let upper = rare.to_uppercase();
    let cut = |n: usize| upper[..n.min(upper.len())].to_owned();
    vec![
        (
            "iglob8-rare",
            json!(["name", "IGlob", format!("*{}*", cut(8))]),
        ),
        (
            "iglob16-rare",
            json!(["name", "IGlob", format!("*{}*", cut(16))]),
        ),
        (
            "iglob32-rare",
            json!(["name", "IGlob", format!("*{}*", cut(32))]),
        ),
        (
            "iglob8-common",
            json!(["name", "IGlob", format!("*{}*", common(8))]),
        ),
        (
            "iglob16-common",
            json!(["name", "IGlob", format!("*{}*", common(16))]),
        ),
        (
            "iglob32-common",
            json!(["name", "IGlob", format!("*{}*", common(32))]),
        ),
        (
            "regex-i-alt",
            json!(["name", "Regex", format!("(?i)({}|QXZVJKWPMZZZZ)", cut(24))]),
        ),
    ]
}
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let rows: usize = argument("--rows", "200000").parse()?;
    let dir = tempfile::tempdir_in(std::path::Path::new(&argument("--scratch", ".scratch/tr1")))?;
    let url = match argument("--url", "").as_str() {
        "" => format!("file://{}", dir.path().canonicalize()?.display()),
        u => u.to_string(),
    };
    let cfg = StorageConfig {
        url,
        endpoint: std::env::var("BENCH_ENDPOINT").ok(),
        profile: std::env::var("BENCH_PROFILE").ok(),
        region: std::env::var("BENCH_REGION").ok(),
        ..Default::default()
    };
    let config = EngineConfig {
        indexing: false,
        recall_sample_rate: 0.,
        ..Default::default()
    };
    let engine = Engine::with_config(Storage::open(&cfg).await?, config.clone());
    let text_mode = std::env::args().any(|a| a == "--text");
    // The rare string of `--text` mode (`--rare-word`; pick one the docs do not contain, or every
    // segment has it already), and a near miss: its first half then `qxz`, whose trigrams are
    // partly present and partly absent.
    let rare = argument("--rare-word", "zebrafish-bar");
    let near = format!("{}qxz", &rare[..rare.len() / 2]);
    let words: Vec<String> = {
        let mut text = String::new();
        for e in std::fs::read_dir("docs").unwrap().flatten() {
            if e.path().extension().is_some_and(|x| x == "md") {
                text.push_str(&std::fs::read_to_string(e.path()).unwrap());
            }
        }
        text.split_whitespace().map(String::from).collect()
    };
    let given = argument("--ns", "");
    let ns = if given.is_empty() {
        format!("tr1-{}", uuid::Uuid::new_v4())
    } else {
        given.clone()
    };
    println!("namespace {ns}");
    for first in (0..if given.is_empty() { rows } else { 0 }).step_by(20000) {
        let docs: Vec<_> = (first..(first + 20000).min(rows))
            .map(|id| {
                let tag = if id % 10000 == 5000 {
                    "bar"
                } else if id % 10 == 3 {
                    "foo"
                } else {
                    "baz"
                };
                let name = if text_mode {
                    // About 600 bytes of words from docs/, chosen by id so a rerun is identical.
                    let mut seed = (id as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
                    let mut s = String::new();
                    while s.len() < 600 {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        s.push_str(&words[(seed % words.len() as u64) as usize]);
                        s.push(' ');
                    }
                    // `--rare-in K` puts the rare string only in the first K segments (of 20,000 rows).
                    let rare_in: usize = argument("--rare-in", "0").parse().unwrap_or(0);
                    if id % 10000 == 5000 && (rare_in == 0 || id < rare_in * 20000) {
                        s.push_str(&rare);
                        s.push(' ');
                    }
                    s
                } else {
                    format!(
                        "user-{id:07}-{tag}-{}",
                        id.wrapping_mul(2654435761) % 100003
                    )
                };
                json!({"id":id,"name":name,"n":id%7})
            })
            .collect();
        let req = if first == 0 {
            json!({"schema":{"name":{"type":"string","regex":true,"glob":true}},"upsert_rows":docs})
        } else {
            json!({"upsert_rows":docs})
        };
        engine.write(&ns, serde_json::from_value(req)?).await?;
        engine.index_namespace(&ns, true).await?;
    }
    while given.is_empty() && engine.index_namespace(&ns, true).await? {}
    drop(engine);
    let dir_s = argument("--order", "asc");
    if std::env::var("TR1_LIST").is_ok() {
        fn walk(p: &std::path::Path, out: &mut Vec<(u64, String)>) {
            for e in std::fs::read_dir(p).into_iter().flatten().flatten() {
                let path = e.path();
                if path.is_dir() {
                    walk(&path, out);
                } else if let Ok(m) = e.metadata() {
                    out.push((m.len(), path.display().to_string()));
                }
            }
        }
        let mut files = vec![];
        walk(dir.path(), &mut files);
        files.sort();
        for (len, path) in files.iter().rev().take(40) {
            println!(
                "  {len:>10} {}",
                path.rsplit('/').take(3).collect::<Vec<_>>().join("/")
            );
        }
    }
    let shapes = if text_mode {
        vec![
            ("nofilter", json!(null)),
            ("glob-lit", json!(["name", "Glob", "*puffer*"])),
            ("glob-rare", json!(["name", "Glob", format!("*{rare}*")])),
            ("glob-absent", json!(["name", "Glob", "*qxzvj*"])),
            ("glob-near", json!(["name", "Glob", format!("*{near}*")])),
            (
                "iglob",
                json!(["name", "IGlob", format!("*{}*", rare.to_uppercase())]),
            ),
            (
                "regex-alt",
                json!(["name", "Regex", format!("({rare}|qxzvj)")]),
            ),
            (
                "regex-alt2",
                json!(["name", "Regex", format!("({near}|{rare})")]),
            ),
        ]
        .into_iter()
        .chain(long_shapes(&rare, &words))
        // `--words a,b,c` (TR4): a case-sensitive glob and an `IGlob` of each, to cover a range of match rates.
        .chain(
            argument("--words", "")
                .split(',')
                .filter(|w| !w.is_empty())
                .flat_map(|w| {
                    [
                        (
                            Box::leak(format!("glob:{w}").into_boxed_str()) as &'static str,
                            json!(["name", "Glob", format!("*{w}*")]),
                        ),
                        (
                            Box::leak(format!("iglob:{w}").into_boxed_str()) as &'static str,
                            json!(["name", "IGlob", format!("*{}*", w.to_uppercase())]),
                        ),
                    ]
                })
                .collect::<Vec<_>>(),
        )
        .collect::<Vec<_>>()
    } else {
        vec![
            ("nofilter", json!(null)),
            ("glob-lit", json!(["name", "Glob", "*-foo-4*"])),
            ("glob-rare", json!(["name", "Glob", "*-bar-*"])),
            ("glob-absent", json!(["name", "Glob", "*qux*"])),
            ("iglob", json!(["name", "IGlob", "*-BAR-*"])),
            ("regex-alt", json!(["name", "Regex", "-(bar|qux)-"])),
        ]
    };
    for (label, f) in shapes
        .iter()
        .cycle()
        .take(shapes.len() * argument("--trials", "1").parse::<usize>()?)
        .cloned()
    {
        let mut body = json!({"rank_by":["id",dir_s],"limit":10});
        if !f.is_null() {
            body["filters"] = f;
        }
        let e = Engine::with_config(
            Storage::open(&StorageConfig {
                read_only: true,
                ..cfg.clone()
            })
            .await?,
            config.clone(),
        );
        for pass in ["cold", "warm"] {
            let t = Instant::now();
            let (r, d) = e
                .query_with_diagnostics(&ns, serde_json::from_value(body.clone())?)
                .await?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (reqs, bytes) = d
                .backend
                .iter()
                .fold((0, 0), |a, m| (a.0 + m.requests, a.1 + m.bytes));
            if std::env::var("TR1_STAGES").is_ok() && pass == "cold" {
                for m in &d.backend {
                    println!(
                        "    {:>14} {:>12} {:5} reqs {:10} bytes",
                        m.stage, m.operation, m.requests, m.bytes
                    );
                }
            }
            let v = serde_json::to_value(&r)?;
            let ids: Vec<_> = v["rows"]
                .as_array()
                .map(|a| a.iter().map(|x| x["id"].clone()).collect())
                .unwrap_or_default();
            println!(
                "{label:14} {pass} {ms:8.1} ms {reqs:5} reqs {bytes:10} bytes rows={} first={:?}",
                ids.len(),
                ids.first()
            );
        }
        e.shutdown(std::time::Duration::from_secs(5)).await;
    }
    Ok(())
}
