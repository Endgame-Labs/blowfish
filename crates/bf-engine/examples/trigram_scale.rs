//! Fuzzy filter cost against namespace size: builds ROWS passages of about 600 bytes from docs/*.md, indexes them, and times zero-candidate, rare, and common fuzzy queries (filter-only and with BM25), with each repeat a distinct query so the filter cache never answers. Usage: trigram_scale ROWS
use bf_engine::{Engine, EngineConfig};
use bf_storage::{Storage, StorageConfig};
use serde_json::json;
use std::time::Instant;

static COUNTER: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
/// Opens a user-space instruction counter for this process and every thread it starts later
/// (Linux only; `-1` when the kernel refuses). Instructions per query repeat to about 1 percent
/// on a loaded machine, where wall and CPU time do not.
#[cfg(not(target_os = "linux"))]
fn open_counter() {}
#[cfg(target_os = "linux")]
fn open_counter() {
    let mut attr = [0u8; 128];
    attr[4..8].copy_from_slice(&128u32.to_ne_bytes()); // size
    attr[8..16].copy_from_slice(&1u64.to_ne_bytes()); // PERF_COUNT_HW_INSTRUCTIONS
    // inherit, exclude_kernel, exclude_hv
    attr[40..48].copy_from_slice(&((1u64 << 1) | (1 << 5) | (1 << 6)).to_ne_bytes());
    let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, attr.as_ptr(), 0, -1, -1, 0) };
    COUNTER.store(fd as i32, std::sync::atomic::Ordering::Relaxed);
}
/// Millions of user instructions this process (all its threads) has run so far.
fn cpu() -> f64 {
    let fd = COUNTER.load(std::sync::atomic::Ordering::Relaxed);
    let mut n = 0u64;
    if fd >= 0 {
        unsafe { libc::read(fd, (&raw mut n).cast(), 8) };
    }
    n as f64 / 1e6
}
fn live() -> i64 {
    bf_alloc::stats().map_or(0, |s| s.allocated as i64)
}
fn main() {
    open_counter();
    tokio::runtime::Runtime::new().unwrap().block_on(run());
}
async fn run() {
    let n: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut text = String::new();
    for e in std::fs::read_dir("docs").unwrap().flatten() {
        if e.path().extension().is_some_and(|x| x == "md") {
            text.push_str(&std::fs::read_to_string(e.path()).unwrap());
        }
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let e = Engine::with_config(
        Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap(),
        EngineConfig {
            indexing: false,
            ..Default::default()
        },
    );
    let mut done = 0;
    while done < n {
        let mut rows = vec![];
        for i in done..(done + 5000).min(n) {
            let mut s = String::new();
            while s.len() < 600 {
                let w = words[(next() % words.len() as u64) as usize];
                s.push_str(w);
                s.push(' ');
            }
            rows.push(json!({"id": i, "t": s, "g": i % 8}));
        }
        done += rows.len();
        e.write("ns", serde_json::from_value(json!({"schema":{"t":{"type":"string","fuzzy":true,"regex":true,"glob":true,"full_text_search":true}},"upsert_rows":rows})).unwrap()).await.unwrap();
    }
    let t0 = Instant::now();
    e.index_namespace("ns", true).await.unwrap();
    eprintln!("indexed {n} rows in {:?}", t0.elapsed());
    let files = e.storage().list("ns/ns/segments/").await.unwrap();
    let total: u64 = files.iter().map(|f| f.size).sum();
    let mut tri = 0;
    for f in files.iter().filter(|f| f.key.contains("trigram.")) {
        eprintln!("trigram file {} size {}", f.key, f.size);
        tri += f.size;
    }
    eprintln!(
        "segment bytes {total}, trigram bytes {tri} ({:.1} percent)",
        100.0 * tri as f64 / total as f64
    );
    let params = json!({"max_edit_distance":[{"min_query_chars":3,"distance":0},{"min_query_chars":6,"distance":1}],"case_sensitive":false});
    let before = live();
    let cases = [
        ("zero", "qzxjvkwpmbqzx"),
        ("rare", "turbopufer"),
        ("common", "segmentation"),
    ];
    for (name, q) in cases {
        for mode in ["filter", "bm25"] {
            let rank = if mode == "filter" {
                json!(["id", "asc"])
            } else {
                json!(["t", "BM25", "segment index"])
            };
            let mut times = vec![];
            let mut cpus = vec![];
            let mut count = 0;
            for k in 0..4 {
                let mut qq: Vec<char> = q.chars().collect();
                if k > 0 {
                    let l = qq.len();
                    qq[l - 1] = (b'a' + k as u8 * 3) as char;
                }
                let qq: String = qq.into_iter().collect();
                let qq = if mode == "bm25" { format!("{qq}!") } else { qq };
                let req = json!({"rank_by":rank,"top_k":10,"filters":["t","Fuzzy",qq,params]});
                let t = Instant::now();
                let c = cpu();
                let r = e
                    .query("ns", serde_json::from_value(req).unwrap())
                    .await
                    .unwrap();
                if k == 0 && name == "zero" && mode == "filter" {
                    eprintln!("live heap delta after first query: {}", live() - before);
                }
                times.push(t.elapsed().as_secs_f64() * 1000.0);
                cpus.push(cpu() - c);
                count = serde_json::to_value(&r).unwrap()["rows"]
                    .as_array()
                    .unwrap()
                    .len();
            }
            eprintln!(
                "{name:7} {mode:7} rows={count:3} ms: {}",
                times
                    .iter()
                    .map(|t| format!("{t:8.1}"))
                    .collect::<Vec<_>>()
                    .join(" ")
                    + " minst: "
                    + &cpus
                        .iter()
                        .map(|t| format!("{t:8.1}"))
                        .collect::<Vec<_>>()
                        .join(" ")
            );
        }
    }
    // Case-sensitive and case-insensitive pattern filters (filter only, `id` order). Each repeat
    // changes one letter so the filter cache never answers; `sens` rows read the case-sensitive
    // postings, `fold` rows the folded ones.
    let sens = json!({"max_edit_distance":[{"min_query_chars":3,"distance":0},{"min_query_chars":6,"distance":1}],"case_sensitive":true});
    let patterns: [(&str, &str, &str, serde_json::Value); 6] = [
        ("sens-fuzzy", "Fuzzy", "Segmentation", sens),
        ("sens-regex-rare", "Regex", "turbopuffe[rs]", json!(null)),
        ("sens-regex-common", "Regex", "segmentatio[ns]", json!(null)),
        ("sens-glob", "Glob", "*Segment*", json!(null)),
        ("fold-iglob", "IGlob", "*segmentatio?*", json!(null)),
        ("fold-regex", "Regex", "(?i)turbopuffe[rs]", json!(null)),
    ];
    for (name, op, q, extra) in patterns {
        let mut times = vec![];
        let mut cpus = vec![];
        let mut count = 0;
        for k in 0..4u8 {
            // Each repeat adds a distinct alternative that matches nothing, so the filter cache
            // never answers and the real query's trigrams stay the same.
            let mut qq = q.to_owned();
            if k > 0 {
                qq = match op {
                    "Fuzzy" => {
                        qq.pop();
                        qq.push((b'a' + k * 3) as char);
                        qq
                    }
                    "Regex" => format!("{q}|zzq{k}zz"),
                    _ => format!("{{{q},*zzq{k}zz*}}"),
                };
            }
            let filter = if extra.is_null() {
                json!(["t", op, qq])
            } else {
                json!(["t", op, qq, extra])
            };
            let req = json!({"rank_by":["id","asc"],"top_k":10,"filters":filter});
            let t = Instant::now();
            let c = cpu();
            let r = e
                .query("ns", serde_json::from_value(req).unwrap())
                .await
                .unwrap();
            times.push(t.elapsed().as_secs_f64() * 1000.0);
            cpus.push(cpu() - c);
            count = serde_json::to_value(&r).unwrap()["rows"]
                .as_array()
                .unwrap()
                .len();
        }
        eprintln!(
            "{name:18} rows={count:3} ms: {}",
            times
                .iter()
                .map(|t| format!("{t:8.1}"))
                .collect::<Vec<_>>()
                .join(" ")
                + " minst: "
                + &cpus
                    .iter()
                    .map(|t| format!("{t:8.1}"))
                    .collect::<Vec<_>>()
                    .join(" ")
        );
    }
    let _ = e;
    eprintln!(
        "VmHWM: {}",
        std::fs::read_to_string("/proc/self/status")
            .unwrap()
            .lines()
            .find(|l| l.starts_with("VmHWM"))
            .unwrap()
    );
}
