//! Pattern filters combined with a selective filter or BM25, cold and warm: builds ROWS passages of about 600 bytes from docs/*.md, indexes them, and for each case drops every cache, times the first query (which has to open the trigram index unless the engine verifies directly) and three distinct warm repeats. Prints user instructions (millions) and wall milliseconds. Usage: pattern_verify ROWS [CASE_SUBSTRING]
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
            // PV_URL (and PV_REGION and PV_PROFILE) point the run at a bucket prefix to delete afterwards.
            url: std::env::var("PV_URL").unwrap_or_else(|_| "memory://".into()),
            region: std::env::var("PV_REGION").ok(),
            profile: std::env::var("PV_PROFILE").ok(),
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
            rows.push(json!({"id": i, "t": s, "g": i % 8, "s": i % 2000}));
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
    let only = std::env::args().nth(2);
    let sens = json!({"max_edit_distance":[{"min_query_chars":3,"distance":0},{"min_query_chars":6,"distance":1}],"case_sensitive":true});
    let pats: [(&str, &str, &str, serde_json::Value); 4] = [
        ("glob", "Glob", "*Segment*", json!(null)),
        ("regex", "Regex", "turbopuffe[rs]", json!(null)),
        ("iglob", "IGlob", "*segmentatio?*", json!(null)),
        ("fuzzy", "Fuzzy", "Segmentation", sens),
    ];
    // (shape, selective filter): `alone` has none, `eq` keeps n/2000 of the rows, `in` three
    // values of `s`, `bm25` ranks by BM25 and filters by the pattern alone.
    for (pname, op, q, extra) in pats {
        for shape in ["alone", "eq", "in", "lt100", "g1", "g4", "bm25", "eq-bm25"] {
            let name = format!("{pname}-{shape}");
            if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
                continue;
            }
            e.drop_caches().await;
            let mut times = vec![];
            let mut cpus = vec![];
            let mut count = 0;
            for k in 0..8u8 {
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
                let pat = if extra.is_null() {
                    json!(["t", op, qq])
                } else {
                    json!(["t", op, qq, extra])
                };
                let (filter, rank) = match shape {
                    "alone" => (pat, json!(["id", "asc"])),
                    "eq" => (json!(["And", [["s", "Eq", 7], pat]]), json!(["id", "asc"])),
                    "in" => (
                        json!(["And", [["s", "In", [7, 9, 11]], pat]]),
                        json!(["id", "asc"]),
                    ),
                    "lt100" => (
                        json!(["And", [["s", "Lt", 100], pat]]),
                        json!(["id", "asc"]),
                    ),
                    "g1" => (json!(["And", [["g", "Eq", 3], pat]]), json!(["id", "asc"])),
                    "g4" => (
                        json!(["And", [["g", "In", [0, 1, 2, 3]], pat]]),
                        json!(["id", "asc"]),
                    ),
                    "bm25" => (pat, json!(["t", "BM25", "segment index"])),
                    _ => (
                        json!(["And", [["s", "Eq", 7], pat]]),
                        json!(["t", "BM25", "segment index"]),
                    ),
                };
                let req = json!({"rank_by":rank,"top_k":10,"filters":filter});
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
            let f = |v: &[f64]| {
                v.iter()
                    .map(|t| format!("{t:9.1}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            eprintln!(
                "CASE {name:14} rows={count:3} ms: {} minst: {}",
                f(&times),
                f(&cpus)
            );
        }
    }
    let _ = e;
}
