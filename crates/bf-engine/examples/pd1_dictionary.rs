//! PD1: glob and regex over a filterable string column (`t`, matched once per distinct value of its dictionary) against the same values in a column that is not filterable (`u`, matched through the trigram index and a verify of every candidate row). Builds ROWS rows over each DISTINCT count, then for every case drops every cache, times the first query and 7 warm repeats with distinct patterns. Prints wall ms and user instructions (millions). Usage: pd1_dictionary ROWS DISTINCT [CASE_SUBSTRING]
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
/// The filter for a case. `And` is the narrow case: one row by id, then a glob over its text.
fn filter(col: &str, op: &str, text: &str) -> serde_json::Value {
    if op == "And" {
        json!(["And", [["id", "Eq", 5], [col, "Glob", text]]])
    } else {
        json!([col, op, text])
    }
}
/// A different pattern for each `k`, all keeping about a quarter of the values.
fn pattern(op: &str, k: u64) -> String {
    match op {
        "And" => format!("*{k}-*"),
        "Regex" => format!("^user-[0-9]*{}-(North|south)|zzq{k}zz", k % 10),
        "IGlob" => format!("{{user-*{}-north,*zzq{k}zz*}}", k % 10),
        _ => format!(
            "{{user-*{}-North,user-*{}-East,*zzq{k}zz*}}",
            k % 10,
            (k + 3) % 10
        ),
    }
}
fn main() {
    open_counter();
    tokio::runtime::Runtime::new().unwrap().block_on(run());
}
async fn run() {
    let n: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let distinct: u64 = std::env::args().nth(2).unwrap().parse().unwrap();
    let only = std::env::args().nth(3);
    let e = Engine::with_config(
        Storage::open(&StorageConfig {
            // PD_URL (and PD_REGION and PD_PROFILE) point the run at a bucket prefix to delete afterwards.
            url: std::env::var("PD_URL").unwrap_or_else(|_| "memory://".into()),
            region: std::env::var("PD_REGION").ok(),
            profile: std::env::var("PD_PROFILE").ok(),
            ..Default::default()
        })
        .await
        .unwrap(),
        EngineConfig {
            indexing: false,
            ..Default::default()
        },
    );
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut done = 0;
    while done < n {
        let mut rows = vec![];
        for i in done..(done + 5000).min(n) {
            let k = next() % distinct;
            let v = format!(
                "user-{k}-{}",
                ["North", "south", "East", "WEST"][(k % 4) as usize]
            );
            rows.push(json!({"id": i, "t": v, "u": v, "s": i % 2000}));
        }
        done += rows.len();
        e.write(
            "ns",
            serde_json::from_value(json!({"schema":{
            "t":{"type":"string","filterable":true,"regex":true,"glob":true},
            "u":{"type":"string","filterable":false,"regex":true,"glob":true}},
            "upsert_rows":rows}))
            .unwrap(),
        )
        .await
        .unwrap();
    }
    let t0 = Instant::now();
    e.index_namespace("ns", true).await.unwrap();
    eprintln!(
        "indexed {n} rows, {distinct} distinct in {:?}",
        t0.elapsed()
    );
    let mut total = 0;
    for f in e.storage().list("ns/ns/segments/").await.unwrap() {
        total += f.size;
        if f.key.contains("trigram.")
            || f.key.ends_with("filter.bfx")
            || f.key.ends_with("docs.bfc")
        {
            eprintln!("file {} size {}", f.key.rsplit('/').next().unwrap(), f.size);
        }
    }
    eprintln!("segment bytes {total}");
    let pats: [(&str, &str); 5] = [
        ("and", "And"),
        ("glob", "Glob"),
        ("iglob", "IGlob"),
        ("regex", "Regex"),
        ("notglob", "NotGlob"),
    ];
    for (pname, op) in pats {
        for col in ["t", "u"] {
            let name = format!("{pname}-{col}");
            // A leading `=` asks for exactly that case name.
            if only.as_ref().is_some_and(|o| match o.strip_prefix('=') {
                Some(exact) => name != exact,
                None => !name.contains(o.as_str()),
            }) {
                continue;
            }
            // Cold trials: drop every cache, open the namespace with a cheap query that touches
            // no pattern index, and time the first pattern query. Then the 8 queries below run
            // warm on what the last trial cached (the first of them, `k = 0`, is its pattern).
            let mut cold = vec![];
            for trial in 0..3u64 {
                e.drop_caches().await;
                let prime = json!({"rank_by":["id","asc"],"top_k":1,"filters":["id","Eq",5]});
                e.query("ns", serde_json::from_value(prime).unwrap())
                    .await
                    .unwrap();
                let req = json!({"rank_by":["id","asc"],"top_k":10,"filters":filter(col, op, &pattern(op, 100 + trial))});
                let t = Instant::now();
                e.query("ns", serde_json::from_value(req).unwrap())
                    .await
                    .unwrap();
                cold.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let (mut times, mut cpus, mut count) = (vec![], vec![], 0);
            for k in 0..8u64 {
                // A different pattern each time, all keeping about a quarter of the values.
                let q = pattern(op, k);
                let req = json!({"rank_by":["id","asc"],"top_k":10,"filters":filter(col, op, &q)});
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
                    .map(|t| format!("{t:8.1}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            eprintln!(
                "CASE {name:10} cold ms: {} | rows={count:3} ms: {} minst: {}",
                f(&cold),
                f(&times),
                f(&cpus)
            );
        }
    }
}
