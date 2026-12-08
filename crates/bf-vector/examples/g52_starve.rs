//! Round G52: why a stitch took 144 s under load against 4 s idle, and what reuse costs, in process.
//! Synthetic unit vectors: a base graph, a delta's first-pass and finished graphs (one staged build),
//! then the stitch built (a) on an idle pool, (b) on a two-thread background-priority pool (the
//! engine's build pool) while `LOAD` threads run queries, (c) on a two-thread normal-priority pool under
//! the same load, and (d) reused from the first pass's stitch, with bit-identity checked against (a).
//! Usage: g52_starve   Env: BASE (200000), DELTA (10000), DIMS (128), LOAD (16), THREADS (idle pool, 8).
use bf_vector::warm_graph::{HotGraph, HotGraphBuilder, Plan, Stitch};
use half::f16;
use std::{
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::Instant,
};

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}
fn vector(seed: u64, dims: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..dims)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 2001) as f32 / 1000. - 1.
        })
        .collect()
}
fn builder(first: u64, rows: usize, dims: usize) -> HotGraphBuilder {
    let mut b = HotGraphBuilder::new(dims, rows).unwrap();
    for start in (0..rows).step_by(20_000) {
        let end = (start + 20_000).min(rows);
        let ids: Vec<u32> = (start as u32..end as u32).collect();
        let bytes: Vec<u8> = (start..end)
            .flat_map(|i| vector(first + i as u64, dims))
            .flat_map(|x| f16::from_f32(x).to_le_bytes())
            .collect();
        b.append(&ids, &bytes, &|| false).unwrap();
    }
    b
}
#[cfg(target_os = "linux")]
fn background() {
    // The engine's build pool on Linux before Round SF8 (now normal priority): nice 19 and SCHED_IDLE.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        let p = libc::sched_param { sched_priority: 0 };
        libc::sched_setscheduler(0, libc::SCHED_IDLE, &p);
    }
}
#[cfg(not(target_os = "linux"))]
fn background() {
    // Linux only: the macOS pool uses a QoS class this example does not set.
    eprintln!("background priority is Linux only; the background arm runs at normal priority");
}
fn main() {
    let (base_n, delta_n, dims) = (env("BASE", 200_000), env("DELTA", 10_000), env("DIMS", 128));
    let load = env("LOAD", 16);
    let all = rayon::ThreadPoolBuilder::new()
        .num_threads(env("THREADS", 8))
        .build()
        .unwrap();
    let t = Instant::now();
    let base = all.install(|| builder(0, base_n, dims).finish(&|| false).unwrap());
    let mut first = None;
    let (finished, _) = all.install(|| {
        builder(7_000_000, delta_n, dims)
            .finish_staged(
                &Plan::production(),
                |g| {
                    first = Some(g);
                    Ok(())
                },
                &|| false,
            )
            .unwrap()
    });
    let first = first.unwrap();
    eprintln!("graphs built in {:.0}s", t.elapsed().as_secs_f64());
    let build = |pool: &rayon::ThreadPool, delta: &HotGraph| {
        let t = Instant::now();
        let (s, _) = pool.install(|| Stitch::new(&[&base, delta], &|| false).unwrap());
        (s, t.elapsed().as_secs_f64())
    };
    let (idle_stitch, idle) = build(&all, &first);
    println!("idle, {} threads: {idle:.2} s", env("THREADS", 8));
    // Query load: `load` normal-priority threads walking the base until told to stop.
    let stop = AtomicBool::new(false);
    let walks = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for w in 0..load {
            let (stop, walks, base) = (&stop, &walks, &base);
            scope.spawn(move || {
                let mut scratch = base.scratch();
                let mut i = w as u64 * 1000;
                while !stop.load(Ordering::Relaxed) {
                    let q = vector(9_000_000 + i, dims);
                    base.candidates_with_norms(&q, 64, 10, None, &mut scratch)
                        .unwrap();
                    walks.fetch_add(1, Ordering::Relaxed);
                    i += 1;
                }
            });
        }
        std::thread::sleep(std::time::Duration::from_secs(2));
        let bg = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .start_handler(|_| background())
            .build()
            .unwrap();
        let (_, t_bg) = build(&bg, &finished);
        println!("2 threads, background priority, {load} query threads: {t_bg:.2} s");
        let normal = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (_, t_n) = build(&normal, &finished);
        println!("2 threads, normal priority, {load} query threads: {t_n:.2} s");
        let t = Instant::now();
        let reused = idle_stitch
            .reuse(&[&base, &first], &[&base, &finished])
            .expect("reusable");
        println!(
            "reuse of the first pass's stitch: {:.6} s",
            t.elapsed().as_secs_f64()
        );
        let (built, _) = build(&all, &finished);
        // Same bridges, same walks.
        let graphs = [&base, &finished];
        let (mut a, mut b) = (reused.scratch(&graphs), built.scratch(&graphs));
        let mut same = true;
        for i in 0..200u64 {
            let q = vector(7_000_000 + i * 37, dims);
            let x = reused
                .candidates_with_norms(&graphs, &q, 64, 10, &[None, None], &mut a)
                .unwrap();
            let y = built
                .candidates_with_norms(&graphs, &q, 64, 10, &[None, None], &mut b)
                .unwrap();
            same &=
                x.0.iter()
                    .map(|c| (c.0, c.1))
                    .eq(y.0.iter().map(|c| (c.0, c.1)));
        }
        println!("reused walks equal a fresh build's on 200 queries: {same}");
        println!(
            "bridge bytes: reused {} fresh {}",
            reused.resident_bytes(),
            built.resident_bytes()
        );
        stop.store(true, Ordering::Relaxed);
    });
}
