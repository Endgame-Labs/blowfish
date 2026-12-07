//! Round G41: build the warm graph under a plan of Vamana passes and measure it. Prints the build's
//! per-pass profile, then for each effort the recall@10 (graph shortlist, exact rerank), the scores
//! a query makes, and in-process queries a second on the same graph.
//! Usage: g41_build DATA_DIR  (corpus.f16, queries.npy, truth.npy)
//! Env: ROWS (all), BUILD_THREADS (3), SERVE_THREADS (8), SECONDS (4), EFS ("64,80,100,125,157,197,247"),
//! PLAN ("1.0:64,1.2:64"; each pass `alpha:beam[:from:to]`), CREW_THREADS (0: the rayon pool; N: N plain
//! threads claiming latency-sized batches, as Round GB2's helpers do, without parking).
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{self, Crew, HotGraphBuilder, Pass, Plan};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{path::Path, time::Instant};

/// Round GB2: `threads` plain threads, each claiming batches sized to the engine's 262 us budget.
struct ClaimCrew(usize);
#[allow(clippy::needless_lifetimes)]
impl Crew for ClaimCrew {
    fn run<'a>(
        &self,
        items: usize,
        ns_per_item: u64,
        make: &'a (dyn Fn() -> Box<dyn FnMut(std::ops::Range<usize>) + 'a> + Sync),
    ) {
        let batch = (262_500 / ns_per_item.max(1)).clamp(1, 128) as usize;
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..self.0 {
                scope.spawn(|| {
                    let mut work = make();
                    loop {
                        let start = next.fetch_add(1, Ordering::Relaxed) * batch;
                        if start >= items {
                            break;
                        }
                        work(start..(start + batch).min(items));
                    }
                });
            }
        });
    }
}
fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}
fn parse_plan(spec: &str) -> Plan {
    let passes = spec
        .split(',')
        .map(|p| {
            let f: Vec<&str> = p.split(':').collect();
            let mut pass = Pass::full(f[0].parse().unwrap(), f[1].parse().unwrap());
            if f.len() >= 4 {
                pass.from = f[2].parse().unwrap();
                pass.to = f[3].parse().unwrap();
            }
            pass
        })
        .collect();
    Plan { passes }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: g41_build DATA_DIR")?;
    let dir = Path::new(&dir);
    let matrix = data::Matrix::load(&dir.join("corpus.f16"), "<f2", 2, env("ROWS", usize::MAX))?;
    let queries = data::Matrix::load(&dir.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth: Vec<Vec<u32>> = {
        let m = data::Matrix::load(&dir.join("truth.npy"), "<i4", 4, usize::MAX)?;
        m.bytes
            .chunks_exact(m.cols * 4)
            .map(|r| {
                r.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect()
            })
            .collect()
    };
    let (rows, dims) = (matrix.rows, matrix.cols);
    let build_threads: usize = env("BUILD_THREADS", 3);
    let serve_threads: usize = env("SERVE_THREADS", 8);
    let seconds: f64 = env("SECONDS", 4.);
    let plan = parse_plan(&std::env::var("PLAN").unwrap_or("1.0:64,1.2:64".into()));
    let efs: Vec<usize> = std::env::var("EFS")
        .unwrap_or("64,80,100,125,157,197,247".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(build_threads)
        .build()?;
    let t = Instant::now();
    let mut builder = HotGraphBuilder::new(dims, rows)?;
    for first in (0..rows).step_by(50_000) {
        let end = (first + 50_000).min(rows);
        let ids: Vec<u32> = (first as u32..end as u32).collect();
        builder.append(
            &ids,
            &matrix.bytes[first * dims * 2..end * dims * 2],
            &|| false,
        )?;
    }
    eprintln!("encoded {rows} rows in {:.1}s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let cpu0 = cpu_seconds();
    let crew: usize = env("CREW_THREADS", 0);
    if crew > 0 {
        builder = builder.with_crew(std::sync::Arc::new(ClaimCrew(crew)));
    }
    let (graph, profile) = pool.install(|| builder.finish_with(&plan, &|| false))?;
    let wall = t.elapsed().as_secs_f64();
    println!(
        "BUILD plan={:?} rows={rows} threads={build_threads} finish_wall={wall:.1}s process_cpu={:.1}s",
        std::env::var("PLAN").unwrap_or("production".into()),
        cpu_seconds() - cpu0
    );
    for (i, p) in profile.iter().enumerate() {
        let cpu = (p.search_ns + p.dist_ns + p.own_ns + p.reverse_ns) as f64 / 1e9;
        let s = |x: u64| x as f64 / 1e9;
        println!(
            "PASS {i} wall={:.1}s cpu(sum of parts)={cpu:.1}s search={:.1} dist={:.1} own(lock+prune)={:.1} reverse={:.1} (lock_wait={:.1} overflow_prune={:.1}) cleanup={:.1} | points={} overflows={} pushes={} scores/pt={:.0}",
            p.wall,
            s(p.search_ns),
            s(p.dist_ns),
            s(p.own_ns),
            s(p.reverse_ns),
            s(p.lock_wait_ns),
            s(p.overflow_ns),
            s(p.cleanup_ns),
            p.points,
            p.overflows,
            p.pushes,
            p.scores as f64 / p.points.max(1) as f64
        );
    }
    let ph = graph.phases();
    println!(
        "PHASES bits={:.1}s encode={:.1}s layout={:.2}s resident={}MiB",
        ph.bits,
        ph.encode,
        ph.layout,
        graph.resident_bytes() >> 20
    );
    let exact = data::Vectors::from_matrix(matrix);
    let nq = queries.len();
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();
    let one = |scratch: &mut warm_graph::HotScratch, i: usize, ef: usize| {
        let (cands, _) = graph
            .candidates_with_norms(&queries[i], ef, 30, None, scratch)
            .unwrap();
        let mut hits: Vec<(f32, u32)> = cands
            .into_iter()
            .map(|(r, _)| (exact.rerank(&normalized[i], r), r))
            .collect();
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        hits.truncate(10);
        hits
    };
    for &ef in &efs {
        let mut scratch = graph.scratch();
        let (mut found, mut evals) = (0, 0usize);
        for (i, tr) in truth.iter().enumerate() {
            let hits = one(&mut scratch, i, ef);
            found += hits
                .iter()
                .filter(|h| tr.iter().take(10).any(|t| *t == h.1))
                .count();
            evals += graph
                .candidates_with_norms(&queries[i], ef, 30, None, &mut scratch)
                .unwrap()
                .1;
        }
        let t0 = Instant::now();
        let total: usize = std::thread::scope(|s| {
            (0..serve_threads)
                .map(|th| {
                    let (one, t0, graph) = (&one, &t0, &graph);
                    s.spawn(move || {
                        let mut scratch = graph.scratch();
                        let mut n = 0;
                        while t0.elapsed().as_secs_f64() < seconds {
                            one(&mut scratch, (th * 131 + n) % nq, ef);
                            n += 1;
                        }
                        n
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .sum()
        });
        println!(
            "SERVE ef={ef} recall@10={:.4} scores/q={:.0} qps={:.0}",
            found as f64 / (nq * 10) as f64,
            evals as f64 / nq as f64,
            total as f64 / t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
fn cpu_seconds() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: reads the process CPU clock into a local.
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9
}
