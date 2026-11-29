//! Round G35: a shallow walk finished from its best exact hits. Builds the production warm graph from
//! DATA_DIR/corpus.f16 and, on the held-out (odd) NQ queries, measures recall@10 and 16-thread q/s of
//! arms given as `ef:shortlist:seeds:hops:extra:unvisited` (seeds 0 is the plain walk).
//! Usage: g35_hops DATA_DIR
//! Env: ROWS, THREADS (16), BUILD_THREADS (10), SECONDS (6), ROUNDS (2), ARMS (comma list), RECALL_ONLY (0).
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{HotGraph, HotGraphBuilder, HotScratch, ShallowOpts};
use half::f16;
use rayon::prelude::*;
use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

struct Eval<'a> {
    graph: &'a HotGraph,
    queries: &'a [Vec<f32>],
    normalized: &'a [Vec<f32>],
    exact: &'a data::Vectors,
}
impl Eval<'_> {
    fn one(
        &self,
        scratch: &mut HotScratch,
        i: usize,
        o: ShallowOpts,
    ) -> (Vec<u32>, (usize, usize)) {
        let (hits, st) = self
            .graph
            .exp_shallow(&self.queries[i], o, 10, scratch, |r| {
                self.exact.rerank(&self.normalized[i], r)
            })
            .unwrap();
        (hits.into_iter().map(|h| h.1).collect(), (st.sq8, st.exact))
    }
    fn recall(
        &self,
        idx: &[usize],
        truth: &[Vec<u32>],
        o: ShallowOpts,
        threads: usize,
    ) -> (f64, f64, f64) {
        let next = AtomicUsize::new(0);
        let (found, sq8, ex) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut scratch = self.graph.scratch();
                    loop {
                        let j = next.fetch_add(1, Relaxed);
                        if j >= idx.len() {
                            break;
                        }
                        let q = idx[j];
                        let (hits, (a, b)) = self.one(&mut scratch, q, o);
                        let f = hits.iter().filter(|h| truth[q][..10].contains(h)).count();
                        found.fetch_add(f as u64, Relaxed);
                        sq8.fetch_add(a as u64, Relaxed);
                        ex.fetch_add(b as u64, Relaxed);
                    }
                });
            }
        });
        let n = idx.len() as f64;
        (
            found.load(Relaxed) as f64 / (n * 10.),
            sq8.load(Relaxed) as f64 / n,
            ex.load(Relaxed) as f64 / n,
        )
    }
    fn qps(&self, idx: &[usize], o: ShallowOpts, threads: usize, seconds: f64) -> f64 {
        let t0 = Instant::now();
        let total: usize = std::thread::scope(|s| {
            (0..threads)
                .map(|th| {
                    s.spawn(move || {
                        let mut scratch = self.graph.scratch();
                        let mut n = 0;
                        while t0.elapsed().as_secs_f64() < seconds {
                            self.one(&mut scratch, idx[(th * 131 + n) % idx.len()], o);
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
        total as f64 / t0.elapsed().as_secs_f64()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let rows_limit: usize = env("ROWS", usize::MAX);
    let threads: usize = env("THREADS", 16);
    let seconds: f64 = env("SECONDS", 6.);
    let rounds: usize = env("ROUNDS", 2);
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
    let corpus = dir.join("corpus.f16");
    let dims = 1024;
    // The corpus is a NumPy file whose data starts after its header (the file's length mod a row).
    let header = (std::fs::metadata(&corpus)?.len() as usize) % (dims * 2);
    let rows = ((std::fs::metadata(&corpus)?.len() as usize) / (dims * 2)).min(rows_limit);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(env("BUILD_THREADS", 10))
        .build()?;
    let t = Instant::now();
    let mut builder = HotGraphBuilder::new(dims, rows)?;
    {
        let mut f = std::fs::File::open(&corpus)?;
        f.seek(SeekFrom::Start(header as u64))?;
        for first in (0..rows).step_by(50_000) {
            let end = (first + 50_000).min(rows);
            let mut bytes = vec![0u8; (end - first) * dims * 2];
            f.read_exact(&mut bytes)?;
            let ids: Vec<u32> = (first as u32..end as u32).collect();
            builder.append(&ids, &bytes, &|| false)?;
        }
    }
    let build_cpu = Instant::now();
    let graph = pool.install(|| builder.finish(&|| false))?;
    println!(
        "built {rows} rows in {:.1}s (finish {:.1}s), graph {:.2} GB",
        t.elapsed().as_secs_f64(),
        build_cpu.elapsed().as_secs_f64(),
        graph.resident_bytes() as f64 / 1e9
    );
    // Exact vectors for the rerank, read straight into f16s.
    let exact = {
        let mut values = vec![f16::ZERO; rows * dims];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), rows * dims * 2)
        };
        let mut f = std::fs::File::open(&corpus)?;
        f.seek(SeekFrom::Start(header as u64))?;
        f.read_exact(bytes)?;
        let inv_norms = values
            .par_chunks(dims)
            .map(|v| {
                1. / v
                    .iter()
                    .map(|x| x.to_f32() * x.to_f32())
                    .sum::<f32>()
                    .sqrt()
            })
            .collect();
        data::Vectors {
            dims,
            values,
            inv_norms,
        }
    };
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();
    let nq = queries.len();
    let held: Vec<usize> = (1..nq).step_by(2).collect();
    let recall_only: bool = env("RECALL_ONLY", false);
    let arms: Vec<(String, ShallowOpts)> = std::env::var("ARMS")?
        .split(',')
        .map(|spec| {
            let v: Vec<usize> = spec.split(':').map(|x| x.parse().unwrap()).collect();
            (
                spec.to_string(),
                ShallowOpts {
                    ef: v[0],
                    shortlist: v[1],
                    seeds: v[2],
                    hops: v[3],
                    extra: v[4],
                    unvisited: v[5] == 1,
                },
            )
        })
        .collect();
    let ev = Eval {
        graph: &graph,
        queries: &queries,
        normalized: &normalized,
        exact: &exact,
    };
    let mut recalls = Vec::new();
    for (name, o) in &arms {
        let (r, a, b) = ev.recall(&held, &truth, *o, threads);
        println!("arm={name} recall10={r:.4} sq8/q={a:.0} exact/q={b:.1}");
        recalls.push((r, a, b));
    }
    if recall_only {
        return Ok(());
    }
    let mut qs: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    for round in 0..rounds {
        let order: Vec<usize> = if round % 2 == 0 {
            (0..arms.len()).collect()
        } else {
            (0..arms.len()).rev().collect()
        };
        for ai in order {
            let q = ev.qps(&held, arms[ai].1, threads, seconds);
            println!("arm={} round={round} qps={q:.0}", arms[ai].0);
            qs[ai].push(q);
        }
    }
    for (i, (name, _)) in arms.iter().enumerate() {
        let mut v = qs[i].clone();
        v.sort_by(|a, b| a.total_cmp(b));
        let (r, a, b) = recalls[i];
        println!(
            "{name:>16} recall@10 {r:.4} sq8/q {a:5.0} exact/q {b:5.1} q/s median {:.0} ({:?})",
            v[v.len() / 2],
            v.iter().map(|x| x.round() as u64).collect::<Vec<_>>()
        );
    }
    Ok(())
}
