//! Round G47 (from G46's g46_real): ARM selects the build plan; the pass-one graph is measured too.
//! Round G46 real-path check (copy into a production worktree's examples; not in the g43 harness):
//! builds the graph with the tree's own builder (`HotGraphBuilder::finish`, whatever DEGREE and
//! Plan it holds) and measures the production entry `candidates_with_norms` plus the exact rerank:
//! recall@10 by ef, the ef reaching each target, and full in-process q/s there (query rotation,
//! walk, rerank of 30 rows gathered ahead).
//! Usage: g46_real DATA_DIR. Env: THREADS (10), SECONDS (3), ROUNDS (3), TARGETS ("0.965,0.975").
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{HotGraph, HotGraphBuilder, HotScratch, Pass, Plan};
use half::f16;
use rayon::prelude::*;
use std::{collections::HashMap, fs::File, os::unix::fs::FileExt, path::Path, time::Instant};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

struct Corpus {
    file: File,
    offset: u64,
    dims: usize,
}
impl Corpus {
    fn open(path: &Path) -> Result<(Self, usize), Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let mut p = [0u8; 12];
        file.read_exact_at(&mut p, 0)?;
        let (hl, start) = if p[6] == 1 {
            (u16::from_le_bytes([p[8], p[9]]) as usize, 10)
        } else {
            (u32::from_le_bytes([p[8], p[9], p[10], p[11]]) as usize, 12)
        };
        let mut h = vec![0u8; hl];
        file.read_exact_at(&mut h, start as u64)?;
        let h = String::from_utf8(h)?;
        let shape = h.split("'shape': (").nth(1).ok_or("shape")?;
        let shape: Vec<usize> = shape
            .split(')')
            .next()
            .ok_or("shape")?
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse().unwrap())
            .collect();
        Ok((
            Self {
                file,
                offset: (start + hl) as u64,
                dims: shape[1],
            },
            shape[0],
        ))
    }
    fn bytes(&self, first: usize, rows: usize, buf: &mut Vec<u8>) {
        buf.resize(rows * self.dims * 2, 0);
        self.file
            .read_exact_at(buf, self.offset + (first * self.dims * 2) as u64)
            .unwrap();
    }
}

fn throughput(
    threads: usize,
    seconds: f64,
    nq: usize,
    graph: &HotGraph,
    f: &(impl Fn(usize, &mut HotScratch) + Sync),
) -> f64 {
    let t0 = Instant::now();
    let total: usize = std::thread::scope(|s| {
        (0..threads)
            .map(|th| {
                s.spawn(move || {
                    let mut st = graph.scratch();
                    let mut n = 0;
                    while t0.elapsed().as_secs_f64() < seconds {
                        f((th * 131 + n) % nq, &mut st);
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: g46_real DATA_DIR")?;
    let dir = Path::new(&dir);
    let (corpus, rows) = Corpus::open(&dir.join("corpus.f16"))?;
    let dims = corpus.dims;
    let queries = data::Matrix::load(&dir.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth: Vec<Vec<u32>> =
        data::Matrix::load(&dir.join("truth.npy"), "<i4", 4, usize::MAX)?.truth();
    let threads: usize = env("THREADS", 10);
    let seconds: f64 = env("SECONDS", 3.);
    let rounds: usize = env("ROUNDS", 3);
    let targets: Vec<f64> = std::env::var("TARGETS")
        .unwrap_or("0.965,0.975".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let nq = queries.len();
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();

    let t = Instant::now();
    let mut builder = HotGraphBuilder::new(dims, rows)?;
    let mut buf = Vec::new();
    for first in (0..rows).step_by(50_000) {
        let end = (first + 50_000).min(rows);
        corpus.bytes(first, end - first, &mut buf);
        let ids: Vec<u32> = (first as u32..end as u32).collect();
        builder.append(&ids, &buf, &|| false)?;
    }
    let append = t.elapsed().as_secs_f64();
    const RAMP: &[(f64, usize)] = &[(0., 32), (0.25, 64), (0.6, 96)];
    let arm = std::env::var("ARM").unwrap_or("control".into());
    let mut first = Pass::full(1., 96);
    match arm.as_str() {
        "control" => {}
        "ramp" => first.ramp = RAMP,
        "bits" => first.hamming = true,
        "rampbits" => {
            first.ramp = RAMP;
            first.hamming = true;
        }
        "mildbits" => {
            first.ramp = &[(0., 64), (0.3, 96)];
            first.hamming = true;
        }
        other => panic!("arm {other}"),
    }
    let plan = Plan {
        passes: vec![first, Pass::full(1.2, 24)],
    };
    let mut pass_one: Option<(HotGraph, f64)> = None;
    let started = Instant::now();
    let (graph, profiles) = pool.install(|| {
        builder.finish_staged(
            &plan,
            |g| {
                pass_one = Some((g, started.elapsed().as_secs_f64()));
                Ok(())
            },
            &|| false,
        )
    })?;
    println!(
        "ARM {arm}: built {rows} rows: append {append:.1}s, finish {:.1}s (pass walls {:?}), resident {:.0} MB",
        t.elapsed().as_secs_f64() - append,
        profiles
            .iter()
            .map(|p| (p.wall * 10.).round() / 10.)
            .collect::<Vec<_>>(),
        graph.resident_bytes() as f64 / 1e6
    );
    let eval = |label: &str, graph: &HotGraph| -> Result<(), Box<dyn std::error::Error>> {
        println!("\n=== ARM {arm} / {label} ===");
        // Candidate rows of every query at an ef, with the exact rerank read from the file.
        let recall = |ef: usize| -> f64 {
            let found: usize = pool.install(|| {
                (0..nq)
                    .into_par_iter()
                    .map_init(
                        || (graph.scratch(), Vec::new()),
                        |(s, buf), i| {
                            let rows = graph
                                .candidates_with_norms(&queries[i], ef, 30, None, s)
                                .unwrap()
                                .0;
                            let mut hits: Vec<(f32, u32)> = rows
                                .iter()
                                .map(|&(r, _)| {
                                    corpus.bytes(r as usize, 1, buf);
                                    let (mut d, mut n) = (0f32, 0f32);
                                    for (b, x) in buf.as_chunks::<2>().0.iter().zip(&normalized[i])
                                    {
                                        let v = f16::from_le_bytes(*b).to_f32();
                                        d += v * x;
                                        n += v * v;
                                    }
                                    (1. - d / n.sqrt(), r)
                                })
                                .collect();
                            hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                            hits.truncate(10);
                            hits.iter().filter(|h| truth[i].contains(&h.1)).count()
                        },
                    )
                    .sum()
            });
            found as f64 / (nq * 10) as f64
        };
        println!("\n| ef | recall@10 |\n|---:|---:|");
        for ef in [40, 64, 100, 150] {
            println!("| {ef} | {:.4} |", recall(ef));
        }
        for &target in &targets {
            let (mut lo, mut hi) = (30usize, 400usize);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if recall(mid) >= target {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            let ef = lo;
            let r = recall(ef);
            // Gather the rerank rows this ef can need, then time rotation + walk + rerank.
            let mut index: HashMap<u32, usize> = HashMap::new();
            let mut values: Vec<f16> = Vec::new();
            let mut inv: Vec<f32> = Vec::new();
            let mut s = graph.scratch();
            let mut buf = Vec::new();
            for q in &queries {
                for (r, _) in graph.candidates_with_norms(q, ef, 30, None, &mut s)?.0 {
                    index.entry(r).or_insert_with(|| {
                        corpus.bytes(r as usize, 1, &mut buf);
                        let v: Vec<f16> = buf
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| f16::from_le_bytes(*b))
                            .collect();
                        inv.push(
                            1. / v
                                .iter()
                                .map(|x| x.to_f32() * x.to_f32())
                                .sum::<f32>()
                                .sqrt(),
                        );
                        values.extend(v);
                        inv.len() - 1
                    });
                }
            }
            let mut runs = Vec::new();
            for _ in 0..rounds {
                runs.push(throughput(threads, seconds, nq, &graph, &|i, st| {
                    let rows = graph
                        .candidates_with_norms(&queries[i], ef, 30, None, st)
                        .unwrap()
                        .0;
                    let mut h: Vec<(f32, u32)> = rows
                        .iter()
                        .map(|&(r, _)| {
                            let k = index[&r];
                            let v = &values[k * dims..(k + 1) * dims];
                            let d: f32 = v
                                .iter()
                                .zip(&normalized[i])
                                .map(|(a, b)| a.to_f32() * b)
                                .sum();
                            (1. - d * inv[k], r)
                        })
                        .collect();
                    h.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    h.truncate(10);
                    std::hint::black_box(h);
                }));
            }
            runs.sort_by(|a, b| a.total_cmp(b));
            println!(
                "\ntarget {target}: ef {ef}, recall {r:.4}, full in-process q/s median {:.0} (runs {:?})",
                runs[runs.len() / 2],
                runs.iter().map(|x| x.round() as u64).collect::<Vec<_>>()
            );
        }
        Ok(())
    };
    if let Some((g, secs)) = &pass_one {
        println!("pass-one graph ready {secs:.1}s after finish started");
        eval("pass one", g)?;
    }
    eval("final", &graph)
}
