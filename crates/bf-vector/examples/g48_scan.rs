//! Round G48 kill test: `HotGraph::scan` with and without the 128-bit prefix screen on the full
//! NQ corpus, in process. Random and correlated (one contiguous id range) masks of 1, 5, 10, and
//! 12.5 percent; recall@10 against the exact filtered top 10 after an exact f16 rerank of the
//! scan's rows; q/s from 10 serial scans in flight (the 16-client shape) and the latency of one
//! parallel scan (the one-client shape).
//! Usage: g48_scan DATA_DIR. Env: THREADS (10), SECONDS (3), ROUNDS (3), QUERIES (200),
//! SHARES ("0,0.1,0.15,0.25"), MASKS ("0.01,0.05,0.1,0.125").
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{HotGraph, HotGraphBuilder};
use half::f16;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::{fs::File, os::unix::fs::FileExt, path::Path, time::Instant};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}
fn list(k: &str, d: &str) -> Vec<f64> {
    std::env::var(k)
        .unwrap_or(d.into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect()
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

fn mask(kind: &str, share: f64, rows: usize) -> RoaringBitmap {
    let n = (rows as f64 * share) as usize;
    if kind == "corr" {
        let start = rows / 3;
        return (start as u32..(start + n) as u32).collect();
    }
    // Random rows: a fixed hash of the row against the share.
    (0..rows as u32)
        .filter(|r| {
            let mut x = u64::from(*r).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
            x ^= x >> 29;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 32;
            (x >> 11) as f64 / (1u64 << 53) as f64 <= share
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: g48_scan DATA_DIR")?;
    let dir = Path::new(&dir);
    let (corpus, rows) = Corpus::open(&dir.join("corpus.f16"))?;
    let dims = corpus.dims;
    let threads: usize = env("THREADS", 10);
    let seconds: f64 = env("SECONDS", 3.);
    let rounds: usize = env("ROUNDS", 3);
    let nq: usize = env("QUERIES", 200);
    let shares = list("SHARES", "0,0.1,0.15,0.25");
    let widths = list("MASKS", "0.01,0.05,0.1,0.125");
    let mut queries = data::Matrix::load(&dir.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    queries.truncate(nq);
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;

    let t = Instant::now();
    let mut builder = HotGraphBuilder::new(dims, rows)?;
    let mut buf = Vec::new();
    for first in (0..rows).step_by(50_000) {
        let end = (first + 50_000).min(rows);
        corpus.bytes(first, end - first, &mut buf);
        let ids: Vec<u32> = (first as u32..end as u32).collect();
        builder.append(&ids, &buf, &|| false)?;
    }
    let graph: HotGraph = pool.install(|| builder.finish(&|| false))?;
    println!(
        "built {rows} rows in {:.0}s, resident {:.0} MB",
        t.elapsed().as_secs_f64(),
        graph.resident_bytes() as f64 / 1e6
    );

    // Masks and their exact filtered truth, from one streaming pass over the corpus.
    let mut masks: Vec<(String, RoaringBitmap)> = Vec::new();
    for kind in ["rand", "corr"] {
        for &w in &widths {
            masks.push((format!("{kind}-{}", w * 100.), mask(kind, w, rows)));
        }
    }
    let mut tops: Vec<Vec<Vec<(f32, u32)>>> = vec![vec![Vec::new(); nq]; masks.len()];
    let t = Instant::now();
    for first in (0..rows).step_by(50_000) {
        let end = (first + 50_000).min(rows);
        corpus.bytes(first, end - first, &mut buf);
        let block: Vec<f32> = pool.install(|| {
            buf.par_chunks_exact(dims * 2)
                .flat_map_iter(|row| {
                    let v: Vec<f32> = row
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f16::from_le_bytes(*b).to_f32())
                        .collect();
                    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    v.into_iter().map(move |x| x / n)
                })
                .collect()
        });
        for (m, (_, mask)) in masks.iter().enumerate() {
            let ids: Vec<u32> = mask.range(first as u32..end as u32).collect();
            if ids.is_empty() {
                continue;
            }
            pool.install(|| {
                tops[m].par_iter_mut().enumerate().for_each(|(q, top)| {
                    let mut all: Vec<(f32, u32)> = ids
                        .iter()
                        .map(|&r| {
                            let v = &block[(r as usize - first) * dims..][..dims];
                            let d: f32 = v.iter().zip(&normalized[q]).map(|(a, b)| a * b).sum();
                            (1. - d, r)
                        })
                        .collect();
                    all.append(top);
                    if all.len() > 10 {
                        all.select_nth_unstable_by(9, |a, b| {
                            a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                        });
                        all.truncate(10);
                    }
                    *top = all;
                });
            });
        }
    }
    let truth: Vec<Vec<Vec<u32>>> = tops
        .into_iter()
        .map(|per| {
            per.into_iter()
                .map(|mut t| {
                    t.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    t.into_iter().map(|x| x.1).collect()
                })
                .collect()
        })
        .collect();
    println!("truth in {:.0}s", t.elapsed().as_secs_f64());

    let (count, keep) = (30usize, 6000usize);
    println!(
        "\n| mask | allowed | prefix share | recall@10 | scans/s, 10 serial (3 runs) | median | 1 parallel scan ms (p50) | rows kept stage 0 |"
    );
    println!("|---|---:|---:|---:|---|---:|---:|---|");
    for (m, (name, allowed)) in masks.iter().enumerate() {
        for &share in &shares {
            // Recall after the exact rerank of the scan's rows.
            let found: usize = pool.install(|| {
                (0..nq)
                    .into_par_iter()
                    .map_init(Vec::new, |buf, i| {
                        let rows = graph
                            .scan_prefix(&queries[i], count, keep, allowed, false, share)
                            .unwrap()
                            .0;
                        let mut hits: Vec<(f32, u32)> = rows
                            .iter()
                            .map(|&(r, _)| {
                                corpus.bytes(r as usize, 1, buf);
                                let (mut d, mut n) = (0f32, 0f32);
                                for (b, x) in buf.as_chunks::<2>().0.iter().zip(&normalized[i]) {
                                    let v = f16::from_le_bytes(*b).to_f32();
                                    d += v * x;
                                    n += v * v;
                                }
                                (1. - d / n.sqrt(), r)
                            })
                            .collect();
                        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                        hits.truncate(10);
                        hits.iter().filter(|h| truth[m][i].contains(&h.1)).count()
                    })
                    .sum()
            });
            let recall = found as f64 / (nq * 10) as f64;
            let mut runs = Vec::new();
            for _ in 0..rounds {
                let t0 = Instant::now();
                let total: usize = std::thread::scope(|s| {
                    (0..threads)
                        .map(|th| {
                            let (graph, queries) = (&graph, &queries);
                            s.spawn(move || {
                                let mut n = 0;
                                while t0.elapsed().as_secs_f64() < seconds {
                                    let q = &queries[(th * 131 + n) % nq];
                                    std::hint::black_box(
                                        graph.scan_prefix(q, count, keep, allowed, false, share),
                                    )
                                    .unwrap();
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
                runs.push(total as f64 / t0.elapsed().as_secs_f64());
            }
            let mut sorted = runs.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            // One scan at a time, split across the pool.
            let mut lat = Vec::new();
            for i in 0..40 {
                let t0 = Instant::now();
                pool.install(|| {
                    graph
                        .scan_prefix(&queries[i % nq], count, keep, allowed, true, share)
                        .unwrap()
                });
                lat.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            lat.sort_by(|a, b| a.total_cmp(b));
            println!(
                "| {name} | {} | {share} | {recall:.4} | {:?} | {:.0} | {:.2} | {} |",
                allowed.len(),
                runs.iter().map(|x| x.round() as u64).collect::<Vec<_>>(),
                sorted[sorted.len() / 2],
                lat[lat.len() / 2],
                (allowed.len() as f64 * share).ceil()
            );
        }
    }
    Ok(())
}
