//! Round WG1b: recall and speed of a stitched Euclidean walk over a hub and an appended delta,
//! against two separate walks. Data: SIFT1M (`sift_base.fvecs`, `sift_query.fvecs`,
//! `sift_groundtruth.ivecs`); the hub is the first HUB rows (default 900,000), and the delta the
//! rest, as rows appended after indexing. Usage: wg1b_stitch SIFT_DIR   Env: HUB, EF (200),
//! SHORT (30), THREADS (8), QUERIES (all).
use bf_vector::warm_graph::{HotGraph, HotGraphBuilder, HotScratch, Stitch};
use rayon::prelude::*;
use std::{path::Path, time::Instant};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}
fn fvecs(path: &Path) -> Vec<Vec<f32>> {
    let b = std::fs::read(path).unwrap();
    let dims = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
    b.chunks_exact(4 + dims * 4)
        .map(|r| {
            r[4..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x))
                .collect()
        })
        .collect()
}
fn ivecs(path: &Path) -> Vec<Vec<usize>> {
    let b = std::fs::read(path).unwrap();
    let dims = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
    b.chunks_exact(4 + dims * 4)
        .map(|r| {
            r[4..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| u32::from_le_bytes(*x) as usize)
                .collect()
        })
        .collect()
}
fn build(rows: &[Vec<f32>]) -> HotGraph {
    let dims = rows[0].len();
    let mut b = HotGraphBuilder::for_source(
        dims,
        rows.len(),
        bf_vector::Metric::EuclideanSquared,
        bf_vector::VectorType::F32,
    )
    .unwrap();
    for (n, chunk) in rows.chunks(50_000).enumerate() {
        let ids: Vec<u32> = (0..chunk.len() as u32)
            .map(|i| (n * 50_000) as u32 + i)
            .collect();
        let bytes: Vec<u8> = chunk
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        b.append(&ids, &bytes, &|| false).unwrap();
    }
    b.finish(&|| false).unwrap()
}
fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}
fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: wg1b_stitch SIFT_DIR");
    let dir = Path::new(&dir);
    let base = fvecs(&dir.join("sift_base.fvecs"));
    let mut queries = fvecs(&dir.join("sift_query.fvecs"));
    let mut truth = ivecs(&dir.join("sift_groundtruth.ivecs"));
    let q: usize = env("QUERIES", queries.len());
    queries.truncate(q);
    truth.truncate(q);
    let hub_rows: usize = env("HUB", 900_000);
    let (ef, short): (usize, usize) = (env("EF", 200), env("SHORT", 30));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(env("THREADS", 8))
        .build()
        .unwrap();
    let t = Instant::now();
    let (hub, delta) = pool.install(|| (build(&base[..hub_rows]), build(&base[hub_rows..])));
    eprintln!(
        "built {} + {} rows in {:.0}s",
        hub_rows,
        base.len() - hub_rows,
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let stitched = pool.install(|| Stitch::new(&[&hub, &delta], &|| false));
    let stitch = match stitched {
        Ok((s, stats)) => {
            eprintln!(
                "stitched in {:.1}s ({} down links)",
                t.elapsed().as_secs_f64(),
                stats.down_links
            );
            Some(s)
        }
        Err(e) => {
            eprintln!("stitch refused: {e}");
            None
        }
    };
    let graphs = [&hub, &delta];
    let external = |tier: usize, row: u32| {
        if tier == 0 {
            row as usize
        } else {
            hub_rows + row as usize
        }
    };
    let rerank = |i: usize, cands: Vec<usize>| -> Vec<usize> {
        let mut hits: Vec<(f32, usize)> = cands
            .into_iter()
            .map(|id| (l2(&queries[i], &base[id]), id))
            .collect();
        hits.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        hits.dedup_by_key(|h| h.1);
        hits.truncate(10);
        hits.into_iter().map(|h| h.1).collect()
    };
    let report = |label: &str, found: Vec<Vec<usize>>, seconds: f64| {
        let (mut new, mut new_total, mut all, mut total) = (0, 0, 0, 0);
        for (got, want) in found.iter().zip(&truth) {
            for t in want.iter().take(10) {
                let hit = usize::from(got.contains(t));
                all += hit;
                total += 1;
                if *t >= hub_rows {
                    new += hit;
                    new_total += 1;
                }
            }
        }
        println!(
            "{label:<14} recall@10 new rows {:.4} ({new_total} truth rows), all {:.4}, {:.0} q/s",
            new as f64 / new_total.max(1) as f64,
            all as f64 / total as f64,
            queries.len() as f64 / seconds
        );
    };
    for pass in 0..2 {
        println!("pass {pass}");
        let t = Instant::now();
        let found: Vec<Vec<usize>> = pool.install(|| {
            (0..queries.len())
                .into_par_iter()
                .map_init(
                    || (hub.scratch(), delta.scratch()),
                    |(sa, sb): &mut (HotScratch, HotScratch), i| {
                        let (a, _) = hub
                            .candidates_with_norms(&queries[i], ef, short, None, sa)
                            .unwrap();
                        let (b, _) = delta
                            .candidates_with_norms(&queries[i], ef, short, None, sb)
                            .unwrap();
                        let cands = a
                            .iter()
                            .map(|c| external(0, c.0))
                            .chain(b.iter().map(|c| external(1, c.0)));
                        rerank(i, cands.collect())
                    },
                )
                .collect()
        });
        report("two walks", found, t.elapsed().as_secs_f64());
        if let Some(stitch) = &stitch {
            let t = Instant::now();
            let found: Vec<Vec<usize>> = pool.install(|| {
                (0..queries.len())
                    .into_par_iter()
                    .map_init(
                        || stitch.scratch(&graphs),
                        |scratch, i| {
                            let (c, _) = stitch
                                .candidates_with_norms(
                                    &graphs,
                                    &queries[i],
                                    ef,
                                    short,
                                    &[None, None],
                                    scratch,
                                )
                                .unwrap();
                            rerank(i, c.iter().map(|c| external(c.0, c.1)).collect())
                        },
                    )
                    .collect()
            });
            report("stitched walk", found, t.elapsed().as_secs_f64());
        }
    }
}
