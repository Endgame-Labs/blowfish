//! Round G50: recall of the stitched walk against two separate walks, split by the kind of truth row, in process.
//! The store is the server A/B's: a base graph over every corpus row, and a delta graph over the last HALF rows
//! rewritten (same vectors, so their base twins are dead) and HALF new embeddings (the mean of two corpus rows,
//! `new_vectors.npy`, IDs from 3,000,000). The queries are `fresh-queries.npy` (each near a delta row) with the exact
//! truth `fresh-truth.npy`, and the standard queries with `truth-live.npy`.
//! Usage: g50_tiers DATA_DIR   Env: EFS ("53,60,67,75"), BRIDGES ("32:24,40:32"), SHORTS ("30"), THREADS (10), ROWS (all).
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::{
    RoaringBitmap,
    warm_graph::{HotGraph, HotGraphBuilder, HotScratch, Stitch},
};
use half::f16;
use rayon::prelude::*;
use std::{path::Path, time::Instant};

const NEW_BASE: i64 = 3_000_000;
fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}
fn build(bytes: &[u8], rows: usize, dims: usize) -> Result<HotGraph, bf_vector::Error> {
    let mut b = HotGraphBuilder::new(dims, rows)?;
    for first in (0..rows).step_by(50_000) {
        let end = (first + 50_000).min(rows);
        let ids: Vec<u32> = (first as u32..end as u32).collect();
        b.append(&ids, &bytes[first * dims * 2..end * dims * 2], &|| false)?;
    }
    b.finish(&|| false)
}
/// The beam a delta tier of `rows` rows walked before this round (the engine's `tier_ef`).
fn tier_ef(rows: usize, ef: usize) -> usize {
    let share = (rows as f64 / 1_000_000.).min(1.).powf(0.25);
    ((ef as f64 * share).ceil() as usize).clamp(64.min(ef), ef)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: g50_tiers DATA_DIR")?;
    let dir = Path::new(&dir);
    let corpus = data::Matrix::load(&dir.join("corpus.f16"), "<f2", 2, env("ROWS", usize::MAX))?;
    let fresh = data::Matrix::load(&dir.join("new_vectors.npy"), "<f4", 4, usize::MAX)?;
    let (n, dims, half) = (corpus.rows, corpus.cols, fresh.rows);
    let queries =
        data::Matrix::load(&dir.join("fresh-queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth = {
        let m = data::Matrix::load(&dir.join("fresh-truth.npy"), "<i4", 4, usize::MAX)?;
        m.bytes
            .chunks_exact(m.cols * 4)
            .map(|r| {
                r.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes(*b) as i64)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let efs: Vec<usize> = std::env::var("EFS")
        .unwrap_or("53,60,67,75".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let variants: Vec<(usize, usize)> = std::env::var("BRIDGES")
        .unwrap_or("32:24,40:32".into())
        .split(',')
        .map(|x| {
            let (m, u) = x.split_once(':').unwrap();
            (m.parse().unwrap(), u.parse().unwrap())
        })
        .collect();
    let shorts: Vec<usize> = std::env::var("SHORTS")
        .unwrap_or("30".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(env("THREADS", 10))
        .build()?;
    // The delta's rows: the rewritten corpus rows, then the new embeddings (as f16, as the server stores them).
    let mut delta_bytes = Vec::with_capacity(2 * half * dims * 2);
    delta_bytes.extend_from_slice(&corpus.bytes[(n - half) * dims * 2..]);
    for x in fresh.bytes.chunks_exact(4) {
        delta_bytes.extend_from_slice(
            &f16::from_f32(f32::from_le_bytes(x.try_into().unwrap())).to_le_bytes(),
        );
    }
    let t = Instant::now();
    let (base, delta) = pool.install(|| {
        (
            build(&corpus.bytes, n, dims),
            build(&delta_bytes, 2 * half, dims),
        )
    });
    let (base, delta) = (base?, delta?);
    eprintln!(
        "built base {n} and delta {} in {:.0}s",
        2 * half,
        t.elapsed().as_secs_f64()
    );
    let external = |tier: usize, row: u32| -> i64 {
        if tier == 0 {
            i64::from(row)
        } else if (row as usize) < half {
            (n - half) as i64 + i64::from(row)
        } else {
            NEW_BASE + (row as usize - half) as i64
        }
    };
    let mut live = RoaringBitmap::new();
    live.insert_range(0..(n - half) as u32);
    let base_exact = data::Vectors::from_matrix(corpus);
    let delta_exact = data::Vectors::from_matrix(data::Matrix {
        rows: 2 * half,
        cols: dims,
        bytes: delta_bytes,
    });
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();
    let rerank = |i: usize, cands: &[(usize, u32)]| -> Vec<i64> {
        let mut hits: Vec<(f32, i64)> = cands
            .iter()
            .map(|&(tier, row)| {
                let d = if tier == 0 {
                    base_exact.rerank(&normalized[i], row)
                } else {
                    delta_exact.rerank(&normalized[i], row)
                };
                (d, external(tier, row))
            })
            .collect();
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        hits.dedup_by_key(|h| h.1);
        hits.truncate(10);
        hits.into_iter().map(|h| h.1).collect()
    };
    let report = |label: &str, ef: usize, found: Vec<Vec<i64>>, seconds: f64| {
        let mut slots = [[0usize; 2]; 3];
        for (got, want) in found.iter().zip(&truth) {
            for t in want.iter().take(10) {
                let kind = if *t >= NEW_BASE {
                    0
                } else if *t >= (n - half) as i64 {
                    1
                } else {
                    2
                };
                slots[kind][0] += usize::from(got.contains(t));
                slots[kind][1] += 1;
            }
        }
        let r = |k: usize| slots[k][0] as f64 / slots[k][1].max(1) as f64;
        let all = slots.iter().map(|s| s[0]).sum::<usize>() as f64
            / slots.iter().map(|s| s[1]).sum::<usize>() as f64;
        println!(
            "ef={ef:<3} {label:<22} recall={all:.4} new={:.4} ({}) rewritten={:.4} plain={:.4}  {:.0} q/s",
            r(0),
            slots[0][1],
            r(1),
            r(2),
            queries.len() as f64 / seconds
        );
    };
    for &ef in &efs {
        // Two separate walks, each tier's shortlist reranked (the plan before this round).
        let t = Instant::now();
        let found: Vec<Vec<i64>> = pool.install(|| {
            (0..queries.len())
                .into_par_iter()
                .map_init(
                    || (base.scratch(), delta.scratch()),
                    |(sb, sd): &mut (HotScratch, HotScratch), i| {
                        let (b, _) = base
                            .candidates_with_norms(&queries[i], ef, 30, Some(&live), sb)
                            .unwrap();
                        let (d, _) = delta
                            .candidates_with_norms(&queries[i], tier_ef(2 * half, ef), 30, None, sd)
                            .unwrap();
                        let cands: Vec<(usize, u32)> = b
                            .iter()
                            .map(|c| (0, c.0))
                            .chain(d.iter().map(|c| (1, c.0)))
                            .collect();
                        rerank(i, &cands)
                    },
                )
                .collect()
        });
        report("two walks", ef, found, t.elapsed().as_secs_f64());
        for &(m, up) in &variants {
            let (stitch, stats) =
                pool.install(|| Stitch::with_bridges(&[&base, &delta], m, up, &|| false))?;
            for &short in &shorts {
                let t = Instant::now();
                let found: Vec<Vec<i64>> = pool.install(|| {
                    (0..queries.len())
                        .into_par_iter()
                        .map_init(
                            || stitch.scratch(&[&base, &delta]),
                            |scratch, i| {
                                let (c, _) = stitch
                                    .candidates_with_norms(
                                        &[&base, &delta],
                                        &queries[i],
                                        ef,
                                        short,
                                        &[Some(&live), None],
                                        scratch,
                                    )
                                    .unwrap();
                                let cands: Vec<(usize, u32)> =
                                    c.iter().map(|c| (c.0, c.1)).collect();
                                rerank(i, &cands)
                            },
                        )
                        .collect()
                });
                report(
                    &format!("stitched m{m} cap{up} s{short}"),
                    ef,
                    found,
                    t.elapsed().as_secs_f64(),
                );
            }
            if ef == efs[0] {
                eprintln!(
                    "  (m {m}: {} down links, {:.1}s to build)",
                    stats.down_links, stats.seconds
                );
            }
        }
    }
    Ok(())
}
