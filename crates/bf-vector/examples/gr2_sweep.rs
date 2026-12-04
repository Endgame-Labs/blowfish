//! Round GR2: can the warm graph's query-side gap be closed by steering the walk with a shifted
//! query (navigation only; the exact rerank always uses the original query), or by query-aware
//! edges in the spare link slots? Builds the production graph in process, splits the NQ queries
//! 50/50 (even indices fit, odd indices are held out), and sweeps `ef` on the held-out half.
//! Usage: gr2_sweep DATA CORPUS_NPY TRUTH_NPY [--workers N] [--nav] [--edges] [--passes N]
//!   --nav    shifted-query navigation modes (mean residual, scaled residual, rank-r, corpus-only)
//!   --edges  query-aware edges from the fit queries' exact neighbors (clique, projected)
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{HotGraph, HotGraphBuilder, HotScratch, Plan};
use numkong::Dot;
use rayon::prelude::*;
use std::{fs::File, io::Read, os::unix::fs::FileExt, path::Path, time::Instant};

type NavFn<'a> = Box<dyn Fn(&[f32]) -> Vec<f32> + 'a>;

fn unit(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
}

/// Mean exact-neighbor direction of a query: the normalized mean of its top-k rows.
fn mean_neighbor(exact: &data::Vectors, ids: &[u32]) -> Vec<f32> {
    let mut m = vec![0f32; exact.dims];
    for &t in ids {
        for (a, b) in m.iter_mut().zip(exact.normalized(t)) {
            *a += b;
        }
    }
    unit(&mut m);
    m
}

/// Reduced-rank regression of residuals R (n x d) on centered queries Q0 (n x d): the top-`r`
/// directions of the cross-covariance by block power iteration, then a ridge fit in that basis.
/// Returns (U: r x d, B: r x d), so the learned shift of a centered query x is `(x U^T) B`.
fn low_rank(q0: &[Vec<f32>], r0: &[Vec<f32>], rank: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let (n, d) = (q0.len(), q0[0].len());
    // C = Q0^T R0 (d x d), as rows.
    let c: Vec<Vec<f32>> = (0..d)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0f32; d];
            for k in 0..n {
                let a = q0[k][i];
                for (o, b) in row.iter_mut().zip(&r0[k]) {
                    *o += a * b;
                }
            }
            row
        })
        .collect();
    // Block power on C C^T with Gram-Schmidt each round (left singular vectors).
    let mut u: Vec<Vec<f32>> = (0..rank)
        .map(|j| {
            (0..d)
                .map(|i| (((i * 31 + j * 17 + 7) % 97) as f32 - 48.) / 48.)
                .collect()
        })
        .collect();
    for _ in 0..30 {
        for x in u.iter_mut() {
            // y = C (C^T x)
            let mut t = vec![0f32; d];
            for (i, row) in c.iter().enumerate() {
                for (o, b) in t.iter_mut().zip(row) {
                    *o += x[i] * b;
                }
            }
            *x = c
                .iter()
                .map(|row| row.iter().zip(&t).map(|(a, b)| a * b).sum())
                .collect();
        }
        for j in 0..rank {
            for k in 0..j {
                let p: f32 = u[j].iter().zip(&u[k]).map(|(a, b)| a * b).sum();
                let uk = u[k].clone();
                u[j].iter_mut().zip(uk).for_each(|(a, b)| *a -= p * b);
            }
            unit(&mut u[j]);
        }
    }
    // Ridge in the basis: B = (Z^T Z + lam I)^-1 Z^T R0 with Z = Q0 U^T.
    let z: Vec<Vec<f32>> = q0
        .iter()
        .map(|x| {
            u.iter()
                .map(|uj| uj.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        })
        .collect();
    let mut a = vec![vec![0f64; rank]; rank];
    for zk in &z {
        for i in 0..rank {
            for j in 0..rank {
                a[i][j] += (zk[i] * zk[j]) as f64;
            }
        }
    }
    let lam = 0.1 * (0..rank).map(|i| a[i][i]).sum::<f64>() / rank as f64;
    (0..rank).for_each(|i| a[i][i] += lam);
    // rhs: r x d
    let mut rhs = vec![vec![0f64; d]; rank];
    for (zk, rk) in z.iter().zip(r0) {
        for i in 0..rank {
            for (o, b) in rhs[i].iter_mut().zip(rk) {
                *o += (zk[i] * b) as f64;
            }
        }
    }
    // Gauss-Jordan on [a | rhs].
    for col in 0..rank {
        let piv = (col..rank)
            .max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
            .unwrap();
        a.swap(col, piv);
        rhs.swap(col, piv);
        let p = a[col][col];
        a[col].iter_mut().for_each(|x| *x /= p);
        rhs[col].iter_mut().for_each(|x| *x /= p);
        for row in 0..rank {
            if row != col {
                let f = a[row][col];
                if f != 0. {
                    for j in 0..rank {
                        let v = a[col][j];
                        a[row][j] -= f * v;
                    }
                    let rc = rhs[col].clone();
                    rhs[row].iter_mut().zip(rc).for_each(|(x, y)| *x -= f * y);
                }
            }
        }
    }
    let b = rhs
        .into_iter()
        .map(|r| r.into_iter().map(|x| x as f32).collect())
        .collect();
    (u, b)
}

struct Point {
    ef: usize,
    recall: f64,
    nav_us: f64,
    rr_us: f64,
}

/// Recall@10 and best-of-`passes` single-thread walk and rerank CPU at each `ef`, over `idx`.
/// The walk uses `nav(q)`; the rerank uses the original query.
#[allow(clippy::too_many_arguments)]
fn sweep(
    graph: &HotGraph,
    exact: &data::Vectors,
    queries: &[Vec<f32>],
    truth: &[Vec<u32>],
    idx: &[usize],
    nav: &dyn Fn(&[f32]) -> Vec<f32>,
    efs: &[usize],
    passes: usize,
) -> Vec<Point> {
    let mut out = Vec::new();
    for &ef in efs {
        let mut scratch: HotScratch = graph.scratch();
        let (mut best_nav, mut best_rr) = (f64::MAX, f64::MAX);
        let mut found = 0;
        for pass in 0..passes {
            let (mut tn, mut tr) = (0f64, 0f64);
            let mut f = 0;
            for &i in idx {
                let qv = &queries[i];
                let t = Instant::now();
                let nq = nav(qv);
                let (ids, _) = graph.candidates(&nq, ef, 30, None, &mut scratch).unwrap();
                tn += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let q = data::normalized(qv);
                let mut hits = ids
                    .into_iter()
                    .map(|id| (id, exact.rerank(&q, id)))
                    .collect::<Vec<_>>();
                hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                hits.truncate(10);
                tr += t.elapsed().as_secs_f64();
                if pass == 0 {
                    f += hits.iter().filter(|h| truth[i].contains(&h.0)).count();
                }
            }
            best_nav = best_nav.min(tn);
            best_rr = best_rr.min(tr);
            if pass == 0 {
                found = f;
            }
        }
        let n = idx.len() as f64;
        out.push(Point {
            ef,
            recall: found as f64 / (n * 10.),
            nav_us: best_nav / n * 1e6,
            rr_us: best_rr / n * 1e6,
        });
    }
    out
}

fn report(label: &str, pts: &[Point]) {
    println!("\n[{label}] ef recall10 nav_us rerank_us total_us");
    for p in pts {
        println!(
            "{} {:.5} {:.1} {:.1} {:.1}",
            p.ef,
            p.recall,
            p.nav_us,
            p.rr_us,
            p.nav_us + p.rr_us
        );
    }
    let mut line = format!("MATCHED {label}:");
    for target in [0.95, 0.97, 0.99] {
        match pts
            .windows(2)
            .find(|w| w[0].recall < target && w[1].recall >= target)
        {
            Some(w) => {
                let f = (target - w[0].recall) / (w[1].recall - w[0].recall);
                let ef = w[0].ef as f64 + f * (w[1].ef - w[0].ef) as f64;
                let us = (w[0].nav_us + w[0].rr_us) * (1. - f) + (w[1].nav_us + w[1].rr_us) * f;
                line += &format!(" {target}: ef={ef:.0} us={us:.0};");
            }
            None => line += &format!(" {target}: outside;"),
        }
    }
    println!("{line}");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 4 {
        return Err("usage: gr2_sweep DATA CORPUS_NPY TRUTH_NPY [--workers N] [--nav] [--edges] [--passes N]".into());
    }
    let flag = |name: &str| args.iter().position(|a| a == name);
    let value = |name: &str| flag(name).and_then(|i| args.get(i + 1)).cloned();
    let workers: usize = value("--workers").map_or(Ok(8), |s| s.parse())?;
    let passes: usize = value("--passes").map_or(Ok(3), |s| s.parse())?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let dir = Path::new(&args[1]);
    let corpus = File::open(&args[2])?;
    // Raw little-endian f16 rows (the fixture's corpus.f16, 1,024 dimensions), or an NPY file.
    let (offset, count, dims) = if args[2].ends_with(".f16") {
        let dims: usize = value("--dims").map_or(Ok(1024), |s| s.parse())?;
        (0, corpus.metadata()?.len() as usize / (2 * dims), dims)
    } else {
        let mut prefix = [0; 12];
        (&corpus).read_exact(&mut prefix)?;
        let offset = match prefix[6] {
            1 => 10 + u16::from_le_bytes(prefix[8..10].try_into()?) as u64,
            2 | 3 => 12 + u32::from_le_bytes(prefix[8..12].try_into()?) as u64,
            _ => return Err("unsupported NPY".into()),
        };
        let mut head = vec![0; offset as usize];
        corpus.read_exact_at(&mut head, 0)?;
        let head = String::from_utf8_lossy(&head).to_string();
        let shape = head
            .split("'shape': (")
            .nth(1)
            .and_then(|s| s.split(')').next())
            .ok_or("shape")?
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()?;
        (offset, shape[0], shape[1])
    };
    let mut values = vec![half::f16::ZERO; count * dims];
    // SAFETY: f16 admits every bit pattern and the byte length spans the allocation exactly.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), values.len() * 2)
    };
    corpus.read_exact_at(bytes, offset)?;
    let bytes: &[u8] = bytes;
    let start = Instant::now();
    let mut builder = HotGraphBuilder::new(dims, count)?;
    for (part, chunk) in bytes.chunks(8192 * dims * 2).enumerate() {
        let n = chunk.len() / (dims * 2);
        let ids = (0..n).map(|i| (part * 8192 + i) as u32).collect::<Vec<_>>();
        builder.append(&ids, chunk, &|| false)?;
    }
    let (mut graph, _) = pool.install(|| builder.finish_with(&Plan::production(), &|| false))?;
    let ph = graph.phases();
    println!(
        "built rows={} dims={dims} workers={workers} seconds={:.1} (pass1 {:.1} pass2 {:.1}) resident_bytes={}",
        graph.len(),
        start.elapsed().as_secs_f64(),
        ph.pass1,
        ph.pass2,
        graph.resident_bytes()
    );
    let inv_norms: Vec<f32> = values
        .par_chunks_exact(dims)
        .map(|v| {
            // SAFETY: both are transparent IEEE binary16 wrappers.
            let v =
                unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<numkong::f16>(), v.len()) };
            1. / numkong::f16::dot(v, v).unwrap().sqrt()
        })
        .collect();
    let exact = data::Vectors {
        dims,
        values,
        inv_norms,
    };
    let queries = data::Matrix::load(&dir.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth = data::Matrix::load(Path::new(&args[3]), "<i4", 4, usize::MAX)?.truth();
    let nq = queries.len();
    let fit: Vec<usize> = (0..nq).step_by(2).collect();
    let held: Vec<usize> = (1..nq).step_by(2).collect();
    println!(
        "queries {nq}: fit {} (even), held out {} (odd)",
        fit.len(),
        held.len()
    );
    let efs = [32usize, 40, 48, 56, 64, 80, 96, 128, 160, 200, 256, 363];
    let qn: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();

    let identity: NavFn = Box::new(|q: &[f32]| q.to_vec());
    let base = sweep(
        &graph, &exact, &queries, &truth, &held, &*identity, &efs, passes,
    );
    report("production, held out", &base);

    if flag("--nav").is_some() {
        // Fit: residual of each fit query to the mean direction of its exact top-10.
        let resid: Vec<Vec<f32>> = fit
            .iter()
            .map(|&i| {
                let m = mean_neighbor(&exact, &truth[i]);
                m.iter().zip(&qn[i]).map(|(a, b)| a - b).collect()
            })
            .collect();
        let mut delta = vec![0f32; dims];
        for r in &resid {
            delta.iter_mut().zip(r).for_each(|(a, b)| *a += b);
        }
        delta.iter_mut().for_each(|x| *x /= resid.len() as f32);
        let dn = delta.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mean_cos = fit
            .iter()
            .map(|&i| {
                let m = mean_neighbor(&exact, &truth[i]);
                m.iter().zip(&qn[i]).map(|(a, b)| a * b).sum::<f32>() as f64
            })
            .sum::<f64>()
            / fit.len() as f64;
        println!(
            "\nfit: |delta|={dn:.4} (unit vectors), mean cos(q, mean top-10 direction)={mean_cos:.4}"
        );
        let mut modes: Vec<(String, NavFn)> = Vec::new();
        for alpha in [0.5f32, 1.0, 1.5, 2.0] {
            let d = delta.clone();
            modes.push((
                format!("shift alpha={alpha}"),
                Box::new(move |q: &[f32]| {
                    let mut v = data::normalized(q);
                    v.iter_mut().zip(&d).for_each(|(a, b)| *a += alpha * b);
                    unit(&mut v);
                    v
                }),
            ));
        }
        // Rank-r map on top of the shift.
        let mu: Vec<f32> = (0..dims)
            .map(|j| fit.iter().map(|&i| qn[i][j]).sum::<f32>() / fit.len() as f32)
            .collect();
        let q0: Vec<Vec<f32>> = fit
            .iter()
            .map(|&i| qn[i].iter().zip(&mu).map(|(a, b)| a - b).collect())
            .collect();
        let r0: Vec<Vec<f32>> = resid
            .iter()
            .map(|r| r.iter().zip(&delta).map(|(a, b)| a - b).collect())
            .collect();
        {
            let rank = 16usize;
            let (u, b) = pool.install(|| low_rank(&q0, &r0, rank));
            let (d, mu2) = (delta.clone(), mu.clone());
            modes.push((
                format!("shift+rank{rank}"),
                Box::new(move |q: &[f32]| {
                    let mut v = data::normalized(q);
                    let x: Vec<f32> = v.iter().zip(&mu2).map(|(a, b)| a - b).collect();
                    let z: Vec<f32> = u
                        .iter()
                        .map(|uj| uj.iter().zip(&x).map(|(a, b)| a * b).sum())
                        .collect();
                    for j in 0..v.len() {
                        let mut s = d[j];
                        for (zi, bi) in z.iter().zip(&b) {
                            s += zi * bi[j];
                        }
                        v[j] += s;
                    }
                    unit(&mut v);
                    v
                }),
            ));
        }
        // Corpus-only: rows as queries, no query log. Residual from a row to the mean direction of
        // its neighbors (the row itself excluded), from a graph walk plus exact rerank.
        {
            let picks: Vec<u32> = (0..1000)
                .map(|i| ((i * 2654 + 11) % graph.len()) as u32)
                .collect();
            let mut scratch = graph.scratch();
            let mut cd = vec![0f32; dims];
            for &p in &picks {
                let q = exact.normalized(p);
                let (ids, _) = graph.candidates(&q, 96, 31, None, &mut scratch)?;
                let mut hits: Vec<(u32, f32)> = ids
                    .into_iter()
                    .filter(|&id| id != p)
                    .map(|id| (id, exact.rerank(&q, id)))
                    .collect();
                hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
                let top: Vec<u32> = hits.iter().take(10).map(|h| h.0).collect();
                let m = mean_neighbor(&exact, &top);
                cd.iter_mut()
                    .zip(m.iter().zip(&q))
                    .for_each(|(a, (b, c))| *a += b - c);
            }
            cd.iter_mut().for_each(|x| *x /= picks.len() as f32);
            let cn = cd.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cos_dd: f32 = cd.iter().zip(&delta).map(|(a, b)| a * b).sum::<f32>() / (cn * dn);
            println!(
                "corpus-only delta: |delta|={cn:.4}, cos with the query-fit delta={cos_dd:.3}"
            );
            for alpha in [1.0f32, 2.0] {
                let d = cd.clone();
                modes.push((
                    format!("corpus-only shift alpha={alpha}"),
                    Box::new(move |q: &[f32]| {
                        let mut v = data::normalized(q);
                        v.iter_mut().zip(&d).for_each(|(a, b)| *a += alpha * b);
                        unit(&mut v);
                        v
                    }),
                ));
            }
        }
        for (name, nav) in &modes {
            let pts = sweep(
                &graph, &exact, &queries, &truth, &held, &**nav, &efs, passes,
            );
            report(&format!("{name}, held out"), &pts);
        }
        // Symmetric control: corpus rows as queries, best shift must not hurt them.
        let sym: Vec<u32> = (0..300)
            .map(|i| ((i * 5347 + 17) % graph.len()) as u32)
            .collect();
        let truths: Vec<Vec<u32>> = pool.install(|| {
            sym.par_iter()
                .map(|&d| {
                    let mut all = (0..graph.len() as u32)
                        .filter(|&j| j != d)
                        .map(|j| (exact.between(d, j), j))
                        .collect::<Vec<_>>();
                    all.select_nth_unstable_by(10, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    all.truncate(10);
                    all.into_iter().map(|x| x.1).collect()
                })
                .collect()
        });
        println!(
            "\nsymmetric control (300 corpus rows as queries): ef recall10 for plain and shift alpha=1"
        );
        let d1 = delta.clone();
        let mut scratch = graph.scratch();
        for ef in [32usize, 64, 128, 200] {
            let mut r = [0usize; 2];
            for (k, &p) in sym.iter().enumerate() {
                let q = exact.normalized(p);
                for (m, nq) in [q.clone(), {
                    let mut v = q.clone();
                    v.iter_mut().zip(&d1).for_each(|(a, b)| *a += b);
                    unit(&mut v);
                    v
                }]
                .iter()
                .enumerate()
                {
                    let (ids, _) = graph.candidates(nq, ef, 31, None, &mut scratch)?;
                    let mut hits: Vec<(u32, f32)> = ids
                        .into_iter()
                        .filter(|&id| id != p)
                        .take(30)
                        .map(|id| (id, exact.rerank(&q, id)))
                        .collect();
                    hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
                    hits.truncate(10);
                    r[m] += hits.iter().filter(|h| truths[k].contains(&h.0)).count();
                }
            }
            println!("{ef} {:.4} {:.4}", r[0] as f64 / 3000., r[1] as f64 / 3000.);
        }
    }

    if flag("--edges").is_some() {
        let rss0 = graph.resident_bytes();
        // (a) clique: each fit query's exact top-10 linked to each other, both directions.
        // (b) projected: the nodes the production walk ranks nearest the query (beam top 5) link to
        // each true neighbor the walk missed at ef 64.
        let mut scratch = graph.scratch();
        let mut clique = Vec::new();
        let mut proj = Vec::new();
        for &i in &fit {
            let t = &truth[i];
            for &a in t {
                for &b in t {
                    if a != b {
                        clique.push((a, b));
                    }
                }
            }
            let w = graph.diag_walk(&queries[i], 64, &mut scratch)?;
            let found: Vec<u32> = w.beam.iter().take(10).map(|h| h.0).collect();
            for &m in t {
                if !w.beam.iter().take(30).any(|h| h.0 == m) {
                    for &(src, _) in w.beam.iter().take(5) {
                        proj.push((src, m));
                    }
                }
            }
            let _ = found;
        }
        let t = Instant::now();
        let added = graph.diag_add_links(&clique);
        println!(
            "\nclique edges: {} offered, {added} added in {:.2}s (resident {} -> {})",
            clique.len(),
            t.elapsed().as_secs_f64(),
            rss0,
            graph.resident_bytes()
        );
        let pts = sweep(
            &graph, &exact, &queries, &truth, &held, &*identity, &efs, passes,
        );
        report("clique edges (fit queries), held out", &pts);
        let fit_pts = sweep(
            &graph,
            &exact,
            &queries,
            &truth,
            &fit,
            &*identity,
            &efs[..6],
            1,
        );
        report(
            "clique edges, the fit queries themselves (sanity: edges were built from these)",
            &fit_pts,
        );
        let added = graph.diag_add_links(&proj);
        println!("projected edges: {} offered, {added} added", proj.len());
        let pts = sweep(
            &graph, &exact, &queries, &truth, &held, &*identity, &efs, passes,
        );
        report("clique + projected edges, held out", &pts);
    }
    Ok(())
}
