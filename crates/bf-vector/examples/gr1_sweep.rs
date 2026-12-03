//! Round GR1: why the warm graph misses true neighbors, and what a build change buys.
//! Builds the graph in process from a corpus file, then (`diag`) classifies every missed true
//! neighbor at each `ef` and prints the in-degree distribution, and (`sweep`) measures recall@10,
//! single-thread CPU, and 8-thread throughput over `ef`. Paired builds differ only in `--plan`.
//! Usage: gr1_sweep DATA CORPUS_NPY TRUTH_NPY [--plan NAME] [--workers N] [--diag EF,EF] [--sweep]
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{Bridge, HotGraph, HotGraphBuilder, Pass, Plan, Reciprocate};
use numkong::Dot;
use rayon::prelude::*;
use std::{fs::File, io::Read, os::unix::fs::FileExt, path::Path, time::Instant};

/// A plan is `production` with each `+`-joined edit applied in order:
/// `recip-N-C` (after the last pass, reverse edges into spare slots of nodes with in-degree below N,
/// `all` for every node, at most C per list), `beam2-B` (second pass at beam B), `fill-B` (a third
/// pass that fills spare slots from a beam-B walk), and `bridge-S-M-K-B` (a third pass: sigma S/100,
/// M in-edges per point after skipping the K nearest, from a beam-B walk toward the perturbed point).
fn plan_named(name: &str) -> Result<Plan, Box<dyn std::error::Error>> {
    let mut p = Plan::production();
    for edit in name.split('+').filter(|e| *e != "production") {
        let f = edit.split('-').collect::<Vec<_>>();
        match f[0] {
            "recip" => {
                p.reciprocate = Some(Reciprocate {
                    below: if f[1] == "all" {
                        u32::MAX
                    } else {
                        f[1].parse()?
                    },
                    cap: f[2].parse()?,
                })
            }
            "fill" => {
                let mut pass = Pass::full(1., f[1].parse()?);
                pass.fill = true;
                p.passes.push(pass);
            }
            "bridge" => {
                let mut pass = Pass::full(1., f[4].parse()?);
                pass.bridge = Some(Bridge {
                    sigma: f[1].parse::<f32>()? / 100.,
                    edges: f[2].parse()?,
                    skip: f[3].parse()?,
                });
                p.passes.push(pass);
            }
            "beam2" => p.passes[1] = Pass::full(1.2, f[1].parse()?),
            _ => return Err(format!("unknown plan edit {edit}").into()),
        }
    }
    Ok(p)
}

fn bucket(d: u32) -> usize {
    match d {
        0..=2 => 0,
        3..=5 => 1,
        6..=11 => 2,
        12..=23 => 3,
        24..=47 => 4,
        _ => 5,
    }
}
const BUCKETS: [&str; 6] = ["0-2", "3-5", "6-11", "12-23", "24-47", "48+"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 4 {
        return Err("usage: gr1_sweep DATA CORPUS_NPY TRUTH_NPY [--plan NAME] [--workers N] [--diag EF,EF] [--sweep]".into());
    }
    let flag = |name: &str| args.iter().position(|a| a == name);
    let value = |name: &str| flag(name).and_then(|i| args.get(i + 1)).cloned();
    let workers: usize = value("--workers").map_or(Ok(8), |s| s.parse())?;
    let plan_name = value("--plan").unwrap_or_else(|| "production".into());
    let diag_efs: Vec<usize> = value("--diag")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_default();
    let sweep = flag("--sweep").is_some();
    let indist: usize = value("--indist").map_or(Ok(0), |s| s.parse())?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let data = Path::new(&args[1]);
    let corpus = File::open(&args[2])?;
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
    let (count, dims) = (shape[0], shape[1]);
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
    let (graph, profiles) =
        pool.install(|| builder.finish_with(&plan_named(&plan_name).unwrap(), &|| false))?;
    let ph = graph.phases();
    println!(
        "built plan={plan_name} rows={} dims={dims} workers={workers} seconds={:.1} (bits {:.1} pass1 {:.1} pass2 {:.1} layout {:.1}) resident_bytes={}",
        graph.len(),
        start.elapsed().as_secs_f64(),
        ph.bits,
        ph.pass1,
        ph.pass2,
        ph.layout,
        graph.resident_bytes()
    );
    for (i, p) in profiles.iter().enumerate() {
        println!("pass {} wall={:.1}s points={}", i + 1, p.wall, p.points);
    }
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
    let queries = data::Matrix::load(&data.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth = data::Matrix::load(Path::new(&args[3]), "<i4", 4, usize::MAX)?.truth();
    let nq = queries.len();
    let n = graph.len();
    let rows = graph.diag_rows();
    assert!(rows.iter().enumerate().all(|(i, r)| *r as usize == i));

    // In-degree, with and without the ring links (a node's neighbors i-1 and i+1 in row order).
    let (links, degrees) = graph.diag_links();
    let mut indeg = vec![0u32; n];
    let mut learned = vec![0u32; n];
    let mut out_total = 0usize;
    for (i, row) in links.iter().enumerate() {
        let d = degrees[i] as usize;
        out_total += d;
        for &t in &row[..d] {
            indeg[t as usize] += 1;
            let ring = (t as usize + 1) % n == i || (i + 1) % n == t as usize;
            if !ring {
                learned[t as usize] += 1;
            }
        }
    }
    println!(
        "edges mean_out={:.2} full_rows(>=48)={:.3}",
        out_total as f64 / n as f64,
        degrees.iter().filter(|d| **d >= 48).count() as f64 / n as f64
    );
    for (label, deg) in [
        ("in-degree (all links)", &indeg),
        ("in-degree (ring links excluded)", &learned),
    ] {
        let mut hist = [0usize; 6];
        for &d in deg.iter() {
            hist[bucket(d)] += 1;
        }
        let zero = deg.iter().filter(|d| **d == 0).count();
        let mean = deg.iter().map(|d| *d as f64).sum::<f64>() / n as f64;
        let mut sorted = deg.clone();
        sorted.sort_unstable();
        println!(
            "{label}: mean={mean:.1} p1={} p10={} p50={} p90={} max={} zero={:.4}% share: {}",
            sorted[n / 100],
            sorted[n / 10],
            sorted[n / 2],
            sorted[n * 9 / 10],
            sorted[n - 1],
            100. * zero as f64 / n as f64,
            BUCKETS
                .iter()
                .zip(hist)
                .map(|(b, h)| format!("{b}:{:.2}%", 100. * h as f64 / n as f64))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }

    {
        let mut top = (0..n).collect::<Vec<_>>();
        top.sort_unstable_by_key(|&i| std::cmp::Reverse(indeg[i]));
        println!(
            "top in-degrees: {}",
            top[..5]
                .iter()
                .map(|&i| format!("node {i}={}", indeg[i]))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    if !diag_efs.is_empty() {
        // Reverse adjacency, CSR.
        let mut off = vec![0usize; n + 1];
        for i in 0..n {
            off[i + 1] = off[i] + indeg[i] as usize;
        }
        let mut cursor = off.clone();
        let mut rev = vec![0u32; off[n]];
        for (i, row) in links.iter().enumerate() {
            for &t in &row[..degrees[i] as usize] {
                rev[cursor[t as usize]] = i as u32;
                cursor[t as usize] += 1;
            }
        }
        drop(cursor);
        let mut scratch = graph.scratch();
        let mut stamp_scored = vec![0u32; n];
        let mut stamp_seen = vec![0u32; n];
        let mut stamp_beam = vec![u32::MAX; n];
        let mut generation = 0u32;
        for &ef in &diag_efs {
            // classes: 0 beam beyond shortlist, 1 scored then evicted, 2 screen-rejected,
            // 3 unseen with in-neighbor scored (beam cut it off), 4 unseen, no in-neighbor scored,
            // 5 unseen and in-degree 0 (all links) and 6 learned in-degree 0
            let names = [
                "in beam below the SQ8 top 30 (rerank cut)",
                "scored, then evicted from the beam (c)",
                "seen, rejected by the one-bit screen",
                "unseen; an in-neighbor was scored but never expanded (c)",
                "unseen; no in-neighbor was ever scored (b)",
            ];
            let mut cls = [0usize; 5];
            let mut missed = 0usize;
            let mut miss_by_bucket = [0usize; 6];
            let mut truth_by_bucket = [0usize; 6];
            let mut zero_learned_missed = 0usize;
            let mut zero_all_missed = 0usize;
            let mut unseen_inneigh_stats = (0usize, 0usize); // (sum in-degree, count) of class 3/4
            let mut expanded_total = 0usize;
            let mut found_total = 0usize;
            for (qi, qv) in queries.iter().enumerate() {
                generation += 1;
                let w = graph.diag_walk(qv, ef, &mut scratch)?;
                expanded_total += w.expanded.len();
                for &s in &w.scored {
                    stamp_scored[s as usize] = generation;
                }
                for &s in &w.seen {
                    stamp_seen[s as usize] = generation;
                }
                for (rank, &(id, _)) in w.beam.iter().enumerate() {
                    stamp_beam[id as usize] = if rank < 30 {
                        generation
                    } else {
                        generation | 0x8000_0000
                    };
                }
                // Production result: SQ8 top 30 of the beam, exact rerank, top 10.
                let q = data::normalized(qv);
                let mut hits = w
                    .beam
                    .iter()
                    .take(30)
                    .map(|&(id, _)| (id, exact.rerank(&q, id)))
                    .collect::<Vec<_>>();
                hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                hits.truncate(10);
                for &t in truth[qi].iter().take(10) {
                    let b = bucket(learned[t as usize]);
                    truth_by_bucket[b] += 1;
                    if hits.iter().any(|h| h.0 == t) {
                        found_total += 1;
                        continue;
                    }
                    missed += 1;
                    miss_by_bucket[b] += 1;
                    if learned[t as usize] == 0 {
                        zero_learned_missed += 1;
                    }
                    if indeg[t as usize] == 0 {
                        zero_all_missed += 1;
                    }
                    let ti = t as usize;
                    let c = if stamp_beam[ti] & 0x7fff_ffff == generation
                        && stamp_beam[ti] != u32::MAX
                    {
                        0
                    } else if stamp_scored[ti] == generation {
                        1
                    } else if stamp_seen[ti] == generation {
                        2
                    } else {
                        let ins = &rev[off[ti]..off[ti + 1]];
                        unseen_inneigh_stats.0 += ins.len();
                        unseen_inneigh_stats.1 += 1;
                        if ins.iter().any(|&u| stamp_scored[u as usize] == generation) {
                            3
                        } else {
                            4
                        }
                    };
                    cls[c] += 1;
                }
            }
            let total = (nq * 10) as f64;
            println!(
                "\n== diag ef={ef}: recall@10={:.4} missed={missed} of {} ; mean expanded nodes {:.0}",
                found_total as f64 / total,
                nq * 10,
                expanded_total as f64 / nq as f64
            );
            for (name, c) in names.iter().zip(cls) {
                println!(
                    "  {:>7} ({:5.1}%) {name}",
                    c,
                    100. * c as f64 / missed.max(1) as f64
                );
            }
            println!(
                "  missed with learned in-degree 0: {zero_learned_missed}; with in-degree 0 (all links): {zero_all_missed}; mean in-degree of unseen misses {:.1}",
                unseen_inneigh_stats.0 as f64 / unseen_inneigh_stats.1.max(1) as f64
            );
            println!(
                "  by learned in-degree bucket: share of true neighbors / miss rate / share of misses"
            );
            for b in 0..6 {
                println!(
                    "    {:>6}: {:5.2}% / {:6.3}% / {:5.1}%",
                    BUCKETS[b],
                    100. * truth_by_bucket[b] as f64 / total,
                    100. * miss_by_bucket[b] as f64 / truth_by_bucket[b].max(1) as f64,
                    100. * miss_by_bucket[b] as f64 / missed.max(1) as f64
                );
            }
        }
    }

    if indist > 0 {
        // In-distribution control: corpus rows as queries, truth by brute force without the row itself.
        let picks = (0..indist)
            .map(|i| ((i * 5347 + 17) % n) as u32)
            .collect::<Vec<_>>();
        let truths = pool.install(|| {
            picks
                .par_iter()
                .map(|&d| {
                    let mut all = (0..n as u32)
                        .filter(|&j| j != d)
                        .map(|j| (exact.between(d, j), j))
                        .collect::<Vec<_>>();
                    all.select_nth_unstable_by(10, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    all.truncate(10);
                    all
                })
                .collect::<Vec<_>>()
        });
        let ood_kth = (0..nq)
            .map(|i| exact.rerank(&data::normalized(&queries[i]), truth[i][9]) as f64)
            .sum::<f64>()
            / nq as f64;
        let doc_kth = truths
            .iter()
            .map(|t| t.iter().map(|x| x.0).fold(0f32, f32::max) as f64)
            .sum::<f64>()
            / indist as f64;
        println!(
            "\nin-distribution control: {indist} corpus rows as queries; mean distance to the 10th neighbor: docs {doc_kth:.4}, NQ queries {ood_kth:.4}"
        );
        let mut scratch = graph.scratch();
        println!("ef recall10_docs recall10_queries(all) evals_docs");
        for ef in [32usize, 48, 64, 96, 128, 200, 363] {
            let (mut found, mut evals) = (0, 0);
            for (k, &d) in picks.iter().enumerate() {
                let q = exact.normalized(d);
                let (ids, e) = graph.candidates(&q, ef, 31, None, &mut scratch).unwrap();
                evals += e;
                let mut hits = ids
                    .into_iter()
                    .filter(|&id| id != d)
                    .take(30)
                    .map(|id| (id, exact.rerank(&q, id)))
                    .collect::<Vec<_>>();
                hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                hits.truncate(10);
                found += hits
                    .iter()
                    .filter(|h| truths[k].iter().any(|t| t.1 == h.0))
                    .count();
            }
            let mut qf = 0;
            for (i, qv) in queries.iter().enumerate() {
                let (ids, _) = graph.candidates(qv, ef, 30, None, &mut scratch).unwrap();
                let q = data::normalized(qv);
                let mut hits = ids
                    .into_iter()
                    .map(|id| (id, exact.rerank(&q, id)))
                    .collect::<Vec<_>>();
                hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                hits.truncate(10);
                qf += hits.iter().filter(|h| truth[i].contains(&h.0)).count();
            }
            println!(
                "{ef} {:.5} {:.5} {:.0}",
                found as f64 / (indist * 10) as f64,
                qf as f64 / (nq * 10) as f64,
                evals as f64 / indist as f64
            );
        }
    }

    if flag("--exact-nav").is_some() {
        // Steer the walk by exact f16 distances: if recall barely moves, SQ8 noise is not the limit.
        let mut scratch = graph.scratch();
        println!("\nexact-score navigation: ef recall10(sq8 walk) recall10(exact walk)");
        for ef in [32usize, 48, 94, 200] {
            let (mut sq, mut ex) = (0, 0);
            for (i, qv) in queries.iter().enumerate() {
                let q = data::normalized(qv);
                let mut run = |exact_nav: bool| {
                    let w = if exact_nav {
                        let mut f = |id: u32| exact.rerank(&q, id);
                        graph
                            .diag_walk_scored(qv, ef, &mut scratch, Some(&mut f))
                            .unwrap()
                    } else {
                        graph.diag_walk(qv, ef, &mut scratch).unwrap()
                    };
                    let mut hits = w
                        .beam
                        .iter()
                        .map(|&(id, _)| (id, exact.rerank(&q, id)))
                        .collect::<Vec<_>>();
                    hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                    hits.truncate(10);
                    hits.iter().filter(|h| truth[i].contains(&h.0)).count()
                };
                sq += run(false);
                ex += run(true);
            }
            println!(
                "{ef} {:.5} {:.5}",
                sq as f64 / (nq * 10) as f64,
                ex as f64 / (nq * 10) as f64
            );
        }
    }

    if sweep {
        let ef_list = [32usize, 40, 48, 56, 64, 80, 96, 128, 160, 200, 256, 363];
        println!("\nef recall10 evals nav_us rerank_us total_us qps8");
        let mut curve = Vec::new();
        for &ef in &ef_list {
            let mut scratch = graph.scratch();
            let (mut best_nav, mut best_rr) = (f64::MAX, f64::MAX);
            let (mut found, mut evals) = (0usize, 0usize);
            for pass in 0..3 {
                let (mut nav, mut rr) = (0f64, 0f64);
                let (mut f, mut e) = (0, 0);
                for (i, qv) in queries.iter().enumerate() {
                    let t = Instant::now();
                    let (ids, work) = graph.candidates(qv, ef, 30, None, &mut scratch).unwrap();
                    nav += t.elapsed().as_secs_f64();
                    let t = Instant::now();
                    let q = data::normalized(qv);
                    let mut hits = ids
                        .into_iter()
                        .map(|id| (id, exact.rerank(&q, id)))
                        .collect::<Vec<_>>();
                    hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                    hits.truncate(10);
                    rr += t.elapsed().as_secs_f64();
                    if pass == 0 {
                        f += hits.iter().filter(|h| truth[i].contains(&h.0)).count();
                        e += work;
                    }
                }
                best_nav = best_nav.min(nav);
                best_rr = best_rr.min(rr);
                if pass == 0 {
                    (found, evals) = (f, e);
                }
            }
            // Eight threads, each with its own scratch, over the whole query set, best of three.
            let mut best_wall = f64::MAX;
            for _ in 0..3 {
                let t = Instant::now();
                pool.install(|| {
                    queries.par_iter().for_each_init(
                        || graph.scratch(),
                        |sc, qv| {
                            let (ids, _) = graph.candidates(qv, ef, 30, None, sc).unwrap();
                            let q = data::normalized(qv);
                            let mut hits = ids
                                .into_iter()
                                .map(|id| (id, exact.rerank(&q, id)))
                                .collect::<Vec<_>>();
                            hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                            std::hint::black_box(hits);
                        },
                    );
                });
                best_wall = best_wall.min(t.elapsed().as_secs_f64());
            }
            let recall = found as f64 / (nq as f64 * 10.);
            curve.push((ef, recall, (best_nav + best_rr) / nq as f64 * 1e6));
            println!(
                "{ef} {recall:.5} {:.1} {:.1} {:.1} {:.1} {:.0}",
                evals as f64 / nq as f64,
                best_nav / nq as f64 * 1e6,
                best_rr / nq as f64 * 1e6,
                (best_nav + best_rr) / nq as f64 * 1e6,
                nq as f64 / best_wall
            );
        }
        for target in [0.95, 0.96, 0.97, 0.98, 0.99] {
            // ef at the target recall, interpolated linearly between the sweep points.
            let at = curve
                .windows(2)
                .find(|w| w[0].1 < target && w[1].1 >= target);
            if let Some(w) = at {
                let f = (target - w[0].1) / (w[1].1 - w[0].1);
                println!(
                    "target {target}: ef={:.0} total_us={:.0}",
                    w[0].0 as f64 + f * (w[1].0 - w[0].0) as f64,
                    w[0].2 + f * (w[1].2 - w[0].2)
                );
            } else {
                println!("target {target}: outside the sweep");
            }
        }
    }
    let _: &HotGraph = &graph;
    Ok(())
}
