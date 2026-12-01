//! Round G45 kill test: split high in-degree hubs into directional clones, and walk the split
//! graph against the production walk, in process on the same graph.
//! Usage: g45_split DATA_DIR  (corpus.f16, queries.npy, truth.npy)
//! Env: ROWS, THREADS (10), SECONDS (3), ROUNDS (3), EFS ("100,125"), COUNT (30), K (10),
//! MODES ("walk,full"), STATSONLY (1 stops after the in-degree and expansion measurement),
//! VARIANTS: comma list of `prod`, `copy` (the experiment walk over the unsplit graph), or
//! `sK:F` (K clones for the top fraction F of nodes by in-degree, for example `s4:0.1`).
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{G45Split, HotGraph, HotGraphBuilder, Prep, Scr45, W45};
use half::f16;
use std::{collections::HashMap, path::Path, time::Instant};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

#[derive(Clone)]
enum Kind {
    Prod,
    Copy,
    Split(usize, f64),
}
#[derive(Clone)]
struct Variant {
    name: String,
    kind: Kind,
}
fn parse(s: &str) -> Variant {
    let kind = match s {
        "prod" => Kind::Prod,
        "copy" => Kind::Copy,
        _ => {
            let (k, f) = s[1..].split_once(':').expect("sK:F");
            Kind::Split(k.parse().unwrap(), f.parse().unwrap())
        }
    };
    Variant {
        name: s.into(),
        kind,
    }
}

struct Ctx<'a> {
    graph: &'a HotGraph,
    splits: &'a HashMap<String, G45Split>,
    preps: &'a [Prep],
    queries: &'a [Vec<f32>],
    count: usize,
}
type Sc = (bf_vector::warm_graph::HotScratch, Scr45);
impl Ctx<'_> {
    fn walk(&self, v: &Variant, ef: usize, i: usize, s: &mut Sc) -> (Vec<u32>, W45) {
        match &v.kind {
            Kind::Prod => {
                let (hits, e) = self
                    .graph
                    .g43_prod_walk(&self.preps[i], ef, self.count, &mut s.0);
                (
                    hits.iter().map(|h| h.id).collect(),
                    W45 {
                        scored: e,
                        ..W45::default()
                    },
                )
            }
            Kind::Copy => {
                let (l, d) = self.graph.g45_links();
                self.graph.g45_walk(
                    l,
                    d,
                    u32::MAX,
                    &[],
                    &self.preps[i],
                    ef,
                    self.count,
                    &mut s.1,
                    None,
                )
            }
            Kind::Split(..) => {
                let g = &self.splits[&v.name];
                self.graph.g45_walk(
                    &g.links,
                    &g.degrees,
                    g.base,
                    &g.vec_of,
                    &self.preps[i],
                    ef,
                    self.count,
                    &mut s.1,
                    None,
                )
            }
        }
    }
    /// The production entry point for `prod`, else the walk's vectors.
    fn nodes(&self, v: &Variant, ef: usize, i: usize, s: &mut Sc) -> Vec<u32> {
        if matches!(v.kind, Kind::Prod) {
            return self
                .graph
                .candidates_with_norms(&self.queries[i], ef, self.count, None, &mut s.0)
                .unwrap()
                .0
                .into_iter()
                .map(|(r, _)| r)
                .collect(); // tier rows
        }
        self.walk(v, ef, i, s).0
    }
}

struct Store {
    dims: usize,
    index: HashMap<u32, usize>,
    values: Vec<f16>,
    inv_norms: Vec<f32>,
}
impl Store {
    fn rerank(&self, q: &[f32], row: u32) -> f32 {
        let i = self.index[&row];
        let v = &self.values[i * self.dims..(i + 1) * self.dims];
        1. - v.iter().zip(q).map(|(a, b)| a.to_f32() * b).sum::<f32>() * self.inv_norms[i]
    }
}

fn throughput(
    threads: usize,
    seconds: f64,
    nq: usize,
    graph: &HotGraph,
    f: &(impl Fn(usize, &mut Sc) + Sync),
) -> f64 {
    let t0 = Instant::now();
    let total: usize = std::thread::scope(|s| {
        (0..threads)
            .map(|th| {
                s.spawn(move || {
                    let mut st: Sc = (graph.scratch(), graph.g45_scratch());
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

fn pct(sorted: &[u32], p: f64) -> u32 {
    sorted[((sorted.len() - 1) as f64 * p) as usize]
}

fn stats(graph: &HotGraph, preps: &[Prep], efs: &[usize], count: usize) {
    let n = graph.len();
    let indeg = graph.g45_in_degrees();
    let mut sorted = indeg.clone();
    sorted.sort_unstable();
    let total: u64 = sorted.iter().map(|&x| x as u64).sum();
    println!(
        "\nin-degree over {n} nodes (mean {:.1}): p50 {}, p90 {}, p95 {}, p99 {}, p99.9 {}, max {}",
        total as f64 / n as f64,
        pct(&sorted, 0.5),
        pct(&sorted, 0.9),
        pct(&sorted, 0.95),
        pct(&sorted, 0.99),
        pct(&sorted, 0.999),
        sorted[n - 1]
    );
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by(|&a, &b| indeg[b as usize].cmp(&indeg[a as usize]).then(a.cmp(&b)));
    let fracs = [0.01, 0.05, 0.10, 0.15, 0.20, 0.50];
    let mut cum = vec![0u64; n + 1];
    for (i, &o) in order.iter().enumerate() {
        cum[i + 1] = cum[i] + indeg[o as usize] as u64;
    }
    let (l, d) = graph.g45_links();
    let mut sc = graph.g45_scratch();
    for &ef in efs {
        let mut counts = vec![0u32; n];
        let mut w = W45::default();
        for p in preps {
            let (_, x) = graph.g45_walk(
                l,
                d,
                u32::MAX,
                &[],
                p,
                ef,
                count,
                &mut sc,
                Some(&mut counts),
            );
            w.expanded += x.expanded;
            w.scored += x.scored;
            w.edges += x.edges;
        }
        let nq = preps.len() as f64;
        let exp: u64 = counts.iter().map(|&c| c as u64).sum();
        let mut cexp = vec![0u64; n + 1];
        for (i, &o) in order.iter().enumerate() {
            cexp[i + 1] = cexp[i] + counts[o as usize] as u64;
        }
        let distinct = counts.iter().filter(|&&c| c > 0).count();
        println!(
            "\nef {ef}: per query {:.1} expansions, {:.0} neighbor ids read, {:.0} scored ({:.1} ids per expansion); {} distinct nodes expanded",
            w.expanded as f64 / nq,
            w.edges as f64 / nq,
            w.scored as f64 / nq,
            w.edges as f64 / w.expanded as f64,
            distinct
        );
        println!(
            "| top share of nodes by in-degree | in-degree threshold | share of in-edges | share of expansions | share of neighbor ids read |"
        );
        println!("|---:|---:|---:|---:|---:|");
        for f in fracs {
            let m = (n as f64 * f) as usize;
            // Neighbor ids read from a node's list: its out-degree per expansion.
            let ids: u64 = order[..m]
                .iter()
                .map(|&o| counts[o as usize] as u64 * d[o as usize] as u64)
                .sum();
            println!(
                "| {:.0}% | {} | {:.1}% | {:.1}% | {:.1}% |",
                f * 100.,
                indeg[order[m - 1] as usize],
                100. * cum[m] as f64 / total as f64,
                100. * cexp[m] as f64 / exp as f64,
                100. * ids as f64 / w.edges as f64
            );
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: g45_split DATA_DIR")?;
    let dir = Path::new(&dir);
    let matrix = data::Matrix::load(&dir.join("corpus.f16"), "<f2", 2, env("ROWS", usize::MAX))?;
    let queries = data::Matrix::load(&dir.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth: Vec<Vec<u32>> =
        data::Matrix::load(&dir.join("truth.npy"), "<i4", 4, usize::MAX)?.truth();
    let (rows, dims) = (matrix.rows, matrix.cols);
    let threads: usize = env("THREADS", 10);
    let seconds: f64 = env("SECONDS", 3.);
    let rounds: usize = env("ROUNDS", 3);
    let count: usize = env("COUNT", 30);
    let k: usize = env("K", 10);
    let efs: Vec<usize> = std::env::var("EFS")
        .unwrap_or("100,125".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let variants: Vec<Variant> = std::env::var("VARIANTS")
        .unwrap_or("prod,copy,s2:0.1,s4:0.1".into())
        .split(',')
        .map(parse)
        .collect();
    let modes: Vec<String> = std::env::var("MODES")
        .unwrap_or("walk,full".into())
        .split(',')
        .map(String::from)
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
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
    let graph = pool.install(|| builder.finish(&|| false))?;
    eprintln!("built {rows} rows in {:.1}s", t.elapsed().as_secs_f64());
    let nq = queries.len();
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();
    let preps: Vec<Prep> = queries.iter().map(|q| graph.g43_prepare(q)).collect();
    stats(&graph, &preps, &efs, count);
    if env("STATSONLY", 0) == 1 {
        return Ok(());
    }

    let mut splits: HashMap<String, G45Split> = HashMap::new();
    for v in &variants {
        if let Kind::Split(kk, f) = v.kind {
            let t = Instant::now();
            let g = pool.install(|| graph.g45_split(f, kk));
            eprintln!(
                "{}: {} hubs, {} nonempty clones, mean clone degree {:.1}, +{:.0} MB, choice share {:?}, built in {:.1}s",
                v.name,
                g.hubs,
                g.clones,
                g.mean_clone_degree,
                (g.bytes() - graph.len() * 137) as f64 / 1e6,
                g.choice_share
                    .iter()
                    .map(|x| (x * 1000.).round() / 1000.)
                    .collect::<Vec<_>>(),
                t.elapsed().as_secs_f64()
            );
            splits.insert(v.name.clone(), g);
        }
    }
    let ctx = Ctx {
        graph: &graph,
        splits: &splits,
        preps: &preps,
        queries: &queries,
        count,
    };

    // Pass 1: every variant's candidates (tier rows) and work at every ef, then gather the rows.
    let mut sc: Sc = (graph.scratch(), graph.g45_scratch());
    let mut cands: HashMap<(String, usize), Vec<Vec<u32>>> = HashMap::new();
    let mut work: HashMap<(String, usize), W45> = HashMap::new();
    for &ef in &efs {
        for v in &variants {
            let mut list = Vec::with_capacity(nq);
            let mut w = W45::default();
            for i in 0..nq {
                let (nodes, x) = ctx.walk(v, ef, i, &mut sc);
                w.expanded += x.expanded;
                w.scored += x.scored;
                w.edges += x.edges;
                list.push(if matches!(v.kind, Kind::Prod) {
                    ctx.nodes(v, ef, i, &mut sc)
                } else {
                    nodes.iter().map(|&n| graph.g43_row_norm(n).0).collect()
                });
            }
            cands.insert((v.name.clone(), ef), list);
            work.insert((v.name.clone(), ef), w);
        }
    }
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut values: Vec<f16> = Vec::new();
    let mut inv_norms = Vec::new();
    for rows_list in cands.values() {
        for row in rows_list.iter().flatten() {
            index.entry(*row).or_insert_with(|| {
                let r = &matrix.bytes[*row as usize * dims * 2..(*row as usize + 1) * dims * 2];
                let v: Vec<f16> = r
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                    .collect();
                inv_norms.push(
                    1. / v
                        .iter()
                        .map(|x| x.to_f32() * x.to_f32())
                        .sum::<f32>()
                        .sqrt(),
                );
                values.extend(v);
                inv_norms.len() - 1
            });
        }
    }
    drop(matrix);
    eprintln!("gathered {} rerank rows", index.len());
    let store = Store {
        dims,
        index,
        values,
        inv_norms,
    };
    let rerank = |rows: &[u32], i: usize| -> Vec<u32> {
        let mut hits: Vec<(f32, u32)> = rows
            .iter()
            .map(|&r| (store.rerank(&normalized[i], r), r))
            .collect();
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        hits.truncate(k);
        hits.into_iter().map(|h| h.1).collect()
    };
    let full = |v: &Variant, ef: usize, i: usize, s: &mut Sc| -> Vec<u32> {
        let rows: Vec<u32> = if matches!(v.kind, Kind::Prod) {
            ctx.nodes(v, ef, i, s)
        } else {
            ctx.walk(v, ef, i, s)
                .0
                .iter()
                .map(|&n| graph.g43_row_norm(n).0)
                .collect()
        };
        rerank(&rows, i)
    };

    for &ef in &efs {
        println!("\n## ef {ef}");
        // Identity: the experiment walk over the unsplit graph equals the production walk.
        if variants.iter().any(|v| matches!(v.kind, Kind::Copy)) {
            let a = &cands[&("prod".to_string(), ef)];
            let b = &cands[&("copy".to_string(), ef)];
            assert_eq!(a, b, "copy walk differs from production at ef {ef}");
        }
        let mut qps: HashMap<(String, String), Vec<f64>> = HashMap::new();
        for mode in &modes {
            for round in 0..rounds {
                let order: Vec<&Variant> = if round % 2 == 0 {
                    variants.iter().collect()
                } else {
                    variants.iter().rev().collect()
                };
                for v in order {
                    let r = if mode == "walk" {
                        throughput(threads, seconds, nq, &graph, &|i, s| {
                            std::hint::black_box(ctx.walk(v, ef, i, s));
                        })
                    } else {
                        throughput(threads, seconds, nq, &graph, &|i, s| {
                            std::hint::black_box(full(v, ef, i, s));
                        })
                    };
                    qps.entry((v.name.clone(), mode.clone()))
                        .or_default()
                        .push(r);
                }
            }
        }
        let med = |name: &str, mode: &str| -> Option<f64> {
            qps.get(&(name.to_string(), mode.to_string())).map(|x| {
                let mut x = x.clone();
                x.sort_by(|a, b| a.total_cmp(b));
                x[x.len() / 2]
            })
        };
        println!(
            "| variant | recall@{k} | expanded | neighbor ids read | scored | walk q/s | vs prod | full q/s | vs prod | runs (walk; full) |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|");
        for v in &variants {
            let rows_list = &cands[&(v.name.clone(), ef)];
            let mut found = 0;
            for i in 0..nq {
                found += rerank(&rows_list[i], i)
                    .iter()
                    .filter(|r| truth[i].contains(r))
                    .count();
            }
            let w = work[&(v.name.clone(), ef)];
            let nqf = nq as f64;
            let ratio = |m: &str| match (med(&v.name, m), med("prod", m)) {
                (Some(x), Some(b)) => format!("{:.3}", x / b),
                _ => "-".into(),
            };
            let f = |m: &str| med(&v.name, m).map_or("-".into(), |x| format!("{x:.0}"));
            let all = |m: &str| {
                qps.get(&(v.name.clone(), m.to_string()))
                    .map(|x| x.iter().map(|y| y.round() as u64).collect::<Vec<_>>())
            };
            println!(
                "| {} | {:.4} | {:.1} | {:.0} | {:.0} | {} | {} | {} | {} | {:?}; {:?} |",
                v.name,
                found as f64 / (nq * k) as f64,
                w.expanded as f64 / nqf,
                w.edges as f64 / nqf,
                w.scored as f64 / nqf,
                f("walk"),
                ratio("walk"),
                f("full"),
                ratio("full"),
                all("walk"),
                all("full")
            );
        }
    }
    Ok(())
}
