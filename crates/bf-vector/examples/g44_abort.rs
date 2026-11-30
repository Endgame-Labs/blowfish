//! Round G44 kill test: variance-ordered unrotated SQ8 codes scored in chunks with early abort,
//! against the production walk, in process on the same graph links.
//! Usage: g44_abort DATA_DIR  (corpus.f16, queries.npy, truth.npy)
//! Env: ROWS, THREADS (10), SECONDS (4), ROUNDS (3), EFS ("100,125"), COUNT (30), K (10),
//! MODES ("walk,full"), CALIB (800 even queries), CALEF (100).
//! VARIANTS: comma list of `prod` or `v[:ns][:x|:qEPS][:cN]`: `ns` drops the one-bit screen,
//! `x` is the exact Cauchy-Schwarz abort, `qEPS` a calibrated abort at false-abort rate EPS
//! (for example `q0.001`), `cN` the chunk size (default 256). Plain `v` scores every node in full.
//! Recall and work are measured on the odd-numbered queries; calibration uses even ones.
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{
    AbortMode, G44Codes, G44Query, G44Variant, HotGraph, HotGraphBuilder, Prep, Scr, Work, energy,
    factors,
};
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
    G44(G44Variant),
}
#[derive(Clone)]
struct Variant {
    name: String,
    kind: Kind,
}
fn parse(s: &str) -> Variant {
    if s == "prod" {
        return Variant {
            name: s.into(),
            kind: Kind::Prod,
        };
    }
    let mut parts = s.split(':');
    assert_eq!(parts.next(), Some("v"), "variant {s}");
    let mut v = G44Variant {
        name: s.into(),
        screen: true,
        abort: AbortMode::None,
        chunk: 256,
        factors: vec![],
    };
    for p in parts {
        match p {
            "ns" => v.screen = false,
            "x" => v.abort = AbortMode::Exact,
            _ if p.starts_with('q') => v.abort = AbortMode::Quantile(p[1..].parse().unwrap()),
            _ if p.starts_with('c') => v.chunk = p[1..].parse().unwrap(),
            _ => panic!("unknown option {p}"),
        }
    }
    Variant {
        name: s.into(),
        kind: Kind::G44(v),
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

type Sc = (bf_vector::warm_graph::HotScratch, Scr);

struct Ctx<'a> {
    graph: &'a HotGraph,
    codes: &'a G44Codes,
    queries: &'a [Vec<f32>],
    normalized: &'a [Vec<f32>],
    preps: &'a [Prep],
    g44q: &'a [G44Query],
    count: usize,
    k: usize,
}
impl Ctx<'_> {
    /// Walk on a prepared query: graph nodes and work.
    fn walk(&self, v: &Variant, ef: usize, i: usize, s: &mut Sc) -> (Vec<u32>, Work) {
        match &v.kind {
            Kind::Prod => {
                let (hits, e) = self
                    .graph
                    .g43_prod_walk(&self.preps[i], ef, self.count, &mut s.0);
                (
                    hits.iter().map(|h| h.id).collect(),
                    Work {
                        started: e,
                        full: e,
                        chunks: e * 4,
                    },
                )
            }
            Kind::G44(g) => {
                let (hits, w) = self.graph.g44_walk(
                    self.codes,
                    &self.g44q[i],
                    g,
                    ef,
                    self.count,
                    &mut s.1,
                    None,
                );
                (hits.iter().map(|h| h.id).collect(), w)
            }
        }
    }
    fn full(&self, v: &Variant, ef: usize, i: usize, s: &mut Sc, store: &Store) -> Vec<u32> {
        let nodes: Vec<u32> = match &v.kind {
            Kind::Prod => self
                .graph
                .candidates_with_norms(&self.queries[i], ef, self.count, None, &mut s.0)
                .unwrap()
                .0
                .into_iter()
                .map(|(r, _)| r)
                .collect(),
            Kind::G44(g) => {
                let q = self.graph.g44_prepare(self.codes, &self.queries[i]);
                self.graph
                    .g44_walk(self.codes, &q, g, ef, self.count, &mut s.1, None)
                    .0
                    .iter()
                    .map(|h| self.graph.g43_row_norm(h.id).0)
                    .collect()
            }
        };
        self.rerank(nodes.into_iter(), i, store)
    }
    fn rerank(&self, rows: impl Iterator<Item = u32>, i: usize, store: &Store) -> Vec<u32> {
        let mut hits: Vec<(f32, u32)> = rows
            .map(|r| (store.rerank(&self.normalized[i], r), r))
            .collect();
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        hits.truncate(self.k);
        hits.into_iter().map(|h| h.1).collect()
    }
}

fn throughput(
    threads: usize,
    seconds: f64,
    qs: &[usize],
    graph: &HotGraph,
    f: &(impl Fn(usize, &mut Sc) + Sync),
) -> f64 {
    let t0 = Instant::now();
    let total: usize = std::thread::scope(|s| {
        (0..threads)
            .map(|th| {
                s.spawn(move || {
                    let mut st = (graph.scratch(), graph.g43_scratch());
                    let mut n = 0;
                    while t0.elapsed().as_secs_f64() < seconds {
                        f(qs[(th * 131 + n) % qs.len()], &mut st);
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
    let dir = std::env::args().nth(1).ok_or("usage: g44_abort DATA_DIR")?;
    let dir = Path::new(&dir);
    let matrix = data::Matrix::load(&dir.join("corpus.f16"), "<f2", 2, env("ROWS", usize::MAX))?;
    let queries = data::Matrix::load(&dir.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth: Vec<Vec<u32>> =
        data::Matrix::load(&dir.join("truth.npy"), "<i4", 4, usize::MAX)?.truth();
    let (rows, dims) = (matrix.rows, matrix.cols);
    let threads: usize = env("THREADS", 10);
    let seconds: f64 = env("SECONDS", 4.);
    let rounds: usize = env("ROUNDS", 3);
    let count: usize = env("COUNT", 30);
    let k: usize = env("K", 10);
    let efs: Vec<usize> = std::env::var("EFS")
        .unwrap_or("100,125".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let mut variants: Vec<Variant> = std::env::var("VARIANTS")
        .unwrap_or("prod,v,v:x,v:q0.01,v:q0.001,v:ns:q0.001".into())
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
    let t = Instant::now();
    let en = energy(dims, &matrix.bytes, rows, 4);
    let mut order: Vec<u32> = (0..dims as u32).collect();
    order.sort_by(|&a, &b| en[b as usize].total_cmp(&en[a as usize]));
    let codes = pool.install(|| G44Codes::build(&graph, &matrix.bytes, order));
    eprintln!(
        "g44 codes {:.2} GB in {:.1}s",
        codes.bytes() as f64 / 1e9,
        t.elapsed().as_secs_f64()
    );
    let nq = queries.len();
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();
    let preps: Vec<Prep> = queries.iter().map(|q| graph.g43_prepare(q)).collect();
    let g44q: Vec<G44Query> = queries
        .iter()
        .map(|q| graph.g44_prepare(&codes, q))
        .collect();
    let odd: Vec<usize> = (1..nq).step_by(2).collect();
    let even: Vec<usize> = (0..nq).step_by(2).take(env("CALIB", 800)).collect();

    // Calibrate each distinct (chunk, screen) once.
    let mut ratios: HashMap<(usize, bool), Vec<Vec<f32>>> = HashMap::new();
    for v in &mut variants {
        if let Kind::G44(g) = &mut v.kind
            && let AbortMode::Quantile(eps) = g.abort
        {
            let r = ratios.entry((g.chunk, g.screen)).or_insert_with(|| {
                let qs: Vec<&G44Query> = even.iter().map(|&i| &g44q[i]).collect();
                graph.g44_calibrate(&codes, &qs, g, env("CALEF", 100), count)
            });
            g.factors = factors(r, eps);
            eprintln!("{}: factors {:?}", v.name, g.factors);
        }
    }

    let ctx = Ctx {
        graph: &graph,
        codes: &codes,
        queries: &queries,
        normalized: &normalized,
        preps: &preps,
        g44q: &g44q,
        count,
        k,
    };
    // Phase A: results and work on odd queries; gather the rerank rows from the corpus.
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut values: Vec<f16> = Vec::new();
    let mut inv_norms = Vec::new();
    let mut results: HashMap<(usize, String), Vec<Vec<u32>>> = HashMap::new();
    let mut work: HashMap<(usize, String), Work> = HashMap::new();
    let mut st = (graph.scratch(), graph.g43_scratch());
    for &ef in &efs {
        for v in &variants {
            let mut all = Vec::new();
            let mut w = Work::default();
            for &i in &odd {
                let (nodes, x) = ctx.walk(v, ef, i, &mut st);
                w.started += x.started;
                w.full += x.full;
                w.chunks += x.chunks;
                for &n in &nodes {
                    let row = graph.g43_row_norm(n).0;
                    index.entry(row).or_insert_with(|| {
                        let r =
                            &matrix.bytes[row as usize * dims * 2..(row as usize + 1) * dims * 2];
                        let vals: Vec<f16> = r
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                            .collect();
                        let n = vals
                            .iter()
                            .map(|x| x.to_f32() * x.to_f32())
                            .sum::<f32>()
                            .sqrt();
                        inv_norms.push(1. / n);
                        values.extend(vals);
                        inv_norms.len() - 1
                    });
                }
                all.push(nodes);
            }
            results.insert((ef, v.name.clone()), all);
            work.insert((ef, v.name.clone()), w);
        }
        // Full-path candidates also use the production entry point's rerank rows (same set).
        for &i in &odd {
            for (row, _) in graph
                .candidates_with_norms(&queries[i], ef, count, None, &mut st.0)?
                .0
            {
                index.entry(row).or_insert_with(|| {
                    let r = &matrix.bytes[row as usize * dims * 2..(row as usize + 1) * dims * 2];
                    let vals: Vec<f16> = r
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                        .collect();
                    let n = vals
                        .iter()
                        .map(|x| x.to_f32() * x.to_f32())
                        .sum::<f32>()
                        .sqrt();
                    inv_norms.push(1. / n);
                    values.extend(vals);
                    inv_norms.len() - 1
                });
            }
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

    for &ef in &efs {
        // Exact variants must equal the same-screen, same-chunk full scoring.
        for v in &variants {
            if let Kind::G44(g) = &v.kind
                && g.abort == AbortMode::Exact
            {
                let base = variants.iter().find(|b| matches!(&b.kind, Kind::G44(h) if h.abort == AbortMode::None && h.screen == g.screen)).expect("exact needs a plain variant with the same screen");
                assert_eq!(
                    results[&(ef, v.name.clone())],
                    results[&(ef, base.name.clone())],
                    "{} differs from {}",
                    v.name,
                    base.name
                );
                println!(
                    "(exact check: {} identical to {} on {} queries)",
                    v.name,
                    base.name,
                    odd.len()
                );
            }
        }
        let recall = |name: &str| -> f64 {
            let mut found = 0;
            for (j, &i) in odd.iter().enumerate() {
                let rows = results[&(ef, name.to_string())][j]
                    .iter()
                    .map(|&n| graph.g43_row_norm(n).0);
                let top = ctx.rerank(rows, i, &store);
                found += top.iter().filter(|r| truth[i].contains(r)).count();
            }
            found as f64 / (odd.len() * k) as f64
        };
        let prod_name = variants
            .iter()
            .find(|v| matches!(v.kind, Kind::Prod))
            .map(|v| v.name.clone());
        let prod_recall = prod_name.as_ref().map(|n| recall(n));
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
                        throughput(threads, seconds, &odd, &graph, &|i, s| {
                            // Walk alone on prepared queries.
                            std::hint::black_box(ctx.walk(v, ef, i, s));
                        })
                    } else {
                        throughput(threads, seconds, &odd, &graph, &|i, s| {
                            std::hint::black_box(ctx.full(v, ef, i, s, &store));
                        })
                    };
                    qps.entry((v.name.clone(), mode.clone()))
                        .or_default()
                        .push(r);
                }
            }
        }
        let med = |name: &str, mode: &str| -> f64 {
            let mut x = qps[&(name.to_string(), mode.to_string())].clone();
            x.sort_by(|a, b| a.total_cmp(b));
            x[x.len() / 2]
        };
        println!(
            "\nef {ef}: odd queries {}, recall@{k} of production {:.4}",
            odd.len(),
            prod_recall.unwrap_or(f64::NAN)
        );
        println!(
            "| variant | recall@{k} | vs prod | nodes started | scored in full | chunk dots | walk q/s | vs prod | full q/s | vs prod | all runs (walk; full) |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");
        for v in &variants {
            let r = recall(&v.name);
            let w = work[&(ef, v.name.clone())];
            let n = odd.len() as f64;
            let ratio = |m: &str| match &prod_name {
                Some(p) if qps.contains_key(&(v.name.clone(), m.to_string())) => {
                    format!("{:.3}", med(&v.name, m) / med(p, m))
                }
                _ => "-".into(),
            };
            let q = |m: &str| {
                qps.get(&(v.name.clone(), m.to_string()))
                    .map_or("-".into(), |_| format!("{:.0}", med(&v.name, m)))
            };
            let all = |m: &str| {
                qps.get(&(v.name.clone(), m.to_string()))
                    .map(|x| x.iter().map(|y| y.round() as u64).collect::<Vec<_>>())
            };
            println!(
                "| {} | {:.4} | {:+.4} | {:.0} | {:.0} | {:.0} | {} | {} | {} | {} | {:?}; {:?} |",
                v.name,
                r,
                r - prod_recall.unwrap_or(r),
                w.started as f64 / n,
                w.full as f64 / n,
                w.chunks as f64 / n,
                q("walk"),
                ratio("walk"),
                q("full"),
                ratio("full"),
                all("walk"),
                all("full")
            );
        }
    }
    Ok(())
}
