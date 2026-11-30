//! Round G43 kill test: does packing each graph node's data into one record (and prefetching
//! ahead) speed up the warm walk? Builds the production graph from a corpus, copies it into
//! packed records, and times the walk over each layout in process, asserting that every variant
//! returns exactly the production walk's hits and scored counts.
//! Usage: g43_pack DATA_DIR  (corpus.f16, queries.npy, truth.npy)
//! Env: ROWS, THREADS (10), SECONDS (4), ROUNDS (3), EFS ("100,125"), COUNT (30), K (10),
//! VARIANTS: comma list of `kind[:bN][:cN][:i]` with kind prod|soa|aos|aost (aost = tight stride),
//! bN the rolling one-bit prefetch distance (0 = whole batch first, as production), cN the SQ8
//! prefetch lookahead (default 3), i = prefetch the links of nodes entering the beam.
//! MODES: "walk,full" (walk alone on prepared queries, and the whole query path).
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{Cfg, HotGraph, HotGraphBuilder, Packed, Prep};
use half::f16;
use std::{collections::HashMap, path::Path, time::Instant};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Prod,
    Soa,
    Aos,
    AosTight,
}
#[derive(Clone, Debug)]
struct Variant {
    name: String,
    kind: Kind,
    cfg: Cfg,
}
fn parse_variant(s: &str) -> Variant {
    let mut parts = s.split(':');
    let kind = match parts.next().unwrap() {
        "prod" => Kind::Prod,
        "soa" => Kind::Soa,
        "aos" => Kind::Aos,
        "aost" => Kind::AosTight,
        other => panic!("unknown kind {other}"),
    };
    let mut cfg = Cfg {
        bits: 0,
        codes: 3,
        links: false,
    };
    for p in parts {
        match p.as_bytes()[0] {
            b'b' => cfg.bits = p[1..].parse().unwrap(),
            b'c' => cfg.codes = p[1..].parse().unwrap(),
            b'i' => cfg.links = true,
            _ => panic!("unknown option {p}"),
        }
    }
    Variant {
        name: s.to_string(),
        kind,
        cfg,
    }
}

/// The rows the exact rerank can touch, gathered so the 5.5 GB corpus can be dropped.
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

struct Ctx<'a> {
    graph: &'a HotGraph,
    packed: Option<&'a Packed>,
    tight: Option<&'a Packed>,
    queries: &'a [Vec<f32>],
    normalized: &'a [Vec<f32>],
    preps: &'a [Prep],
    store: &'a Store,
    count: usize,
    k: usize,
}
impl Ctx<'_> {
    fn layout(&self, v: &Variant) -> Option<&Packed> {
        match v.kind {
            Kind::Aos => self.packed,
            Kind::AosTight => self.tight,
            _ => None,
        }
    }
    /// Walk alone on a prepared query: graph nodes and scored count.
    fn walk(
        &self,
        v: &Variant,
        ef: usize,
        i: usize,
        s: &mut (
            bf_vector::warm_graph::HotScratch,
            bf_vector::warm_graph::Scr,
        ),
    ) -> (Vec<u32>, usize) {
        let (hits, e) = match v.kind {
            Kind::Prod => self
                .graph
                .g43_prod_walk(&self.preps[i], ef, self.count, &mut s.0),
            Kind::Soa => self
                .graph
                .g43_walk_soa(&self.preps[i], ef, self.count, v.cfg, &mut s.1),
            _ => self.graph.g43_walk_aos(
                self.layout(v).unwrap(),
                &self.preps[i],
                ef,
                self.count,
                v.cfg,
                &mut s.1,
            ),
        };
        (hits.iter().map(|h| h.id).collect(), e)
    }
    /// The whole query: rotate, walk, exact rerank. Returns the top-k tier rows.
    fn full(
        &self,
        v: &Variant,
        ef: usize,
        i: usize,
        s: &mut (
            bf_vector::warm_graph::HotScratch,
            bf_vector::warm_graph::Scr,
        ),
    ) -> Vec<u32> {
        let nodes: Vec<u32> = if v.kind == Kind::Prod {
            // The unmodified production entry point.
            return self.rerank(
                self.graph
                    .candidates_with_norms(&self.queries[i], ef, self.count, None, &mut s.0)
                    .unwrap()
                    .0
                    .into_iter()
                    .map(|(r, _)| r),
                i,
            );
        } else {
            let prep = self.graph.g43_prepare(&self.queries[i]);
            let hits = match v.kind {
                Kind::Soa => self
                    .graph
                    .g43_walk_soa(&prep, ef, self.count, v.cfg, &mut s.1),
                _ => self.graph.g43_walk_aos(
                    self.layout(v).unwrap(),
                    &prep,
                    ef,
                    self.count,
                    v.cfg,
                    &mut s.1,
                ),
            }
            .0;
            hits.iter().map(|h| h.id).collect()
        };
        self.rerank(nodes.into_iter().map(|n| self.graph.g43_row_norm(n).0), i)
    }
    fn rerank(&self, rows: impl Iterator<Item = u32>, i: usize) -> Vec<u32> {
        let mut hits: Vec<(f32, u32)> = rows
            .map(|r| (self.store.rerank(&self.normalized[i], r), r))
            .collect();
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        hits.truncate(self.k);
        hits.into_iter().map(|h| h.1).collect()
    }
}

fn throughput(
    threads: usize,
    seconds: f64,
    nq: usize,
    graph: &HotGraph,
    f: &(
         impl Fn(
        usize,
        &mut (
            bf_vector::warm_graph::HotScratch,
            bf_vector::warm_graph::Scr,
        ),
    ) + Sync
     ),
) -> f64 {
    let t0 = Instant::now();
    let total: usize = std::thread::scope(|s| {
        (0..threads)
            .map(|th| {
                s.spawn(move || {
                    let mut st = (graph.scratch(), graph.g43_scratch());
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
    let dir = std::env::args().nth(1).ok_or("usage: g43_pack DATA_DIR")?;
    let dir = Path::new(&dir);
    let matrix = data::Matrix::load(&dir.join("corpus.f16"), "<f2", 2, env("ROWS", usize::MAX))?;
    let queries = data::Matrix::load(&dir.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth: Vec<Vec<u32>> = {
        let m = data::Matrix::load(&dir.join("truth.npy"), "<i4", 4, usize::MAX)?;
        m.truth()
    };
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
    let variants: Vec<Variant> = std::env::var("VARIANTS")
        .unwrap_or("prod,soa,aos,aos:b4".into())
        .split(',')
        .map(parse_variant)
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

    // Gather every row a rerank can touch at any tested effort, then drop the corpus.
    let mut scratch = graph.scratch();
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut values: Vec<f16> = Vec::new();
    let mut inv_norms = Vec::new();
    for &ef in &efs {
        for q in &queries {
            for (row, _) in graph
                .candidates_with_norms(q, ef, count, None, &mut scratch)?
                .0
            {
                index.entry(row).or_insert_with(|| {
                    let r = &matrix.bytes[row as usize * dims * 2..(row as usize + 1) * dims * 2];
                    let v: Vec<f16> = r
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                        .collect();
                    let n = v
                        .iter()
                        .map(|x| x.to_f32() * x.to_f32())
                        .sum::<f32>()
                        .sqrt();
                    inv_norms.push(1. / n);
                    values.extend(v);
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
    let preps: Vec<Prep> = queries.iter().map(|q| graph.g43_prepare(q)).collect();
    let packed = variants
        .iter()
        .any(|v| v.kind == Kind::Aos)
        .then(|| graph.g43_pack(true));
    let tight = variants
        .iter()
        .any(|v| v.kind == Kind::AosTight)
        .then(|| graph.g43_pack(false));
    for (n, p) in [("aligned", &packed), ("tight", &tight)] {
        if let Some(p) = p {
            eprintln!(
                "{n}: stride {} B, {:.2} GB",
                p.stride(),
                p.bytes() as f64 / 1e9
            );
        }
    }
    let ctx = Ctx {
        graph: &graph,
        packed: packed.as_ref(),
        tight: tight.as_ref(),
        queries: &queries,
        normalized: &normalized,
        preps: &preps,
        store: &store,
        count,
        k,
    };

    for &ef in &efs {
        // Identity: every variant's walk equals the production walk, query by query.
        let mut st = (graph.scratch(), graph.g43_scratch());
        let (mut found, mut evals) = (0usize, 0usize);
        let prod = Variant {
            name: "prod".into(),
            kind: Kind::Prod,
            cfg: Cfg {
                bits: 0,
                codes: 3,
                links: false,
            },
        };
        #[allow(clippy::needless_range_loop)]
        for i in 0..nq {
            let (want, we) = ctx.walk(&prod, ef, i, &mut st);
            evals += we;
            let top = ctx.full(&prod, ef, i, &mut st);
            found += top.iter().filter(|r| truth[i].contains(r)).count();
            for v in variants.iter().filter(|v| v.kind != Kind::Prod) {
                let (got, ge) = ctx.walk(v, ef, i, &mut st);
                assert_eq!((&got, ge), (&want, we), "{} differs at query {i}", v.name);
                assert_eq!(ctx.full(v, ef, i, &mut st), top, "{} full differs", v.name);
            }
        }
        println!(
            "\nef {ef}: recall@{k} {:.4}, scored per query {:.0}; every variant identical to production",
            found as f64 / (nq * k) as f64,
            evals as f64 / nq as f64
        );
        // Throughput, rounds alternating order.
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
                            std::hint::black_box(ctx.full(v, ef, i, s));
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
            "| variant | walk q/s | vs prod | full q/s | vs prod | walk share of full | all runs (walk; full) |"
        );
        println!("|---|---:|---:|---:|---:|---:|---|");
        for v in &variants {
            let (w, f) = (
                modes
                    .contains(&"walk".to_string())
                    .then(|| med(&v.name, "walk")),
                modes
                    .contains(&"full".to_string())
                    .then(|| med(&v.name, "full")),
            );
            let base = |m: &str| {
                variants
                    .iter()
                    .find(|v| v.kind == Kind::Prod && modes.iter().any(|x| x == m))
                    .map(|p| med(&p.name, m))
            };
            let ratio = |x: Option<f64>, m: &str| match (x, base(m)) {
                (Some(x), Some(b)) => format!("{:.3}", x / b),
                _ => "-".into(),
            };
            let share = match (w, f) {
                (Some(w), Some(f)) => format!("{:.0}%", 100. * f / w),
                _ => "-".into(),
            };
            let all = |m: &str| {
                qps.get(&(v.name.clone(), m.to_string()))
                    .map(|x| x.iter().map(|y| y.round() as u64).collect::<Vec<_>>())
            };
            println!(
                "| {} | {} | {} | {} | {} | {} | {:?}; {:?} |",
                v.name,
                w.map_or("-".into(), |x| format!("{x:.0}")),
                ratio(w, "walk"),
                f.map_or("-".into(), |x| format!("{x:.0}")),
                ratio(f, "full"),
                share,
                all("walk"),
                all("full")
            );
        }
    }
    Ok(())
}
