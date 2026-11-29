//! Round G34: which edges of the warm graph does a walk ever use on its way to an exact top-10 hit,
//! and what does masking the rest buy? Builds the graph from DATA_DIR/corpus.f16, traces the training
//! half of the queries (even indexes), and measures held-out (odd) recall@10 and q/s per mask.
//! Usage: g34_mask DATA_DIR WORK_DIR
//! Env: ROWS, THREADS (16), BUILD_THREADS (10), SECONDS (6), ROUNDS (2), TRAIN_EF (100),
//! EFS ("80,100,125,160,200"), KS ("8,12,16"), MIN_EXP (1), ARMS (comma list of prefixes; default all).
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{HotGraph, HotGraphBuilder, HotScratch};
use half::f16;
use rayon::prelude::*;
use std::{
    collections::{HashMap, HashSet},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

const NONE: u32 = u32::MAX;
fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}
fn list(k: &str, d: &str) -> Vec<usize> {
    std::env::var(k)
        .unwrap_or_else(|_| d.into())
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect()
}

struct Trace {
    exp: Vec<AtomicU16>,
    sc: Vec<AtomicU16>,
    us: Vec<AtomicU16>,
    expansions: AtomicU64,
    scored: AtomicU64,
    useful_edges: AtomicU64,
    useful_expansions: AtomicU64,
    queries: usize,
}

type Provider<'a> = &'a (dyn Fn(usize) -> (Vec<f32>, Vec<u32>) + Sync);
fn trace(graph: &HotGraph, count: usize, provider: Provider, ef: usize, threads: usize) -> Trace {
    let n = graph.len();
    let t = Trace {
        exp: (0..n).map(|_| AtomicU16::new(0)).collect(),
        sc: (0..n * 34).map(|_| AtomicU16::new(0)).collect(),
        us: (0..n * 34).map(|_| AtomicU16::new(0)).collect(),
        expansions: AtomicU64::new(0),
        scored: AtomicU64::new(0),
        useful_edges: AtomicU64::new(0),
        useful_expansions: AtomicU64::new(0),
        queries: count,
    };
    let next = AtomicUsize::new(0);
    let (links, degrees) = graph.exp_links();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut scratch = graph.scratch();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= count {
                        break;
                    }
                    let (query, truth10) = provider(i);
                    let cur = std::cell::Cell::new(NONE);
                    let events = std::cell::RefCell::new(Vec::<(u32, u32)>::new());
                    let exps = std::cell::RefCell::new(Vec::<u32>::new());
                    let beam = graph
                        .exp_trace(
                            &query,
                            ef,
                            &mut scratch,
                            |u| {
                                cur.set(u);
                                exps.borrow_mut().push(u);
                            },
                            |v| events.borrow_mut().push((cur.get(), v)),
                        )
                        .unwrap();
                    let events = events.into_inner();
                    let parent: HashMap<u32, u32> = events.iter().map(|&(p, v)| (v, p)).collect();
                    let in_beam: HashSet<u32> = beam.iter().copied().collect();
                    let mut useful: HashSet<(u32, u32)> = HashSet::new();
                    let mut useful_nodes: HashSet<u32> = HashSet::new();
                    for &row in truth10.iter() {
                        if row as usize >= n {
                            continue;
                        }
                        let hit = graph.exp_node(row);
                        if !in_beam.contains(&hit) {
                            continue;
                        }
                        let mut v = hit;
                        while let Some(&p) = parent.get(&v) {
                            if p == NONE {
                                break;
                            }
                            useful.insert((p, v));
                            useful_nodes.insert(p);
                            v = p;
                        }
                    }
                    let slot = |u: u32, v: u32| {
                        links[u as usize][..degrees[u as usize] as usize]
                            .iter()
                            .position(|x| *x == v)
                            .unwrap()
                    };
                    for &u in exps.borrow().iter() {
                        t.exp[u as usize].fetch_add(1, Relaxed);
                    }
                    for &(p, v) in &events {
                        if p != NONE {
                            t.sc[p as usize * 34 + slot(p, v)].fetch_add(1, Relaxed);
                        }
                    }
                    for &(p, v) in &useful {
                        t.us[p as usize * 34 + slot(p, v)].fetch_add(1, Relaxed);
                    }
                    t.expansions.fetch_add(exps.borrow().len() as u64, Relaxed);
                    t.scored.fetch_add(events.len() as u64, Relaxed);
                    t.useful_edges.fetch_add(useful.len() as u64, Relaxed);
                    t.useful_expansions
                        .fetch_add(useful_nodes.len() as u64, Relaxed);
                }
            });
        }
    });
    t
}

/// Keep mask per node: bit s set keeps slot s. Nodes expanded fewer than `min_exp` times keep all.
fn masks(graph: &HotGraph, t: &Trace, k: usize, min_exp: u16) -> Vec<u64> {
    let (_, degrees) = graph.exp_links();
    (0..graph.len())
        .into_par_iter()
        .map(|u| {
            let d = degrees[u] as usize;
            let all = (1u64 << d) - 1;
            if t.exp[u].load(Relaxed) < min_exp {
                return all;
            }
            let mut keep = (1u64 << k.min(d)) - 1;
            for s in 0..d {
                if t.us[u * 34 + s].load(Relaxed) > 0 {
                    keep |= 1 << s;
                }
            }
            keep
        })
        .collect()
}
fn truncate_masks(graph: &HotGraph, k: usize) -> Vec<u64> {
    let (_, degrees) = graph.exp_links();
    degrees
        .iter()
        .map(|&d| (1u64 << k.min(d as usize)) - 1)
        .collect()
}

fn restore(graph: &mut HotGraph, path: &Path, degrees0: &[u8]) {
    let (links, degrees) = graph.exp_links_mut();
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(links.as_mut_ptr().cast::<u8>(), links.len() * 136)
    };
    std::fs::File::open(path)
        .unwrap()
        .read_exact(bytes)
        .unwrap();
    degrees.copy_from_slice(degrees0);
}
fn apply(graph: &mut HotGraph, keep: &[u64]) {
    let (links, degrees) = graph.exp_links_mut();
    links
        .par_iter_mut()
        .zip(degrees.par_iter_mut())
        .zip(keep.par_iter())
        .for_each(|((l, d), &k)| {
            let mut out = 0;
            for s in 0..*d as usize {
                if k >> s & 1 == 1 {
                    l[out] = l[s];
                    out += 1;
                }
            }
            *d = out as u8;
        });
}

struct Eval<'a> {
    graph: &'a HotGraph,
    queries: &'a [Vec<f32>],
    normalized: &'a [Vec<f32>],
    exact: &'a data::Vectors,
}
impl Eval<'_> {
    fn one(&self, scratch: &mut HotScratch, i: usize, ef: usize) -> (Vec<u32>, usize) {
        let (c, evals) = self
            .graph
            .candidates_with_norms(&self.queries[i], ef, 30, None, scratch)
            .unwrap();
        let mut hits: Vec<(f32, u32)> = c
            .into_iter()
            .map(|(r, _)| (self.exact.rerank(&self.normalized[i], r), r))
            .collect();
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        hits.truncate(10);
        (hits.into_iter().map(|h| h.1).collect(), evals)
    }
    fn recall(&self, idx: &[usize], truth: &[Vec<u32>], ef: usize, threads: usize) -> (f64, f64) {
        let next = AtomicUsize::new(0);
        let (found, evals) = (AtomicU64::new(0), AtomicU64::new(0));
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
                        let (hits, e) = self.one(&mut scratch, q, ef);
                        let f = hits.iter().filter(|h| truth[q][..10].contains(h)).count();
                        found.fetch_add(f as u64, Relaxed);
                        evals.fetch_add(e as u64, Relaxed);
                    }
                });
            }
        });
        (
            found.load(Relaxed) as f64 / (idx.len() * 10) as f64,
            evals.load(Relaxed) as f64 / idx.len() as f64,
        )
    }
    fn qps(&self, idx: &[usize], ef: usize, threads: usize, seconds: f64) -> f64 {
        let t0 = Instant::now();
        let total: usize = std::thread::scope(|s| {
            (0..threads)
                .map(|th| {
                    s.spawn(move || {
                        let mut scratch = self.graph.scratch();
                        let mut n = 0;
                        while t0.elapsed().as_secs_f64() < seconds {
                            self.one(&mut scratch, idx[(th * 131 + n) % idx.len()], ef);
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

fn describe(name: &str, t: &Trace, graph: &HotGraph) {
    let n = graph.len();
    let (_, degrees) = graph.exp_links();
    let q = t.queries as f64;
    let ex = t.expansions.load(Relaxed) as f64;
    println!(
        "[{name}] per query: {:.1} expansions, {:.0} edges scored ({:.1} per expansion), {:.1} useful edges, {:.1} expansions on a hit path",
        ex / q,
        t.scored.load(Relaxed) as f64 / q,
        t.scored.load(Relaxed) as f64 / ex,
        t.useful_edges.load(Relaxed) as f64 / q,
        t.useful_expansions.load(Relaxed) as f64 / q
    );
    let useful_frac = t.useful_edges.load(Relaxed) as f64 / t.scored.load(Relaxed) as f64;
    println!("[{name}] share of scored edge events that were useful {useful_frac:.4}");
    // Union-useful slots per expanded node, as a distribution.
    let bounds = [0usize, 1, 2, 4, 8, 16, 34];
    let mut hist = [0u64; 7];
    let mut weighted = [0u64; 7];
    let (mut nodes, mut ever_scored_slots, mut total_slots, mut union_useful) =
        (0u64, 0u64, 0u64, 0u64);
    let (mut exp_sum, mut deg_exp) = (0u64, 0u64);
    for u in 0..n {
        let e = t.exp[u].load(Relaxed) as u64;
        if e == 0 {
            continue;
        }
        nodes += 1;
        let d = degrees[u] as usize;
        let useful = (0..d)
            .filter(|s| t.us[u * 34 + s].load(Relaxed) > 0)
            .count();
        let scored = (0..d)
            .filter(|s| t.sc[u * 34 + s].load(Relaxed) > 0)
            .count();
        total_slots += d as u64;
        ever_scored_slots += scored as u64;
        union_useful += useful as u64;
        let b = bounds.iter().rposition(|&b| useful >= b).unwrap();
        hist[b] += 1;
        weighted[b] += e;
        exp_sum += e;
        deg_exp += e * d as u64;
    }
    println!(
        "[{name}] nodes expanded at least once: {nodes} of {n} ({:.1}%); mean degree there {:.1}, mean slots ever scored {:.1}, mean slots ever useful {:.2}",
        100. * nodes as f64 / n as f64,
        total_slots as f64 / nodes as f64,
        ever_scored_slots as f64 / nodes as f64,
        union_useful as f64 / nodes as f64
    );
    let labels = ["0", "1", "2-3", "4-7", "8-15", "16+", ""];
    for b in 0..6 {
        println!(
            "[{name}]   useful slots {:>5}: {:>8} nodes ({:5.1}%), {:5.1}% of expansions",
            labels[b],
            hist[b],
            100. * hist[b] as f64 / nodes as f64,
            100. * weighted[b] as f64 / exp_sum as f64
        );
    }
    println!(
        "[{name}] expansion-weighted degree {:.1}",
        deg_exp as f64 / exp_sum as f64
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (dir, work) = (Path::new(&args[1]), Path::new(&args[2]));
    let rows_limit: usize = env("ROWS", usize::MAX);
    let threads: usize = env("THREADS", 16);
    let seconds: f64 = env("SECONDS", 6.);
    let rounds: usize = env("ROUNDS", 2);
    let train_ef: usize = env("TRAIN_EF", 100);
    let min_exp: u16 = env("MIN_EXP", 1);
    let efs = list("EFS", "80,100,125,160,200");
    let ks = list("KS", "8,12,16");
    let arm_filter: Vec<String> = std::env::var("ARMS")
        .map(|s| s.split(',').map(String::from).collect())
        .unwrap_or_default();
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
    let mut graph = pool.install(|| builder.finish(&|| false))?;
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
    let links_path = work.join("links.bin");
    {
        let (links, _) = graph.exp_links();
        let bytes =
            unsafe { std::slice::from_raw_parts(links.as_ptr().cast::<u8>(), links.len() * 136) };
        std::fs::File::create(&links_path)?.write_all(bytes)?;
    }
    let degrees0: Vec<u8> = graph.exp_links().1.to_vec();
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();
    let nq = queries.len();
    let train: Vec<usize> = (0..nq).step_by(2).collect();
    let held: Vec<usize> = (1..nq).step_by(2).collect();

    // Step 1a: the trace on the training half.
    let nq_provider = |idx: Vec<usize>| {
        let (queries, truth) = (queries.clone(), truth.clone());
        move |i: usize| (queries[idx[i]].clone(), truth[idx[i]][..10].to_vec())
    };
    let train_provider = nq_provider(train.clone());
    let held_provider = nq_provider(held.clone());
    let tr = trace(&graph, train.len(), &train_provider, train_ef, threads);
    describe(&format!("train ef{train_ef}"), &tr, &graph);
    let th = trace(&graph, held.len(), &held_provider, train_ef, threads);
    // Self traces: sampled corpus vectors as queries, with the walk's own top ten as the winners.
    let mut selfs: Vec<(usize, Trace)> = Vec::new();
    for &count in &list("SELF", "") {
        let truth_ef: usize = env("SELF_TRUTH_EF", 300);
        let stride = (rows / count).max(1);
        let exact_ref = &exact;
        let graph_ref = &graph;
        let provider = move |i: usize| {
            let row = ((i * stride + 7) % rows) as u32;
            let q = exact_ref.normalized(row);
            let mut scratch = graph_ref.scratch();
            let (c, _) = graph_ref
                .candidates_with_norms(&q, truth_ef, truth_ef, None, &mut scratch)
                .unwrap();
            let mut hits: Vec<(f32, u32)> = c
                .into_iter()
                .map(|(r, _)| (exact_ref.rerank(&q, r), r))
                .collect();
            hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let winners: Vec<u32> = hits
                .into_iter()
                .map(|h| h.1)
                .filter(|r| *r != row)
                .take(10)
                .collect();
            (q, winners)
        };
        let t0 = Instant::now();
        let ts = trace(&graph, count, &provider, train_ef, threads);
        println!(
            "self trace of {count} vectors took {:.1}s",
            t0.elapsed().as_secs_f64()
        );
        describe(&format!("self{count}"), &ts, &graph);
        selfs.push((count, ts));
    }
    // Coverage: held-out expansions at nodes the training half expanded.
    let (mut covered, mut all) = (0u64, 0u64);
    for u in 0..graph.len() {
        let e = th.exp[u].load(Relaxed) as u64;
        all += e;
        if tr.exp[u].load(Relaxed) >= min_exp {
            covered += e;
        }
    }
    println!(
        "held-out expansions at nodes the training half expanded (>= {min_exp}): {:.1}%",
        100. * covered as f64 / all as f64
    );
    for (count, ts) in &selfs {
        let (mut covered, mut shared, mut held_useful) = (0u64, 0u64, 0u64);
        let (_, degrees) = graph.exp_links();
        for u in 0..graph.len() {
            let e = th.exp[u].load(Relaxed) as u64;
            if ts.exp[u].load(Relaxed) >= min_exp {
                covered += e;
            }
            for s in 0..degrees[u] as usize {
                if th.us[u * 34 + s].load(Relaxed) > 0 {
                    held_useful += 1;
                    if ts.us[u * 34 + s].load(Relaxed) > 0 {
                        shared += 1;
                    }
                }
            }
        }
        println!(
            "self{count}: held-out expansions at nodes it expanded {:.1}%; held-out useful pairs also useful in it {:.1}%",
            100. * covered as f64 / all as f64,
            100. * shared as f64 / held_useful as f64
        );
    }
    // Held-out useful edges that the training half also found useful.
    let (mut held_useful, mut held_useful_in_train) = (0u64, 0u64);
    let (_, degrees) = graph.exp_links();
    for u in 0..graph.len() {
        for s in 0..degrees[u] as usize {
            if th.us[u * 34 + s].load(Relaxed) > 0 {
                held_useful += 1;
                if tr.us[u * 34 + s].load(Relaxed) > 0 {
                    held_useful_in_train += 1;
                }
            }
        }
    }
    println!(
        "held-out useful (node, slot) pairs: {held_useful}; also useful in training: {:.1}%",
        100. * held_useful_in_train as f64 / held_useful as f64
    );

    // Arms.
    let mut arms: Vec<(String, Option<Vec<u64>>)> = vec![("base".into(), None)];
    for &k in &ks {
        arms.push((format!("trunc{k}"), Some(truncate_masks(&graph, k))));
        arms.push((format!("train{k}"), Some(masks(&graph, &tr, k, min_exp))));
        arms.push((format!("oracle{k}"), Some(masks(&graph, &th, k, min_exp))));
        for (count, ts) in &selfs {
            arms.push((
                format!("self{count}-{k}"),
                Some(masks(&graph, ts, k, min_exp)),
            ));
        }
    }
    arms.retain(|(name, _)| {
        arm_filter.is_empty() || arm_filter.iter().any(|f| name.starts_with(f.as_str()))
    });
    let mut results: HashMap<(String, usize), Vec<f64>> = HashMap::new();
    let mut recalls: HashMap<(String, usize), (f64, f64)> = HashMap::new();
    for round in 0..rounds {
        let order: Vec<usize> = if round % 2 == 0 {
            (0..arms.len()).collect()
        } else {
            (0..arms.len()).rev().collect()
        };
        for ai in order {
            let (name, mask) = &arms[ai];
            restore(&mut graph, &links_path, &degrees0);
            if let Some(m) = mask {
                apply(&mut graph, m);
            }
            let (_, degs) = graph.exp_links();
            let mean_deg = degs.iter().map(|&d| d as f64).sum::<f64>() / degs.len() as f64;
            let weighted = {
                let (mut s, mut e) = (0f64, 0f64);
                for u in 0..degs.len() {
                    let x = th.exp[u].load(Relaxed) as f64;
                    s += x * degs[u] as f64;
                    e += x;
                }
                s / e
            };
            let ev = Eval {
                graph: &graph,
                queries: &queries,
                normalized: &normalized,
                exact: &exact,
            };
            for &ef in &efs {
                if round == 0 {
                    let (r, e) = ev.recall(&held, &truth, ef, threads);
                    recalls.insert((name.clone(), ef), (r, e));
                }
                let q = ev.qps(&held, ef, threads, seconds);
                results.entry((name.clone(), ef)).or_default().push(q);
                let (r, e) = recalls[&(name.clone(), ef)];
                println!(
                    "arm={name} round={round} ef={ef} mean_deg={mean_deg:.1} exp_weighted_deg={weighted:.1} recall10={r:.4} evals/q={e:.0} qps={q:.0}"
                );
            }
        }
    }
    println!("--- summary (held-out half, median of rounds) ---");
    for (name, _) in &arms {
        for &ef in &efs {
            let mut v = results[&(name.clone(), ef)].clone();
            v.sort_by(|a, b| a.total_cmp(b));
            let (r, e) = recalls[&(name.clone(), ef)];
            println!(
                "{name:>10} ef={ef:<4} recall@10 {r:.4} evals/q {e:5.0} q/s {:.0} ({:?})",
                v[v.len() / 2],
                v.iter().map(|x| x.round()).collect::<Vec<_>>()
            );
        }
    }
    let _ = std::fs::remove_file(&links_path);
    Ok(())
}
