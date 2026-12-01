//! Round G49 (experiment, not production): a base graph plus a delta graph, walked as two tiers
//! (today's plan) and as one stitched walk, measured in process on full NQ.
//!
//! The live set is the whole corpus, so `truth.npy` applies. A delta of `DELTA_PCT` percent holds
//! half rewrites (random base rows, same vectors, so the base's twins are shadowed) and half new
//! embeddings (random rows held out of the base).
//! Usage: g49_tiers DATA_DIR. Env: DELTA_PCT (5), THREADS (10), SECONDS (3), ROUNDS (3), TARGET
//! (0.965), M ("4" or a list), LAYOUT (random or block), UPCAP (8), BRIDGE_EF (64), SHORT ("30,40,60"), MONO (1), SEED (7).
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::{
    RoaringBitmap,
    warm_graph::{HotGraph, HotGraphBuilder, HotScratch, stitch::Stitched},
};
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
    fn row_bytes(&self, row: usize, out: &mut [u8]) {
        self.file
            .read_exact_at(out, self.offset + (row * self.dims * 2) as u64)
            .unwrap();
    }
}

/// Exact-rerank rows, gathered ahead of a timed run (the f16 values and 1 / norm of each row).
#[derive(Default)]
struct Store {
    index: HashMap<u32, usize>,
    values: Vec<f16>,
    inv: Vec<f32>,
}
impl Store {
    fn ensure(&mut self, corpus: &Corpus, rows: impl Iterator<Item = u32>) {
        let mut buf = vec![0u8; corpus.dims * 2];
        for r in rows {
            if self.index.contains_key(&r) {
                continue;
            }
            corpus.row_bytes(r as usize, &mut buf);
            let v: Vec<f16> = buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b))
                .collect();
            self.inv.push(
                1. / v
                    .iter()
                    .map(|x| x.to_f32() * x.to_f32())
                    .sum::<f32>()
                    .sqrt(),
            );
            self.values.extend(v);
            self.index.insert(r, self.inv.len() - 1);
        }
    }
    /// The exact top `k` of `rows` for a normalized query, nearest first.
    fn top(&self, q: &[f32], rows: &[u32], k: usize, dims: usize) -> Vec<u32> {
        let mut h: Vec<(f32, u32)> = rows
            .iter()
            .map(|&r| {
                let i = self.index[&r];
                let v = &self.values[i * dims..(i + 1) * dims];
                let d: f32 = v.iter().zip(q).map(|(a, b)| a.to_f32() * b).sum();
                (1. - d * self.inv[i], r)
            })
            .collect();
        h.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        h.truncate(k);
        h.into_iter().map(|x| x.1).collect()
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn build(
    pool: &rayon::ThreadPool,
    corpus: &Corpus,
    ids: &[u32],
) -> Result<HotGraph, Box<dyn std::error::Error>> {
    let mut b = HotGraphBuilder::new(corpus.dims, ids.len())?;
    let row = corpus.dims * 2;
    for chunk in ids.chunks(50_000) {
        let mut buf = vec![0u8; chunk.len() * row];
        buf.par_chunks_mut(row)
            .zip(chunk.par_iter())
            .for_each(|(o, &id)| corpus.row_bytes(id as usize, o));
        b.append(chunk, &buf, &|| false)?;
    }
    Ok(pool.install(|| b.finish(&|| false))?)
}

/// The beam a tier of `rows` rows walks at shared effort `ef` (the engine's `tier_ef`).
fn tier_ef(rows: usize, ef: usize) -> usize {
    let share = (rows as f64 / 1_000_000.).min(1.).powf(0.25);
    ((ef as f64 * share).ceil() as usize).clamp(64.min(ef), ef)
}

type Cands<'a, S> = Box<dyn Fn(usize, usize, &mut S) -> Vec<u32> + Sync + 'a>;

struct Ctx<'a> {
    pool: &'a rayon::ThreadPool,
    corpus: &'a Corpus,
    normalized: &'a [Vec<f32>],
    truth: &'a [Vec<u32>],
    seconds: f64,
}

impl Ctx<'_> {
    /// Recall@10 of a plan at `ef`: candidate rows by the plan, exact rerank, against the truth.
    fn recall<S: Send>(
        &self,
        store: &mut Store,
        make: &(impl Fn() -> S + Sync),
        cands: &Cands<S>,
        ef: usize,
    ) -> f64 {
        let lists: Vec<Vec<u32>> = self.pool.install(|| {
            (0..self.normalized.len())
                .into_par_iter()
                .map_init(make, |s, i| cands(i, ef, s))
                .collect()
        });
        store.ensure(self.corpus, lists.iter().flatten().copied());
        let dims = self.corpus.dims;
        let found: usize = (0..lists.len())
            .into_par_iter()
            .map(|i| {
                let top = store.top(&self.normalized[i], &lists[i], 10, dims);
                top.iter()
                    .filter(|r| self.truth[i].iter().take(10).any(|t| t == *r))
                    .count()
            })
            .sum();
        found as f64 / (lists.len() * 10) as f64
    }
    /// Recall@10 split by what the truth row is (new, rewritten, or plain), and the number of
    /// queries whose candidates list a row twice (a shadowed twin leaking would show here).
    fn classes<S: Send>(
        &self,
        store: &mut Store,
        make: &(impl Fn() -> S + Sync),
        cands: &Cands<S>,
        ef: usize,
        is_new: &RoaringBitmap,
        dead: &RoaringBitmap,
    ) -> ([(usize, usize); 3], usize) {
        let lists: Vec<Vec<u32>> = self.pool.install(|| {
            (0..self.normalized.len())
                .into_par_iter()
                .map_init(make, |s, i| cands(i, ef, s))
                .collect()
        });
        store.ensure(self.corpus, lists.iter().flatten().copied());
        let dims = self.corpus.dims;
        let mut acc = [(0usize, 0usize); 3];
        let mut dups = 0;
        for i in 0..lists.len() {
            let mut sorted = lists[i].clone();
            sorted.sort_unstable();
            sorted.dedup();
            dups += usize::from(sorted.len() != lists[i].len());
            let top = store.top(&self.normalized[i], &lists[i], 10, dims);
            for t in self.truth[i].iter().take(10) {
                let c = if is_new.contains(*t) {
                    0
                } else if dead.contains(*t) {
                    1
                } else {
                    2
                };
                acc[c].1 += 1;
                acc[c].0 += usize::from(top.contains(t));
            }
        }
        (acc, dups)
    }
    fn match_ef<S: Send>(
        &self,
        store: &mut Store,
        make: &(impl Fn() -> S + Sync),
        cands: &Cands<S>,
        target: f64,
    ) -> (usize, f64) {
        let (mut lo, mut hi) = (30usize, 600usize);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.recall(store, make, cands, mid) >= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        (lo, self.recall(store, make, cands, lo))
    }
    /// Walk plus exact rerank, on `threads` threads, q/s.
    fn throughput<S: Send>(
        &self,
        store: &Store,
        threads: usize,
        make: &(impl Fn() -> S + Sync),
        cands: &Cands<S>,
        ef: usize,
    ) -> f64 {
        let nq = self.normalized.len();
        let dims = self.corpus.dims;
        let t0 = Instant::now();
        let total: usize = std::thread::scope(|s| {
            (0..threads)
                .map(|th| {
                    s.spawn(move || {
                        let mut st = make();
                        let mut n = 0;
                        while t0.elapsed().as_secs_f64() < self.seconds {
                            let i = (th * 131 + n) % nq;
                            let rows = cands(i, ef, &mut st);
                            std::hint::black_box(store.top(&self.normalized[i], &rows, 10, dims));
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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: g49_tiers DATA_DIR")?;
    let dir = Path::new(&dir);
    let (corpus, rows) = Corpus::open(&dir.join("corpus.f16"))?;
    let dims = corpus.dims;
    let queries = data::Matrix::load(&dir.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth: Vec<Vec<u32>> =
        data::Matrix::load(&dir.join("truth.npy"), "<i4", 4, usize::MAX)?.truth();
    let pct: f64 = env("DELTA_PCT", 5.);
    let threads: usize = env("THREADS", 10);
    let seconds: f64 = env("SECONDS", 3.);
    let rounds: usize = env("ROUNDS", 3);
    let target: f64 = env("TARGET", 0.965);
    let ms: Vec<usize> = std::env::var("M")
        .unwrap_or("4".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let upcap: usize = env("UPCAP", 8);
    let bridge_ef: usize = env("BRIDGE_EF", 64);
    let mono: usize = env("MONO", 1);
    let seed: u64 = env("SEED", 7);
    let shorts: Vec<usize> = std::env::var("SHORT")
        .unwrap_or("30,40,60".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let normalized: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();

    // Which rows are rewritten (same vector, base twin shadowed) and which are new (not in the base).
    let delta_rows = (rows as f64 * pct / 100.) as usize;
    let half = delta_rows / 2;
    let mut order: Vec<u32> = (0..rows as u32).collect();
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    if std::env::var("LAYOUT").is_ok_and(|v| v == "block") {
        // New rows are the last block and rewrites the block before it (G31's shape).
        order = (0..rows as u32).rev().collect();
    } else {
        for i in 0..half * 2 {
            let j = i + (rng.next() % (rows - i) as u64) as usize;
            order.swap(i, j);
        }
    }
    let mut new_rows: Vec<u32> = order[..half].to_vec();
    let mut rewritten: Vec<u32> = order[half..half * 2].to_vec();
    new_rows.sort_unstable();
    rewritten.sort_unstable();
    let is_new: RoaringBitmap = new_rows.iter().copied().collect();
    let base_ids: Vec<u32> = (0..rows as u32).filter(|r| !is_new.contains(*r)).collect();
    let mut delta_ids: Vec<u32> = new_rows.iter().chain(&rewritten).copied().collect();
    delta_ids.sort_unstable();
    let dead: RoaringBitmap = rewritten.iter().copied().collect();
    let mut base_live: RoaringBitmap = base_ids.iter().copied().collect();
    base_live -= &dead;
    println!(
        "rows {rows}: base {} (dead {}), delta {} ({} new, {} rewritten), pct {pct}",
        base_ids.len(),
        dead.len(),
        delta_ids.len(),
        new_rows.len(),
        rewritten.len()
    );

    let t = Instant::now();
    let base = build(&pool, &corpus, &base_ids)?;
    println!("base built in {:.1}s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let delta = build(&pool, &corpus, &delta_ids)?;
    println!("delta built in {:.1}s", t.elapsed().as_secs_f64());
    let ctx = Ctx {
        pool: &pool,
        corpus: &corpus,
        normalized: &normalized,
        truth: &truth,
        seconds,
    };
    let mut store = Store::default();
    let nd = delta.len();

    // Arms of the two-tier plan (Round G49, the cheap arm): the delta's beam floor, how many rows
    // the delta walk returns, and a merged shortlist (0 = rerank every row of both tiers, today).
    let arms: Vec<(usize, usize, usize)> = std::env::var("ARMS")
        .unwrap_or("64:30:0".into())
        .split(',')
        .map(|a| {
            let p: Vec<usize> = a.split(':').map(|x| x.parse().unwrap()).collect();
            (p[0], p[1], p[2])
        })
        .collect();
    let tier_ef_at = |rows: usize, ef: usize, floor: usize| {
        let share = (rows as f64 / 1_000_000.).min(1.).powf(0.25);
        ((ef as f64 * share).ceil() as usize).clamp(floor.min(ef), ef)
    };
    type Two = (HotScratch, HotScratch);
    let make_two = || (base.scratch(), delta.scratch());
    let two_arm = |floor: usize, dcount: usize, merge: usize| -> Cands<Two> {
        let (base, delta, base_live, queries) = (&base, &delta, &base_live, &queries);
        Box::new(move |i, ef, s: &mut Two| {
            if merge == 0 {
                let mut rows: Vec<u32> = base
                    .candidates_with_norms(&queries[i], ef, 30, Some(base_live), &mut s.0)
                    .unwrap()
                    .0
                    .into_iter()
                    .map(|x| x.0)
                    .collect();
                rows.extend(
                    delta
                        .candidates_with_norms(
                            &queries[i],
                            tier_ef_at(nd, ef, floor),
                            dcount,
                            None,
                            &mut s.1,
                        )
                        .unwrap()
                        .0
                        .into_iter()
                        .map(|x| x.0),
                );
                rows
            } else {
                let mut all = base
                    .candidates_scored(&queries[i], ef, 30, Some(base_live), &mut s.0)
                    .unwrap();
                all.extend(
                    delta
                        .candidates_scored(
                            &queries[i],
                            tier_ef_at(nd, ef, floor),
                            dcount,
                            None,
                            &mut s.1,
                        )
                        .unwrap(),
                );
                all.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                all.truncate(merge);
                all.into_iter().map(|x| x.0).collect()
            }
        })
    };
    let two: Cands<Two> = two_arm(arms[0].0, arms[0].1, arms[0].2);
    // The base alone (no delta): a cost reference for the delta's share, not a valid answer.
    let make_one = || base.scratch();
    let base_only: Cands<HotScratch> = Box::new(|i, ef, s| {
        base.candidates_with_norms(&queries[i], ef, 30, Some(&base_live), s)
            .unwrap()
            .0
            .into_iter()
            .map(|x| x.0)
            .collect()
    });
    let delta_only: Cands<HotScratch> = Box::new(|i, ef, s| {
        delta
            .candidates_with_norms(&queries[i], tier_ef(nd, ef), 30, None, s)
            .unwrap()
            .0
            .into_iter()
            .map(|x| x.0)
            .collect()
    });

    if env("CHEAP", 0) > 0 {
        // The cheap arm: every `ARMS` entry (floor:delta rows returned:merged shortlist) at matched
        // recall, with the new-row recall and the 10-thread q/s, interleaved over the rounds.
        let report = |acc: ([(usize, usize); 3], usize)| {
            format!(
                "new {:.4}, rewritten {:.4}, plain {:.4}, repeats {}",
                acc.0[0].0 as f64 / acc.0[0].1.max(1) as f64,
                acc.0[1].0 as f64 / acc.0[1].1.max(1) as f64,
                acc.0[2].0 as f64 / acc.0[2].1.max(1) as f64,
                acc.1
            )
        };
        let (st, _) = Stitched::new(&base, &delta, dead.clone(), ms[0], upcap, bridge_ef)?;
        let make_st = || st.scratch();
        let (stp, qp) = (&st, &queries);
        let stitched_c: Cands<HotScratch> = Box::new(move |i, ef, s| {
            stp.candidates_with_norms(&qp[i], ef, 30, s)
                .unwrap()
                .0
                .into_iter()
                .map(|x| x.0)
                .collect()
        });
        let mut plans: Vec<(String, Cands<Two>, usize, f64)> = Vec::new();
        for &(floor, dcount, merge) in &arms {
            let c = two_arm(floor, dcount, merge);
            let (ef, r) = ctx.match_ef(&mut store, &make_two, &c, target);
            let acc = ctx.classes(&mut store, &make_two, &c, ef, &is_new, &dead);
            println!(
                "arm floor {floor} delta rows {dcount} merged {merge}: ef {ef} (delta beam {}), recall {r:.4}; {}",
                tier_ef_at(nd, ef, floor),
                report(acc)
            );
            plans.push((
                format!("floor {floor} rows {dcount} merge {merge}"),
                c,
                ef,
                r,
            ));
        }
        let (ef_s, r_s) = ctx.match_ef(&mut store, &make_st, &stitched_c, target);
        let acc = ctx.classes(&mut store, &make_st, &stitched_c, ef_s, &is_new, &dead);
        println!(
            "stitched m {}: ef {ef_s}, recall {r_s:.4}; {}",
            ms[0],
            report(acc)
        );
        let mut results: Vec<Vec<f64>> = vec![Vec::new(); plans.len() + 1];
        for _ in 0..rounds {
            for (k, (_, c, ef, _)) in plans.iter().enumerate() {
                results[k].push(ctx.throughput(&store, threads, &make_two, c, *ef));
            }
            results[plans.len()].push(ctx.throughput(&store, threads, &make_st, &stitched_c, ef_s));
        }
        let today = median(results[0].clone());
        let b_best = results[..plans.len()]
            .iter()
            .skip(1)
            .map(|r| median(r.clone()))
            .fold(0., f64::max);
        for (k, r) in results.iter().enumerate() {
            let name = plans
                .get(k)
                .map_or(format!("stitched m {}", ms[0]), |p| p.0.clone());
            println!(
                "{name}: {:.0} q/s (runs {:?}) = {:.2}x today",
                median(r.clone()),
                r.iter().map(|x| x.round() as u64).collect::<Vec<_>>(),
                median(r.clone()) / today
            );
        }
        let c = median(results[plans.len()].clone());
        println!(
            "stitched against the best cheap arm: {:.2}x",
            c / b_best.max(1.)
        );
        return Ok(());
    }
    println!("\n## Today's two-tier plan");
    println!("\n| ef | delta beam | recall@10 |\n|---:|---:|---:|");
    for ef in [64, 80, 100, 125, 150] {
        println!(
            "| {ef} | {} | {:.4} |",
            tier_ef(nd, ef),
            ctx.recall(&mut store, &make_two, &two, ef)
        );
    }
    let (ef_two, r_two) = ctx.match_ef(&mut store, &make_two, &two, target);
    println!(
        "\nmatched: ef {ef_two} (delta beam {}), recall {r_two:.4}",
        tier_ef(nd, ef_two)
    );

    let report = |label: &str, acc: ([(usize, usize); 3], usize)| {
        println!(
            "{label}: recall of new rows {:.4} ({}), rewritten rows {:.4} ({}), plain rows {:.4} ({}); queries with a repeated row: {}",
            acc.0[0].0 as f64 / acc.0[0].1.max(1) as f64,
            acc.0[0].1,
            acc.0[1].0 as f64 / acc.0[1].1.max(1) as f64,
            acc.0[1].1,
            acc.0[2].0 as f64 / acc.0[2].1.max(1) as f64,
            acc.0[2].1,
            acc.1
        );
    };
    report(
        "two tiers",
        ctx.classes(&mut store, &make_two, &two, ef_two, &is_new, &dead),
    );
    // Per-phase single-thread time at the matched ef (walk and rerank of each tier).
    {
        let nq = queries.len();
        let mut s = make_two();
        let (mut tb, mut td, mut rb, mut rd) = (0., 0., 0., 0.);
        let mut cache: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
        for pass in 0..2 {
            for i in 0..nq {
                let t = Instant::now();
                let b: Vec<u32> = base
                    .candidates_with_norms(&queries[i], ef_two, 30, Some(&base_live), &mut s.0)?
                    .0
                    .into_iter()
                    .map(|x| x.0)
                    .collect();
                let t1 = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let d: Vec<u32> = delta
                    .candidates_with_norms(&queries[i], tier_ef(nd, ef_two), 30, None, &mut s.1)?
                    .0
                    .into_iter()
                    .map(|x| x.0)
                    .collect();
                let t2 = t.elapsed().as_secs_f64();
                let t = Instant::now();
                std::hint::black_box(store.top(&normalized[i], &b, 10, dims));
                let t3 = t.elapsed().as_secs_f64();
                let t = Instant::now();
                std::hint::black_box(store.top(&normalized[i], &d, 10, dims));
                let t4 = t.elapsed().as_secs_f64();
                if pass == 1 {
                    tb += t1;
                    td += t2;
                    rb += t3;
                    rd += t4;
                }
                if pass == 0 {
                    cache.push((b, d));
                }
            }
        }
        let tot = tb + td + rb + rd;
        println!(
            "\nsingle-thread per query at ef {ef_two} (us): base walk {:.0}, base rerank {:.0}, delta walk {:.0}, delta rerank {:.0}, total {:.0}; delta share {:.1}%",
            tb / nq as f64 * 1e6,
            rb / nq as f64 * 1e6,
            td / nq as f64 * 1e6,
            rd / nq as f64 * 1e6,
            tot / nq as f64 * 1e6,
            (td + rd) / tot * 100.
        );
    }
    let run = |label: &str, f: &dyn Fn() -> f64| -> f64 {
        let runs: Vec<f64> = (0..rounds).map(|_| f()).collect();
        let med = median(runs.clone());
        println!(
            "{label}: {med:.0} q/s (runs {:?})",
            runs.iter().map(|x| x.round() as u64).collect::<Vec<_>>()
        );
        med
    };
    // Make sure the reference plans' rows are in the store.
    ctx.recall(&mut store, &make_one, &base_only, ef_two);
    ctx.recall(&mut store, &make_one, &delta_only, ef_two);
    println!("\n## Throughput at the matched ef, {threads} threads (walk + exact rerank)");
    let q_two = run("two tiers", &|| {
        ctx.throughput(&store, threads, &make_two, &two, ef_two)
    });
    let q_base = run("base walk alone (no delta; not a valid answer)", &|| {
        ctx.throughput(&store, threads, &make_one, &base_only, ef_two)
    });
    let q_delta = run("delta walk alone", &|| {
        ctx.throughput(&store, threads, &make_one, &delta_only, ef_two)
    });
    println!(
        "delta share by throughput: {:.1}% (1 - two/base = {:.1}% ; base alone is {:.2}x the two tiers)",
        (1. / q_two - 1. / q_base) * q_two * 100.,
        (1. - q_two / q_base) * 100.,
        q_base / q_two
    );
    let _ = q_delta;

    // The stitched walk, one beam and one shortlist.
    println!("\n## Stitched walk (one beam, one shortlist)");
    let mut best = (0.0f64, 0usize, 0usize, 0.0f64);
    for &m in &ms {
        let (stitched, stats) = Stitched::new(&base, &delta, dead.clone(), m, upcap, bridge_ef)?;
        println!(
            "\nbridges (m {m}, up cap {upcap}, ef {bridge_ef}): {} down, {} up on {} base nodes, {:.1}s, extra {:.0} MB",
            stats.down_links,
            stats.up_links,
            stats.base_nodes_with_up,
            stats.build_seconds,
            stitched.extra_bytes() as f64 / 1e6
        );
        let make_st = || stitched.scratch();
        for &short in &shorts {
            let (stitched, queries) = (&stitched, &queries);
            let st: Cands<HotScratch> = Box::new(move |i, ef, s| {
                stitched
                    .candidates_with_norms(&queries[i], ef, short, s)
                    .unwrap()
                    .0
                    .into_iter()
                    .map(|x| x.0)
                    .collect()
            });
            println!("\nm {m} shortlist {short}:\n\n| ef | recall@10 |\n|---:|---:|");
            for ef in [64, 100, 150] {
                println!(
                    "| {ef} | {:.4} |",
                    ctx.recall(&mut store, &make_st, &st, ef)
                );
            }
            let (ef, r) = ctx.match_ef(&mut store, &make_st, &st, target);
            println!("matched: ef {ef}, recall {r:.4}");
            report(
                "stitched",
                ctx.classes(&mut store, &make_st, &st, ef, &is_new, &dead),
            );
            let q = run(
                &format!("stitched m {m} ef {ef} shortlist {short}"),
                &|| ctx.throughput(&store, threads, &make_st, &st, ef),
            );
            println!(
                "  = {:.2}x two tiers (recall {r:.4} vs {r_two:.4})",
                q / q_two
            );
            if q > best.0 {
                best = (q, ef, short, r);
            }
        }
    }
    println!(
        "\nbest stitched: {:.0} q/s at ef {} shortlist {} recall {:.4}: {:.2}x two tiers",
        best.0,
        best.1,
        best.2,
        best.3,
        best.0 / q_two
    );

    if mono > 0 {
        println!("\n## One graph over every row (the ceiling: what a recluster gives)");
        let all: Vec<u32> = (0..rows as u32).collect();
        let t = Instant::now();
        let g = build(&pool, &corpus, &all)?;
        println!("mono built in {:.1}s", t.elapsed().as_secs_f64());
        let make_m = || g.scratch();
        let mono_c: Cands<HotScratch> = Box::new(|i, ef, s| {
            g.candidates_with_norms(&queries[i], ef, 30, None, s)
                .unwrap()
                .0
                .into_iter()
                .map(|x| x.0)
                .collect()
        });
        let (ef, r) = ctx.match_ef(&mut store, &make_m, &mono_c, target);
        println!("matched: ef {ef}, recall {r:.4}");
        let q = run(&format!("mono ef {ef}"), &|| {
            ctx.throughput(&store, threads, &make_m, &mono_c, ef)
        });
        println!("  = {:.2}x two tiers", q / q_two);
    }
    Ok(())
}
