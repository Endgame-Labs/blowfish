//! Round BW37 kill test: reuse exact small-term scores across queries (opt-in).
//!
//! Needs the segments of `prepare_msmarco` in `BF_TEXT_EXPERIMENT`. Run with
//! `cargo test --release -p bf-text --lib bw37_measure -- --ignored --nocapture`.
use super::*;
use std::sync::atomic::Ordering::Relaxed;

fn cpu_ns() -> u64 {
    std::fs::read_to_string("/proc/thread-self/schedstat")
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn run(
    readers: &[SegmentReader],
    queries: &[Query],
    stats: &CorpusStats,
    params: &FtsParams,
) -> (Vec<Vec<SearchHit>>, Vec<u64>) {
    let mut all = Vec::new();
    let mut cpu = Vec::new();
    for query in queries {
        let threshold = SearchThreshold::new(10);
        let c0 = cpu_ns();
        let mut hits = Vec::new();
        for (i, reader) in readers.iter().enumerate() {
            let (found, _) = futures::executor::block_on(reader.search_internal(
                query,
                stats,
                params,
                10,
                None,
                SearchMode::Shared(&threshold),
            ))
            .unwrap();
            hits.extend(found.into_iter().map(|mut h| {
                h.row += i as u32 * 200_000;
                h
            }));
        }
        hits.sort_unstable_by(|a, b| b.cmp(a));
        hits.truncate(10);
        cpu.push(cpu_ns() - c0);
        all.push(hits);
    }
    (all, cpu)
}

#[test]
#[ignore = "requires prepared corpus segments in BF_TEXT_EXPERIMENT"]
fn bw37_measure() {
    let root = std::path::PathBuf::from(std::env::var_os("BF_TEXT_EXPERIMENT").unwrap());
    let params = FtsParams::default();
    let stats: CorpusStats =
        serde_json::from_slice(&std::fs::read(root.join("stats.json")).unwrap()).unwrap();
    let readers: Vec<SegmentReader> = (0..5)
        .map(|i| {
            futures::executor::block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(
                std::fs::read(root.join(format!("segment-{i}.bft"))).unwrap(),
            ))))
            .unwrap()
        })
        .collect();
    let workload: Vec<serde_json::Value> = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../bench/scale/data/bm25-msmarco.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let pick = |odd: bool| -> Vec<Query> {
        workload
            .iter()
            .enumerate()
            .filter(|(i, _)| (i % 2 == 1) == odd)
            .map(|(_, w)| {
                Query::new(
                    crate::tokenize(w["request"]["rank_by"][2].as_str().unwrap(), &params),
                    false,
                )
            })
            .collect()
    };
    let held = pick(true);
    let warm = pick(false);
    if let Some(c) = std::env::var_os("BW37_CAP") {
        crate::scoring::BW37_CAP.store(c.to_str().unwrap().parse().unwrap(), Relaxed);
    }
    let total = |v: &[u64]| v.iter().sum::<u64>() as f64 / v.len() as f64 / 1000.0;
    // Baseline: switch off, two warm passes, then three timed passes.
    crate::scoring::BW37_ON.store(false, Relaxed);
    run(&readers, &held, &stats, &params);
    let (truth, _) = run(&readers, &held, &stats, &params);
    let mut base = Vec::new();
    for _ in 0..3 {
        let (h, c) = run(&readers, &held, &stats, &params);
        assert_eq!(h, truth);
        base.push(total(&c));
    }
    eprintln!("baseline_us_per_query={base:?}");
    // Reuse across a separate warm-up set: cache built by the even queries only.
    crate::scoring::BW37_ON.store(true, Relaxed);
    for r in &readers {
        r.saturation(&stats, &params)
            .scores
            .write()
            .unwrap()
            .map
            .clear();
    }
    run(&readers, &warm, &stats, &params);
    let sizes = |readers: &[SegmentReader]| -> (usize, usize) {
        readers.iter().fold((0, 0), |(n, b), r| {
            let c = r.saturation(&stats, &params);
            let c = c.scores.read().unwrap();
            (n + c.map.len(), b + c.bytes)
        })
    };
    let (n0, b0) = sizes(&readers);
    eprintln!("after_warmup_set: entries={n0} bytes={b0}");
    crate::scoring::BW37_STATS[0].store(0, Relaxed);
    crate::scoring::BW37_STATS[1].store(0, Relaxed);
    let (h, c) = run(&readers, &held, &stats, &params);
    assert_eq!(h, truth, "identical ordered ids and score bits");
    let (miss, hit) = (
        crate::scoring::BW37_STATS[0].load(Relaxed),
        crate::scoring::BW37_STATS[1].load(Relaxed),
    );
    let (n1, b1) = sizes(&readers);
    eprintln!(
        "held_stream_cold_from_warmup: small_term_uses={} hits={hit} ({:.1}%) cpu_us={:.1} entries_after={n1} bytes_after={b1}",
        hit + miss,
        100.0 * hit as f64 / (hit + miss) as f64,
        total(&c)
    );
    // Fully warm: every held-out term cached.
    let mut warm_cpu = Vec::new();
    crate::scoring::BW37_STATS[0].store(0, Relaxed);
    crate::scoring::BW37_STATS[1].store(0, Relaxed);
    for _ in 0..3 {
        let (h, c) = run(&readers, &held, &stats, &params);
        assert_eq!(h, truth);
        warm_cpu.push(total(&c));
    }
    eprintln!(
        "fully_warm_us_per_query={warm_cpu:?} misses={} hits={}",
        crate::scoring::BW37_STATS[0].load(Relaxed),
        crate::scoring::BW37_STATS[1].load(Relaxed)
    );
    // Interleaved A/B for fairness.
    let mut a = Vec::new();
    let mut b = Vec::new();
    for _ in 0..4 {
        crate::scoring::BW37_ON.store(false, Relaxed);
        a.push(total(&run(&readers, &held, &stats, &params).1));
        crate::scoring::BW37_ON.store(true, Relaxed);
        b.push(total(&run(&readers, &held, &stats, &params).1));
    }
    eprintln!("ab_off={a:?} ab_on={b:?}");
    let (n2, b2) = sizes(&readers);
    eprintln!("final entries={n2} bytes={b2}");
}
