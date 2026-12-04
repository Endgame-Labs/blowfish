//! Round BW39: opt-in profile of the phrase matcher on the MS MARCO fixture. Set BF_TEXT_EXPERIMENT to the directory that
//! `experiments::prepare_msmarco` filled (segment-0..4.bft, stats.json) and that holds workload.json.
use super::*;
use crate::tokenize;
use std::collections::HashMap;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(std::env::var_os("BF_TEXT_EXPERIMENT").expect("BF_TEXT_EXPERIMENT"))
}

/// Thread CPU nanoseconds.
fn cpu_ns() -> u64 {
    let s = std::fs::read_to_string("/proc/thread-self/schedstat").unwrap();
    s.split_whitespace().next().unwrap().parse().unwrap()
}

fn open_all() -> Vec<SegmentReader> {
    (0..5)
        .map(|i| {
            let bytes = std::fs::read(root().join(format!("segment-{i}.bft"))).unwrap();
            futures::executor::block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(bytes))))
                .unwrap()
        })
        .collect()
}

/// Common phrases (two and three tokens) from the first 100,000 passages, most frequent first.
fn common_phrases(params: &FtsParams) -> Vec<String> {
    use std::io::BufRead;
    let f = std::io::BufReader::new(std::fs::File::open(root().join("corpus.jsonl")).unwrap());
    let mut counts: HashMap<Vec<String>, u32> = HashMap::new();
    for line in f.lines().take(100_000) {
        let d: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let t: Vec<String> = tokenize(d["text"].as_str().unwrap(), params)
            .into_iter()
            .map(|t| t.text)
            .collect();
        for n in [2usize, 3] {
            for w in t.windows(n) {
                *counts.entry(w.to_vec()).or_default() += 1;
            }
        }
    }
    let mut by: Vec<_> = counts.into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let two = by.iter().filter(|(k, _)| k.len() == 2).take(60);
    let three = by.iter().filter(|(k, _)| k.len() == 3).take(40);
    two.chain(three).map(|(k, _)| k.join(" ")).collect()
}

/// The phrase matcher cut off after `stage`: 1 candidates, 2 + block fetch and posting decode, 3 + position decoding,
/// 4 + building the per-term trees, 5 the whole matcher (probes). Returns the rows only at stage 5.
async fn phrase_stage(r: &SegmentReader, query: &Query, stage: u32) -> io::Result<RoaringBitmap> {
    let mut candidates: Option<RoaringBitmap> = None;
    for token in &query.tokens {
        let Some(id) = r.term(&token.text).await? else {
            return Ok(RoaringBitmap::new());
        };
        let rows = r.bitmap(&[id]).await?;
        candidates = Some(match candidates.take() {
            Some(mut so_far) => {
                so_far &= rows;
                so_far
            }
            None => rows,
        });
        if candidates.as_ref().is_some_and(RoaringBitmap::is_empty) {
            return Ok(RoaringBitmap::new());
        }
    }
    let candidates = candidates.unwrap();
    if stage == 1 {
        return Ok(candidates);
    }
    let mut terms: BTreeMap<String, BTreeMap<u32, Vec<(u32, u32)>>> = BTreeMap::new();
    for term in query.exact_terms().keys() {
        let id = r.term(term).await?.unwrap();
        let meta = r.load([id]).await?.remove(&id).unwrap();
        let mut docs = BTreeMap::new();
        let blocks: Vec<_> = meta
            .blocks
            .iter()
            .filter(|b| candidates.range(b.first..=b.last).next().is_some())
            .collect();
        let results = try_join_all(blocks.iter().map(|b| async {
            let postings = r.postings(b, meta.df).await?;
            let raw = read_exact(
                &*r.source,
                b.positions..b.positions + b.positions_size as u64,
            )
            .await?;
            verify(&raw, b.positions_crc)?;
            Ok::<_, io::Error>((postings, raw))
        }))
        .await?;
        if stage >= 3 {
            for (postings, raw) in results {
                let mut decoder = positions::Decoder::new(&raw, r.compressed_positions)?;
                for (row, tf) in postings.iter().copied() {
                    let positions = decoder.document(tf)?;
                    if stage >= 4 && candidates.contains(row) {
                        docs.insert(row, positions);
                    }
                }
                decoder.finish()?;
            }
        }
        terms.insert((*term).to_owned(), docs);
    }
    if stage < 5 {
        return Ok(RoaringBitmap::new());
    }
    let first = &query.tokens[0];
    Ok(candidates
        .into_iter()
        .filter(|row| {
            terms[&first.text][row].iter().any(|&(element, position)| {
                query.tokens.iter().all(|q| {
                    let target = position as i64 + q.position as i64 - first.position as i64;
                    target >= 0
                        && target <= u32::MAX as i64
                        && terms[&q.text][row]
                            .binary_search(&(element, target as u32))
                            .is_ok()
                })
            })
        })
        .collect())
}

fn phrase_query(phrase: &str, params: &FtsParams) -> Query {
    Query::new(tokenize(phrase, params), false)
}

#[test]
#[ignore = "requires prepared corpus segments in BF_TEXT_EXPERIMENT"]
fn bw39_profile() {
    let params = FtsParams::default();
    let stats: CorpusStats =
        serde_json::from_slice(&std::fs::read(root().join("stats.json")).unwrap()).unwrap();
    let workload: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(root().join("workload.json")).unwrap()).unwrap();
    let nq: usize = std::env::var("BW39_Q")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let reps: usize = std::env::var("BW39_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let phrases = common_phrases(&params);
    eprintln!("phrases: {:?}", &phrases[..8]);
    let queries: Vec<(Query, Query)> = (0..nq)
        .map(|i| {
            let w = &workload[2 * i + 1];
            (
                phrase_query(&phrases[i % phrases.len()], &params),
                Query::new(
                    tokenize(w["request"]["rank_by"][2].as_str().unwrap(), &params),
                    false,
                ),
            )
        })
        .collect();
    let readers = open_all();
    let mut masks = Vec::new();
    // Warm everything once (also records the masks).
    for (p, _) in &queries {
        let mut all = Vec::new();
        for r in &readers {
            all.push(futures::executor::block_on(phrase_stage(r, p, 5)).unwrap());
        }
        masks.push(all);
    }
    let mut totals = [0u64; 6];
    let mut bm25 = 0u64;
    let mut rows = 0u64;
    for rep in 0..reps {
        for stage in 1..=5u32 {
            let t = cpu_ns();
            for (p, _) in &queries {
                for r in &readers {
                    std::hint::black_box(
                        futures::executor::block_on(phrase_stage(r, p, stage)).unwrap(),
                    );
                }
            }
            totals[stage as usize] += cpu_ns() - t;
        }
        let t = cpu_ns();
        for (i, (_, q)) in queries.iter().enumerate() {
            let threshold = SearchThreshold::new(10);
            for (j, r) in readers.iter().enumerate() {
                let (h, _) = futures::executor::block_on(r.search_internal(
                    q,
                    &stats,
                    &params,
                    10,
                    Some(&masks[i][j]),
                    SearchMode::Shared(&threshold, Extra::Plain),
                ))
                .unwrap();
                std::hint::black_box(h);
            }
        }
        bm25 += cpu_ns() - t;
        if rep == 0 {
            rows = masks.iter().flatten().map(|m| m.len()).sum();
        }
    }
    let per = |ns: u64| ns as f64 / reps as f64 / queries.len() as f64 / 1000.0;
    eprintln!(
        "matching rows per query (all segments): {}",
        rows / nq as u64
    );
    eprintln!(
        "us per query: s1 candidates {:.0}, s2 +fetch/postings {:.0}, s3 +position decode {:.0}, s4 +trees {:.0}, s5 +probe {:.0}, bm25 over mask {:.0}",
        per(totals[1]),
        per(totals[2]),
        per(totals[3]),
        per(totals[4]),
        per(totals[5]),
        per(bm25)
    );
}

/// A/B of today's matcher (`phrase_stage(.., 5)`, kept verbatim above) and the shipped streaming join, on common phrases,
/// thread CPU per query, alternating arms. `fresh` readers per arm pay the first-use costs of every block.
#[test]
#[ignore = "requires prepared corpus segments in BF_TEXT_EXPERIMENT"]
fn bw39_ab() {
    let params = FtsParams::default();
    let nq: usize = std::env::var("BW39_Q")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(500);
    let rounds: usize = std::env::var("BW39_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let phrases = common_phrases(&params);
    let queries: Vec<Query> = (0..nq)
        .map(|i| phrase_query(&phrases[i % phrases.len()], &params))
        .collect();
    let run = |readers: &[SegmentReader], new: bool| -> (u64, Vec<RoaringBitmap>) {
        let mut masks = Vec::new();
        let t = cpu_ns();
        for q in &queries {
            for r in readers {
                masks.push(if new {
                    futures::executor::block_on(r.contains_token_sequence(q)).unwrap()
                } else {
                    futures::executor::block_on(phrase_stage(r, q, 5)).unwrap()
                });
            }
        }
        (cpu_ns() - t, masks)
    };
    let per = |ns: u64| ns as f64 / queries.len() as f64 / 1000.0;
    let (mut fresh, mut warm) = (([Vec::new(), Vec::new()]), ([Vec::new(), Vec::new()]));
    for round in 0..rounds {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut reference: Option<Vec<RoaringBitmap>> = None;
        for arm in order {
            let readers = open_all();
            let (ns, masks) = run(&readers, arm == 1);
            fresh[arm].push(per(ns));
            let (ns2, masks2) = run(&readers, arm == 1);
            warm[arm].push(per(ns2));
            assert!(masks == masks2);
            match &reference {
                Some(m) => assert!(*m == masks, "masks differ between arms"),
                None => reference = Some(masks),
            }
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (fo, fn_, wo, wn) = (
        med(&mut fresh[0]),
        med(&mut fresh[1]),
        med(&mut warm[0]),
        med(&mut warm[1]),
    );
    eprintln!(
        "fresh readers: old {fo:.0} us/query, new {fn_:.0} us/query, ratio {:.3}",
        fn_ / fo
    );
    eprintln!(
        "warm readers:  old {wo:.0} us/query, new {wn:.0} us/query, ratio {:.3}",
        wn / wo
    );
    eprintln!("raw fresh {fresh:?} warm {warm:?}");
}
