//! Round BW40: opt-in measurement of multi-token boolean filters on the MS MARCO fixture. Set BF_TEXT_EXPERIMENT to the
//! directory that `experiments::prepare_msmarco` filled (segment-0..4.bft, corpus.jsonl) and that holds workload.json.
use super::*;
use crate::tokenize;
use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

fn root() -> PathBuf {
    PathBuf::from(std::env::var_os("BF_TEXT_EXPERIMENT").expect("BF_TEXT_EXPERIMENT"))
}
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

/// Tiny deterministic generator (xorshift), so every build draws the same queries.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize
    }
}

struct Shapes {
    /// (name, is phrase, queries)
    all: Vec<(&'static str, bool, Vec<Query>)>,
}

fn shapes(n: usize) -> Shapes {
    use std::io::BufRead;
    let params = FtsParams::default();
    let f = std::io::BufReader::new(std::fs::File::open(root().join("corpus.jsonl")).unwrap());
    let mut counts: HashMap<String, u32> = HashMap::new();
    let mut passages: Vec<Vec<String>> = Vec::new();
    for (i, line) in f.lines().take(200_000).enumerate() {
        let d: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let t: Vec<String> = tokenize(d["text"].as_str().unwrap(), &params)
            .into_iter()
            .map(|t| t.text)
            .collect();
        if i < 100_000 {
            for w in &t {
                *counts.entry(w.clone()).or_default() += 1;
            }
        } else if i % 5 == 0 {
            passages.push(t);
        }
    }
    let mut by: Vec<_> = counts.iter().map(|(k, v)| (k.clone(), *v)).collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let dense: Vec<String> = by.iter().take(40).map(|x| x.0.clone()).collect();
    let rare: Vec<String> = by
        .iter()
        .filter(|x| (30..=300).contains(&x.1))
        .map(|x| x.0.clone())
        .collect();
    let mid: Vec<String> = by
        .iter()
        .filter(|x| (300..=3000).contains(&x.1))
        .map(|x| x.0.clone())
        .collect();
    eprintln!(
        "dense {} rare {} mid {} (df over 100k passages)",
        dense.len(),
        rare.len(),
        mid.len()
    );
    let q = |words: &[&String]| {
        Query::new(
            words
                .iter()
                .enumerate()
                .map(|(i, w)| Token {
                    text: (*w).clone(),
                    position: i as u32,
                    element: 0,
                })
                .collect(),
            false,
        )
    };
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let pick = |v: &Vec<String>, rng: &mut Rng| -> String { v[rng.next() % v.len()].clone() };
    // Natural queries: consecutive content words of the MS MARCO workload.
    let workload: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(root().join("workload.json")).unwrap()).unwrap();
    let words: Vec<Vec<String>> = workload
        .iter()
        .map(|w| {
            let mut seen = Vec::new();
            for t in tokenize(w["request"]["rank_by"][2].as_str().unwrap(), &params) {
                if t.text.len() > 2 && !seen.contains(&t.text) {
                    seen.push(t.text);
                }
            }
            seen
        })
        .collect();
    let natural = |k: usize| -> Vec<Query> {
        words
            .iter()
            .filter(|w| w.len() >= k)
            .take(n)
            .map(|w| q(&w[..k].iter().collect::<Vec<_>>()))
            .collect()
    };
    let mut draw = |name_tokens: &dyn Fn(&mut Rng) -> Vec<String>| -> Vec<Query> {
        (0..n)
            .map(|_| {
                let w = name_tokens(&mut rng);
                q(&w.iter().collect::<Vec<_>>())
            })
            .collect()
    };
    let dense3 = draw(&|r| {
        let mut w = Vec::new();
        while w.len() < 3 {
            let t = pick(&dense, r);
            if !w.contains(&t) {
                w.push(t);
            }
        }
        w
    });
    let rare_dense_dense = draw(&|r| vec![pick(&rare, r), pick(&dense, r), pick(&dense, r)]);
    let mid_dense_dense = draw(&|r| vec![pick(&mid, r), pick(&dense, r), pick(&dense, r)]);
    let rare_dense = draw(&|r| vec![pick(&dense, r), pick(&rare, r)]);
    let mut window = |len: usize| -> Vec<Query> {
        (0..n)
            .map(|_| {
                let p = &passages[rng.next() % passages.len()];
                let at = rng.next() % (p.len().saturating_sub(len).max(1));
                q(&p[at..(at + len).min(p.len())].iter().collect::<Vec<_>>())
            })
            .collect()
    };
    let (phr2, phr3) = (window(2), window(3));
    let common = |len: usize| -> Vec<Query> {
        let mut c: HashMap<Vec<String>, u32> = HashMap::new();
        for p in passages.iter().take(20_000) {
            for w in p.windows(len) {
                *c.entry(w.to_vec()).or_default() += 1;
            }
        }
        let mut v: Vec<_> = c.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.into_iter()
            .take(n.min(50))
            .map(|(k, _)| q(&k.iter().collect::<Vec<_>>()))
            .collect()
    };
    Shapes {
        all: vec![
            ("all2-natural", false, natural(2)),
            ("all3-natural", false, natural(3)),
            ("all2-dense+rare", false, rare_dense),
            ("all3-rare+2dense", false, rare_dense_dense),
            ("all3-mid+2dense", false, mid_dense_dense),
            ("all3-dense", false, dense3),
            ("phr2-corpus", true, phr2),
            ("phr3-corpus", true, phr3),
            ("phr2-common", true, common(2)),
            ("phr3-common", true, common(3)),
        ],
    }
}

/// Today's (v0.1.104) candidate walk: tokens in query order, every block of each token's every term.
async fn old_all(r: &SegmentReader, query: &Query) -> io::Result<RoaringBitmap> {
    let handles = r.token_handles(query).await?;
    let mut result: Option<RoaringBitmap> = None;
    for ids in handles {
        let rows = r.bitmap(&ids).await?;
        let rows = match result.take() {
            Some(mut so_far) => {
                so_far &= rows;
                so_far
            }
            None => rows,
        };
        let empty = rows.is_empty();
        result = Some(rows);
        if empty {
            break;
        }
    }
    Ok(result.unwrap_or_else(|| (0..r.num_docs()).collect()))
}

/// Today's phrase candidates.
async fn old_candidates(r: &SegmentReader, query: &Query) -> io::Result<RoaringBitmap> {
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
    Ok(candidates.unwrap())
}

async fn new_candidates(r: &SegmentReader, query: &Query) -> io::Result<RoaringBitmap> {
    let mut texts: Vec<&str> = query.tokens.iter().map(|t| t.text.as_str()).collect();
    texts.sort_unstable();
    texts.dedup();
    let ids = try_join_all(texts.iter().map(|t| r.term(t))).await?;
    let Some(groups) = ids
        .into_iter()
        .map(|id| id.map(|id| vec![id]))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(RoaringBitmap::new());
    };
    r.intersect_groups(&groups).await
}

#[derive(Default, Clone, Copy)]
struct Counts {
    blocks: u64,
    bytes: u64,
}
impl Counts {
    fn add(&mut self, b: &BlockMeta) {
        self.blocks += 1;
        self.bytes += u64::from(b.size);
    }
}

/// Posting blocks the old walk reads, the new walk reads, and the blocks that overlap the final rows, summed over
/// every token and segment, for one boolean query.
fn block_counts(
    readers: &[SegmentReader],
    q: &Query,
    phrase: bool,
) -> (Counts, Counts, Counts, u64) {
    let (mut old, mut new, mut need) = (Counts::default(), Counts::default(), Counts::default());
    let mut rows = 0;
    for r in readers {
        let groups: Vec<Vec<u64>> = if phrase {
            let mut texts: Vec<&str> = q.tokens.iter().map(|t| t.text.as_str()).collect();
            texts.dedup();
            let mut g = Vec::new();
            for t in texts {
                match futures::executor::block_on(r.term(t)).unwrap() {
                    Some(id) => g.push(vec![id]),
                    None => g.push(vec![]),
                }
            }
            g
        } else {
            futures::executor::block_on(r.token_handles(q)).unwrap()
        };
        if groups.is_empty() || groups.iter().any(Vec::is_empty) {
            // Old walk reads groups up to the first empty one; an empty group reads nothing.
            for g in &groups {
                if g.is_empty() {
                    break;
                }
                let metas = futures::executor::block_on(r.load(g.iter().copied())).unwrap();
                g.iter()
                    .for_each(|id| metas[id].blocks.iter().for_each(|b| old.add(b)));
                // The old walk stops only when the running set is empty; with a missing token it still reads the
                // tokens before it, and so does the new walk's first group (the rarest) only if it is not missing.
            }
            continue;
        }
        let metas = futures::executor::block_on(r.load(groups.iter().flatten().copied())).unwrap();
        let fin = futures::executor::block_on(r.intersect_groups(&groups)).unwrap();
        rows += fin.len();
        // Old: query order until the running set is empty.
        let mut so_far: Option<RoaringBitmap> = None;
        for g in &groups {
            let mut u = RoaringBitmap::new();
            for id in g {
                for b in &metas[id].blocks {
                    old.add(b);
                }
                u |= futures::executor::block_on(r.bitmap(&[*id])).unwrap();
            }
            so_far = Some(match so_far.take() {
                Some(s) => s & u,
                None => u,
            });
            if so_far.as_ref().unwrap().is_empty() {
                break;
            }
        }
        // New: rarest first, pruned.
        let mut order: Vec<usize> = (0..groups.len()).collect();
        order.sort_by_key(|&i| {
            (
                groups[i]
                    .iter()
                    .map(|id| u64::from(metas[id].df))
                    .sum::<u64>(),
                i,
            )
        });
        let mut run: Option<RoaringBitmap> = None;
        for i in order {
            let mut u = RoaringBitmap::new();
            for id in &groups[i] {
                for b in &metas[id].blocks {
                    if run
                        .as_ref()
                        .is_none_or(|w| w.range(b.first..=b.last).next().is_some())
                    {
                        new.add(b);
                    }
                }
                u |= futures::executor::block_on(r.bitmap(&[*id])).unwrap();
            }
            run = Some(match run.take() {
                Some(s) => s & u,
                None => u,
            });
            if run.as_ref().unwrap().is_empty() {
                break;
            }
        }
        for g in &groups {
            for id in g {
                for b in &metas[id].blocks {
                    if fin.range(b.first..=b.last).next().is_some() {
                        need.add(b);
                    }
                }
            }
        }
    }
    (old, new, need, rows)
}

/// `bw40-measure`: blocks and bytes per query shape, and the share of the walk spent in posting fetch and decode.
#[test]
#[ignore = "requires prepared corpus segments in BF_TEXT_EXPERIMENT"]
fn bw40_measure() {
    let n = std::env::var("BW40_Q")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let shapes = shapes(n);
    let readers = open_all();
    println!(
        "| Shape | rows/query | old blocks | new blocks | blocks overlapping result | old MB | new MB | overlap MB |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for (name, phrase, queries) in &shapes.all {
        let (mut o, mut nw, mut nd, mut rows) = (
            Counts::default(),
            Counts::default(),
            Counts::default(),
            0u64,
        );
        for q in queries {
            let (a, b, c, r) = block_counts(&readers, q, *phrase);
            o.blocks += a.blocks;
            o.bytes += a.bytes;
            nw.blocks += b.blocks;
            nw.bytes += b.bytes;
            nd.blocks += c.blocks;
            nd.bytes += c.bytes;
            rows += r;
        }
        let k = queries.len() as f64;
        println!(
            "| {name} | {:.0} | {:.0} | {:.0} | {:.0} | {:.2} | {:.2} | {:.2} |",
            rows as f64 / k,
            o.blocks as f64 / k,
            nw.blocks as f64 / k,
            nd.blocks as f64 / k,
            o.bytes as f64 / k / 1e6,
            nw.bytes as f64 / k / 1e6,
            nd.bytes as f64 / k / 1e6
        );
    }
}

/// A/B of today's walk and the pruned one: identical bitmaps, thread CPU per query, fresh and warm readers.
#[test]
#[ignore = "requires prepared corpus segments in BF_TEXT_EXPERIMENT"]
fn bw40_ab() {
    let n = std::env::var("BW40_Q")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let rounds: usize = std::env::var("BW40_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let shapes = shapes(n);
    println!(
        "| Shape | fresh old us | fresh new us | fresh ratio | warm old us | warm new us | warm ratio |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
    for (name, phrase, queries) in &shapes.all {
        if std::env::var("BW40_ONLY").is_ok_and(|only| !only.split(',').any(|o| name.contains(o))) {
            continue;
        }
        let run = |readers: &[SegmentReader], new: bool| -> (u64, Vec<RoaringBitmap>) {
            let mut masks = Vec::new();
            let t = cpu_ns();
            for q in queries {
                for r in readers {
                    masks.push(
                        futures::executor::block_on(async {
                            match (new, phrase) {
                                (true, false) => r.contains_all_tokens(q).await,
                                (false, false) => old_all(r, q).await,
                                (true, true) => new_candidates(r, q).await,
                                (false, true) => old_candidates(r, q).await,
                            }
                        })
                        .unwrap(),
                    );
                }
            }
            (cpu_ns() - t, masks)
        };
        let per = |ns: u64| ns as f64 / queries.len() as f64 / 1000.0;
        let (mut fresh, mut warm) = ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()]);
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
                    Some(m) => assert!(*m == masks, "bitmaps differ between arms in {name}"),
                    None => reference = Some(masks),
                }
            }
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let (fo, fnw, wo, wn) = (
            med(&mut fresh[0]),
            med(&mut fresh[1]),
            med(&mut warm[0]),
            med(&mut warm[1]),
        );
        println!(
            "| {name} | {fo:.0} | {fnw:.0} | {:.3} | {wo:.0} | {wn:.0} | {:.3} |",
            fnw / fo,
            wn / wo
        );
    }
}

/// Write the shapes' queries to `$BW40_QUERIES` (JSON), so a cold run needs only the segments.
#[test]
#[ignore = "requires prepared corpus segments in BF_TEXT_EXPERIMENT"]
fn bw40_dump_queries() {
    let n = std::env::var("BW40_Q")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let out: Vec<serde_json::Value> = shapes(n)
        .all
        .iter()
        .map(|(name, phrase, qs)| {
            serde_json::json!({
                "name": name,
                "phrase": phrase,
                "queries": qs.iter().map(|q| q.tokens.iter().map(|t| t.text.clone()).collect::<Vec<_>>()).collect::<Vec<_>>(),
            })
        })
        .collect();
    std::fs::write(
        std::env::var("BW40_QUERIES").unwrap(),
        serde_json::to_vec(&out).unwrap(),
    )
    .unwrap();
}

/// A segment read with HTTP range requests (presigned S3 URL), one OS thread per request so reads overlap. Like the
/// engine's range cache, it fetches 256 KiB aligned blocks and shares one in-flight fetch per block, so the GET count
/// is the engine's, not one GET per posting block.
struct HttpRange {
    agent: ureq::Agent,
    url: String,
    len: u64,
    gets: Arc<std::sync::atomic::AtomicU64>,
    bytes: Arc<std::sync::atomic::AtomicU64>,
    blocks: Mutex<
        HashMap<
            u64,
            futures::future::Shared<futures::channel::oneshot::Receiver<Result<Bytes, String>>>,
        >,
    >,
}
const HTTP_BLOCK: u64 = 256 << 10;
impl HttpRange {
    fn block(
        &self,
        index: u64,
    ) -> futures::future::Shared<futures::channel::oneshot::Receiver<Result<Bytes, String>>> {
        use futures::FutureExt;
        use std::sync::atomic::Ordering::Relaxed;
        let mut blocks = self.blocks.lock().unwrap();
        if let Some(f) = blocks.get(&index) {
            return f.clone();
        }
        let (tx, rx) = futures::channel::oneshot::channel();
        let shared = rx.shared();
        blocks.insert(index, shared.clone());
        let range = index * HTTP_BLOCK..((index + 1) * HTTP_BLOCK).min(self.len);
        self.gets.fetch_add(1, Relaxed);
        self.bytes.fetch_add(range.end - range.start, Relaxed);
        let (agent, url) = (self.agent.clone(), self.url.clone());
        std::thread::spawn(move || {
            // At most 32 requests in flight, so connections are reused and the resolver is not flooded.
            static IN_FLIGHT: (std::sync::Mutex<usize>, std::sync::Condvar) =
                (std::sync::Mutex::new(0), std::sync::Condvar::new());
            let mut n = IN_FLIGHT.0.lock().unwrap();
            while *n >= 32 {
                n = IN_FLIGHT.1.wait(n).unwrap();
            }
            *n += 1;
            drop(n);
            let mut attempt = 0;
            let r = loop {
                let r = (|| -> Result<Vec<u8>, ureq::Error> {
                    agent
                        .get(&url)
                        .header("Range", format!("bytes={}-{}", range.start, range.end - 1))
                        .call()?
                        .into_body()
                        .read_to_vec()
                })();
                attempt += 1;
                if r.is_ok() || attempt == 4 {
                    break r;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            };
            *IN_FLIGHT.0.lock().unwrap() -= 1;
            IN_FLIGHT.1.notify_one();
            let _ = tx.send(r.map(Bytes::from).map_err(|e| e.to_string()));
        });
        shared
    }
}
#[async_trait::async_trait]
impl RangeRead for HttpRange {
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        let first = range.start / HTTP_BLOCK;
        let last = (range.end - 1) / HTTP_BLOCK;
        let mut out = Vec::with_capacity((range.end - range.start) as usize);
        for index in first..=last {
            let block = self
                .block(index)
                .await
                .map_err(|_| io::Error::other("fetch thread died"))?
                .map_err(io::Error::other)?;
            let start = range.start.max(index * HTTP_BLOCK) - index * HTTP_BLOCK;
            let end = range.end.min((index + 1) * HTTP_BLOCK) - index * HTTP_BLOCK;
            out.extend_from_slice(&block[start as usize..end as usize]);
        }
        Ok(Bytes::from(out))
    }
    fn len(&self) -> u64 {
        self.len
    }
}

/// `bw40-cold`: paired old/new wall time per query over five segments read from S3 by range request. Env: BW40_URLS
/// (space-separated presigned URLs of segment-0..4.bft), BW40_QUERIES (from `bw40_dump_queries`), BW40_N (queries per
/// shape), BW40_CONC (segments in flight, default 5).
#[test]
#[ignore = "requires presigned segment URLs"]
fn bw40_cold() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let urls: Vec<String> = std::env::var("BW40_URLS")
        .unwrap()
        .split_whitespace()
        .map(String::from)
        .collect();
    let n: usize = std::env::var("BW40_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let shapes: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(std::env::var("BW40_QUERIES").unwrap()).unwrap())
            .unwrap();
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .max_idle_connections_per_host(128)
        .max_idle_connections(512)
        .max_idle_age(std::time::Duration::from_secs(3))
        .timeout_global(Some(std::time::Duration::from_secs(10)))
        .build()
        .into();
    let (gets, bytes) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let open = || -> Vec<SegmentReader> {
        urls.iter()
            .map(|u| {
                // A presigned URL signs GET only, so the length comes from a one-byte range read's Content-Range.
                let response = agent.get(u).header("Range", "bytes=0-0").call().unwrap();
                let len: u64 = response
                    .headers()
                    .get("content-range")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .rsplit('/')
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
                let src = HttpRange {
                    agent: agent.clone(),
                    url: u.clone(),
                    len,
                    gets: gets.clone(),
                    bytes: bytes.clone(),
                    blocks: Mutex::new(HashMap::new()),
                };
                futures::executor::block_on(SegmentReader::open(Arc::new(src)))
                    .expect("open segment")
            })
            .collect()
    };
    println!(
        "| Shape | old p50 ms | new p50 ms | p50 ratio | median paired ratio | old GETs | new GETs | old MB | new MB |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for shape in &shapes {
        let name = shape["name"].as_str().unwrap();
        let phrase = shape["phrase"].as_bool().unwrap();
        if std::env::var("BW40_ONLY").is_ok_and(|only| !only.split(',').any(|o| name.contains(o))) {
            continue;
        }
        let queries: Vec<Query> = shape["queries"]
            .as_array()
            .unwrap()
            .iter()
            .take(n)
            .map(|q| {
                Query::new(
                    q.as_array()
                        .unwrap()
                        .iter()
                        .enumerate()
                        .map(|(i, t)| Token {
                            text: t.as_str().unwrap().to_owned(),
                            position: i as u32,
                            element: 0,
                        })
                        .collect(),
                    false,
                )
            })
            .collect();
        let (mut times, mut g, mut b) = ([Vec::new(), Vec::new()], [0u64; 2], [0u64; 2]);
        let mut ratios = Vec::new();
        for (qi, q) in queries.iter().enumerate() {
            let mut t = [0f64; 2];
            let order = if qi % 2 == 0 { [0, 1] } else { [1, 0] };
            let mut masks = Vec::new();
            for arm in order {
                let opened = Instant::now();
                let readers = open();
                let open_ms = opened.elapsed().as_secs_f64() * 1e3;
                gets.store(0, Relaxed);
                bytes.store(0, Relaxed);
                let start = Instant::now();
                let rows =
                    futures::executor::block_on(try_join_all(readers.iter().map(|r| async move {
                        match (arm == 1, phrase) {
                            (true, false) => r.contains_all_tokens(q).await,
                            (false, false) => old_all(r, q).await,
                            (true, true) => new_candidates(r, q).await,
                            (false, true) => old_candidates(r, q).await,
                        }
                    })))
                    .unwrap();
                t[arm] = start.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "  {name} q{qi} arm{arm}: open {open_ms:.0} ms, query {:.1} ms, {} GETs",
                    t[arm],
                    gets.load(Relaxed)
                );
                g[arm] += gets.load(Relaxed);
                b[arm] += bytes.load(Relaxed);
                masks.push((arm, rows));
            }
            assert!(masks[0].1 == masks[1].1, "bitmaps differ in {name}");
            times[0].push(t[0]);
            times[1].push(t[1]);
            ratios.push(t[1] / t[0]);
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let (o, nw) = (med(&mut times[0]), med(&mut times[1]));
        let k = queries.len() as f64;
        println!(
            "| {name} | {o:.1} | {nw:.1} | {:.3} | {:.3} | {:.0} | {:.0} | {:.2} | {:.2} |",
            nw / o,
            med(&mut ratios),
            g[0] as f64 / k,
            g[1] as f64 / k,
            b[0] as f64 / k / 1e6,
            b[1] as f64 / k / 1e6
        );
    }
}
