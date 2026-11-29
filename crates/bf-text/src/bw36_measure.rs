//! Round BW36 kill test: rank common term combinations by document length (offline, opt-in).
//!
//! Needs the prepared segments of `prepare_msmarco` in `BF_TEXT_EXPERIMENT`. Run with
//! `cargo test --release -p bf-text --lib bw36_measure -- --ignored --nocapture`.
use super::*;
use crate::scoring::TermWeight;
use std::collections::BinaryHeap;

const SEG_ROWS: u32 = 200_000;

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var_os("BF_TEXT_EXPERIMENT").expect("BF_TEXT_EXPERIMENT"))
}

/// Thread CPU nanoseconds (Linux schedstat), so a loaded VM does not inflate the numbers.
fn cpu_ns() -> u64 {
    std::fs::read_to_string("/proc/thread-self/schedstat")
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

struct Seg {
    reader: SegmentReader,
    lens: Vec<u32>,
    /// Rank to row, ordered by (length, row).
    order: Vec<u32>,
    rank: Vec<u32>,
    /// Length of the row at each rank.
    rank_len: Vec<u32>,
}

/// One query term in one segment, in dictionary order.
struct Td {
    weight: TermWeight,
    /// Term frequency by row (capped at 65535).
    tf: Vec<u16>,
    /// Rank-space bitmaps: the term occurs exactly once, and the term occurs at all.
    one: Vec<u64>,
    any: Vec<u64>,
    /// Rows with tf above one, ascending.
    multi: Vec<u32>,
}

fn build_td(seg: &Seg, id_rows: &[(u32, u32)], weight: TermWeight) -> Td {
    let n = seg.lens.len();
    let words = n.div_ceil(64);
    let mut td = Td {
        weight,
        tf: vec![0; n],
        one: vec![0; words],
        any: vec![0; words],
        multi: Vec::new(),
    };
    for &(row, tf) in id_rows {
        td.tf[row as usize] = tf.min(65535) as u16;
        let r = seg.rank[row as usize] as usize;
        td.any[r / 64] |= 1 << (r % 64);
        if tf == 1 {
            td.one[r / 64] |= 1 << (r % 64);
        } else {
            td.multi.push(row);
        }
    }
    td.multi.sort_unstable();
    td
}

#[derive(Default, Clone)]
struct Counts {
    candidates: u64,
    all_one: u64,
    multi_rows: u64,
    groups: u64,
    words_scanned: u64,
    words_total: u64,
    rows_visited: u64,
    multi_scored: u64,
    baseline_scored: u64,
    group_ns: u64,
    multi_ns: u64,
}

fn push(heap: &mut BinaryHeap<std::cmp::Reverse<SearchHit>>, k: usize, hit: SearchHit) {
    if heap.len() < k {
        heap.push(std::cmp::Reverse(hit));
    } else if hit > heap.peek().unwrap().0 {
        *heap.peek_mut().unwrap() = std::cmp::Reverse(hit);
    }
}

/// The prototype: per segment, a shortest-first walk over groups of rows whose present terms
/// all occur once, plus exact scoring of every row with a repeated term.
fn proto(
    seg: &Seg,
    tds: &[Td],
    sat: &Saturation,
    k: usize,
    shared_floor: f32,
    counts: &mut Counts,
) -> Vec<SearchHit> {
    let t = tds.len();
    let ngroups = 1usize << t;
    let words = seg.lens.len().div_ceil(64);
    let mut heap: BinaryHeap<std::cmp::Reverse<SearchHit>> = BinaryHeap::new();
    // Group scores at the current length; lengths ascend along ranks.
    let mut cur_len = u32::MAX;
    let mut cur = [0.0f32; 16];
    let fill = |len: u32, cur: &mut [f32; 16]| {
        for (s, slot) in cur.iter_mut().enumerate().take(ngroups).skip(1) {
            let mut acc = 0.0f32;
            for (i, td) in tds.iter().enumerate() {
                if s >> i & 1 != 0 {
                    acc += td.weight.score_cached(1, len, sat);
                }
            }
            *slot = acc;
        }
    };
    let floor_of = |heap: &BinaryHeap<std::cmp::Reverse<SearchHit>>| {
        let own = if heap.len() == k {
            heap.peek().unwrap().0.score
        } else {
            0.0
        };
        own.max(shared_floor)
    };
    let mut active = [true; 16];
    let g0 = cpu_ns();
    for w in 0..words {
        // Stop when no group can reach the floor at this length.
        let first_len = seg.rank_len[w * 64];
        if first_len != cur_len {
            cur_len = first_len;
            fill(cur_len, &mut cur);
            let floor = floor_of(&heap);
            let mut any = false;
            for s in 1..ngroups {
                active[s] = active[s] && (floor == 0.0 || cur[s] >= floor);
                any |= active[s];
            }
            if !any {
                break;
            }
        }
        counts.words_scanned += 1;
        let mut union = 0u64;
        for td in tds {
            union |= td.any[w];
        }
        if union == 0 {
            continue;
        }
        for s in 1..ngroups {
            if !active[s] {
                continue;
            }
            let mut mask = u64::MAX;
            for (i, td) in tds.iter().enumerate() {
                mask &= if s >> i & 1 != 0 {
                    td.one[w]
                } else {
                    !td.any[w]
                };
            }
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let rank = w * 64 + bit;
                let len = seg.rank_len[rank];
                if len != cur_len {
                    cur_len = len;
                    fill(cur_len, &mut cur);
                }
                counts.rows_visited += 1;
                let score = cur[s];
                if score > 0.0 {
                    push(
                        &mut heap,
                        k,
                        SearchHit {
                            row: seg.order[rank],
                            score,
                        },
                    );
                }
            }
        }
    }
    counts.group_ns += cpu_ns() - g0;
    let m0 = cpu_ns();
    // Rows with a repeated term: exact scores in dictionary order.
    let mut seen = vec![0u64; seg.lens.len().div_ceil(64)];
    for td in tds {
        for &row in &td.multi {
            let (i, b) = (row as usize / 64, 1u64 << (row % 64));
            if seen[i] & b != 0 {
                continue;
            }
            seen[i] |= b;
            counts.multi_scored += 1;
            let len = seg.lens[row as usize];
            let mut score = 0.0f32;
            for td in tds {
                let tf = u32::from(td.tf[row as usize]);
                if tf > 0 {
                    score += td.weight.score_cached(tf, len, sat);
                }
            }
            if score > 0.0 {
                push(&mut heap, k, SearchHit { row, score });
            }
        }
    }
    counts.multi_ns += cpu_ns() - m0;
    heap.into_iter().map(|r| r.0).collect()
}

#[test]
#[ignore = "requires the prepared corpus segments and bench/scale/data/bm25-msmarco.json"]
fn bw36_measure() {
    let root = root();
    let segments = 5usize;
    let params = FtsParams::default();
    let stats: CorpusStats =
        serde_json::from_slice(&std::fs::read(root.join("stats.json")).unwrap()).unwrap();
    let segs: Vec<Seg> = (0..segments)
        .map(|i| {
            let reader =
                futures::executor::block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(
                    std::fs::read(root.join(format!("segment-{i}.bft"))).unwrap(),
                ))))
                .unwrap();
            futures::executor::block_on(reader.ensure_lengths()).unwrap();
            let lens = reader.lens().to_vec();
            let mut order: Vec<u32> = (0..lens.len() as u32).collect();
            order.sort_unstable_by_key(|&r| (lens[r as usize], r));
            let mut rank = vec![0u32; lens.len()];
            for (r, &row) in order.iter().enumerate() {
                rank[row as usize] = r as u32;
            }
            let mut rank_len: Vec<u32> = order.iter().map(|&r| lens[r as usize]).collect();
            // Pad so a word's first rank is always readable.
            while !rank_len.len().is_multiple_of(64) {
                rank_len.push(u32::MAX);
            }
            Seg {
                reader,
                lens,
                order,
                rank,
                rank_len,
            }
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
    let queries: Vec<Query> = workload
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 1)
        .map(|(_, w)| {
            Query::new(
                crate::tokenize(w["request"]["rank_by"][2].as_str().unwrap(), &params),
                false,
            )
        })
        .collect();
    eprintln!("queries={}", queries.len());
    let k = 10;
    let mut counts = Counts::default();
    let mut term_hist = [0usize; 12];
    let mut proto_ns = 0u64;
    let mut fixed_ns = 0u64;
    let mut base_total = 0u64;
    let mut checked = 0usize;
    let mut applicable = 0usize;
    let mut app_scored = 0u64;
    let mut baseline_hits: Vec<Vec<SearchHit>> = Vec::new();
    let mut base_q = vec![0u64; queries.len()];
    // Pass 0 warms the readers (decoded postings, dense arrays) and records the truth.
    for pass in 0..3 {
        let mut total_base = 0u64;
        for (qi, query) in queries.iter().enumerate() {
            let threshold = SearchThreshold::new(k);
            let c0 = cpu_ns();
            let mut hits = Vec::new();
            for (i, seg) in segs.iter().enumerate() {
                let (found, metrics) = futures::executor::block_on(seg.reader.search_internal(
                    query,
                    &stats,
                    &params,
                    k,
                    None,
                    SearchMode::Shared(&threshold),
                ))
                .unwrap();
                if pass == 2 {
                    counts.baseline_scored += metrics.rows_scored as u64;
                    if (1..=4).contains(&query.exact_terms().len()) {
                        app_scored += metrics.rows_scored as u64;
                    }
                }
                hits.extend(found.into_iter().map(|mut h| {
                    h.row += i as u32 * SEG_ROWS;
                    h
                }));
            }
            hits.sort_unstable_by(|a, b| b.cmp(a));
            hits.truncate(k);
            let used = cpu_ns() - c0;
            total_base += used;
            if pass == 2 {
                base_q[qi] = used;
            }
            if pass == 0 {
                baseline_hits.push(hits);
            } else {
                assert_eq!(hits, baseline_hits[qi], "unstable baseline {qi}");
            }
        }
        if pass == 2 {
            base_total = total_base;
        }
    }
    // The prototype and the counts.
    let mut base_app_ns = 0u64;
    let mut mismatches = 0;
    for (qi, query) in queries.iter().enumerate() {
        let exact = query.exact_terms();
        let ntext = exact.len();
        term_hist[ntext.min(11)] += 1;
        let mut shared_floor = 0.0f32;
        let mut hits: Vec<SearchHit> = Vec::new();
        for (i, seg) in segs.iter().enumerate() {
            // Untimed: term lookup and posting decode (the baseline pays these too).
            let texts: Vec<&str> = exact.keys().copied().collect();
            let found = futures::executor::block_on(seg.reader.lookup(&texts)).unwrap();
            let mut by_id: BTreeMap<u64, (u32, &str)> = BTreeMap::new();
            for ((text, qf), id) in exact.iter().zip(found) {
                if let Some(id) = id {
                    by_id.insert(id, (*qf, *text));
                }
            }
            let f0 = cpu_ns();
            let metas =
                futures::executor::block_on(seg.reader.load(by_id.keys().copied())).unwrap();
            fixed_ns += cpu_ns() - f0;
            let sat = seg.reader.saturation(&stats, &params);
            let mut tds = Vec::new();
            for (id, &(qf, text)) in &by_id {
                let meta = &metas[id];
                let mut rows = Vec::new();
                for b in &meta.blocks {
                    let p = futures::executor::block_on(seg.reader.postings(b, meta.df)).unwrap();
                    rows.extend(p.iter().copied());
                }
                let df = *stats.document_frequencies.get(text).unwrap_or(&0);
                tds.push(build_td(
                    seg,
                    &rows,
                    TermWeight::new(qf, df, &stats, &params),
                ));
            }
            if tds.is_empty() {
                continue;
            }
            // Counts.
            let n = seg.lens.len();
            counts.words_total += n.div_ceil(64) as u64;
            let mut hit_terms = vec![0u8; n];
            let mut multi_any = vec![false; n];
            for td in &tds {
                for (row, &tf) in td.tf.iter().enumerate() {
                    if tf > 0 {
                        hit_terms[row] += 1;
                        multi_any[row] |= tf > 1;
                    }
                }
            }
            let mut groups = std::collections::BTreeSet::new();
            for row in 0..n {
                if hit_terms[row] > 0 {
                    counts.candidates += 1;
                    if multi_any[row] {
                        counts.multi_rows += 1;
                    } else {
                        counts.all_one += 1;
                        let mut s = 0u32;
                        for (t, td) in tds.iter().enumerate() {
                            if td.tf[row] > 0 {
                                s |= 1 << t;
                            }
                        }
                        groups.insert(s);
                    }
                }
            }
            counts.groups += groups.len() as u64;
            if tds.len() <= 4 {
                let mut local = Counts::default();
                let p0 = cpu_ns();
                let found = proto(seg, &tds, &sat, k, shared_floor, &mut local);
                proto_ns += cpu_ns() - p0;
                counts.words_scanned += local.words_scanned;
                counts.rows_visited += local.rows_visited;
                counts.multi_scored += local.multi_scored;
                counts.group_ns += local.group_ns;
                counts.multi_ns += local.multi_ns;
                let mut found = found;
                found.sort_unstable_by(|a, b| b.cmp(a));
                if found.len() == k {
                    shared_floor = shared_floor.max(found[k - 1].score);
                }
                hits.extend(found.into_iter().map(|mut h| {
                    h.row += i as u32 * SEG_ROWS;
                    h
                }));
            }
        }
        if tds_len_ok(&exact) {
            applicable += 1;
            base_app_ns += base_q[qi];
            hits.sort_unstable_by(|a, b| b.cmp(a));
            hits.truncate(k);
            checked += 1;
            if hits != baseline_hits[qi] {
                mismatches += 1;
                if mismatches <= 5 {
                    eprintln!("MISMATCH query {qi}: {:?} vs {:?}", hits, baseline_hits[qi]);
                }
            }
        }
    }
    let q = queries.len() as f64;
    eprintln!(
        "{}",
        serde_json::json!({
            "term_count_histogram": term_hist,
            "applicable_queries": applicable,
            "checked": checked,
            "mismatches": mismatches,
            "candidates_per_query": counts.candidates as f64 / q,
            "all_tf1_share": counts.all_one as f64 / counts.candidates as f64,
            "multi_rows_per_query": counts.multi_rows as f64 / q,
            "nonempty_groups_per_query_segment": counts.groups as f64 / (q * segments as f64),
            "words_scanned_share": counts.words_scanned as f64 / counts.words_total as f64,
            "rows_visited_per_query": counts.rows_visited as f64 / q,
            "multi_scored_per_query": counts.multi_scored as f64 / q,
            "baseline_rows_scored_per_query": counts.baseline_scored as f64 / q,
            "baseline_cpu_us_per_query": base_total as f64 / q / 1000.0,
            "proto_cpu_us_per_query_all": proto_ns as f64 / q / 1000.0,
            "applicable_baseline_cpu_us": base_app_ns as f64 / applicable as f64 / 1000.0,
            "applicable_proto_cpu_us": proto_ns as f64 / applicable as f64 / 1000.0,
            "applicable_group_us": counts.group_ns as f64 / applicable as f64 / 1000.0,
            "applicable_multi_us": counts.multi_ns as f64 / applicable as f64 / 1000.0,
            "applicable_rows_visited": counts.rows_visited as f64 / applicable as f64,
            "applicable_multi_scored": counts.multi_scored as f64 / applicable as f64,
            "applicable_baseline_rows_scored": app_scored as f64 / applicable as f64,
            "meta_load_cpu_us_per_query": fixed_ns as f64 / q / 1000.0,
        })
    );
}

fn tds_len_ok(exact: &BTreeMap<&str, u32>) -> bool {
    (1..=4).contains(&exact.len())
}
