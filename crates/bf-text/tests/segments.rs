use bf_text::{
    CorpusStats, FtsParams, MemoryRangeRead, Query, RangeRead, SearchHit, SearchThreshold,
    SegmentBuilder, SegmentReader, Token, Tokenizer, matches_all_tokens, matches_any_token,
    matches_token_sequence, score_document, tokenize, tokenize_array,
};
use bytes::Bytes;
use futures::executor::block_on;
use proptest::prelude::*;
use roaring::RoaringBitmap;
use std::io;
use std::ops::Range;
use std::sync::{Arc, Mutex};

fn build(docs: &[Vec<Token>], positions: bool, tokenizer: Tokenizer) -> Vec<u8> {
    let mut builder = SegmentBuilder::with_tokenizer(positions, tokenizer);
    for (row, doc) in docs.iter().enumerate() {
        assert_eq!(builder.add_document(doc).unwrap(), row as u32);
    }
    builder.finish().unwrap()
}
fn open(bytes: Vec<u8>) -> SegmentReader {
    block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(bytes)))).unwrap()
}
fn expected(
    docs: &[Vec<Token>],
    query: &Query,
    stats: &CorpusStats,
    params: &FtsParams,
    k: usize,
    allowed: Option<&RoaringBitmap>,
) -> Vec<SearchHit> {
    let mut hits: Vec<_> = docs
        .iter()
        .enumerate()
        .filter(|(row, _)| allowed.is_none_or(|a| a.contains(*row as u32)))
        .map(|(row, doc)| SearchHit {
            row: row as u32,
            score: score_document(doc, query, stats, params),
        })
        .filter(|h| h.score > 0.0)
        .collect();
    hits.sort_unstable_by(|a, b| b.cmp(a));
    hits.truncate(k);
    hits
}
fn assert_hits(actual: &[SearchHit], expected: &[SearchHit]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.row, b.row);
        assert!((a.score - b.score).abs() < 1e-5, "{a:?} != {b:?}");
    }
}

#[test]
fn empty_and_single_row_roundtrip() {
    for docs in [
        vec![],
        vec![vec![]],
        vec![tokenize("fox fox", &FtsParams::default())],
    ] {
        let reader = open(build(&docs, true, Tokenizer::WordV4));
        assert_eq!(
            block_on(reader.stats()).unwrap(),
            CorpusStats::from_documents(&docs)
        );
        assert_eq!(reader.num_docs(), docs.len() as u32);
        let empty = Query::default();
        assert_eq!(
            block_on(reader.contains_all_tokens(&empty)).unwrap().len(),
            docs.len() as u64
        );
        assert!(
            block_on(reader.contains_any_token(&empty))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            block_on(reader.contains_token_sequence(&empty))
                .unwrap()
                .len(),
            docs.len() as u64
        );
        assert!(
            block_on(reader.search(
                &empty,
                &block_on(reader.stats()).unwrap(),
                &FtsParams::default(),
                10,
                None
            ))
            .unwrap()
            .is_empty()
        );
    }
}

#[test]
fn masked_document_frequencies_count_rows_and_preserve_input_order() {
    let docs: Vec<_> = (0..5137)
        .map(|row| {
            if row % 17 == 0 {
                None
            } else if row % 19 == 0 {
                Some(Vec::new())
            } else {
                let mut tokens = vec![Token::new("common", 0), Token::new("common", 1)];
                if row % 97 == 0 {
                    tokens.push(Token::new("rare", 2));
                }
                if row % 7 == 0 {
                    tokens.push(Token::new("prefix", 3));
                }
                Some(tokens)
            }
        })
        .collect();
    let mut builder = SegmentBuilder::new(true);
    for doc in &docs {
        if let Some(tokens) = doc {
            builder.add_document(tokens).unwrap();
        } else {
            builder.add_missing_document().unwrap();
        }
    }
    let bytes = builder.finish().unwrap();
    let terms = [
        "common", "rare", "common", "pre", "prefix", "absent", "Common",
    ];
    for divisor in [1, 2, 7, 97, 5137] {
        let rows: RoaringBitmap = (0..docs.len() as u32)
            .filter(|row| row % divisor == 0)
            .collect();
        let expected: Vec<_> = terms
            .iter()
            .map(|term| {
                rows.iter()
                    .filter(|row| {
                        docs[*row as usize]
                            .as_ref()
                            .is_some_and(|tokens| tokens.iter().any(|t| &t.text == term))
                    })
                    .count() as u64
            })
            .collect();
        // A cold pass and a cached pass cover both posting sources. Header opens
        // also check lazy lengths and packed tails crossing block boundaries.
        let header = bf_text::text_header(&bytes).unwrap().unwrap();
        let reader = SegmentReader::open_with_header(
            Arc::new(MemoryRangeRead::from(bytes.clone())),
            &header,
        )
        .unwrap();
        for _ in 0..2 {
            assert_eq!(
                block_on(reader.document_frequencies(&terms, &rows)).unwrap(),
                expected,
                "divisor={divisor}"
            );
        }
    }
}

#[test]
fn masked_frequencies_skip_empty_masks_and_gap_free_payloads() {
    let docs: Vec<_> = (0..16_385)
        .map(|row| {
            let mut tokens = vec![Token::new("common", 0)];
            if row % 257 == 0 {
                tokens.push(Token::new("rare", 1));
            }
            tokens
        })
        .collect();
    let bytes = build(&docs, true, Tokenizer::WordV4);
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    let reads = Arc::new(Mutex::new(Vec::new()));
    let reader = SegmentReader::open_with_header(
        Arc::new(Recording {
            bytes: bytes.into(),
            reads: reads.clone(),
        }),
        &header,
    )
    .unwrap();
    assert_eq!(
        block_on(reader.document_frequencies(&["common"], &RoaringBitmap::new())).unwrap(),
        [0]
    );
    assert!(
        block_on(reader.document_frequencies(&[], &[7].into_iter().collect()))
            .unwrap()
            .is_empty()
    );
    assert!(
        block_on(reader.document_frequencies(&["common"], &[16_385].into_iter().collect()))
            .is_err()
    );
    assert!(reads.lock().unwrap().is_empty());
    let all: RoaringBitmap = (0..16_385).collect();
    assert_eq!(
        block_on(reader.document_frequencies(&["common", "rare"], &all)).unwrap(),
        [16_385, 64]
    );
    // Dictionary counts need neither lengths nor decoded postings.
    assert!(reader.doc_lengths().is_empty());
    let sparse = [7, 257, 258, 16_384].into_iter().collect();
    assert_eq!(
        block_on(reader.document_frequencies(&["common"], &sparse)).unwrap(),
        [4]
    );
    assert!(
        reader.doc_lengths().is_empty(),
        "gap-free blocks need no payload decode"
    );
    reads.lock().unwrap().clear();
    assert_eq!(
        block_on(reader.document_frequencies(&["common"], &sparse)).unwrap(),
        [4]
    );
    assert!(reads.lock().unwrap().is_empty());
    assert_eq!(
        block_on(reader.document_frequencies(&["rare"], &sparse)).unwrap(),
        [1]
    );
    assert_eq!(reader.doc_lengths().len(), docs.len());
}

#[test]
#[cfg(feature = "legacy-fixtures")]
fn masked_frequencies_read_legacy_layouts_with_empty_and_missing_fields() {
    for version in 4..=6 {
        let mut builder = SegmentBuilder::new(true);
        for row in 0..1027 {
            if row % 17 == 0 {
                builder.add_missing_document().unwrap();
            } else if row % 19 == 0 {
                builder.add_document(&[]).unwrap();
            } else {
                let mut tokens = vec![Token::new("common", 0), Token::new("common", 1)];
                if row % 7 == 0 {
                    tokens.push(Token::new("rare", 2));
                }
                builder.add_document(&tokens).unwrap();
            }
        }
        let bytes = match version {
            4 => builder.finish_colocated_fixture(),
            5 => builder.finish_bundled_fixture(),
            6 => builder.finish_compressed_fixture(),
            _ => unreachable!(),
        }
        .unwrap();
        let reader = open(bytes);
        for divisor in [1, 2, 127] {
            let rows: RoaringBitmap = (0..1027).filter(|row| row % divisor == 0).collect();
            let common = rows
                .iter()
                .filter(|row| row % 17 != 0 && row % 19 != 0)
                .count() as u64;
            let rare = rows
                .iter()
                .filter(|row| row % 17 != 0 && row % 19 != 0 && row % 7 == 0)
                .count() as u64;
            assert_eq!(
                block_on(
                    reader.document_frequencies(&["rare", "common", "absent", "common"], &rows)
                )
                .unwrap(),
                [rare, common, 0, common],
                "version={version} divisor={divisor}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]
    #[test]
    fn masked_frequencies_match_document_presence(
        raw in prop::collection::vec(prop::option::of(prop::collection::vec(0u8..8, 0..16)), 0..600),
        divisor in 1u32..15, offset in 0u32..15,
    ) {
        let mut builder = SegmentBuilder::new(false);
        for doc in &raw {
            if let Some(words) = doc {
                builder.add_document(&words.iter().enumerate().map(|(i, word)|Token::new(format!("term{word}"), i as u32)).collect::<Vec<_>>()).unwrap();
            } else {
                builder.add_missing_document().unwrap();
            }
        }
        let reader = open(builder.finish().unwrap());
        let rows: RoaringBitmap = (0..raw.len() as u32).filter(|row| (row + offset) % divisor == 0).collect();
        let terms: Vec<_> = (0..10).map(|word|format!("term{word}")).collect();
        let wanted: Vec<_> = terms.iter().map(String::as_str).collect();
        let expected: Vec<_> = (0..10u8).map(|word| rows.iter().filter(|row|raw[*row as usize].as_ref().is_some_and(|words|words.contains(&word))).count() as u64).collect();
        prop_assert_eq!(block_on(reader.document_frequencies(&wanted, &rows)).unwrap(), expected);
    }
}

#[test]
fn arrays_stopword_gaps_repetitions_and_boolean_subwords() {
    let p = FtsParams::default();
    let docs = vec![
        tokenize_array(&["fox", "dog"], &p),
        tokenize("fox dog", &p),
        tokenize("fox the dog", &p),
        tokenize("fox fox", &p),
        tokenize("don't 3.14 foo_bar", &p),
    ];
    let reader = open(build(&docs, true, p.tokenizer));
    for (query, prefix) in [
        ("fox dog", false),
        ("fox the dog", false),
        ("fox fox", false),
        ("don", false),
        ("3", false),
        ("foo", false),
        ("fox do", true),
        ("don t", false),
    ] {
        let q = Query::new(tokenize(query, &p), prefix);
        let all: RoaringBitmap = docs
            .iter()
            .enumerate()
            .filter(|(_, d)| matches_all_tokens(d, &q, p.tokenizer))
            .map(|(i, _)| i as u32)
            .collect();
        let any: RoaringBitmap = docs
            .iter()
            .enumerate()
            .filter(|(_, d)| matches_any_token(d, &q, p.tokenizer))
            .map(|(i, _)| i as u32)
            .collect();
        assert_eq!(block_on(reader.contains_all_tokens(&q)).unwrap(), all);
        assert_eq!(block_on(reader.contains_any_token(&q)).unwrap(), any);
        if !prefix {
            let phrase: RoaringBitmap = docs
                .iter()
                .enumerate()
                .filter(|(_, d)| matches_token_sequence(d, &q))
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(
                block_on(reader.contains_token_sequence(&q)).unwrap(),
                phrase
            );
        }
    }
    let p = FtsParams {
        remove_stopwords: true,
        ..p
    };
    let docs = vec![
        tokenize("fox the dog", &p),
        tokenize("fox dog", &p),
        tokenize_array(&["fox", "the dog"], &p),
    ];
    assert_eq!(
        docs[0].iter().map(|t| t.position).collect::<Vec<_>>(),
        vec![0, 2]
    );
    let reader = open(build(&docs, true, p.tokenizer));
    let q = Query::new(tokenize("fox the dog", &p), false);
    assert_eq!(
        block_on(reader.contains_token_sequence(&q))
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );
    let q = Query::new(tokenize("fox dog", &p), false);
    assert_eq!(
        block_on(reader.contains_token_sequence(&q))
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![1]
    );
}

#[test]
fn namespace_stats_produce_segment_independent_scores() {
    let p = FtsParams::default();
    let docs: Vec<_> = ["a fox", "fox fox dog dog dog", "cat", "dog fox", ""]
        .iter()
        .map(|s| tokenize(s, &p))
        .collect();
    let mut stats = CorpusStats::from_documents(&docs[..2]);
    stats.merge(&CorpusStats::from_documents(&docs[2..]));
    assert_eq!(stats, CorpusStats::from_documents(&docs));
    let q = Query::new(tokenize("fox fox dog", &p), false);
    for (base, chunk) in [(0, &docs[..2]), (2, &docs[2..])] {
        let reader = open(build(chunk, false, p.tokenizer));
        let hits = block_on(reader.search(&q, &stats, &p, 10, None)).unwrap();
        for hit in hits {
            assert!(
                (hit.score - score_document(&docs[base + hit.row as usize], &q, &stats, &p)).abs()
                    < 1e-6
            );
        }
        assert_eq!(
            block_on(reader.contains_token_sequence(&q))
                .unwrap_err()
                .kind(),
            io::ErrorKind::Unsupported
        );
    }
}

#[derive(Clone)]
struct Recording {
    bytes: Bytes,
    reads: Arc<Mutex<Vec<Range<u64>>>>,
}
#[async_trait::async_trait]
impl RangeRead for Recording {
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        self.reads.lock().unwrap().push(range.clone());
        Ok(self.bytes.slice(range.start as usize..range.end as usize))
    }
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }
}

#[test]
fn small_open_one_read_and_positions_are_lazy() {
    let p = FtsParams::default();
    let docs = vec![tokenize("fox dog fox", &p)];
    let bytes = build(&docs, true, p.tokenizer);
    let reads = Arc::new(Mutex::new(Vec::new()));
    let source = Recording {
        bytes: bytes.into(),
        reads: reads.clone(),
    };
    let reader = block_on(SegmentReader::open(Arc::new(source))).unwrap();
    assert_eq!(reads.lock().unwrap().len(), 1);
    let stats = block_on(reader.stats()).unwrap();
    reads.lock().unwrap().clear();
    let q = Query::new(tokenize("fox", &p), false);
    block_on(reader.search(&q, &stats, &p, 10, None)).unwrap();
    // Statistics fetched the dictionary bundle, including this short term's
    // directory and postings. Scoring needs no further backend read.
    assert!(reads.lock().unwrap().is_empty());
    block_on(reader.contains_token_sequence(&q)).unwrap();
    // Phrase positions stay separate from dictionary and scoring payloads.
    assert_eq!(reads.lock().unwrap().len(), 1);
}

#[test]
fn block_max_prunes_and_allowed_rows_and_ties_stay_correct() {
    let p = FtsParams::default();
    let docs: Vec<_> = (0..2048)
        .map(|i| {
            tokenize(
                if i < 128 {
                    "fox fox fox"
                } else {
                    "fox a b c d e f g h i j k l m n o p"
                },
                &p,
            )
        })
        .collect();
    let reader = open(build(&docs, false, p.tokenizer));
    let q = Query::new(tokenize("fox", &p), false);
    let stats = block_on(reader.stats()).unwrap();
    let (hits, metrics) = block_on(reader.search_with_metrics(&q, &stats, &p, 5, None)).unwrap();
    assert_hits(&hits, &expected(&docs, &q, &stats, &p, 5, None));
    assert!(metrics.windows_pruned > 0, "{metrics:?}");
    assert_eq!(metrics.blocks_read, 1);
    let allowed: RoaringBitmap = [150, 250, 500, 1100, 1600].into_iter().collect();
    let hits = block_on(reader.search(&q, &stats, &p, 3, Some(&allowed))).unwrap();
    assert_hits(&hits, &expected(&docs, &q, &stats, &p, 3, Some(&allowed)));
}

#[test]
fn corrupt_sections_and_short_reads_return_errors() {
    let p = FtsParams::default();
    let docs = vec![tokenize("fox dog fox", &p)];
    let bytes = build(&docs, true, p.tokenizer);
    for index in [bytes.len() - 1, bytes.len() - 72, bytes.len() - 80] {
        let mut corrupt = bytes.clone();
        corrupt[index] ^= 1;
        assert!(
            block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(
                corrupt
            ))))
            .is_err()
        );
    }
    let mut corrupt = bytes.clone();
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    corrupt[header.chunks[0].1 as usize] ^= 1;
    let reader = open(corrupt);
    assert!(block_on(reader.stats()).is_err());
    for len in 0..72 {
        assert!(
            block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(
                bytes[..len].to_vec()
            ))))
            .is_err()
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]
    #[test]
    fn indexed_search_equals_brute_force(
        raw in prop::collection::vec(prop::collection::vec(0u8..12,0..28),0..350),
        query in prop::collection::vec(0u8..14,0..8), prefix in any::<bool>(),
        k in 0usize..25, b in 0.0f32..1.0, k1 in 0.01f32..4.0,k3 in 0.01f32..20.0,
        mask in 1u32..8,
    ) {
        let params=FtsParams { b,k1,k3,..FtsParams::default() };
        let docs:Vec<_>=raw.iter().map(|d|d.iter().enumerate().map(|(i,t)|Token::new(format!("term{t}"),i as u32)).collect()).collect();
        let query=Query::new(query.iter().enumerate().map(|(i,t)|Token::new(format!("term{t}"),i as u32)).collect(),prefix);
        let allowed:RoaringBitmap=(0..docs.len() as u32).filter(|i|i%mask==0).collect();
        let reader=open(build(&docs,true,params.tokenizer));
        // Add an external collection to ensure pruning never assumes local statistics.
        let mut stats=block_on(reader.stats()).unwrap();stats.merge(&CorpusStats::from_documents(&[vec![Token::new("term1",0),Token::new("external",1)]]));
        for allowed in [None,Some(&allowed)] {
            let actual=block_on(reader.search(&query,&stats,&params,k,allowed)).unwrap();
            assert_hits(&actual,&expected(&docs,&query,&stats,&params,k,allowed));
            let prefetched=block_on(reader.search_prefetched(&query,&stats,&params,k,allowed)).unwrap();
            prop_assert_eq!(prefetched, actual);
        }
        let all:RoaringBitmap=docs.iter().enumerate().filter(|(_,d)|matches_all_tokens(d,&query,params.tokenizer)).map(|(i,_)|i as u32).collect();
        prop_assert_eq!(block_on(reader.contains_all_tokens(&query)).unwrap(),all);
        if !prefix {
            let phrase:RoaringBitmap=docs.iter().enumerate().filter(|(_,d)|matches_token_sequence(d,&query)).map(|(i,_)|i as u32).collect();
            prop_assert_eq!(block_on(reader.contains_token_sequence(&query)).unwrap(),phrase);
        }
    }
}

#[test]
fn long_lists_preserve_exact_scores_with_rare_terms_stopwords_and_prefixes() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..32_769)
        .map(|row| {
            let mut words = vec!["common", "the", "of"];
            if row % 5 == 0 {
                words.push("common");
            }
            if row % 97 == 0 {
                words.push("rare");
            }
            if row % 193 == 0 {
                words.push("other");
            }
            if row % 257 == 0 {
                words.push("prefix");
            }
            if row % 128 == 0 {
                words.extend(["boundary", "boundary"]);
            }
            if row == 32_768 {
                words.extend(std::iter::repeat_n("rare", 1_030));
            }
            tokenize(&words.join(" "), &params)
        })
        .collect();
    let reader = open(build(&docs, false, params.tokenizer));
    let mut stats = CorpusStats::from_documents(&docs);
    stats.merge(&CorpusStats::from_documents(&[tokenize(
        "external rare common",
        &params,
    )]));
    let allowed: RoaringBitmap = (129..3_000).chain(32_760..32_780).collect();
    for (text, prefix) in [
        ("common the of", false),
        ("the rare rare of other boundary", false),
        ("rare common pre", true),
        ("common pre", true),
        ("pre", true),
    ] {
        let query = Query::new(tokenize(text, &params), prefix);
        for k in [1, 10, 129] {
            for filter in [None, Some(&allowed)] {
                let reference = expected(&docs, &query, &stats, &params, k, filter);
                for _ in 0..2 {
                    let hits =
                        block_on(reader.search_prefetched(&query, &stats, &params, k, filter))
                            .unwrap();
                    assert_eq!(
                        hits,
                        reference,
                        "{text}, k={k}, filtered={}",
                        filter.is_some()
                    );
                }
            }
        }
    }
    // Reuse the same reader after both IDF-only changes and normalization changes.
    // Cached frame maxima must remain independent of IDF and query frequency,
    // and must be discarded with the old normalization table.
    stats.total_docs *= 2;
    let query = Query::new(tokenize("rare rare common of", &params), false);
    for (k1, b, k3, average_scale) in [
        (1.2, 0.75, 19.0, 1.0),
        (0.01, 1.0, 0.01, 1.3),
        (4.0, 0.0, 8.0, 0.8),
        (1.2, 0.75, 8.0, 1.0),
    ] {
        let params = FtsParams {
            k1,
            b,
            k3,
            ..params.clone()
        };
        stats.average_doc_length *= average_scale;
        let reference = expected(&docs, &query, &stats, &params, 10, None);
        for _ in 0..2 {
            assert_eq!(
                block_on(reader.search_prefetched(&query, &stats, &params, 10, None)).unwrap(),
                reference
            );
        }
    }
}

#[test]
fn broad_prefix_expansion_keeps_window_metadata_bounded_and_scores_exact() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..4_097)
        .map(|row| tokenize(&format!("common p{row:05}a p{row:05}b"), &params))
        .collect();
    let reader = open(build(&docs, false, params.tokenizer));
    let stats = CorpusStats::from_documents(&docs);
    let query = Query::new(tokenize("common p", &params), true);
    let allowed: RoaringBitmap = (1_001..1_123).collect();
    for filter in [None, Some(&allowed)] {
        let hits = block_on(reader.search_prefetched(&query, &stats, &params, 10, filter)).unwrap();
        assert_eq!(hits, expected(&docs, &query, &stats, &params, 10, filter));
    }
}

#[test]
fn shared_threshold_keeps_global_top_k_ties_and_late_winners() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..30_000)
        .map(|row| {
            tokenize(
                if (10_000..20_000).contains(&row) {
                    "common common needle prefix"
                } else {
                    "common filler filler filler filler filler filler prefix"
                },
                &params,
            )
        })
        .collect();
    let readers: Vec<_> = docs
        .chunks(10_000)
        .map(|part| open(build(part, false, params.tokenizer)))
        .collect();
    let stats = CorpusStats::from_documents(&docs);
    for (text, prefix) in [
        ("common", false),
        ("common needle needle", false),
        ("common pre", true),
    ] {
        let query = Query::new(tokenize(text, &params), prefix);
        for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
            let threshold = SearchThreshold::new(10);
            let mut hits = Vec::new();
            for part in order {
                let result = block_on(
                    readers[part]
                        .search_prefetched_shared(&query, &stats, &params, None, &threshold),
                )
                .unwrap();
                if part == 2 && order[0] == 1 {
                    assert!(
                        result.is_empty(),
                        "the established floor excludes every weaker row"
                    );
                }
                hits.extend(result.into_iter().map(|mut hit| {
                    hit.row += part as u32 * 10_000;
                    hit
                }));
            }
            hits.sort_unstable_by(|a, b| b.cmp(a));
            hits.truncate(10);
            assert_eq!(hits, expected(&docs, &query, &stats, &params, 10, None));
        }
        let threshold = SearchThreshold::new(10);
        let mut hits: Vec<_> = std::thread::scope(|scope| {
            let tasks: Vec<_> = readers
                .iter()
                .enumerate()
                .map(|(part, reader)| {
                    let query = &query;
                    let stats = &stats;
                    let threshold = &threshold;
                    let params = &params;
                    scope.spawn(move || {
                        block_on(
                            reader.search_prefetched_shared(query, stats, params, None, threshold),
                        )
                        .unwrap()
                        .into_iter()
                        .map(|mut hit| {
                            hit.row += part as u32 * 10_000;
                            hit
                        })
                        .collect::<Vec<_>>()
                    })
                })
                .collect();
            tasks
                .into_iter()
                .flat_map(|task| task.join().unwrap())
                .collect()
        });
        hits.sort_unstable_by(|a, b| b.cmp(a));
        hits.truncate(10);
        assert_eq!(hits, expected(&docs, &query, &stats, &params, 10, None));
    }
}

#[test]
fn merged_threshold_floor_bounds_every_row_it_leaves_out() {
    let params = FtsParams::default();
    // Several score levels (needle count and length vary), spread over three segments.
    let docs: Vec<_> = (0..30_000usize)
        .map(|row| {
            let text = format!(
                "common {}filler{}{}",
                "needle ".repeat(row % 7),
                " pad".repeat(row % 5),
                if row % 193 == 0 { " edge" } else { "" },
            );
            tokenize(&text, &params)
        })
        .collect();
    let readers: Vec<_> = docs
        .chunks(10_000)
        .map(|part| open(build(part, false, params.tokenizer)))
        .collect();
    let stats = CorpusStats::from_documents(&docs);
    let query = Query::new(tokenize("common needle", &params), false);
    let all = expected(&docs, &query, &stats, &params, docs.len(), None);
    for n in [10usize, 100, 1_000] {
        let collect = |threshold: &SearchThreshold, concurrent: bool, order: [usize; 3]| {
            let search = |part: usize| {
                block_on(
                    readers[part]
                        .search_prefetched_shared(&query, &stats, &params, None, threshold),
                )
                .unwrap()
                .into_iter()
                .map(|mut hit| {
                    hit.row += part as u32 * 10_000;
                    hit
                })
                .collect::<Vec<_>>()
            };
            if concurrent {
                std::thread::scope(|scope| {
                    let tasks: Vec<_> = order
                        .into_iter()
                        .map(|part| scope.spawn(move || search(part)))
                        .collect();
                    tasks
                        .into_iter()
                        .flat_map(|task| task.join().unwrap())
                        .collect::<Vec<_>>()
                })
            } else {
                order.into_iter().flat_map(search).collect::<Vec<_>>()
            }
        };
        for (concurrent, order) in [(false, [0, 1, 2]), (false, [2, 1, 0]), (true, [0, 1, 2])] {
            let threshold = SearchThreshold::merged(n);
            let mut hits = collect(&threshold, concurrent, order);
            let floor = threshold.floor();
            // Rows it left out score at most the floor, which never passes the `n`th best score.
            assert!(floor <= all[n - 1].score, "n = {n}");
            let kept: std::collections::HashSet<u32> = hits.iter().map(|hit| hit.row).collect();
            for hit in all.iter().take_while(|hit| hit.score > floor) {
                assert!(
                    kept.contains(&hit.row),
                    "row {} above the floor was lost",
                    hit.row
                );
            }
            // The best `n` of the union are the best `n` rows.
            hits.sort_unstable_by(|a, b| b.cmp(a));
            hits.truncate(n);
            assert_eq!(hits, all[..n], "n = {n}");
        }
    }
}

#[test]
fn window_gate_keeps_every_row_that_can_reach_the_total() {
    use bf_text::{BoostWindowGate, WindowGate};
    let params = FtsParams::default();
    let rows = 20_000usize;
    // Two fields over the same rows: a short title and a longer text, so a staged round's cheap
    // clause (the title) can cap what its rows add to the expensive one (the text).
    let titles: Vec<_> = (0..rows)
        .map(|row| {
            let word = if row % 13 == 0 && row < 3_000 {
                "needle"
            } else {
                "other"
            };
            tokenize(&format!("{word} t{}", row % 3), &params)
        })
        .collect();
    let texts: Vec<_> = (0..rows)
        .map(|row| {
            let text = format!(
                "common {}filler{}",
                "needle ".repeat(row % 7),
                " pad".repeat(row % 5)
            );
            tokenize(&text, &params)
        })
        .collect();
    let (title_reader, text_reader) = (
        open(build(&titles, false, params.tokenizer)),
        open(build(&texts, false, params.tokenizer)),
    );
    let (title_stats, text_stats) = (
        CorpusStats::from_documents(&titles),
        CorpusStats::from_documents(&texts),
    );
    let title_query = Query::new(tokenize("needle", &params), false);
    let text_query = Query::new(tokenize("common needle edge", &params), false);
    let title_all = expected(&titles, &title_query, &title_stats, &params, rows, None);
    let text_all = expected(&texts, &text_query, &text_stats, &params, rows, None);
    let score_of = |hits: &[bf_text::SearchHit]| {
        let mut by_row = vec![0.0f64; rows];
        for hit in hits {
            by_row[hit.row as usize] = f64::from(hit.score);
        }
        by_row
    };
    let (title_score, text_score) = (score_of(&title_all), score_of(&text_all));
    let codes: Vec<_> = (0..rows)
        .map(|row| ((row * 37 + row / 41) % 64) as u16)
        .collect();
    let values = || {
        (0..64)
            .map(|value| f64::from(value) * 0.05)
            .collect::<Vec<_>>()
    };
    let layout = text_reader
        .boost_layout("filters-a", "popularity", &codes, values)
        .unwrap();
    assert!(Arc::ptr_eq(
        &layout,
        &text_reader
            .boost_layout("filters-a", "popularity", &codes, || {
                panic!("a warm boost layout was rebuilt")
            })
            .unwrap(),
    ));
    // Changed corpus statistics replace the saturation table, but not the layout.
    let changed = CorpusStats::from_documents(&texts[..rows / 2]);
    let before = text_reader.boost_layouts_held();
    let query = Query::new(tokenize("needle", &params), false);
    block_on(text_reader.search(&query, &changed, &params, 10, None)).unwrap();
    assert!(Arc::ptr_eq(
        &layout,
        &text_reader
            .boost_layout("filters-a", "popularity", &codes, || {
                panic!("a stats change rebuilt the strata")
            })
            .unwrap(),
    ));
    assert_eq!(text_reader.boost_layouts_held(), before);
    // Other codes under the same attribute name get their own layout.
    let other = text_reader
        .boost_layout("filters-b", "popularity", &codes, values)
        .unwrap();
    assert!(!Arc::ptr_eq(&layout, &other));
    assert_eq!(text_reader.boost_layouts_held(), before + 1);

    // The cheap clause reports a bound for every window, and no row passes its window's bound.
    let (_, bounds) = block_on(title_reader.search_prefetched_shared_bounds(
        &title_query,
        &title_stats,
        &params,
        None,
        &SearchThreshold::merged(rows),
    ))
    .unwrap();
    let bounds = bounds.expect("the search computed its bounds");
    for (row, &score) in title_score.iter().enumerate() {
        let bound = bounds.get(row / bf_text::WINDOW).copied().unwrap_or(0.0);
        assert!(
            score <= bound,
            "row {row}: score {score} over bound {bound}"
        );
    }

    // The expensive clause, gated on a total that only some rows reach, still returns every such row.
    for boost in [None, Some(layout.as_ref())] {
        let values = values();
        let bonus = |code: Option<u16>| code.map_or(0.0, |code| values[usize::from(code)]);
        let total: Vec<f64> = (0..rows)
            .map(|r| title_score[r] + text_score[r] + bonus(boost.map(|_| codes[r])))
            .collect();
        let mut sorted = total.clone();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        for level in [sorted[10], sorted[500], sorted[5_000]] {
            let threshold = SearchThreshold::merged(rows);
            let hits = if let Some(layout) = boost {
                block_on(text_reader.search_prefetched_boost_gated(
                    &text_query,
                    &text_stats,
                    &params,
                    None,
                    &threshold,
                    &BoostWindowGate {
                        caps: &bounds,
                        layout,
                        keeps: &|cap, bound, code| cap + bound + bonus(Some(code)) >= level,
                    },
                ))
            } else {
                block_on(text_reader.search_prefetched_gated(
                    &text_query,
                    &text_stats,
                    &params,
                    None,
                    &threshold,
                    &WindowGate {
                        caps: &bounds,
                        keeps: &|cap, bound| cap + bound >= level,
                    },
                ))
            }
            .unwrap();
            let kept: std::collections::HashSet<u32> = hits.iter().map(|hit| hit.row).collect();
            for row in (0..rows).filter(|&r| total[r] >= level) {
                assert!(
                    kept.contains(&(row as u32)),
                    "row {row} reaching {level} was lost"
                );
            }
            for hit in &hits {
                assert_eq!(f64::from(hit.score), text_score[hit.row as usize]);
            }
            if level == sorted[10] {
                assert!(hits.len() < text_all.len(), "the gate skipped nothing");
            }
        }
    }
}

#[test]
fn missing_and_empty_fields_have_distinct_corpus_statistics() {
    let p = FtsParams::default();
    let mut builder = SegmentBuilder::new(true);
    builder.add_document(&tokenize("fox fox", &p)).unwrap();
    builder.add_document(&[]).unwrap();
    builder.add_missing_document().unwrap();
    let reader = open(builder.finish().unwrap());
    assert_eq!(reader.num_docs(), 3);
    assert_eq!(reader.doc_lengths(), &[2, 1, 0]);
    assert_eq!(block_on(reader.stats()).unwrap().total_docs, 2);
    assert_eq!(block_on(reader.stats()).unwrap().average_doc_length, 1.5);
    let q = Query::new(tokenize("fox", &p), false);
    let hits =
        block_on(reader.search(&q, &block_on(reader.stats()).unwrap(), &p, 10, None)).unwrap();
    let stats = CorpusStats::from_documents(&[tokenize("fox fox", &p), vec![]]);
    assert!(
        (hits[0].score - score_document(&tokenize("fox fox", &p), &q, &stats, &p)).abs() < 1e-6
    );
    let all = block_on(reader.contains_all_tokens(&Query::default())).unwrap();
    assert_eq!(all.len(), 3);
}

struct ShortRead(MemoryRangeRead);
#[async_trait::async_trait]
impl RangeRead for ShortRead {
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        let bytes = self.0.read(range).await?;
        Ok(bytes.slice(..bytes.len().saturating_sub(1)))
    }
    fn len(&self) -> u64 {
        self.0.len()
    }
}

#[test]
fn truncated_range_responses_return_unexpected_eof() {
    let source = ShortRead(MemoryRangeRead::from(build(&[], false, Tokenizer::WordV4)));
    let error = block_on(SegmentReader::open(Arc::new(source)))
        .err()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn prefetched_postings_match_demand_search_with_prefixes_repetition_and_filters() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..2000)
        .map(|row| {
            tokenize(
                &format!("common term{} term{} prefix{}", row % 19, row % 7, row % 11),
                &params,
            )
        })
        .collect();
    let reader = open(build(&docs, true, params.tokenizer));
    let stats = block_on(reader.stats()).unwrap();
    for (text, prefix) in [
        ("common term1 term1", false),
        ("term1 pre", true),
        ("missing", false),
        ("", false),
    ] {
        let query = Query::new(tokenize(text, &params), prefix);
        let allowed: RoaringBitmap = (130..170).chain(1024..1200).collect();
        for filter in [None, Some(&allowed)] {
            let plan = block_on(reader.prefetch_plan(&query, filter)).unwrap();
            assert!(
                plan.windows(2)
                    .all(|ranges| ranges[0].end <= ranges[1].start)
            );
            assert!(plan.iter().all(|range| range.start < range.end));
            let actual =
                block_on(reader.search_prefetched(&query, &stats, &params, 20, filter)).unwrap();
            let demand = block_on(reader.search(&query, &stats, &params, 20, filter)).unwrap();
            assert_hits(&actual, &demand);
            assert_hits(
                &actual,
                &expected(&docs, &query, &stats, &params, 20, filter),
            );
        }
    }
    let query = Query::new(tokenize("common", &params), false);
    assert!(
        block_on(reader.prefetch_plan(&query, Some(&RoaringBitmap::new())))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn chunked_dictionary_reads_only_the_query_terms_chunks() {
    let p = FtsParams::default();
    // 12,000 distinct terms span many dictionary bundles.
    let docs: Vec<_> = (0..4000)
        .map(|i| {
            tokenize(
                &format!("w{:05} w{:05} w{:05}", i * 3, i * 3 + 1, i * 3 + 2),
                &p,
            )
        })
        .collect();
    let bytes = build(&docs, false, p.tokenizer);
    let total = bytes.len() as u64;
    let reads = Arc::new(Mutex::new(Vec::new()));
    let reader = block_on(SegmentReader::open(Arc::new(Recording {
        bytes: bytes.into(),
        reads: reads.clone(),
    })))
    .unwrap();
    reads.lock().unwrap().clear();
    let stats = CorpusStats {
        total_docs: 4000,
        average_doc_length: 3.0,
        document_frequencies: (0..12000).map(|i| (format!("w{i:05}"), 1)).collect(),
    };
    let q = Query::new(tokenize("w09000", &p), false);
    let hits = block_on(reader.search(&q, &stats, &p, 10, None)).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].row, 3000);
    // Only the term's dictionary bundle, including its record and posting block.
    let bytes_read: u64 = reads.lock().unwrap().iter().map(|r| r.end - r.start).sum();
    assert!(bytes_read < total / 10, "{bytes_read} of {total}");
    // Every term resolves across chunk boundaries, and prefixes span chunks.
    for i in [0u32, 2047, 2048, 2049, 6000, 11999] {
        let q = Query::new(tokenize(&format!("w{i:05}"), &p), false);
        let hits = block_on(reader.search(&q, &stats, &p, 10, None)).unwrap();
        assert_eq!(hits.len(), 1, "term {i}");
        assert_eq!(hits[0].row, i / 3);
    }
    let prefix = Query::new(tokenize("w0", &p), true);
    let hits = block_on(reader.search(&prefix, &stats, &p, 20000, None)).unwrap();
    assert_eq!(hits.len(), 3334);
    let stats = block_on(reader.stats()).unwrap();
    assert_eq!(stats.document_frequencies.len(), 12000);
}

/// Current segments open from a header kept elsewhere (no object read), load lengths on demand, and
/// the pruned prefetching search matches the exhaustive reference on a corpus with hot and rare terms.
#[test]
fn header_opened_reader_searches_like_the_full_reader() {
    let params = FtsParams::default();
    let mut docs = Vec::new();
    for i in 0..6000u32 {
        let mut text = format!("the common word{} filler{}", i % 7, i % 1301);
        if i % 3 == 0 {
            text.push_str(" often often");
        }
        if i % 997 == 0 {
            text.push_str(" rare alpha");
        }
        if i % 2003 == 5 {
            text.push_str(" rare beta beta");
        }
        docs.push(tokenize(&text, &params));
    }
    let bytes = build(&docs, true, Tokenizer::WordV4);
    let header = bf_text::text_header(&bytes)
        .unwrap()
        .expect("current text header");
    let source = Arc::new(MemoryRangeRead::from(bytes.clone()));
    let hinted = SegmentReader::open_with_header(source, &header).unwrap();
    let full = open(bytes);
    let stats = CorpusStats::from_documents(&docs);
    for text in [
        "rare alpha",
        "the rare beta",
        "common often rare",
        "the common word3",
        "filler5 often alpha",
        "missing",
    ] {
        let query = Query::new(tokenize(text, &params), false);
        let want = expected(&docs, &query, &stats, &params, 10, None);
        let a = block_on(hinted.search_prefetched(&query, &stats, &params, 10, None)).unwrap();
        let b = block_on(full.search_prefetched(&query, &stats, &params, 10, None)).unwrap();
        assert_hits(&a, &want);
        assert_hits(&b, &want);
    }
}

#[test]
fn dictionary_bundle_fetches_short_terms_without_a_record_or_posting_wave() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..2000)
        .map(|i| tokenize(&format!("common unique{i:05}"), &params))
        .collect();
    let bytes = build(&docs, true, params.tokenizer);
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    assert!(header.is_current());
    let reads = Arc::new(Mutex::new(Vec::new()));
    let reader = SegmentReader::open_with_header(
        Arc::new(Recording {
            bytes: bytes.into(),
            reads: reads.clone(),
        }),
        &header,
    )
    .unwrap();
    assert!(reads.lock().unwrap().is_empty());
    let query = Query::new(tokenize("unique01000", &params), false);
    block_on(reader.prefetch_plan(&query, None)).unwrap();
    assert_eq!(
        reads.lock().unwrap().len(),
        2,
        "lengths and one dictionary bundle"
    );
    reads.lock().unwrap().clear();
    let stats = CorpusStats::from_documents(&docs);
    let hits = block_on(reader.search_prefetched(&query, &stats, &params, 10, None)).unwrap();
    assert_hits(&hits, &expected(&docs, &query, &stats, &params, 10, None));
    assert!(
        reads.lock().unwrap().is_empty(),
        "record and postings arrived with the dictionary"
    );
}

#[test]
fn decoded_blocks_are_reused_with_new_statistics_and_allowed_rows() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..20000)
        .map(|i| {
            tokenize(
                if i % 32 == 0 {
                    "common needle"
                } else {
                    "common"
                },
                &params,
            )
        })
        .collect();
    let bytes = build(&docs, false, params.tokenizer);
    let reads = Arc::new(Mutex::new(Vec::new()));
    let reader = block_on(SegmentReader::open(Arc::new(Recording {
        bytes: bytes.into(),
        reads: reads.clone(),
    })))
    .unwrap();
    let mut stats = CorpusStats::from_documents(&docs);
    let query = Query::new(tokenize("needle", &params), false);
    // Read all sparse-term blocks, so any later allowed mask is covered.
    block_on(reader.search_prefetched(&query, &stats, &params, docs.len(), None)).unwrap();
    stats.total_docs *= 3;
    stats.average_doc_length *= 1.5;
    let allowed = (0..20000).filter(|row| row % 13 == 0).collect();
    let query = Query::new(tokenize("needle needle", &params), false);
    reads.lock().unwrap().clear();
    let hits =
        block_on(reader.search_prefetched(&query, &stats, &params, 10, Some(&allowed))).unwrap();
    assert_hits(
        &hits,
        &expected(&docs, &query, &stats, &params, 10, Some(&allowed)),
    );
    assert!(
        reads.lock().unwrap().is_empty(),
        "decoded immutable blocks need no range reads"
    );
}

#[test]
fn row_aligned_sparse_bounds_prune_disjoint_term_maxima() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..20000)
        .map(|row| {
            let mut tokens = vec![Token::new("common", 0)];
            // Two sparse terms share many row windows, but usually occur on different
            // rows. Only twelve rows contain both and establish the true top-k threshold.
            if row % 32 == 0 {
                tokens.push(Token::new("alpha", 1));
            }
            if row % 32 == 1 || (row < 384 && row % 32 == 0) {
                tokens.push(Token::new("beta", 2));
            }
            tokens
        })
        .collect();
    let reader = open(build(&docs, false, params.tokenizer));
    let stats = CorpusStats::from_documents(&docs);
    let query = Query::new(tokenize("common alpha beta", &params), false);
    let (hits, metrics) =
        block_on(reader.search_prefetched_with_metrics(&query, &stats, &params, 10, None)).unwrap();
    assert_hits(&hits, &expected(&docs, &query, &stats, &params, 10, None));
    assert!(metrics.windows_pruned > 100, "{metrics:?}");
    assert!(metrics.rows_scored < 4000, "{metrics:?}");
}

#[test]
fn dense_frames_reuse_data_but_rescore_changed_statistics_and_masks() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..16_384)
        .map(|row| {
            tokenize(
                if row % 7 == 0 {
                    "common common needle"
                } else {
                    "common filler filler filler"
                },
                &params,
            )
        })
        .collect();
    let reads = Arc::new(Mutex::new(Vec::new()));
    let reader = block_on(SegmentReader::open(Arc::new(Recording {
        bytes: build(&docs, false, params.tokenizer).into(),
        reads: reads.clone(),
    })))
    .unwrap();
    let mut stats = CorpusStats::from_documents(&docs);
    let query = Query::new(tokenize("common", &params), false);
    block_on(reader.search_prefetched(&query, &stats, &params, docs.len(), None)).unwrap();
    stats.total_docs *= 2;
    stats.average_doc_length *= 1.7;
    let params = FtsParams {
        k1: 0.73,
        b: 1.0,
        k3: 0.13,
        ..params
    };
    let query = Query::new(tokenize("common common", &params), false);
    let allowed: RoaringBitmap = (0..docs.len() as u32).filter(|row| row % 5 == 0).collect();
    reads.lock().unwrap().clear();
    let hits =
        block_on(reader.search_prefetched(&query, &stats, &params, 10, Some(&allowed))).unwrap();
    assert_eq!(
        hits,
        expected(&docs, &query, &stats, &params, 10, Some(&allowed))
    );
    assert!(
        reads.lock().unwrap().is_empty(),
        "validated dense data needs no repeated range read"
    );
}

#[test]
fn cached_normalization_bounds_preserve_prefix_presence_without_idf() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..16_385)
        .map(|row| tokenize(if row % 512 < 256 { "common" } else { "filler" }, &params))
        .collect();
    let reader = open(build(&docs, false, params.tokenizer));
    // Prefix scoring does not depend on corpus statistics. Even a zero
    // normalization value must retain presence, and distinguish empty windows.
    let stats = CorpusStats::default();
    let query = Query::new(tokenize("common co", &params), true);
    let empty_windows: RoaringBitmap = (256..512).chain(768..1024).collect();
    for _ in 0..3 {
        for filter in [None, Some(&empty_windows)] {
            let hits =
                block_on(reader.search_prefetched(&query, &stats, &params, 10, filter)).unwrap();
            assert_eq!(hits, expected(&docs, &query, &stats, &params, 10, filter));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn rounded_sparse_partials_preserve_exact_top_k(
        k1 in 0.01f32..4.0, b in 0.0f32..1.0, k3 in 0.01f32..20.0,
        repeats in 1usize..5, bias in 0u32..64,
    ) {
        let params = FtsParams { k1, b, k3, ..FtsParams::default() };
        let docs: Vec<_> = (0..8_192u32).map(|row| {
            let mut words = vec!["a", "c", "e"];
            if row % 5 == 0 { words.push("c"); }
            for (divisor, term) in [(7,"b"),(11,"d"),(13,"f")] {
                if row % divisor == 0 { words.push(term); }
            }
            words.extend(std::iter::repeat_n("filler", (row % 9) as usize));
            words.into_iter().enumerate().map(|(i,t)| Token::new(t,i as u32)).collect()
        }).collect();
        let reader = open(build(&docs, false, params.tokenizer));
        let mut stats = CorpusStats::from_documents(&docs);
        stats.total_docs += u64::from(bias);
        let query = Query::new((0..repeats).flat_map(|_| ["a","b","c","d","e","f"])
            .enumerate().map(|(i,t)| Token::new(t,i as u32)).collect(), false);
        let allowed: RoaringBitmap = (0..docs.len() as u32).filter(|row| (row+bias)%3 != 0).collect();
        for k in [1,10,31] {
            for filter in [None,Some(&allowed)] {
                let hits = block_on(reader.search_prefetched(&query,&stats,&params,k,filter)).unwrap();
                prop_assert_eq!(hits, expected(&docs,&query,&stats,&params,k,filter));
            }
        }
    }
}

fn block_sparse_mixed_case(
    windows: usize,
    tail: usize,
    k1: f32,
    b: f32,
    phase: usize,
    stride: usize,
) -> Result<(), TestCaseError> {
    let params = FtsParams {
        k1,
        b,
        ..FtsParams::default()
    };
    let rows = windows * bf_text::WINDOW + tail;
    let allowed: RoaringBitmap = (0..rows)
        .filter(|&row| {
            let window = row / bf_text::WINDOW;
            if window == windows {
                row % bf_text::WINDOW < tail / 2
            } else {
                !(window + phase).is_multiple_of(3) && !(row + phase).is_multiple_of(5)
            }
        })
        .map(|row| row as u32)
        .collect();
    // With more than 32 full windows, the ubiquitous term has more than 32 posting
    // blocks. The rarer terms have short lists and share some windows and rows.
    let docs: Vec<_> = (0..rows)
        .map(|row| {
            let mut words = vec!["common"];
            // The rare term stays in the first half, so later windows can be pruned by bound. It
            // sits on every `stride`th allowed row, so some allowed rare rows always survive the
            // mask (placing it by row number let the mask remove every one at stride 15, phase 0,
            // and nothing was prunable). It also sits on disallowed rows, which a mask leak would
            // return: a leaked row outranks the allowed ones and breaks the comparison.
            if row < rows / 2
                && if allowed.contains(row as u32) {
                    (allowed.rank(row as u32) as usize - 1).is_multiple_of(stride)
                } else {
                    row.is_multiple_of(stride)
                }
            {
                words.extend(["rare", "rare"]);
            }
            if (row + phase) % 23 <= 2 {
                words.push("other");
            }
            words.extend(std::iter::repeat_n("filler", row % 21));
            words
                .into_iter()
                .enumerate()
                .map(|(i, word)| Token::new(word, i as u32))
                .collect()
        })
        .collect();
    let reader = open(build(&docs, false, params.tokenizer));
    let stats = CorpusStats::from_documents(&docs);
    let query = Query::new(tokenize("common rare other common", &params), false);
    let mut prefiltered = 0;
    for k in [10, 50] {
        let actual =
            block_on(reader.search_prefetched(&query, &stats, &params, k, Some(&allowed))).unwrap();
        let reference = expected(&docs, &query, &stats, &params, k, Some(&allowed));
        let floor = reference.last().unwrap().score;
        let threshold = bf_text::SearchThreshold::new(k);
        threshold.raise(floor);
        let gate = bf_text::WindowGate {
            caps: &[],
            keeps: &|_, bound| bound >= f64::from(floor),
        };
        let (gated, metrics) = block_on(reader.search_prefetched_shared_with_metrics(
            &query,
            &stats,
            &params,
            Some(&allowed),
            &threshold,
            Some(&gate),
        ))
        .unwrap();
        prefiltered += metrics.windows_prefiltered;
        for hits in [actual, gated] {
            prop_assert_eq!(hits.len(), reference.len());
            for (actual, reference) in hits.iter().zip(&reference) {
                prop_assert_eq!(
                    (actual.row, actual.score.to_bits()),
                    (reference.row, reference.score.to_bits()),
                );
            }
        }
    }
    // The second search has admitted the ubiquitous term's dense array. The gated search
    // admitted compact maxima for the short terms, and they pruned windows.
    prop_assert!(reader.dense_arrays().0 > 0);
    prop_assert!(
        reader.compact_entries() > 0,
        "no compact maxima were admitted"
    );
    prop_assert!(prefiltered > 0, "the compact maxima pruned nothing");
    let bounds = block_on(reader.window_bounds(&query, &stats, &params)).unwrap();
    for (row, doc) in docs.iter().enumerate() {
        prop_assert!(
            bounds[row / bf_text::WINDOW]
                >= f64::from(score_document(doc, &query, &stats, &params))
        );
    }
    Ok(())
}

/// Strides that divide the mask's period of 5 once left no allowed row holding the rare term, so
/// the compact maxima could prune nothing. Every stride and phase must prune, at every `k1`.
#[test]
fn block_sparse_masks_prune_for_every_stride_and_phase() {
    for (stride, phase) in (3..19).flat_map(|stride| (0..6).map(move |phase| (stride, phase))) {
        for (k1, b) in [(0.01, 0.0), (1.2, 0.75)] {
            block_sparse_mixed_case(33, 9, k1, b, phase, stride)
                .unwrap_or_else(|e| panic!("stride {stride} phase {phase} k1 {k1}: {e}"));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn block_sparse_masks_preserve_mixed_term_scores(
        windows in 33usize..39,
        tail in 3usize..bf_text::WINDOW,
        k1 in 0.01f32..8.0,
        b in 0.0f32..=1.0,
        phase in 0usize..6,
        stride in 3usize..19,
    ) {
        block_sparse_mixed_case(windows, tail, k1, b, phase, stride)?;
    }
}

#[test]
fn dense_frequency_arrays_preserve_score_bits_and_respect_the_budget() {
    let params = FtsParams::default();
    // A nonsparse term, partial final windows, missing rows, and byte overflows.
    let docs: Vec<_> = (0..9001)
        .map(|row| {
            let count = match row % 13 {
                0 => 0,
                1 => 254,
                2 => 255,
                3 => 300,
                _ => row % 5 + 1,
            };
            tokenize(
                &format!(
                    "{} rare{} tail{}",
                    "common ".repeat(count),
                    row % 997,
                    row % 17
                ),
                &params,
            )
        })
        .collect();
    let bytes = build(&docs, true, params.tokenizer);
    let baseline = open(bytes.clone());
    let direct = open(bytes.clone());
    let stats = block_on(baseline.stats()).unwrap();
    // Charges reported to the owning cache: arrays must be paid for, within the pool budget.
    let charged = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let hook = charged.clone();
    direct.set_memo_charge(
        docs.len() * 8,
        Arc::new(move |bytes| hook.store(bytes, std::sync::atomic::Ordering::Relaxed)),
    );
    let first = Query::new(tokenize("common rare1 missing", &params), false);
    block_on(direct.search(&first, &stats, &params, 10, None)).unwrap();
    assert_eq!(
        direct.dense_arrays(),
        (0, 0),
        "one use does not earn an array"
    );
    // A prefix-only expansion is never counted.
    let prefix = Query::new(Vec::new(), true);
    let _ = block_on(direct.search(&prefix, &stats, &params, 10, None));
    block_on(direct.search(&first, &stats, &params, 10, None)).unwrap();
    let (terms, held) = direct.dense_arrays();
    assert_eq!(
        terms, 1,
        "only the dense term earns one: rare and missing terms do not"
    );
    assert!(held > docs.len() && held <= docs.len() * 8);
    assert!(charged.load(std::sync::atomic::Ordering::Relaxed) >= held as u64);
    block_on(direct.search(&first, &stats, &params, 10, None)).unwrap();
    assert_eq!(
        direct.dense_arrays(),
        (terms, held),
        "arrays are built once"
    );
    // A budget too small for an array keeps the posting path.
    let tight = open(bytes.clone());
    tight.set_memo_charge(1, Arc::new(|_| {}));
    for _ in 0..3 {
        block_on(tight.search(&first, &stats, &params, 10, None)).unwrap();
    }
    assert_eq!(tight.dense_arrays(), (0, 0));
    let mut changed = stats.clone();
    changed.average_doc_length *= 1.5;
    let allowed: RoaringBitmap = (0..docs.len() as u32).filter(|r| r % 3 == 0).collect();
    for stats in [&stats, &changed, &stats] {
        for (text, prefix) in [
            ("common", false),
            ("common common rare1", false),
            ("rare1 com", true),
            ("common tail1", false),
        ] {
            let query = Query::new(tokenize(text, &params), prefix);
            for filter in [None, Some(&allowed)] {
                for k in [0, 1, 10, 130] {
                    let expected =
                        block_on(baseline.search_prefetched(&query, stats, &params, k, filter))
                            .unwrap();
                    for actual in [
                        block_on(direct.search_prefetched(&query, stats, &params, k, filter))
                            .unwrap(),
                        block_on(direct.search(&query, stats, &params, k, filter)).unwrap(),
                    ] {
                        assert_eq!(
                            actual
                                .iter()
                                .map(|h| (h.row, h.score.to_bits()))
                                .collect::<Vec<_>>(),
                            expected
                                .iter()
                                .map(|h| (h.row, h.score.to_bits()))
                                .collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn selective_masks_score_allowed_rows_with_the_same_bits_as_the_unfiltered_ranking() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..9001)
        .map(|row| {
            let count = match row % 13 {
                0 => 0,
                1 => 254,
                2 => 255,
                3 => 300,
                _ => row % 5 + 1,
            };
            tokenize(
                &format!(
                    "{} rare{} tail{} mid{}",
                    "common ".repeat(count),
                    row % 997,
                    row % 17,
                    row % 61
                ),
                &params,
            )
        })
        .collect();
    let bytes = build(&docs, true, params.tokenizer);
    let reader = open(bytes.clone());
    let stats = block_on(reader.stats()).unwrap();
    let mut changed = stats.clone();
    changed.average_doc_length *= 1.5;
    let n = docs.len() as u32;
    let random: RoaringBitmap = (0..n)
        .filter(|r| r.wrapping_mul(2_654_435_761) % 200 == 7)
        .collect();
    let contiguous: RoaringBitmap = (4000..4000 + n / 100).collect();
    let mut outside = random.clone();
    outside.insert_range(n..n + 50);
    let masks = [
        random,
        contiguous,
        outside,
        RoaringBitmap::new(),
        (0..3).collect(),
        (0..n).filter(|r| r % 9 == 0).collect(),
        (0..n).filter(|r| r % 5 == 0).collect(),
    ];
    // The second pass runs after dense arrays are earned.
    for pass in 0..2 {
        for stats in [&stats, &changed] {
            for text in [
                "common",
                "common common rare1",
                "rare1 tail1",
                "mid3 common tail1",
                "missing rare5",
            ] {
                let query = Query::new(tokenize(text, &params), false);
                let everything =
                    block_on(reader.search(&query, stats, &params, n as usize, None)).unwrap();
                for mask in &masks {
                    for k in [1, 10, 130] {
                        let expected: Vec<_> = everything
                            .iter()
                            .filter(|h| mask.contains(h.row))
                            .take(k)
                            .map(|h| (h.row, h.score.to_bits()))
                            .collect();
                        for hits in [
                            block_on(reader.search(&query, stats, &params, k, Some(mask))).unwrap(),
                            block_on(reader.search_prefetched(
                                &query,
                                stats,
                                &params,
                                k,
                                Some(mask),
                            ))
                            .unwrap(),
                        ] {
                            let actual: Vec<_> =
                                hits.iter().map(|h| (h.row, h.score.to_bits())).collect();
                            assert_eq!(actual, expected, "pass {pass} {text:?} k={k}");
                        }
                    }
                }
            }
        }
        if pass == 0 {
            assert!(reader.dense_arrays().0 > 0, "the first pass earns arrays");
        }
    }
}

/// Boolean token filters answer from the resident subword index, never a dictionary scan: they
/// must equal the per-document matcher for plain terms, punctuated terms and their subwords,
/// every prefix of each, mixed queries, CJK, and unmatched text, under both word tokenizers.
#[test]
fn boolean_filters_match_the_document_matcher_for_punctuated_terms() {
    let lines = [
        "state-of-the-art search engine",
        "version 3.14.159 released, e-mail me at a.b@c.org",
        "foo_bar baz-qux _lead trail_ -dash +plus $5.00 #tag",
        "naïve-café Ünïcode_mix 東京-大阪 日本語のテキスト 你好世界",
        "plain words only here",
        "a--b c..d e__f 1-2-3 x",
        "don't stop-believing o'neil's it's",
        "",
    ];
    for tokenizer in [Tokenizer::WordV4, Tokenizer::WordV3] {
        let p = FtsParams {
            tokenizer,
            ..FtsParams::default()
        };
        let docs: Vec<_> = lines.iter().map(|l| tokenize(l, &p)).collect();
        let reader = open(build(&docs, false, tokenizer));
        let mut texts = std::collections::BTreeSet::new();
        for doc in &docs {
            for token in doc {
                let word = token.text.as_str();
                texts.insert(word.to_string());
                for part in word.split(|c: char| !c.is_alphanumeric() && c != '_') {
                    texts.insert(part.to_string());
                }
                for end in word.char_indices().map(|(i, _)| i).skip(1) {
                    texts.insert(word[..end].to_string());
                }
            }
        }
        texts.extend(["zzz", "-", "a-b", "3.", "e-"].map(String::from));
        let texts: Vec<_> = texts.into_iter().collect();
        let mut queries: Vec<Vec<&str>> = texts.iter().map(|t| vec![t.as_str()]).collect();
        for pair in texts.chunks(2) {
            queries.push(pair.iter().map(String::as_str).collect());
        }
        let mut checked = 0;
        for prefix in [false, true] {
            for words in &queries {
                let tokens: Vec<_> = words
                    .iter()
                    .enumerate()
                    .map(|(position, w)| Token {
                        text: (*w).to_string(),
                        position: position as u32,
                        element: 0,
                    })
                    .collect();
                let q = Query::new(tokens, prefix);
                let all: RoaringBitmap = (0..docs.len() as u32)
                    .filter(|&i| matches_all_tokens(&docs[i as usize], &q, tokenizer))
                    .collect();
                let any: RoaringBitmap = (0..docs.len() as u32)
                    .filter(|&i| matches_any_token(&docs[i as usize], &q, tokenizer))
                    .collect();
                assert_eq!(
                    block_on(reader.contains_all_tokens(&q)).unwrap(),
                    all,
                    "all {words:?} prefix={prefix} {tokenizer:?}"
                );
                assert_eq!(
                    block_on(reader.contains_any_token(&q)).unwrap(),
                    any,
                    "any {words:?} prefix={prefix} {tokenizer:?}"
                );
                checked += 1;
            }
        }
        assert!(checked > 400, "{checked}");
    }
}

#[test]
fn cold_wide_first_batch_matches_reference_for_every_shape() {
    // Many windows, long terms, and varied lengths and frequencies give the bounds a spread, so a cold
    // search widens its first posting batch while a warm repeat keeps the default. Both must match.
    let params = FtsParams::default();
    let docs: Vec<_> = (0..60_000u32)
        .map(|row| {
            let mut text = String::from("filler");
            for _ in 0..(row * 7 % 13) {
                text.push_str(" pad");
            }
            if row % 3 == 0 {
                text.push_str(" alpha");
            }
            if row % 7 == 0 {
                text.push_str(" beta beta");
            }
            if row % 101 == 0 {
                text.push_str(" gamma");
            }
            if row % 997 < 3 {
                text.push_str(" delta delta delta");
            }
            tokenize(&text, &params)
        })
        .collect();
    let bytes = build(&docs, false, params.tokenizer);
    let stats = CorpusStats::from_documents(&docs);
    let masked: RoaringBitmap = (0..docs.len() as u32).filter(|row| row % 11 < 4).collect();
    for text in [
        "alpha beta",
        "alpha beta gamma",
        "beta delta",
        "alpha gamma delta filler",
    ] {
        let query = Query::new(tokenize(text, &params), false);
        for k in [1, 10, 100] {
            for filter in [None, Some(&masked)] {
                let reader = open(bytes.clone());
                let want = expected(&docs, &query, &stats, &params, k, filter);
                for _ in 0..2 {
                    let got =
                        block_on(reader.search_prefetched(&query, &stats, &params, k, filter))
                            .unwrap();
                    assert_hits(&got, &want);
                }
            }
        }
    }
}

/// The documents behind `tests/fixtures/v8_segment.bft` (written by v0.1.92, format 8); they must stay
/// identical to `documents` in `examples/tf2_fixture.rs`.
fn v8_documents() -> Vec<String> {
    (0..4000)
        .map(|row| {
            format!(
                "common w{} rare{} state-of-the-art{} v{}.{} foo_bar{} {} {}",
                row % 7,
                row % 977,
                row % 13,
                row % 5,
                row % 11,
                row % 3,
                if row % 3 == 0 { "jumps-over" } else { "sleeps" },
                if row % 1000 == 0 {
                    "singleton-row"
                } else {
                    "again"
                },
            )
        })
        .collect()
}

/// Every text a boolean filter might be given over `docs`: each term, its subwords, and its prefixes.
fn boolean_texts(docs: &[Vec<Token>]) -> Vec<String> {
    let mut texts = std::collections::BTreeSet::new();
    for token in docs.iter().flatten() {
        let word = token.text.as_str();
        texts.insert(word.to_string());
        for part in word.split(|c: char| !c.is_alphanumeric() && c != '_') {
            texts.insert(part.to_string());
        }
        for end in word.char_indices().map(|(i, _)| i).skip(1) {
            texts.insert(word[..end].to_string());
        }
    }
    texts.extend(["zzz", "-", "a-b", "3.", "e-", "", "0", "~"].map(String::from));
    // A large vocabulary is sampled evenly, so the matcher (which tokenizes nothing, but visits every
    // document) stays affordable in a debug build.
    let stride = texts.len().div_ceil(150);
    texts.into_iter().step_by(stride).collect()
}

/// Check `contains_all_tokens` and `contains_any_token` against the per-document matcher for every
/// text (as a token and as a last-token prefix) and for pairs of texts. Returns how many queries ran.
fn check_boolean(reader: &SegmentReader, docs: &[Vec<Token>], tokenizer: Tokenizer) -> usize {
    let texts = boolean_texts(docs);
    let mut queries: Vec<Vec<&str>> = texts.iter().map(|t| vec![t.as_str()]).collect();
    for pair in texts.chunks(2) {
        queries.push(pair.iter().map(String::as_str).collect());
    }
    let mut checked = 0;
    for prefix in [false, true] {
        for words in &queries {
            let tokens: Vec<_> = words
                .iter()
                .enumerate()
                .map(|(position, w)| Token {
                    text: (*w).to_string(),
                    position: position as u32,
                    element: 0,
                })
                .collect();
            let q = Query::new(tokens, prefix);
            let all: RoaringBitmap = (0..docs.len() as u32)
                .filter(|&i| matches_all_tokens(&docs[i as usize], &q, tokenizer))
                .collect();
            let any: RoaringBitmap = (0..docs.len() as u32)
                .filter(|&i| matches_any_token(&docs[i as usize], &q, tokenizer))
                .collect();
            assert_eq!(
                block_on(reader.contains_all_tokens(&q)).unwrap(),
                all,
                "all {words:?} prefix={prefix}"
            );
            assert_eq!(
                block_on(reader.contains_any_token(&q)).unwrap(),
                any,
                "any {words:?} prefix={prefix}"
            );
            checked += 1;
        }
    }
    checked
}

#[test]
fn a_format_eight_segment_written_by_v0_1_92_still_reads_and_answers_like_format_nine() {
    let old = include_bytes!("../tests/fixtures/v8_segment.bft").to_vec();
    let header = bf_text::text_header(&old).unwrap().unwrap();
    assert_eq!(header.footer[8..12], 8u32.to_le_bytes());
    // Format 8 stays current and the upgrade passes it through (a pending layout the upgrade returns
    // unchanged is rewritten forever, as v0.1.87 to v0.1.91 did to format 7).
    assert!(header.is_current());
    assert_eq!(header.dictionary_chunks(), header.chunks.len());
    assert_eq!(bf_text::upgrade_segment(old.clone()).unwrap().unwrap(), old);
    let params = FtsParams::default();
    let docs: Vec<Vec<Token>> = v8_documents()
        .iter()
        .enumerate()
        .map(|(row, text)| {
            if row % 500 == 499 {
                vec![]
            } else {
                tokenize(text, &params)
            }
        })
        .collect();
    // The fixture is read by the dictionary scan, a fresh build by the stored index; both match the matcher.
    let checked = check_boolean(&open(old.clone()), &docs, params.tokenizer);
    assert!(checked > 300, "{checked}");
    // The same rows, with the same missing ones, written by this build.
    let mut builder = SegmentBuilder::new(true);
    for (row, doc) in docs.iter().enumerate() {
        if row % 500 == 499 {
            builder.add_missing_document().unwrap();
        } else {
            builder.add_document(doc).unwrap();
        }
    }
    let new = builder.finish().unwrap();
    let new_header = bf_text::text_header(&new).unwrap().unwrap();
    assert_eq!(new_header.footer[8..12], 9u32.to_le_bytes());
    assert!(new_header.chunks.len() > new_header.dictionary_chunks());
    assert_eq!(
        check_boolean(&open(new.clone()), &docs, params.tokenizer),
        checked
    );
    // BM25 answers and the dictionary are the same in both formats.
    let (a, b) = (open(old), open(new));
    assert_eq!(block_on(a.stats()).unwrap(), block_on(b.stats()).unwrap());
    let stats = block_on(a.stats()).unwrap();
    for text in ["common rare5", "state-of-the-art3", "v4.10", "jumps over"] {
        let q = Query::new(tokenize(text, &params), false);
        let x = block_on(a.search_prefetched(&q, &stats, &params, 20, None)).unwrap();
        let y = block_on(b.search_prefetched(&q, &stats, &params, 20, None)).unwrap();
        assert_eq!(x.len(), y.len());
        for (p, q) in x.iter().zip(&y) {
            assert_eq!((p.row, p.score.to_bits()), (q.row, q.score.to_bits()));
        }
    }
}

/// The rows behind `tests/fixtures/v7_punct_segment.bft` (format 7 with punctuated terms).
fn v7_punct_docs() -> Vec<Vec<Token>> {
    let params = FtsParams::default();
    v8_documents()
        .iter()
        .take(2000)
        .enumerate()
        .map(|(row, text)| {
            if row % 500 == 499 {
                vec![]
            } else {
                tokenize(text, &params)
            }
        })
        .collect()
}

#[test]
fn token_filters_on_format_seven_bytes_with_punctuated_terms_match_the_matcher() {
    let old = include_bytes!("../tests/fixtures/v7_punct_segment.bft").to_vec();
    let header = bf_text::text_header(&old).unwrap().unwrap();
    assert_eq!(header.footer[8..12], 7u32.to_le_bytes());
    let docs = v7_punct_docs();
    let tokenizer = FtsParams::default().tokenizer;
    let checked = check_boolean(&open(old.clone()), &docs, tokenizer);
    assert!(checked > 200, "{checked}");
    // The path production uses: a reader opened from a header kept elsewhere.
    let by_header =
        SegmentReader::open_with_header(Arc::new(MemoryRangeRead::from(old)), &header).unwrap();
    assert_eq!(check_boolean(&by_header, &docs, tokenizer), checked);
}

#[test]
fn a_format_eight_fixture_opened_from_its_header_answers_token_filters_like_the_matcher() {
    let old = include_bytes!("../tests/fixtures/v8_segment.bft").to_vec();
    let header = bf_text::text_header(&old).unwrap().unwrap();
    let docs: Vec<Vec<Token>> = v8_documents()
        .iter()
        .enumerate()
        .map(|(row, text)| {
            if row % 500 == 499 {
                vec![]
            } else {
                tokenize(text, &FtsParams::default())
            }
        })
        .collect();
    let reader =
        SegmentReader::open_with_header(Arc::new(MemoryRangeRead::from(old)), &header).unwrap();
    assert!(check_boolean(&reader, &docs, FtsParams::default().tokenizer) > 300);
}

#[test]
fn decoded_subword_chunks_are_charged_to_the_cache_and_stay_bounded() {
    let params = FtsParams::default();
    let docs = compound_documents(6000);
    let bytes = build(&docs, true, params.tokenizer);
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    assert!(header.chunks.len() > header.dictionary_chunks());
    let reader =
        SegmentReader::open_with_header(Arc::new(MemoryRangeRead::from(bytes)), &header).unwrap();
    let charges = Arc::new(Mutex::new(Vec::new()));
    let seen = charges.clone();
    reader.set_memo_charge(
        1 << 20,
        Arc::new(move |bytes| seen.lock().unwrap().push(bytes)),
    );
    let before = reader.resident_bytes();
    let q = |text: &str, prefix| {
        Query::new(
            vec![Token {
                text: text.to_string(),
                position: 0,
                element: 0,
            }],
            prefix,
        )
    };
    assert!(charges.lock().unwrap().is_empty());
    let one = block_on(reader.contains_all_tokens(&q("common", false))).unwrap();
    assert!(!one.is_empty());
    let first = charges.lock().unwrap().last().copied();
    assert!(first.is_some_and(|c| c > 0), "a decoded chunk is charged");
    // Many prefixes decode many chunks; the charge only moves with what is resident, within a budget.
    for start in 0..26u8 {
        let text = ((b'a' + start) as char).to_string();
        block_on(reader.contains_any_token(&q(&text, true))).unwrap();
    }
    let peak = charges.lock().unwrap().iter().copied().max().unwrap();
    assert!(peak >= first.unwrap());
    assert!(peak < (16 << 20), "peak charge {peak}");
    assert_eq!(
        reader.resident_bytes(),
        before,
        "the charge goes through the hook"
    );
}

/// A lowercase word for `n` (base 26), so a dotted run of them stays one term under UAX #29.
fn letters(mut n: usize) -> String {
    let mut out = String::new();
    loop {
        out.push((b'a' + (n % 26) as u8) as char);
        n /= 26;
        if n == 0 {
            return out;
        }
    }
}

fn compound_documents(count: usize) -> Vec<Vec<Token>> {
    let params = FtsParams::default();
    (0..count)
        .map(|row| {
            tokenize(
                &format!(
                    "plain common {}.{}.{} part{}.{} under_score{}",
                    letters(row),
                    letters(row % 977),
                    letters(row * 7 % 1013),
                    row % 31,
                    row % 17,
                    row % 5
                ),
                &params,
            )
        })
        .collect()
}

#[test]
fn a_cold_token_filter_reads_one_subword_chunk_and_one_dictionary_bundle() {
    let params = FtsParams::default();
    let docs = compound_documents(6000);
    let bytes = build(&docs, true, params.tokenizer);
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    let split = header.dictionary_chunks();
    let subwords = &header.chunks[split..];
    assert!(subwords.len() > 3, "{} subword chunks", subwords.len());
    assert!(header.chunks[..split].len() > 3);
    let fences: Vec<&[u8]> = subwords.iter().map(|c| c.0.as_slice()).collect();
    assert!(fences.windows(2).all(|w| w[0] < w[1]));
    let cold = |text: &str, prefix: bool| {
        let reads = Arc::new(Mutex::new(Vec::new()));
        let reader = SegmentReader::open_with_header(
            Arc::new(Recording {
                bytes: bytes.clone().into(),
                reads: reads.clone(),
            }),
            &header,
        )
        .unwrap();
        let q = Query::new(tokenize(text, &params), prefix);
        let rows = block_on(reader.contains_all_tokens(&q)).unwrap();
        let reads = reads.lock().unwrap().clone();
        let inside = |chunks: &[(Vec<u8>, u64, u32, u32)]| {
            reads
                .iter()
                .filter(|r| {
                    chunks
                        .iter()
                        .any(|c| r.start >= c.1 && r.end <= c.1 + u64::from(c.2))
                })
                .count()
        };
        (rows, inside(&header.chunks[..split]), inside(subwords))
    };
    // A word that is a subword of many dotted terms: one subword chunk and one dictionary bundle.
    let (rows, dictionary, subword) = cold("bcd", false);
    assert!(!rows.is_empty());
    assert_eq!((dictionary, subword), (1, 1));
    // An unseen token reads its chunk too, finds nothing, and still reads one of each.
    let (rows, dictionary, subword) = cold("nosuchword", false);
    assert!(rows.is_empty());
    assert!(dictionary <= 1 && subword <= 1);
    // A prefix reads only the chunks whose fences can start with it, never the whole index.
    let (rows, _, subword) = cold("under_s", true);
    assert!(!rows.is_empty());
    assert!(subword <= 2, "{subword}");
}

#[test]
fn stored_subwords_match_the_matcher_across_chunks_and_every_flipped_byte_errors_or_changes_nothing()
 {
    let params = FtsParams::default();
    let docs = compound_documents(3000);
    let bytes = build(&docs, false, params.tokenizer);
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    let subwords = &header.chunks[header.dictionary_chunks()..];
    assert!(subwords.len() > 2);
    let reader = open(bytes.clone());
    let checked = check_boolean(&reader, &docs, params.tokenizer);
    assert!(checked > 250, "{checked}");
    // The same answers from a reader that has only the header, one chunk at a time.
    let hinted =
        SegmentReader::open_with_header(Arc::new(MemoryRangeRead::from(bytes.clone())), &header)
            .unwrap();
    assert_eq!(check_boolean(&hinted, &docs, params.tokenizer), checked);
    let queries: Vec<Query> = ["bcd", "a", "ab", "part3", "k", "under_score2"]
        .iter()
        .flat_map(|t| [false, true].map(|prefix| Query::new(tokenize(t, &params), prefix)))
        .collect();
    let expected: Vec<_> = queries
        .iter()
        .map(|q| block_on(reader.contains_any_token(q)).unwrap())
        .collect();
    let (start, end) = (
        subwords[0].1 as usize,
        (subwords.last().unwrap().1 + u64::from(subwords.last().unwrap().2)) as usize,
    );
    let mut errors = 0;
    for at in (start..end).step_by(11) {
        let mut bad = bytes.clone();
        bad[at] ^= 0x20;
        let reader = open(bad);
        for (q, want) in queries.iter().zip(&expected) {
            match block_on(reader.contains_any_token(q)) {
                Ok(got) => assert_eq!(&got, want, "byte {at} changed an answer without an error"),
                Err(_) => errors += 1,
            }
        }
    }
    assert!(errors > 100, "{errors}");
}

#[test]
fn a_segment_with_no_punctuated_terms_has_an_empty_subword_index() {
    let params = FtsParams::default();
    let docs: Vec<_> = (0..500)
        .map(|i| tokenize(&format!("plain word{} other{}", i % 9, i % 4), &params))
        .collect();
    let bytes = build(&docs, false, params.tokenizer);
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    assert_eq!(header.footer[8..12], 9u32.to_le_bytes());
    assert_eq!(header.chunks.len(), header.dictionary_chunks());
    let reads = Arc::new(Mutex::new(Vec::new()));
    let reader = SegmentReader::open_with_header(
        Arc::new(Recording {
            bytes: bytes.clone().into(),
            reads: reads.clone(),
        }),
        &header,
    )
    .unwrap();
    assert!(check_boolean(&reader, &docs, params.tokenizer) > 20);
    let _ = bytes;
}

fn phrase(reader: &SegmentReader, text: &str, p: &FtsParams) -> Vec<u32> {
    let q = Query::new(tokenize(text, p), false);
    block_on(reader.contains_token_sequence(&q))
        .unwrap()
        .iter()
        .collect()
}

#[test]
fn phrases_match_within_one_array_element_and_never_across_the_gap() {
    let p = FtsParams::default();
    let docs = vec![
        tokenize_array(&["red fox", "jumps high"], &p), // "fox jumps" spans the element gap
        tokenize_array(&["a", "fox jumps", "x"], &p),
        tokenize_array(&["fox", "fox jumps"], &p),
        tokenize_array(&["fox jumps", "fox jumps"], &p),
        tokenize("red fox jumps high", &p),
    ];
    let reader = open(build(&docs, true, p.tokenizer));
    assert_eq!(phrase(&reader, "fox jumps", &p), vec![1, 2, 3, 4]);
    assert_eq!(phrase(&reader, "red fox", &p), vec![0, 4]);
    assert_eq!(phrase(&reader, "jumps high", &p), vec![0, 4]);
    assert_eq!(phrase(&reader, "fox jumps high", &p), vec![4]);
    for q in ["fox jumps", "red fox", "jumps high", "fox jumps high"] {
        let query = Query::new(tokenize(q, &p), false);
        let brute: Vec<u32> = docs
            .iter()
            .enumerate()
            .filter(|(_, d)| matches_token_sequence(d, &query))
            .map(|(i, _)| i as u32)
            .collect();
        assert_eq!(phrase(&reader, q, &p), brute, "{q}");
    }
}

#[test]
fn repeated_term_and_three_term_phrases_match_brute_force() {
    let p = FtsParams::default();
    let texts = [
        "the the",
        "the cat the",
        "the the the",
        "a the the b",
        "the b the the",
        "of the people of the world",
        "of the of the",
        "of of the",
        "people of the",
    ];
    let docs: Vec<_> = texts.iter().map(|t| tokenize(t, &p)).collect();
    let reader = open(build(&docs, true, p.tokenizer));
    for q in [
        "the the",
        "the the the",
        "the cat the",
        "of the",
        "of the of the",
        "of the people",
        "people of the",
        "the of the",
        "of the world",
        "world of the",
    ] {
        let query = Query::new(tokenize(q, &p), false);
        let brute: Vec<u32> = docs
            .iter()
            .enumerate()
            .filter(|(_, d)| matches_token_sequence(d, &query))
            .map(|(i, _)| i as u32)
            .collect();
        assert_eq!(phrase(&reader, q, &p), brute, "{q}");
    }
    assert_eq!(phrase(&reader, "the the", &p), vec![0, 2, 3, 4]);
    assert_eq!(phrase(&reader, "the the the", &p), vec![2]);
}

#[test]
fn phrases_over_many_blocks_with_sparse_candidates_match_brute_force() {
    // Terms of several hundred rows span many 128-row blocks: candidates skip whole blocks, start mid-block, and end
    // before the last block.
    let p = FtsParams::default();
    let docs: Vec<_> = (0..2000u32)
        .map(|row| {
            let mut words = vec!["of".to_owned(), "the".to_owned()];
            if row % 97 == 5 {
                words = vec!["the".into(), "of".into()];
            }
            if row % 7 == 3 {
                words.push("moon".into());
            }
            if row % 211 == 100 {
                words.extend(["of".into(), "the".into(), "moon".into()]);
            }
            if row % 3 == 0 {
                words.insert(1, "and".into());
            }
            if row % 5 == 0 {
                words = vec![
                    tokenize_array(&["of", "the moon"], &p).len().to_string(),
                    "of".into(),
                    "the".into(),
                ];
            }
            tokenize(&words.join(" "), &p)
        })
        .collect();
    let reader = open(build(&docs, true, p.tokenizer));
    for q in [
        "of the",
        "the of",
        "of the moon",
        "the moon",
        "and the",
        "of and the",
        "moon of the moon",
    ] {
        let query = Query::new(tokenize(q, &p), false);
        let brute: Vec<u32> = docs
            .iter()
            .enumerate()
            .filter(|(_, d)| matches_token_sequence(d, &query))
            .map(|(i, _)| i as u32)
            .collect();
        assert_eq!(phrase(&reader, q, &p), brute, "{q}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn array_phrases_equal_brute_force(
        raw in prop::collection::vec(prop::collection::vec(prop::collection::vec(0u8..4, 0..6), 1..4), 0..400),
        query in prop::collection::vec(0u8..4, 1..5),
    ) {
        let p = FtsParams::default();
        let docs: Vec<_> = raw.iter().map(|elements| {
            let elements: Vec<String> = elements.iter().map(|e| e.iter().map(|t| format!("t{t}")).collect::<Vec<_>>().join(" ")).collect();
            tokenize_array(&elements.iter().map(String::as_str).collect::<Vec<_>>(), &p)
        }).collect();
        let query = Query::new(tokenize(&query.iter().map(|t| format!("t{t}")).collect::<Vec<_>>().join(" "), &p), false);
        let reader = open(build(&docs, true, p.tokenizer));
        let brute: RoaringBitmap = docs.iter().enumerate().filter(|(_, d)| matches_token_sequence(d, &query)).map(|(i, _)| i as u32).collect();
        prop_assert_eq!(block_on(reader.contains_token_sequence(&query)).unwrap(), brute);
    }
}

/// Round BW40: a multi-token filter runs the rarest token first and reads only the posting blocks that can still match,
/// whatever the query order, a last-token prefix, or a repeated token.
fn bw40_docs(rows: u32) -> Vec<Vec<Token>> {
    let p = FtsParams::default();
    (0..rows)
        .map(|row| {
            let mut words = vec![format!("w{}", row % 13)];
            if row % 2 == 0 {
                words.push("dense".into());
            }
            if row % 7 == 3 {
                words.push("middle".into());
            }
            if row % 997 == 500 {
                words.push("rare".into());
            }
            if row % 1500 == 1 {
                words.push("moonlight".into());
            }
            if row % 5 == 0 {
                words.push("moon".into());
            }
            tokenize(&words.join(" "), &p)
        })
        .collect()
}

#[test]
fn multi_token_filters_prune_blocks_and_match_brute_force_in_any_order() {
    let p = FtsParams::default();
    let docs = bw40_docs(6000);
    let reader = open(build(&docs, true, p.tokenizer));
    let queries = [
        "dense rare",
        "rare dense",
        "dense middle rare",
        "middle dense rare w3",
        "dense dense rare",
        "dense middle",
        "dense absent",
        "dense moon",
        "dense mo",
        "rare mo",
        "w3 w4",
    ];
    for text in queries {
        for prefix in [false, true] {
            let q = Query::new(tokenize(text, &p), prefix);
            let brute: RoaringBitmap = (0..docs.len() as u32)
                .filter(|&i| matches_all_tokens(&docs[i as usize], &q, p.tokenizer))
                .collect();
            assert_eq!(
                block_on(reader.contains_all_tokens(&q)).unwrap(),
                brute,
                "{text} prefix={prefix}"
            );
            if !prefix {
                assert_eq!(phrase(&reader, text, &p), brute_phrase(&docs, &q), "{text}");
            }
        }
    }
}

fn brute_phrase(docs: &[Vec<Token>], q: &Query) -> Vec<u32> {
    docs.iter()
        .enumerate()
        .filter(|(_, d)| matches_token_sequence(d, q))
        .map(|(i, _)| i as u32)
        .collect()
}

#[test]
fn a_rare_token_keeps_a_multi_token_filter_from_reading_the_dense_tokens_blocks() {
    let p = FtsParams::default();
    let docs = bw40_docs(6000);
    let bytes = build(&docs, true, p.tokenizer);
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    let cold = |text: &str| {
        let reads = Arc::new(Mutex::new(Vec::new()));
        let reader = SegmentReader::open_with_header(
            Arc::new(Recording {
                bytes: bytes.clone().into(),
                reads: reads.clone(),
            }),
            &header,
        )
        .unwrap();
        let rows =
            block_on(reader.contains_all_tokens(&Query::new(tokenize(text, &p), false))).unwrap();
        let bytes_read: u64 = reads.lock().unwrap().iter().map(|r| r.end - r.start).sum();
        (rows, bytes_read)
    };
    let (_, dense) = cold("dense");
    let (rows, with_rare) = cold("dense rare");
    let (rows_reversed, reversed) = cold("rare dense");
    assert!(!rows.is_empty());
    assert_eq!(rows, rows_reversed);
    assert_eq!(with_rare, reversed, "query order must not change the reads");
    let (_, rare) = cold("rare");
    // The dense token's blocks are mostly skipped: far fewer bytes than reading them all.
    assert!(
        with_rare < dense / 2 + rare,
        "dense {dense} rare {rare} both {with_rare}"
    );
}

/// Rows are `common` (often), `rare` (a few), and `other`, with varying padding so lengths differ.
fn prefilter_docs(rows: usize, stride: usize, pad: usize) -> Vec<Vec<Token>> {
    (0..rows)
        .map(|row| {
            let mut words = vec!["common"; 1 + row % 3];
            // The rare term stays in the first quarter, so later windows can be pruned by bound.
            if row.is_multiple_of(stride) && row < rows / 4 {
                words.extend(["rare", "rare"]);
            }
            if row % 29 <= 1 {
                words.push("other");
            }
            words.extend(std::iter::repeat_n("filler", row % pad));
            words
                .into_iter()
                .enumerate()
                .map(|(i, word)| Token::new(word, i as u32))
                .collect()
        })
        .collect()
}

fn bits(hits: &[SearchHit]) -> Vec<(u32, u32)> {
    hits.iter().map(|h| (h.row, h.score.to_bits())).collect()
}

#[test]
fn an_unfiltered_threshold_search_prunes_with_compact_maxima_and_stays_exact() {
    let params = FtsParams::default();
    let docs = prefilter_docs(40 * bf_text::WINDOW + 17, 61, 21);
    let reader = open(build(&docs, false, params.tokenizer));
    let stats = CorpusStats::from_documents(&docs);
    let query = Query::new(tokenize("common rare other", &params), false);
    let mut pruned = 0;
    for k in [10, 50] {
        let reference = expected(&docs, &query, &stats, &params, k, None);
        let threshold = SearchThreshold::new(k);
        threshold.raise(reference.last().unwrap().score);
        let (hits, metrics) = block_on(reader.search_prefetched_shared_with_metrics(
            &query, &stats, &params, None, &threshold, None,
        ))
        .unwrap();
        pruned += metrics.windows_prefiltered;
        assert_eq!(bits(&hits), bits(&reference), "k={k}");
    }
    assert!(
        reader.compact_entries() > 0,
        "the compact maxima were admitted"
    );
    assert!(pruned > 0, "the compact maxima pruned windows");
}

#[test]
fn segments_with_different_average_lengths_keep_their_own_compact_maxima() {
    let params = FtsParams::default();
    let short = prefilter_docs(36 * bf_text::WINDOW + 5, 47, 3);
    let long = prefilter_docs(36 * bf_text::WINDOW + 99, 53, 40);
    let readers = [
        open(build(&short, false, params.tokenizer)),
        open(build(&long, false, params.tokenizer)),
    ];
    let query = Query::new(tokenize("common rare other", &params), false);
    let all: Vec<_> = short.iter().chain(&long).cloned().collect();
    // The namespace statistics, then the first segment's alone (a different average), then
    // the namespace's again: each normalization table keeps its own maxima.
    let namespace = CorpusStats::from_documents(&all);
    let first_only = CorpusStats::from_documents(&short);
    for stats in [&namespace, &first_only, &namespace] {
        for k in [10, 50] {
            let reference = expected(&all, &query, stats, &params, k, None);
            let threshold = SearchThreshold::new(k);
            threshold.raise(reference.last().unwrap().score);
            let mut merged = Vec::new();
            for (i, reader) in readers.iter().enumerate() {
                let offset = if i == 0 { 0 } else { short.len() as u32 };
                let hits = block_on(
                    reader.search_prefetched_shared(&query, stats, &params, None, &threshold),
                )
                .unwrap();
                merged.extend(hits.into_iter().map(|h| SearchHit {
                    row: h.row + offset,
                    score: h.score,
                }));
            }
            merged.sort_unstable_by(|a, b| b.cmp(a));
            merged.truncate(k);
            assert_eq!(bits(&merged), bits(&reference), "k={k}");
        }
    }
    for reader in &readers {
        assert!(reader.compact_entries() > 0);
    }
}

#[test]
fn a_dense_essential_term_is_exact_while_another_term_is_skipped_in_a_partial_last_window() {
    let params = FtsParams::default();
    // 40 full windows and 77 rows: neither 77 nor the row count is a multiple of 64 in the tail.
    let rows = 40 * bf_text::WINDOW + 77;
    let docs: Vec<Vec<Token>> = (0..rows)
        .map(|row| {
            let mut words = Vec::new();
            if row % 2 == 0 || row >= rows - 13 {
                // The last rows score highest, so the best hits sit in the partial window.
                let count = if row >= rows - 13 { 12 } else { 1 + row % 3 };
                words.extend(std::iter::repeat_n("common", count));
            }
            // Nearly every row has this term, so its IDF and bound are tiny and it is skipped.
            if row % 100 != 7 {
                words.push("filler");
            }
            words.push("tail");
            words
                .into_iter()
                .enumerate()
                .map(|(i, word)| Token::new(word, i as u32))
                .collect()
        })
        .collect();
    let reader = open(build(&docs, false, params.tokenizer));
    let stats = CorpusStats::from_documents(&docs);
    let query = Query::new(tokenize("common filler", &params), false);
    for _ in 0..3 {
        block_on(reader.search_prefetched(&query, &stats, &params, 10, None)).unwrap();
    }
    assert!(reader.dense_arrays().0 >= 1, "the essential term is dense");
    for k in [1, 10, 50] {
        let reference = expected(&docs, &query, &stats, &params, k, None);
        let threshold = SearchThreshold::new(k);
        threshold.raise(reference.last().unwrap().score);
        let hits =
            block_on(reader.search_prefetched_shared(&query, &stats, &params, None, &threshold))
                .unwrap();
        assert_eq!(bits(&hits), bits(&reference), "k={k}");
        assert!(hits.iter().any(|h| h.row as usize >= rows - 13), "k={k}");
    }
}
