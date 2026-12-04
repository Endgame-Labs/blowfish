//! A reader that shares a threshold keeps every row that merely ties the floor, because a tied row
//! in another segment may win on ID. Its window bounds carry a rounding margin above 1, so a row
//! that reaches exactly the floor has a bound above the floor. These tests put the floor at
//! the exact score of every row of a second segment, so a bound (or margin) that is too tight
//! prunes rows that must be returned.
use bf_text::{
    CorpusStats, FtsParams, MemoryRangeRead, Query, SearchHit, SearchThreshold, SegmentBuilder,
    SegmentReader, Token, tokenize,
};
use futures::executor::block_on;
use std::sync::Arc;

fn open(docs: &[Vec<Token>], params: &FtsParams) -> SegmentReader {
    let mut builder = SegmentBuilder::with_tokenizer(false, params.tokenizer);
    for doc in docs {
        builder.add_document(doc).unwrap();
    }
    block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(
        builder.finish().unwrap(),
    ))))
    .unwrap()
}

/// Every even row of two segments is the same document, so each scores the same `S`. The first
/// search (the segment with the higher IDs, in a real namespace) fills the shared threshold with
/// `k` rows at `S`; the second must still return its own `k` best rows, all tied at `S`.
fn assert_ties_survive(text: &str, query_text: &str, rows: usize, k: usize) {
    let params = FtsParams::default();
    // Every other row matches (so the terms' IDF is not near zero); the rest are filler.
    let docs: Vec<_> = (0..rows)
        .map(|row| tokenize(if row % 2 == 0 { text } else { "filler pad" }, &params))
        .collect();
    let stats = CorpusStats::from_documents(&[docs.clone(), docs.clone()].concat());
    let (first, second) = (open(&docs, &params), open(&docs, &params));
    let query = Query::new(tokenize(query_text, &params), false);
    let threshold = SearchThreshold::new(k);
    let found = block_on(first.search_prefetched_shared(&query, &stats, &params, None, &threshold))
        .unwrap();
    assert_eq!(found.len(), k);
    let score = found[0].score;
    assert!(score > 0.0 && found.iter().all(|h| h.score == score));
    assert_eq!(threshold.floor(), score, "the floor sits at the tied score");
    let tied = block_on(second.search_prefetched_shared(&query, &stats, &params, None, &threshold))
        .unwrap();
    // The reader returns its best `k` rows (ties go to the lower row): all of them tie the floor.
    let expected: Vec<SearchHit> = (0..k as u32)
        .map(|row| SearchHit {
            row: row * 2,
            score,
        })
        .collect();
    let mut tied = tied;
    tied.sort_unstable_by_key(|h| h.row);
    let mut expected = expected;
    expected.sort_unstable_by_key(|h| h.row);
    assert_eq!(tied, expected, "{text:?} / {query_text:?}");
}

#[test]
fn one_term_windows_that_tie_the_floor_are_searched() {
    // More than one 128-row window, so the second segment has windows to prune.
    assert_ties_survive("alpha beta gamma", "alpha", 20_000, 3);
}

#[test]
fn many_term_windows_that_tie_the_floor_are_searched() {
    // Terms whose f32 scores add with rounding: the bound is a sum of per-term bounds.
    assert_ties_survive(
        "alpha beta gamma delta epsilon",
        "alpha beta gamma delta epsilon",
        20_000,
        3,
    );
    assert_ties_survive(
        "alpha alpha beta gamma delta",
        "alpha beta gamma delta zeta",
        20_000,
        5,
    );
}
