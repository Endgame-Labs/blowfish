//! Text analysis, namespace-wide BM25 scoring, and immutable range-readable text segments.
//!
//! Row IDs are segment-local `u32` ordinals. The engine owns document IDs, live-row
//! masks, schema validation, and aggregation of corpus statistics across segments and the WAL.
#![warn(missing_docs)]

mod analysis;
mod boost_bounds;
mod scoring;
mod scratch;

pub use analysis::{
    FtsParams, Language, Token, Tokenizer, matches_all_tokens, matches_any_token,
    matches_token_sequence, tokenize, tokenize_array, tokenize_spans,
};
pub use boost_bounds::BoostLayout;
#[cfg(feature = "force-collisions")]
pub use scoring::collisions;
pub use scoring::{
    CorpusStats, DocumentTerms, PrefixMode, PreparedQuery, Query, TermMode, score_document,
    term_hash,
};
mod segment;
pub use segment::{
    BoostWindowGate, FieldCounts, MemoryRangeRead, RangeRead, SearchHit, SearchMetrics,
    SearchThreshold, SegmentBuilder, SegmentReader, TextHeader, WINDOW, WindowGate,
    strata_searches, subword_index_stats, text_header, upgrade_segment,
};

mod fuzzy;
pub use fuzzy::{EditDistance, FuzzyParams, PreparedFuzzy, substring_distance, substring_matches};

mod highlight;
pub use highlight::{FragmentBy, fragment_ranges, offset};
