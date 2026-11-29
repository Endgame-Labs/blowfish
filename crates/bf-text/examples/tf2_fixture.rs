//! Writes the format-8 test fixture (`tests/fixtures/v8_segment.bft`) with the text writer of the
//! build it runs under. The fixture in the repo was written by v0.1.92 (format 8); `v8_documents`
//! in `tests/segments.rs` must stay identical to `documents` here. Its rows carry punctuated terms
//! (hyphens, dots, underscores, and accents), so the subword paths have something to find.
use bf_text::{FtsParams, SegmentBuilder, tokenize};

fn documents() -> Vec<String> {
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

fn main() {
    let path = std::env::args().nth(1).expect("output path");
    let p = FtsParams::default();
    let mut b = SegmentBuilder::new(true);
    for (row, text) in documents().iter().enumerate() {
        if row % 500 == 499 {
            b.add_missing_document().unwrap();
        } else {
            b.add_document(&tokenize(text, &p)).unwrap();
        }
    }
    std::fs::write(path, b.finish().unwrap()).unwrap();
}
