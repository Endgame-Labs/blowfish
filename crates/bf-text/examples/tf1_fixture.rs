//! Writes the format-7 test fixture (`tests/fixtures/v7_segment.bft`) with the text writer of the
//! build it runs under. The fixture in the repo was written by v0.1.86 (format 7); `v7_documents`
//! in `tests/segments.rs` must stay identical to `documents` here.
use bf_text::{FtsParams, SegmentBuilder, tokenize};

fn documents() -> Vec<String> {
    (0..6000)
        .map(|row| {
            format!(
                "common w{} w{} rare{} the quick brown fox {} {}",
                row % 7,
                row % 101,
                row % 977,
                if row % 3 == 0 { "jumps over" } else { "sleeps" },
                if row % 1000 == 0 {
                    "singleton"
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
