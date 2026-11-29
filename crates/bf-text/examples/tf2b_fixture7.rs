//! Writes the format-7 fixture with punctuated terms (`tests/fixtures/v7_punct_segment.bft`) through this
//! repo's format-7 writer (`format_seven`, the layout v0.1.86 wrote). Needs `--features legacy-fixtures`.
//! Its rows are the first 2000 of `v8_documents` in `tests/segments.rs` (see `examples/tf2_fixture.rs`).
use bf_text::{FtsParams, SegmentBuilder, tokenize};

fn main() {
    let path = std::env::args().nth(1).expect("output path");
    let p = FtsParams::default();
    let mut b = SegmentBuilder::new(true);
    for row in 0..2000usize {
        let text = format!(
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
        );
        if row % 500 == 499 {
            b.add_missing_document().unwrap();
        } else {
            b.add_document(&tokenize(&text, &p)).unwrap();
        }
    }
    std::fs::write(path, b.finish_compact_fixture().unwrap()).unwrap();
}
