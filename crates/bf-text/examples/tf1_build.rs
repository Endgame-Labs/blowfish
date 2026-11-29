//! Round TF1: build the same documents as a format-7 (v0.1.86) and a format-8 text segment and compare
//! bytes and build time. Needs `--features legacy-fixtures`.
//!
//! Usage: tf1_build CORPUS.jsonl FIRST_ROW ROWS [OUT_DIR]   (lines with a "text" field; OUT_DIR keeps both files)
use bf_text::{FtsParams, SegmentBuilder, tokenize};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (first, rows): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let p = FtsParams::default();
    let texts: Vec<String> =
        std::io::BufRead::lines(std::io::BufReader::new(std::fs::File::open(&a[1]).unwrap()))
            .skip(first)
            .take(rows)
            .map(|l| {
                serde_json::from_str::<serde_json::Value>(&l.unwrap()).unwrap()["text"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
    let docs: Vec<_> = texts.iter().map(|t| tokenize(t, &p)).collect();
    let build = || {
        let mut b = SegmentBuilder::new(true);
        for d in &docs {
            b.add_document(d).unwrap();
        }
        b
    };
    // Time only the finish step (the transcode into bundles); adding documents is the same work for both.
    let b = build();
    let t = Instant::now();
    let v7 = b.finish_compact_fixture().unwrap();
    let t7 = t.elapsed();
    let b = build();
    let t = Instant::now();
    let v8 = b.finish().unwrap();
    let t8 = t.elapsed();
    println!(
        "rows {rows}: format 7 (padding-free) {} bytes, finish {:.2?}; format 8 {} bytes, finish {:.2?}, {:.1}% smaller",
        v7.len(),
        t7,
        v8.len(),
        t8,
        100.0 * (v7.len() - v8.len()) as f64 / v7.len() as f64
    );
    if let Some(dir) = a.get(4) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(format!("{dir}/v7.bft"), v7).unwrap();
        std::fs::write(format!("{dir}/v8.bft"), v8).unwrap();
    }
}
