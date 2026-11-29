//! Round TF2: the size of the persisted subword index for each segment given.
//!
//! Prints `segment bytes, compound terms, pairs, encoded index bytes, chunks, share of segment` per file, and a total.
//! Usage: tf2_subwords SEGMENT.bft... (stored objects with their leading header, or bare segment bytes)
fn main() {
    let (mut size, mut index, mut pairs, mut terms) = (0usize, 0usize, 0usize, 0usize);
    for path in std::env::args().skip(1) {
        let mut bytes = std::fs::read(&path).unwrap();
        let stats = match bf_text::subword_index_stats(&bytes) {
            Ok(s) => s,
            Err(_) => {
                bytes.drain(..24);
                bf_text::subword_index_stats(&bytes).unwrap()
            }
        };
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.2}%",
            path.rsplit('/').next().unwrap(),
            bytes.len(),
            stats.0,
            stats.1,
            stats.2,
            stats.3,
            100.0 * stats.2 as f64 / bytes.len() as f64
        );
        size += bytes.len();
        index += stats.2;
        pairs += stats.1;
        terms += stats.0;
    }
    println!(
        "total\t{size}\t{terms}\t{pairs}\t{index}\t\t{:.2}%",
        100.0 * index as f64 / size as f64
    );
}
