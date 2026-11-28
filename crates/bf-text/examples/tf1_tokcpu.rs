//! Round TF1: CPU to retokenize a passage (cost of rescoring a rare-term hit from stored text).
//! Usage: tf1_tokcpu CORPUS.jsonl  (lines with a "text" field)
fn main() {
    let path = std::env::args().nth(1).expect("corpus");
    let p = bf_text::FtsParams::default();
    let texts: Vec<String> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .take(20000)
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .map(|v| v["text"].as_str().unwrap_or("").to_string())
        .collect();
    let t = std::time::Instant::now();
    let mut n = 0;
    for s in &texts {
        n += bf_text::tokenize(s, &p).len();
    }
    let e = t.elapsed();
    println!(
        "{} docs, {} tokens, {:.1} us per doc",
        texts.len(),
        n,
        e.as_secs_f64() * 1e6 / texts.len() as f64
    );
}
