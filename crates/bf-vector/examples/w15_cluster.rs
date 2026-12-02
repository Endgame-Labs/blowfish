//! Round W15: time `IndexBuilder::build_packed` clustering on rows read from an f16 file.
//! Usage: w15_cluster FILE ROWS DIMS [REPEATS]
use bf_vector::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rows: usize = a[2].parse().unwrap();
    let dims: usize = a[3].parse().unwrap();
    let reps: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(1);
    let bytes = std::fs::read(&a[1]).unwrap();
    let data = bytes[..rows * dims * 2].to_vec();
    for _ in 0..reps {
        let b = IndexBuilder::new(dims, Metric::CosineDistance)
            .unwrap()
            .vector_type(VectorType::F16);
        let t = std::time::Instant::now();
        let blob = b
            .build_packed((0..rows as u32).collect(), data.clone())
            .unwrap();
        eprintln!(
            "W15 build_total_ms={:.1} blob={}",
            t.elapsed().as_secs_f64() * 1e3,
            blob.len()
        );
    }
}
