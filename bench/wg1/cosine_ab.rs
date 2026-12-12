//! Round WG1: the cosine f16 walk must not slow down. Builds one graph from NQ rows (the raw f16 `.npy` the fixture holds) and
//! walks it at a fixed `ef`, single-threaded, printing ns per query and a checksum of every candidate list, so two builds of the
//! crate can be compared on identical work: equal checksums mean equal answers, and the times are pure code cost.
//! Copy to `crates/bf-vector/examples/` of each tree. Usage: cosine_ab CORPUS.npy(f16) QUERIES.npy(f32) ROWS EF ROUNDS
use bf_vector::warm_graph::HotGraphBuilder;
use std::{hint::black_box, time::Instant};

fn npy(path: &str) -> (Vec<u8>, usize) {
    let bytes = std::fs::read(path).unwrap();
    let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    (bytes, 10 + hlen)
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (corpus, at) = npy(&a[1]);
    let (queries, qat) = npy(&a[2]);
    let rows: usize = a[3].parse().unwrap();
    let ef: usize = a[4].parse().unwrap();
    let rounds: usize = a[5].parse().unwrap();
    let dims = 1024;
    let packed = &corpus[at..at + rows * dims * 2];
    let ids: Vec<u32> = (0..rows as u32).collect();
    let started = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap();
    let graph = pool.install(|| {
        let mut b = HotGraphBuilder::new(dims, rows).unwrap();
        for (i, part) in ids.chunks(4096).enumerate() {
            let from = i * 4096 * dims * 2;
            b.append(part, &packed[from..from + part.len() * dims * 2], &|| false).unwrap();
        }
        b.finish(&|| false).unwrap()
    });
    eprintln!("built in {:.0}s, {} MB", started.elapsed().as_secs_f64(), graph.resident_bytes() >> 20);
    let qs: Vec<Vec<f32>> = queries[qat..]
        .chunks_exact(dims * 4)
        .take(2000)
        .map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        .collect();
    let mut scratch = graph.scratch();
    for round in 0..rounds {
        let t = Instant::now();
        let mut sum = 0u64;
        for q in &qs {
            let (hits, evals) = graph.candidates(black_box(q), ef, 15, None, &mut scratch).unwrap();
            for h in &hits {
                sum = sum.wrapping_mul(1_000_003).wrapping_add(u64::from(*h));
            }
            sum = sum.wrapping_add(evals as u64);
        }
        println!("round {round}: {:.0} ns/query, checksum {sum:016x}", t.elapsed().as_nanos() as f64 / qs.len() as f64);
    }
}
