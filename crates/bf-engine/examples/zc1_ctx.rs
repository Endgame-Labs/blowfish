// ZC1: how much of a 256-row block's zstd cost is context churn? Compares one-shot
// `zstd::bulk::{compress, decompress}` with a reused `Compressor`/`Decompressor`.
#[allow(dead_code)]
#[path = "support/counter.rs"]
mod counter;

use std::time::Instant;

fn blocks(n: usize, rows: usize, words_per_row: usize) -> Vec<Vec<u8>> {
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    // Zipf-ish vocabulary of 20,000 pseudo-words.
    let vocab: Vec<String> = (0..20_000)
        .map(|i| {
            let len = 3 + (i % 7);
            (0..len)
                .map(|_| (b'a' + (next() % 26) as u8) as char)
                .collect()
        })
        .collect();
    (0..n)
        .map(|_| {
            let col: Vec<Option<String>> = (0..rows)
                .map(|_| {
                    let text: Vec<&str> = (0..words_per_row)
                        .map(|_| {
                            let r = (next() % 1_000_000) as f64 / 1e6;
                            &vocab[((r * r * r) * vocab.len() as f64) as usize][..]
                        })
                        .collect();
                    Some(text.join(" "))
                })
                .collect();
            serde_json::to_vec(&col).unwrap()
        })
        .collect()
}

fn measure<F: FnMut()>(label: &str, mut f: F) -> (u64, f64) {
    f(); // warm
    let c = counter::Counter::open(1).ok(); // PERF_COUNT_HW_INSTRUCTIONS
    if let Some(c) = &c {
        c.start();
    }
    let t = Instant::now();
    f();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let ins = c.map(|c| c.stop().0).unwrap_or(0);
    println!("{label:<28} {ms:>9.2} ms {:>14} instr", ins);
    (ins, ms)
}

fn main() {
    let rows: usize = std::env::args().nth(1).map_or(256, |v| v.parse().unwrap());
    let words: usize = std::env::args().nth(2).map_or(100, |v| v.parse().unwrap());
    let n = 40_000 / rows.max(1) * 10 / 10; // about 40,000 rows per pass
    let data = blocks(n, rows, words);
    let bytes: usize = data.iter().map(Vec::len).sum();
    println!("{n} blocks x {rows} rows, {bytes} bytes raw");
    let mut packed: Vec<Vec<u8>> = Vec::new();
    let (a, ta) = measure("compress one-shot", || {
        packed = data
            .iter()
            .map(|d| zstd::bulk::compress(d, 3).unwrap())
            .collect();
    });
    let mut cctx = zstd::bulk::Compressor::new(3).unwrap();
    let mut repacked: Vec<Vec<u8>> = Vec::new();
    let (b, tb) = measure("compress reused ctx", || {
        repacked = data.iter().map(|d| cctx.compress(d).unwrap()).collect();
    });
    assert_eq!(packed, repacked, "bytes must be identical");
    println!(
        "  compress: {:.2}% fewer instr, {:.2}% less time",
        100.0 * (1.0 - b as f64 / a.max(1) as f64),
        100.0 * (1.0 - tb / ta)
    );
    let (a, ta) = measure("decompress one-shot", || {
        for (p, d) in packed.iter().zip(&data) {
            assert_eq!(zstd::bulk::decompress(p, d.len()).unwrap().len(), d.len());
        }
    });
    let mut dctx = zstd::bulk::Decompressor::new().unwrap();
    let (b, tb) = measure("decompress reused ctx", || {
        for (p, d) in packed.iter().zip(&data) {
            assert_eq!(dctx.decompress(p, d.len()).unwrap().len(), d.len());
        }
    });
    println!(
        "  decompress: {:.2}% fewer instr, {:.2}% less time",
        100.0 * (1.0 - b as f64 / a.max(1) as f64),
        100.0 * (1.0 - tb / ta)
    );
}
