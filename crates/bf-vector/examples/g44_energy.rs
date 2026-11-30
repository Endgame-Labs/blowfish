//! Round G44 step 1: how much of the vectors' energy sits in the top 128, 256, and 512
//! dimensions, unrotated (sorted by energy) and rotated as the production graph serves them.
//! Usage: g44_energy DATA_DIR   Env: ROWS, STRIDE (1)
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::{energy, energy_rotated};
use std::path::Path;

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn report(name: &str, mut e: Vec<f64>) {
    e.sort_by(|a, b| b.total_cmp(a));
    let total: f64 = e.iter().sum();
    let share = |k: usize| 100. * e[..k].iter().sum::<f64>() / total;
    println!(
        "| {name} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.4} | {:.4} |",
        share(64),
        share(128),
        share(256),
        share(512),
        share(768),
        e[0] / total * e.len() as f64,
        e[e.len() - 1] / total * e.len() as f64
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: g44_energy DATA_DIR")?;
    let matrix = data::Matrix::load(
        &Path::new(&dir).join("corpus.f16"),
        "<f2",
        2,
        env("ROWS", usize::MAX),
    )?;
    let stride: usize = env("STRIDE", 1);
    println!(
        "rows {} (every {stride}th), dims {}",
        matrix.rows, matrix.cols
    );
    println!(
        "| order | top 64 | top 128 | top 256 | top 512 | top 768 | max / mean | min / mean |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    report(
        "unrotated, sorted by energy",
        energy(matrix.cols, &matrix.bytes, matrix.rows, stride),
    );
    report(
        "rotated (as served)",
        energy_rotated(matrix.cols, &matrix.bytes, matrix.rows, stride * 8),
    );
    Ok(())
}
