//! Round EX1 offline sweep: expansion cap (`ef_expand`) against kept beam (`ef_keep`), on a graph
//! built in process from a corpus file. Reports recall@10 against exact truth and the single-thread
//! CPU of the walk and of the exact f16 rerank per query. This example changes no production API.
//! Usage: ex1_sweep DATA CORPUS_NPY TRUTH_NPY K [build_workers=8]
//! `DATA/queries.npy` is f32, `TRUTH_NPY` is i4 with at least 10 columns, `CORPUS_NPY` is f16.
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::warm_graph::HotGraphBuilder;
use numkong::Dot;
use rayon::prelude::*;
use std::{fs::File, io::Read, os::unix::fs::FileExt, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 5 {
        return Err("usage: ex1_sweep DATA CORPUS_NPY TRUTH_NPY K [build_workers=8]".into());
    }
    let workers = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(8);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let data = Path::new(&args[1]);
    let k: usize = args[4].parse()?;
    let shortlist = if k <= 30 { 30 } else { 75 };
    let corpus = File::open(&args[2])?;
    let mut prefix = [0; 12];
    (&corpus).read_exact(&mut prefix)?;
    let (offset, header) = match prefix[6] {
        1 => (10 + u16::from_le_bytes(prefix[8..10].try_into()?) as u64, 0),
        2 | 3 => (12 + u32::from_le_bytes(prefix[8..12].try_into()?) as u64, 0),
        _ => return Err("unsupported NPY".into()),
    };
    let _ = header;
    let mut head = vec![0; offset as usize];
    corpus.read_exact_at(&mut head, 0)?;
    let head = String::from_utf8_lossy(&head).to_string();
    let shape = head
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or("shape")?
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let (count, dims) = (shape[0], shape[1]);
    let mut values = vec![half::f16::ZERO; count * dims];
    // SAFETY: f16 admits every bit pattern and the byte length spans the allocation exactly.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), values.len() * 2)
    };
    corpus.read_exact_at(bytes, offset)?;
    let bytes: &[u8] = bytes;
    let start = Instant::now();
    let mut builder = HotGraphBuilder::new(dims, count)?;
    for (part, chunk) in bytes.chunks(8192 * dims * 2).enumerate() {
        let n = chunk.len() / (dims * 2);
        let ids = (0..n).map(|i| (part * 8192 + i) as u32).collect::<Vec<_>>();
        builder.append(&ids, chunk, &|| false)?;
    }
    let graph = pool.install(|| builder.finish(&|| false))?;
    println!(
        "built rows={} dims={dims} workers={workers} seconds={:.1} resident_bytes={}",
        graph.len(),
        start.elapsed().as_secs_f64(),
        graph.resident_bytes()
    );
    let inv_norms: Vec<f32> = values
        .par_chunks_exact(dims)
        .map(|v| {
            // SAFETY: both are transparent IEEE binary16 wrappers.
            let v =
                unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<numkong::f16>(), v.len()) };
            1. / numkong::f16::dot(v, v).unwrap().sqrt()
        })
        .collect();
    let exact = data::Vectors {
        dims,
        values,
        inv_norms,
    };
    let queries = data::Matrix::load(&data.join("queries.npy"), "<f4", 4, usize::MAX)?.floats();
    let truth = data::Matrix::load(Path::new(&args[3]), "<i4", 4, usize::MAX)?.truth_k(k);
    let n = queries.len() as f64;
    let keeps = [30usize, 48, 64, 80, 96, 128, 160, 200, 256, 330, 408, 512];
    let expands = [
        16usize, 24, 32, 40, 48, 64, 80, 96, 128, 160, 200, 256, 330, 408, 512,
    ];
    let mut scratch = graph.scratch();
    println!("expand keep recall evals walk_us rerank_us total_us");
    for &keep in &keeps {
        for ex in expands.iter().copied().filter(|e| *e < keep).chain([keep]) {
            if keep < shortlist {
                continue;
            }
            scratch.set_expand(ex);
            let (mut best_walk, mut best_rr) = (f64::MAX, f64::MAX);
            let (mut found, mut evals) = (0usize, 0usize);
            for pass in 0..2 {
                let (mut walk, mut rr) = (0f64, 0f64);
                let (mut f, mut e) = (0, 0);
                for (i, qv) in queries.iter().enumerate() {
                    let t = Instant::now();
                    let (ids, work) = graph
                        .candidates(qv, keep, shortlist, None, &mut scratch)
                        .unwrap();
                    walk += t.elapsed().as_secs_f64();
                    let t = Instant::now();
                    let q = data::normalized(qv);
                    let mut hits = ids
                        .into_iter()
                        .map(|id| (id, exact.rerank(&q, id)))
                        .collect::<Vec<_>>();
                    hits.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                    hits.truncate(k);
                    rr += t.elapsed().as_secs_f64();
                    if pass == 0 {
                        f += hits.iter().filter(|h| truth[i].contains(&h.0)).count();
                        e += work;
                    }
                }
                best_walk = best_walk.min(walk);
                best_rr = best_rr.min(rr);
                if pass == 0 {
                    (found, evals) = (f, e);
                }
            }
            println!(
                "{ex} {keep} {:.5} {:.1} {:.1} {:.1} {:.1}",
                found as f64 / (n * k as f64),
                evals as f64 / n,
                best_walk / n * 1e6,
                best_rr / n * 1e6,
                (best_walk + best_rr) / n * 1e6
            );
        }
    }
    Ok(())
}
