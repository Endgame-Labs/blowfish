//! Round G39 kill test: does ranking the tier's IVF leaves against the query and scanning only the
//! allowed rows inside the top P leaves answer a filtered query as well as the full filtered scan?
//!
//! Usage: g39_leaf IVF_DIR NQ_DATA SCRATCH ceiling|truth [queries=500]
//! IVF_DIR is `export_ivf.py`'s output (slabs and `rowmap.u32`); NQ_DATA holds `corpus.f16` and
//! `queries.npy`. The leaf of a row is its (slab, cluster) pair, and the graph's nodes follow that
//! order, so each leaf is one contiguous node range.
#[allow(dead_code)]
#[path = "g3/data.rs"]
mod data;
use bf_vector::{Bytes, Index, RangeRead, RoaringBitmap};
use numkong::Dot;
use rayon::prelude::*;
use std::{
    fs::File,
    io::{self, Read, Write},
    ops::Range,
    os::unix::fs::FileExt,
    path::Path,
};
const DIMS: usize = 1024;
const K: usize = 10;
pub struct Reader(File, u64);
impl RangeRead for Reader {
    fn len(&self) -> u64 {
        self.1
    }
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        let mut bytes = vec![0; (range.end - range.start) as usize];
        self.0.read_exact_at(&mut bytes, range.start)?;
        Ok(bytes.into())
    }
}
pub fn open(path: &Path) -> bf_vector::Result<Index<Reader>> {
    let f = File::open(path)?;
    let n = f.metadata()?.len();
    futures::executor::block_on(Index::open(Reader(f, n)))
}
fn mix(x: u64) -> u64 {
    let mut x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
/// The tier: indexes, leaves in node order, and each corpus ID's leaf.
pub struct Tier {
    pub indexes: Vec<Index<Reader>>,
    /// Per leaf: (slab, cluster, first node, rows).
    pub leaves: Vec<(usize, usize, u32, u32)>,
    /// Corpus ID of each graph node.
    pub node_row: Vec<u32>,
    pub leaf_of: Vec<u32>,
    pub rows: usize,
}
pub fn load_tier(ivf: &Path) -> Result<Tier, Box<dyn std::error::Error>> {
    let mut files = std::fs::read_dir(ivf)?
        .map(|e| e.map(|e| e.path()))
        .collect::<io::Result<Vec<_>>>()?;
    files.retain(|p| p.extension().is_some_and(|s| s == "bfa"));
    files.sort();
    let map = std::fs::read(ivf.join("rowmap.u32"))?;
    let map = map
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect::<Vec<_>>();
    let rows = map.len();
    let mut indexes = Vec::new();
    let mut leaves = Vec::new();
    let mut node_row = Vec::with_capacity(rows);
    let mut leaf_of = vec![u32::MAX; rows];
    for (slab, file) in files.iter().enumerate() {
        let index = open(file)?;
        for c in 0..index.cluster_count() {
            let (ids, _) = futures::executor::block_on(index.read_cluster_rows(c))?;
            let leaf = leaves.len() as u32;
            leaves.push((slab, c, node_row.len() as u32, ids.len() as u32));
            for r in ids {
                let id = map[r as usize];
                leaf_of[id as usize] = leaf;
                node_row.push(id);
            }
        }
        indexes.push(index);
    }
    Ok(Tier {
        indexes,
        leaves,
        node_row,
        leaf_of,
        rows,
    })
}
/// Squared center distance of the query to every leaf, in leaf order.
pub fn leaf_distances(tier: &Tier, query: &[f32]) -> Vec<f32> {
    tier.indexes
        .iter()
        .flat_map(|i| i.center_distances(query).unwrap())
        .collect()
}
pub struct Filter {
    pub name: String,
    pub mask: Vec<bool>,
    pub bitmap: RoaringBitmap,
}
pub fn filters(tier: &Tier) -> Vec<Filter> {
    let n = tier.rows;
    let mut out = Vec::new();
    let mut add = |name: &str, f: &dyn Fn(usize) -> bool| {
        let mask: Vec<bool> = (0..n).map(f).collect();
        let bitmap = mask
            .iter()
            .enumerate()
            .filter(|(_, m)| **m)
            .map(|(i, _)| i as u32)
            .collect();
        out.push(Filter {
            name: name.into(),
            mask,
            bitmap,
        });
    };
    for p in [5usize, 10, 20, 50] {
        let end = n * p / 100;
        add(&format!("id-{p}"), &|i| i < end);
    }
    // sc-20: an Or of four id ranges of 5 percent at random places.
    let starts: Vec<usize> = (0..4)
        .map(|j| mix(20 + j) as usize % (n * 95 / 100))
        .collect();
    let width = n * 5 / 100;
    add("sc-20", &|i| {
        starts.iter().any(|s| i >= *s && i < s + width)
    });
    // Correlated with vector space: three whole slabs (the tier's spatial partitions), and a
    // random tenth of the leaves.
    let slab3 = [3usize, 11, 24];
    add("slab3", &|i| {
        slab3.contains(&tier.leaves[tier.leaf_of[i] as usize].0)
    });
    add("leaf-10", &|i| {
        mix(tier.leaf_of[i] as u64 + 7).is_multiple_of(10)
    });
    out
}
pub fn load_queries(path: &Path, nq: usize) -> Vec<Vec<f32>> {
    data::Matrix::load(path, "<f4", 4, nq).unwrap().floats()
}
/// Exact filtered top-K corpus IDs per filter and query, cached in `cache`.
pub fn truth(
    corpus: &Path,
    tier: &Tier,
    filters: &[Filter],
    queries: &[Vec<f32>],
    cache: &Path,
) -> Vec<Vec<Vec<u32>>> {
    let nq = queries.len();
    if let Ok(bytes) = std::fs::read(cache) {
        let v: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        if v.len() == filters.len() * nq * K {
            return (0..filters.len())
                .map(|f| {
                    (0..nq)
                        .map(|q| v[(f * nq + q) * K..(f * nq + q + 1) * K].to_vec())
                        .collect()
                })
                .collect();
        }
    }
    let file = File::open(corpus).unwrap();
    let nq_norm: Vec<Vec<f32>> = queries.iter().map(|q| data::normalized(q)).collect();
    // best[q][f]: sorted (distance, id), at most K.
    let mut best: Vec<Vec<Vec<(f32, u32)>>> = vec![vec![Vec::new(); filters.len()]; nq];
    const CHUNK: usize = 8192;
    let mut raw = vec![0u8; CHUNK * DIMS * 2];
    let mut rows32 = vec![0f32; CHUNK * DIMS];
    let mut first = 0usize;
    while first < tier.rows {
        let n = CHUNK.min(tier.rows - first);
        file.read_exact_at(&mut raw[..n * DIMS * 2], 128 + (first * DIMS * 2) as u64)
            .unwrap();
        rows32[..n * DIMS]
            .par_chunks_mut(DIMS)
            .zip(raw[..n * DIMS * 2].par_chunks(DIMS * 2))
            .for_each(|(dst, src)| {
                let mut norm = 0f32;
                for (d, b) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                    *d = half::f16::from_le_bytes(*b).to_f32();
                    norm += *d * *d;
                }
                let inv = 1. / norm.sqrt();
                dst.iter_mut().for_each(|d| *d *= inv);
            });
        best.par_iter_mut().enumerate().for_each(|(q, per)| {
            let qv = &nq_norm[q];
            for r in 0..n {
                let id = first + r;
                let d =
                    (1. - <f32 as Dot>::dot(&rows32[r * DIMS..(r + 1) * DIMS], qv).unwrap()) as f32;
                for (f, filter) in filters.iter().enumerate() {
                    if !filter.mask[id] {
                        continue;
                    }
                    let list = &mut per[f];
                    if list.len() == K && d >= list[K - 1].0 {
                        continue;
                    }
                    let at = list.partition_point(|x| x.0 <= d);
                    list.insert(at, (d, id as u32));
                    list.truncate(K);
                }
            }
        });
        first += n;
    }
    let mut out = Vec::new();
    let mut flat = Vec::new();
    #[allow(clippy::needless_range_loop)]
    for f in 0..filters.len() {
        let mut per = Vec::new();
        for per_query in best.iter().take(nq) {
            let ids: Vec<u32> = per_query[f].iter().map(|x| x.1).collect();
            flat.extend(ids.iter().flat_map(|i| i.to_le_bytes()));
            per.push(ids);
        }
        out.push(per);
    }
    std::fs::File::create(cache)
        .unwrap()
        .write_all(&flat)
        .unwrap();
    out
}
#[allow(dead_code)]
pub fn exact_dummy(_: &mut dyn Read) {}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let nq: usize = args.get(5).map_or(Ok(500), |s| s.parse())?;
    let nqdata = Path::new(&args[2]);
    let scratch = Path::new(&args[3]);
    let tier = load_tier(Path::new(&args[1]))?;
    eprintln!("leaves {} rows {}", tier.leaves.len(), tier.rows);
    let filters = filters(&tier);
    let queries = load_queries(&nqdata.join("queries.npy"), nq);
    let t = std::time::Instant::now();
    let truth = truth(
        &nqdata.join("corpus.f16"),
        &tier,
        &filters,
        &queries,
        &scratch.join(format!("truth-{nq}.bin")),
    );
    eprintln!("truth ready in {:.0}s", t.elapsed().as_secs_f64());
    if args[4] == "truth" {
        return Ok(());
    }
    let ps = [64usize, 128, 200, 300, 400, 600, 800, 1200, 2000];
    let leaves = tier.leaves.len();
    // rank of each leaf for each query (0 = nearest center)
    let ranks: Vec<Vec<u32>> = queries
        .par_iter()
        .map(|q| {
            let d = leaf_distances(&tier, q);
            let mut order: Vec<u32> = (0..leaves as u32).collect();
            order.sort_unstable_by(|a, b| d[*a as usize].total_cmp(&d[*b as usize]));
            let mut rank = vec![0u32; leaves];
            for (r, l) in order.iter().enumerate() {
                rank[*l as usize] = r as u32;
            }
            rank
        })
        .collect();
    print!("{:<8} {:>9}", "filter", "allowed");
    for p in ps {
        print!(" {:>6}", format!("P{p}"));
    }
    println!();
    for (f, filter) in filters.iter().enumerate() {
        print!("{:<8} {:>9}", filter.name, filter.bitmap.len());
        for p in ps {
            let mut hit = 0usize;
            let mut total = 0usize;
            for q in 0..nq {
                for id in &truth[f][q] {
                    total += 1;
                    if (ranks[q][tier.leaf_of[*id as usize] as usize] as usize) < p {
                        hit += 1;
                    }
                }
            }
            print!(" {:>6.4}", hit as f64 / total as f64);
        }
        println!();
    }
    println!("(leaf-coverage ceiling of recall@{K}; P of {leaves} leaves)");
    Ok(())
}
