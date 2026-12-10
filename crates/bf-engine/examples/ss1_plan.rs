//! Round SS1: replay the production slab-tier probe selection for held-out queries, read-only.
//! Usage: ss1_plan URL NAMESPACE QUERIES_F32 DIMS OUT_FILE (OUT_FILE under .scratch/).
//! Writes one line per query: the nearest `probes` entries (the scan set), as entry indices in
//! ascending center-distance order, using the same budget rule as `resident_plan`.
use bf_storage::{Storage, StorageConfig};
use bf_vector::Directory;
use bf_wal::Wal;
use std::{error::Error, io::Write};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 6 || !a[5].contains(".scratch") {
        return Err("expected URL NAMESPACE QUERIES_F32 DIMS OUT_FILE(.scratch)".into());
    }
    let dims: usize = a[4].parse()?;
    let store = Storage::open(&StorageConfig {
        url: a[1].clone(),
        region: Some("us-west-2".into()),
        profile: std::env::var("AWS_PROFILE").ok(),
        read_only: true,
        ..Default::default()
    })
    .await?;
    let manifest = Wal::new(store.clone(), &a[2])?
        .latest_manifest()
        .await?
        .ok_or("manifest")?
        .1;
    let tier = &manifest.ann_tiers.get("vector").ok_or("tier")?[0];
    let dir = Directory::decode(&store.get_range(&tier.dir.key, 0..tier.dir.size).await?)?;
    let raw = std::fs::read(&a[3])?;
    let qs: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let rows: usize = dir.entries().iter().map(|e| e.rows as usize).sum();
    let n = dir.entries().len();
    let probes = (bf_vector::tier_probe_budget(64, rows, n).ceil() as usize).min(n);
    let target = 10 * 32usize;
    eprintln!("entries {n} rows {rows} probes {probes} target {target}");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[5])?);
    for q in qs.chunks_exact(dims) {
        let d = dir.center_distances(q)?;
        let mut order: Vec<usize> = (0..n).filter(|i| dir.entries()[*i].rows > 0).collect();
        order.sort_by(|x, y| d[*x].total_cmp(&d[*y]).then(x.cmp(y)));
        let (mut count, mut picked) = (0usize, 0usize);
        let mut line = Vec::new();
        for i in order {
            line.push(i.to_string());
            count += 1;
            picked += dir.entries()[i].rows as usize;
            if count >= probes && picked >= target {
                break;
            }
        }
        writeln!(out, "{}", line.join(" "))?;
    }
    out.flush()?;
    Ok(())
}
