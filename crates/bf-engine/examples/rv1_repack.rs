//! Round RV1 maintenance driver: delete rows, repack, or recluster one namespace of a private
//! `file://` store, then collect garbage, printing one JSON line per step with wall time, process
//! I/O, and peak RSS. Indexing is off, so no automatic recluster or repack runs between steps.
//!
//! Usage: rv1_repack STORE_DIR NAMESPACE settle|delete|delete-file|repack|recluster|gc|describe [SCRATCH_DIR | MODULUS DEAD | IDS_FILE]
//!
//! * `settle` runs index passes until idle (upgrades, row-map backfill, retirement), then GC.
//! * `delete [MODULUS DEAD]` deletes the rows whose `id % MODULUS < DEAD` (default 5 and 2: 40 percent
//!   of NQ's 2,681,468 rows). `delete-file FILE` deletes the little-endian u32 ids in FILE.
//! * `repack` runs the slab repack in the foreground; `recluster` a full rebuild of the base.
//! * `gc` collects garbage with zero retention.
//!
//! The store must be a private copy: every step writes to it.
use bf_engine::{Engine, EngineConfig, ReclusterOptions};
use bf_storage::{Storage, StorageConfig};
use bf_types::WriteRequest;
use std::{error::Error, path::PathBuf, time::Instant};

fn proc_io() -> serde_json::Value {
    let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
    let field = |name: &str| -> u64 {
        io.lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|v| v.trim_start_matches(':').trim().parse().ok())
            .unwrap_or(0)
    };
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let rss_kib: u64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
        .unwrap_or(0);
    serde_json::json!({
        "rchar": field("rchar"), "wchar": field("wchar"),
        "read_bytes": field("read_bytes"), "write_bytes": field("write_bytes"),
        "peak_rss_mib": rss_kib / 1024,
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err(
            "expected STORE_DIR NAMESPACE settle|delete|repack|recluster|gc|describe [SCRATCH]"
                .into(),
        );
    }
    let (ns, step) = (args[1].as_str(), args[2].as_str());
    let engine = Engine::with_config(
        Storage::open(&StorageConfig {
            url: format!("file://{}", args[0]),
            ..Default::default()
        })
        .await?,
        EngineConfig {
            indexing: false,
            recall_sample_rate: 0.0,
            retention: std::time::Duration::ZERO,
            ..EngineConfig::from_env()
        },
    );
    let io0 = proc_io();
    let started = Instant::now();
    let detail = match step {
        "settle" => {
            let mut passes = 0;
            while engine.index_namespace(ns, true).await? && passes < 200 {
                passes += 1;
            }
            engine.collect_garbage(ns).await?;
            serde_json::json!({ "passes": passes })
        }
        "delete" => {
            let modulus: u32 = args.get(3).map_or(Ok(5), |v| v.parse())?;
            let dead: u32 = args.get(4).map_or(Ok(2), |v| v.parse())?;
            let ids: Vec<u32> = (0..2_681_468u32).filter(|i| i % modulus < dead).collect();
            for chunk in ids.chunks(200_000) {
                let body = serde_json::json!({ "deletes": chunk });
                engine
                    .write(ns, serde_json::from_value::<WriteRequest>(body)?)
                    .await?;
            }
            while engine.index_namespace(ns, true).await? {}
            serde_json::json!({ "deleted": ids.len() })
        }
        "delete-file" => {
            // A file of little-endian u32 ids (written by bench/rv2/mkdel.py).
            let raw = std::fs::read(args.get(3).ok_or("delete-file needs a FILE of u32 ids")?)?;
            let ids: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            for chunk in ids.chunks(200_000) {
                let body = serde_json::json!({ "deletes": chunk });
                engine
                    .write(ns, serde_json::from_value::<WriteRequest>(body)?)
                    .await?;
            }
            while engine.index_namespace(ns, true).await? {}
            serde_json::json!({ "deleted": ids.len() })
        }
        "repack" => {
            let report = engine.repack(ns, "vector").await?;
            serde_json::json!({
                "slabs": report.slabs, "rewritten": report.rewritten, "emptied": report.emptied,
                "rows_before": report.rows_before, "rows_after": report.rows_after,
                "bytes_read": report.bytes_read, "bytes_written": report.bytes_written,
                "job_seconds": report.seconds,
            })
        }
        "recluster" => {
            let scratch = PathBuf::from(args.get(3).ok_or("recluster needs a SCRATCH dir")?);
            std::fs::create_dir_all(&scratch)?;
            let report = engine
                .recluster(
                    ns,
                    &ReclusterOptions {
                        attribute: "vector".into(),
                        cells: 32,
                        cluster_rows: 0,
                        max_slab_rows: 700_000,
                        scratch,
                    },
                )
                .await?;
            serde_json::json!({
                "rows": report.rows, "slabs": report.slabs, "clusters": report.clusters,
                "job_seconds": report.seconds,
            })
        }
        "describe" => {
            let wal = bf_wal::Wal::new(
                Storage::open(&StorageConfig {
                    url: format!("file://{}", args[0]),
                    ..Default::default()
                })
                .await?,
                ns,
            )?;
            let (_, m) = wal.latest_manifest().await?.ok_or("no manifest")?;
            let tiers: Vec<_> = m.ann_tiers["vector"]
                .iter()
                .map(|t| {
                    let present = t
                        .covered
                        .iter()
                        .filter(|c| m.segments.iter().any(|s| s.id == c.segment))
                        .count();
                    let current = t
                        .covered
                        .iter()
                        .filter(|c| {
                            m.segments.iter().any(|s| {
                                s.id == c.segment && s.live_generation == c.live_generation
                            })
                        })
                        .count();
                    serde_json::json!({
                        "slabs": t.slabs.len(), "rows": t.rows(), "covers": t.covered.len(),
                        "covers_present": present, "covers_at_live_generation": current,
                        "masked": current != t.covered.len(),
                    })
                })
                .collect();
            serde_json::json!({
                "segments": m.segments.len(), "lineage": m.lineage.len(), "tiers": tiers,
                "retired_objects": m.retired.len(),
            })
        }
        "gc" => {
            let removed = engine.collect_garbage(ns).await?;
            serde_json::json!({ "removed": removed })
        }
        other => return Err(format!("unknown step {other}").into()),
    };
    let io1 = proc_io();
    let delta = |k: &str| {
        io1[k]
            .as_u64()
            .unwrap_or(0)
            .saturating_sub(io0[k].as_u64().unwrap_or(0))
    };
    println!(
        "{}",
        serde_json::json!({
            "step": step, "seconds": (started.elapsed().as_secs_f64() * 1000.).round() / 1000.,
            "rchar": delta("rchar"), "wchar": delta("wchar"),
            "read_bytes": delta("read_bytes"), "write_bytes": delta("write_bytes"),
            "peak_rss_mib": io1["peak_rss_mib"], "detail": detail,
        })
    );
    Ok(())
}
