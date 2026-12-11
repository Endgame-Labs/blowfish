//! Explicit, ignored full-corpus experiments; ordinary tests never create a fixture.
use super::*;
use std::{io::Write, path::PathBuf};

pub(super) fn capture(
    present: &[u32],
    read: &(dyn Fn(u32, &mut Vec<u8>) -> Vec<f32> + Sync),
    coarse: &[Vec<f32>],
    cells: &[Vec<u32>],
    cluster_rows: usize,
    max: usize,
) {
    let Some(root) = std::env::var_os("RR4_CAPTURE") else {
        return;
    };
    let root = PathBuf::from(root);
    assert!(root.components().any(|p| p.as_os_str() == ".scratch"));
    std::fs::create_dir_all(&root).unwrap();
    let mut file =
        std::io::BufWriter::new(std::fs::File::create(root.join("vectors.f32")).unwrap());
    let mut buf = Vec::new();
    let mut offsets = vec![u32::MAX; present.iter().copied().max().unwrap() as usize + 1];
    for (i, g) in present.iter().enumerate() {
        offsets[*g as usize] = i as u32;
        for x in read(*g, &mut buf) {
            file.write_all(&x.to_le_bytes()).unwrap();
        }
    }
    file.flush().unwrap();
    std::fs::write(
        root.join("input.json"),
        serde_json::to_vec(&(present, coarse, cells, cluster_rows, max, offsets)).unwrap(),
    )
    .unwrap();
}

#[tokio::test]
#[ignore = "requires an owned RR4_STORE and a new RR4_CAPTURE beneath .scratch"]
async fn freeze_engine_spill() {
    let root = PathBuf::from(std::env::var_os("RR4_STORE").expect("RR4_STORE"));
    let store = bf_storage::Storage::open(&bf_storage::StorageConfig {
        url: format!("file://{}", root.display()),
        ..Default::default()
    })
    .await
    .unwrap();
    let engine = Engine::with_config(
        store,
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            ..Default::default()
        },
    );
    let report = engine
        .recluster(
            "nq",
            &ReclusterOptions {
                attribute: "vector".into(),
                cells: 32,
                cluster_rows: 0,
                max_slab_rows: 250_000,
                scratch: root.join(".scratch"),
            },
        )
        .await
        .unwrap();
    println!("freeze rows={} seconds={}", report.rows, report.seconds);
}

#[test]
#[ignore = "requires frozen RR4_INPUT beneath .scratch, and RR4_OUTPUT"]
fn replay_leaf_assignment() {
    let root = PathBuf::from(std::env::var_os("RR4_INPUT").expect("RR4_INPUT"));
    assert!(root.components().any(|p| p.as_os_str() == ".scratch"));
    type Input = (
        Vec<u32>,
        Vec<Vec<f32>>,
        Vec<Vec<u32>>,
        usize,
        usize,
        Vec<u32>,
    );
    let (present, coarse, cells, cluster_rows, max, offsets): Input =
        serde_json::from_slice(&std::fs::read(root.join("input.json")).unwrap()).unwrap();
    let half = root.join("vectors.f16").exists();
    let file =
        std::fs::File::open(root.join(if half { "vectors.f16" } else { "vectors.f32" })).unwrap();
    let dims = coarse[0].len();
    let read =
        |g: u32, buf: &mut Vec<u8>| read_flat_row(&file, offsets[g as usize], dims, half, buf);
    let advice = std::env::var_os("LA1_WARM").is_some();
    let warm = |g: u32| {
        #[cfg(target_os = "linux")]
        if advice {
            use std::os::fd::AsRawFd;
            let width = (dims * if half { 2 } else { 4 }) as u64;
            // SAFETY: the descriptor is open, and the call only advises.
            unsafe {
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    (u64::from(offsets[g as usize]) * width) as libc::off_t,
                    width as libc::off_t,
                    libc::POSIX_FADV_WILLNEED,
                );
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (advice, g);
    };
    let threads = std::env::var("RR4_THREADS")
        .unwrap_or_else(|_| "4".into())
        .parse()
        .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    if std::env::var_os("LA1_FOREGROUND").is_some() {
        // Park the elastic helpers, as a query load does: only the pool's workers run.
        crate::QUERIES_IN_FLIGHT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    println!(
        "RR4 native_bf16_matrix={}",
        bf_vector::bf16_matrix_accelerated()
    );
    let start = std::time::Instant::now();
    let jobs = pool
        .install(|| {
            assign_leaves(
                &present,
                &RowSource {
                    read: &read,
                    warm: &warm,
                },
                &coarse,
                cells,
                cluster_rows,
                max,
                &|| false,
            )
        })
        .unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    let output = PathBuf::from(std::env::var_os("RR4_OUTPUT").expect("RR4_OUTPUT"));
    assert!(output.components().any(|p| p.as_os_str() == ".scratch"));
    let mut file = std::io::BufWriter::new(std::fs::File::create(output).unwrap());
    for job in jobs {
        for x in job.centers.iter().flatten() {
            file.write_all(&x.to_le_bytes()).unwrap();
        }
        for (row, leaf) in job.rows.iter().zip(job.assignment) {
            file.write_all(&row.to_le_bytes()).unwrap();
            file.write_all(&(leaf as u32).to_le_bytes()).unwrap();
        }
    }
    println!("RR4 leaf seconds={elapsed:.6} threads={threads}");
}

pub(super) fn perf_control(enable: bool) {
    static PASS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(path) = std::env::var_os("RR4_PERF_CONTROL") else {
        return;
    };
    if enable {
        PASS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let pass = std::env::var("RR4_PERF_PASS")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()
        .unwrap();
    if pass == 0 || pass == PASS.load(std::sync::atomic::Ordering::Relaxed) {
        let mut fifo = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        fifo.write_all(if enable { b"enable\n" } else { b"disable\n" })
            .unwrap();
    }
}

pub(super) fn record_assignments(leaf_of: &[u32]) {
    static PASS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(output) = std::env::var_os("RR4_OUTPUT") else {
        return;
    };
    let output = PathBuf::from(output);
    assert!(output.components().any(|c| c.as_os_str() == ".scratch"));
    let pass = PASS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let bytes: Vec<_> = leaf_of.iter().flat_map(|l| l.to_le_bytes()).collect();
    std::fs::write(output.with_extension(format!("pass{pass}.u32")), bytes).unwrap();
}

fn read_flat_row(
    file: &std::fs::File,
    row: u32,
    dims: usize,
    half: bool,
    buf: &mut Vec<u8>,
) -> Vec<f32> {
    let width = dims * if half { 2 } else { 4 };
    buf.resize(width, 0);
    file.read_exact_at(buf, u64::from(row) * width as u64)
        .unwrap();
    if half {
        let decoded: Vec<_> = buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_bits(u16::from_le_bytes(*b)).to_f32())
            .collect();
        bf_vector::prepare_vector(&decoded, bf_vector::Metric::CosineDistance)
    } else {
        buf.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }
}

#[test]
#[ignore = "requires an owned raw f16 corpus in RR4_INPUT/vectors.f16 beneath .scratch"]
fn prepare_flat_spill() {
    let root = PathBuf::from(std::env::var_os("RR4_INPUT").expect("RR4_INPUT"));
    assert!(root.components().any(|c| c.as_os_str() == ".scratch"));
    assert!(!root.join("input.json").exists());
    let file = std::fs::File::open(root.join("vectors.f16")).unwrap();
    let dims = 1024;
    let rows = file.metadata().unwrap().len() as usize / (dims * 2);
    assert_eq!(file.metadata().unwrap().len() as usize, rows * dims * 2);
    assert!(rows > 0 && rows < u32::MAX as usize);
    let present: Vec<u32> = (0..rows as u32).collect();
    let read = |g: u32, buf: &mut Vec<u8>| read_flat_row(&file, g, dims, true, buf);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let (coarse, cells) = pool.install(|| {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let picks: Vec<_> = (0..19_200.min(rows))
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                present[state as usize % present.len()]
            })
            .collect();
        let sample: Vec<_> = picks
            .par_iter()
            .map_init(Vec::new, |buf, g| read(*g, buf))
            .collect();
        let refs: Vec<_> = sample.iter().map(Vec::as_slice).collect();
        let coarse = math::kmeans(&refs, 32.min(rows), 8, 7);
        let packed = math::Centers::new(coarse.iter().map(Vec::as_slice));
        let assignment: Vec<usize> = present
            .par_chunks(128)
            .flat_map_iter(|ids| {
                let mut buf = Vec::new();
                let rows: Vec<_> = ids.iter().map(|g| read(*g, &mut buf)).collect();
                let refs: Vec<_> = rows.iter().map(Vec::as_slice).collect();
                packed.nearest(&refs)
            })
            .collect();
        let mut cells = vec![Vec::new(); coarse.len()];
        for (g, c) in present.iter().zip(assignment) {
            cells[c].push(*g);
        }
        (coarse, cells)
    });
    let cluster_rows = target_leaf_rows(rows as u64);
    std::fs::write(
        root.join("input.json"),
        serde_json::to_vec(&(
            &present,
            coarse,
            cells,
            cluster_rows,
            250_000usize,
            &present,
        ))
        .unwrap(),
    )
    .unwrap();
    println!("RR4 flat fixture rows={rows} dims={dims} cluster_rows={cluster_rows}");
}

/// Full-tier replay over an owned, freshly prepared untiered namespace. Copy the same
/// checkpoint before each arm; the clock includes the engine's fenced installation.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires owned RR7_CONFIG, RR7_SCRATCH, and RR7_OUTPUT beneath .scratch"]
async fn rr7_install() {
    use sha2::{Digest, Sha256};
    let config: bf_storage::StorageConfig =
        serde_json::from_slice(&std::fs::read(std::env::var_os("RR7_CONFIG").unwrap()).unwrap())
            .unwrap();
    assert!(config.url.contains("/tmp/rr7/"));
    let scratch = PathBuf::from(std::env::var_os("RR7_SCRATCH").unwrap());
    assert!(scratch.components().any(|p| p.as_os_str() == ".scratch"));
    let store = bf_storage::Storage::open(&config).await.unwrap();
    let engine = Engine::with_config(
        store.clone(),
        crate::EngineConfig {
            indexing: false,
            recall_sample_rate: 0.,
            ..Default::default()
        },
    );
    let wal = Wal::new(store.clone(), "nq").unwrap();
    assert!(
        wal.latest_manifest()
            .await
            .unwrap()
            .unwrap()
            .1
            .ann_tiers
            .is_empty()
    );
    let start = std::time::Instant::now();
    let report = engine
        .recluster(
            "nq",
            &ReclusterOptions {
                attribute: "vector".into(),
                cells: 32,
                cluster_rows: 0,
                max_slab_rows: 250_000,
                scratch,
            },
        )
        .await
        .unwrap();
    let seconds = start.elapsed().as_secs_f64();
    let manifest = wal.latest_manifest().await.unwrap().unwrap().1;
    let mut hashes = Vec::new();
    for slab in &manifest.ann_tiers["vector"][0].slabs {
        let bytes = store.get(&slab.files["annv2:vector"].key).await.unwrap();
        hashes.push(
            Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
        );
    }
    let output = PathBuf::from(std::env::var_os("RR7_OUTPUT").unwrap());
    assert!(output.components().any(|p| p.as_os_str() == ".scratch"));
    std::fs::write(output, hashes.join("\n")).unwrap();
    println!(
        "RR7 installed seconds={seconds:.6} build={:.6} rows={} slabs={} leaves={}",
        report.seconds, report.rows, report.slabs, report.clusters
    );
}

#[allow(dead_code)]
#[path = "../../../bf-vector/examples/g3/data.rs"]
mod nq;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires owned RR7_CONFIG, RR7_DATA NumPy matrices, and RR7_OUTPUT beneath .scratch"]
async fn rr7_quality() {
    let _gate = crate::warm_graph::ADMISSION_GATE.write().await;
    let mut config: bf_storage::StorageConfig =
        serde_json::from_slice(&std::fs::read(std::env::var_os("RR7_CONFIG").unwrap()).unwrap())
            .unwrap();
    assert!(config.url.contains("/tmp/rr7/") || config.url.contains("/.scratch/"));
    config.read_only = true;
    let root = PathBuf::from(std::env::var_os("RR7_DATA").unwrap());
    let queries = nq::Matrix::load(&root.join("queries.npy"), "<f4", 4, usize::MAX)
        .unwrap()
        .floats();
    let truth = nq::Matrix::load(&root.join("truth.npy"), "<i4", 4, usize::MAX)
        .unwrap()
        .truth();
    assert_eq!(queries.len(), truth.len());
    let mut outputs = Vec::new();
    for probes in [48, 64] {
        let store = bf_storage::Storage::open(&config).await.unwrap();
        let engine = Engine::with_config(
            store,
            crate::EngineConfig {
                indexing: false,
                recall_sample_rate: 0.,
                ann_nprobe: probes,
                ann_nprobe_explicit: true,
                ann_rerank_factor: 32,
                ..Default::default()
            },
        );
        // Two replays on one engine: the first starts with empty process caches, the second is warm.
        let mut results = Vec::new();
        for replay in ["cold", "warm"] {
            let timed: Vec<_> = futures::stream::iter(queries.iter().map(|q| {
                let engine = &engine;
                async move {
                    let request = serde_json::from_value(serde_json::json!({
                        "rank_by":["vector", "ANN", q], "top_k":10, "include_attributes":false
                    }))
                    .unwrap();
                    let started = std::time::Instant::now();
                    let rows = engine
                        .query("nq", request)
                        .await
                        .unwrap()
                        .result
                        .rows
                        .unwrap();
                    (rows, started.elapsed().as_secs_f64() * 1e3)
                }
            }))
            .buffered(4)
            .collect()
            .await;
            let mut millis: Vec<f64> = timed.iter().map(|(_, ms)| *ms).collect();
            millis.sort_by(f64::total_cmp);
            let at = |p: f64| millis[((millis.len() as f64 * p) as usize).min(millis.len() - 1)];
            println!(
                "RR9 latency probes={probes} replay={replay} p50_ms={:.3} p90_ms={:.3} mean_ms={:.3}",
                at(0.5),
                at(0.9),
                millis.iter().sum::<f64>() / millis.len() as f64
            );
            results = timed.into_iter().map(|(rows, _)| rows).collect::<Vec<_>>();
        }
        let hits: usize = results
            .iter()
            .zip(&truth)
            .map(|(rows, truth)| {
                rows.iter()
                    .filter(|r| truth.contains(&(r["id"].as_u64().unwrap() as u32)))
                    .count()
            })
            .sum();
        println!(
            "RR7 quality probes={probes} hits={hits} total={} recall={:.8}",
            queries.len() * 10,
            hits as f64 / (queries.len() * 10) as f64
        );
        outputs.push(results);
    }
    let output = PathBuf::from(std::env::var_os("RR7_OUTPUT").unwrap());
    assert!(output.components().any(|p| p.as_os_str() == ".scratch"));
    std::fs::write(output, serde_json::to_vec(&outputs).unwrap()).unwrap();
}

#[test]
#[ignore = "builds a replay input from a flat f16 file: LA1_FLAT (dir with vectors.f16), LA1_ROWS"]
fn make_flat_input() {
    let root = PathBuf::from(std::env::var_os("LA1_FLAT").expect("LA1_FLAT"));
    assert!(root.components().any(|p| p.as_os_str() == ".scratch"));
    let rows: usize = std::env::var("LA1_ROWS").unwrap().parse().unwrap();
    let dims = 1024;
    let file = std::fs::File::open(root.join("vectors.f16")).unwrap();
    let mut buf = Vec::new();
    let present: Vec<u32> = (0..rows as u32).collect();
    let step = rows / 32_768;
    let sample: Vec<Vec<f32>> = (0..32_768)
        .map(|i| read_flat_row(&file, (i * step) as u32, dims, true, &mut buf))
        .collect();
    let refs: Vec<&[f32]> = sample.iter().map(Vec::as_slice).collect();
    let coarse = math::kmeans(&refs, 32, 8, 1);
    let cells: Vec<Vec<u32>> = {
        let ids: Vec<(u32, usize)> = present
            .par_iter()
            .map_init(Vec::new, |buf, g| {
                let v = read_flat_row(&file, *g, dims, true, buf);
                (*g, bf_vector::nearest_center(&v, &coarse))
            })
            .collect();
        let mut cells = vec![Vec::new(); 32];
        for (g, c) in ids {
            cells[c].push(g);
        }
        cells
    };
    let offsets: Vec<u32> = present.clone();
    std::fs::write(
        root.join("input.json"),
        serde_json::to_vec(&(&present, &coarse, &cells, 200usize, 132_678usize, &offsets)).unwrap(),
    )
    .unwrap();
    println!(
        "cells: {:?}",
        cells.iter().map(Vec::len).collect::<Vec<_>>()
    );
}
