//! Round C54 transport probe: ranged GETs straight through `object_store` with the same client
//! options as `Storage::open`, split into time to response headers and time to the last body byte.
//! Reads only. Usage (KEY is an existing object of at least 256 MiB, relative to the bucket):
//!
//! * `c54_probe matrix BUCKET REGION KEY [REPS] [WAVE] [IDLE_SECS]` measures waves of `WAVE` (default
//!   32) parallel GETs of 4 KiB, 64 KiB, 256 KiB, and 512 KiB at random offsets, on a brand-new
//!   client (`new`), on a pool that has just served an equal wave (`hot`), and after a gap of 1, 3,
//!   7, and 15 seconds (`g1`, `g3`, `g7`, `g15`). One JSON line per wave, with the epoch start and
//!   end so a `strace -ttt` log can be matched to it.
//! * `c54_probe touch BUCKET REGION KEY BASE_MIB COUNT` reads 4 KiB at the start of each of COUNT
//!   MiB from BASE_MIB (a "touch").
//! * `c54_probe region BUCKET REGION KEY BASE_MIB COUNT SIZE [SHIFT]` reads SIZE bytes at
//!   `(BASE_MIB + i) MiB + SHIFT` for each of COUNT MiB, 32 at a time, from a brand-new client.
//!
//! * `c54_probe warmth BUCKET REGION READKEY TOUCHKEY GAP_SECS KIND [WIDTH]` idles for GAP_SECS, touching
//!   TOUCHKEY every 3 s with WIDTH (default 1) requests of KIND (`none`, `head`, or `get1`, a one-byte
//!   range), then reads 32 random 64 KiB ranges of READKEY from a brand-new client. It asks whether S3
//!   is slower for a key that nobody read for a while, and what keeps it fast.
//!
//! `IDLE_SECS` (default 600) is the pool idle timeout, to compare with a value under S3's close.
use futures::future::join_all;
use object_store::{
    ClientOptions, GetOptions, GetRange, ObjectStore, ObjectStoreExt, aws::AmazonS3Builder,
    path::Path,
};
use serde_json::json;
use std::{
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

fn client(bucket: &str, region: &str, idle: u64) -> Arc<dyn ObjectStore> {
    Arc::new(
        AmazonS3Builder::from_env()
            .with_bucket_name(bucket)
            .with_region(region)
            .with_client_options(
                ClientOptions::new().with_pool_idle_timeout(Duration::from_secs(idle)),
            )
            .build()
            .unwrap(),
    )
}

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// One wave of parallel GETs at the given offsets: `(headers_ms, total_ms)` for each.
async fn wave(
    store: &Arc<dyn ObjectStore>,
    path: &Path,
    reads: Vec<(u64, u64)>,
) -> Vec<(f64, f64)> {
    let tasks = reads.into_iter().map(|(at, len)| {
        let (store, path) = (store.clone(), path.clone());
        tokio::spawn(async move {
            let t = Instant::now();
            let opts = GetOptions {
                range: Some(GetRange::Bounded(at..at + len)),
                ..Default::default()
            };
            let got = store.get_opts(&path, opts).await.unwrap();
            let headers = t.elapsed().as_secs_f64() * 1e3;
            let bytes = got.bytes().await.unwrap();
            assert_eq!(bytes.len() as u64, len);
            (headers, t.elapsed().as_secs_f64() * 1e3)
        })
    });
    join_all(tasks)
        .await
        .into_iter()
        .map(|r| r.unwrap())
        .collect()
}

fn random_reads(seed: &mut u64, size: u64, len: u64, n: usize) -> Vec<(u64, u64)> {
    (0..n)
        .map(|_| (next(seed) % ((size - len) / 4096) * 4096, len))
        .collect()
}

fn emit(mode: &str, state: &str, len: u64, rep: usize, t0: f64, t1: f64, each: &[(f64, f64)]) {
    let h: Vec<f64> = each.iter().map(|e| e.0).collect();
    let t: Vec<f64> = each.iter().map(|e| e.1).collect();
    println!(
        "{}",
        json!({"mode": mode, "state": state, "len": len, "rep": rep, "t0": t0, "t1": t1,
               "wave_ms": (t1 - t0) * 1e3, "hdr": h, "tot": t})
    );
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mode = a[0].as_str();
    let (bucket, region, key) = (a[1].as_str(), a[2].as_str(), a[3].as_str());
    let path = Path::from(key);
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let size = client(bucket, region, 600).head(&path).await.unwrap().size;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (epoch() as u64);
        match mode {
            "matrix" => {
                let reps: usize = a.get(4).map_or(5, |v| v.parse().unwrap());
                let n: usize = a.get(5).map_or(32, |v| v.parse().unwrap());
                let idle: u64 = a.get(6).map_or(600, |v| v.parse().unwrap());
                let states: [(&str, Option<u64>); 6] = [
                    ("new", None),
                    ("hot", Some(0)),
                    ("g1", Some(1)),
                    ("g3", Some(3)),
                    ("g7", Some(7)),
                    ("g15", Some(15)),
                ];
                for rep in 0..reps {
                    for len in [4096u64, 65536, 262144, 524288] {
                        for (state, gap) in states {
                            let store = client(bucket, region, idle);
                            if let Some(gap) = gap {
                                // The previous wave leaves one live socket per read.
                                wave(&store, &path, random_reads(&mut seed, size, len, n)).await;
                                tokio::time::sleep(Duration::from_secs(gap)).await;
                            }
                            let reads = random_reads(&mut seed, size, len, n);
                            let t0 = epoch();
                            let each = wave(&store, &path, reads).await;
                            emit("matrix", state, len, rep, t0, epoch(), &each);
                        }
                    }
                }
            }
            "warmth" => {
                let touch = Path::from(a[4].as_str());
                let gap: u64 = a[5].parse().unwrap();
                let kind = a[6].as_str();
                let width: usize = a.get(7).map_or(1, |v| v.parse().unwrap());
                let keep = client(bucket, region, 600);
                let end = Instant::now() + Duration::from_secs(gap);
                while kind != "none" && Instant::now() < end {
                    let reqs = (0..width).map(|_| {
                        let (keep, touch) = (keep.clone(), touch.clone());
                        async move {
                            let opts = GetOptions {
                                head: kind == "head",
                                range: (kind == "get1").then_some(GetRange::Bounded(0..1)),
                                ..Default::default()
                            };
                            if let Ok(got) = keep.get_opts(&touch, opts).await {
                                let _ = got.bytes().await;
                            }
                        }
                    });
                    join_all(reqs).await;
                    tokio::time::sleep(Duration::from_secs(3)).await;
                }
                if kind == "none" {
                    tokio::time::sleep(Duration::from_secs(gap)).await;
                }
                drop(keep);
                let store = client(bucket, region, 600);
                let reads = random_reads(&mut seed, size, 65536, 32);
                let t0 = epoch();
                let each = wave(&store, &path, reads).await;
                emit(
                    "warmth",
                    &format!("{kind}-w{width}-{}", a[4]),
                    65536,
                    0,
                    t0,
                    epoch(),
                    &each,
                );
            }
            "touch" | "region" => {
                let base: u64 = a[4].parse().unwrap();
                let count: u64 = a[5].parse().unwrap();
                let (len, shift) = if mode == "touch" {
                    (4096, 0)
                } else {
                    (
                        a[6].parse::<u64>().unwrap(),
                        a.get(7).map_or(0, |v| v.parse::<u64>().unwrap()),
                    )
                };
                let store = client(bucket, region, 600);
                let reads: Vec<(u64, u64)> = (0..count)
                    .map(|i| (((base + i) << 20) + shift, len))
                    .collect();
                assert!(reads.iter().all(|r| r.0 + r.1 <= size));
                let t0 = epoch();
                let mut each = Vec::new();
                for chunk in reads.chunks(32) {
                    each.extend(wave(&store, &path, chunk.to_vec()).await);
                }
                emit(mode, &format!("base{base}"), len, 0, t0, epoch(), &each);
            }
            _ => panic!("unknown mode"),
        }
    });
}
