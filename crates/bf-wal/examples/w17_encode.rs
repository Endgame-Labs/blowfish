//! Round W17 micro-benchmark: time the WAL serialize and compress stages for a 5,000-row body of
//! 1,024-dimension f16 vectors, and try codecs on the vector bytes. No storage is touched.
use base64::{Engine as _, engine::general_purpose::STANDARD};
use bf_wal::{WalEntry, WriteBatch};
use serde_json::json;
use std::time::Instant;

fn main() {
    let rows: usize = std::env::var("ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5000);
    let dim = 1024usize;
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let centers: Vec<Vec<f32>> = (0..256)
        .map(|_| (0..dim).map(|_| (rnd() * 4.0 - 2.0) as f32).collect())
        .collect();
    let schema = serde_json::from_value(
        json!({"id":{"type":"uint"},"vector":{"type":"[1024]f16","ann":true}}),
    )
    .unwrap();
    let mut upserts = Vec::new();
    for i in 0..rows {
        let c = &centers[(rnd() * 256.0) as usize];
        let mut bytes = Vec::with_capacity(dim * 4);
        for x in c {
            let v = x + ((rnd() + rnd() + rnd() - 1.5) * 1.4) as f32;
            bytes.extend_from_slice(&half::f16::from_f32(v).to_f32().to_le_bytes());
        }
        upserts.push(
            serde_json::from_value(json!({"id": i, "vector": STANDARD.encode(&bytes)})).unwrap(),
        );
    }
    let now = chrono::Utc::now();
    let batch = WriteBatch {
        upserts,
        deletes: vec![],
        schema,
        distance_metric: Default::default(),
        created_at: now,
        updated_at: now,
    };
    let entry = WalEntry::new(vec![batch]);
    breakdown(&entry);
    ms("WalEntry::json_len", || entry.json_len());
    ms("serde_json::to_writer count (old)", || {
        serde_json::to_vec(&entry).unwrap().len()
    });
    let reps = 5;
    let mut enc = vec![];
    for _ in 0..reps {
        let t = Instant::now();
        let out = entry.encode().unwrap();
        enc.push(t.elapsed().as_secs_f64() * 1000.0);
        if enc.len() == 1 {
            eprintln!("encoded {} bytes", out.len());
        }
    }
    enc.sort_by(f64::total_cmp);
    println!("encode total p50 {:.1} ms", enc[reps / 2]);
}

fn ms<R>(label: &str, mut f: impl FnMut() -> R) -> R {
    let mut best = f64::MAX;
    let mut last = None;
    for _ in 0..5 {
        let t = Instant::now();
        last = Some(f());
        best = best.min(t.elapsed().as_secs_f64() * 1000.0);
    }
    println!("{label:<44} {best:8.1} ms");
    last.unwrap()
}

fn breakdown(entry: &WalEntry) {
    let docs = &entry.batches[0].upserts;
    let strs: Vec<&str> = docs.iter().map(|d| d["vector"].as_str().unwrap()).collect();
    let raw: Vec<Vec<u8>> = ms("base64 decode f32 strings", || {
        strs.iter().map(|s| STANDARD.decode(s).unwrap()).collect()
    });
    let f16s: Vec<Vec<u8>> = ms("f32 -> f16 with exactness check", || {
        raw.iter()
            .map(|b| {
                let mut out = Vec::with_capacity(b.len() / 2);
                for c in b.as_chunks::<4>().0 {
                    let x = f32::from_le_bytes(*c);
                    let h = half::f16::from_f32(x);
                    assert_eq!(h.to_f32().to_bits(), x.to_bits());
                    out.extend_from_slice(&h.to_le_bytes());
                }
                out
            })
            .collect()
    });
    let b64: Vec<String> = ms("base64 encode f16", || {
        f16s.iter().map(|b| STANDARD.encode(b)).collect()
    });
    let _raw: Vec<Box<serde_json::value::RawValue>> =
        ms("format! + RawValue::from_string (validates)", || {
            b64.iter()
                .map(|s| serde_json::value::RawValue::from_string(format!("\"{s}\"")).unwrap())
                .collect()
        });
    let json = ms("serde_json::to_vec(entry) (unpacked f32 b64)", || {
        serde_json::to_vec(entry).unwrap()
    });
    println!("  unpacked json bytes {}", json.len());
    // A packed-equivalent JSON, built straight from the f16 bytes.
    let mut packed_json = Vec::new();
    ms("hand-built packed JSON from f16 bytes", || {
        packed_json.clear();
        packed_json.extend_from_slice(b"[");
        for (i, b) in b64.iter().enumerate() {
            if i > 0 {
                packed_json.push(b',');
            }
            packed_json.extend_from_slice(b"{\"id\":0,\"vector\":\"");
            packed_json.extend_from_slice(b.as_bytes());
            packed_json.extend_from_slice(b"\"}");
        }
        packed_json.push(b']');
    });
    println!("  packed json bytes {}", packed_json.len());
    let rawblock: Vec<u8> = f16s.concat();
    let text: Vec<u8> = (0..rawblock.len() / 4)
        .flat_map(|i| {
            format!(
                "row {i} lorem ipsum dolor sit amet, consectetur {} ",
                i * 7919 % 1000
            )
            .into_bytes()
        })
        .collect();
    for (name, data) in [
        ("packed json (b64 f16)", &packed_json),
        ("raw f16 vector bytes", &rawblock),
        ("text", &text),
    ] {
        for level in [-3, -1, 1, 3] {
            let mut out = vec![];
            let t = ms(&format!("zstd {level:>2} on {name}"), || {
                out = zstd::bulk::compress(data, level).unwrap();
            });
            let _ = t;
            println!(
                "  -> {} -> {} bytes, ratio {:.3}",
                data.len(),
                out.len(),
                out.len() as f64 / data.len() as f64
            );
        }
    }
    // base64 only
    let _ = ms("base64 encode whole f16 block", || {
        STANDARD.encode(&rawblock)
    });
}
