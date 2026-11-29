//! Round TF2b: live heap and time of cold and warm token filters on one segment with many punctuated terms.
//! Usage: tf2b_memo [ROWS]   (builds in memory; prints heap bytes the reader holds and the memo charge, if the build has a hook)
use bf_text::{FtsParams, MemoryRangeRead, Query, SegmentBuilder, SegmentReader, Token, tokenize};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Count;
static LIVE: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LIVE.fetch_add(l.size(), Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Count = Count;

fn word(mut n: usize) -> String {
    let mut s = String::new();
    loop {
        s.push((b'a' + (n % 26) as u8) as char);
        n /= 26;
        if n == 0 {
            return s;
        }
    }
}

fn q(text: &str, prefix: bool) -> Query {
    Query::new(
        vec![Token {
            text: text.into(),
            position: 0,
            element: 0,
        }],
        prefix,
    )
}

fn main() {
    let rows: usize = std::env::args()
        .nth(1)
        .map_or(300_000, |s| s.parse().unwrap());
    let p = FtsParams::default();
    let mut b = SegmentBuilder::new(false);
    for row in 0..rows {
        // URL-like terms: a few very common subwords (com, www) and many rare ones.
        let t = format!(
            "www.{}.{}.com h{}.{} x{}-{}",
            word(row),
            word(row % 4999),
            row % 977,
            row % 13,
            row % 31,
            word(row % 211)
        );
        b.add_document(&tokenize(&t, &p)).unwrap();
    }
    let bytes = b.finish().unwrap();
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    println!(
        "rows {rows} bytes {} chunks {} dictionary {}",
        bytes.len(),
        header.chunks.len(),
        header.dictionary_chunks()
    );
    let source = Arc::new(MemoryRangeRead::from(bytes));
    let heap0 = LIVE.load(Relaxed);
    let reader = SegmentReader::open_with_header(source, &header).unwrap();
    let charge = Arc::new(AtomicUsize::new(0));
    let c2 = charge.clone();
    reader.set_memo_charge(1 << 20, Arc::new(move |b| c2.store(b as usize, Relaxed)));
    let open = LIVE.load(Relaxed);
    println!(
        "resident_bytes() {} heap after open {}",
        reader.resident_bytes(),
        open - heap0
    );
    let cases: Vec<(&str, bool)> = vec![
        ("com", false),
        ("www", false),
        ("h5", false),
        ("x7", true),
        ("a", true),
        ("b", true),
        ("c", true),
        ("zz", true),
    ];
    for (label, text, prefix) in cases.iter().map(|&(t, p)| ("case", t, p)) {
        let t = Instant::now();
        let n = futures::executor::block_on(reader.contains_all_tokens(&q(text, prefix)))
            .unwrap()
            .len();
        let cold = t.elapsed();
        let t = Instant::now();
        for _ in 0..5 {
            futures::executor::block_on(reader.contains_all_tokens(&q(text, prefix))).unwrap();
        }
        let warm = t.elapsed() / 5;
        println!(
            "{label} {text:>4} prefix={prefix:<5} rows {n:>7} first {cold:>10.2?} repeat {warm:>10.2?} heap {:>9} charge {}",
            LIVE.load(Relaxed) - open,
            charge.load(Relaxed)
        );
    }
}
