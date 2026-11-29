//! Round TF1: list every dictionary term of a text segment as `bundle<TAB>term<TAB>df<TAB>offset`
//! (offset is the term record's absolute address inside the segment bytes passed in).
//!
//! With `--bundles` it lists `bundle<TAB>first term<TAB>length` per dictionary bundle instead (formats 5 to 8).
//!
//! Usage: tf1_terms [--bundles] SEGMENT.bft  (a stored object with its leading header, or bare segment bytes)
use fst::Streamer;

fn main() {
    let bundles = std::env::args().any(|a| a == "--bundles");
    let path = std::env::args()
        .filter(|a| a != "--bundles")
        .nth(1)
        .expect("segment path");
    let mut bytes = std::fs::read(&path).unwrap();
    let header = match bf_text::text_header(&bytes) {
        Ok(Some(h)) => h,
        _ => {
            bytes.drain(..24);
            bf_text::text_header(&bytes).unwrap().unwrap()
        }
    };
    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let slim = u32::from_le_bytes(header.footer[8..12].try_into().unwrap()) >= 8;
    // Format 9 lists its subword chunks after the dictionary bundles.
    let dictionary = header.dictionary_chunks();
    if bundles {
        for (i, (first, _, len, _)) in header.chunks[..dictionary].iter().enumerate() {
            writeln!(out, "{i}\t{}\t{len}", String::from_utf8_lossy(first)).unwrap();
        }
        return;
    }
    for (i, (_, offset, len, _)) in header.chunks[..dictionary].iter().enumerate() {
        let blob = &bytes[*offset as usize..(*offset + *len as u64) as usize];
        let d = u32::from_le_bytes(blob[..4].try_into().unwrap()) as usize;
        let start = if slim { 16 } else { 8 };
        let map = fst::Map::new(&blob[start..start + d]).unwrap();
        let mut s = map.stream();
        while let Some((t, v)) = s.next() {
            writeln!(
                out,
                "{i}\t{}\t{}\t{}",
                String::from_utf8_lossy(t),
                v & ((1 << 28) - 1),
                v >> 28
            )
            .unwrap();
        }
    }
}
