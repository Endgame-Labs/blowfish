//! Round TF2: open a segment file and run one boolean token filter on it, printing the row count or the error.
//! Usage: tf2_read SEGMENT.bft TOKEN...
use bf_text::{MemoryRangeRead, Query, SegmentReader, Token};
use std::sync::Arc;
fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("segment path");
    let mut bytes = std::fs::read(&path).unwrap();
    if bf_text::text_header(&bytes).is_err() {
        bytes.drain(..24);
    }
    let header = bf_text::text_header(&bytes).unwrap().unwrap();
    println!(
        "version {:?} chunks {} dictionary {}",
        &header.footer[8..12],
        header.chunks.len(),
        header.dictionary_chunks()
    );
    let reader =
        SegmentReader::open_with_header(Arc::new(MemoryRangeRead::from(bytes)), &header).unwrap();
    for text in args {
        let q = Query::new(
            vec![Token {
                text: text.clone(),
                position: 0,
                element: 0,
            }],
            false,
        );
        println!(
            "{text}: all {:?}",
            futures::executor::block_on(reader.contains_all_tokens(&q)).map(|r| r.len())
        );
    }
}
