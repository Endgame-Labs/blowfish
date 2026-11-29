//! Posting tails and variable-width term records. Format 7 records carry a size word, a CRC, and a
//! CRC per block. Format 8 ("slim") records live only inside checksummed dictionary bundles, so the
//! bundle's CRC covers them and the postings that follow them; only a long term's blocks (read by
//! range) and every position block (outside the bundle) keep a CRC.
use super::*;

pub(super) fn put_varint(out: &mut Vec<u8>, mut n: u32) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}
pub(super) fn varint(c: &mut Cursor<'_>) -> io::Result<u32> {
    let mut value = 0;
    for shift in (0..35).step_by(7) {
        let byte = c.take(1)?[0];
        if shift == 28 && byte > 15 {
            return Err(invalid("overflowing posting varint"));
        }
        value |= u32::from(byte & 127) << shift;
        if byte < 128 {
            if shift > 0 && byte == 0 {
                return Err(invalid("noncanonical posting varint"));
            }
            return Ok(value);
        }
    }
    Err(invalid("unterminated posting varint"))
}

pub(super) fn put_varint64(out: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}
pub(super) fn varint64(c: &mut Cursor<'_>) -> io::Result<u64> {
    let mut value = 0u64;
    for shift in (0..70).step_by(7) {
        let byte = c.take(1)?[0];
        if shift == 63 && byte > 1 {
            return Err(invalid("overflowing record varint"));
        }
        value |= u64::from(byte & 127) << shift;
        if byte < 128 {
            if shift > 0 && byte == 0 {
                return Err(invalid("noncanonical record varint"));
            }
            return Ok(value);
        }
    }
    Err(invalid("unterminated record varint"))
}

/// Encode only real postings in a partial block. The first row is in the record.
pub(super) fn encode_tail(postings: &[(u32, u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut previous = postings[0].0;
    for (i, &(row, tf)) in postings.iter().enumerate() {
        if i > 0 {
            put_varint(&mut out, row - previous);
        }
        put_varint(&mut out, tf);
        previous = row;
    }
    out
}

pub(super) fn decode_tail(bytes: &[u8], b: &BlockMeta) -> io::Result<Vec<(u32, u32)>> {
    if b.count == 0 || b.count as usize >= BLOCK {
        return Err(invalid("invalid partial posting count"));
    }
    let mut c = Cursor::new(bytes);
    let mut row = b.first;
    let mut out = Vec::with_capacity(b.count as usize);
    for i in 0..b.count {
        if i > 0 {
            let delta = varint(&mut c)?;
            if delta == 0 {
                return Err(invalid("duplicate posting row"));
            }
            row = row
                .checked_add(delta)
                .ok_or_else(|| invalid("posting row overflow"))?;
        }
        let tf = varint(&mut c)?;
        if row > b.last || tf == 0 || tf > b.max_tf {
            return Err(invalid("invalid partial posting"));
        }
        out.push((row, tf));
    }
    if c.at != bytes.len() || row != b.last {
        return Err(invalid("invalid partial posting frame"));
    }
    Ok(out)
}

pub(super) fn record_size(blocks: &[BlockMeta]) -> usize {
    24 + blocks
        .iter()
        .map(|b| {
            8 + [
                b.first,
                b.last - b.first,
                b.max_tf,
                b.min_length,
                b.size,
                b.positions_size,
            ]
            .into_iter()
            .map(|n| (32 - n.leading_zeros()).max(1).div_ceil(7) as usize)
            .sum::<usize>()
        })
        .sum::<usize>()
}

pub(super) fn encode_record(blocks: &[BlockMeta]) -> Vec<u8> {
    let mut out = Vec::new();
    put32(&mut out, 0); // total record bytes, including this word and the CRC
    put64(&mut out, blocks[0].offset);
    put64(&mut out, blocks[0].positions);
    for b in blocks {
        for n in [
            b.first,
            b.last - b.first,
            b.max_tf,
            b.min_length,
            b.size,
            b.positions_size,
        ] {
            put_varint(&mut out, n);
        }
        put32(&mut out, b.crc);
        put32(&mut out, b.positions_crc);
    }
    let size = out.len() as u32 + 4;
    out[..4].copy_from_slice(&size.to_le_bytes());
    let crc = crc32fast::hash(&out);
    put32(&mut out, crc);
    out
}

pub(super) fn decode_record(
    bytes: &[u8],
    df: u32,
    docs: u32,
    end: u64,
    positions: bool,
) -> io::Result<TermMeta> {
    let mut c = Cursor::new(bytes);
    let size = c.u32()? as usize;
    let count = (df as usize).div_ceil(BLOCK);
    // Each block consumes at least six varints and two CRCs. Check before allocating.
    if df == 0 || size < 24 || size > bytes.len() || count > (size - 24) / 14 {
        return Err(invalid("invalid compact term record size"));
    }
    verify(
        &bytes[..size - 4],
        u32::from_le_bytes(bytes[size - 4..size].try_into().unwrap()),
    )?;
    let mut c = Cursor::new(&bytes[4..size - 4]);
    let (mut offset, mut position) = (c.u64()?, c.u64()?);
    let mut blocks = Vec::with_capacity(count);
    let mut previous = None;
    for i in 0..count {
        let first = varint(&mut c)?;
        let last = first
            .checked_add(varint(&mut c)?)
            .ok_or_else(|| invalid("posting row overflow"))?;
        let b = BlockMeta {
            first,
            last,
            count: (df as usize - i * BLOCK).min(BLOCK) as u32,
            max_tf: varint(&mut c)?,
            min_length: varint(&mut c)?,
            offset,
            size: varint(&mut c)?,
            positions: position,
            positions_size: varint(&mut c)?,
            crc: c.u32()?,
            positions_crc: c.u32()?,
        };
        check_block(&b, docs, previous, end, positions)?;
        previous = Some(last);
        offset = offset
            .checked_add(u64::from(b.size))
            .ok_or_else(|| invalid("posting offset overflow"))?;
        position = position
            .checked_add(u64::from(b.positions_size))
            .ok_or_else(|| invalid("position offset overflow"))?;
        blocks.push(b);
    }
    if c.at != c.data.len() {
        return Err(invalid("trailing compact term metadata"));
    }
    Ok(TermMeta { df, blocks })
}

/// Format-8 record: the position offset as a varint from the bundle's base (when the segment has
/// positions), a long term's first posting offset, then per block `first`, `last - first`, `max_tf`,
/// `min_length`, `size`, and (with positions) `positions_size` and its CRC, plus a long term's block CRC.
/// A short term's posting offset is where its record ends, so it is not stored.
pub(super) fn encode_slim_record(blocks: &[BlockMeta], positions: bool, pos_base: u64) -> Vec<u8> {
    let long = blocks.len() > SMALL_BLOCKS;
    let mut out = Vec::new();
    if positions {
        put_varint64(&mut out, blocks[0].positions - pos_base);
    }
    if long {
        put_varint64(&mut out, blocks[0].offset);
    }
    for b in blocks {
        for n in [b.first, b.last - b.first, b.max_tf, b.min_length, b.size] {
            put_varint(&mut out, n);
        }
        if positions {
            put_varint(&mut out, b.positions_size);
            put32(&mut out, b.positions_crc);
        }
        if long {
            put32(&mut out, b.crc);
        }
    }
    out
}

/// Decode a format-8 record that starts at absolute offset `at` in a verified bundle; the bytes after
/// it are the term's short postings. Returns the term and the record's length.
pub(super) fn decode_slim_record(
    bytes: &[u8],
    at: u64,
    df: u32,
    docs: u32,
    end: u64,
    positions: bool,
    pos_base: u64,
) -> io::Result<(TermMeta, usize)> {
    let count = (df as usize).div_ceil(BLOCK);
    // Each block takes at least five varints.
    if df == 0 || count > bytes.len() / 5 {
        return Err(invalid("invalid slim term record size"));
    }
    let long = count > SMALL_BLOCKS;
    let mut c = Cursor::new(bytes);
    let mut position = if positions {
        pos_base
            .checked_add(varint64(&mut c)?)
            .ok_or_else(|| invalid("position offset overflow"))?
    } else {
        0
    };
    let mut offset = if long { varint64(&mut c)? } else { 0 };
    let mut blocks = Vec::with_capacity(count);
    for i in 0..count {
        let first = varint(&mut c)?;
        let last = first
            .checked_add(varint(&mut c)?)
            .ok_or_else(|| invalid("posting row overflow"))?;
        let mut b = BlockMeta {
            first,
            last,
            count: (df as usize - i * BLOCK).min(BLOCK) as u32,
            max_tf: varint(&mut c)?,
            min_length: varint(&mut c)?,
            offset: 0,
            size: varint(&mut c)?,
            positions: position,
            positions_size: 0,
            crc: 0,
            positions_crc: 0,
        };
        if positions {
            b.positions_size = varint(&mut c)?;
            b.positions_crc = c.u32()?;
        }
        if long {
            b.crc = c.u32()?;
        }
        position = position
            .checked_add(u64::from(b.positions_size))
            .ok_or_else(|| invalid("position offset overflow"))?;
        blocks.push(b);
    }
    let length = c.at;
    if !long {
        offset = at
            .checked_add(length as u64)
            .ok_or_else(|| invalid("posting offset overflow"))?;
    }
    let mut previous = None;
    for b in &mut blocks {
        b.offset = offset;
        check_block(b, docs, previous, end, positions)?;
        previous = Some(b.last);
        offset = offset
            .checked_add(u64::from(b.size))
            .ok_or_else(|| invalid("posting offset overflow"))?;
    }
    Ok((TermMeta { df, blocks }, length))
}

impl SegmentReader {
    /// Records are already in the checked dictionary bundle. Reading a size word
    /// from the backend first would introduce an unnecessary dependent read wave.
    pub(super) async fn compact_records(&self, handles: &[u64]) -> io::Result<Vec<Arc<TermMeta>>> {
        let Dictionary::Chunked { entries, .. } = &self.dictionary else {
            return Err(invalid("compact dictionary missing"));
        };
        let wanted = handles
            .iter()
            .map(|h| {
                entries
                    .partition_point(|e| e.offset <= h >> DF_BITS)
                    .checked_sub(1)
                    .ok_or_else(|| invalid("term outside dictionary"))
            })
            .collect::<io::Result<Vec<_>>>()?;
        // Keep owned bundle handles, so concurrent memo eviction cannot remove a
        // record while this query decodes it. Bound temporary retained payloads.
        let mut out = Vec::with_capacity(handles.len());
        for (handles, wanted) in handles.chunks(128).zip(wanted.chunks(128)) {
            let chunks = self.chunks(wanted).await?;
            for ((&h, &chunk), bundle) in handles.iter().zip(wanted).zip(chunks) {
                let bytes = &bundle.bytes;
                let offset = (h >> DF_BITS)
                    .checked_sub(entries[chunk].offset)
                    .ok_or_else(|| invalid("invalid term offset"))?;
                let record = bytes
                    .get(offset as usize..)
                    .ok_or_else(|| invalid("term outside bundle"))?;
                if self.slim {
                    let pos_base = u64::from_le_bytes(
                        bytes
                            .get(8..16)
                            .ok_or_else(|| invalid("short dictionary bundle"))?
                            .try_into()
                            .unwrap(),
                    );
                    let (meta, _) = decode_slim_record(
                        record,
                        h >> DF_BITS,
                        (h & DF_MASK) as u32,
                        self.docs,
                        self.postings_end,
                        self.positions,
                        pos_base,
                    )?;
                    // A short term's postings follow its record inside the checksummed bundle.
                    if meta.blocks.len() <= SMALL_BLOCKS
                        && meta.blocks.last().is_some_and(|b| {
                            b.offset + u64::from(b.size)
                                > entries[chunk].offset + bytes.len() as u64
                        })
                    {
                        return Err(invalid("short postings outside their bundle"));
                    }
                    out.push(Arc::new(meta));
                    continue;
                }
                out.push(Arc::new(decode_record(
                    record,
                    (h & DF_MASK) as u32,
                    self.docs,
                    self.postings_end,
                    self.positions,
                )?));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn partial_frames_preserve_actual_rows_and_frequencies(
            gaps in prop::collection::vec(1u32..10000,0..126),
            frequencies in prop::collection::vec(1u32..100000,127),
        ) {
            let mut row=7;
            let mut postings=vec![(row,frequencies[0])];
            for (i,gap) in gaps.into_iter().enumerate() {row+=gap;postings.push((row,frequencies[i+1]));}
            let bytes=encode_tail(&postings);
            let b=BlockMeta {first:7,last:row,count:postings.len() as u32,max_tf:100000,min_length:1,offset:0,size:bytes.len() as u32,crc:crc32fast::hash(&bytes),positions:0,positions_size:0,positions_crc:0};
            prop_assert_eq!(decode_tail(&bytes,&b).unwrap(),postings);
            let record=encode_record(std::slice::from_ref(&b));
            prop_assert_eq!(record.len(),record_size(std::slice::from_ref(&b)));
            let decoded=decode_record(&record,b.count,row+1,10000000,false).unwrap();
            prop_assert_eq!(decoded.blocks[0].size,b.size);
            for end in 0..record.len() {prop_assert!(decode_record(&record[..end],b.count,row+1,10000000,false).is_err());}
        }
    }

    #[test]
    fn format_six_upgrade_preserves_all_positions_and_score_bits() {
        for arrays in [false, true] {
            let mut builder = SegmentBuilder::new(true);
            builder.add_missing_document().unwrap();
            builder.add_document(&[]).unwrap();
            let p = FtsParams::default();
            for row in 0..9001 {
                let text = format!("common fish fish rare{}", row % 131);
                let tokens = if arrays {
                    crate::tokenize_array(&[text.as_str(), "fish water"], &p)
                } else {
                    crate::tokenize(&text, &p)
                };
                builder.add_document(&tokens).unwrap();
            }
            let old = bundle::format_six(builder.finish_colocated_impl(true).unwrap()).unwrap();
            assert_eq!(
                u32::from_le_bytes(
                    text_header(&old).unwrap().unwrap().footer[8..12]
                        .try_into()
                        .unwrap()
                ),
                6
            );
            let new = upgrade_segment(old.clone()).unwrap().unwrap();
            assert!(new.len() < old.len());
            assert!(text_header(&new).unwrap().unwrap().is_current());
            let a = block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(old)))).unwrap();
            let b = block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(new)))).unwrap();
            assert_eq!(a.doc_lengths(), b.doc_lengths());
            let stats = block_on(a.stats()).unwrap();
            assert_eq!(stats, block_on(b.stats()).unwrap());
            for ((_, ah), (_, bh)) in block_on(a.all_terms())
                .unwrap()
                .into_iter()
                .zip(block_on(b.all_terms()).unwrap())
            {
                let aa = block_on(a.load([ah])).unwrap().remove(&ah).unwrap();
                let bb = block_on(b.load([bh])).unwrap().remove(&bh).unwrap();
                for (x, y) in aa.blocks.iter().zip(&bb.blocks) {
                    assert_eq!(
                        block_on(a.postings(x, aa.df)).unwrap(),
                        block_on(b.postings(y, bb.df)).unwrap()
                    );
                    assert_eq!(
                        block_on(
                            a.source
                                .read(x.positions..x.positions + u64::from(x.positions_size))
                        )
                        .unwrap(),
                        block_on(
                            b.source
                                .read(y.positions..y.positions + u64::from(y.positions_size))
                        )
                        .unwrap()
                    );
                }
            }
            for text in ["common fish fish", "rare1 fish", "fish water", "absent"] {
                let q = Query::new(crate::tokenize(text, &p), false);
                assert_eq!(
                    block_on(a.search_prefetched(&q, &stats, &p, 1000, None)).unwrap(),
                    block_on(b.search_prefetched(&q, &stats, &p, 1000, None)).unwrap()
                );
                assert_eq!(
                    block_on(a.contains_token_sequence(&q)).unwrap(),
                    block_on(b.contains_token_sequence(&q)).unwrap()
                );
            }
        }
    }

    fn compare_segments(old: Vec<u8>, new: Vec<u8>, queries: &[&str], phrases: bool) {
        let p = FtsParams::default();
        let a = block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(old)))).unwrap();
        let b = block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(new)))).unwrap();
        assert_eq!(a.doc_lengths(), b.doc_lengths());
        let stats = block_on(a.stats()).unwrap();
        assert_eq!(stats, block_on(b.stats()).unwrap());
        for ((at, ah), (bt, bh)) in block_on(a.all_terms())
            .unwrap()
            .into_iter()
            .zip(block_on(b.all_terms()).unwrap())
        {
            assert_eq!(at, bt);
            let aa = block_on(a.load([ah])).unwrap().remove(&ah).unwrap();
            let bb = block_on(b.load([bh])).unwrap().remove(&bh).unwrap();
            assert_eq!(aa.df, bb.df);
            assert_eq!(aa.blocks.len(), bb.blocks.len());
            for (x, y) in aa.blocks.iter().zip(&bb.blocks) {
                assert_eq!(
                    (
                        x.first,
                        x.last,
                        x.count,
                        x.max_tf,
                        x.min_length,
                        x.size,
                        x.positions_size
                    ),
                    (
                        y.first,
                        y.last,
                        y.count,
                        y.max_tf,
                        y.min_length,
                        y.size,
                        y.positions_size
                    )
                );
                assert_eq!(x.positions_crc, y.positions_crc);
                assert_eq!(
                    block_on(a.postings(x, aa.df)).unwrap(),
                    block_on(b.postings(y, bb.df)).unwrap()
                );
                assert_eq!(
                    block_on(
                        a.source
                            .read(x.positions..x.positions + u64::from(x.positions_size))
                    )
                    .unwrap(),
                    block_on(
                        b.source
                            .read(y.positions..y.positions + u64::from(y.positions_size))
                    )
                    .unwrap()
                );
            }
        }
        for text in queries {
            let q = Query::new(crate::tokenize(text, &p), false);
            let (x, y) = (
                block_on(a.search_prefetched(&q, &stats, &p, 1000, None)).unwrap(),
                block_on(b.search_prefetched(&q, &stats, &p, 1000, None)).unwrap(),
            );
            assert_eq!(x.len(), y.len(), "{text}");
            for (x, y) in x.iter().zip(&y) {
                assert_eq!(
                    (x.row, x.score.to_bits()),
                    (y.row, y.score.to_bits()),
                    "{text}"
                );
            }
            if phrases {
                assert_eq!(
                    block_on(a.contains_token_sequence(&q)).unwrap(),
                    block_on(b.contains_token_sequence(&q)).unwrap(),
                    "{text}"
                );
            }
        }
    }

    const QUERIES: [&str; 9] = [
        "common",
        "quick brown fox",
        "fox jumps over",
        "w5 w17 rare3",
        "rare977 absent",
        "singleton again",
        "the quick brown fox sleeps again",
        "jumps over",
        "again",
    ];

    fn documents(count: usize) -> Vec<String> {
        // Must stay identical to `documents` in `examples/tf1_fixture.rs`.
        (0..count)
            .map(|row| {
                format!(
                    "common w{} w{} rare{} the quick brown fox {} {}",
                    row % 7,
                    row % 101,
                    row % 977,
                    if row % 3 == 0 { "jumps over" } else { "sleeps" },
                    if row % 1000 == 0 {
                        "singleton"
                    } else {
                        "again"
                    },
                )
            })
            .collect()
    }

    fn builder(count: usize, positions: bool) -> SegmentBuilder {
        let p = FtsParams::default();
        let mut b = SegmentBuilder::new(positions);
        for (row, text) in documents(count).iter().enumerate() {
            if row % 500 == 499 {
                b.add_missing_document().unwrap();
            } else {
                b.add_document(&crate::tokenize(text, &p)).unwrap();
            }
        }
        b
    }

    #[test]
    fn format_eight_matches_format_seven_bit_for_bit_and_is_smaller() {
        for positions in [true, false] {
            let old = bundle::format_seven(
                builder(6000, positions)
                    .finish_colocated_impl(true)
                    .unwrap(),
            )
            .unwrap();
            let new = bundle::format_eight(
                builder(6000, positions)
                    .finish_colocated_impl(true)
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                text_header(&old).unwrap().unwrap().footer[8..12],
                7u32.to_le_bytes()
            );
            assert_eq!(
                text_header(&new).unwrap().unwrap().footer[8..12],
                8u32.to_le_bytes()
            );
            assert!(text_header(&new).unwrap().unwrap().is_current());
            assert!(
                new.len() * 100 < old.len() * 90,
                "{} against {}",
                new.len(),
                old.len()
            );
            compare_segments(old, new, &QUERIES, positions);
        }
    }

    #[test]
    fn a_format_seven_segment_written_by_v0_1_86_still_reads() {
        let old = include_bytes!("../tests/fixtures/v7_segment.bft").to_vec();
        assert_eq!(
            text_header(&old).unwrap().unwrap().footer[8..12],
            7u32.to_le_bytes()
        );
        // Format 7 is read as written and passed through by the upgrade, and its answers match format 8.
        // So it must count as current: a layout the upgrade returns unchanged but reports as pending
        // is rewritten forever (v0.1.87 to v0.1.91).
        assert_eq!(upgrade_segment(old.clone()).unwrap().unwrap(), old);
        assert!(text_header(&old).unwrap().unwrap().is_current());
        compare_segments(old, builder(6000, true).finish().unwrap(), &QUERIES, true);
    }

    #[test]
    fn format_nine_is_format_eight_plus_a_subword_index_and_nothing_else_moves() {
        for positions in [true, false] {
            let eight = bundle::format_eight(
                builder(6000, positions)
                    .finish_colocated_impl(true)
                    .unwrap(),
            )
            .unwrap();
            let nine = builder(6000, positions).finish().unwrap();
            let (h8, h9) = (
                text_header(&eight).unwrap().unwrap(),
                text_header(&nine).unwrap().unwrap(),
            );
            assert_eq!(h9.footer[8..12], 9u32.to_le_bytes());
            assert!(h9.is_current());
            assert_eq!(h9.dictionary_chunks(), h8.chunks.len());
            assert_eq!(h9.chunks[..h8.chunks.len()], h8.chunks[..]);
            // Everything up to the lengths is the same bytes, so every handle and offset stands.
            let lengths = u64::from_le_bytes(h8.footer[32..40].try_into().unwrap()) as usize;
            assert_eq!(eight[..lengths], nine[..lengths]);
            // The upgrade passes format 9 through, and the conversion is one function.
            assert_eq!(upgrade_segment(nine.clone()).unwrap().unwrap(), nine);
            assert_eq!(subword::add(eight.clone()).unwrap(), nine);
            assert_eq!(subword::add(nine.clone()).unwrap(), nine);
            // Format 7 lays its records out differently, so it cannot take the index: it stays format 7.
            let seven =
                bundle::format_seven(builder(600, positions).finish_colocated_impl(true).unwrap())
                    .unwrap();
            assert!(subword::add(seven).is_err());
            compare_segments(eight, nine, &QUERIES, positions);
        }
    }

    #[test]
    fn no_flipped_byte_changes_a_format_eight_answer() {
        let p = FtsParams::default();
        let bytes = builder(700, true).finish().unwrap();
        let reference = block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(
            bytes.clone(),
        ))))
        .unwrap();
        let stats = block_on(reference.stats()).unwrap();
        let header = text_header(&bytes).unwrap().unwrap();
        let first_bundle = header.chunks[0].1 as usize;
        let last_bundle = header
            .chunks
            .last()
            .map(|c| (c.1 + u64::from(c.2)) as usize)
            .unwrap();
        let answer = |reader: &SegmentReader| -> io::Result<Vec<Vec<(u32, u32)>>> {
            let mut all = Vec::new();
            for text in QUERIES {
                let q = Query::new(crate::tokenize(text, &p), false);
                let hits = block_on(reader.search_prefetched(&q, &stats, &p, 100, None))?;
                all.push(hits.iter().map(|h| (h.row, h.score.to_bits())).collect());
                block_on(reader.contains_token_sequence(&q))?;
            }
            Ok(all)
        };
        let expected = answer(&reference).unwrap();
        let mut errors = 0;
        // Every 13th byte of the dictionary bundles (records, short postings, and FSTs), and every 97th
        // elsewhere (long postings, positions): a changed byte must fail the query or change nothing.
        for at in (0..bytes.len() - FOOTER).filter(|&i| {
            if (first_bundle..last_bundle).contains(&i) {
                i % 13 == 0
            } else {
                i % 97 == 0
            }
        }) {
            let mut bad = bytes.clone();
            bad[at] ^= 0x40;
            let outcome = block_on(SegmentReader::open(Arc::new(MemoryRangeRead::from(bad))))
                .and_then(|reader| answer(&reader));
            match outcome {
                Ok(got) => assert_eq!(
                    got, expected,
                    "byte {at} changed an answer without an error"
                ),
                Err(_) => errors += 1,
            }
        }
        assert!(errors > 50);
    }

    #[test]
    fn slim_records_reject_truncation_and_trailing_garbage() {
        let blocks: Vec<BlockMeta> = (0..3)
            .map(|i| BlockMeta {
                first: i * 1000,
                last: i * 1000 + 999,
                count: 128,
                max_tf: 9,
                min_length: 3,
                offset: 500,
                size: 600,
                crc: 0,
                positions: 70 + u64::from(i) * 40,
                positions_size: 40,
                positions_crc: 7,
            })
            .collect();
        let record = encode_slim_record(&blocks, true, 70);
        let (meta, length) =
            decode_slim_record(&record, 500, 384, 10_000, 100_000, true, 70).unwrap();
        assert_eq!(length, record.len());
        assert_eq!(meta.blocks[1].offset, 500 + record.len() as u64 + 600);
        assert_eq!(meta.blocks[2].positions, 150);
        for end in 0..record.len() {
            assert!(
                decode_slim_record(&record[..end], 500, 384, 10_000, 100_000, true, 70).is_err()
            );
        }
        // Postings or positions past the end of the payloads are rejected.
        assert!(decode_slim_record(&record, 500, 384, 10_000, 600, true, 70).is_err());
    }

    #[test]
    fn tail_decoder_rejects_overflow_truncation_duplicate_rows_and_trailing_bytes() {
        let b = BlockMeta {
            first: 0,
            last: 1,
            count: 2,
            max_tf: 10,
            min_length: 1,
            offset: 0,
            size: 3,
            crc: 0,
            positions: 0,
            positions_size: 0,
            positions_crc: 0,
        };
        assert_eq!(decode_tail(&[1, 1, 1], &b).unwrap(), vec![(0, 1), (1, 1)]);
        for bytes in [
            vec![],
            vec![1],
            vec![1, 0, 1],
            vec![1, 1, 0],
            vec![1, 1, 1, 0],
            vec![1, 128, 0, 1],
            vec![1, 255, 255, 255, 255, 16, 1],
        ] {
            assert!(decode_tail(&bytes, &b).is_err());
        }
        let mut record = encode_record(&[b]);
        record[5] ^= 1;
        assert!(decode_record(&record, 2, 2, 100, false).is_err());
    }
}
