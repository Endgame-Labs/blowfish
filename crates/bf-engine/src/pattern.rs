//! Conservative trigram candidates followed by the reference filter evaluator.
use bf_types::{ApiError, Document, Filter, FilterOp, Id, Schema};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Trigrams {
    sensitive: BTreeMap<String, RoaringBitmap>,
    folded: BTreeMap<String, RoaringBitmap>,
}
/// A cursor over the JSON this module writes: compact, with each Roaring bitmap as an array of
/// its serialized bytes. serde's generic path decodes those arrays one number at a time, about
/// 6 ns per byte of file, which is most of a cold fuzzy query once the index has 40,000 rows.
struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn eat(&mut self, token: &[u8]) -> Option<()> {
        self.0 = self.0.strip_prefix(token)?;
        Some(())
    }
    /// A JSON string. Escapes (a trigram of `"`, `\`, or a control character) are rare, so
    /// those few go through serde.
    fn key(&mut self) -> Option<String> {
        self.eat(b"\"")?;
        let mut end = 0;
        let mut escaped = false;
        loop {
            match *self.0.get(end)? {
                b'"' => break,
                b'\\' => {
                    escaped = true;
                    end += 2;
                }
                _ => end += 1,
            }
        }
        let text = &self.0[..end];
        self.0 = &self.0[end + 1..];
        if escaped {
            serde_json::from_slice(&[b"\"", text, b"\""].concat()).ok()
        } else {
            std::str::from_utf8(text).ok().map(str::to_owned)
        }
    }
    fn bitmap(&mut self) -> Option<RoaringBitmap> {
        self.eat(b"[")?;
        let mut bytes = Vec::new();
        loop {
            let (mut value, mut digits) = (0u32, 0);
            while let Some(&b @ b'0'..=b'9') = self.0.first() {
                value = value * 10 + u32::from(b - b'0');
                digits += 1;
                if digits > 3 || value > 255 {
                    return None;
                }
                self.0 = &self.0[1..];
            }
            if digits == 0 {
                return None;
            }
            bytes.push(value as u8);
            match self.0.split_first()? {
                (b',', rest) => self.0 = rest,
                (b']', rest) => {
                    self.0 = rest;
                    break;
                }
                _ => return None,
            }
        }
        RoaringBitmap::deserialize_from(&*bytes).ok()
    }
    fn map(&mut self) -> Option<BTreeMap<String, RoaringBitmap>> {
        self.eat(b"{")?;
        let mut out = BTreeMap::new();
        if self.0.first() == Some(&b'}') {
            self.0 = &self.0[1..];
            return Some(out);
        }
        loop {
            let key = self.key()?;
            self.eat(b":")?;
            let bitmap = self.bitmap()?;
            out.insert(key, bitmap);
            match self.0.split_first()? {
                (b',', rest) => self.0 = rest,
                (b'}', rest) => {
                    self.0 = rest;
                    return Some(out);
                }
                _ => return None,
            }
        }
    }
}
fn grams(text: &str) -> Vec<String> {
    text.chars()
        .collect::<Vec<_>>()
        .windows(3)
        .map(|w| w.iter().collect())
        .collect()
}
impl Trigrams {
    /// Decode a stored index: the direct reader for the exact bytes `serde_json::to_vec` writes
    /// for it, and serde for any other valid JSON (spacing).
    pub fn decode(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        match Self::decode_direct(bytes) {
            Some(index) => Ok(index),
            None => serde_json::from_slice(bytes),
        }
    }
    fn decode_direct(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader(bytes);
        r.eat(b"{\"sensitive\":")?;
        let sensitive = r.map()?;
        r.eat(b",\"folded\":")?;
        let folded = r.map()?;
        r.eat(b"}")?;
        r.0.is_empty().then_some(Self { sensitive, folded })
    }
    /// Heap bytes the decoded index holds, so the decoded cache charges it at its real size and
    /// not at a multiple of the file (the file is JSON, about three times the decoded size).
    /// Each entry is a key `String`, a bitmap handle, and its `BTreeMap` slot (nodes average two
    /// thirds full, so a slot costs 1.5 times its fields); a bitmap's containers are about its
    /// serialized size, and the allocator rounds each block up to its size class (an eighth).
    pub fn resident_bytes(&self) -> u64 {
        const SLOT: u64 =
            (std::mem::size_of::<String>() + std::mem::size_of::<RoaringBitmap>()) as u64 * 3 / 2;
        [&self.sensitive, &self.folded]
            .into_iter()
            .flatten()
            .map(|(k, v)| {
                SLOT + (k.capacity() as u64).next_multiple_of(16)
                    + (v.serialized_size() as u64).next_multiple_of(16) * 9 / 8
            })
            .sum()
    }
    pub fn build<D: std::borrow::Borrow<Document>>(docs: &BTreeMap<Id, D>, name: &str) -> Self {
        let mut out = Self::default();
        for (row, doc) in docs.values().enumerate() {
            let Some(value) = doc.borrow().get(name) else {
                continue;
            };
            let strings: Vec<_> = if let Some(s) = value.as_str() {
                vec![s]
            } else {
                value
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str())
                    .collect()
            };
            for s in strings {
                for gram in grams(s) {
                    out.sensitive.entry(gram).or_default().insert(row as u32);
                }
                for gram in grams(&s.to_lowercase()) {
                    out.folded.entry(gram).or_default().insert(row as u32);
                }
            }
        }
        out
    }
    pub fn candidates(&self, f: &Filter, live: &RoaringBitmap) -> Result<RoaringBitmap, ApiError> {
        let Filter::Compare {
            op, value, params, ..
        } = f
        else {
            return Ok(live.clone());
        };
        if *op != FilterOp::Fuzzy {
            let text = value.as_str().expect("validated pattern");
            let pattern = if *op == FilterOp::Regex {
                text.to_owned()
            } else {
                globset::GlobBuilder::new(text)
                    .case_insensitive(matches!(op, FilterOp::IGlob | FilterOp::NotIGlob))
                    .build()
                    .map_err(|_| ApiError::bad("invalid glob pattern"))?
                    .regex()
                    .to_owned()
            };
            let hir = regex_syntax::ParserBuilder::new()
                .utf8(false)
                .build()
                .parse(&pattern)
                .map_err(|_| ApiError::bad("invalid regular expression"))?;
            return Ok(regex_candidates(&hir, &self.sensitive, live));
        }
        let config = crate::filter::fuzzy_params(params.as_ref())?;
        let query = value.as_str().expect("validated fuzzy string");
        let Some(distance) = config.distance(query) else {
            return Ok(RoaringBitmap::new());
        };
        let folded;
        let (query, postings) = if config.case_sensitive {
            (query, &self.sensitive)
        } else {
            folded = query.to_lowercase();
            (folded.as_str(), &self.folded)
        };
        // Each edit destroys at most three query trigrams. Count occurrences,
        // including repeated grams, so repetition cannot introduce false negatives.
        let grams = grams(query);
        let required = grams.len().saturating_sub(3 * distance);
        if required == 0 {
            return Ok(live.clone());
        }
        let mut counts = BTreeMap::<u32, usize>::new();
        for gram in grams {
            if let Some(rows) = postings.get(&gram) {
                for row in rows & live {
                    *counts.entry(row).or_default() += 1;
                }
            }
        }
        Ok(counts
            .into_iter()
            .filter_map(|(row, count)| (count >= required).then_some(row))
            .collect())
    }
}
/// New index flags must be rebuilt before a query can rely on them.
pub(crate) fn ready(
    f: &Filter,
    schema: &Schema,
    segments: &[bf_wal::Segment],
) -> Result<(), ApiError> {
    match f {
        Filter::And(fs) | Filter::Or(fs) => {
            for f in fs {
                ready(f, schema, segments)?
            }
        }
        Filter::Not(f) => ready(f, schema, segments)?,
        Filter::Compare { attribute, op, .. } => {
            let setting = |cfg: &bf_types::AttributeSchema| match op {
                FilterOp::Fuzzy => cfg.fuzzy,
                FilterOp::Regex => cfg.regex,
                FilterOp::Glob | FilterOp::NotGlob | FilterOp::IGlob | FilterOp::NotIGlob => {
                    cfg.glob
                }
                _ => None,
            };
            if schema
                .get(attribute)
                .is_some_and(|cfg| setting(cfg) == Some(true))
                && segments.iter().any(|seg| {
                    seg.schema
                        .get(attribute)
                        .is_some_and(|cfg| setting(cfg) != Some(true))
                })
            {
                return Err(ApiError::new(
                    409,
                    format!("{op:?} index for '{attribute}' is still being built"),
                ));
            }
        }
    }
    Ok(())
}
// Extract only mandatory literals. Optional branches contribute the full live
// set; alternations union candidates, and concatenations intersect them. Every
// candidate is verified with the original regex/glob matcher before returning.
fn regex_candidates(
    hir: &regex_syntax::hir::Hir,
    postings: &BTreeMap<String, RoaringBitmap>,
    live: &RoaringBitmap,
) -> RoaringBitmap {
    use regex_syntax::hir::HirKind;
    if let Some(strings) = exact_strings(hir) {
        let mut out = RoaringBitmap::new();
        for text in strings {
            let mut rows = live.clone();
            for gram in grams(&text) {
                rows &= postings.get(&gram).cloned().unwrap_or_default();
            }
            out |= rows;
        }
        return out;
    }
    match hir.kind() {
        HirKind::Concat(xs) => xs
            .iter()
            .fold(live.clone(), |rows, x| regex_candidates(x, postings, &rows)),
        HirKind::Alternation(xs) => xs.iter().fold(RoaringBitmap::new(), |rows, x| {
            rows | regex_candidates(x, postings, live)
        }),
        HirKind::Capture(c) => regex_candidates(&c.sub, postings, live),
        HirKind::Repetition(r) if r.min > 0 => regex_candidates(&r.sub, postings, live),
        _ => live.clone(),
    }
}
fn exact_strings(hir: &regex_syntax::hir::Hir) -> Option<Vec<String>> {
    use regex_syntax::hir::{Class, HirKind};
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => Some(vec![String::new()]),
        HirKind::Literal(lit) => Some(vec![std::str::from_utf8(&lit.0).ok()?.to_owned()]),
        HirKind::Class(Class::Unicode(class)) => {
            let mut values = vec![];
            for range in class.iter() {
                if range.end() as u32 - range.start() as u32 > 16 {
                    return None;
                }
                for ch in range.start()..=range.end() {
                    values.push(ch.to_string());
                }
                if values.len() > 16 {
                    return None;
                }
            }
            Some(values)
        }
        HirKind::Capture(c) => exact_strings(&c.sub),
        HirKind::Concat(xs) => {
            let mut values = vec![String::new()];
            for x in xs {
                let part = exact_strings(x)?;
                if values.len().checked_mul(part.len())? > 4096 {
                    return None;
                }
                values = values
                    .iter()
                    .flat_map(|a| part.iter().map(move |b| format!("{a}{b}")))
                    .collect();
            }
            Some(values)
        }
        HirKind::Alternation(xs) => {
            let mut values = vec![];
            for x in xs {
                values.extend(exact_strings(x)?);
                if values.len() > 4096 {
                    return None;
                }
            }
            Some(values)
        }
        _ => None,
    }
}

fn score_clauses<'a>(rank: &'a bf_types::RankBy, out: &mut Vec<&'a bf_types::RankBy>) {
    use bf_types::RankBy;
    match rank {
        RankBy::Filter(_) => out.push(rank),
        RankBy::Sum(xs) | RankBy::Max(xs) => {
            for x in xs {
                score_clauses(x, out)
            }
        }
        RankBy::Product { expr, .. }
        | RankBy::Saturate { expr, .. }
        | RankBy::Decay { expr, .. }
        | RankBy::Dist { expr, .. } => score_clauses(expr, out),
        _ => {}
    }
}
pub(crate) async fn segment_scores(
    store: &bf_storage::Storage,
    seg: &bf_wal::Segment,
    rank: Option<&bf_types::RankBy>,
    allowed: &RoaringBitmap,
    out: &mut crate::NamespaceState,
) -> Result<Option<RoaringBitmap>, ApiError> {
    let mut clauses = vec![];
    if let Some(rank) = rank {
        score_clauses(rank, &mut clauses)
    }
    if clauses.is_empty() {
        return Ok(None);
    }
    let ids = crate::segment::ids(store, seg).await?;
    let mut direct = None;
    for clause in clauses {
        let bf_types::RankBy::Filter(f) = clause else {
            unreachable!()
        };
        let rows = crate::segment::filter_rows(store, seg, f, &out.schema, allowed).await?;
        if rank == Some(clause) {
            direct = Some(rows.clone());
        }
        let scores = out
            .scores
            .entry(crate::indexed::rank_key(clause))
            .or_default();
        for row in rows {
            scores.insert(ids[row as usize].clone(), 1.0);
        }
    }
    Ok(direct)
}
pub(crate) fn tail_scores(
    rank: Option<&bf_types::RankBy>,
    docs: &imbl::OrdMap<Id, std::sync::Arc<Document>>,
    out: &mut crate::NamespaceState,
) -> Result<(), ApiError> {
    let mut clauses = vec![];
    if let Some(rank) = rank {
        score_clauses(rank, &mut clauses)
    }
    for clause in clauses {
        let bf_types::RankBy::Filter(f) = clause else {
            unreachable!()
        };
        let scores = out
            .scores
            .entry(crate::indexed::rank_key(clause))
            .or_default();
        for (id, doc) in docs {
            scores.insert(
                id.clone(),
                f64::from(u8::from(crate::filter::matches(
                    f,
                    Some(doc.as_ref()),
                    None,
                    &out.schema,
                )?)),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    /// The direct reader and serde decode the same bytes to the same index, and anything the
    /// direct reader does not recognize (extra spacing, damage) still goes through
    /// serde, with the same result or error.
    #[test]
    fn direct_decode_matches_serde() {
        let texts = [
            "say \"hello\" back\\slash tab\there\u{1}",
            "Ünïcödé 🐡 straße İstanbul",
            "plain ascii text with repeated repeated repeated words",
            "ab",
            "",
        ];
        let mut docs: BTreeMap<_, _> = texts
            .iter()
            .enumerate()
            .map(|(i, s)| {
                (
                    Id::Uint(i as u64),
                    Document::from_iter([("s".into(), json!(s))]),
                )
            })
            .collect();
        // A long list with dense, sparse, and run-length containers.
        for i in 0..70_000u64 {
            let s = if i % 7 == 0 { "dense run abc" } else { "xyz" };
            docs.insert(
                Id::Uint(100 + i),
                Document::from_iter([("s".into(), json!(s))]),
            );
        }
        let index = Trigrams::build(&docs, "s");
        let bytes = serde_json::to_vec(&index).unwrap();
        let same = |a: &Trigrams, b: &Trigrams| a.sensitive == b.sensitive && a.folded == b.folded;
        assert!(same(&Trigrams::decode_direct(&bytes).unwrap(), &index));
        let direct = Trigrams::decode(&bytes).unwrap();
        assert!(same(&direct, &index));
        assert!(same(&direct, &serde_json::from_slice(&bytes).unwrap()));
        // Escaped keys decode like the rest.
        assert!(direct.sensitive.contains_key("\"he") && direct.sensitive.contains_key("\\sl"));
        let pretty = serde_json::to_vec_pretty(&index).unwrap();
        assert!(same(&Trigrams::decode(&pretty).unwrap(), &index));
        let empty = serde_json::to_vec(&Trigrams::default()).unwrap();
        assert!(Trigrams::decode(&empty).unwrap().sensitive.is_empty());
        for damaged in [&bytes[..bytes.len() - 1], b"{}", b"[]", b""] {
            assert!(Trigrams::decode(damaged).is_err());
        }
        let mut bad = bytes.clone();
        let at = bad.iter().position(|&b| b == b'[').unwrap();
        bad[at + 1] = b'9'; // an out-of-range byte, or an invalid bitmap
        bad[at + 2] = b'9';
        bad[at + 3] = b'9';
        assert_eq!(
            Trigrams::decode(&bad).is_err(),
            serde_json::from_slice::<Trigrams>(&bad).is_err()
        );
    }
    #[test]
    fn trigram_narrowing_never_discards_edit_matches() {
        let query = "abc🐡abcéabc";
        let chars: Vec<_> = query.chars().collect();
        let mut strings = vec![query.to_owned(), query.to_uppercase()];
        for i in 0..chars.len() {
            let mut deleted = chars.clone();
            deleted.remove(i);
            strings.push(deleted.into_iter().collect());
            let mut replaced = chars.clone();
            replaced[i] = 'x';
            strings.push(replaced.into_iter().collect());
            let mut inserted = chars.clone();
            inserted.insert(i, 'z');
            strings.push(inserted.into_iter().collect());
        }
        let first = strings.clone();
        for s in first {
            for i in 0..s.chars().count() {
                let mut second: Vec<_> = s.chars().collect();
                second[i] = 'y';
                strings.push(second.into_iter().collect());
            }
        }
        let docs: BTreeMap<_, _> = strings
            .iter()
            .enumerate()
            .map(|(i, s)| {
                (
                    Id::Uint(i as u64),
                    Document::from_iter([("s".into(), json!(format!("prefix {s} suffix")))]),
                )
            })
            .collect();
        let index = Trigrams::build(&docs, "s");
        let live: RoaringBitmap = (0..docs.len() as u32).collect();
        for sensitive in [false, true] {
            let f = Filter::parse(json!(["s","Fuzzy",query,{"max_edit_distance":[{"min_query_chars":9,"distance":2}],"case_sensitive":sensitive}])).unwrap();
            let candidates = index.candidates(&f, &live).unwrap();
            let Filter::Compare { params, .. } = &f else {
                unreachable!()
            };
            let config = crate::filter::fuzzy_params(params.as_ref()).unwrap();
            for (i, doc) in docs.values().enumerate() {
                if config.matches(doc["s"].as_str().unwrap(), query) {
                    assert!(candidates.contains(i as u32), "lost {}", doc["s"]);
                }
            }
        }
    }
}
