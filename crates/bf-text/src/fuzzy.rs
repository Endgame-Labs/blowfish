//! Unicode substring edit distance, independent of tokenization and BM25.
use serde::{Deserialize, Serialize};

/// The allowed Levenshtein distance at a query length threshold.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditDistance {
    /// Minimum number of Unicode characters in the query.
    pub min_query_chars: usize,
    /// Maximum edits (zero, one, or two).
    pub distance: usize,
}
/// Fuzzy substring matching parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuzzyParams {
    /// Increasing query length thresholds.
    pub max_edit_distance: Vec<EditDistance>,
    /// Count case differences as edits (defaults to true).
    #[serde(default = "yes")]
    pub case_sensitive: bool,
}
fn yes() -> bool {
    true
}
impl FuzzyParams {
    /// Validate the thresholds needed for lossless trigram candidate narrowing.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_edit_distance.is_empty() {
            return Err("max_edit_distance must contain at least one threshold".into());
        }
        for (i, threshold) in self.max_edit_distance.iter().enumerate() {
            if threshold.distance > 2 || threshold.min_query_chars < 3 * (threshold.distance + 1) {
                return Err("min_query_chars must be at least 3 * (distance + 1), and distance must be between 0 and 2".into());
            }
            if i > 0 && threshold.min_query_chars <= self.max_edit_distance[i - 1].min_query_chars {
                return Err("min_query_chars thresholds must be strictly increasing".into());
            }
        }
        Ok(())
    }
    /// Select the last applicable threshold, counting characters before case folding.
    pub fn distance(&self, query: &str) -> Option<usize> {
        let length = query.chars().count();
        self.max_edit_distance
            .iter()
            .rev()
            .find(|t| length >= t.min_query_chars)
            .map(|t| t.distance)
    }
    /// Match any substring, counting each diacritic or case difference as one edit.
    pub fn matches(&self, text: &str, query: &str) -> bool {
        self.prepare(query).is_some_and(|q| q.matches(text))
    }
    /// Prepare `query` once, so that many texts can be checked without redoing the
    /// case folding and the bit masks. `None` when no threshold applies to the query.
    pub fn prepare(&self, query: &str) -> Option<PreparedFuzzy> {
        let limit = self.distance(query)?;
        let query = if self.case_sensitive {
            Prepared::new(query.chars())
        } else {
            Prepared::new(query.to_lowercase().chars())
        };
        let pieces = Pieces::new(&query, limit, self.case_sensitive);
        Some(PreparedFuzzy {
            limit,
            case_sensitive: self.case_sensitive,
            query,
            pieces,
        })
    }
}

/// A fuzzy query prepared for repeated matching (see [`FuzzyParams::prepare`]).
#[derive(Debug, Clone)]
pub struct PreparedFuzzy {
    limit: usize,
    case_sensitive: bool,
    query: Prepared,
    pieces: Option<Pieces>,
}
impl PreparedFuzzy {
    /// Whether some substring of `text` is within the edit limit of the query. Stops
    /// at the first position that qualifies.
    pub fn matches(&self, text: &str) -> bool {
        if text.is_ascii()
            && let Some(pieces) = &self.pieces
        {
            pieces.search(text.as_bytes(), self)
        } else if self.case_sensitive {
            self.query.scan(text.chars(), self.limit) <= self.limit
        } else if text.is_ascii() {
            // Identical to `str::to_lowercase` for ASCII, without the allocation.
            let folded = text.bytes().map(|b| char::from(b.to_ascii_lowercase()));
            self.query.scan(folded, self.limit) <= self.limit
        } else {
            self.query.scan(text.to_lowercase().chars(), self.limit) <= self.limit
        }
    }
}

/// The query cut into `limit + 1` pieces. A substring within `limit` edits of the
/// query keeps at least one piece unedited, so it contains that piece exactly. For
/// ASCII text, finding the pieces is far cheaper than running the bit-parallel scan
/// over every character, and the scan then only covers windows around the hits. It
/// is exact: windows contain every substring that could qualify.
#[derive(Debug, Clone)]
struct Pieces {
    /// The ASCII pieces as `(query offset in characters, bytes)`. A piece with a
    /// non-ASCII character cannot occur in ASCII text, so it is left out.
    pieces: Vec<(usize, Vec<u8>)>,
    /// Bit set over the first two bytes of each piece (both cases when folding).
    starts: Box<[u64; 256]>,
}
impl Pieces {
    fn new(query: &Prepared, limit: usize, case_sensitive: bool) -> Option<Pieces> {
        let (m, count) = (query.len, limit + 1);
        if m < 2 * count {
            return None;
        }
        let chars = query.chars.as_slice();
        let mut out = Pieces {
            pieces: vec![],
            starts: Box::new([0; 256]),
        };
        for i in 0..count {
            let (from, to) = (m * i / count, m * (i + 1) / count);
            let piece = &chars[from..to];
            if !piece.iter().all(char::is_ascii) {
                continue;
            }
            let bytes: Vec<u8> = piece.iter().map(|&c| c as u8).collect();
            let cases = |b: u8| -> Vec<u8> {
                if case_sensitive {
                    vec![b]
                } else {
                    vec![b.to_ascii_lowercase(), b.to_ascii_uppercase()]
                }
            };
            for a in cases(bytes[0]) {
                for b in cases(bytes[1]) {
                    let bit = usize::from(a) << 7 | usize::from(b);
                    out.starts[bit / 64] |= 1 << (bit % 64);
                }
            }
            out.pieces.push((from, bytes));
        }
        Some(out)
    }
    fn search(&self, text: &[u8], fuzzy: &PreparedFuzzy) -> bool {
        let (m, k) = (fuzzy.query.len, fuzzy.limit);
        let verify = |from: usize, to: usize| {
            let window = text[from..to].iter().map(|&b| {
                char::from(if fuzzy.case_sensitive {
                    b
                } else {
                    b.to_ascii_lowercase()
                })
            });
            fuzzy.query.scan(window, k) <= k
        };
        let mut pending: Option<(usize, usize)> = None;
        for p in 0..text.len().saturating_sub(1) {
            let bit = usize::from(text[p]) << 7 | usize::from(text[p + 1]);
            if self.starts[bit / 64] >> (bit % 64) & 1 == 0 {
                continue;
            }
            for (offset, piece) in &self.pieces {
                let Some(found) = text.get(p..p + piece.len()) else {
                    continue;
                };
                let same = if fuzzy.case_sensitive {
                    found == piece.as_slice()
                } else {
                    found.eq_ignore_ascii_case(piece)
                };
                if !same {
                    continue;
                }
                // Inside a qualifying substring, the piece sits within `k` of its
                // position in the query.
                let from = p.saturating_sub(offset + k);
                let to = (p + (m - offset) + k).min(text.len());
                pending = match pending {
                    Some((start, end)) if from <= end => Some((start.min(from), end.max(to))),
                    Some((start, end)) => {
                        if verify(start, end) {
                            return true;
                        }
                        Some((from, to))
                    }
                    None => Some((from, to)),
                };
            }
        }
        pending.is_some_and(|(start, end)| verify(start, end))
    }
}

/// The query's per-character position masks for bit-parallel matching (Myers 1999,
/// in Hyyrö's blocked form for queries over 64 characters). Block `b` holds query
/// positions `64b..64b + 64`; a text character's mask is the positions where the
/// query has that character. The search starts free at every text position, so the
/// top row's carry is always zero.
#[derive(Debug, Clone)]
struct Prepared {
    /// The query's characters.
    chars: Vec<char>,
    /// Query length in characters.
    len: usize,
    blocks: usize,
    /// Mask row per ASCII character (1-based; 0 is the all-zero row).
    ascii: [u16; 128],
    /// Mask rows of non-ASCII query characters, sorted by character.
    other: Vec<(char, u16)>,
    /// `(distinct characters + 1) * blocks` masks; the first row is all zero.
    masks: Vec<u64>,
}
impl Prepared {
    fn new(query: impl Iterator<Item = char>) -> Self {
        let query: Vec<char> = query.collect();
        let blocks = query.len().div_ceil(64);
        let mut prepared = Prepared {
            chars: query.clone(),
            len: query.len(),
            blocks,
            ascii: [0; 128],
            other: vec![],
            masks: vec![0; blocks],
        };
        for (i, &c) in query.iter().enumerate() {
            let row = match prepared.row(c) {
                0 => {
                    let row = (prepared.masks.len() / blocks.max(1)) as u16;
                    prepared.masks.resize(prepared.masks.len() + blocks, 0);
                    if c.is_ascii() {
                        prepared.ascii[c as usize] = row;
                    } else {
                        prepared.other.push((c, row));
                        prepared.other.sort_unstable();
                    }
                    row
                }
                row => row,
            };
            prepared.masks[row as usize * blocks + i / 64] |= 1 << (i % 64);
        }
        prepared
    }
    #[inline]
    fn row(&self, c: char) -> u16 {
        if c.is_ascii() {
            self.ascii[c as usize]
        } else {
            self.other
                .binary_search_by_key(&c, |(c, _)| *c)
                .map_or(0, |i| self.other[i].1)
        }
    }
    /// The smallest edit distance from the query to any substring of `text`, except
    /// that scanning stops early at the first distance within `stop_at`.
    fn scan(&self, text: impl Iterator<Item = char>, stop_at: usize) -> usize {
        match self.blocks {
            0 => 0,
            1 => self.scan_word(text, stop_at),
            _ => self.scan_blocks(text, stop_at),
        }
    }
    fn scan_word(&self, text: impl Iterator<Item = char>, stop_at: usize) -> usize {
        let last = 1u64 << (self.len - 1);
        let (mut pv, mut mv) = (!0u64, 0u64);
        let mut score = self.len;
        let mut best = score;
        for c in text {
            let eq = self.masks[self.row(c) as usize];
            let xv = eq | mv;
            let xh = (((eq & pv).wrapping_add(pv)) ^ pv) | eq;
            let mut ph = mv | !(xh | pv);
            let mut mh = pv & xh;
            if ph & last != 0 {
                score += 1;
            } else if mh & last != 0 {
                score -= 1;
                if score < best {
                    best = score;
                    if best <= stop_at {
                        return best;
                    }
                }
            }
            ph <<= 1;
            mh <<= 1;
            pv = mh | !(xv | ph);
            mv = ph & xv;
        }
        best
    }
    fn scan_blocks(&self, text: impl Iterator<Item = char>, stop_at: usize) -> usize {
        let blocks = self.blocks;
        let last = 1u64 << ((self.len - 1) % 64);
        let (mut stack_pv, mut stack_mv) = ([!0u64; 4], [0u64; 4]);
        let (mut heap_pv, mut heap_mv);
        let (pv, mv): (&mut [u64], &mut [u64]) = if blocks <= 4 {
            (&mut stack_pv[..blocks], &mut stack_mv[..blocks])
        } else {
            heap_pv = vec![!0u64; blocks];
            heap_mv = vec![0u64; blocks];
            (&mut heap_pv, &mut heap_mv)
        };
        let mut score = self.len;
        let mut best = score;
        for c in text {
            let row = &self.masks[self.row(c) as usize * blocks..][..blocks];
            let mut carry = 0i8;
            for b in 0..blocks {
                let high = if b + 1 == blocks { last } else { 1 << 63 };
                let (p, m) = (pv[b], mv[b]);
                let mut eq = row[b];
                let xv = eq | m;
                if carry < 0 {
                    eq |= 1;
                }
                let xh = (((eq & p).wrapping_add(p)) ^ p) | eq;
                let mut ph = m | !(xh | p);
                let mut mh = p & xh;
                let out = i8::from(ph & high != 0) - i8::from(mh & high != 0);
                ph <<= 1;
                mh <<= 1;
                if carry < 0 {
                    mh |= 1;
                } else if carry > 0 {
                    ph |= 1;
                }
                pv[b] = mh | !(xv | ph);
                mv[b] = ph & xv;
                carry = out;
            }
            score = score.wrapping_add_signed(isize::from(carry));
            if score < best {
                best = score;
                if best <= stop_at {
                    return best;
                }
            }
        }
        best
    }
}
/// Minimum Levenshtein distance from `query` to any substring of `text`.
///
/// Distances count Unicode scalar values, and do not normalize diacritics. The
/// empty prefix in every text position makes the alignment free at both ends.
pub fn substring_distance(text: &str, query: &str) -> usize {
    // Scanning stops at distance 0, which is also the minimum.
    Prepared::new(query.chars()).scan(text.chars(), 0)
}

/// Nonoverlapping best substring alignments, in original UTF-8 byte offsets.
/// Overlapping alignments prefer fewer edits, then the longest matching span.
pub fn substring_matches(
    text: &str,
    query: &str,
    limit: usize,
    case_sensitive: bool,
) -> Vec<std::ops::Range<usize>> {
    let query = if case_sensitive {
        query.to_owned()
    } else {
        query.to_lowercase()
    };
    let query: Vec<_> = query.chars().collect();
    if query.is_empty() {
        return vec![];
    }
    let mut previous: Vec<_> = (0..=query.len()).map(|j| (j, 0)).collect();
    let mut current = vec![(0, 0); query.len() + 1];
    let mut found = vec![];
    for (start, ch) in text.char_indices() {
        let end = start + ch.len_utf8();
        let folded = if case_sensitive {
            ch.to_string()
        } else {
            ch.to_lowercase().collect::<String>()
        };
        for ch in folded.chars() {
            current[0] = (0, end);
            for (j, q) in query.iter().enumerate() {
                let mut choices = [
                    (previous[j].0 + usize::from(ch != *q), previous[j].1),
                    (previous[j + 1].0 + 1, previous[j + 1].1),
                    (current[j].0 + 1, current[j].1),
                ];
                choices.sort_unstable();
                current[j + 1] = choices[0];
            }
            let (distance, start) = current[query.len()];
            if distance <= limit && start < end {
                found.push((start..end, distance));
            }
            std::mem::swap(&mut previous, &mut current);
        }
    }
    found.sort_by_key(|(r, d)| (*d, std::cmp::Reverse(r.len()), r.start));
    // Accepted intervals are disjoint. Only the neighboring intervals can overlap
    // a candidate; a full scan here becomes quadratic on repeated matching text.
    let mut out = std::collections::BTreeMap::<usize, usize>::new();
    for (range, _) in found {
        let overlaps_left = out
            .range(..=range.start)
            .next_back()
            .is_some_and(|(_, end)| *end > range.start);
        let overlaps_right = out
            .range(range.start..)
            .next()
            .is_some_and(|(start, _)| *start < range.end);
        if !overlaps_left && !overlaps_right {
            out.insert(range.start, range.end);
        }
    }
    out.into_iter().map(|(start, end)| start..end).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The dynamic-programming verifier this module used before the bit-parallel one,
    /// kept as the oracle for the equivalence tests.
    fn reference_distance(text: &str, query: &str) -> usize {
        let query: Vec<char> = query.chars().collect();
        let mut previous: Vec<usize> = (0..=query.len()).collect();
        let mut current = vec![0; query.len() + 1];
        let mut best = query.len();
        for ch in text.chars() {
            current[0] = 0;
            for (j, q) in query.iter().enumerate() {
                current[j + 1] = (previous[j] + usize::from(ch != *q))
                    .min(previous[j + 1] + 1)
                    .min(current[j] + 1);
            }
            best = best.min(current[query.len()]);
            std::mem::swap(&mut previous, &mut current);
        }
        best
    }
    fn reference_matches(p: &FuzzyParams, text: &str, query: &str) -> bool {
        let Some(limit) = p.distance(query) else {
            return false;
        };
        if p.case_sensitive {
            reference_distance(text, query) <= limit
        } else {
            reference_distance(&text.to_lowercase(), &query.to_lowercase()) <= limit
        }
    }
    fn params(case_sensitive: bool) -> FuzzyParams {
        FuzzyParams {
            max_edit_distance: vec![
                EditDistance {
                    min_query_chars: 3,
                    distance: 0,
                },
                EditDistance {
                    min_query_chars: 6,
                    distance: 1,
                },
                EditDistance {
                    min_query_chars: 9,
                    distance: 2,
                },
            ],
            case_sensitive,
        }
    }
    /// Characters that exercise case folding (`Σ`, `İ`, `ß`), combining marks, and
    /// four-byte scalars, over a tiny alphabet so alignments collide often.
    fn text_strategy(max: usize) -> impl Strategy<Value = String> {
        let alphabet = prop::sample::select(vec![
            'a', 'b', 'A', 'B', 'c', ' ', 'é', 'e', '\u{301}', 'Σ', 'σ', 'ς', 'İ', 'ß', '🐡', 'x',
        ]);
        prop::collection::vec(alphabet, 0..max).prop_map(|c| c.into_iter().collect())
    }
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(4000))]
        #[test]
        fn distance_equals_dp(text in text_strategy(80), query in text_strategy(20)) {
            prop_assert_eq!(substring_distance(&text, &query), reference_distance(&text, &query));
        }
        #[test]
        fn long_queries_equal_dp(
            text in text_strategy(400),
            query in prop::collection::vec(prop::sample::select(vec!['a', 'b', 'c', 'é', '🐡']), 55..200)
                .prop_map(|c| c.into_iter().collect::<String>()),
            cut in 0usize..200,
        ) {
            // Plant a mangled copy of the query in the text, so the distance is small.
            let prefix: String = query.chars().take(cut).collect();
            let planted = format!("{text}{prefix}{text}");
            for t in [&text, &planted, &query] {
                prop_assert_eq!(substring_distance(t, &query), reference_distance(t, &query));
                for sensitive in [false, true] {
                    let p = params(sensitive);
                    prop_assert_eq!(p.matches(t, &query), reference_matches(&p, t, &query));
                }
            }
        }
        #[test]
        fn matches_equal_dp(text in text_strategy(80), query in text_strategy(14), sensitive: bool) {
            let p = params(sensitive);
            prop_assert_eq!(p.matches(&text, &query), reference_matches(&p, &text, &query));
            let planted = format!("{text}{query}");
            prop_assert_eq!(p.matches(&planted, &query), reference_matches(&p, &planted, &query));
        }
    }
    fn ascii(max: usize) -> impl Strategy<Value = String> {
        prop::collection::vec(
            prop::sample::select(vec!['a', 'b', 'c', 'A', 'B', 'C', ' ', 'd']),
            0..max,
        )
        .prop_map(|c| c.into_iter().collect())
    }
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(6000))]
        /// ASCII text takes the piece-search path: plant a query with up to four
        /// random edits and padding, in mixed case, and compare with the DP.
        #[test]
        fn piece_search_equals_dp(
            query in ascii(150),
            pad_a in ascii(60),
            pad_b in ascii(60),
            edits in prop::collection::vec((0usize..400, 0u8..3, prop::sample::select(vec!['a', 'C', 'z', '🐡', 'é'])), 0..5),
            upper: bool,
            sensitive: bool,
        ) {
            let mut planted: Vec<char> = query.chars().collect();
            for (at, kind, c) in edits {
                let at = at % (planted.len() + 1);
                match kind {
                    0 if at < planted.len() => { planted.remove(at); }
                    1 if at < planted.len() => planted[at] = c,
                    _ => planted.insert(at, c),
                }
            }
            let mut text = format!("{pad_a}{}{pad_b}", planted.into_iter().collect::<String>());
            if upper {
                text = text.to_uppercase();
            }
            let p = params(sensitive);
            prop_assert_eq!(p.matches(&text, &query), reference_matches(&p, &text, &query));
        }
    }
    #[test]
    fn block_boundaries_and_adversarial_inputs() {
        for len in [1usize, 2, 63, 64, 65, 127, 128, 129, 192, 193] {
            let query: String = (0..len).map(|i| ['a', 'b', 'c'][i * 7 % 3]).collect();
            let mut texts = vec![
                String::new(),
                query.clone(),
                query.to_uppercase(),
                "a".repeat(len * 3),
                "z".repeat(len * 3),
                format!("zz{query}zz"),
                format!("{}{}", &query[..len / 2], &query[len / 2 + 1..]),
                format!("{}Q{}", &query[..len / 2], &query[len / 2..]),
                format!("{}Q{}", &query[..len / 2], &query[len / 2 + 1..]),
                query.repeat(3),
            ];
            texts.push(texts[3].clone() + &query);
            for text in &texts {
                assert_eq!(
                    substring_distance(text, &query),
                    reference_distance(text, &query),
                    "len {len}"
                );
            }
        }
        assert_eq!(substring_distance("", ""), 0);
        assert_eq!(substring_distance("abc", ""), 0);
        assert_eq!(substring_distance("", "abc"), 3);
    }
    #[test]
    fn repeated_highlight_matches_keep_disjoint_offsets() {
        let text = "🐡 ".repeat(10000);
        let ranges = substring_matches(&text, "🐡", 0, true);
        assert_eq!(ranges.len(), 10000);
        for (i, range) in ranges.iter().enumerate() {
            assert_eq!(*range, i * 5..i * 5 + 4);
        }
    }
    #[test]
    fn edits_substrings_and_unicode() {
        for (text, query, distance) in [
            ("prefix turbopuffer suffix", "turbopufer", 1),
            ("prefix turbopuffer suffix", "turboppuffer", 1),
            ("túrbopuffer", "turbopuffer", 1),
            ("Túrbopuffer", "turbopuffer", 2),
            ("abc", "", 0),
            ("", "abc", 3),
            ("ab", "ba", 1),
            ("🦊🐡🦊", "🐡", 0),
        ] {
            assert_eq!(substring_distance(text, query), distance, "{text}: {query}");
        }
        let p = FuzzyParams {
            max_edit_distance: vec![EditDistance {
                min_query_chars: 6,
                distance: 1,
            }],
            case_sensitive: false,
        };
        assert!(p.matches("xx TURBOPUFFER xx", "turbopufer"));
        assert!(!p.matches("turbo", "turbo"));
        assert!(p.validate().is_ok());
    }
}
