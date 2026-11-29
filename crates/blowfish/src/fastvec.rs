//! A fast parse of the one big number array of a vector query: `["vector","ANN",[0.01,...]]`.
//!
//! `serde_json` (without `float_roundtrip`, as this workspace builds it) reads a JSON number as a
//! `u64` significand and a power of ten, then computes `significand as f64`, times or divided by
//! an exact power of ten. [`parse_numbers`] runs that same arithmetic on the same digits, so every
//! float it returns is bit-identical to the one `serde_json` returns, but without the
//! deserializer's per-byte peeking and the visitor's per-element enum. Any number it is not sure
//! of (more than 19 significant digits, a power of ten past 1e22, a leading zero, or an unusual
//! layout) makes it return `None`, and the caller parses the whole body the ordinary way.
use bf_types::{QueryRequest, RankBy};

/// Exact powers of ten, the same values `serde_json`'s table holds for 0 to 22.
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// The numbers of the JSON array that starts at `bytes[0] == b'['`, as `f64` bit-identical to
/// `serde_json`'s, and the length of the array's text (through its `]`).
pub(crate) fn parse_numbers(bytes: &[u8]) -> Option<(Vec<f32>, usize)> {
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let mut out = Vec::with_capacity(1024);
    let mut i = 1;
    loop {
        let negative = bytes.get(i) == Some(&b'-');
        i += usize::from(negative);
        let first = *bytes.get(i)?;
        let mut significand: u64;
        match first {
            b'0' => {
                significand = 0;
                i += 1;
                if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    return None;
                }
            }
            b'1'..=b'9' => {
                significand = u64::from(first - b'0');
                i += 1;
                while let Some(&c @ b'0'..=b'9') = bytes.get(i) {
                    significand = significand
                        .checked_mul(10)?
                        .checked_add(u64::from(c - b'0'))?;
                    i += 1;
                }
            }
            _ => return None,
        }
        let mut exponent: i32 = 0;
        let mut float = false;
        if bytes.get(i) == Some(&b'.') {
            float = true;
            i += 1;
            let begin = i;
            while let Some(&c @ b'0'..=b'9') = bytes.get(i) {
                significand = significand
                    .checked_mul(10)?
                    .checked_add(u64::from(c - b'0'))?;
                i += 1;
            }
            if i == begin {
                return None;
            }
            exponent = -((i - begin) as i32);
        }
        if matches!(bytes.get(i), Some(b'e' | b'E')) {
            float = true;
            i += 1;
            let positive = match bytes.get(i) {
                Some(b'+') => {
                    i += 1;
                    true
                }
                Some(b'-') => {
                    i += 1;
                    false
                }
                _ => true,
            };
            let begin = i;
            let mut e: i32 = 0;
            while let Some(&c @ b'0'..=b'9') = bytes.get(i) {
                e = e * 10 + i32::from(c - b'0');
                if e > 400 {
                    return None;
                }
                i += 1;
            }
            if i == begin {
                return None;
            }
            exponent += if positive { e } else { -e };
        }
        let value = if !float {
            // An integer token is a `u64` (or `i64`), read as `f64` by the `as` cast; `-0` is `-0.0`.
            significand as f64
        } else {
            let power = POW10.get(exponent.unsigned_abs() as usize)?;
            let f = significand as f64;
            if exponent >= 0 { f * power } else { f / power }
        };
        out.push(if negative { -value } else { value } as f32);
        while matches!(bytes.get(i), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            i += 1;
        }
        match bytes.get(i)? {
            b',' => {
                i += 1;
                while matches!(bytes.get(i), Some(b' ' | b'\n' | b'\r' | b'\t')) {
                    i += 1;
                }
            }
            b']' => return Some((out, i + 1)),
            _ => return None,
        }
    }
}

/// `serde_json::from_slice::<QueryRequest>(body)`, with the vector of an approximate or exact
/// vector tuple parsed by [`parse_numbers`]. The array is found as the text `"ANN",[` or
/// `"kNN",[` (exactly once in the body, which cannot occur inside a JSON string), replaced by
/// `[0]` for the ordinary parse, and put back only when the ordinary parse took that placeholder
/// as the request's own rank vector. Any other outcome parses the original body.
pub(crate) fn parse_query(body: &[u8]) -> serde_json::Result<QueryRequest> {
    if let Some(request) = fast_query(body) {
        return Ok(request);
    }
    serde_json::from_slice(body)
}

fn fast_query(body: &[u8]) -> Option<QueryRequest> {
    let at = unique(body, b"\"ANN\",[").or_else(|| unique(body, b"\"kNN\",["))?;
    let start = at + 6;
    let (floats, len) = parse_numbers(&body[start..])?;
    if floats.is_empty() || floats.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut patched = Vec::with_capacity(body.len() - len + 3);
    patched.extend_from_slice(&body[..start]);
    patched.extend_from_slice(b"[0]");
    patched.extend_from_slice(&body[start + len..]);
    let mut request: QueryRequest = serde_json::from_slice(&patched).ok()?;
    match &mut request.rank_by {
        Some(RankBy::Vector { vector, .. }) if vector.as_slice() == [0.0] => *vector = floats,
        _ => return None,
    }
    Some(request)
}

/// The offset of `needle` in `hay` when it occurs once in the whole of `hay` and the other
/// spelling (`"ANN"` or `"kNN"`) does not occur at all, else `None`.
fn unique(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let other: &[u8] = if needle[1] == b'A' { b"\"kNN\"" } else { b"\"ANN\"" };
    let find = |n: &[u8], from: usize| {
        hay.get(from..)?
            .windows(n.len())
            .position(|w| w == n)
            .map(|p| p + from)
    };
    let first = find(needle, 0)?;
    // Any second sign of a vector tuple, of either spelling, sends the body the ordinary way.
    let name = &needle[..5];
    (find(name, first + 1).is_none() && find(other, 0).is_none()).then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serde_floats(text: &str) -> Vec<f32> {
        serde_json::from_str::<Vec<f64>>(text)
            .unwrap()
            .into_iter()
            .map(|x| x as f32)
            .collect()
    }

    #[test]
    fn edge_floats_are_bit_identical_to_serde_json() {
        let text = "[1.0000000596046449,1.0000000596046448,0.99999994039535522,-0.0,0,-0,7,-3,\
                    0.1,0.30000000000000004,1e-5,2.5E+3,1.5e2,123456789012345678,\
                    0.00000000000000000001,18446744073709551615,\
                    0.012345679104328156,-0.6180339887498949, 42 ,\n 5]";
        let (got, len) = parse_numbers(text.as_bytes()).unwrap();
        assert_eq!(len, text.len());
        let want = serde_floats(text);
        let same: Vec<_> = got
            .iter()
            .zip(&want)
            .map(|(a, b)| a.to_bits() == b.to_bits())
            .collect();
        assert!(same.iter().all(|s| *s), "{same:?}\n{got:?}\n{want:?}");
    }

    #[test]
    fn random_f32_texts_match_serde_json() {
        let mut x = 0x2545F4914F6CDD1Du64;
        let mut text = String::from("[");
        for i in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let f = f32::from_bits((x >> 32) as u32);
            if !f.is_finite() {
                continue;
            }
            if i > 0 {
                text.push(',');
            }
            // The digits Python and the native driver write: the shortest text of the f64.
            text.push_str(&serde_json::to_string(&f64::from(f)).unwrap());
        }
        text.push(']');
        match parse_numbers(text.as_bytes()) {
            Some((got, _)) => {
                let want = serde_floats(&text);
                assert_eq!(got.len(), want.len());
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            None => {
                // Exponents past 1e22 decline; the test then checks the ones that do parse.
                let mut agreed = 0;
                for part in text[1..text.len() - 1].split(',') {
                    if let Some((got, _)) = parse_numbers(format!("[{part}]").as_bytes()) {
                        assert_eq!(got[0].to_bits(), serde_floats(&format!("[{part}]"))[0].to_bits());
                        agreed += 1;
                    }
                }
                assert!(agreed > 1000);
            }
        }
    }

    #[test]
    fn declined_shapes_return_none() {
        for text in ["[01]", "[1.]", "[.5]", "[1e]", "[+1]", "[1,]", "[1e999]", "[1e30]", "[1 2]", "[", "[99999999999999999999]", "[1e-45]"] {
            assert!(parse_numbers(text.as_bytes()).is_none(), "{text}");
        }
    }

    #[test]
    fn query_bodies_parse_like_the_ordinary_path() {
        let digits = (0..64).map(|i| format!("{}", f64::from(((i * 37) % 101) as f32 / 97.0 - 0.4))).collect::<Vec<_>>().join(",");
        let bodies = [
            format!(r#"{{"rank_by":["vector","ANN",[{digits}]],"top_k":10}}"#),
            format!(r#"{{"top_k":3,"rank_by":["vector","kNN",[{digits}]],"filters":["id","Gt",5]}}"#),
            format!(r#"{{"rank_by":["vector","ANN",[{digits}],"x"],"top_k":10}}"#),
            format!(r#"{{"rank_by":["vector","ANN",[{digits},"a"]],"top_k":10}}"#),
            format!(r#"{{"rank_by":["vector", "ANN", [{digits}]],"top_k":10}}"#),
            format!(r#"{{"rank_by":["vector","ANN",[1,2]],"filters":["name","Eq","\"ANN\",[7]"]}}"#),
            format!(r#"{{"rank_by":["vector","ANN",[0]],"top_k":10}}"#),
            r#"{"rank_by":["vector","ANN",[]]}"#.to_string(),
            r#"{"rank_by":["vector","ANN",[1,2"#.to_string(),
        ];
        for body in bodies {
            let fast = parse_query(body.as_bytes()).map(|r| serde_json::to_string(&r).unwrap());
            let slow = serde_json::from_slice::<QueryRequest>(body.as_bytes())
                .map(|r| serde_json::to_string(&r).unwrap());
            match (fast, slow) {
                (Ok(a), Ok(b)) => assert_eq!(a, b, "{body}"),
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string(), "{body}"),
                (a, b) => panic!("{body}: {a:?} vs {b:?}"),
            }
        }
    }
}
