//! Estimate transient write allocations before materializing the write values.

use memchr::{memchr, memchr_iter, memmem, memrchr};
use serde::{
    Deserialize, Deserializer,
    de::{IgnoredAny, MapAccess, SeqAccess, Visitor},
};
use std::fmt;

/// ID-only columns peaked at about 945 bytes per row, and empty-array columns at
/// about 960, including expansion and commit. Allow 1,600 for the ID entry, the
/// initial map node, and per-row bookkeeping. See the SF7e allocation probe.
const MAP_BYTES: usize = 1_600;
/// Short-float attribute arrays peaked at about 63 bytes per element, including
/// row maps and input. Legacy small-int columns reached about 75 bytes per
/// element. Include headroom for temporary Vec growth.
const PACKED_VALUE_BYTES: usize = 80;
const LEGACY_VALUE_BYTES: usize = 96;
/// Wide v2 rows peaked at about 18.2 KB per row in SF7e, and wide legacy
/// upserts at 19.3 KB per row in SF7f. Allow 80 bytes per field for map nodes
/// and repeated field names, in addition to the row, slot, and input charges.
const FIELD_BYTES: usize = 80;
/// Columnar input pays for a value slot but has no field token for each expanded
/// row entry. The SF7f probe measured about 145 bytes per short-string cell for
/// v2 and about 251 for legacy, including values, keys, and input. Add 96 bytes
/// to the packed slot charge and 176 to the legacy charge for the expanded maps.
const COLUMN_ENTRY_BYTES: usize = 96;
const LEGACY_COLUMN_ENTRY_BYTES: usize = 176;
/// Increasing keys from 4 to 128 bytes added 3.6 live bytes per additional key
/// byte per row. Allow five copies for key allocation and serialization.
const COLUMN_KEY_COPIES: usize = 5;
/// Long string rows peaked at 4.96 times the input during preparation and WAL
/// encoding. Allow five copies beside the receive buffer. See the SF7e allocation probe.
const BYTES_BEYOND_BUFFER: usize = 5;

pub(super) fn working_set(body: &[u8], capacity: usize, legacy: bool) -> usize {
    // Use memchr's bulk counts for the conservative punctuation totals, including
    // occurrences in strings.
    let objects = memchr_iter(b'{', body).count();
    let slots = memchr_iter(b',', body).count() + memchr_iter(b'[', body).count();
    let fields = memchr_iter(b':', body).count();
    let value_bytes = if legacy {
        LEGACY_VALUE_BYTES
    } else {
        PACKED_VALUE_BYTES
    };
    let structure = objects
        .saturating_mul(MAP_BYTES)
        .saturating_add(slots.saturating_mul(value_bytes))
        .saturating_add(fields.saturating_mul(FIELD_BYTES));
    // Count both the retained buffer and either the byte-dominated working
    // set (e.g. string copies and WAL serialization) or the expanded values.
    let byte_floor = body.len().saturating_mul(BYTES_BEYOND_BUFFER);
    let expanded = body.len().saturating_add(structure);
    let columns = if legacy
        || memchr(b'\\', body).is_some()
        || (memmem::find(body, b"_columns").is_some()
            && column_upper_bound(body, slots, fields) > byte_floor.saturating_sub(expanded))
    {
        // A backslash can spell an escaped column key. A body whose shape cannot
        // be read is charged the punctuation bound instead: most such bodies are
        // malformed, and the wire parser rejects them, so they must not take the
        // whole reserve and serialize every other write behind a 4xx.
        match serde_json::from_slice::<ColumnShape>(body) {
            Ok(shape) => shape.bytes(legacy),
            Err(_) => column_upper_bound(body, slots, fields),
        }
    } else {
        0
    };
    capacity.saturating_add(byte_floor.max(expanded.saturating_add(columns)))
}

/// Bound v2 column growth in bodies without escapes. The punctuation totals
/// bound the number of rows and entries. Every column key ends in a quote
/// followed by a colon, with optional space between them.
fn column_upper_bound(body: &[u8], slots: usize, fields: usize) -> usize {
    let key_bytes = memchr_iter(b':', body)
        .filter_map(|colon| body[..colon].trim_ascii_end().strip_suffix(b"\""))
        .filter_map(|key| memrchr(b'"', key).map(|start| key.len() - start - 1))
        .fold(0, usize::saturating_add);
    let row_bytes = MAP_BYTES
        .saturating_add(fields.saturating_mul(COLUMN_ENTRY_BYTES))
        .saturating_add(key_bytes.saturating_mul(COLUMN_KEY_COPIES));
    slots.saturating_mul(row_bytes)
}

#[derive(Deserialize)]
struct ColumnShape {
    upsert_columns: Option<Columns>,
    patch_columns: Option<Columns>,
    ids: Option<ArrayLength>,
    attributes: Option<Columns>,
}

impl ColumnShape {
    fn bytes(self, legacy: bool) -> usize {
        let entry_bytes = if legacy {
            LEGACY_COLUMN_ENTRY_BYTES
        } else {
            COLUMN_ENTRY_BYTES
        };
        let legacy_columns = self.ids.filter(|_| legacy).map(|ids| {
            let mut columns = self.attributes.unwrap_or_default();
            columns.rows = ids.0;
            columns.entries += 1;
            columns.key_bytes += "vector".len();
            columns
        });
        [self.upsert_columns, self.patch_columns, legacy_columns]
            .into_iter()
            .flatten()
            .map(|columns| {
                let row_bytes = MAP_BYTES
                    .saturating_add(columns.entries.saturating_mul(entry_bytes))
                    .saturating_add(columns.key_bytes.saturating_mul(COLUMN_KEY_COPIES));
                columns.rows.saturating_mul(row_bytes)
            })
            .fold(0, usize::saturating_add)
    }
}

#[derive(Default)]
struct Columns {
    rows: usize,
    entries: usize,
    key_bytes: usize,
}

impl<'de> Deserialize<'de> for Columns {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Count;
        impl<'de> Visitor<'de> for Count {
            type Value = Columns;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a column map")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Columns, A::Error> {
                let mut columns = Columns::default();
                while let Some(key) = map.next_key::<ColumnName>()? {
                    if key.is_id {
                        // Duplicate keys can only reduce the final map size.
                        columns.rows = columns.rows.max(map.next_value::<ArrayLength>()?.0);
                    } else {
                        map.next_value::<IgnoredAny>()?;
                        columns.entries += 1;
                        columns.key_bytes += key.bytes;
                    }
                }
                Ok(columns)
            }
        }
        deserializer.deserialize_map(Count)
    }
}

struct ColumnName {
    is_id: bool,
    bytes: usize,
}

impl<'de> Deserialize<'de> for ColumnName {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Name;
        impl Visitor<'_> for Name {
            type Value = ColumnName;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a column name")
            }

            fn visit_str<E>(self, name: &str) -> Result<ColumnName, E> {
                Ok(ColumnName {
                    is_id: name == "id",
                    bytes: name.len(),
                })
            }
        }
        deserializer.deserialize_str(Name)
    }
}

struct ArrayLength(usize);

impl<'de> Deserialize<'de> for ArrayLength {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Count;
        impl<'de> Visitor<'de> for Count {
            type Value = ArrayLength;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an array")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ArrayLength, A::Error> {
                let mut len = 0;
                while seq.next_element::<IgnoredAny>()?.is_some() {
                    len += 1;
                }
                Ok(ArrayLength(len))
            }
        }
        deserializer.deserialize_seq(Count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_unescaped_bound_covers_expanded_rows_and_names() {
        let body = r#"{"upsert_columns":{"id":[1,2],"étiquette" :[0,0],"x":["x:y","z"]},"patch_columns":{"id":[3],"y":[1]}}"#;
        let body = body.as_bytes();
        let slots = memchr_iter(b',', body).count() + memchr_iter(b'[', body).count();
        let fields = memchr_iter(b':', body).count();
        let exact = serde_json::from_slice::<ColumnShape>(body)
            .unwrap()
            .bytes(false);
        assert!(column_upper_bound(body, slots, fields) >= exact);
    }

    #[test]
    fn a_malformed_body_is_charged_its_bound_not_the_whole_reserve() {
        let capacity = 1 << 30;
        for body in [
            &br#"{"upsert_columns":[1,2]}"#[..],
            br#"{"upserts":[{"id":1,"text":"a
b"}"#,
            br#"{"ids":[1,2"#,
        ] {
            for legacy in [false, true] {
                let charge = working_set(body, capacity, legacy);
                assert!(charge > capacity);
                assert!(charge < capacity + (1 << 20), "{charge}");
            }
        }
    }

    #[test]
    fn charges_each_expanded_column_entry_and_name() {
        let v2 = br#"{"upsert_colu\u006dns":{"id":[1,2,3],"x":[0,0,0],"long_key":[0,0,0]},"patch_columns":{"id":[1],"y":["one"]}}"#;
        let shape = serde_json::from_slice::<ColumnShape>(v2).unwrap();
        assert_eq!(
            shape.bytes(false),
            4 * MAP_BYTES + 7 * COLUMN_ENTRY_BYTES + 28 * COLUMN_KEY_COPIES
        );

        let v1 = br#"{"ids":[1,2,3],"vectors":[[1],[2],[3]],"attributes":{"x":[0,0,0],"long_key":[0,0,0]}}"#;
        let shape = serde_json::from_slice::<ColumnShape>(v1).unwrap();
        assert_eq!(
            shape.bytes(true),
            3 * MAP_BYTES + 9 * LEGACY_COLUMN_ENTRY_BYTES + 45 * COLUMN_KEY_COPIES
        );
    }
}
