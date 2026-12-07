//! Estimate transient write allocations before materializing the write values.

use memchr::{memchr, memmem};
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

pub(super) fn minimum_working_set(bytes: usize) -> usize {
    bytes.saturating_mul(1 + BYTES_BEYOND_BUFFER)
}

pub(super) fn working_set(body: &[u8], capacity: usize, legacy: bool) -> usize {
    let columns =
        if legacy || memmem::find(body, b"_columns").is_some() || memchr(b'\\', body).is_some() {
            // A backslash can spell an escaped column key. Let bodies whose shape
            // cannot be determined reach the wire parser with the full reserve.
            let Ok(shape) = serde_json::from_slice::<ColumnShape>(body) else {
                return usize::MAX;
            };
            shape.bytes(legacy)
        } else {
            0
        };

    // Count punctuation conservatively, including occurrences in strings.
    let objects = body.iter().filter(|&&byte| byte == b'{').count();
    let slots = body
        .iter()
        .filter(|&&byte| byte == b',' || byte == b'[')
        .count();
    let fields = body.iter().filter(|&&byte| byte == b':').count();
    let value_bytes = if legacy {
        LEGACY_VALUE_BYTES
    } else {
        PACKED_VALUE_BYTES
    };
    let structure = objects
        .saturating_mul(MAP_BYTES)
        .saturating_add(slots.saturating_mul(value_bytes))
        .saturating_add(fields.saturating_mul(FIELD_BYTES))
        .saturating_add(columns);
    // Count both the retained buffer and either the byte-dominated working
    // set (e.g. string copies and WAL serialization) or the expanded values.
    capacity.saturating_add(
        body.len()
            .saturating_mul(BYTES_BEYOND_BUFFER)
            .max(body.len().saturating_add(structure)),
    )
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
