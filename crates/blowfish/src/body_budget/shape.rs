//! Estimate transient write allocations before the request enters the JSON parser.

use memchr::{memchr, memmem, memrchr};
use serde::{
    Deserialize, Deserializer,
    de::{IgnoredAny, SeqAccess, Visitor},
};
use std::fmt;

/// ID-only columns peaked at about 945 bytes per row, and empty-array columns at
/// about 960, including expansion and commit. Allow 1,600 for row maps, keys, and
/// per-row bookkeeping. Columnar IDs create row maps without a JSON object.
const MAP_BYTES: usize = 1_600;
/// Short-float attribute arrays peaked at about 63 bytes per element even with
/// their row maps and input included. Legacy small-int columns reached about
/// 75 bytes per element. Allow for both widths, including temporary Vec growth.
const PACKED_VALUE_BYTES: usize = 64;
const LEGACY_VALUE_BYTES: usize = 96;
/// Wide numeric rows need room for B-tree growth and key allocations. At 128
/// attributes, the measured peak was 17.28 times the input. Including 80 bytes per
/// field brings the estimate to about 21 times the input for that case.
const FIELD_BYTES: usize = 80;
/// Long string rows peaked at 4.96 times the input during preparation and WAL
/// encoding. Allow five copies beside the receive buffer. See the SF7e allocation probe.
const BYTES_BEYOND_BUFFER: usize = 5;
const COLUMN_MARKER: &[u8; 8] = b"_columns";

pub(super) fn minimum_working_set(bytes: usize) -> usize {
    bytes.saturating_mul(1 + BYTES_BEYOND_BUFFER)
}

/// A structural scan can also run a frame at a time while a refused upload is discarded.
#[derive(Default)]
pub(super) struct Shape {
    objects: usize,
    slots: usize,
    fields: usize,
    maybe_columns: bool,
    marker_prefix: usize,
}

impl Shape {
    pub(super) fn add(&mut self, body: &[u8]) {
        // Count punctuation conservatively, including occurrences in strings.
        self.objects += body.iter().filter(|&&byte| byte == b'{').count();
        self.slots += body.iter().filter(|&&byte| byte == b',').count();
        self.slots += body.iter().filter(|&&byte| byte == b'[').count();
        self.fields += body.iter().filter(|&&byte| byte == b':').count();
        self.maybe_columns =
            self.maybe_columns || memchr(b'\\', body).is_some() || self.find_column_marker(body);
    }

    fn find_column_marker(&mut self, body: &[u8]) -> bool {
        if memmem::find(body, COLUMN_MARKER).is_some() {
            return true;
        }
        // Continue a marker split across wire frames using only the matched count.
        if self.marker_prefix != 0 {
            let remaining = &COLUMN_MARKER[self.marker_prefix..];
            let n = body.len().min(remaining.len());
            if body[..n] == remaining[..n] {
                self.marker_prefix += n;
                return self.marker_prefix == COLUMN_MARKER.len();
            }
        }
        let tail = &body[body.len().saturating_sub(COLUMN_MARKER.len() - 1)..];
        self.marker_prefix = memrchr(b'_', tail)
            .filter(|&start| COLUMN_MARKER.starts_with(&tail[start..]))
            .map_or(0, |start| tail.len() - start);
        false
    }

    pub(super) fn working_set(
        &self,
        bytes: usize,
        capacity: usize,
        legacy: bool,
        body: Option<&[u8]>,
    ) -> usize {
        let columns = if legacy || self.maybe_columns {
            // Backslash can spell an escaped column key. Invalid input may fail the
            // shape traversal. For an invalid or discarded body, every slot can be
            // an ID, so reserve for that upper bound until the full retry arrives.
            body.and_then(|body| serde_json::from_slice::<ColumnShape>(body).ok())
                .map_or(self.slots, |shape| shape.rows(legacy))
        } else {
            0
        };
        let value_bytes = if legacy {
            LEGACY_VALUE_BYTES
        } else {
            PACKED_VALUE_BYTES
        };
        let structure = self
            .objects
            .saturating_add(columns)
            .saturating_mul(MAP_BYTES)
            .saturating_add(self.slots.saturating_mul(value_bytes))
            .saturating_add(self.fields.saturating_mul(FIELD_BYTES));
        // Count both the retained buffer and either the byte-dominated working
        // set (e.g. string copies and WAL serialization) or the expanded values.
        capacity.saturating_add(
            bytes
                .saturating_mul(BYTES_BEYOND_BUFFER)
                .max(bytes.saturating_add(structure)),
        )
    }
}

pub(super) fn working_set(body: &[u8], capacity: usize, legacy: bool) -> usize {
    let mut shape = Shape::default();
    shape.add(body);
    shape.working_set(body.len(), capacity, legacy, Some(body))
}

#[derive(Deserialize)]
struct ColumnShape {
    upsert_columns: Option<Columns>,
    patch_columns: Option<Columns>,
    ids: Option<ArrayLength>,
}

impl ColumnShape {
    fn rows(self, legacy: bool) -> usize {
        let source = [self.upsert_columns, self.patch_columns]
            .into_iter()
            .flatten()
            .filter_map(|column| column.id)
            .map(|length| length.0)
            .sum::<usize>();
        source + self.ids.filter(|_| legacy).map_or(0, |len| len.0)
    }
}

#[derive(Deserialize)]
struct Columns {
    id: Option<ArrayLength>,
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
    fn column_keys_are_recognized_across_discarded_frames() {
        let raw = br#"{"upsert_columns":{"id":[1,2,3],"vector":[1,2,3]}}"#;
        let mut whole = Shape::default();
        whole.add(raw);
        let expected = whole.working_set(raw.len(), raw.len(), false, None);
        for size in 1..raw.len() {
            let mut fragmented = Shape::default();
            for frame in raw.chunks(size) {
                fragmented.add(frame);
            }
            assert!(fragmented.maybe_columns);
            assert_eq!(
                fragmented.working_set(raw.len(), raw.len(), false, None),
                expected,
            );
        }
    }
}
