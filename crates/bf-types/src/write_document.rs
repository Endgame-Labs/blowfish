//! Compact, lossless input until the write can be interpreted against its commit schema.

use crate::{ApiError, AttributeType, Document, Id, Schema, check_vector, decode_base64_vector};
use base64::Engine as _;
use serde::{
    Deserialize, Deserializer,
    de::{DeserializeSeed, MapAccess, SeqAccess, Visitor},
};
use serde_json::{Number, Value};
use std::{collections::BTreeMap, fmt};

const NULL: u8 = 0;
const FALSE: u8 = 1;
const TRUE: u8 = 2;
const UINT: u8 = 3;
const INT: u8 = 4;
const FLOAT: u8 = 5;
const STRING: u8 = 6;
const ARRAY: u8 = 7;
const OBJECT: u8 = 8;
const SMALL_UINT: u8 = 128;

/// A row or column map in an atomic write. JSON input is read directly into contiguous
/// typed values, with container byte lengths for skipping unneeded attributes. The
/// representation is local to the write pipeline and is never persisted.
#[derive(Debug, Clone)]
pub struct WriteDocument(InputDocument);

#[derive(Debug, Clone)]
enum InputDocument {
    Json(Document),
    Packed {
        bytes: Vec<u8>,
        estimated_bytes: usize,
    },
}

impl From<Document> for WriteDocument {
    fn from(document: Document) -> Self {
        Self(InputDocument::Json(document))
    }
}

impl<'de> Deserialize<'de> for WriteDocument {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut bytes = Vec::with_capacity(32);
        let mut estimated_bytes = 0;
        deserializer.deserialize_map(Pack {
            bytes: &mut bytes,
            estimated_bytes: &mut estimated_bytes,
        })?;
        Ok(Self(InputDocument::Packed {
            bytes,
            estimated_bytes: usize::try_from(estimated_bytes).unwrap_or(usize::MAX),
        }))
    }
}

struct Pack<'a> {
    bytes: &'a mut Vec<u8>,
    estimated_bytes: &'a mut u64,
}

/// The JSON map counts only the last value at each key. Keep offsets inline for
/// the usual small row, and switch to a map when a document has many attributes.
#[derive(Default)]
struct FieldWeights {
    inline: [(usize, u64); 4],
    len: usize,
    map: Option<BTreeMap<Vec<u8>, u64>>,
}

impl FieldWeights {
    fn previous(&mut self, bytes: &[u8], offset: usize, weight: u64) -> u64 {
        let name_at = |offset| {
            let mut rest = &bytes[offset..];
            let len = read_u32(&mut rest);
            take(&mut rest, len)
        };
        let name = name_at(offset);
        if let Some(map) = &mut self.map {
            return map.insert(name.to_vec(), weight).unwrap_or_default();
        }
        for (old_offset, old_weight) in &mut self.inline[..self.len] {
            if name_at(*old_offset) == name {
                return std::mem::replace(old_weight, weight);
            }
        }
        if self.len < self.inline.len() {
            self.inline[self.len] = (offset, weight);
            self.len += 1;
        } else {
            let mut map = self
                .inline
                .iter()
                .map(|&(offset, weight)| (name_at(offset).to_vec(), weight))
                .collect::<BTreeMap<_, _>>();
            map.insert(name.to_vec(), weight);
            self.map = Some(map);
        }
        0
    }
}

fn write_string(bytes: &mut Vec<u8>, value: &str) -> Result<(), std::num::TryFromIntError> {
    bytes.extend_from_slice(&u32::try_from(value.len())?.to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
    Ok(())
}

impl Pack<'_> {
    fn scalar(&mut self, tag: u8) {
        *self.estimated_bytes = self.estimated_bytes.saturating_add(24);
        self.bytes.push(tag);
    }

    fn reborrow(&mut self) -> Pack<'_> {
        Pack {
            bytes: self.bytes,
            estimated_bytes: self.estimated_bytes,
        }
    }

    fn container<E: serde::de::Error>(
        mut self,
        tag: u8,
        elements: impl FnOnce(&mut Self) -> Result<u32, E>,
    ) -> Result<(), E> {
        *self.estimated_bytes = self.estimated_bytes.saturating_add(8);
        self.bytes.push(tag);
        let header = self.bytes.len();
        self.bytes.extend_from_slice(&[0; 8]);
        let count = elements(&mut self)?;
        let bytes = u32::try_from(self.bytes.len() - header - 8).map_err(E::custom)?;
        self.bytes[header..header + 4].copy_from_slice(&bytes.to_le_bytes());
        self.bytes[header + 4..header + 8].copy_from_slice(&count.to_le_bytes());
        Ok(())
    }
}

impl<'de> DeserializeSeed<'de> for Pack<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

/// Serde can borrow an ordinary key from the upload, or decode an escaped key into its
/// scratch space. In either case copy it straight into the packed document.
struct Key<'a>(Pack<'a>);

impl<'de> DeserializeSeed<'de> for Key<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for Key<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a string")
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<(), E> {
        *self.0.estimated_bytes = self.0.estimated_bytes.saturating_add(value.len() as u64);
        write_string(self.0.bytes, value).map_err(E::custom)
    }
}

impl<'de> Visitor<'de> for Pack<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a map")
    }

    fn visit_unit<E>(mut self) -> Result<(), E> {
        self.scalar(NULL);
        Ok(())
    }

    fn visit_bool<E>(mut self, value: bool) -> Result<(), E> {
        self.scalar(if value { TRUE } else { FALSE });
        Ok(())
    }

    fn visit_u64<E>(mut self, value: u64) -> Result<(), E> {
        if value < u64::from(SMALL_UINT) {
            self.scalar(SMALL_UINT + value as u8);
        } else {
            self.scalar(UINT);
            self.bytes.extend_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }

    fn visit_i64<E: serde::de::Error>(mut self, value: i64) -> Result<(), E> {
        if let Ok(unsigned) = u64::try_from(value) {
            return self.visit_u64(unsigned);
        }
        self.scalar(INT);
        self.bytes.extend_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn visit_f64<E>(mut self, value: f64) -> Result<(), E> {
        self.scalar(FLOAT);
        self.bytes.extend_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<(), E> {
        *self.estimated_bytes = self.estimated_bytes.saturating_add(8 + value.len() as u64);
        self.bytes.push(STRING);
        write_string(self.bytes, value).map_err(E::custom)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        self.container(ARRAY, |out| {
            let mut count = 0;
            while seq.next_element_seed(out.reborrow())?.is_some() {
                count += 1;
            }
            Ok(count)
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        self.container(OBJECT, |out| {
            let mut count = 0;
            let mut fields = FieldWeights::default();
            loop {
                let offset = out.bytes.len();
                let before = *out.estimated_bytes;
                if map.next_key_seed(Key(out.reborrow()))?.is_none() {
                    break;
                }
                map.next_value_seed(out.reborrow())?;
                let weight = *out.estimated_bytes - before;
                *out.estimated_bytes -= fields.previous(out.bytes, offset, weight);
                count += 1;
            }
            Ok(count)
        })
    }
}

/// A borrowed input attribute or column, which can be inspected without unpacking unrelated values.
#[derive(Clone, Copy)]
pub struct WriteValue<'a>(InputValue<'a>);

#[derive(Clone, Copy)]
enum InputValue<'a> {
    Json(&'a Value),
    Packed(&'a [u8]),
}

fn take<'a>(bytes: &mut &'a [u8], size: usize) -> &'a [u8] {
    let (value, rest) = bytes.split_at(size);
    *bytes = rest;
    value
}

fn read_u32(bytes: &mut &[u8]) -> usize {
    u32::from_le_bytes(take(bytes, 4).try_into().unwrap()) as usize
}

fn read_str<'a>(bytes: &mut &'a [u8]) -> &'a str {
    let size = read_u32(bytes);
    std::str::from_utf8(take(bytes, size)).expect("packed string came from serde")
}

fn read_value<'a>(bytes: &mut &'a [u8]) -> WriteValue<'a> {
    let size = match bytes[0] {
        UINT | INT | FLOAT => 9,
        STRING => 5 + read_u32(&mut &bytes[1..]),
        ARRAY | OBJECT => 9 + read_u32(&mut &bytes[1..]),
        _ => 1,
    };
    WriteValue(InputValue::Packed(take(bytes, size)))
}

fn packed_fields(mut bytes: &[u8]) -> impl Iterator<Item = (&str, WriteValue<'_>)> {
    bytes = &bytes[9..];
    std::iter::from_fn(move || {
        (!bytes.is_empty()).then(|| (read_str(&mut bytes), read_value(&mut bytes)))
    })
}

impl WriteDocument {
    /// Find a field without allocating. Repeated keys use the last value, as a JSON map does.
    pub fn get(&self, name: &str) -> Option<WriteValue<'_>> {
        match &self.0 {
            InputDocument::Json(doc) => doc.get(name).map(|v| WriteValue(InputValue::Json(v))),
            InputDocument::Packed { bytes, .. } => packed_fields(bytes)
                .filter_map(|(key, value)| (key == name).then_some(value))
                .last(),
        }
    }

    /// Visit columns in name order, retaining only the last value when a key repeats.
    pub fn columns(&self) -> BTreeMap<&str, WriteValue<'_>> {
        match &self.0 {
            InputDocument::Json(doc) => doc
                .iter()
                .map(|(key, value)| (key.as_str(), WriteValue(InputValue::Json(value))))
                .collect(),
            InputDocument::Packed { bytes, .. } => packed_fields(bytes).collect(),
        }
    }

    /// Build the document used for validation and WAL preparation. A dense numeric vector
    /// goes straight into the engine's packed base64 representation. Invalid values retain
    /// their original shape so the engine reports its usual validation error, in order.
    pub fn row(&self, schema: Option<&Schema>) -> Document {
        match &self.0 {
            InputDocument::Json(doc) => doc.clone(),
            InputDocument::Packed { bytes, .. } => {
                let mut row = Document::new();
                for (name, value) in packed_fields(bytes) {
                    row.insert(name.to_owned(), value.row_value(name, schema));
                }
                row
            }
        }
    }

    /// Estimate document bytes in the same units as a materialized JSON request.
    /// This preserves the engine's grouping, pacing, and prenormalization budgets.
    /// Repeated keys contribute their final value, as in a JSON map.
    pub fn estimated_bytes(&self) -> usize {
        fn value_bytes(value: &Value) -> usize {
            match value {
                Value::String(s) => s.len().saturating_add(8),
                Value::Array(values) => values
                    .iter()
                    .fold(8usize, |n, v| n.saturating_add(value_bytes(v))),
                Value::Object(doc) => document_bytes(doc),
                _ => 24,
            }
        }
        fn document_bytes(doc: &Document) -> usize {
            doc.iter().fold(8usize, |n, (name, value)| {
                n.saturating_add(name.len())
                    .saturating_add(value_bytes(value))
            })
        }
        match &self.0 {
            InputDocument::Json(doc) => document_bytes(doc),
            InputDocument::Packed {
                estimated_bytes, ..
            } => *estimated_bytes,
        }
    }
}

enum Elements<'a> {
    Json(std::slice::Iter<'a, Value>),
    Packed { bytes: &'a [u8], remaining: usize },
}

impl<'a> Iterator for Elements<'a> {
    type Item = WriteValue<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Json(values) => values.next().map(|v| WriteValue(InputValue::Json(v))),
            Self::Packed { bytes, remaining } => {
                if *remaining == 0 {
                    return None;
                }
                *remaining -= 1;
                Some(read_value(bytes))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let size = match self {
            Self::Json(values) => values.len(),
            Self::Packed { remaining, .. } => *remaining,
        };
        (size, Some(size))
    }
}

impl ExactSizeIterator for Elements<'_> {}

impl<'a> WriteValue<'a> {
    /// Elements of a JSON array, if present.
    pub fn array(self) -> Option<impl ExactSizeIterator<Item = Self>> {
        match self.0 {
            InputValue::Json(value) => Some(Elements::Json(value.as_array()?.iter())),
            InputValue::Packed(bytes) if bytes[0] == ARRAY => Some(Elements::Packed {
                remaining: read_u32(&mut &bytes[5..]),
                bytes: &bytes[9..],
            }),
            InputValue::Packed(_) => None,
        }
    }

    /// The string payload, if present.
    pub fn string(self) -> Option<&'a str> {
        match self.0 {
            InputValue::Json(value) => value.as_str(),
            InputValue::Packed(bytes) if bytes[0] == STRING => Some(read_str(&mut &bytes[1..])),
            InputValue::Packed(_) => None,
        }
    }

    /// Read an ID for snapshot hydration. Schema and ID validation still take place at commit.
    pub fn id(self) -> Option<Id> {
        if let Some(text) = self.string() {
            return Some(Id::String(text.to_owned()));
        }
        match self.0 {
            InputValue::Json(value) => value.as_u64().map(Id::Uint),
            InputValue::Packed(bytes) => match bytes[0] {
                tag @ SMALL_UINT..=255 => Some(Id::Uint(u64::from(tag - SMALL_UINT))),
                UINT => Some(Id::Uint(u64::from_le_bytes(bytes[1..].try_into().unwrap()))),
                _ => None,
            },
        }
    }

    /// A numeric element cast with the same precision as the engine's dense vector decoder.
    pub fn float(self) -> Option<f32> {
        match self.0 {
            InputValue::Json(value) => value.as_f64().map(|v| v as f32),
            InputValue::Packed(bytes) => match bytes[0] {
                tag @ SMALL_UINT..=255 => Some(f32::from(tag - SMALL_UINT)),
                UINT => Some((u64::from_le_bytes(bytes[1..].try_into().unwrap()) as f64) as f32),
                INT => Some((i64::from_le_bytes(bytes[1..].try_into().unwrap()) as f64) as f32),
                FLOAT => Some(f64::from_le_bytes(bytes[1..].try_into().unwrap()) as f32),
                _ => None,
            },
        }
    }

    /// Materialize a row value after the engine knows which attributes are dense vectors.
    pub fn row_value(self, name: &str, schema: Option<&Schema>) -> Value {
        if matches!(self.0, InputValue::Packed(bytes) if bytes[0] == ARRAY)
            && schema.is_some_and(|s| packs_dense(name, s))
            && let Some(vector) = self.pack_dense_vector()
        {
            return Value::String(vector);
        }
        self.json()
    }

    fn pack_dense_vector(self) -> Option<String> {
        let elements = self.array()?;
        if elements.len() == 0 {
            return None;
        }
        let mut bytes = Vec::with_capacity(elements.len() * 4);
        for element in elements {
            let number = element.float()?;
            if !number.is_finite() {
                return None;
            }
            bytes.extend_from_slice(&number.to_le_bytes());
        }
        Some(base64::engine::general_purpose::STANDARD.encode(bytes))
    }

    /// Decode a base64 or flat numeric column using the same checks as a row vector.
    /// The caller has already checked that a numeric array starts with a number.
    pub fn flat_vector(self) -> Result<Vec<f32>, ApiError> {
        if let Some(text) = self.string() {
            return decode_base64_vector(text);
        }
        let values = self
            .array()
            .and_then(|elements| elements.map(Self::float).collect())
            .ok_or_else(|| ApiError::bad("vector elements must be numbers"))?;
        check_vector(values)
    }

    /// Materialize a value where its original JSON form is needed.
    pub fn json(self) -> Value {
        match self.0 {
            InputValue::Json(value) => value.clone(),
            InputValue::Packed(bytes) => match bytes[0] {
                tag @ SMALL_UINT..=255 => Value::from(tag - SMALL_UINT),
                UINT => Value::from(u64::from_le_bytes(bytes[1..].try_into().unwrap())),
                INT => Value::from(i64::from_le_bytes(bytes[1..].try_into().unwrap())),
                FLOAT => Value::Number(
                    Number::from_f64(f64::from_le_bytes(bytes[1..].try_into().unwrap()))
                        .expect("JSON floats are finite"),
                ),
                STRING => Value::String(read_str(&mut &bytes[1..]).to_owned()),
                ARRAY => Value::Array(self.array().unwrap().map(Self::json).collect()),
                OBJECT => Value::Object(
                    packed_fields(bytes)
                        .map(|(name, value)| (name.to_owned(), value.json()))
                        .collect(),
                ),
                TRUE => Value::Bool(true),
                FALSE => Value::Bool(false),
                _ => Value::Null,
            },
        }
    }
}

/// Whether a dense vector will be stored as packed f32, including the default vector column.
pub fn packs_dense(name: &str, schema: &Schema) -> bool {
    match schema.get(name) {
        Some(attribute) => matches!(attribute.data_type, Some(AttributeType::Vector { .. })),
        None => name == "vector",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_types_and_duplicate_keys_survive_until_schema_validation() {
        let data = br#"{
            "id":"overwritten","id":18446744073709551615,
            "vector":[0,128,-9007199254740993,9007199254740993,-0.0,1.0],
            "text":"snowman \u2603","escaped\u0024":["",{"k":1,"k":2},null,false,true]
        }"#;
        let plain: Document = serde_json::from_slice(data).unwrap();
        let packed: WriteDocument = serde_json::from_slice(data).unwrap();
        let custom_schema = serde_json::from_str(r#"{"vector":{"type":"[]int"}}"#).unwrap();
        assert_eq!(packed.row(None), plain);
        assert_eq!(
            packed.estimated_bytes(),
            WriteDocument::from(plain.clone()).estimated_bytes(),
        );
        assert_eq!(packed.row(Some(&custom_schema)), plain);
        assert_eq!(packed.get("id").unwrap().id(), Some(Id::Uint(u64::MAX)));
        let compact = packed.row(Some(&Schema::new()));
        let bits = |value| {
            crate::decode_vector(value)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&compact["vector"]), bits(&plain["vector"]),);
    }

    #[test]
    fn invalid_vectors_keep_their_original_json() {
        for value in ["[]", "[1, true]", "[\"Embed\",\"text\"]", "[1e39]", "null"] {
            let data = format!(r#"{{"vector":{value}}}"#);
            let plain: Document = serde_json::from_str(&data).unwrap();
            let packed: WriteDocument = serde_json::from_str(&data).unwrap();
            assert_eq!(packed.row(Some(&Schema::new())), plain);
        }
    }
}
