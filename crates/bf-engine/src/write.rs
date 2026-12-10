use crate::OrdMapExt as _;
use crate::{NamespaceState, filter};
use bf_types::*;
use bf_wal::WriteBatch;
use chrono::Utc;
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Evaluate one write request against `current`, optionally with the validated, sorted IDs of
/// the rows a pure `delete_by_filter` matches (see `snapshot::for_writes`). Those rows were not loaded, so the filter is not
/// evaluated again: the ID set is the delete batch.
pub(crate) fn prepare(
    current: &NamespaceState,
    request: &PackedWriteRequest,
    copy: Option<&crate::branch::Source>,
    resolved: Option<Vec<Id>>,
    pre: Option<Prepared>,
) -> Result<(WriteBatch, WriteResponse), ApiError> {
    for name in request.extra.keys() {
        if matches!(
            name.as_str(),
            "encryption" | "sharding" | "disable_backpressure"
        ) {
            return Err(ApiError::bad(format!(
                "{name} is not supported by blowfish yet"
            )));
        }
    }
    if request.copy_from_namespace.is_some() && request.branch_from_namespace.is_some() {
        return Err(ApiError::bad(
            "copy_from_namespace and branch_from_namespace are mutually exclusive",
        ));
    }
    if copy.is_some()
        && (request.schema.is_some()
            || request.upsert_rows.is_some()
            || request.upsert_columns.is_some()
            || request.patch_rows.is_some()
            || request.patch_columns.is_some()
            || request.deletes.is_some()
            || request.delete_by_filter.is_some()
            || request.patch_by_filter.is_some())
    {
        return Err(ApiError::bad(
            "copy cannot be combined with writes or schema changes",
        ));
    }
    if let Some(copy) = copy {
        let source = &copy.state;
        if current.exists {
            return Err(ApiError::bad("destination namespace already exists"));
        }
        let now = Utc::now();
        let batch = WriteBatch {
            upserts: source.docs.values().map(|d| (**d).clone()).collect(),
            deletes: source.shadowed.iter().cloned().collect(),
            schema: source.schema.clone(),
            distance_metric: source.metric,
            created_at: now,
            updated_at: now,
        };
        let response = WriteResponse {
            message: if request.branch_from_namespace.is_some() {
                "namespace branch successful"
            } else {
                "namespace cloned successfully"
            }
            .into(),
            rows_affected: if request.branch_from_namespace.is_some() {
                0
            } else {
                copy.rows
            },
            ..Default::default()
        };
        return Ok((batch, response));
    }
    if !current.exists && request.create_namespace == Some(false) {
        return Err(ApiError::new(404, "namespace was not found"));
    }
    let stage = std::time::Instant::now();
    let mut state = current.clone();
    crate::record_stage("prepare_clone", stage);
    let stage = std::time::Instant::now();
    if let Some(metric) = request.distance_metric {
        if current.exists
            && current.metric != metric
            && current.schema.values().any(|s| {
                s.data_type
                    .as_ref()
                    .is_some_and(|t| t.dimensions().is_some())
            })
        {
            return Err(ApiError::bad("distance metric cannot change"));
        }
        state.metric = metric;
    }
    if let Some(changes) = &request.schema {
        for (name, change) in changes {
            validate_schema_name(name, &current.schema, changes)?;
            let mut cfg = change.expanded();
            if cfg.drop {
                if name == "id" {
                    return Err(ApiError::bad("cannot drop id"));
                }
                if state
                    .schema
                    .get(name)
                    .is_some_and(|s| s.data_type.as_ref().is_some_and(AttributeType::is_vector))
                {
                    return Err(ApiError::bad("cannot drop a vector column"));
                }
                state.schema.remove(name);
                state.docs.each_value_mut(|doc| {
                    std::sync::Arc::make_mut(doc).remove(name);
                });
                continue;
            }
            if let Some(old) = state.schema.get(name) {
                if cfg.data_type.is_some() && cfg.data_type != old.data_type {
                    return Err(ApiError::bad(format!("cannot change type of '{name}'")));
                }
                if let (Some(Value::Object(_) | Value::String(_)), Some(new)) =
                    (&old.embed, &cfg.embed)
                    && !new.is_null()
                    && EmbedSpec::parse(new)? != EmbedSpec::parse(old.embed.as_ref().expect("set"))?
                {
                    return Err(ApiError::bad(
                        "embed cannot be modified; remove it (null) and add the new setting",
                    ));
                }
                let mut merged = old.clone();
                macro_rules! merge{($($field:ident),*)=>{$(if cfg.$field.is_some(){merged.$field=cfg.$field.take();})*};}
                merge!(
                    data_type,
                    filterable,
                    full_text_search,
                    ann,
                    regex,
                    glob,
                    fuzzy,
                    embed,
                    sparse_knn
                );
                cfg = merged;
            }
            cfg.normalize(name, state.metric)?;
            state.schema.insert(name.clone(), cfg);
        }
    }
    // Rows expanded and normalized concurrently, before the request reached this worker, stand
    // in for the serial work below when the schema they were checked against is still the one
    // this write evaluates against. Otherwise (or after a retry) the request is redone in full.
    let pre = pre.filter(|p| current.exists && p.schema == current.schema);
    let prenormalized = pre.is_some();
    let (mut upserts, mut patches) = match pre {
        Some(p) => (p.upserts, p.patches),
        None => {
            let upserts =
                expand_rows(&request.upsert_rows, &request.upsert_columns, &state.schema)?;
            let patches = expand_rows(&request.patch_rows, &request.patch_columns, &state.schema)?;
            (upserts, patches)
        }
    };
    if !current.exists && upserts.is_empty() && request.create_namespace != Some(true) {
        return Err(ApiError::bad(
            "first write must contain documents or create_namespace: true",
        ));
    }
    if request.create_namespace == Some(true)
        && !state.schema.contains_key("id")
        && upserts.is_empty()
    {
        return Err(ApiError::bad(
            "create_namespace requires the id type in schema",
        ));
    }
    crate::record_stage("prepare_expand", stage);
    let stage = std::time::Instant::now();
    let mut seen = BTreeSet::new();
    for row in upserts
        .iter_mut()
        .chain(patches.iter_mut())
        .filter(|_| !prenormalized)
    {
        let id = normalize_row_id(row, &mut state.schema)?;
        if !seen.insert(id) {
            return Err(ApiError::bad("duplicate document ID in write request"));
        }
    }
    let mut deletes = Vec::new();
    for id in request.deletes.as_deref().unwrap_or_default() {
        let id = normalize_id(&id.value(), &mut state.schema)?;
        if !seen.insert(id.clone()) {
            return Err(ApiError::bad("duplicate document ID in write request"));
        }
        deletes.push(id);
    }
    // Infer all types before validating rows, so an empty array can use a later non-empty value.
    for row in upserts
        .iter()
        .chain(patches.iter())
        .chain(request.patch_by_filter.iter().map(|p| &p.patch))
        .filter(|_| !prenormalized)
    {
        for (name, value) in row {
            validate_row_name(name, &state.schema)?;
            if value.is_null() || state.schema.contains_key(name) {
                continue;
            }
            if value.as_array().is_some_and(Vec::is_empty) && name != "vector" {
                continue;
            }
            let mut cfg = AttributeSchema::new(AttributeType::infer(name, value)?);
            cfg.normalize(name, state.metric)?;
            state.schema.insert(name.clone(), cfg);
        }
    }
    for cfg in state.schema.values() {
        if let Some(config) = cfg.text_config() {
            config.validate().map_err(ApiError::bad)?;
        }
    }
    if !current.exists
        && request.distance_metric.is_none()
        && state.schema.values().any(|s| {
            s.data_type
                .as_ref()
                .is_some_and(|t| t.dimensions().is_some())
        })
    {
        return Err(ApiError::bad(
            "distance_metric is required when creating vector columns",
        ));
    }
    if state.schema.len() > 1024 {
        return Err(ApiError::bad("namespace exceeds 1024 attributes"));
    }
    if state
        .schema
        .values()
        .filter(|s| s.data_type.as_ref().is_some_and(AttributeType::is_vector))
        .count()
        > 8
    {
        return Err(ApiError::bad("namespace exceeds eight vector columns"));
    }
    if current.exists {
        // Native embedding may add the vector column it writes into.
        let embed_targets: BTreeSet<String> = state
            .schema
            .iter()
            .filter_map(|(n, a)| a.embed_spec().map(|s| s.target(n)))
            .collect();
        for (name, cfg) in &state.schema {
            if cfg.data_type.as_ref().is_some_and(AttributeType::is_vector)
                && !current.schema.contains_key(name)
                && !embed_targets.contains(name)
            {
                return Err(ApiError::bad(
                    "vector columns must be declared at namespace creation",
                ));
            }
        }
    }
    crate::record_stage("prepare_schema", stage);
    let stage = std::time::Instant::now();
    for row in upserts.iter_mut().filter(|_| !prenormalized) {
        row.retain(|_, v| !v.is_null());
        normalize_document(row, &state.schema)?;
        for (name, cfg) in &state.schema {
            if cfg
                .data_type
                .as_ref()
                .is_some_and(|t| t.dimensions().is_some())
                && row.get(name).is_none_or(Value::is_null)
            {
                let needs_models = state.schema.iter().any(|(src, s)| {
                    s.embed_spec().is_some_and(|spec| spec.target(src) == *name)
                        && row.get(src).and_then(Value::as_str).is_some()
                });
                if needs_models {
                    return Err(ApiError::bad(
                        "native embedding is not configured on this server (no [models] entries)",
                    ));
                }
                return Err(ApiError::bad(format!(
                    "upsert is missing vector attribute '{name}'"
                )));
            }
        }
    }
    for row in patches.iter_mut().filter(|_| !prenormalized) {
        reject_vector_patch(row, &state.schema)?;
        normalize_document(row, &state.schema)?;
    }
    let patch_by_filter = if let Some(p) = &request.patch_by_filter {
        if p.patch.contains_key("id") {
            return Err(ApiError::bad("patch_by_filter cannot change id"));
        }
        let mut patch = p.patch.clone();
        reject_vector_patch(&patch, &state.schema)?;
        normalize_document(&mut patch, &state.schema)?;
        Some((patch, &p.filters))
    } else {
        None
    };
    for f in [
        &request.delete_by_filter,
        &request.upsert_condition,
        &request.patch_condition,
        &request.delete_condition,
    ]
    .into_iter()
    .flatten()
    {
        filter::validate(f, &state.schema, true)?;
    }
    if let Some((_, f)) = &patch_by_filter {
        filter::validate(f, &state.schema, false)?;
    }
    crate::record_stage("prepare_normalize", stage);
    let stage = std::time::Instant::now();
    let mut response = WriteResponse::default();
    let mut upserted = vec![];
    let mut patched = vec![];
    let mut deleted = vec![];
    let mut remaining = false;
    let mut resolved_deletes = None;
    // Explicit write phases follow turbopuffer's ordering.
    if let Some(f) = &request.delete_by_filter {
        let pure = resolved.is_some();
        let ids = match resolved {
            Some(ids) => ids,
            None => matching_ids(&state, f)?,
        };
        if ids.len() > 5_000_000 && !request.delete_by_filter_allow_partial {
            return Err(ApiError::bad(
                "delete_by_filter exceeds five million rows; allow_partial is required",
            ));
        }
        remaining |= ids.len() > 5_000_000;
        for id in ids.into_iter().take(5_000_000) {
            state.docs.remove(&id);
            deleted.push(id);
        }
        if pure {
            resolved_deletes = Some(deleted.clone());
        }
    }
    if let Some((patch, f)) = patch_by_filter {
        let ids = matching_ids(&state, f)?;
        if ids.len() > 50_000 && !request.patch_by_filter_allow_partial {
            return Err(ApiError::bad(
                "patch_by_filter exceeds 50000 rows; allow_partial is required",
            ));
        }
        remaining |= ids.len() > 50_000;
        for id in ids.into_iter().take(50_000) {
            let doc = std::sync::Arc::make_mut(state.docs.get_mut(&id).expect("matched row"));
            apply_patch(doc, &patch);
            patched.push(id);
        }
    }
    for row in upserts {
        let id: Id = serde_json::from_value(row["id"].clone()).expect("validated ID");
        let allowed = match (state.docs.get(&id), &request.upsert_condition) {
            (Some(old), Some(f)) => filter::matches(f, Some(old), Some(&row), &state.schema)?,
            _ => true,
        };
        if allowed {
            state.docs.insert(id.clone(), std::sync::Arc::new(row));
            upserted.push(id);
        }
    }
    for patch in patches {
        let id: Id = serde_json::from_value(patch["id"].clone()).expect("validated ID");
        if let Some(old) = state.docs.get(&id) {
            let allowed = if let Some(f) = &request.patch_condition {
                filter::matches(f, Some(old), Some(&patch), &state.schema)?
            } else {
                true
            };
            if allowed {
                apply_patch(
                    std::sync::Arc::make_mut(state.docs.get_mut(&id).expect("existing row")),
                    &patch,
                );
                patched.push(id);
            }
        }
    }
    for id in deletes {
        if let Some(old) = state.docs.get(&id) {
            let allowed = if let Some(f) = &request.delete_condition {
                filter::matches(f, Some(old), None, &state.schema)?
            } else {
                true
            };
            if allowed {
                state.docs.remove(&id);
                deleted.push(id);
            }
        }
    }
    // Patches can individually fit while growing the resulting document past its cap.
    for id in upserted.iter().chain(&patched) {
        if let Some(doc) = state.docs.get(id) {
            validate_document_size(doc, &state.schema)?;
        }
    }
    let deleted_before_response = request.delete_by_filter.is_none().then(|| {
        let mut ids = deleted.clone();
        ids.sort();
        ids
    });
    response.rows_affected = upserted.len() + patched.len() + deleted.len();
    response.rows_upserted = (!upserted.is_empty()).then_some(upserted.len());
    response.rows_patched = (!patched.is_empty()).then_some(patched.len());
    response.rows_deleted = (!deleted.is_empty()).then_some(deleted.len());
    response.rows_remaining = remaining.then_some(true);
    if request.upsert_condition.is_some()
        || request.patch_condition.is_some()
        || request.delete_condition.is_some()
        || request.delete_by_filter.is_some()
        || request.patch_by_filter.is_some()
    {
        response.billing.query = Some(QueryBilling::default());
    }
    if request.return_affected_ids {
        response.upserted_ids = upserted;
        response.patched_ids = patched;
        response.deleted_ids = deleted;
    }
    crate::record_stage("prepare_mutate", stage);
    let stage = std::time::Instant::now();
    let now = Utc::now();
    let deletes = resolved_deletes.unwrap_or_else(|| {
        if let Some(ids) = deleted_before_response {
            // Without a `delete_by_filter` no row is deleted and then written back, so the rows
            // missing from the result are exactly the ones this write deleted: no need to walk
            // every row of the evaluation state.
            return ids;
        }
        current
            .docs
            .keys()
            .filter(|id| !state.docs.contains_key(*id))
            .cloned()
            .collect()
    });
    // Rows this write created are held only by `state`: move them into the batch, and copy
    // only the ones another holder (the evaluation snapshot) still shares.
    let upserts = state
        .docs
        .into_iter()
        .filter(|(id, doc)| {
            current.docs.get(id).is_none_or(|old| {
                // A schema drop hides stored columns; it must not duplicate every
                // surviving vector into a giant schema-only WAL entry.
                old.iter()
                    .filter(|(name, _)| state.schema.contains_key(*name))
                    .ne(doc.iter())
            })
        })
        .map(|(_, doc)| std::sync::Arc::try_unwrap(doc).unwrap_or_else(|shared| (*shared).clone()))
        .collect();
    let batch = WriteBatch {
        upserts,
        deletes,
        schema: state.schema,
        distance_metric: state.metric,
        created_at: if current.exists {
            current.created_at
        } else {
            now
        },
        updated_at: now,
    };
    crate::record_stage("prepare_extract", stage);
    Ok((batch, response))
}
/// A plain write's rows, expanded, id-normalized, and type-normalized against one schema.
///
/// Built before the request reaches the commit worker, so the CPU work (columnar expansion,
/// vector decoding, and validation) of many concurrent writers overlaps instead of queueing on
/// the worker. `prepare` uses it only when the schema it evaluates against is equal to
/// `schema`; the permit bounds how many expanded copies exist at once.
pub(crate) struct Prepared {
    schema: Schema,
    upserts: Vec<Document>,
    patches: Vec<Document>,
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

impl Prepared {
    /// Keep a concurrency permit until the rows are consumed or dropped.
    pub(crate) fn hold(&mut self, permit: tokio::sync::OwnedSemaphorePermit) {
        self._permit = Some(permit);
    }
}

/// Whether `pre_normalize` could apply to this request at all (a cheap check, before it waits
/// for a permit).
pub(crate) fn can_prenormalize(request: &PackedWriteRequest) -> bool {
    request.schema.is_none()
        && request.distance_metric.is_none()
        && request.patch_by_filter.is_none()
        && request.delete_by_filter.is_none()
        && request.deletes.is_none()
        && request.copy_from_namespace.is_none()
        && request.branch_from_namespace.is_none()
        && request.extra.is_empty()
        && (request.upsert_rows.is_some()
            || request.upsert_columns.is_some()
            || request.patch_rows.is_some()
            || request.patch_columns.is_some())
}

/// Do `prepare`'s row work against `current`'s schema, for a write that cannot change the
/// schema. Returns `None` for anything else, and for any row that would fail: the serial path
/// then runs in full and reports exactly the error it always reported.
pub(crate) fn pre_normalize(
    request: &PackedWriteRequest,
    current: &NamespaceState,
) -> Option<Prepared> {
    if !current.exists || !can_prenormalize(request) {
        return None;
    }
    let mut schema = current.schema.clone();
    let mut upserts = expand_rows(&request.upsert_rows, &request.upsert_columns, &schema).ok()?;
    let mut patches = expand_rows(&request.patch_rows, &request.patch_columns, &schema).ok()?;
    let mut seen = BTreeSet::new();
    for row in upserts.iter_mut().chain(patches.iter_mut()) {
        let id = normalize_row_id(row, &mut schema).ok()?;
        if !seen.insert(id) {
            return None;
        }
    }
    if schema != current.schema {
        return None;
    }
    // Every attribute must already be in the schema: inference belongs to the serial path.
    for row in upserts.iter().chain(patches.iter()) {
        for (name, value) in row {
            validate_row_name(name, &schema).ok()?;
            if !value.is_null() && !schema.contains_key(name) {
                return None;
            }
        }
    }
    for row in &mut upserts {
        row.retain(|_, v| !v.is_null());
        normalize_document(row, &schema).ok()?;
        for (name, cfg) in &schema {
            if cfg
                .data_type
                .as_ref()
                .is_some_and(|t| t.dimensions().is_some())
                && row.get(name).is_none_or(Value::is_null)
            {
                return None;
            }
        }
    }
    for row in &mut patches {
        reject_vector_patch(row, &schema).ok()?;
        normalize_document(row, &schema).ok()?;
    }
    Some(Prepared {
        schema,
        upserts,
        patches,
        _permit: None,
    })
}
fn matching_ids(state: &NamespaceState, f: &Filter) -> Result<Vec<Id>, ApiError> {
    let mut out = vec![];
    for (id, doc) in &state.docs {
        if filter::matches(f, Some(doc), None, &state.schema)? {
            out.push(id.clone());
        }
    }
    Ok(out)
}
fn apply_patch(doc: &mut Document, patch: &Document) {
    for (k, v) in patch {
        if k == "id" {
            continue;
        }
        if v.is_null() {
            doc.remove(k);
        } else {
            doc.insert(k.clone(), v.clone());
        }
    }
}
fn validate_name(name: &str) -> Result<(), ApiError> {
    if name.is_empty() || name.len() > 128 || name.starts_with('$') {
        return Err(ApiError::bad(
            "attribute names must contain 1–128 bytes and cannot start with $",
        ));
    }
    Ok(())
}
/// Generated native-embedding vector columns are named `$embed_<source>` (matching turbopuffer).
/// Allow that exact generated name in schema writes while rejecting arbitrary `$`-prefixed names.
fn validate_schema_name(
    name: &str,
    current: &Schema,
    changes: &std::collections::BTreeMap<String, SchemaInput>,
) -> Result<(), ApiError> {
    if validate_name(name).is_ok() {
        return Ok(());
    }
    if name.len() <= 128
        && let Some(source) = name.strip_prefix("$embed_")
    {
        let declared_in_changes = changes.get(source).is_some_and(|c| {
            c.expanded()
                .embed_spec()
                .is_some_and(|spec| spec.target(source) == name)
        });
        let existing = current.contains_key(name)
            || current
                .get(source)
                .and_then(AttributeSchema::embed_spec)
                .is_some_and(|spec| spec.target(source) == name);
        if declared_in_changes || existing {
            return Ok(());
        }
    }
    validate_name(name)
}
/// Allow a generated `$embed_<source>` column in row payloads once it exists in the namespace schema.
fn validate_row_name(name: &str, schema: &Schema) -> Result<(), ApiError> {
    if name.starts_with("$embed_") && name.len() <= 128 && schema.contains_key(name) {
        return Ok(());
    }
    validate_name(name)
}
fn normalize_row_id(row: &mut Document, schema: &mut Schema) -> Result<Id, ApiError> {
    let value = row
        .get_mut("id")
        .ok_or_else(|| ApiError::bad("row is missing id"))?;
    let id = normalize_id(value, schema)?;
    if let Id::String(text) = &id
        && value.as_str() != Some(text.as_str())
    {
        *value = Value::String(text.clone());
    }
    Ok(id)
}

fn normalize_id(value: &Value, schema: &mut Schema) -> Result<Id, ApiError> {
    let mut id = if let Some(number) = value.as_u64() {
        Id::Uint(number)
    } else if let Some(text) = value.as_str() {
        Id::String(text.to_owned())
    } else {
        return Err(ApiError::bad("id must be a uint, UUID, or string"));
    };
    id.validate()?;
    if !schema.contains_key("id") {
        let t = match id {
            Id::Uint(_) => ScalarType::Uint,
            Id::String(_) => ScalarType::String,
        };
        schema.insert("id".into(), AttributeSchema::new(AttributeType::Scalar(t)));
    }
    match (&id, schema["id"].data_type.as_ref()) {
        (Id::Uint(_), Some(AttributeType::Scalar(ScalarType::Uint)))
        | (Id::String(_), Some(AttributeType::Scalar(ScalarType::String))) => {}
        (Id::String(s), Some(AttributeType::Scalar(ScalarType::Uuid))) => {
            id = Id::String(
                uuid::Uuid::parse_str(s)
                    .map_err(|_| ApiError::bad("invalid UUID id"))?
                    .to_string(),
            );
        }
        _ => {
            return Err(ApiError::bad(
                "namespace ID type does not match; mixed ID types are not allowed",
            ));
        }
    }
    Ok(id)
}
fn normalize_document(doc: &mut Document, schema: &Schema) -> Result<(), ApiError> {
    for (name, value) in doc.iter_mut() {
        if value.is_null() {
            continue;
        }
        let cfg = schema.get(name).ok_or_else(|| {
            ApiError::bad(format!(
                "cannot infer type of '{name}'; declare it in schema"
            ))
        })?;
        // Keep dense vectors compact in the WAL and its resident overlay. Internal
        // base64 always contains f32 values, including values rounded for f16 storage.
        // Decode, validate, and encode once, without building a JSON number per element.
        if let Some(AttributeType::Vector { dimensions, f16 }) = &cfg.data_type {
            if !f16 && let Some(encoded) = value.as_str() {
                check_dimensions(base64_vector_dimensions(encoded)?, *dimensions)?;
            } else {
                let normalized = normalize_vector(value, *dimensions, *f16)?;
                *value = Value::String(encode_vector(&normalized, false));
            }
            continue;
        }
        *value = normalize_value(
            value,
            cfg.data_type.as_ref().expect("normalized schema type"),
        )?;
    }
    validate_document_size(doc, schema)
}
// Measure logical values after normalization, independent of JSON escaping and wire encoding.
fn value_bytes(value: &Value, t: &AttributeType) -> usize {
    if value.is_null() {
        return 0;
    }
    match t {
        AttributeType::Scalar(ScalarType::String) => value.as_str().map_or(0, str::len),
        AttributeType::Scalar(ScalarType::Bytes) => value.as_str().map_or(0, |s| {
            s.len() / 4 * 3 - s.bytes().rev().take_while(|b| *b == b'=').count()
        }),
        AttributeType::Scalar(ScalarType::Bool) => 1,
        AttributeType::Scalar(ScalarType::Uuid) => 16,
        AttributeType::Scalar(_) => 8,
        AttributeType::Vector { dimensions, f16 } => dimensions * if *f16 { 2 } else { 4 },
        AttributeType::VectorI8 { dimensions } => *dimensions,
        AttributeType::MultiVector { dimensions } => {
            value.as_array().map_or(0, |v| v.len() * dimensions * 4)
        }
        AttributeType::SparseVector => value
            .as_object()
            .map_or(0, |v| v.keys().map(|k| k.len() + 2).sum()),
        AttributeType::Array(scalar) => value.as_array().map_or(0, |v| {
            v.iter()
                .map(|v| value_bytes(v, &AttributeType::Scalar(*scalar)))
                .sum()
        }),
    }
}
fn validate_document_size(doc: &Document, schema: &Schema) -> Result<(), ApiError> {
    let mut total = 0usize;
    for (name, value) in doc {
        if value.is_null() {
            continue;
        }
        let cfg = &schema[name];
        let t = cfg.data_type.as_ref().expect("normalized schema type");
        let size = value_bytes(value, t);
        if size > 8 * 1024 * 1024 {
            return Err(ApiError::bad("attribute value exceeds 8 MiB"));
        }
        if cfg.filterable == Some(true) {
            let largest = match t {
                AttributeType::Array(scalar) => value
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|v| value_bytes(v, &AttributeType::Scalar(*scalar)))
                    .max()
                    .unwrap_or(0),
                _ => size,
            };
            if largest > 4096 {
                return Err(ApiError::bad("filterable value exceeds 4 KiB"));
            }
        }
        total += name.len() + size;
        if total > 64 * 1024 * 1024 {
            return Err(ApiError::bad("document exceeds 64 MiB"));
        }
    }
    Ok(())
}

/// Decode a dense vector (array or base64), check its dimensions, and round it to f16 when
/// the attribute is stored that way. The result holds exactly the f32 values to store.
fn normalize_vector(value: &Value, dimensions: usize, f16: bool) -> Result<Vec<f32>, ApiError> {
    let mut v = decode_vector(value)?;
    check_dimensions(v.len(), dimensions)?;
    if f16 {
        for n in &mut v {
            *n = half::f16::from_f32(*n).to_f32();
            if !n.is_finite() {
                return Err(ApiError::bad("vector value exceeds f16 range"));
            }
        }
    }
    Ok(v)
}

fn check_dimensions(got: usize, expected: usize) -> Result<(), ApiError> {
    if got != expected {
        return Err(ApiError::bad(format!(
            "invalid vector dimensions: expected {expected}, got {got}"
        )));
    }
    Ok(())
}

/// Validate and canonicalize a non-null attribute or filter operand.
pub(crate) fn normalize_value(value: &Value, t: &AttributeType) -> Result<Value, ApiError> {
    use base64::Engine as _;
    if value.is_null() {
        return Ok(Value::Null);
    }
    let mismatch = || ApiError::bad(format!("attribute value does not match type {t}"));
    match t {
        AttributeType::SparseVector => Ok(serde_json::from_str(
            &serde_json::to_string(&decode_sparse(value)?).expect("sparse vector serializes"),
        )
        .expect("valid JSON")),
        AttributeType::MultiVector { dimensions } => {
            let vectors = value.as_array().ok_or_else(|| {
                ApiError::bad("multi-vector value must be an array of f32 vectors")
            })?;
            vectors
                .iter()
                .map(|v| {
                    if !v.is_array() {
                        return Err(ApiError::bad(
                            "multi-vector arrays do not support base64 encoding",
                        ));
                    }
                    normalize_value(
                        v,
                        &AttributeType::Vector {
                            dimensions: *dimensions,
                            f16: false,
                        },
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array)
        }
        AttributeType::VectorI8 { dimensions } => {
            let v = decode_vector(value)?;
            if v.len() != *dimensions {
                return Err(ApiError::bad(format!(
                    "invalid vector dimensions: expected {dimensions}, got {}",
                    v.len()
                )));
            }
            if v.iter()
                .any(|x| x.fract() != 0.0 || !(-128.0..=127.0).contains(x))
            {
                return Err(ApiError::bad("an invalid i8 value was passed"));
            }
            Ok(json!(v.iter().map(|x| *x as i8).collect::<Vec<_>>()))
        }
        AttributeType::Vector { dimensions, f16 } => {
            Ok(json!(normalize_vector(value, *dimensions, *f16)?))
        }
        AttributeType::Array(s) => {
            let values = value.as_array().ok_or_else(mismatch)?;
            Ok(Value::Array(
                values
                    .iter()
                    .map(|v| {
                        if v.is_null() {
                            Err(mismatch())
                        } else {
                            normalize_value(v, &AttributeType::Scalar(*s))
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ))
        }
        AttributeType::Scalar(s) => Ok(match s {
            ScalarType::String => json!(value.as_str().ok_or_else(mismatch)?),
            ScalarType::Int => json!(value.as_i64().ok_or_else(mismatch)?),
            ScalarType::Uint => json!(value.as_u64().ok_or_else(mismatch)?),
            ScalarType::Float => json!(value.as_f64().ok_or_else(mismatch)?),
            ScalarType::Bool => json!(value.as_bool().ok_or_else(mismatch)?),
            ScalarType::Uuid => json!(
                uuid::Uuid::parse_str(value.as_str().ok_or_else(mismatch)?)
                    .map_err(|_| mismatch())?
                    .to_string()
            ),
            ScalarType::Datetime => {
                let ms = datetime_millis(value.as_str().ok_or_else(mismatch)?)?;
                json!(
                    chrono::DateTime::from_timestamp_millis(ms)
                        .ok_or_else(mismatch)?
                        .to_rfc3339_opts(chrono::SecondsFormat::Nanos, true)
                )
            }
            ScalarType::Bytes => {
                let v = value.as_str().ok_or_else(mismatch)?;
                base64::prelude::BASE64_STANDARD
                    .decode(v)
                    .map_err(|_| mismatch())?;
                json!(v)
            }
        }),
    }
}
fn expand_rows(
    rows: &Option<Vec<WriteDocument>>,
    columns: &Option<WriteDocument>,
    schema: &Schema,
) -> Result<Vec<Document>, ApiError> {
    if rows.as_ref().is_none_or(Vec::is_empty) {
        return columns
            .as_ref()
            .map(|columns| columns_to_rows(columns, schema, true))
            .unwrap_or_else(|| Ok(Vec::new()));
    }
    let mut rows: Vec<_> = rows
        .iter()
        .flatten()
        .map(|row| row.row(Some(schema)))
        .collect();
    if let Some(columns) = columns {
        rows.extend(columns_to_rows(columns, schema, true)?);
    }
    Ok(rows)
}

pub(crate) fn columns_to_rows(
    columns: &WriteDocument,
    schema: &Schema,
    pack: bool,
) -> Result<Vec<Document>, ApiError> {
    let mut columns = columns.columns();
    let ids = columns
        .remove("id")
        .and_then(WriteValue::array)
        .ok_or_else(|| ApiError::bad("columnar write requires an id array"))?;
    let count = ids.len();
    let mut rows: Vec<_> = ids
        .map(|id| {
            let mut d = Document::new();
            d.insert("id".into(), id.json());
            d
        })
        .collect();
    for (name, values) in columns {
        let dims = schema
            .get(name)
            .and_then(|s| s.data_type.as_ref())
            .and_then(AttributeType::dimensions);
        if (dims.is_some() || name == "vector")
            && (values.string().is_some()
                || values.array().and_then(|mut a| a.next()?.float()).is_some())
        {
            let vector = values.flat_vector()?;
            let width = dims
                .or_else(|| (count > 0 && vector.len() % count == 0).then(|| vector.len() / count))
                .ok_or_else(|| ApiError::bad("flat vector column has invalid dimensions"))?;
            if width == 0 || vector.len() != width * count {
                return Err(ApiError::bad(
                    "flat vector column length does not match id column",
                ));
            }
            let dense = pack && packs_dense(name, schema);
            for (row, chunk) in rows.iter_mut().zip(vector.chunks(width)) {
                let value = if dense {
                    Value::String(encode_vector(chunk, false))
                } else {
                    json!(chunk)
                };
                row.insert(name.to_owned(), value);
            }
            continue;
        }
        let values = values
            .array()
            .ok_or_else(|| ApiError::bad("columns must be arrays"))?;
        if values.len() != count {
            return Err(ApiError::bad("column lengths must match id column"));
        }
        for (row, value) in rows.iter_mut().zip(values) {
            row.insert(
                name.to_owned(),
                value.row_value(name, pack.then_some(schema)),
            );
        }
    }
    Ok(rows)
}

fn reject_vector_patch(patch: &Document, schema: &Schema) -> Result<(), ApiError> {
    if patch.keys().any(|name| {
        schema
            .get(name)
            .and_then(|s| s.data_type.as_ref())
            .is_some_and(|t| t.dimensions().is_some())
    }) {
        return Err(ApiError::bad("vector attributes cannot be patched"));
    }
    if patch
        .keys()
        .any(|name| schema.get(name).is_some_and(|s| s.embed_spec().is_some()))
    {
        return Err(ApiError::bad(
            "embedded attributes cannot be patched; upsert the document instead",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod prenormalize_tests {
    use super::*;

    fn state() -> NamespaceState {
        let mut state = NamespaceState::default();
        let schema: Schema = serde_json::from_value(json!({
            "id": {"type": "uint"},
            "n": {"type": "int", "filterable": true},
            "v": {"type": "[3]f16", "ann": true},
        }))
        .unwrap();
        let batch = WriteBatch {
            upserts: vec![
                serde_json::from_value(
                    json!({"id": 1, "n": 5, "v": encode_vector(&[1.0, 2.0, 3.0], false)}),
                )
                .unwrap(),
            ],
            deletes: vec![],
            schema,
            distance_metric: DistanceMetric::default(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
        };
        state.apply(&batch, 1);
        state
    }

    fn request(body: Value) -> PackedWriteRequest {
        serde_json::from_value(body).unwrap()
    }

    fn same(state: &NamespaceState, body: Value) {
        let request = request(body);
        let pre = pre_normalize(&request, state).expect("a plain write normalizes early");
        let (a, ra) = prepare(state, &request, None, None, Some(pre)).unwrap();
        let (b, rb) = prepare(state, &request, None, None, None).unwrap();
        assert_eq!(a.upserts, b.upserts);
        assert_eq!(a.deletes, b.deletes);
        assert_eq!(a.schema, b.schema);
        assert_eq!(
            serde_json::to_value(ra).unwrap(),
            serde_json::to_value(rb).unwrap()
        );
    }

    #[test]
    fn early_normalization_gives_the_serial_path_result() {
        let state = state();
        same(
            &state,
            json!({"upsert_rows": [{"id": 2, "n": 7, "v": [0.5, 0.25, 1.0]}, {"id": 1, "n": null, "v": [1, 2, 3]}]}),
        );
        same(
            &state,
            json!({"upsert_columns": {"id": [3, 4], "n": [1, 2], "v": [[1, 0, 0], [0, 1, 0]]}}),
        );
        same(
            &state,
            json!({"patch_rows": [{"id": 1, "n": 9}, {"id": 99, "n": 1}]}),
        );
        same(&state, json!({"patch_columns": {"id": [1], "n": [null]}}));
        same(
            &state,
            json!({"upsert_rows": [{"id": 5, "n": 1, "v": [1, 1, 1]}], "upsert_condition": ["n", "Lt", 3]}),
        );
    }

    #[test]
    fn anything_that_could_change_the_schema_or_fail_stays_on_the_serial_path() {
        let state = state();
        for body in [
            json!({"upsert_rows": [{"id": 2, "n": 7, "v": [1, 1, 1], "new": "attribute"}]}),
            json!({"upsert_rows": [{"id": 2, "n": "text", "v": [1, 1, 1]}]}),
            json!({"upsert_rows": [{"id": 2, "n": 1}]}),
            json!({"upsert_rows": [{"id": 2, "n": 1, "v": [1, 1]}]}),
            json!({"upsert_rows": [{"id": 2, "n": 1, "v": [1, 1, 1]}, {"id": 2, "n": 2, "v": [1, 1, 1]}]}),
            json!({"upsert_rows": [{"id": "string-id", "n": 1, "v": [1, 1, 1]}]}),
            json!({"schema": {"n": {"filterable": false}}, "upsert_rows": [{"id": 2, "n": 1, "v": [1, 1, 1]}]}),
            json!({"deletes": [1]}),
            json!({"patch_rows": [{"id": 1, "v": [1, 1, 1]}]}),
        ] {
            assert!(
                pre_normalize(&request(body.clone()), &state).is_none(),
                "{body}"
            );
        }
        assert!(
            pre_normalize(
                &request(json!({"upsert_rows": [{"id": 1}]})),
                &NamespaceState::default()
            )
            .is_none()
        );
    }

    #[test]
    fn rows_normalized_for_another_schema_are_ignored() {
        let state = state();
        let request = request(json!({"upsert_rows": [{"id": 2, "n": 7, "v": [1, 1, 1]}]}));
        let pre = pre_normalize(&request, &state).unwrap();
        // An earlier in-flight write added an attribute: the schema this write evaluates against differs.
        let mut moved = state.clone();
        moved.schema.insert(
            "later".into(),
            AttributeSchema::new(AttributeType::Scalar(ScalarType::String)),
        );
        let (batch, _) = prepare(&moved, &request, None, None, Some(pre)).unwrap();
        assert!(batch.schema.contains_key("later"));
        assert_eq!(batch.upserts.len(), 1);
    }
}
