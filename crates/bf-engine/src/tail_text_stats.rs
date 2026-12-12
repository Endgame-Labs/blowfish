//! BM25 statistics of the unindexed tail, kept between queries instead of recounted by each one.
//!
//! A query needs the tail's document count, total length, and document frequency of its few
//! terms, per text field. Walking every tail row and binary-searching each query term in it cost
//! rows times terms per query (about 360 ms of a 600 to 990 ms query on a 300,000-row tail). The
//! counts depend only on the tail, so this keeps them: per field, the document count, the total
//! length, and a term-to-document-frequency map over the whole tail. A query looks up its terms.
//!
//! The index remembers the tail it counted (a structurally shared clone of the row map). The
//! next query diffs its own tail against that one, which visits only what changed (`imbl` skips
//! shared nodes), and applies the changes as signed deltas: replaced and deleted rows subtract
//! their old analysis, new and replaced rows add theirs. The counts are integers, so the result is
//! exactly what a fresh walk gives. When the changes outnumber the tail's rows (a publication
//! drained it, or the schema changed), the index is rebuilt from the current rows instead.
//!
//! One index per namespace, shared by all its snapshots through [`crate::NamespaceState`], and
//! updated under its lock, so concurrent queries build it once rather than each walking the tail.
//! It holds no more than one analysis's worth of terms for each distinct term in the tail, which
//! the resident analysis of those rows (already inside the tail's memory amplification) exceeds.
//! It retains the previous tail's row map only until the next sync, and drops itself once writes
//! since the last sync outnumber the tail's rows ([`TailTextStats::note_writes`]), so a flushed
//! or churned tail is not kept alive by an idle index.
use crate::text::QueryTerms;
use crate::text_tail::{Analysis, Analyzer};
use bf_types::{Document, Id};
use bf_wal::NamespaceStats;
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

#[derive(Default)]
pub(crate) struct TailTextStats {
    index: Mutex<Option<Index>>,
    writes: AtomicU64,
}

struct Index {
    key: Arc<str>,
    docs: imbl::OrdMap<Id, Arc<Document>>,
    fields: HashMap<String, Field>,
}

#[derive(Default)]
struct Field {
    documents: u64,
    total_length: u64,
    document_frequencies: HashMap<Box<str>, u64>,
}

impl Field {
    fn add_row(&mut self, terms: &bf_text::DocumentTerms) {
        self.documents += 1;
        self.total_length += u64::from(terms.len().max(1));
        for (term, _) in terms.terms() {
            match self.document_frequencies.get_mut(term) {
                Some(count) => *count += 1,
                None => {
                    self.document_frequencies.insert(term.into(), 1);
                }
            }
        }
    }
    fn merge(&mut self, other: Field) {
        self.documents += other.documents;
        self.total_length += other.total_length;
        for (term, count) in other.document_frequencies {
            *self.document_frequencies.entry(term).or_default() += count;
        }
    }
    fn subtract(&mut self, other: Field) {
        self.documents = self.documents.saturating_sub(other.documents);
        self.total_length = self.total_length.saturating_sub(other.total_length);
        for (term, count) in other.document_frequencies {
            if let Some(have) = self.document_frequencies.get_mut(&term) {
                *have = have.saturating_sub(count);
                if *have == 0 {
                    self.document_frequencies.remove(&term);
                }
            }
        }
    }
}

/// The counts of a set of row analyses, per field.
fn tally(rows: &[Arc<Analysis>]) -> HashMap<String, Field> {
    let mut fields: HashMap<String, Field> = HashMap::new();
    for row in rows {
        for (name, terms) in &row.fields {
            match fields.get_mut(name) {
                Some(field) => field.add_row(terms),
                None => fields.entry(name.clone()).or_default().add_row(terms),
            }
        }
    }
    fields
}

/// [`tally`], with large sets counted in parallel chunks on the query pool and merged.
fn tally_parallel(rows: &[Arc<Analysis>]) -> HashMap<String, Field> {
    use rayon::prelude::*;
    if rows.len() < 4096 || !crate::fan_out() {
        return tally(rows);
    }
    let pool = crate::query_worker::workers();
    let chunks = pool.current_num_threads().saturating_sub(1).max(1);
    let parts: Vec<_> = pool.install(|| {
        rows.par_chunks(rows.len().div_ceil(chunks))
            .map(tally)
            .collect()
    });
    let mut total: HashMap<String, Field> = HashMap::new();
    for part in parts {
        for (name, field) in part {
            total.entry(name).or_default().merge(field);
        }
    }
    total
}

impl TailTextStats {
    /// Note `rows` upserts and deletes applied to the namespace. Once they outnumber the rows
    /// the index counted, the next sync would rebuild anyway, so drop the index (and the old row
    /// map it holds) now.
    pub(crate) fn note_writes(&self, rows: usize) {
        let seen = self.writes.fetch_add(rows as u64, Ordering::Relaxed) + rows as u64;
        let mut index = self.index.lock().unwrap_or_else(|e| e.into_inner());
        if index
            .as_ref()
            .is_some_and(|index| seen > index.docs.len() as u64)
        {
            *index = None;
        }
    }

    /// Forget the counted tail (a publication has drained it).
    pub(crate) fn clear(&self) {
        *self.index.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Add the tail's document count, total length, and the document frequency of each term in
    /// `terms` to `stats`.
    pub(crate) fn adjust(
        &self,
        analyzer: &Analyzer,
        docs: &imbl::OrdMap<Id, Arc<Document>>,
        terms: &QueryTerms,
        stats: &mut NamespaceStats,
    ) {
        let mut guard = self.index.lock().unwrap_or_else(|e| e.into_inner());
        self.writes.store(0, Ordering::Relaxed);
        let index = match guard.as_mut() {
            Some(index) if index.key == *analyzer.key() => index,
            _ => guard.insert(Index {
                key: analyzer.key().clone(),
                docs: Default::default(),
                fields: HashMap::new(),
            }),
        };
        index.sync(analyzer, docs);
        for (name, field) in &index.fields {
            if field.documents == 0 {
                continue;
            }
            let out = stats.text.entry(name.clone()).or_default();
            out.documents += field.documents;
            out.total_length += field.total_length;
            for term in terms.get(name).into_iter().flatten() {
                if let Some(count) = field.document_frequencies.get(term.as_str()) {
                    *out.document_frequencies.entry(term.clone()).or_default() += count;
                }
            }
        }
    }

    #[cfg(test)]
    fn resident_terms(&self) -> usize {
        let guard = self.index.lock().unwrap();
        guard.as_ref().map_or(0, |index| {
            index
                .fields
                .values()
                .map(|f| f.document_frequencies.len())
                .sum()
        })
    }
}

impl Index {
    fn sync(&mut self, analyzer: &Analyzer, docs: &imbl::OrdMap<Id, Arc<Document>>) {
        let mut old: Vec<&Arc<Document>> = Vec::new();
        let mut new: Vec<&Arc<Document>> = Vec::new();
        for item in self.docs.diff(docs) {
            match item {
                imbl::ordmap::DiffItem::Add(_, doc) => new.push(doc),
                imbl::ordmap::DiffItem::Remove(_, doc) => old.push(doc),
                imbl::ordmap::DiffItem::Update { old: o, new: n } => {
                    old.push(o.1);
                    new.push(n.1);
                }
            }
        }
        if old.len() + new.len() > docs.len() {
            // Cheaper, and the only way to drop what a drained tail left behind.
            self.fields.clear();
            old.clear();
            new = docs.values().collect();
        }
        if !old.is_empty() {
            let rows = analyzer.analyze_all(&old);
            for (name, field) in tally_parallel(&rows) {
                if let Some(have) = self.fields.get_mut(&name) {
                    have.subtract(field);
                }
            }
            self.fields.retain(|_, field| field.documents > 0);
        }
        if !new.is_empty() {
            let rows = analyzer.analyze_all(&new);
            for (name, field) in tally_parallel(&rows) {
                self.fields.entry(name).or_default().merge(field);
            }
        }
        self.docs = docs.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bf_types::Schema;
    use serde_json::json;

    fn schema() -> Schema {
        serde_json::from_value(json!({
            "text":{"type":"string","full_text_search":true},
            "other":{"type":"[]string","full_text_search":true}
        }))
        .unwrap()
    }

    fn row(rnd: &mut impl FnMut() -> u64, id: u64) -> Arc<Document> {
        let words = [
            "red", "fox", "blue", "a", "prefix", "été", "zz", "w1", "w2", "w3",
        ];
        let text = |rnd: &mut dyn FnMut() -> u64| {
            (0..rnd() % 9)
                .map(|_| words[(rnd() % words.len() as u64) as usize])
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut doc = json!({"id": id});
        match rnd() % 4 {
            0 => {}
            1 => doc["text"] = json!(null),
            _ => doc["text"] = json!(text(rnd)),
        }
        if rnd().is_multiple_of(2) {
            doc["other"] = json!([text(rnd), text(rnd)]);
        }
        Arc::new(serde_json::from_value(doc).unwrap())
    }

    /// The pre-index walk: tokenize every row and count it, as `adjust_reference` does.
    fn oracle(schema: &Schema, docs: &imbl::OrdMap<Id, Arc<Document>>) -> NamespaceStats {
        let mut stats = NamespaceStats::default();
        for doc in docs.values() {
            crate::text::tests::adjust_reference(&mut stats, doc, schema, true);
        }
        stats
    }

    fn via_index(
        slot: &TailTextStats,
        schema: &Schema,
        docs: &imbl::OrdMap<Id, Arc<Document>>,
        terms: &QueryTerms,
    ) -> NamespaceStats {
        let mut stats = NamespaceStats::default();
        slot.adjust(&Analyzer::new(schema), docs, terms, &mut stats);
        stats
    }

    /// Randomized inserts, replaces, and deletes (with drains between): the kept index gives
    /// exactly the counts of a fresh walk, for snapshots taken in order and out of order.
    #[test]
    fn index_matches_a_fresh_walk_across_inserts_replaces_deletes_and_drains() {
        let schema = schema();
        let mut x: u64 = 0x9E3779B97F4A7C15;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let terms: QueryTerms = [
            (
                "text".to_owned(),
                ["red", "fox", "été", "missing"].map(String::from).into(),
            ),
            ("other".to_owned(), ["blue", "w1"].map(String::from).into()),
        ]
        .into();
        let slot = TailTextStats::default();
        let mut docs: imbl::OrdMap<Id, Arc<Document>> = Default::default();
        let mut history = vec![];
        for step in 0..400u64 {
            for _ in 0..rnd() % 40 {
                let id = rnd() % 300;
                match rnd() % 5 {
                    0 => {
                        docs.remove(&Id::Uint(id));
                    }
                    _ => {
                        docs.insert(Id::Uint(id), row(&mut rnd, id));
                    }
                }
            }
            if step % 97 == 96 {
                docs = docs
                    .iter()
                    .filter(|_| rnd() % 4 == 0)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
            }
            if step % 7 == 0 {
                history.push(docs.clone());
            }
            let want = oracle(&schema, &docs);
            let got = via_index(&slot, &schema, &docs, &terms);
            for name in ["text", "other"] {
                let w = want.text.get(name).cloned().unwrap_or_default();
                let g = got.text.get(name).cloned().unwrap_or_default();
                assert_eq!(
                    (w.documents, w.total_length),
                    (g.documents, g.total_length),
                    "{name} step {step}"
                );
                for term in &terms[name] {
                    assert_eq!(
                        w.document_frequencies.get(term).copied().unwrap_or(0),
                        g.document_frequencies.get(term).copied().unwrap_or(0),
                        "{name}.{term} step {step}"
                    );
                }
            }
            if step % 50 == 49 {
                // An older snapshot (an eventual read racing a newer one) is counted exactly too.
                let old = &history[(rnd() % history.len() as u64) as usize];
                let want = oracle(&schema, old);
                let got = via_index(&slot, &schema, old, &terms);
                assert_eq!(
                    want.text.get("text").map(|f| f.documents),
                    got.text.get("text").map(|f| f.documents)
                );
                assert_eq!(
                    want.text.get("other").map(|f| f.total_length),
                    got.text.get("other").map(|f| f.total_length)
                );
            }
        }
        // The vocabulary kept is the tail's: a drained tail leaves nothing.
        assert!(slot.resident_terms() > 0);
        via_index(&slot, &schema, &Default::default(), &terms);
        assert_eq!(slot.resident_terms(), 0);
    }

    /// Writes beyond the tail's size release the old row map instead of keeping it alive.
    #[test]
    fn churn_since_the_last_sync_drops_the_index() {
        let schema = schema();
        let slot = TailTextStats::default();
        let doc =
            Arc::new(serde_json::from_value::<Document>(json!({"id":1,"text":"red"})).unwrap());
        let mut docs: imbl::OrdMap<Id, Arc<Document>> =
            [(Id::Uint(1), doc.clone())].into_iter().collect();
        via_index(&slot, &schema, &docs, &QueryTerms::new());
        drop(std::mem::take(&mut docs));
        assert_eq!(
            Arc::strong_count(&doc),
            2,
            "the index holds the tail it counted"
        );
        slot.note_writes(1);
        assert_eq!(
            Arc::strong_count(&doc),
            2,
            "one write is within the tail's size"
        );
        slot.note_writes(1);
        assert_eq!(
            Arc::strong_count(&doc),
            1,
            "the index let go of the old tail"
        );
    }
}
