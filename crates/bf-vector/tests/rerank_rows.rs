//! A rerank reads its candidates' stored vectors as rows: the reader is told how many bytes a row
//! holds, so a caching reader can cache blocks the size of a row (Round QM1).
use bf_vector::{BuildParams, Bytes, Index, IndexBuilder, Metric, RangeRead, VectorType};
use std::{
    io,
    ops::Range,
    sync::{Arc, Mutex},
};

/// An in-memory object that records the row size of every row read.
struct Rows {
    bytes: Bytes,
    units: Arc<Mutex<Vec<usize>>>,
    sparse: Arc<Mutex<usize>>,
}

impl RangeRead for Rows {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }
    async fn read(&self, range: Range<u64>) -> io::Result<Bytes> {
        Ok(self.bytes.slice(range.start as usize..range.end as usize))
    }
    async fn read_batch_sparse(&self, ranges: Vec<Range<u64>>) -> io::Result<Vec<Bytes>> {
        *self.sparse.lock().unwrap() += 1;
        self.read_batch(ranges).await
    }
    async fn read_batch_rows(
        &self,
        ranges: Vec<Range<u64>>,
        unit: usize,
    ) -> io::Result<Vec<Bytes>> {
        self.units.lock().unwrap().push(unit);
        self.read_batch(ranges).await
    }
}

#[tokio::test]
async fn rerank_reads_vectors_as_rows_of_the_stored_width() {
    for (dims, vector_type, width) in [(24, VectorType::F16, 48), (24, VectorType::F32, 96)] {
        let vectors = (0..60u32)
            .map(|row| {
                (
                    row,
                    (0..dims)
                        .map(|d| {
                            half::f16::from_f32(((row as usize * 31 + d * 7) as f32 * 0.13).sin())
                                .to_f32()
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        let blob = IndexBuilder::new(dims, Metric::CosineDistance)
            .unwrap()
            .vector_type(vector_type)
            .params(BuildParams {
                flat_threshold: 0,
                clusters: Some(3),
                ..Default::default()
            })
            .build(&vectors)
            .unwrap();
        let units = Arc::new(Mutex::new(Vec::new()));
        let sparse = Arc::new(Mutex::new(0));
        let reader = Rows {
            bytes: Bytes::from(blob.clone()),
            units: units.clone(),
            sparse: sparse.clone(),
        };
        let counted = Index::open(reader).await.unwrap();
        let plain = Index::open(Bytes::from(blob)).await.unwrap();
        let locations = plain
            .locations(None)
            .into_iter()
            .step_by(3)
            .collect::<Vec<_>>();
        let query = vectors[5].1.clone();
        let expected = plain
            .rerank_candidates(&query, 10, locations.clone())
            .await
            .unwrap();
        let got = counted
            .rerank_candidates(&query, 10, locations)
            .await
            .unwrap();
        assert_eq!(got, expected);
        let units = units.lock().unwrap();
        assert!(!units.is_empty(), "the rerank read no rows");
        assert!(
            units.iter().all(|u| *u == width),
            "rows are {width} bytes, got {units:?}"
        );
        assert_eq!(
            *sparse.lock().unwrap(),
            0,
            "vectors are rows, not sparse ranges"
        );
    }
}
