//! The single ANN object preserves codes, vectors, filters, and exact results.
use bf_vector::{
    BuildParams, Bytes, Directory, Fragment, Index, IndexBuilder, Membership, Metric,
    RoaringBitmap, SearchParams, VectorType,
};

fn rows(n: usize, dims: usize, sparse: bool) -> Vec<(u32, Vec<f32>)> {
    (0..n)
        .map(|i| {
            (
                if sparse { i as u32 * 17 + 7 } else { i as u32 },
                (0..dims)
                    .map(|d| ((i * 7919 + d * 104729) as f64).sin() as f32)
                    .collect(),
            )
        })
        .collect()
}

#[tokio::test]
async fn single_object_preserves_payloads_and_filtered_results() {
    for metric in [Metric::CosineDistance, Metric::EuclideanSquared] {
        for dtype in [VectorType::F32, VectorType::F16, VectorType::I8] {
            let mut data = rows(1500, 32, false);
            if dtype == VectorType::I8 {
                for (_, v) in &mut data {
                    for x in v {
                        *x = (*x * 100.).round();
                    }
                }
            }
            let legacy = IndexBuilder::new(32, metric)
                .unwrap()
                .params(BuildParams {
                    flat_threshold: 64,
                    ..Default::default()
                })
                .vector_type(dtype)
                .build(&data)
                .unwrap();
            let old = Index::open(Bytes::from(legacy.clone())).await.unwrap();
            let (object, meta) = Fragment::build_ann(&legacy).unwrap();
            assert_eq!(bf_vector::metadata_len(&object).unwrap(), meta);
            assert_eq!(&object[..8], b"BFANN002");
            let new = Index::open_with_metadata_len(Bytes::from(object.clone()), meta)
                .await
                .unwrap();
            assert_eq!(old.len(), new.len());
            let dir = Directory::decode(
                &Directory::build(&[(
                    "s".into(),
                    "ann.bfa".into(),
                    "ann.bfa".into(),
                    Fragment::decode(&object[..meta as usize]).unwrap(),
                )])
                .unwrap()
                .unwrap(),
            )
            .unwrap();
            let seg = &dir.segments()[0];
            let member = seg.membership.clone().unwrap();
            assert!(member.end < meta, "membership is resident");
            let membership = Membership::decode(
                &object[member.start as usize..member.end as usize],
                seg.rows,
                seg.clusters,
            )
            .unwrap();
            let allowed: RoaringBitmap = (0..1500).filter(|r| r % 7 == 3).collect();
            assert_eq!(
                membership.counts(&allowed, seg.clusters),
                old.cluster_counts(Some(&allowed))
            );
            let partial = dir.partial_index(0, Bytes::from(object.clone())).unwrap();
            for cid in 0..old.cluster_count() {
                assert_eq!(
                    old.read_cluster_rows(cid).await.unwrap(),
                    new.read_cluster_rows(cid).await.unwrap()
                );
            }
            for e in dir.entries() {
                let old_codes = old.read_codes(&[e.cluster]).await.unwrap();
                let range = e.codes_range();
                assert_eq!(
                    old_codes[0].as_ref(),
                    &object[range.start as usize..range.end as usize]
                );
                assert_eq!(e.blob_range().end, e.codes_range().start);
                assert!(e.vectors_range().start >= meta);
            }
            for q in [1, 723] {
                for filter in [None, Some(&allowed)] {
                    let params = SearchParams {
                        nprobe: 16,
                        ..Default::default()
                    };
                    assert_eq!(
                        old.search(&data[q].1, 10, params, filter).await.unwrap(),
                        new.search(&data[q].1, 10, params, filter).await.unwrap()
                    );
                }
                assert_eq!(
                    old.exact_search(&data[q].1, 10, Some(&allowed))
                        .await
                        .unwrap(),
                    partial
                        .exact_at(&data[q].1, 10, membership.locations(&allowed, |_| true))
                        .await
                        .unwrap()
                );
            }
            let mut broken = object.clone();
            broken[dir.entries()[0].blob_range().start as usize] ^= 1;
            assert!(
                Index::open(Bytes::from(broken)).await.is_err(),
                "leaf blob CRC"
            );
            let mut broken = object.clone();
            broken[meta as usize - 5] ^= 1;
            assert!(Index::open(Bytes::from(broken)).await.is_err());
            let mut broken = object;
            let end = broken.len();
            broken[end - 1] ^= 1;
            assert!(Index::open(Bytes::from(broken)).await.is_err());
        }
    }
}

#[tokio::test]
async fn flat_empty_and_sparse_global_rows_round_trip() {
    for (n, sparse) in [(0, false), (10, false), (1500, true)] {
        let data = rows(n, 17, sparse);
        let legacy = IndexBuilder::new(17, Metric::EuclideanSquared)
            .unwrap()
            .build(&data)
            .unwrap();
        let old = Index::open(Bytes::from(legacy.clone())).await.unwrap();
        let (object, _) = Fragment::build_ann(&legacy).unwrap();
        let new = Index::open(Bytes::from(object)).await.unwrap();
        assert_eq!(old.len(), new.len());
        for c in 0..old.cluster_count() {
            assert_eq!(
                old.read_cluster_rows(c).await.unwrap(),
                new.read_cluster_rows(c).await.unwrap()
            );
        }
        assert_eq!(
            old.search(&[0.; 17], 10, SearchParams::default(), None)
                .await
                .unwrap(),
            new.search(&[0.; 17], 10, SearchParams::default(), None)
                .await
                .unwrap()
        );
    }
}

#[tokio::test]
async fn packed_projection_preserves_precision_sparse_rows_and_checksums() {
    for dtype in [VectorType::F16, VectorType::F32, VectorType::I8] {
        for n in [7, 1500] {
            let mut data = rows(n, 16, true);
            if dtype == VectorType::I8 {
                for (_, v) in &mut data {
                    for x in v {
                        *x = (*x * 100.).round();
                    }
                }
            }
            let source = IndexBuilder::new(16, Metric::CosineDistance)
                .unwrap()
                .vector_type(dtype)
                .build(&data)
                .unwrap();
            let (blob, metadata) = Fragment::build_ann(&source).unwrap();
            let index = Index::open_with_metadata_len(Bytes::from(blob.clone()), metadata)
                .await
                .unwrap();
            let wanted: RoaringBitmap = (0..n as u32 * 17 + 10).filter(|r| r % 3 == 1).collect();
            let (present, raw) = index.read_packed_rows(&wanted).await.unwrap();
            let mut expected = Vec::new();
            let mut expected_rows = Vec::new();
            for (row, v) in data.iter().filter(|(row, _)| wanted.contains(*row)) {
                expected_rows.push(*row);
                dtype.pack(v, 16, &mut expected).unwrap();
            }
            assert_eq!(present, expected_rows);
            assert_eq!(raw, expected);
            let dir = Directory::decode(
                &Directory::build(&[(
                    "s".into(),
                    "ann".into(),
                    "ann".into(),
                    Fragment::decode(&blob[..metadata as usize]).unwrap(),
                )])
                .unwrap()
                .unwrap(),
            )
            .unwrap();
            let mut corrupt = blob;
            let range = dir.entries()[0].vectors_range();
            corrupt[range.start as usize] ^= 1;
            let index = Index::open_with_metadata_len(Bytes::from(corrupt), metadata)
                .await
                .unwrap();
            let all = data.iter().map(|(r, _)| *r).collect();
            assert!(index.read_packed_rows(&all).await.is_err());
        }
    }
}

/// A slab repacked and renumbered (the rows of two merged segments, interleaved, then reversed)
/// returns the masked original's rows under the new numbers, at the same distances.
#[tokio::test]
async fn repacked_slab_renumbers_rows_and_keeps_every_score() {
    let data = rows(3000, 32, true);
    let legacy = IndexBuilder::new(32, Metric::CosineDistance)
        .unwrap()
        .params(BuildParams {
            flat_threshold: 64,
            ..Default::default()
        })
        .vector_type(VectorType::F16)
        .build(&data)
        .unwrap();
    let (object, meta) = Fragment::build_ann(&legacy).unwrap();
    let old = Index::open_with_metadata_len(Bytes::from(object.clone()), meta)
        .await
        .unwrap();
    let live: RoaringBitmap = data
        .iter()
        .map(|(id, _)| *id)
        .filter(|id| (id / 17) % 3 != 0)
        .collect();
    // Not order-preserving: a leaf's rows come out in a different order than they went in.
    let rename = |row: u32| live.contains(row).then(|| 1_000_000 - row);
    let repacked = Fragment::repack_ann(&object, meta, &rename)
        .unwrap()
        .unwrap();
    let new =
        Index::open_with_metadata_len(Bytes::from(repacked.object.clone()), repacked.metadata_len)
            .await
            .unwrap();
    assert_eq!(new.len(), live.len() as usize);
    let params = SearchParams {
        nprobe: 32,
        ..Default::default()
    };
    for q in [3, 400, 2500] {
        let masked = old
            .search(&data[q].1, 10, params, Some(&live))
            .await
            .unwrap();
        let renamed: Vec<_> = masked.iter().map(|(r, d)| (1_000_000 - r, *d)).collect();
        assert_eq!(
            renamed,
            new.search(&data[q].1, 10, params, None).await.unwrap()
        );
    }
    // Every leaf's vectors still belong to the row they are stored under.
    for cid in 0..new.cluster_count() {
        let (new_rows, new_vectors) = new.read_cluster_rows(cid).await.unwrap();
        assert!(new_rows.windows(2).all(|w| w[0] < w[1]));
        for (row, v) in new_rows
            .iter()
            .zip(new_vectors.chunks_exact(new.vector_row_bytes()))
        {
            let original = 1_000_000 - row;
            let (old_rows, old_vectors) = old
                .read_cluster_rows(
                    (0..old.cluster_count())
                        .find(|c| {
                            futures::executor::block_on(old.read_cluster_rows(*c))
                                .unwrap()
                                .0
                                .contains(&original)
                        })
                        .unwrap(),
                )
                .await
                .unwrap();
            let at = old_rows.iter().position(|r| *r == original).unwrap();
            let width = old.vector_row_bytes();
            assert_eq!(&old_vectors[at * width..(at + 1) * width], v);
        }
    }
}

/// A slab repacked to its live rows scans and reranks exactly as the old slab does under a mask of
/// those rows: the same ordered rows, the same distances, for every metric and vector type.
#[tokio::test]
async fn repacked_slab_matches_the_masked_original() {
    for metric in [Metric::CosineDistance, Metric::EuclideanSquared] {
        for dtype in [VectorType::F32, VectorType::F16, VectorType::I8] {
            let mut data = rows(3000, 32, true);
            if dtype == VectorType::I8 {
                for (_, v) in &mut data {
                    for x in v {
                        *x = (*x * 100.).round();
                    }
                }
            }
            let legacy = IndexBuilder::new(32, metric)
                .unwrap()
                .params(BuildParams {
                    flat_threshold: 64,
                    ..Default::default()
                })
                .vector_type(dtype)
                .build(&data)
                .unwrap();
            let (object, meta) = Fragment::build_ann(&legacy).unwrap();
            let old = Index::open_with_metadata_len(Bytes::from(object.clone()), meta)
                .await
                .unwrap();
            // Two of every five rows are dead, and one whole leaf is dead.
            let (leaf_rows, _) = old.read_cluster_rows(0).await.unwrap();
            let live: RoaringBitmap = data
                .iter()
                .map(|(id, _)| *id)
                .filter(|id| (id / 17) % 5 >= 2 && !leaf_rows.contains(id))
                .collect();
            let repacked = Fragment::repack_ann(&object, meta, &|r| live.contains(r).then_some(r))
                .unwrap()
                .expect("a blocked slab is repacked");
            assert_eq!(
                repacked.metadata_len,
                bf_vector::metadata_len(&repacked.object).unwrap()
            );
            assert_eq!(u64::from(repacked.rows), live.len());
            assert_eq!(repacked.dropped_clusters, 1);
            assert_eq!(repacked.dropped_rows, 3000 - live.len());
            assert!(repacked.object.len() < object.len() * 7 / 10);
            let new = Index::open_with_metadata_len(
                Bytes::from(repacked.object.clone()),
                repacked.metadata_len,
            )
            .await
            .unwrap();
            assert_eq!(new.len(), live.len() as usize);
            assert_eq!(new.row_ids(), live.iter().collect::<Vec<_>>());
            for cid in 0..old.cluster_count() {
                let (old_rows, old_vectors) = old.read_cluster_rows(cid).await.unwrap();
                if !(new.row_ids().iter().any(|r| old_rows.contains(r))) {
                    continue;
                }
                let (new_rows, new_vectors) = new.read_cluster_rows(cid).await.unwrap();
                let width = old.vector_row_bytes();
                let mut want = Vec::new();
                let mut want_rows = Vec::new();
                for (row, v) in old_rows.iter().zip(old_vectors.chunks_exact(width)) {
                    if live.contains(*row) {
                        want_rows.push(*row);
                        want.extend_from_slice(v);
                    }
                }
                assert_eq!(new_rows, want_rows);
                assert_eq!(new_vectors.as_ref(), want.as_slice());
            }
            for nprobe in [4, 16, 64] {
                let params = SearchParams {
                    nprobe,
                    ..Default::default()
                };
                for q in [1, 77, 723, 2999] {
                    let masked = old
                        .search(&data[q].1, 10, params, Some(&live))
                        .await
                        .unwrap();
                    assert_eq!(
                        masked,
                        new.search(&data[q].1, 10, params, Some(&live))
                            .await
                            .unwrap(),
                        "masked search, nprobe {nprobe}"
                    );
                    assert_eq!(
                        masked,
                        new.search(&data[q].1, 10, params, None).await.unwrap(),
                        "unmasked search of the repacked slab"
                    );
                }
            }
            // A second repack over the same rows changes nothing; checksums still bind the bytes.
            let again = Fragment::repack_ann(&repacked.object, repacked.metadata_len, &|r| {
                live.contains(r).then_some(r)
            })
            .unwrap()
            .unwrap();
            assert_eq!(again.object, repacked.object);
            let mut broken = repacked.object.clone();
            let at = repacked.metadata_len as usize + 3;
            broken[at] ^= 1;
            assert!(
                Fragment::repack_ann(&broken, repacked.metadata_len, &|r| live
                    .contains(r)
                    .then_some(r))
                .is_err()
            );
            assert!(
                Fragment::repack_ann(&object, meta, &|_| None)
                    .unwrap()
                    .is_none()
            );
        }
    }
}
