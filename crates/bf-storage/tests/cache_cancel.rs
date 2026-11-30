#![allow(clippy::single_range_in_vec_init)]
//! Dropping a reader at any await point must never strand the readers that share its flights.
use async_trait::async_trait;
use bf_storage::{CacheConfig, CacheStats, Storage};
use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as StoreResult,
    path::Path,
};
use std::{fmt, future::Future, ops::Range, pin::Pin, sync::Arc, task::Poll, time::Duration};

#[derive(Debug, Default)]
struct Slow {
    inner: object_store::memory::InMemory,
}
impl fmt::Display for Slow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("slow store")
    }
}
#[async_trait]
impl ObjectStore for Slow {
    async fn put_opts(&self, p: &Path, d: PutPayload, o: PutOptions) -> StoreResult<PutResult> {
        self.inner.put_opts(p, d, o).await
    }
    async fn put_multipart_opts(
        &self,
        p: &Path,
        o: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(p, o).await
    }
    async fn get_opts(&self, p: &Path, o: GetOptions) -> StoreResult<GetResult> {
        if !o.head {
            // Several yields, so a victim can be dropped before, during, and after the GET.
            for _ in 0..3 {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        }
        self.inner.get_opts(p, o).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.inner.delete_stream(paths)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> StoreResult<()> {
        self.inner.copy_opts(f, t, o).await
    }
}

async fn setup() -> (Storage, Bytes) {
    let backend = Arc::new(Slow::default());
    let data = Bytes::from((0..4096).map(|i| (i * 37 % 251) as u8).collect::<Vec<_>>());
    backend
        .put(&Path::from("object"), data.clone().into())
        .await
        .unwrap();
    let config = CacheConfig {
        memory_bytes: 1 << 20,
        block_size: 64,
        fetch_concurrency: 2,
        ..Default::default()
    };
    let store = Storage::from_backend_with_cache(backend, Path::default(), true, false, config)
        .await
        .unwrap();
    (store, data)
}

/// Polls `fut` at most `polls` times (counting wakeups), then drops it.
async fn drop_after<F: Future>(polls: usize, fut: F) {
    let mut fut = Box::pin(fut);
    let mut left = polls;
    futures::future::poll_fn(move |cx| {
        if left == 0 {
            return Poll::Ready(());
        }
        left -= 1;
        match Pin::new(&mut fut).poll(cx) {
            Poll::Ready(_) => Poll::Ready(()),
            Poll::Pending => {
                if left == 0 {
                    cx.waker().wake_by_ref();
                }
                Poll::Pending
            }
        }
    })
    .await
}

type Shape = Vec<Range<u64>>;
fn shapes() -> Vec<(Shape, Shape)> {
    vec![
        (vec![0..192], vec![0..192]),
        (vec![0..192], vec![128..320]),
        (vec![0..64, 640..700, 1280..1300], vec![640..700, 0..64]),
        (vec![64..1000], vec![500..1500, 0..10]),
        (vec![0..64, 1024..1100], vec![1000..1090, 2000..2100]),
    ]
}

async fn run(exact: bool, polls: usize, victim: Shape, survivor: Shape, expect: &Bytes) {
    let (store, data) = setup().await;
    let reader = store.range_reader("object").await.unwrap();
    let stats = Arc::new(CacheStats::default());
    let victim_task = {
        let (reader, stats, victim) = (reader.clone(), stats.clone(), victim.clone());
        tokio::spawn(drop_after(polls, async move {
            if exact {
                reader
                    .read_exact_batch_with_stats(&victim, 0, 1 << 20, &stats)
                    .await
                    .map(|_| ())
            } else {
                reader
                    .read_batch_with_stats(&victim, &stats)
                    .await
                    .map(|_| ())
            }
        }))
    };
    let survivor_task = {
        let (reader, stats, want) = (reader.clone(), stats.clone(), expect.clone());
        let survivor = survivor.clone();
        tokio::spawn(async move {
            // Start after the victim has had a poll or two, so the flights overlap.
            tokio::task::yield_now().await;
            let got = if exact {
                reader
                    .read_exact_batch_with_stats(&survivor, 0, 1 << 20, &stats)
                    .await
            } else {
                reader.read_batch_with_stats(&survivor, &stats).await
            }
            .unwrap();
            for (range, bytes) in survivor.iter().zip(got) {
                assert_eq!(bytes, want.slice(range.start as usize..range.end as usize));
            }
        })
    };
    let _ = victim_task.await;
    tokio::time::timeout(Duration::from_secs(5), survivor_task)
        .await
        .unwrap_or_else(|_| {
            panic!(
                "survivor hung: exact={exact} polls={polls} victim={victim:?} survivor={survivor:?}"
            )
        })
        .unwrap();
    // The cache is still usable afterwards.
    let again = tokio::time::timeout(Duration::from_secs(5), reader.read(0..4096))
        .await
        .expect("a later read hung");
    assert_eq!(again.unwrap(), data);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_reader_never_strands_the_readers_sharing_its_flights() {
    let (_, data) = setup().await;
    for exact in [false, true] {
        for (victim, survivor) in shapes() {
            for polls in 0..14 {
                run(exact, polls, victim.clone(), survivor.clone(), &data).await;
            }
        }
    }
}

/// The first reader's GET holds the only fetch permit, then the reader is dropped. A second
/// reader attached to that block's flight, and wants another block first. The block's fetch
/// must not stay parked (holding the permit) behind the second reader's unpolled waiter.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_reader_does_not_leave_its_fetch_holding_a_permit_nobody_polls() {
    for exact in [false, true] {
        for polls in 1..10 {
            let backend = Arc::new(Slow::default());
            let data = Bytes::from((0..4096).map(|i| (i * 37 % 251) as u8).collect::<Vec<_>>());
            backend
                .put(&Path::from("object"), data.clone().into())
                .await
                .unwrap();
            let store = Storage::from_backend_with_cache(
                backend,
                Path::default(),
                true,
                false,
                CacheConfig {
                    memory_bytes: 1 << 20,
                    block_size: 64,
                    fetch_concurrency: 1,
                    max_coalesce_blocks: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            let reader = store.range_reader("object").await.unwrap();
            let stats = Arc::new(CacheStats::default());
            let (ready, reserved) = tokio::sync::oneshot::channel();
            let victim = {
                let (reader, stats) = (reader.clone(), stats.clone());
                tokio::spawn(drop_after(polls, async move {
                    if exact {
                        reader
                            .read_exact_batch_notifying(&[0..64, 64..128], 0, 1, &stats, ready)
                            .await
                            .map(|_| ())
                    } else {
                        reader
                            .read_batch_notifying(&[0..128], &stats, ready)
                            .await
                            .map(|_| ())
                    }
                }))
            };
            if reserved.await.is_err() {
                continue;
            }
            let (ready2, _r2) = tokio::sync::oneshot::channel();
            let survivor = {
                let (reader, stats) = (reader.clone(), stats.clone());
                tokio::spawn(async move {
                    if exact {
                        reader
                            .read_exact_batch_notifying(&[64..128, 0..64], 0, 1, &stats, ready2)
                            .await
                    } else {
                        reader
                            .read_batch_notifying(&[64..128, 0..64], &stats, ready2)
                            .await
                    }
                })
            };
            let _ = victim.await;
            let got = tokio::time::timeout(Duration::from_secs(5), survivor)
                .await
                .unwrap_or_else(|_| panic!("survivor hung: exact={exact} polls={polls}"))
                .unwrap()
                .unwrap();
            assert_eq!(got[0], data.slice(64..128));
            assert_eq!(got[1], data.slice(0..64));
        }
    }
}
