//! Recluster compaction: a namespace-wide ANN layout beside the existing segments.
//!
//! Each segment clusters its own rows, so one query neighborhood is spread over every segment and
//! a cold query must probe clusters in all of them (about 580K rows scanned at 10M for the
//! turbopuffer-matching recall). A recluster repartitions every row by position in vector space
//! into a few dozen **slabs** (a coarse k-means over a sample), and clusters each slab finely
//! with the ordinary index builder. A slab is a pseudo segment (an index object with the
//! quantized codes and full-precision vectors, plus a block fragment), listed in
//! `Manifest::ann_tiers` with a block-layout directory over the slabs. A slab's row IDs are
//! global row numbers (`SlabCover::base` plus the segment-local row), so a winner maps back to its
//! segment and row without a lookup table, and documents and attributes stay where they are.
//!
//! The job streams: segment vectors are copied once into a local spill file (never more than a
//! slab's rows are in memory at a time), the coarse partition is trained on a sample, and the
//! slabs are built and uploaded one after another.
//!
//! The build runs as the automatic recluster's job (`auto_recluster.rs`): it reads a manifest
//! snapshot, claims nothing, and hands the finished tier to the indexer, which installs it in its
//! next fenced publication. Half the cores process work throughout the build, and the rest can
//! help with independent batches between queries. Between slabs the build waits while the
//! indexer flushes or compacts.
use crate::{
    Engine, ann_dir,
    auto_recluster::SLAB_ROW_BYTES,
    auto_recluster::{Job, Kind, Target},
    local_ann::CODE_ROW_OVERHEAD,
    log_error, segment,
};
use bf_types::ApiError;
use bf_wal::{Segment, SlabCover, SlabSet, Wal};
use futures::{StreamExt, TryStreamExt};
use rayon::prelude::*;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

mod assignment;
mod elastic;
#[cfg(test)]
mod experiment;
mod math;
pub(crate) mod spill;

pub(crate) use elastic::{Phase, items_within_budget, spare_cores, wake_elastic_workers};
pub use elastic::{WriteWork, write_work};

/// Wall time within one build stage. Concurrent uploads overlap CPU stages; aggregate I/O times
/// across workers are service time, so neither is added to the total build's wall time.
struct Stage(&'static str, std::time::Instant);
impl Stage {
    fn new(name: &'static str) -> Self {
        #[cfg(test)]
        if name == "leaf_assignment" {
            experiment::perf_control(true);
        }
        Self(name, std::time::Instant::now())
    }
    fn record(name: &'static str, elapsed: std::time::Duration) {
        #[cfg(test)]
        if name == "leaf_assignment" {
            experiment::perf_control(false);
        }
        let seconds = elapsed.as_secs_f64();
        if std::env::var_os("BF_TRACE_STAGES").is_some()
            || (cfg!(test) && std::env::var_os("RR4_INPUT").is_some())
        {
            eprintln!("RR4 stage={name} seconds={seconds:.6}");
        }
        metrics::histogram!("blowfish_recluster_stage_seconds", "stage" => name).record(seconds);
        tracing::info!(stage = name, seconds, "recluster: stage finished");
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        Self::record(self.0, self.1.elapsed());
    }
}

/// What to build.
#[derive(Clone, Debug)]
pub struct ReclusterOptions {
    /// The vector attribute.
    pub attribute: String,
    /// Coarse partitions (slabs). Cells larger than `max_slab_rows` are split into several slabs.
    pub cells: usize,
    /// Target rows per leaf cluster inside a slab; zero chooses from the tier's live population.
    pub cluster_rows: usize,
    /// Most rows in one slab (bounds the builder's memory: about 6.6 KB per row at 1,024 dims in f16).
    pub max_slab_rows: usize,
    /// Directory for the spill file (deleted when the job ends).
    pub scratch: std::path::PathBuf,
}

/// What a recluster built.
#[derive(Clone, Debug, Default)]
pub struct ReclusterReport {
    pub rows: u64,
    /// Target leaf population used for this build.
    pub cluster_rows: usize,
    pub slabs: usize,
    pub clusters: usize,
    pub directory_bytes: u64,
    pub seconds: f64,
}

/// The leaf clusters and coarse cells every build uses.
pub(crate) const CELLS: usize = 32;
/// Two measured regimes, with no interpolation into an unqualified warm layout. NQ's
/// 320-row leaves regress at matched recall, so smaller tiers retain 200-row leaves. The
/// 640-row layout wins at 10M; that is the first population where it is selected, and the
/// leaf size stays capped there for larger tiers pending their own measurements.
pub(crate) fn target_leaf_rows(rows: u64) -> usize {
    if rows < 10_000_000 { 200 } else { 640 }
}

/// A finished build: the tier, ready for the indexer to install.
pub(crate) struct Built {
    pub set: SlabSet,
    pub report: ReclusterReport,
    /// The slab bytes written locally beside the upload, awaiting the manifest commit.
    pub prestage: Option<crate::local_ann::Prestage>,
}

/// The guaranteed build pool uses half the available cores, with a minimum of one worker.
fn pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        rayon::ThreadPoolBuilder::new()
            .num_threads((cores / 2).max(1))
            .thread_name(|i| format!("bf-recluster-{i}"))
            .build()
            .expect("recluster pool")
    })
}

/// A build stopped between rows because the server is shutting down.
fn shutting_down() -> ApiError {
    ApiError::new(503, "the server is shutting down")
}

/// Run `f` on a blocking thread, inside the build pool.
pub(crate) async fn on_pool<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(move || pool().install(f))
        .await
        .map_err(segment::index_error)
}

impl Engine {
    /// Recluster `ns` now: the automatic recluster's job, run in the foreground whatever its
    /// thresholds say. Over the newest manifest it builds a delta tier when a base is installed
    /// and rows are outside the tiers (unless a merge is due), and otherwise a base over every
    /// segment; then it runs index passes until one installs the tier. For tests and benchmarks;
    /// a server does this by itself.
    pub async fn recluster(
        &self,
        ns: &str,
        opts: &ReclusterOptions,
    ) -> Result<ReclusterReport, ApiError> {
        // Unit tests share one process, and a recluster owns its process-global build state.
        // Hold the shared side of the gate so graph-admission tests can take it exclusively.
        #[cfg(test)]
        let _shared = crate::warm_graph::ADMISSION_GATE.read().await;
        self.run_recluster_job(ns, opts).await
    }

    /// Build the tier `target` describes for `opts.attribute` over `manifest` (a snapshot: no
    /// claim is taken, and indexing continues). Uploads its slabs, directory, and (for a base
    /// that trains them) coarse cells, and publishes nothing.
    // Boxed with an explicit `Send`: the build's streams of closures otherwise trip rustc's
    // higher-ranked `Send` inference when the job is spawned.
    pub(crate) fn build_tier<'a>(
        &'a self,
        ns: &'a str,
        manifest: &'a bf_wal::Manifest,
        target: &'a Target,
        opts: &'a ReclusterOptions,
        job: &'a Job,
    ) -> futures::future::BoxFuture<'a, Result<Built, ApiError>> {
        Box::pin(async move {
            let _busy = bf_alloc::busy();
            let context = crate::read_cache::ReadContext::new(self.0.read_cache.clone());
            crate::read_cache::scope(
                context,
                crate::vector_locator::scope_manifest(
                    manifest,
                    self.build_tier_inner(ns, manifest, target, opts, job),
                ),
            )
            .await
        })
    }

    async fn build_tier_inner(
        &self,
        ns: &str,
        manifest: &bf_wal::Manifest,
        target: &Target,
        opts: &ReclusterOptions,
        job: &Job,
    ) -> Result<Built, ApiError> {
        let t0 = std::time::Instant::now();
        let segments = &target.segments;
        let store = &self.0.store;
        let attr = opts.attribute.as_str();
        let wal = Wal::new(store.clone(), ns).map_err(log_error)?;
        let sources = crate::vector_locator::Sources::from_manifest(manifest);
        if segments.is_empty()
            || segments
                .iter()
                .any(|s| crate::upgrade::files(s, attr).is_none() && !sources.covers(s, attr))
        {
            return Err(ApiError::new(
                400,
                "every segment needs an authoritative vector source",
            ));
        }

        // Global row numbers: segment bases in manifest order.
        let mut covered = Vec::new();
        let mut total: u64 = 0;
        for seg in segments {
            covered.push(SlabCover {
                segment: seg.id.clone(),
                base: total as u32,
                rows: seg.row_count,
                live_generation: seg.live_generation,
            });
            total += u64::from(seg.row_count);
        }
        if total >= u64::from(u32::MAX) {
            return Err(ApiError::new(400, "too many rows for one recluster"));
        }
        let (dims, dtype) = segments[0]
            .schema
            .get(attr)
            .and_then(segment::dense_type)
            .ok_or_else(segment::corrupt)?;
        if segments
            .iter()
            .any(|s| s.schema.get(attr).and_then(segment::dense_type) != Some((dims, dtype)))
        {
            return Err(segment::corrupt());
        }
        let width = dims * dtype.width();
        let metric = segment::vector_metric(manifest.distance_metric);
        let inputs = crate::vector_locator::inputs::inputs(store, manifest, segments, attr).await?;

        // Pass 1: copy every live row's vector into a spill file indexed by global row.
        // Keep the owner in this future: dropping it unlinks the spill even if a blocking
        // worker still has the open file. Unix keeps that worker's descriptor valid.
        let spill = spill::Spill::create(&opts.scratch, total * width as u64)
            .map_err(segment::index_error)?;
        self.recluster_with_spill(
            &wal,
            opts,
            covered,
            spill.file.clone(),
            (dims, width, dtype, metric),
            inputs,
            target,
            t0,
            job,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn recluster_with_spill(
        &self,
        wal: &Wal,
        opts: &ReclusterOptions,
        covered: Vec<SlabCover>,
        spill: Arc<std::fs::File>,
        (dims, width, dtype, metric): (usize, usize, bf_vector::VectorType, bf_vector::Metric),
        inputs: Vec<crate::vector_locator::inputs::Input>,
        target: &Target,
        t0: std::time::Instant,
        job: &Job,
    ) -> Result<Built, ApiError> {
        let store = &self.0.store;
        let (attr, ns) = (opts.attribute.as_str(), wal.namespace().to_string());

        // Cluster payloads arrive contiguously. Keep that order on disk instead of scattering
        // millions of tiny writes by global row; a four-byte address per row preserves identity.
        let total_rows: usize = covered.iter().map(|c| c.rows as usize).sum();
        let spill_offsets: Vec<std::sync::atomic::AtomicU32> = (0..total_rows)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect();
        let next_spill_row = std::sync::atomic::AtomicU32::new(0);
        let copy_stage = Stage::new("copy");
        let spill_write_nanos = std::sync::atomic::AtomicU64::new(0);
        let copied: Vec<Vec<u32>> = futures::stream::iter(inputs.into_iter().map(|input| {
            let spill = spill.clone();
            let spill_write_nanos = &spill_write_nanos;
            let spill_offsets = &spill_offsets;
            let next_spill_row = &next_spill_row;
            async move {
                job.pause().await;
                let index = Arc::new(
                    bf_vector::Index::open_with_metadata_len(
                        segment::ObjectReader::new(store, &input.file).bypass_cache(),
                        input.file.metadata_len,
                    )
                    .await
                    .map_err(segment::index_error)?,
                );
                if index.dims() != dims || index.vector_type() != dtype {
                    return Err(segment::corrupt());
                }
                let mut present = Vec::new();
                let clusters = index.cluster_count();
                let mut reads = futures::stream::iter((0..clusters).map(|c| {
                    let index = index.clone();
                    async move { index.read_cluster_rows(c).await }
                }))
                .buffer_unordered(32);
                while let Some((rows, bytes)) =
                    reads.try_next().await.map_err(segment::index_error)?
                {
                    // Dead rows never reach the spill: compact the live rows of this
                    // cluster, keeping their order, and address them by global row below.
                    let globals: Vec<Option<u32>> = rows
                        .iter()
                        .map(|r| input.global(*r))
                        .collect::<Result<_, _>>()?;
                    let kept = globals.iter().flatten().count();
                    if kept == 0 {
                        continue;
                    }
                    let writing = std::time::Instant::now();
                    let start =
                        next_spill_row.fetch_add(kept as u32, std::sync::atomic::Ordering::Relaxed);
                    if kept == rows.len() {
                        spill
                            .write_all_at(&bytes, u64::from(start) * width as u64)
                            .map_err(segment::index_error)?;
                    } else {
                        let mut packed = Vec::with_capacity(kept * width);
                        for (i, row) in globals.iter().enumerate() {
                            if row.is_some() {
                                packed.extend_from_slice(&bytes[i * width..(i + 1) * width]);
                            }
                        }
                        spill
                            .write_all_at(&packed, u64::from(start) * width as u64)
                            .map_err(segment::index_error)?;
                    }
                    for (slot, row) in globals.iter().flatten().enumerate() {
                        spill_offsets[*row as usize]
                            .store(start + slot as u32, std::sync::atomic::Ordering::Relaxed);
                        present.push(*row);
                    }
                    spill_write_nanos.fetch_add(
                        writing.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                Ok::<_, ApiError>(present)
            }
        }))
        .buffer_unordered(6)
        .try_collect()
        .await?;
        drop(copy_stage);
        #[cfg(test)]
        let _ = SPILL_ROWS.try_with(|rows| {
            rows.set(u64::from(
                next_spill_row.load(std::sync::atomic::Ordering::Relaxed),
            ));
        });
        Stage::record(
            "spill_write",
            std::time::Duration::from_nanos(spill_write_nanos.into_inner()),
        );
        let spill_offsets: Arc<Vec<u32>> = Arc::new(
            spill_offsets
                .into_iter()
                .map(std::sync::atomic::AtomicU32::into_inner)
                .collect(),
        );
        let mut present: Vec<u32> = copied.into_iter().flatten().collect();
        present.sort_unstable();
        if present.is_empty() {
            return Err(ApiError::new(400, "no live rows to recluster"));
        }
        tracing::info!(rows = present.len(), "recluster: vectors copied");
        tracing::info!(
            "recluster {ns}: copied {} rows in {:.0}s",
            present.len(),
            t0.elapsed().as_secs_f64()
        );

        // Pass 2: coarse partition. Train on a sample (or take the base's cells), then assign
        // every row.
        let present = Arc::new(present);
        let spill_read_nanos = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let read_row = {
            let spill = spill.clone();
            let spill_read_nanos = spill_read_nanos.clone();
            let spill_offsets = spill_offsets.clone();
            move |g: u32, buf: &mut Vec<u8>| -> Vec<f32> {
                buf.resize(width, 0);
                let reading = std::time::Instant::now();
                spill
                    .read_exact_at(buf, u64::from(spill_offsets[g as usize]) * width as u64)
                    .expect("spill file read");
                spill_read_nanos.fetch_add(
                    reading.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                bf_vector::prepare_vector(&crate::vector_locator::decode(dtype, buf), metric)
            }
        };
        // Asks the kernel to start reading a row's page now, so a batch's random reads overlap
        // each other instead of waiting one at a time (a spill the page cache cannot hold is
        // read at one device round trip per row).
        let warm_row = {
            let spill = spill.clone();
            let spill_offsets = spill_offsets.clone();
            move |g: u32| {
                #[cfg(target_os = "linux")]
                {
                    use std::os::fd::AsRawFd;
                    // SAFETY: the descriptor is open for the file's life, and the call only
                    // advises; a failure leaves the ordinary read to fetch the page.
                    unsafe {
                        libc::posix_fadvise(
                            spill.as_raw_fd(),
                            (u64::from(spill_offsets[g as usize]) * width as u64) as libc::off_t,
                            width as libc::off_t,
                            libc::POSIX_FADV_WILLNEED,
                        );
                    }
                }
                #[cfg(not(target_os = "linux"))]
                let _ = (&spill, &spill_offsets, g);
            }
        };
        let reused = match &target.coarse {
            Some((file, rows)) => {
                Some((read_coarse(store, file, dims).await?, file.clone(), *rows))
            }
            None => None,
        };
        let cells = opts.cells.max(1).min(present.len());
        let (assignment, cell_rows, coarse) = {
            let (present, read_row) = (present.clone(), read_row.clone());
            let cells_n = cells;
            let known = reused.as_ref().map(|(centers, _, _)| centers.clone());
            let stop = self.0.stop.clone();
            on_pool(move || {
                let centers = known.unwrap_or_else(|| {
                    let _training = Stage::new("coarse_kmeans");
                    let mut state = 0x9E37_79B9_7F4A_7C15u64;
                    let mut next = move || {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state
                    };
                    // A coarse partition needs a few hundred points per cell, not the whole corpus.
                    let sample_n = (cells_n * 600).clamp(8_000, 50_000).min(present.len());
                    let picks: Vec<u32> = (0..sample_n)
                        .map(|_| present[next() as usize % present.len()])
                        .collect();
                    let sample: Vec<Vec<f32>> = picks
                        .par_iter()
                        .map_init(Vec::new, |buf, g| read_row(*g, buf))
                        .collect();
                    let refs: Vec<&[f32]> = sample.iter().map(|v| v.as_slice()).collect();
                    math::kmeans(&refs, cells_n, 8, 7)
                });
                let _assignment = Stage::new("coarse_assignment");
                let packed = math::Centers::new(centers.iter().map(Vec::as_slice));
                let assignment = elastic::Phase::new(present.len(), ROW_BATCH, ROW_LARGE)
                    .map_chunks(&present, Vec::new, |buf, _, ids| {
                        if stop.stopping() {
                            return None;
                        }
                        let rows: Vec<Vec<f32>> = ids.iter().map(|g| read_row(*g, buf)).collect();
                        let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
                        Some(
                            packed
                                .nearest(&refs)
                                .into_iter()
                                .map(|c| c as u16)
                                .collect::<Vec<_>>(),
                        )
                    })?;
                if stop.stopping() {
                    return None;
                }
                let mut cell_rows: Vec<Vec<u32>> = vec![Vec::new(); centers.len()];
                for (g, c) in present.iter().zip(assignment.into_iter().flatten()) {
                    cell_rows[c as usize].push(*g);
                }
                Some((present.len(), cell_rows, centers))
            })
            .await?
            .ok_or_else(shutting_down)?
        };
        // A base keeps its cells for the deltas built against it and for its merge.
        let coarse_file = match (target.kind, reused) {
            (Kind::Delta, _) => None,
            (Kind::Base, Some((_, file, rows))) => Some((file, rows)),
            (Kind::Base, None) => {
                let mut bytes = Vec::with_capacity(coarse.len() * dims * 4);
                for x in coarse.iter().flatten() {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                let key = format!("ns/{ns}/slabs/{}coarse.bin", job.slab_prefix());
                Some((
                    segment::put_file(store, key, bytes, 0).await?,
                    present.len() as u64,
                ))
            }
        };
        tracing::info!(
            "recluster {ns}: {assignment} rows in {} cells (largest {}) at {:.0}s",
            cell_rows.len(),
            cell_rows.iter().map(Vec::len).max().unwrap_or(0),
            t0.elapsed().as_secs_f64()
        );

        // Pass 3: every row joins its nearest leaf cluster over its near cells (see
        // `assign_leaves`), and each cell's leaves make a slab (a huge cell is split), built and
        // uploaded in turn.
        let max = opts.max_slab_rows.max(1);
        let cluster_rows = if opts.cluster_rows == 0 {
            target_leaf_rows(present.len() as u64)
        } else {
            opts.cluster_rows
        };
        let jobs: Vec<SlabJob> = {
            let (present, read_row, warm_row) =
                (present.clone(), read_row.clone(), warm_row.clone());
            // A delta's few rows go in as few slabs as memory allows.
            let pack = target.kind == Kind::Delta;
            let stop = self.0.stop.clone();
            on_pool(move || {
                let jobs = assign_leaves(
                    &present,
                    &RowSource {
                        read: &read_row,
                        warm: &warm_row,
                    },
                    &coarse,
                    cell_rows,
                    cluster_rows,
                    max,
                    &|| stop.stopping(),
                )?;
                Some(if pack { pack_slabs(jobs, max) } else { jobs })
            })
            .await?
            .ok_or_else(shutting_down)?
        };
        tracing::info!(
            "recluster {ns}: {} slabs planned at {:.0}s",
            jobs.len(),
            t0.elapsed().as_secs_f64()
        );
        let mut slabs: Vec<Segment> = Vec::new();
        let mut clusters = 0usize;
        // Slab bytes that this node's stage will want are written locally while they upload.
        let prestage = crate::local_ann::Prestage::begin(dims);
        let mut rows_left = present.len() as u64;
        let uploads = Arc::new(tokio::sync::Mutex::new(Vec::<Segment>::new()));
        // Uploads run beside the next slab's encoding, as many as the slab memory budget holds.
        let blob_row = (width + dims.next_power_of_two() / 8 + CODE_ROW_OVERHEAD) as u64;
        let budget = SlabBudget::new(max as u64, blob_row);
        let mut in_flight = 0u64;
        let mut pending = tokio::task::JoinSet::<Result<u64, ApiError>>::new();
        let emitted: Result<(), ApiError> = async {
            for (
                n,
                SlabJob {
                    rows,
                    centers,
                    assignment,
                },
            ) in jobs.into_iter().enumerate()
            {
                let k = centers.len();
                clusters += k;
                let spill = spill.clone();
                let spill_offsets = spill_offsets.clone();
                let rows_n = rows.len() as u32;
                // Between slabs, let a queued flush or compaction run first.
                job.pause().await;
                let staging = prestage.is_some();
                // Uploads that already finished free their share, and one that failed stops the
                // build now, before the rest of the slabs are encoded.
                while let Some(done) = pending.try_join_next() {
                    in_flight -= done.map_err(segment::index_error)??;
                }
                // A slab in flight holds its rows and the blob laid out from them, then the
                // blob and its container (see `SlabBudget`): hold this slab back until the
                // uploads in flight leave room for it, except that one upload never holds it.
                let build_bytes = budget.build(rows_n);
                let waiting = Stage::new("upload_wait");
                while budget.must_wait(in_flight, pending.len(), build_bytes)
                    && let Some(done) = pending.join_next().await
                {
                    in_flight -= done.map_err(segment::index_error)??;
                }
                drop(waiting);
                let encoded = on_pool(move || -> Result<bf_vector::EncodedIndex, ApiError> {
                    let reading = Stage::new("spill_read");
                    // Rows stay packed at the stored precision (about 2 KB each at 1,024 dims in f16).
                    let mut data = vec![0u8; rows.len() * width];
                    read_slab(&spill, &spill_offsets, &rows, width, &mut data)?;
                    drop(reading);
                    let _encoding = Stage::new("encoding");
                    let params = bf_vector::BuildParams {
                        clusters: Some(k),
                        ..Default::default()
                    };
                    let builder = bf_vector::IndexBuilder::new(dims, metric)
                        .map_err(segment::index_error)?
                        .params(params)
                        .vector_type(dtype);
                    builder
                        .encode_packed_assigned(rows, data, centers, assignment)
                        .map_err(segment::index_error)
                })
                .await??;
                rows_left -= u64::from(rows_n);
                // Under the job's prefix, which its build record protects from GC until published.
                let id = format!("{}{n:05}", job.slab_prefix());
                let (store2, ns2, attr2, id2, uploads2, prestage2) = (
                    store.clone(),
                    ns.clone(),
                    attr.to_string(),
                    id.clone(),
                    uploads.clone(),
                    prestage.as_ref().map(|p| p.writer()),
                );
                let charge = budget.upload(rows_n);
                in_flight += charge;
                pending.spawn(async move {
                    // The layout and the container run on the build pool, beside the next slab's
                    // encoding.
                    let (blob, meta, lens) = on_pool(move || {
                        let encoding = Stage::new("encoding");
                        let blob = encoded.finish().map_err(segment::index_error)?;
                        drop(encoding);
                        let _packing = Stage::new("packing_container");
                        let (blob, meta) =
                            bf_vector::Fragment::build_ann(&blob).map_err(segment::index_error)?;
                        let lens = if staging {
                            stage_lengths(&blob, meta)
                        } else {
                            (0, 0)
                        };
                        Ok::<_, ApiError>((blob, meta, lens))
                    })
                    .await??;
                    #[cfg(test)]
                    {
                        let gate = HOLD_UPLOADS
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone();
                        if let Some((held, permits, arrived, wake)) = gate
                            && held == ns2
                        {
                            arrived.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            wake.notify_one();
                            let _ = permits.acquire().await;
                        }
                        let panicking = PANIC_UPLOAD
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .as_ref()
                            .is_some_and(|(p, at)| *p == ns2 && *at == n);
                        assert!(!panicking, "injected upload panic");
                    }
                    #[cfg(test)]
                    if FAIL_UPLOAD
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .as_ref()
                        .is_some_and(|(failing, at)| *failing == ns2 && *at == n)
                    {
                        return Err(ApiError::new(503, "injected upload failure"));
                    }
                    let _upload = Stage::new("upload");
                    let prefix = format!("ns/{ns2}/slabs/{id2}");
                    let key = format!("{prefix}/ann.{}.bfa", uuid::Uuid::new_v4());
                    let blob = bytes::Bytes::from(blob);
                    let index = bf_vector::Index::open_with_metadata_len(blob.clone(), meta)
                        .await
                        .map_err(segment::index_error)?;
                    // The row map is CPU work: it runs on the build pool, not a runtime worker.
                    let rows_bytes = on_pool(move || {
                        crate::slab_rows::encode(&index.membership().map_err(segment::index_error)?)
                    })
                    .await??;
                    let put = segment::put_bytes(&store2, key.clone(), blob.clone(), meta);
                    let ann = match (&prestage2, lens) {
                        (Some(pre), lens) if lens.0 > 0 => {
                            // Beside the upload, a local copy of what a stage of this node holds.
                            pre.upload(&store2, &key, blob, lens, rows_left, put)
                                .await?
                        }
                        _ => put.await?,
                    };
                    let mut files = std::collections::BTreeMap::new();
                    let rows = crate::slab_rows::write(&store2, &ns2, &ann, rows_bytes).await?;
                    files.insert(crate::slab_rows::role(&attr2), rows);
                    files.insert(format!("annv2:{attr2}"), ann);
                    uploads2.lock().await.push(Segment {
                        id: id2,
                        wal_start: 0,
                        wal_end: 0,
                        row_count: rows_n,
                        schema: Default::default(),
                        files,
                        live: bf_wal::SegmentFile {
                            key: String::new(),
                            size: 0,
                            metadata_len: 0,
                            stats_index: None,
                            text_header: None,
                        },
                        live_generation: 0,
                        consecutive_ids_from: None,
                    });
                    Ok(charge)
                });
                tracing::info!(
                    "recluster {ns}: slab {} built at {:.0}s",
                    n + 1,
                    t0.elapsed().as_secs_f64()
                );
            }
            let _waiting = Stage::new("upload_wait");
            while let Some(done) = pending.join_next().await {
                done.map_err(segment::index_error)??;
            }
            Ok(())
        }
        .await;
        if emitted.is_err() {
            // No upload may outlive the build: its job prefix is swept when the build ends.
            pending.shutdown().await;
        }
        emitted?;
        slabs.extend(uploads.lock().await.drain(..));
        slabs.sort_by(|a, b| a.id.cmp(&b.id));
        Stage::record(
            "spill_random_read",
            std::time::Duration::from_nanos(
                spill_read_nanos.load(std::sync::atomic::Ordering::Relaxed),
            ),
        );

        // The directory over the slabs. The indexer publishes the tier. The cold-query hint is
        // the base's (a delta's directory is small, and read beside it).
        let _directory = Stage::new("directory");
        let (dir, pages) =
            slab_directories(store, &ns, attr, &slabs, target.kind == Kind::Base).await?;
        let report = ReclusterReport {
            rows: present.len() as u64,
            cluster_rows,
            slabs: slabs.len(),
            clusters,
            directory_bytes: dir.size,
            seconds: 0.0,
        };
        Ok(Built {
            prestage,
            set: SlabSet {
                covered,
                slabs,
                dir,
                pages,
                format: bf_wal::TIER_FORMAT_VERSION,
                coarse_rows: coarse_file.as_ref().map_or(0, |(_, rows)| *rows),
                // A delta's leaves are not the trigger's concern (it reads the base's).
                leaf_rows: if target.kind == Kind::Base {
                    present.len() as u64
                } else {
                    0
                },
                coarse: coarse_file.map(|(file, _)| file),
            },
            report: ReclusterReport {
                seconds: t0.elapsed().as_secs_f64(),
                ..report
            },
        })
    }
}

/// Write the directory over `slabs`, and for a large one its paged copy; then the hint a cold
/// query reads beside the manifest (the paged header, or else the whole directory).
pub(crate) async fn slab_directories(
    store: &bf_storage::Storage,
    ns: &str,
    attr: &str,
    slabs: &[Segment],
    hint: bool,
) -> Result<(bf_wal::SegmentFile, Option<bf_wal::SegmentFile>), ApiError> {
    let dir = ann_dir::build(store, ns, slabs, attr, ann_dir::Layout::Slabs, None)
        .await?
        .ok_or_else(|| ApiError::new(500, "slab directory not built"))?;
    let paged_dir = ann_dir::load(store, &dir, None).await?;
    let pages = ann_dir::build_paged(store, ns, attr, paged_dir, slabs).await?;
    if pages.is_none() && hint {
        let bytes = segment::ObjectReader::new(store, &dir)
            .bypass_cache()
            .read(0..dir.size)
            .await
            .map_err(segment::index_error)?;
        ann_dir::write_hint(store, ns, ann_dir::Layout::Slabs, attr, &dir.key, &bytes).await;
    }
    Ok((dir, pages))
}

/// A base's coarse cells, as `build_tier` wrote them.
async fn read_coarse(
    store: &bf_storage::Storage,
    file: &bf_wal::SegmentFile,
    dims: usize,
) -> Result<Vec<Vec<f32>>, ApiError> {
    let bytes = segment::read_whole_uncached(store, file).await?;
    if dims == 0 || bytes.is_empty() || bytes.len() % (dims * 4) != 0 {
        return Err(segment::index_error(
            "coarse cells do not match the vectors",
        ));
    }
    Ok(bytes
        .chunks_exact(dims * 4)
        .map(|cell| {
            cell.as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x))
                .collect()
        })
        .collect())
}

/// How many bytes of a slab object a stage holds: through its codes, and through its exact
/// vectors. Zero for both when the layout is unfamiliar (the slab then simply is not staged).
pub(crate) fn stage_lengths(blob: &[u8], metadata_len: u64) -> (u64, u64) {
    let measure = || -> Option<(u64, u64)> {
        let fragment =
            bf_vector::Fragment::decode(blob.get(..usize::try_from(metadata_len).ok()?)?).ok()?;
        let raw = bf_vector::Directory::build(&[("s".into(), "k".into(), "k".into(), fragment)])
            .ok()??;
        let dir = bf_vector::Directory::decode(&raw).ok()?;
        let codes = dir
            .entries()
            .iter()
            .map(|e| e.blob_range().end.max(e.codes_range().end))
            .max()?;
        let vectors = dir
            .entries()
            .iter()
            .map(|e| e.vectors_range().end)
            .max()?
            .max(codes);
        Some((codes, vectors))
    };
    measure().unwrap_or((0, 0))
}

/// Consecutive slabs merged while they fit in `max` rows together (a delta's cells are small).
fn pack_slabs(jobs: Vec<SlabJob>, max: usize) -> Vec<SlabJob> {
    let mut out: Vec<SlabJob> = Vec::new();
    for job in jobs {
        match out.last_mut() {
            Some(last) if last.rows.len() + job.rows.len() <= max => {
                let offset = last.centers.len();
                let mut rows: Vec<(u32, usize)> = last
                    .rows
                    .iter()
                    .copied()
                    .zip(last.assignment.iter().copied())
                    .chain(
                        job.rows
                            .iter()
                            .copied()
                            .zip(job.assignment.iter().map(|a| a + offset)),
                    )
                    .collect();
                rows.sort_unstable();
                (last.rows, last.assignment) = rows.into_iter().unzip();
                last.centers.extend(job.centers);
            }
            _ => out.push(job),
        }
    }
    out
}

/// One slab to build: its global rows (ascending), its leaf clusters' centers, and each row's
/// cluster among them.
struct SlabJob {
    rows: Vec<u32>,
    centers: Vec<Vec<f32>>,
    assignment: Vec<usize>,
}

/// How a build reads vectors from the spill: one row's vector, and a hint to the kernel that rows
/// are wanted soon (see `Phase`'s batches), so a batch's random reads overlap each other.
struct RowSource<'a> {
    read: &'a (dyn Fn(u32, &mut Vec<u8>) -> Vec<f32> + Sync),
    warm: &'a (dyn Fn(u32) + Sync),
}

/// A source with no read-ahead hint, for tests.
#[cfg(test)]
fn no_warm<'a>(read: &'a (dyn Fn(u32, &mut Vec<u8>) -> Vec<f32> + Sync)) -> RowSource<'a> {
    RowSource {
        read,
        warm: &|_| {},
    }
}

/// A cell's leaf groups: their centers, and each group's leaves (global leaf numbers).
type LeafGroups = (Vec<Vec<f32>>, Vec<Vec<u32>>);

/// Rows compared with their candidate centers together (see `assign_leaves`).
const ASSIGN_BLOCK: usize = 4;
/// Measured on a c7a.2xlarge at 1M rows of 1,024 dimensions, then rounded up to the next 1 us (so
/// a batch errs short of the budget). The slowest of the single-row phases (the scalar coarse
/// routing) took 6.8 us a row, and one BF16 scoring row 19 us. A runtime measurement was left out
/// on purpose: a batch's size must be fixed before the first batch exists to time, and a timing
/// would make batch boundaries vary between runs (the output would not, but the tests' reasoning
/// would be harder).
const ROW_NS: u64 = 7_000;
const BF16_NS: u64 = 20_000;
/// Rows per batch for the row reads, ordering, routing, and scalar scoring blocks, and for the
/// BF16 scorer, when helper threads can claim batches: no batch holds a helper for longer than the
/// elastic latency budget. Each is a multiple of the scoring width, and rows score the same in
/// any batch (`Scorer::nearest` verifies exactly, and the kernels keep their four-row lanes).
const ROW_BATCH: usize = elastic::rows_within_budget(ROW_NS);
const BF16_BATCH: usize = elastic::rows_within_budget(BF16_NS);
/// Batches for a phase with no helpers (one or two cores, or another build holds the helpers):
/// as large as before helpers existed, since small ones only cost the BF16 center-block reuse.
const ROW_LARGE: usize = 128;
const BF16_LARGE: usize = 2048;
/// Read disjoint batches directly into their final slots in the slab's packed vector buffer.
fn read_slab(
    spill: &std::fs::File,
    offsets: &[u32],
    rows: &[u32],
    width: usize,
    data: &mut [u8],
) -> Result<(), ApiError> {
    let phase = elastic::Phase::new(rows.len(), ROW_BATCH, ROW_LARGE);
    let batch = phase.rows();
    let batches: Vec<_> = rows
        .chunks(batch)
        .zip(data.chunks_mut(batch * width).map(std::sync::Mutex::new))
        .collect();
    let reads =
        phase
            .map_items(
                &batches,
                || (),
                |(), (rows, bytes)| {
                    let mut bytes = bytes
                        .lock()
                        .expect("slab batch was not read by another worker");
                    Some(rows.iter().zip(bytes.chunks_exact_mut(width)).try_for_each(
                        |(row, bytes)| {
                            spill.read_exact_at(
                                bytes,
                                u64::from(offsets[*row as usize]) * width as u64,
                            )
                        },
                    ))
                },
            )
            .expect("slab reads cannot be cancelled");
    reads
        .into_iter()
        .collect::<Result<_, _>>()
        .map_err(segment::index_error)
}

/// The leaf for a row whose norm-expansion distances to every candidate were non-finite (the
/// expansion `|a|^2 + |b|^2 - 2ab` overflows to infinity or NaN once a squared norm passes
/// `f32::MAX`, which a finite f32 vector with components near 1e19 does). Compares the row with
/// each candidate (every leaf if there are none) by direct squared distance, totally ordered, and
/// breaks ties toward the lower leaf, so that when even those are all infinite the row goes
/// deterministically to the lowest candidate. Always returns a valid leaf for a non-empty `leaves`.
pub(crate) fn exact_nearest(
    row: &[f32],
    leaves: &[Vec<f32>],
    candidates: impl IntoIterator<Item = u32>,
) -> u32 {
    let mut candidates = candidates.into_iter().peekable();
    let distance = |l: u32| bf_vector::squared_distance(row, &leaves[l as usize]);
    let pick = |l: u32| (distance(l), l);
    let order = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    if candidates.peek().is_some() {
        candidates.map(pick).min_by(order)
    } else {
        (0..leaves.len() as u32).map(pick).min_by(order)
    }
    .map_or(0, |(_, l)| l)
}

/// Squared norm of `v`.
fn norm2(v: &[f32]) -> f32 {
    bf_vector::dots_x4([v, v, v, v], v)[0]
}

/// Squared distances from each of `rows` (with squared norms `norms`) to `count` centers given
/// by `center(n)` as (center, squared norm): `out[row][n]`. The SIMD kernel reads each center
/// once for four rows, without repacking the selected centers for every block.
#[allow(clippy::needless_range_loop)] // n addresses the center and each row's output.
fn block_distances<'a>(
    rows: &[&[f32]],
    norms: &[f32],
    count: usize,
    center: impl Fn(usize) -> (&'a [f32], f32),
) -> Vec<Vec<f32>> {
    let mut out = vec![vec![0f32; count]; rows.len()];
    for n in 0..count {
        let (c, cn) = center(n);
        for start in (0..rows.len()).step_by(4) {
            let pick = |j: usize| rows[(start + j).min(rows.len() - 1)];
            let dots = bf_vector::dots_x4([pick(0), pick(1), pick(2), pick(3)], c);
            for (j, dot) in dots.iter().enumerate().take(rows.len() - start) {
                out[start + j][n] = norms[start + j] + cn - 2.0 * dot;
            }
        }
    }
    out
}

/// Coarse cells a row's nearest leaf is looked for in.
const NEAR_CELLS: usize = 4;
/// Training rows per leaf cluster (as the index builder samples).
const LEAF_SAMPLES: usize = 32;
/// Most leaves in a cell that train one-level (about the index builder's two-level threshold).
const ONE_LEVEL_LEAVES: usize = 1024;
/// Leaf groups searched per row, over its near cells.
const GROUP_PROBES: usize = 12;

/// Train each cell's leaf clusters on a sample of its rows, then give every row the nearest leaf
/// among the leaves of its `NEAR_CELLS` nearest cells, and recompute each leaf's center from all
/// of its rows and assign again once. A row near a cell boundary then sits in the cluster
/// whose center is nearest to it, wherever that cluster's slab is, so the clusters a query
/// probes hold more of its neighbors: on BEIR NQ, a row's own cluster was its nearest one only
/// 80% of the time with each cell clustered on its own. Each cell's leaves (and the rows that
/// chose them) make one slab, or several when they hold more than `max` rows. `None` once
/// `stopping` says so (checked between cells and rows).
/// Leaves each row is compared with in the second assignment: its leaf's nearest neighbors, by
/// the refined centers. Rows move to leaves near their old one, so on BEIR NQ 80 neighbors keep
/// recall@10 within 0.0003 of a full second assignment at about a fifth of its time. A full pass
/// also evens out leaf sizes a little more (the row-weighted mean leaf size, which sets how many
/// rows a query scans, is 2 percent larger here), and each doubling of this count closes less of
/// that gap for more time.
const REASSIGN_NEIGHBORS: usize = 80;

/// For each leaf, the `k` leaves whose centers are nearest to it (itself first), looked for among
/// the leaves of its `NEAR_CELLS` nearest coarse cells.
fn leaf_neighbors(
    leaves: &[Vec<f32>],
    coarse: &[Vec<f32>],
    ranges: &[std::ops::Range<usize>],
    k: usize,
) -> Vec<Vec<u32>> {
    let near = NEAR_CELLS.min(coarse.len()).max(1);
    leaves
        .par_iter()
        .enumerate()
        .map(|(l, center)| {
            let mut cells: Vec<(f32, usize)> = coarse
                .iter()
                .enumerate()
                .map(|(i, c)| (bf_vector::squared_distance(center, c), i))
                .collect();
            cells.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            cells.truncate(near);
            let mut found: Vec<(f32, u32)> = Vec::new();
            for (_, cell) in cells {
                for j in ranges[cell].clone() {
                    let d = if j == l {
                        0.0
                    } else {
                        bf_vector::squared_distance(center, &leaves[j])
                    };
                    found.push((d, j as u32));
                }
            }
            let by_distance =
                |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
            if found.len() > k {
                found.select_nth_unstable_by(k - 1, by_distance);
                found.truncate(k);
            }
            found.sort_unstable_by(by_distance);
            found.into_iter().map(|(_, j)| j).collect()
        })
        .collect()
}

/// Assigns again every row of each leaf, among that leaf's `neighbors` only. Rows of one leaf
/// share one short candidate list, so a leaf's rows are scored together against centers that stay
/// in cache. `leaf_of` is updated in place.
fn reassign_nearby(
    present: &[u32],
    source: &RowSource,
    leaves: &[Vec<f32>],
    neighbors: &[Vec<u32>],
    leaf_of: &mut [u32],
    stopping: &(dyn Fn() -> bool + Sync),
) -> Option<usize> {
    let RowSource {
        read: read_row,
        warm,
    } = *source;
    let mut by_leaf: Vec<Vec<u32>> = vec![Vec::new(); leaves.len()];
    for (p, l) in leaf_of.iter().enumerate() {
        by_leaf[*l as usize].push(p as u32);
    }
    let norms: Vec<f32> = leaves.par_iter().map(|l| norm2(l)).collect();
    let phase = elastic::Phase::new(present.len(), ROW_BATCH, ROW_LARGE);
    let batches: Vec<_> = by_leaf
        .iter()
        .zip(neighbors)
        .enumerate()
        .flat_map(|(leaf, (rows, near))| {
            rows.chunks(phase.rows())
                .map(move |rows| (leaf, rows, near))
        })
        .collect();
    let moved = phase.map_items(&batches, Vec::new, |buf, &(leaf, rows, near)| {
        if stopping() {
            return None;
        }
        rows.iter().for_each(|p| warm(present[*p as usize]));
        let vectors: Vec<Vec<f32>> = rows
            .iter()
            .map(|p| read_row(present[*p as usize], buf))
            .collect();
        let refs: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
        let row_norms: Vec<f32> = vectors.iter().map(|v| norm2(v)).collect();
        let d = block_distances(&refs, &row_norms, near.len(), |n| {
            let j = near[n] as usize;
            (leaves[j].as_slice(), norms[j])
        });
        let mut out = Vec::new();
        for ((row, ds), vector) in rows.iter().zip(d).zip(&vectors) {
            let mut best = (f32::INFINITY, u32::MAX);
            for (x, j) in ds.iter().zip(near) {
                if *x < best.0 || (*x == best.0 && *j < best.1) {
                    best = (*x, *j);
                }
            }
            if best.1 == u32::MAX {
                // Every distance was non-finite: keep the row's leaf unless an exact
                // distance finds a finite, nearer one.
                best.1 = exact_nearest(vector, leaves, near.iter().copied());
            }
            if best.1 != leaf as u32 {
                out.push((*row, best.1));
            }
        }
        Some(out)
    })?;
    let mut count = 0;
    for (p, l) in moved.into_iter().flatten() {
        leaf_of[p as usize] = l;
        count += 1;
    }
    Some(count)
}

fn assign_leaves(
    present: &[u32],
    source: &RowSource,
    coarse: &[Vec<f32>],
    cell_rows: Vec<Vec<u32>>,
    cluster_rows: usize,
    max: usize,
    stopping: &(dyn Fn() -> bool + Sync),
) -> Option<Vec<SlabJob>> {
    let RowSource {
        read: read_row,
        warm,
    } = *source;
    #[cfg(test)]
    experiment::capture(present, read_row, coarse, &cell_rows, cluster_rows, max);
    let distance = bf_vector::squared_distance;
    let t0 = std::time::Instant::now();
    let training = Stage::new("leaf_kmeans");
    let mut leaves: Vec<Vec<f32>> = Vec::new();
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(cell_rows.len());
    // Each cell's leaf groups (global leaf numbers).
    let mut members: Vec<Vec<Vec<u32>>> = Vec::with_capacity(cell_rows.len());
    for (cell, rows) in cell_rows.iter().enumerate() {
        if stopping() {
            return None;
        }
        let start = leaves.len();
        if !rows.is_empty() {
            let k = (rows.len() / cluster_rows).max(1);
            // A deterministic sample: a partial Fisher-Yates shuffle seeded by the cell.
            let mut picks = rows.clone();
            let n = (k * LEAF_SAMPLES).min(picks.len());
            let mut state =
                0x2545_F491_4F6C_DD1Du64 ^ (cell as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for i in 0..n {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let j = i + (state as usize) % (picks.len() - i);
                picks.swap(i, j);
            }
            picks.truncate(n);
            let sample: Vec<Vec<f32>> = picks
                .par_chunks(ROW_LARGE)
                .map_init(Vec::new, |buf, chunk| {
                    chunk.iter().for_each(|g| warm(*g));
                    chunk.iter().map(|g| read_row(*g, buf)).collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
                .into_iter()
                .flatten()
                .collect();
            let refs: Vec<&[f32]> = sample.iter().map(|v| v.as_slice()).collect();
            // Leaves are grouped under about sqrt(k) centers for the assignment below. A large
            // cell trains two-level, and its parents' leaves are the groups: one-level training
            // compares every sample with every leaf, so its cost grows with the square of the
            // leaves (5.5 times the per-cell build at 1,700 leaves a cell). A small cell trains
            // one-level (0.003 more recall@10 on NQ at 420 leaves a cell), and its leaves are
            // grouped by a k-means over them.
            let mut cell_groups = Vec::new();
            if k > ONE_LEVEL_LEAVES {
                let (_, children) = bf_vector::kmeans_two_level(&refs, k, 8, 42 + cell as u64);
                for group in children {
                    let first = leaves.len() as u32;
                    leaves.extend(group);
                    cell_groups.push((first..leaves.len() as u32).collect::<Vec<u32>>());
                }
            } else {
                let trained = math::kmeans(&refs, k, 8, 42 + cell as u64);
                let trained_refs: Vec<&[f32]> = trained.iter().map(Vec::as_slice).collect();
                let g = (trained.len() as f64).sqrt().ceil() as usize;
                let centers = math::kmeans(&trained_refs, g, 8, 7 + cell as u64);
                cell_groups = vec![Vec::new(); centers.len()];
                for leaf in &trained {
                    cell_groups[bf_vector::nearest_center(leaf, &centers)]
                        .push(leaves.len() as u32);
                    leaves.push(leaf.clone());
                }
                cell_groups.retain(|g| !g.is_empty());
            }
            members.push(cell_groups);
        } else {
            members.push(Vec::new());
        }
        ranges.push(start..leaves.len());
    }
    drop(cell_rows);
    drop(training);
    tracing::info!(
        "recluster: {} leaves trained in {:.0}s",
        leaves.len(),
        t0.elapsed().as_secs_f64()
    );
    let near = NEAR_CELLS.min(coarse.len()).max(1);
    let probes = GROUP_PROBES;
    let by_distance = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    // Native BF16 matrix throughput amortizes packing for large center tables. Other CPUs
    // and small layouts retain the existing four-row kernel.
    let native = bf_vector::bf16_matrix_accelerated()
        && leaves.len() >= 1024
        && leaves.first().is_some_and(|l| l.len() >= 128);
    #[cfg(test)]
    let experiment = std::env::var_os("RR4_INPUT").is_some();
    #[cfg(test)]
    let batched = if experiment {
        std::env::var_os("RR4_BATCHED").is_some()
    } else {
        native
    };
    #[cfg(not(test))]
    let batched = native;
    // Coarse centers never move during leaf refinement. Cache their four nearest IDs, with
    // four bytes per row for the ordinary 32-cell layout. Larger explicit layouts retain
    // the uncached path, so no index is narrowed to a byte.
    let near_cells_cache = std::sync::OnceLock::<Vec<[u8; NEAR_CELLS]>>::new();
    #[cfg(test)]
    let cache_neighbors = batched
        && coarse.len() <= 256
        && (!experiment || std::env::var_os("RR4_CACHE_CELLS").is_some());
    #[cfg(not(test))]
    let cache_neighbors = batched && coarse.len() <= 256;
    #[cfg(test)]
    let batch_rows = std::env::var("RR4_BATCH_ROWS")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    #[cfg(not(test))]
    let batch_rows: usize = 0;
    // Zero: the phase picks its own size (`BF16_BATCH` with helpers, `BF16_LARGE` without).
    assert!(batch_rows.is_multiple_of(ASSIGN_BLOCK));
    let assign = |leaves: &[Vec<f32>]| -> Option<Vec<u32>> {
        let _assignment = Stage::new("leaf_assignment");
        // Each cell's leaves under about sqrt(leaves) group centers (the means of their leaves),
        // so a row compares against the groups of its near cells and the leaves of its nearest
        // groups only, not every leaf of every near cell (a 100M layout has about 15,600 leaves a
        // cell).
        let dims = leaves.first().map_or(0, Vec::len);
        let groups: Vec<LeafGroups> = members
            .par_iter()
            .map(|cell_groups| {
                let centers = cell_groups
                    .iter()
                    .map(|group| {
                        let mut sum = vec![0f64; dims];
                        for &l in group {
                            for (s, x) in sum.iter_mut().zip(&leaves[l as usize]) {
                                *s += f64::from(*x);
                            }
                        }
                        sum.iter()
                            .map(|s| (*s / group.len() as f64) as f32)
                            .collect()
                    })
                    .collect();
                (centers, cell_groups.clone())
            })
            .collect();
        #[cfg(test)]
        let order_compared = std::sync::atomic::AtomicU64::new(0);
        // A row's nearest groups among its near cells, nearest first.
        let near_groups = |v: &[f32], cached: Option<&[u8; NEAR_CELLS]>| {
            let mut found: Vec<(f32, usize)> = Vec::new();
            let mut packed = [0u8; NEAR_CELLS];
            let mut visit = |cell: usize| {
                for (j, center) in groups[cell].0.iter().enumerate() {
                    found.push((distance(v, center), cell << 32 | j));
                }
            };
            if let Some(cells) = cached {
                for cell in &cells[..near] {
                    visit(usize::from(*cell));
                }
            } else {
                let mut cells: Vec<(f32, usize)> = coarse
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (distance(v, c), i))
                    .collect();
                if cells.len() > near {
                    cells.select_nth_unstable_by(near - 1, by_distance);
                    cells.truncate(near);
                }
                for (i, (_, cell)) in cells.into_iter().enumerate() {
                    if cache_neighbors {
                        packed[i] = cell as u8;
                    }
                    visit(cell);
                }
            }
            #[cfg(test)]
            order_compared.fetch_add(
                (if cached.is_some() { 0 } else { coarse.len() } + found.len()) as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            if found.len() > probes && !cache_neighbors {
                found.select_nth_unstable_by(probes - 1, by_distance);
                found.truncate(probes);
            }
            (found, packed)
        };
        // Leaves are far larger than the CPU caches (13,400 of 4 KB each on BEIR NQ), and rows in
        // ID order are scattered over them, so every comparison would miss. Rows are visited in
        // the order of their nearest group instead: neighbors in that order compare with the same
        // few groups' leaves, which stay cached. The group pass costs a small part of the leaf one.
        let offsets: Vec<usize> = groups
            .iter()
            .scan(0usize, |at, (centers, _)| {
                let start = *at;
                *at += centers.len();
                Some(start)
            })
            .collect();
        let group_count = offsets
            .last()
            .map_or(0, |o| o + groups.last().map_or(0, |g| g.0.len()));
        let order_stage = Stage::new("assignment_order");
        let nearest = |v: &[f32], cached: Option<&[u8; NEAR_CELLS]>| {
            let (found, packed) = near_groups(v, cached);
            let group = found.into_iter().min_by(by_distance).map_or(0, |(_, key)| {
                (offsets[key >> 32] + (key & 0xFFFF_FFFF)) as u32
            });
            (group, packed)
        };
        let nearest_group: Vec<u32> = if cache_neighbors {
            let nearest_and_cells = elastic::Phase::new(present.len(), ROW_BATCH, ROW_LARGE)
                .map_chunks(present, Vec::new, |buf, start, rows| {
                    if stopping() {
                        return None;
                    }
                    let cells = near_cells_cache.get();
                    rows.iter().for_each(|g| warm(*g));
                    Some(
                        rows.iter()
                            .enumerate()
                            .map(|(i, g)| {
                                let v = read_row(*g, buf);
                                nearest(&v, cells.map(|cells| &cells[start + i]))
                            })
                            .collect::<Vec<_>>(),
                    )
                })?;
            let (nearest_group, cells): (Vec<_>, Vec<_>) =
                nearest_and_cells.into_iter().flatten().unzip();
            if near_cells_cache.get().is_none() {
                let _ = near_cells_cache.set(cells);
            }
            nearest_group
        } else {
            elastic::Phase::new(present.len(), ROW_BATCH, ROW_LARGE)
                .map_chunks(present, Vec::new, |buf, _, rows| {
                    if stopping() {
                        return None;
                    }
                    rows.iter().for_each(|g| warm(*g));
                    Some(
                        rows.iter()
                            .map(|g| nearest(&read_row(*g, buf), None).0)
                            .collect::<Vec<_>>(),
                    )
                })?
                .into_iter()
                .flatten()
                .collect()
        };
        // A counting sort of row positions by nearest group.
        let mut starts = vec![0usize; group_count + 1];
        for g in &nearest_group {
            starts[*g as usize + 1] += 1;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut order = vec![0u32; present.len()];
        for (i, g) in nearest_group.iter().enumerate() {
            order[starts[*g as usize]] = i as u32;
            starts[*g as usize] += 1;
        }
        drop(nearest_group);
        drop(starts);
        drop(order_stage);
        let score_stage = Stage::new("assignment_score");
        // Rows in blocks of neighbors in that order: a block compares with the union of its rows'
        // nearest groups (nearly the same groups for neighbors), four rows per pass over each
        // center, as dot products against precomputed squared norms.
        let leaf_norms: Vec<f32> = leaves.par_iter().map(|l| norm2(l)).collect();
        let group_norms: Vec<Vec<f32>> = groups
            .iter()
            .map(|(centers, _)| centers.iter().map(|c| norm2(c)).collect())
            .collect();
        let compared = std::sync::atomic::AtomicU64::new(0);
        let routing_nanos = std::sync::atomic::AtomicU64::new(0);
        let profile = std::env::var_os("BF_TRACE_STAGES").is_some();
        let route = |buf: &mut Vec<u8>, block: &[u32]| {
            if stopping() {
                return None;
            }
            let route_started = profile.then(std::time::Instant::now);
            let rows: Vec<Vec<f32>> = block
                .iter()
                .map(|i| read_row(present[*i as usize], buf))
                .collect();
            let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
            let norms: Vec<f32> = rows.iter().map(|r| norm2(r)).collect();
            // The block's near cells, and each row's nearest groups among all of their groups.
            let mut cells: Vec<usize> = Vec::new();
            for (r, v) in refs.iter().enumerate() {
                if let Some(cached) = near_cells_cache.get() {
                    cells.extend(
                        cached[block[r] as usize][..near]
                            .iter()
                            .map(|c| usize::from(*c)),
                    );
                    continue;
                }
                let mut by_cell: Vec<(f32, usize)> = coarse
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (distance(v, c), i))
                    .collect();
                if by_cell.len() > near {
                    by_cell.select_nth_unstable_by(near - 1, by_distance);
                    by_cell.truncate(near);
                }
                cells.extend(by_cell.into_iter().map(|(_, c)| c));
            }
            cells.sort_unstable();
            cells.dedup();
            let keys: Vec<usize> = cells
                .iter()
                .flat_map(|&cell| (0..groups[cell].0.len()).map(move |j| cell << 32 | j))
                .collect();
            let group_d = block_distances(&refs, &norms, keys.len(), |n| {
                let key = keys[n];
                (
                    groups[key >> 32].0[key & 0xFFFF_FFFF].as_slice(),
                    group_norms[key >> 32][key & 0xFFFF_FFFF],
                )
            });
            let mut wanted: Vec<usize> = Vec::new();
            for d in &group_d {
                let mut found: Vec<(f32, usize)> =
                    d.iter().enumerate().map(|(n, d)| (*d, keys[n])).collect();
                if found.len() > probes {
                    found.select_nth_unstable_by(probes - 1, by_distance);
                    found.truncate(probes);
                }
                wanted.extend(found.into_iter().map(|(_, key)| key));
            }
            wanted.sort_unstable();
            wanted.dedup();
            compared.fetch_add(
                ((keys.len()
                    + wanted
                        .iter()
                        .map(|key| groups[key >> 32].1[key & 0xFFFF_FFFF].len())
                        .sum::<usize>())
                    * refs.len()) as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            if let Some(start) = route_started {
                routing_nanos.fetch_add(
                    start.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            Some(assignment::Block {
                rows,
                norms,
                wanted,
            })
        };
        #[cfg(test)]
        let reduced = if experiment {
            std::env::var_os("RR4_BF16").is_some()
        } else {
            native
        };
        #[cfg(not(test))]
        let reduced = native;
        let scorer =
            batched.then(|| assignment::Scorer::with_bf16(leaves, &leaf_norms, &groups, reduced));
        let phase = match (batched, batch_rows) {
            (true, 0) => elastic::Phase::new(order.len(), BF16_BATCH, BF16_LARGE),
            (true, rows) => elastic::Phase::new(order.len(), rows, rows),
            (false, _) => elastic::Phase::new(order.len(), ROW_BATCH, ROW_LARGE),
        };
        let ordered = phase.map_chunks(&order, Vec::new, |buf, _, batch| {
            batch.iter().for_each(|i| warm(present[*i as usize]));
            let blocks: Vec<_> = batch
                .chunks(ASSIGN_BLOCK)
                .map(|block| route(buf, block))
                .collect::<Option<_>>()?;
            if batched {
                return Some(scorer.as_ref().unwrap().nearest(&blocks));
            }
            let mut out = Vec::new();
            for block in blocks {
                let refs: Vec<_> = block.rows.iter().map(Vec::as_slice).collect();
                let candidates: Vec<u32> = block
                    .wanted
                    .iter()
                    .flat_map(|key| groups[key >> 32].1[key & 0xFFFF_FFFF].iter().copied())
                    .collect();
                let ds = block_distances(&refs, &block.norms, candidates.len(), |n| {
                    let l = candidates[n] as usize;
                    (leaves[l].as_slice(), leaf_norms[l])
                });
                for (row, vector) in ds.into_iter().zip(&refs) {
                    let mut best = (f32::INFINITY, u32::MAX);
                    for (d, &l) in row.iter().zip(&candidates) {
                        if *d < best.0 || (*d == best.0 && l < best.1) {
                            best = (*d, l);
                        }
                    }
                    if best.1 == u32::MAX {
                        best.1 = exact_nearest(vector, leaves, candidates.iter().copied());
                    }
                    out.push(best.1);
                }
            }
            Some(out)
        })?;
        drop(score_stage);
        if profile {
            Stage::record(
                "assignment_routing_service",
                std::time::Duration::from_nanos(routing_nanos.into_inner()),
            );
        }
        #[cfg(test)]
        if let Some(scorer) = &scorer {
            eprintln!("RR4 matrix_and_verification_evals={:?}", scorer.counts());
        }
        #[cfg(test)]
        if std::env::var_os("RR4_INPUT").is_some() {
            let main =
                compared.load(std::sync::atomic::Ordering::Relaxed) as f64 / present.len() as f64;
            let ordering = order_compared.load(std::sync::atomic::Ordering::Relaxed) as f64
                / present.len() as f64;
            let total = main
                + ordering
                + if cache_neighbors {
                    0.
                } else {
                    coarse.len() as f64
                };
            let (matrix, verification) = scorer.as_ref().map_or((0, 0), |s| s.counts());
            let verification = verification as f64 / present.len() as f64;
            let saved = if reduced {
                matrix as f64 / present.len() as f64 * 2.
            } else {
                0.
            };
            let bytes = ((total + verification) * 4. - saved) * dims as f64;
            eprintln!(
                "RR4 score_evals_per_row={main:.3} order_evals_per_row={ordering:.3} total_evals_per_row={:.3} logical_center_bytes_per_row={bytes:.0}",
                total + verification
            );
        }
        if stopping() {
            return None;
        }
        tracing::info!(
            "recluster: {:.0} centers compared per row",
            compared.into_inner() as f64 / present.len().max(1) as f64
        );
        let mut leaf_of = vec![0u32; present.len()];
        for (i, l) in order.iter().zip(ordered.into_iter().flatten()) {
            leaf_of[*i as usize] = l;
        }
        #[cfg(test)]
        experiment::record_assignments(&leaf_of);
        Some(leaf_of)
    };
    let mut leaf_of = assign(&leaves)?;
    tracing::info!(
        "recluster: rows assigned at {:.0}s",
        t0.elapsed().as_secs_f64()
    );
    // One refinement: recompute every leaf center from its rows, and assign again. The second
    // assignment compares a row with its leaf's nearest leaves only, since a refined center moves
    // little and a row changes leaf to a nearby one. (Stopping at the recomputed centers, without
    // it, cost 0.002 to 0.003 of recall@10 on NQ; a full second assignment costs five times the
    // time of this one, for 0.0003.)
    {
        let refinement = Stage::new("refine_centers");
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); leaves.len()];
        for (g, l) in present.iter().zip(&leaf_of) {
            members[*l as usize].push(*g);
        }
        let dims = leaves.first().map_or(0, Vec::len);
        let centers: Vec<Vec<f32>> = members
            .par_iter()
            .zip(leaves.par_iter())
            .map_init(Vec::new, |buf, (rows, old)| {
                if rows.is_empty() {
                    return old.clone();
                }
                let mut sum = vec![0f64; dims];
                rows.iter().for_each(|g| warm(*g));
                for g in rows {
                    for (s, x) in sum.iter_mut().zip(read_row(*g, buf)) {
                        *s += f64::from(x);
                    }
                }
                sum.iter()
                    .map(|s| (*s / rows.len() as f64) as f32)
                    .collect()
            })
            .collect();
        drop(members);
        leaves = centers;
        drop(refinement);
        let stage = Stage::new("neighbor_lists");
        let lists = leaf_neighbors(&leaves, coarse, &ranges, REASSIGN_NEIGHBORS);
        drop(stage);
        let _stage = Stage::new("leaf_reassignment");
        let moved = reassign_nearby(present, source, &leaves, &lists, &mut leaf_of, stopping)?;
        tracing::info!(
            moved,
            rows = present.len(),
            "recluster: refined at {:.0}s",
            t0.elapsed().as_secs_f64()
        );
    }
    {
        // Leaf size spread, to see what a pass does to query scan cost: the row-weighted mean leaf
        // size is the expected size of the leaf a random row sits in.
        let mut counts = vec![0u64; leaves.len()];
        for l in &leaf_of {
            counts[*l as usize] += 1;
        }
        let total: u64 = counts.iter().sum();
        let weighted = counts.iter().map(|n| n * n).sum::<u64>() as f64 / total.max(1) as f64;
        counts.sort_unstable();
        let at = |q: f64| counts[((counts.len() as f64 * q) as usize).min(counts.len() - 1)];
        tracing::info!(
            leaves = counts.len(),
            empty = counts.iter().filter(|n| **n == 0).count(),
            p50 = at(0.5),
            p99 = at(0.99),
            max = counts[counts.len() - 1],
            row_weighted_mean = weighted,
            "recluster: leaf sizes"
        );
        if std::env::var_os("BF_TRACE_STAGES").is_some() {
            eprintln!(
                "RR9 leaf_sizes p50={} p99={} max={} row_weighted_mean={weighted:.2}",
                at(0.5),
                at(0.99),
                counts[counts.len() - 1]
            );
        }
    }
    // Each cell's leaves, with the rows that chose them, in ascending row order.
    let cell_of: Vec<usize> = ranges
        .iter()
        .enumerate()
        .flat_map(|(cell, r)| std::iter::repeat_n(cell, r.len()))
        .collect();
    let mut by_cell: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ranges.len()];
    for (g, l) in present.iter().zip(&leaf_of) {
        by_cell[cell_of[*l as usize]].push((*g, *l));
    }
    drop(leaf_of);
    let mut jobs = Vec::new();
    for (cell, rows) in by_cell.into_iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let range = ranges[cell].clone();
        // A cell over `max` rows is split by leaves into pieces of about equal rows.
        let mut counts = vec![0usize; range.len()];
        for (_, l) in &rows {
            counts[*l as usize - range.start] += 1;
        }
        let pieces = rows.len().div_ceil(max);
        let target = rows.len().div_ceil(pieces);
        let mut piece_of = vec![0usize; range.len()];
        let (mut piece, mut filled) = (0usize, 0usize);
        for (i, n) in counts.iter().enumerate() {
            if filled > 0 && filled + n > target && piece + 1 < pieces {
                piece += 1;
                filled = 0;
            }
            piece_of[i] = piece;
            filled += n;
        }
        for p in 0..=piece {
            let local: Vec<usize> = (0..range.len()).filter(|i| piece_of[*i] == p).collect();
            let mut index_of = vec![usize::MAX; range.len()];
            for (j, i) in local.iter().enumerate() {
                index_of[*i] = j;
            }
            let (ids, assignment): (Vec<u32>, Vec<usize>) = rows
                .iter()
                .filter(|(_, l)| piece_of[*l as usize - range.start] == p)
                .map(|(g, l)| (*g, index_of[*l as usize - range.start]))
                .unzip();
            if ids.is_empty() {
                continue;
            }
            let centers = local
                .iter()
                .map(|i| leaves[range.start + i].clone())
                .collect();
            jobs.push(SlabJob {
                rows: ids,
                centers,
                assignment,
            });
        }
    }
    Some(jobs)
}

/// How much slab memory a build lets its encodings and uploads hold at once.
///
/// Per row, a slab being encoded holds its packed rows, the encoded blob, and the blob laid out
/// from it: the reference [`SLAB_ROW_BYTES`] (1,024 dimensions in f16, a 2,224-byte blob row)
/// scaled by this build's own blob row, so wider rows count for more and narrower for less, and
/// never saturate. An upload in flight holds the blob and its container: two blob rows. The
/// budget is `max_slab_rows` of the (scaled) reference rows. Whatever the budget, one upload
/// in flight never holds back the next slab's encoding: that is the overlap main always had,
/// and a floor at full-size slabs, where an upload's two blobs and an encoding together
/// exceed the budget.
struct SlabBudget {
    max: u64,
    blob_row: u64,
    row_bytes: u64,
}
impl SlabBudget {
    /// The blob row of the reference width of [`SLAB_ROW_BYTES`].
    const REFERENCE_BLOB_ROW: u64 = 2_224;
    fn new(max_slab_rows: u64, blob_row: u64) -> Self {
        let row_bytes = (SLAB_ROW_BYTES * blob_row).div_ceil(Self::REFERENCE_BLOB_ROW);
        Self {
            max: max_slab_rows,
            blob_row,
            row_bytes,
        }
    }
    /// Bytes a slab of `rows` rows holds while it is encoded (before its upload is charged).
    fn build(&self, rows: u32) -> u64 {
        u64::from(rows) * self.row_bytes.saturating_sub(self.blob_row)
    }
    /// Bytes its upload holds once it is spawned.
    fn upload(&self, rows: u32) -> u64 {
        u64::from(rows) * 2 * self.blob_row
    }
    /// Whether the next slab (needing `build_bytes`) waits for an upload to finish, with
    /// `in_flight` bytes held by `uploads` unfinished uploads.
    fn must_wait(&self, in_flight: u64, uploads: usize, build_bytes: u64) -> bool {
        uploads > 1 && in_flight + build_bytes > self.max * self.row_bytes
    }
}

/// A test makes the upload of one slab (by position) of one namespace's build fail.
#[cfg(test)]
static FAIL_UPLOAD: std::sync::Mutex<Option<(String, usize)>> = std::sync::Mutex::new(None);
/// A test makes the upload task of one slab of one namespace's build panic.
#[cfg(test)]
static PANIC_UPLOAD: std::sync::Mutex<Option<(String, usize)>> = std::sync::Mutex::new(None);
/// A test holds every upload task of one namespace's build before its first request, counting
/// those that arrived, and wakes the test's `Notify` as each one does. The counter's `Arc` is
/// cloned into each held task, so its count shows which live.
#[cfg(test)]
type UploadGate = (
    String,
    Arc<tokio::sync::Semaphore>,
    Arc<std::sync::atomic::AtomicUsize>,
    Arc<tokio::sync::Notify>,
);
#[cfg(test)]
static HOLD_UPLOADS: std::sync::Mutex<Option<UploadGate>> = std::sync::Mutex::new(None);

// A test observes only its own foreground build. Other reclusters can finish between
// copying this spill and publishing its tier, so a process-global counter races them.
#[cfg(test)]
tokio::task_local! {
    static SPILL_ROWS: std::cell::Cell<u64>;
}

#[cfg(test)]
mod dead_row_tests {
    use super::*;
    use bf_storage::{Storage, StorageConfig};
    use bf_types::WriteRequest;
    use serde_json::json;

    fn vector(id: usize) -> Vec<f32> {
        (0..64)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    }

    /// Recluster 6,000 rows with every third deleted. Returns the spill rows and a digest of
    /// every object the recluster wrote, so a run can be compared with another build's.
    async fn run(deleted: &[usize]) -> (u64, String) {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = Engine::with_config(
            store.clone(),
            crate::EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                ..Default::default()
            },
        );
        for batch in 0..2 {
            let docs: Vec<_> = (batch * 3000..(batch + 1) * 3000)
                .map(|id| json!({"id": id, "vector": vector(id)}))
                .collect();
            let body = json!({"distance_metric": "euclidean_squared",
                "schema": {"vector": {"type": "[64]f16", "ann": true}}, "upsert_rows": docs});
            e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
                .await
                .unwrap();
            e.index_namespace("t", true).await.unwrap();
        }
        let body = json!({ "deletes": deleted });
        e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
            .await
            .unwrap();
        e.index_namespace("t", true).await.unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let rows = SPILL_ROWS
            .scope(std::cell::Cell::new(0), async {
                e.recluster(
                    "t",
                    &ReclusterOptions {
                        attribute: "vector".into(),
                        cells: 4,
                        cluster_rows: 60,
                        max_slab_rows: 3000,
                        scratch: scratch.path().to_owned(),
                    },
                )
                .await
                .unwrap();
                SPILL_ROWS.with(std::cell::Cell::get)
            })
            .await;
        let mut keys: Vec<String> = store
            .list("")
            .await
            .unwrap()
            .into_iter()
            .map(|o| o.key)
            .collect();
        keys.sort();
        let mut digest = std::collections::hash_map::DefaultHasher::new();
        for key in keys.iter().filter(|k| k.contains("slab")) {
            std::hash::Hash::hash(&store.get(key).await.unwrap().to_vec(), &mut digest);
        }
        (rows, format!("{:x}", std::hash::Hasher::finish(&digest)))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn spill_holds_only_live_rows_and_output_is_stable() {
        let deleted: Vec<usize> = (0..6000).filter(|i| i % 10 < 3).collect();
        let (rows, digest) = run(&deleted).await;
        eprintln!("RR8_DIGEST {digest}");
        assert_eq!(
            rows,
            6000 - deleted.len() as u64,
            "spill holds no dead rows"
        );
        assert_eq!(digest, run(&deleted).await.1);
    }
}

/// Rows whose norm-expansion distances are not finite (a zero vector, vectors with huge
/// components whose squared norm overflows `f32`) must still get a leaf, and be findable.
#[cfg(test)]
mod degenerate_row_tests {
    use super::*;
    use bf_storage::{Storage, StorageConfig};
    use bf_types::{QueryRequest, WriteRequest};
    use serde_json::json;

    const DIMS: usize = 16;

    fn vector(id: usize) -> Vec<f32> {
        (0..DIMS)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    }

    /// (id, vector) of the awkward rows added to 2,000 ordinary ones.
    fn awkward() -> Vec<(usize, Vec<f32>)> {
        vec![
            (90_001, vec![0.; DIMS]),
            (90_002, vec![1e30; DIMS]),
            (90_003, vec![-3e19; DIMS]),
            (90_004, (0..DIMS).map(|d| 1e30 * d as f32).collect()),
            (90_005, vec![f32::MAX; DIMS]),
        ]
    }

    async fn run(metric: &str) {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = Engine::with_config(
            store,
            crate::EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                ..Default::default()
            },
        );
        let mut docs: Vec<_> = (0..2000)
            .map(|id| json!({"id": id, "vector": vector(id)}))
            .collect();
        docs.extend(
            awkward()
                .into_iter()
                .map(|(id, v)| json!({"id": id, "vector": v})),
        );
        let body = json!({"distance_metric": metric,
            "schema": {"vector": {"type": format!("[{DIMS}]f32"), "ann": true}},
            "upsert_rows": docs});
        e.write("t", serde_json::from_value::<WriteRequest>(body).unwrap())
            .await
            .unwrap();
        // The write path admits zero and huge finite vectors but rejects non-finite ones (a
        // component beyond f32 range decodes to infinity).
        let over = json!({"upsert_rows": [{"id": 95_000, "vector": vec![1e39f64; DIMS]}]});
        assert!(
            e.write("t", serde_json::from_value::<WriteRequest>(over).unwrap())
                .await
                .is_err()
        );
        e.index_namespace("t", true).await.unwrap();
        let scratch = tempfile::tempdir().unwrap();
        e.recluster(
            "t",
            &ReclusterOptions {
                attribute: "vector".into(),
                cells: 4,
                cluster_rows: 40,
                max_slab_rows: 1000,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
        .unwrap();
        for (id, _) in awkward() {
            let q: QueryRequest = serde_json::from_value(
                json!({"rank_by": ["id", "asc"], "filters": ["id", "Eq", id], "top_k": 1, "include_attributes": ["id"]}),
            )
            .unwrap();
            let rows = e.query("t", q).await.unwrap().result.rows.unwrap();
            assert_eq!(rows.len(), 1, "{metric}: row {id} is findable by id");
            assert_eq!(rows[0]["id"], id);
        }
        for q in [vector(7), vec![0.; DIMS], vec![1e30; DIMS]] {
            let q: QueryRequest =
                serde_json::from_value(json!({"rank_by": ["vector", "ANN", q], "top_k": 5}))
                    .unwrap();
            // Distances to the awkward rows may be non-finite; the query must not panic.
            let _ = e.query("t", q).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zero_and_huge_rows_survive_recluster_euclidean() {
        run("euclidean_squared").await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zero_and_huge_rows_survive_recluster_cosine() {
        run("cosine_distance").await;
    }

    #[test]
    fn exact_nearest_is_total() {
        let leaves = vec![vec![1e30f32; 4], vec![-1e30; 4], vec![0.; 4]];
        let row = vec![f32::MAX; 4];
        // Every distance overflows: the lowest candidate wins, deterministically.
        assert_eq!(exact_nearest(&row, &leaves, [2u32, 1]), 1);
        assert_eq!(exact_nearest(&row, &leaves, std::iter::empty()), 0);
        // A finite distance beats the overflowing ones.
        assert_eq!(exact_nearest(&[0.9; 4], &leaves, std::iter::empty()), 2);
    }
}

#[cfg(test)]
mod leaf_policy_tests {
    use super::target_leaf_rows;

    #[test]
    fn coarse_leaves_start_at_the_measured_large_tier_and_then_stop_growing() {
        assert_eq!(target_leaf_rows(0), 200);
        assert_eq!(target_leaf_rows(100_000), 200);
        assert_eq!(target_leaf_rows(1_000_000), 200);
        assert_eq!(target_leaf_rows(2_681_468), 200);
        assert_eq!(target_leaf_rows(9_999_999), 200);
        assert_eq!(target_leaf_rows(10_000_000), 640);
        assert_eq!(target_leaf_rows(100_000_000), 640);
        assert_eq!(target_leaf_rows(u64::MAX), 640);
        let mut previous = 200;
        for rows in (0..=100_000_000).step_by(100_000) {
            let leaf = target_leaf_rows(rows);
            assert!(leaf >= previous && leaf <= 640);
            assert!(leaf == 200 || leaf.is_multiple_of(32));
            previous = leaf;
        }
    }
}

#[cfg(test)]
mod second_pass_tests {
    use super::*;

    fn unit(axis: usize, tilt: f32) -> Vec<f32> {
        let mut v = vec![0f32; 8];
        v[axis] = 1.0;
        v[(axis + 1) % 8] = tilt;
        v
    }

    #[test]
    fn neighbors_start_with_the_leaf_and_follow_center_distance() {
        // Six leaves along a line in one cell; leaf 0's nearest are 0, 1, 2 in that order.
        let leaves: Vec<Vec<f32>> = (0..6).map(|i| unit(0, i as f32 * 0.1)).collect();
        let coarse = vec![vec![0f32; 8], unit(4, 0.0)];
        let ranges = vec![0..6, 6..6];
        let lists = leaf_neighbors(&leaves, &coarse, &ranges, 3);
        assert_eq!(lists[0], vec![0, 1, 2]);
        assert_eq!(lists[3][0], 3);
        assert_eq!(lists[5], vec![5, 4, 3]);
        // More neighbors than leaves returns every leaf once.
        let all = leaf_neighbors(&leaves, &coarse, &ranges, 99);
        assert_eq!(all[2].len(), 6);
    }

    #[test]
    fn a_row_moves_to_a_listed_leaf_only_when_it_is_nearer() {
        let leaves = vec![unit(0, 0.0), unit(0, 1.0), unit(4, 0.0)];
        // Rows 0 and 1 sit on leaf 0; row 1 is really nearest leaf 1. Row 2 is nearest leaf 2,
        // which leaf 0 does not list, so it stays.
        let rows = [unit(0, 0.0), unit(0, 0.9), unit(4, 0.0)];
        let present: Vec<u32> = vec![0, 1, 2];
        let read = |g: u32, _: &mut Vec<u8>| rows[g as usize].clone();
        let neighbors = vec![vec![0, 1], vec![1, 0], vec![2, 1]];
        let mut leaf_of = vec![0, 0, 0];
        let moved = reassign_nearby(
            &present,
            &no_warm(&read),
            &leaves,
            &neighbors,
            &mut leaf_of,
            &|| false,
        )
        .unwrap();
        assert_eq!(moved, 1);
        assert_eq!(leaf_of, vec![0, 1, 0]);
        assert!(
            reassign_nearby(
                &present,
                &no_warm(&read),
                &leaves,
                &neighbors,
                &mut leaf_of,
                &|| true
            )
            .is_none()
        );
    }
}

/// Borrowed helpers change who runs a batch, never a result: every phase gives the same output
/// with helpers as without, under the build's own pool.
#[cfg(test)]
mod helper_tests {
    use super::*;
    use elastic::tests::{CORES, PLANNED};
    use std::sync::{Mutex, atomic::Ordering::Relaxed};

    /// Tests that fix the core count run one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn rows(n: usize, dims: usize) -> Vec<Vec<f32>> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..n)
            .map(|i| {
                let blob = (i % 7) as f32 * 3.0;
                (0..dims)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        blob + (state >> 40) as f32 / (1u64 << 24) as f32
                    })
                    .collect()
            })
            .collect()
    }

    /// Run `work` on the build's pool with helpers off (`None`) or planned (`Some`), returning what
    /// it produced and the helpers planned. A helper run retries while another test holds the
    /// spare cores, so a run that never got helpers does not count.
    fn compare<T: PartialEq + std::fmt::Debug + Send>(work: impl Fn() -> T + Sync) {
        let _serial = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let spare = std::thread::available_parallelism().map_or(2, |n| n.get());
        CORES.store(1, Relaxed);
        let off = pool().install(&work);
        CORES.store(spare + 8, Relaxed);
        let mut helped = false;
        for _ in 0..200 {
            let before = PLANNED.load(Relaxed);
            let on = pool().install(&work);
            assert_eq!(on, off, "helpers changed a result");
            if PLANNED.load(Relaxed) > before {
                helped = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        CORES.store(0, Relaxed);
        assert!(helped, "no run planned any helpers");
    }

    fn assignment(vectors: &[Vec<f32>], coarse: usize, cluster_rows: usize) -> Vec<SlabJob> {
        let present: Vec<u32> = (0..vectors.len() as u32).collect();
        let read = |g: u32, _: &mut Vec<u8>| vectors[g as usize].clone();
        let centers: Vec<Vec<f32>> = (0..coarse).map(|c| vectors[c * 5].clone()).collect();
        let mut cells = vec![Vec::new(); coarse];
        for g in &present {
            let nearest = (0..coarse)
                .min_by(|a, b| {
                    bf_vector::squared_distance(&vectors[*g as usize], &centers[*a]).total_cmp(
                        &bf_vector::squared_distance(&vectors[*g as usize], &centers[*b]),
                    )
                })
                .unwrap();
            cells[nearest].push(*g);
        }
        assign_leaves(
            &present,
            &no_warm(&read),
            &centers,
            cells,
            cluster_rows,
            usize::MAX,
            &|| false,
        )
        .unwrap()
    }

    type Digest = Vec<(Vec<u32>, Vec<Vec<u32>>, Vec<usize>)>;

    fn digest(jobs: &[SlabJob]) -> Digest {
        jobs.iter()
            .map(|j| {
                (
                    j.rows.clone(),
                    j.centers
                        .iter()
                        .map(|c| c.iter().map(|x| x.to_bits()).collect())
                        .collect(),
                    j.assignment.clone(),
                )
            })
            .collect()
    }

    #[test]
    fn assign_leaves_is_identical_with_helpers_scalar_scoring() {
        let vectors = rows(1_500, 16);
        compare(|| digest(&assignment(&vectors, 3, 40)));
    }

    #[test]
    fn assign_leaves_is_identical_with_helpers_matrix_scoring() {
        // 1,024 or more leaves of 128 or more dimensions take the BF16 batches where the CPU
        // has native BF16 matrix support (the scalar path otherwise).
        let vectors = rows(6_000, 128);
        compare(|| digest(&assignment(&vectors, 2, 4)));
    }

    #[test]
    fn reassign_nearby_is_identical_with_helpers() {
        let vectors = rows(3_000, 8);
        let leaves: Vec<Vec<f32>> = (0..60).map(|i| vectors[i * 7].clone()).collect();
        let coarse = vec![vec![0f32; 8]];
        let ranges = std::iter::once(0..leaves.len()).collect::<Vec<_>>();
        let neighbors = leaf_neighbors(&leaves, &coarse, &ranges, 5);
        let present: Vec<u32> = (0..vectors.len() as u32).collect();
        let read = |g: u32, _: &mut Vec<u8>| vectors[g as usize].clone();
        compare(|| {
            let mut leaf_of: Vec<u32> = (0..vectors.len())
                .map(|i| (i % leaves.len()) as u32)
                .collect();
            let moved = reassign_nearby(
                &present,
                &no_warm(&read),
                &leaves,
                &neighbors,
                &mut leaf_of,
                &|| false,
            );
            (moved, leaf_of)
        });
    }

    #[test]
    fn cancelling_mid_phase_stops_every_phase_and_returns_the_cores() {
        let vectors = rows(3_000, 16);
        let present: Vec<u32> = (0..vectors.len() as u32).collect();
        let read = |g: u32, _: &mut Vec<u8>| vectors[g as usize].clone();
        let leaves: Vec<Vec<f32>> = (0..60).map(|i| vectors[i * 7].clone()).collect();
        let ranges = std::iter::once(0..60).collect::<Vec<_>>();
        let neighbors = leaf_neighbors(&leaves, &[vec![0f32; 16]], &ranges, 5);
        let spare = std::thread::available_parallelism().map_or(2, |n| n.get());
        for stop_after in [0usize, 1, 7, 100] {
            let calls = std::sync::atomic::AtomicUsize::new(0);
            let stopping = || calls.fetch_add(1, Relaxed) >= stop_after;
            let mut leaf_of: Vec<u32> = (0..vectors.len()).map(|i| (i % 60) as u32).collect();
            // The phase is planned on the pool thread that runs this closure, so that thread
            // takes the lease from a slot of its own: no other test's phase can hold it, and
            // every run plans helpers with the same small batches.
            let (slot, moved) = pool().install(|| {
                let (slot, _isolated) = elastic::tests::isolate(spare + 8);
                let moved = reassign_nearby(
                    &present,
                    &no_warm(&read),
                    &leaves,
                    &neighbors,
                    &mut leaf_of,
                    &stopping,
                );
                (slot, moved)
            });
            assert!(moved.is_none(), "stop after {stop_after} calls");
            // A cancelled phase has dropped its lease by the time it returns.
            assert_eq!(slot.load(std::sync::atomic::Ordering::Acquire), 0);
        }
    }
}

/// The slab pipeline: uploads overlap the next slab's encoding, bounded by the slab memory budget.
#[cfg(test)]
mod pipeline_tests {
    use super::*;
    use bf_storage::{Storage, StorageConfig};
    use bf_types::WriteRequest;
    use serde_json::json;

    /// The upload hooks are process-global: the tests that set them take turns.
    static HOOKS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn vector(id: usize) -> Vec<f32> {
        (0..64)
            .map(|d| ((id * 7919 + d * 104729) as f64).sin() as f32)
            .collect()
    }

    /// An engine over a fresh store, holding 6,000 indexed rows in `ns`.
    async fn setup(ns: &str) -> (Engine, Storage) {
        let store = Storage::open(&StorageConfig {
            url: "memory://".into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let e = Engine::with_config(
            store.clone(),
            crate::EngineConfig {
                indexing: false,
                recall_sample_rate: 0.0,
                ..Default::default()
            },
        );
        for batch in 0..2 {
            let docs: Vec<_> = (batch * 3000..(batch + 1) * 3000)
                .map(|id| json!({"id": id, "vector": vector(id)}))
                .collect();
            let body = json!({"distance_metric": "euclidean_squared",
                "schema": {"vector": {"type": "[64]f16", "ann": true}}, "upsert_rows": docs});
            e.write(ns, serde_json::from_value::<WriteRequest>(body).unwrap())
                .await
                .unwrap();
            e.index_namespace(ns, true).await.unwrap();
        }
        (e, store)
    }

    async fn recluster(
        e: &Engine,
        ns: &str,
        max_slab_rows: usize,
    ) -> Result<ReclusterReport, ApiError> {
        let scratch = tempfile::tempdir().unwrap();
        e.recluster(
            ns,
            &ReclusterOptions {
                attribute: "vector".into(),
                cells: 4,
                cluster_rows: 60,
                max_slab_rows,
                scratch: scratch.path().to_owned(),
            },
        )
        .await
    }

    async fn keys(store: &Storage) -> Vec<String> {
        let mut keys: Vec<String> = store
            .list("")
            .await
            .unwrap()
            .into_iter()
            .map(|o| o.key)
            .collect();
        keys.sort();
        keys
    }

    /// The slab objects' contents in key order.
    async fn digest(store: &Storage) -> String {
        let mut digest = std::collections::hash_map::DefaultHasher::new();
        for key in keys(store).await.iter().filter(|k| k.contains("/slabs/")) {
            std::hash::Hash::hash(&store.get(key).await.unwrap().to_vec(), &mut digest);
        }
        format!("{:x}", std::hash::Hasher::finish(&digest))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_upload_publishes_nothing_and_a_retry_succeeds() {
        let _hooks = HOOKS.lock().await;
        let ns = "pipeline_fail";
        let (e, store) = setup(ns).await;
        let manifests = |keys: &[String]| keys.iter().filter(|k| k.contains("/manifest/")).count();
        let before = manifests(&keys(&store).await);
        // The third slab's upload fails while earlier ones are uploading or done.
        *FAIL_UPLOAD.lock().unwrap() = Some((ns.to_string(), 2));
        let failed = recluster(&e, ns, 3000).await;
        *FAIL_UPLOAD.lock().unwrap() = None;
        assert!(failed.is_err(), "the build must fail with its upload");
        let after = keys(&store).await;
        assert_eq!(manifests(&after), before, "no manifest may be published");
        // No upload outlives the failed build: the objects it left do not change.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!(keys(&store).await, after);
        // The next build starts over and installs.
        let report = recluster(&e, ns, 3000).await.expect("the retry installs");
        assert!(report.slabs >= 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_cancelled_build_leaves_no_upload_running() {
        // Dropping the build (as a shutdown does) at several points, some of them while slabs
        // are encoding or uploading: whatever it had put stays put, and nothing more arrives.
        for wait in [20u64, 60, 150, 400] {
            let ns = format!("pipeline_cancel_{wait}");
            let (e, store) = setup(&ns).await;
            let timeout = std::time::Duration::from_millis(wait);
            let _ = tokio::time::timeout(timeout, recluster(&e, &ns, 3000)).await;
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            let settled = keys(&store).await;
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            assert_eq!(keys(&store).await, settled, "after {wait} ms");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_panicking_upload_fails_the_build_and_publishes_nothing() {
        let _hooks = HOOKS.lock().await;
        let ns = "pipeline_panic";
        let (e, store) = setup(ns).await;
        let manifests = |keys: &[String]| keys.iter().filter(|k| k.contains("/manifest/")).count();
        let before = manifests(&keys(&store).await);
        *PANIC_UPLOAD.lock().unwrap() = Some((ns.to_string(), 1));
        let failed = recluster(&e, ns, 3000).await;
        *PANIC_UPLOAD.lock().unwrap() = None;
        assert!(failed.is_err(), "the build must fail with its upload");
        let after = keys(&store).await;
        assert_eq!(manifests(&after), before);
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!(keys(&store).await, after, "no upload outlives the build");
        recluster(&e, ns, 3000).await.expect("the retry installs");
    }

    /// Hold the uploads of `ns` at their gate, run the build, and return once `want` uploads
    /// have arrived (or the wait times out): the gate, and the build's task.
    async fn held_build(
        e: Engine,
        ns: &str,
        want: usize,
    ) -> (UploadGate, tokio::task::JoinHandle<()>, usize) {
        let gate: UploadGate = (
            ns.to_string(),
            Arc::new(tokio::sync::Semaphore::new(0)),
            Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            Arc::new(tokio::sync::Notify::new()),
        );
        *HOLD_UPLOADS.lock().unwrap() = Some(gate.clone());
        let name = ns.to_string();
        let wake = gate.3.clone();
        let ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ended_flag = ended.clone();
        let build = tokio::spawn(async move {
            let _ = recluster(&e, &name, 3000).await;
            // A build that ends early wakes the waiter to see it will not get more uploads. The
            // flag is set first: `JoinHandle::is_finished` only turns true after the task body
            // returns, so a waiter woken here could still see it false and wait out the timeout.
            ended_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            wake.notify_one();
        });
        // Wake on each upload that arrives, however slowly a loaded machine encodes the slabs.
        // The timeout only keeps a broken build from hanging the suite.
        let waited = tokio::time::timeout(std::time::Duration::from_secs(120), async {
            while gate.2.load(std::sync::atomic::Ordering::SeqCst) < want
                && !ended.load(std::sync::atomic::Ordering::SeqCst)
            {
                gate.3.notified().await;
            }
        })
        .await;
        assert!(waited.is_ok(), "the build never reached {want} upload(s)");
        let arrived = gate.2.load(std::sync::atomic::Ordering::SeqCst);
        *HOLD_UPLOADS.lock().unwrap() = None;
        (gate, build, arrived)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_next_slab_encodes_while_the_previous_upload_is_held() {
        let _hooks = HOOKS.lock().await;
        // Slabs fill `max_slab_rows`, where one upload and the next encoding together exceed
        // the memory budget: the next slab still encodes and reaches its upload.
        let ns = "pipeline_overlap";
        let (e, _store) = setup(ns).await;
        let (gate, build, arrived) = held_build(e, ns, 2).await;
        assert!(arrived >= 2, "only {arrived} slab(s) reached an upload");
        gate.1.add_permits(1 << 20);
        build.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelling_cuts_off_the_uploads_in_flight() {
        let _hooks = HOOKS.lock().await;
        let ns = "pipeline_cut";
        let (e, store) = setup(ns).await;
        let (gate, build, arrived) = held_build(e, ns, 1).await;
        assert!(arrived >= 1, "no upload was in flight");
        let before = keys(&store).await;
        // Dropping the build (a shutdown) drops its upload tasks, each holding the gate.
        build.abort();
        let _ = build.await;
        for _ in 0..200 {
            if Arc::strong_count(&gate.2) == 1 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(
            Arc::strong_count(&gate.2),
            1,
            "an upload task is still alive"
        );
        gate.1.add_permits(1 << 20);
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!(keys(&store).await, before, "a cut-off upload still wrote");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_upload_failure_stops_the_build_before_every_slab_is_encoded() {
        let _hooks = HOOKS.lock().await;
        // The first upload fails at once while the held build would otherwise encode them all:
        // the loop must notice and stop, so fewer uploads arrive than the build has slabs.
        let ns = "pipeline_early";
        let (e, _store) = setup(ns).await;
        let probe = recluster(&e, "pipeline_early", 600).await.unwrap();
        assert!(probe.slabs >= 4, "{} slabs", probe.slabs);
        let arrived = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        *HOLD_UPLOADS.lock().unwrap() = Some((
            ns.to_string(),
            Arc::new(tokio::sync::Semaphore::new(1 << 20)),
            arrived.clone(),
            Arc::new(tokio::sync::Notify::new()),
        ));
        *FAIL_UPLOAD.lock().unwrap() = Some((ns.to_string(), 0));
        let failed = recluster(&e, ns, 600).await;
        *FAIL_UPLOAD.lock().unwrap() = None;
        *HOLD_UPLOADS.lock().unwrap() = None;
        assert!(failed.is_err());
        let arrived = arrived.load(std::sync::atomic::Ordering::SeqCst);
        assert!(arrived < probe.slabs, "{arrived} of {} slabs", probe.slabs);
    }

    #[test]
    fn one_upload_never_holds_back_the_next_encoding_at_any_width() {
        // 700,000-row slabs at 1,024 dimensions in f16, and at 4,096 and 8,192 in f32 (the
        // reference row's build charge saturated to zero past about 3,000 f32 dimensions).
        for (dims, bytes) in [(1_024u64, 2u64), (4_096, 4), (8_192, 4)] {
            let width = dims * bytes;
            let blob_row = width + dims.next_power_of_two() / 8 + CODE_ROW_OVERHEAD as u64;
            let max = 700_000u32;
            let budget = SlabBudget::new(u64::from(max), blob_row);
            let build = budget.build(max);
            assert!(build > 0, "{dims} dims: encoding memory goes uncounted");
            assert!(
                build >= u64::from(max) * width,
                "{dims} dims: rows not counted"
            );
            let upload = budget.upload(max);
            assert!(!budget.must_wait(upload, 1, build), "{dims} dims");
            // A second upload in flight, on top of the first, does hold it back.
            assert!(budget.must_wait(2 * upload, 2, build), "{dims} dims");
            // And with no uploads at all there is nothing to wait for.
            assert!(!budget.must_wait(0, 0, build));
        }
        // At the reference width the numbers are the ones the budget always used.
        let budget = SlabBudget::new(1, 2_224);
        assert_eq!(budget.build(1), 9_776);
        assert_eq!(budget.upload(1), 4_448);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn overlapping_uploads_keep_slab_objects_and_order_stable() {
        // Slabs upload while later ones encode, and finish in any order. The objects are the
        // same in every run, and the directory lists the slabs by id.
        let (first, first_store) = setup("pipeline_order").await;
        let (second, second_store) = setup("pipeline_order").await;
        let a = recluster(&first, "pipeline_order", 3000).await.unwrap();
        let b = recluster(&second, "pipeline_order", 3000).await.unwrap();
        assert!(a.slabs > 1);
        assert_eq!((a.slabs, a.clusters), (b.slabs, b.clusters));
        assert_eq!(digest(&first_store).await, digest(&second_store).await);
    }
}
