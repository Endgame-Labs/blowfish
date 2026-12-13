# blowfish build progress 🐡

Newest first. Each entry says what works now and how it was checked.

## 2026-12-13

- **v0.1.189: text index files cache in 1 MiB blocks (CT2).** A cold BM25 query's latency is set by round trips, and lexicographic neighbors share blocks, so bigger blocks put the next queries' terms in a GET already paid for. In-region on 1M MS MARCO: cold p50 goes from 29.6 to 10.6 ms, late-cold p90 from 39 to 12.3 ms, GETs over 100 cold queries from 650 to 266, and late p50 under a 64 MiB memory cap from 34.4 to 10.2 ms. Warm is level, and the memory tier grows 8 percent. CT1 (exact ranges, killed), TB9 (rarest-first tail pruning, killed), and TH4 (overlap with the WAL PUT, killed at measure-first) are written up. No format change from v0.1.188.

- **v0.1.188: the unindexed tail's BM25 sync is up to 2 times cheaper (TH3, TH3b).** The prepared tail's slots are chunks of 4,096 rows behind a shared pointer, so a new snapshot shares every chunk a write left alone. Extending it costs 0.4 to 0.7 ms instead of 5.5 to 7.4 ms. A write's term counts are keyed by hash, with no string sorting. Syncing a 1,000-row batch on a 300,000-row tail goes from 18 to 23 ms to 10.5 to 14.8 ms. Live p90 under writes is 1.18 times better at 4 clients, and level within noise at 1 and 16. No format change from v0.1.187.

- **v0.1.187: an id-ordered pattern query with a limit races the first block against the trigram plan (TR4).** Once the trigram index is open, the segment's first 256 live rows in the order asked are read and verified at the same time as the plan's reads. If they already hold the page, they are the segment's first matches, and the plan's reads are dropped. On S3 at 200,000 rows, a common 8-character case-insensitive glob goes from 884 to 562 ms (2.4 times fewer bytes), and common shapes are at least 1.3 times faster in 13 of 17 cells. Rare and absent patterns are level, with 2 to 4 percent more bytes. No format change from v0.1.186.

- **v0.1.186: case-insensitive patterns use the trigram index (TR3).** Every `IGlob`, and any `(?i)` regex longer than about 12 letters, used to fall back to verifying every live row, because enumerating case variants hit a 4,096-case cap. A case-insensitive concatenation is now read as positions, and each 3-position window is looked up in the folded trigram map (the union of its folded spellings, at most 64), using the same `to_lowercase` the index was built with. On S3 at 200,000 rows, case-insensitive globs of 8 to 33 characters and `(?i)` alternations read 13.6 to 22 times fewer bytes cold, and the first query is 2.2 to 3.4 times faster. Answers are unchanged (randomized oracle tests over Kelvin, long s, the sigmas, ß, and İ). No format change from v0.1.185.

## 2026-12-12

- **v0.1.185: a cold pattern query reads only the trigram key blocks it needs, and skips impossible branches (TR2).** New trigram indexes are written as `BFTG0004`: each map's key table is split into blocks behind a small fence in the first read, and every block, the fence, and each bitmap carry their own CRC-32. A cold query reads the fence, then only the key blocks and bitmaps its trigrams need. On S3 at 200,000 rows that is 4.5 times fewer bytes for an absent pattern, 2 times for a rare one, and 1.9 times for a common one, with the first query level or faster. The planner also drops branches with a missing trigram before fetching any bitmap (29 percent fewer requests for alternations and rare globs). Older indexes read as before.

- **v0.1.184: tail BM25 scores integers, not strings (TH1, TH1b), and id-ordered queries skip segments that cannot win (IE2, IE2b).** The unindexed tail's cached analyses hold 48-bit term hashes with an exact collision guard, so the scoring loop compares integers. Live BM25 under writes is 1.8 to 2.3 times faster at p50 and 3 to 4.7 times at p90, 16 concurrent readers do 3.7 times fewer instructions, analyses are 28 percent smaller, and peak RSS drops from 1.44 to 1.24 GB. Scores are bit-identical. A burst of queries after a drain now rebuilds the tail counts once (3 to 4.7 times fewer instructions in the burst). A query ordered by `id` alone opens segments by their ID range and skips those that cannot beat the rows it holds: on S3, cold queries over time-ordered IDs are 2 to 4.7 times faster with 2 to 3 times fewer bytes.

- **v0.1.183: a cold pattern query reads only the trigram postings it needs, each checksummed (TR1, TR1b).** The first glob, regex, or fuzzy query on a segment used to fetch its whole trigram index. It now reads the directory, the keys, and only the bitmaps the pattern needs. On S3 at 200,000 rows that is 10 to 24 times fewer bytes for rare and absent patterns (3 times for common ones) and a first cold query 2 to 5 times faster; small segments are level. New indexes are written as `BFTG0003`, where each map's header and each bitmap carry their own CRC-32, so every byte a ranged read uses is verified (0.94 percent larger files). Older indexes keep the whole-file read, which checks the block CRC, until compaction rewrites them.

- **v0.1.182: id-ordered queries stop early (IE1, IE1b), and the shared BM25 tail repairs itself under cache pressure (TW5, TW5b).** A query ordered by `id` alone (either direction) now reads only each segment's first `limit + offset` rows after masking superseded and deleted ones, where before it read every kept row: on 200,000 rows, an unfiltered `id asc, limit 10` is 22 times faster cold. An id-ordered glob or regex verifies trigram candidates in at most three waves (one block, a wave sized from its hit rate, then the rest in one parallel round), sharing PD1's dictionary rental: a glob matching 1 row in 10 is 7 times faster cold and 18 times warm, a regex 10 and 26 times, with rare and absent patterns no slower. Under analysis cache pressure, the shared BM25 tail repairs dead and stale rows itself, one repair at a time and with a bounded backoff, instead of reanalyzing them every query: with the cache at half the tail, a 300,000-row tail query is about 1.9 times faster, and level without pressure.

- **v0.1.181: glob and regex filters match once per distinct value on low-cardinality strings (PD1, PD1b), and trigram indexes build about 4 times faster.** A glob, case-insensitive glob, negated glob, or regex on a filterable string attribute is answered per segment from its value dictionary when that is cheaper: the matcher runs once per distinct value and the passing values' rows are the answer. On 200,000 rows, case-insensitive glob uses 45 times fewer instructions at 10 distinct values and 25 times at 1,000, regex 15 and 7.4 times; at 100,000 distinct values the dictionary is bought only after a few queries, then wins too. The choice is self-correcting: a dictionary the cache cannot hold is never bought, an evicted one restarts the rental, and a narrow `And` (such as `id Eq` with a glob) verifies its few rows. Trigram index builds use integer keys for ASCII windows: a 40,000-passage build is 3.8 to 5.1 times faster, with byte-identical output. Also written up: IL1 (interleaved warm graph walks, no gain), SQ4 (block scales for graph codes, no recall change), and KA1 (exact pruning in recluster assignment, prunes nothing at 1,024 dimensions).

- **v0.1.180: BM25 over an unindexed tail about 2 times faster again (TW4), and safer stitched Euclidean graphs (WG1c, WG1d).** The prepared tail (each row's analysis in row order) is now shared per snapshot and extended by diff, instead of being collected per query: a 300,000-row tail query goes from 122 to 65 ms with one reader and 2.2 times faster with four, and live p50 under appends from 202 to 133 ms, at identical scores (rows are weak references, so the analysis cache still owns the memory). Since v0.1.177 that is about 549 to 133 ms live p50. A stitched Euclidean walk now keeps a far tier in its own frame instead of un-stitching every tier, a refused stitch is remembered, logged once, and counted (`blowfish_warm_graph_stitch_refused_total`) instead of retried every 20 seconds, and a stitch or one-bit build cancelled for a moment can no longer be installed with skipped rows. Also written up: ZC1 (zstd context reuse, under 1 percent, not shipped) and TS1 (a conjunction seed for the BM25 threshold, not shipped).

- **v0.1.179: the warm graph serves Euclidean and f32 namespaces (WG1, WG1b), BM25 over an unindexed tail is about 3 times faster (TW3), and the trigram index shrinks on ordered data (RO1).** The in-memory graph used to serve only cosine f16 tiers; it now serves Euclidean and f32 (and i8) too, at 1.67 times IVF's throughput on SIFT1M (1.6 times at matched recall) and 4.1 times on 1,024-dimension NQ, with cosine f16 unchanged. Stitched Euclidean tiers are re-coded in the hub's coordinate frame (recall on new rows 0.19 to 0.951 in a test with far-apart tiers). Tail BM25 scoring reads a flat vector in row order instead of rebuilding a 300,000-entry map per query and fans out over the query pool: one reader 330 to 113 ms, four readers 3.2 times, live p50 1.5 times, peak memory 7 percent lower, scores identical. The analysis charge per tail row is corrected to what the allocator really holds. Trigram bitmaps use Roaring run containers where smaller: 70 to 99.6 percent smaller over id-ordered rows, level elsewhere, readable by earlier releases.

## 2026-12-11

- **v0.1.178: glob and regex filters compile their matcher once (PV1), and BM25 under writes is about 2 times faster (TW2, TW2b).** A glob or regex filter used to compile its pattern for every row it verified: warm case-insensitive glob went from 10.8 s to 0.11 s, glob from 310 to 2.6 ms, and regex uses 12 times fewer instructions. The unindexed tail's BM25 statistics are now kept per namespace and updated by diff instead of recounted per query: on a 300,000-row tail a query is 1.7 times faster, and with live appends and four clients p50 is 2.0 times faster (549 to 275 ms) at identical scores. The statistics are counted with no lock held, so concurrent queries never wait on each other (a deadlock in the first version was caught in review and is covered by a test). Also written up: IM1 and IM1b (a shared text scratch pool, not shipped).

- **v0.1.177: the trigram index is 41 percent smaller again (TB2).** The case-sensitive and folded maps share the folded postings: a lowercase ASCII trigram's exact rows are stored as the folded rows less the rows that have it only in another casing. Candidates are identical, segments with pattern indexes are 26 to 28 percent smaller, peak RSS 13 to 16 percent lower, and query CPU work is unchanged. v0.1.176 and older cannot read the new files (they refuse them with an error), so do not downgrade. Also written up: LA2 (spill read-ahead, killed) and TW1 (shared tail lookup map, stopped at its ceiling).

- **v0.1.176: the trigram index is stored in binary, 67 to 68 percent smaller, and the first fuzzy, regex, or glob query on a segment is about 3 times faster (TB1).** The trigram file was 86 percent of a segment with pattern indexes; it was the JSON of two maps with every Roaring bitmap as decimal numbers, and is now a sorted key table with offsets and portable Roaring bitmaps. First pattern query 229 to 72 ms at 40,000 rows and 754 to 259 ms at 150,000, harness peak RSS 43 to 45 percent lower, identical answers. Old segments stay readable; v0.1.175 and older cannot read the new files (they refuse them with an error, never misread), so do not downgrade after upgrading. Kills written up this release: RP1 (recluster memory profile), LA1 (assignment passes), and FM3 (shrinking caches under memory pressure slowed queries 2.5 to 5 times).

- **v0.1.175: filtered warm-graph vector queries 1.05 to 1.14 times faster at identical recall (QF1, QF1b).** A filtered scan's and walk's exact rerank keeps twice `k` rows (was three times), and the scan picks its rescore rows in one pass. On 1,000,000 multilingual 1,024-d rows at 16 clients, on one graph: 1.14, 1.10, 1.09, and 1.05 times on four filters, recall@10 identical, unfiltered unchanged, and filtered recall on NQ and at `k` 100 identical. A corrected filtered-benchmark driver (the old one counted a fixed 2 to 3 s of request encoding per pass) shows v0.1.173 already ran 1.12 to 1.43 times Qdrant 1.20's rate at recall@10 of 0.95 or more on all four filters, and 1.72 to 2.91 times at 0.99.

- **Filtered vector queries 1.05 to 1.14 times faster on the warm graph, same recall (QF1, QF1b).** On NB1 (1,000,000 rows, 1,024 dimensions, one `m7gd.2xlarge`, one server and one graph, 16 clients, three alternating 24,000-request passes per arm): `bucket < 50` 4,630 to 5,297 q/s (1.14 times), `bucket < 10` 6,929 to 7,659 (1.11), `lang = de` 2,222 to 2,429 (1.09), `len_bucket < 50` 2,146 to 2,252 (1.05), recall@10 identical, unfiltered 1.01 times. A filtered scan or walk reranks twice `k` (was three times, at least 30), and the scan picks its rescore rows in one pass. Recall@100 and warm-NQ filtered recall@10 are identical to main's. QF1 first shipped a calibrated-beam filtered walk, a shortlist of 15, and a smaller scan screen; QF1b dropped all three (the walk rule is a recall risk on graphs that calibrate low, NQ calibrates at ef 48 to 60; 15 failed two brute-force recall tests; the screen cost 0.0020 recall on `lang = de`). Main v0.1.173 already beats Qdrant 1.20 at recall of 0.95 or higher: 1.12 to 1.43 times at its first `ef` at 0.95, 1.72 to 2.91 times at 0.99 ([docs/benchmarks.md](docs/benchmarks.md), Round QF1). `bench/filtered/measure.py` starts its clock before slow clients finish encoding, a fixed delay of 2.3 to 3.1 s per 24,000-request pass; `bench/filtered/qf1_drive.py` is the corrected driver.

- **v0.1.174: no OOM at a 10 GiB cgroup while appending and querying (FM2, FM2b, TM1).** Writers now wait for memory headroom: the unindexed-tail limit is lowered as the process nears 80 percent of its memory limit, summed over every namespace, so an append burst is paced and then refused with `Retry-After` instead of OOM-killed. On a warm 1M NQ namespace taking 600,000 more rows with four hybrid clients in a 10 GiB cgroup, main was killed in two of three runs; this release ran every run (peak RSS 8.5 to 8.9 GiB) at 80 to 94.5 percent of the 20 GiB append rate, and at 20 GiB the limit does not engage. A host without its own memory limit reads the allocator's live bytes, so other processes on it cannot throttle writes. A recluster spill in a memory-backed temporary directory (a tmpfs `/tmp`) now counts against the recluster's memory budget.

- **v0.1.173: text indexing 1.33 times faster with a third less CPU (PB4).** On the NQ text-only load, time to indexed fell from 33.1 to 24.9 s, CPU from 181 to 120 core-seconds, and peak RSS by 12 percent (three interleaved pairs on an `m7gd.2xlarge`); hybrid indexing is 1.16 times faster. A flush takes its text statistics from its own segment builds instead of tokenizing every document a second time, a text segment's `finish` writes the bundled layout in one pass, builds start while later documents are still being sized, and namespace metadata reuses the tail's byte count while the tail is unchanged. Segments and BM25 results are identical. Text indexing on this load is now 4.3 times faster than at v0.1.169.

- **v0.1.172: peak memory 17.5 percent lower while appending and querying (FM1).** An unindexed tail row's cached BM25 analysis is one sorted term string with an offset-and-count table instead of a tree of owned strings (about 8 bytes per term plus the term, from about 130). On a warm 1M NQ namespace appending 600,000 rows under 4 hybrid clients, peak RSS fell from 15.6 to 12.8 GiB (three interleaved pairs on an `m7gd.2xlarge`), appends ran 8 percent faster, query p99 halved, and BM25 results are identical.

## 2026-12-10

- **v0.1.171: Google Cloud Storage, an experimental Postgres catalog, small writes 7 to 11 times faster during upload bursts, text indexing 1.22 times faster, and a fix for a weight-sweep hang.** `gs://` buckets work natively (PR #5), and an opt-in Postgres metadata catalog serves multi-writer deployments (PR #6). A bounded read-ahead pool keeps queued uploads at the sender, so a 1 KiB write during 64 concurrent 50 MB uploads waits about 0.3 s instead of 3 s (BB1 through BB1g), with HTTP/2 windows that unread streams cannot stall and a 30 s HTTP/1.1 header and idle timeout. NQ text-only indexing went 41.2 to 33.6 s (parallel `finish`, `fast_forward` from survivors outside the write lock, a sliding build window; PB3). The first fuzzy, regex, or glob query on a large segment decodes only the trigrams it needs (2.4 times faster at 150K rows, cached entry 195 MB to under 12 MB; TG2). A multi-query weight sweep over one BM25 clause no longer hangs.

- **Experimental Postgres metadata catalog (`storage.catalog_url`), with DuckLake-style commits (MW1).** Off by default. Metadata keys (WAL commit records, manifests, leases, settings, branch records, and `_system/`) live in one Postgres table and data stays in the bucket, behind an `ObjectStore` that routes by key. WAL slots are allocated under a per-namespace lock, so commits queue instead of racing, and unconditional upserts that keep the schema commit at the next free slot after the writer's position (a per-entry schema fingerprint refuses the rebase across a schema change). The bucket and catalog are paired by an ID, a reclaimed rebasable payload is fenced so its write can never commit, and the catalog schema is versioned. Checked with catalog tests in bf-storage, bf-wal, and bf-engine against a local Postgres and over verified TLS to Cloud SQL, and with MW1: on GCS and Cloud SQL in us-central1, 8 writers commit 367 small writes/s (32 bucket-only) with p99 371 ms (9.4 s) and no lost slot races (493).

- **Google Cloud Storage (`gs://bucket/prefix`).** Storage URLs may name a GCS bucket, through `object_store`'s native GCS backend. Create-only writes map to `ifGenerationMatch=0`, so the startup probe finds conditional writes and several writers are safe. Credentials follow the `GOOGLE_*` variables, then application default credentials, then the metadata server; `storage.endpoint` selects an emulator. Checked with unit tests for `gs://` config validation and cache identity, `gcs_contract` (ignored by default) against a real us-central1 bucket (`multi_writer` mode and 12 MiB multipart upload), and against `object_store`'s fake-gcs-server fork (`single_writer` fallback).

- **v0.1.170: text indexing 2.5 times faster, and pattern filters stay fast on large segments (TA1, PB2, TG1, HD1c).** On the NQ text-only load, time to indexed fell from 107.8 to 42.3 s: the indexer's text statistics tokenize each document once and merge counts per batch (TA1), and segments build postings in parallel by term with byte-identical output (PB2). Fuzzy, regex, and glob filters no longer decode the trigram index on every query past about 40,000 rows (warm queries at 40K rows went from about 1.5 s to under 1 ms; TG1). A multi-query leg with its own `limit.per` sees its group attributes on every merged candidate (HD1c). Checked by oracle tests (identical stats, segments, and answers) and EC2 load pairs.

- **v0.1.169: turbopuffer native-embedding parity, fused hybrid hydration (HD1), and bounded boosted sweeps.** Server-side embeddings now match turbopuffer's SDK and API contract (`$embed_<attribute>` default column, patch rejection on embedded sources, query-time model overrides, `Embed` inside `compute_attributes`, clear 400 when `[models]` is missing, and CI coverage via `scripts/compat_models.sh`); fused `multi_query` RRF requests hydrate only winners (1.53x hydrated q/s) and fix missing ranking columns across legs; boosted weight sweeps bound in-flight shared segments on all core counts; and foreground `repack` rebuilds fall back to `MIN_SLAB_ROWS` instead of returning 409. Checked with `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, full workspace `cargo test`, `scripts/compat_models.sh`, and green GitHub Actions CI.

- **Match turbopuffer's native-embedding SDK/API contract.** Generated vector columns now use turbopuffer's `$embed_<attribute>` name (allowing that exact generated name in schemas and rows while still rejecting arbitrary `$`-prefixed names); `patch_rows`, `patch_columns`, and `patch_by_filter` now reject embedded source attributes with HTTP 400; query-time `["Embed", text, {"model": ...}]` allows compatible-dimension model overrides; `compute_attributes` resolves `Embed` expressions inside `VectorDist`, `ANN`, and `kNN`; writes to an existing embedded namespace without `[models]` return a clear 400; and `scripts/compat_models.sh` now runs in CI against the official turbopuffer Python SDK. Checked with `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, `bf-engine` models/write/explain tests, and `scripts/compat_models.sh`.

- **Bound in-flight shared segments in boosted weight sweeps, and keep foreground `repack` rebuilds from deferring on background memory.** `boosted::TextShare` now caps how many segments of a shared sweep may hold scored window blocks at once (at `search_concurrency`, acquired before worker permits), keeping `tests/rank_boosted_memory.rs` around 80 KB even under 3-thread scheduling (previously spiking past 200 to 372 KB when fast weights ran ahead of slow ones). Foreground `Engine::repack` rebuilds (`drive = true`) now fall back to `MIN_SLAB_ROWS` instead of returning 409 when `slab_rows` defers on concurrent indexing. Checked with `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, a new tight-budget `slab_repack` regression test, and `cargo test`.

- **v0.1.168: the warm graph is usable 55 percent sooner under load (TU1, TU1b).** Under a 16-client burst on the 2.68M-row NQ store, the median time to a usable graph fell from 851 to 384 s, and the first 20 minutes served 4.21 M queries instead of 2.33 M at the same recall (0.9829). The calibration's IVF reference answers are computed while the first pass builds, the build no longer rests on contended cores (that rest constant is gone, derived to zero), and verification replays stay paced without queueing for several query permits. Checked by EC2 loaded pairs and the full workspace tests.

- **v0.1.167: faster fuzzy filters (FZ1).** `Fuzzy` filters verify candidates with bit-parallel matching (Myers, blocked past 64 characters) behind a pigeonhole prefilter for ASCII text, so fuzzy-filtered queries run 1.5 to 2.9 times faster end to end with identical results. Same Unicode case folding, distance, and work limit; no setting.

## 2026-12-09

- **v0.1.166: cheaper warm graph builds (GC1).** A warm graph build costs 26.5 percent fewer CPU seconds (1,176 to 864 on the 2.68M-row NQ store under a 16-client burst, m7gd.2xlarge) and finishes about a quarter sooner, with recall@10, served q/s, p90, and peak RSS at parity. The beam search prefetches the one-bit rows and adjacency it visits next, scores four rows per exact dot, filters visited nodes without branches, and the codes ask for huge pages on Linux. Checked by a bit-for-bit test of the four-row dot, the full workspace tests, and aarch64 tests on the instance.
- **v0.1.165: no tier builds from a graph's calibration (TC1).** A graph's calibration replay and the recall sampler run reference queries that no longer count as sightings for a compiled tier, so a graph becoming usable on the NQ store builds the 1.64 GiB tier 1 or 2 times instead of about 2,100. RSS, p90, and instructions per query unchanged (three interleaved pairs on an m7gd.2xlarge). The 11 percent slowdown during a graph build is the builder's own work, not this churn. Checked by a unit test and the full workspace tests.
- **v0.1.164: no compiled tier while a graph serves (QM2).** When a usable graph serves a vector tier, the tier's compiled view (codes and validated exact vectors, 1.64 GiB charged on the 2.68M-row NQ store) is released and none is admitted; a query the graph declines takes the plain IVF path, and two fresh sightings rebuild the tier if the graph stops serving. Steady RSS fell from 8.68 to 6.98 GiB cold and from 7.63 to 6.30 GiB warm, with q/s, p90, and recall at parity (two interleaved pairs per start on an m7gd.2xlarge). Checked by unit tests for the release and re-admission and the full workspace tests.
- **v0.1.163: no BM25 panic on high term frequencies (BF1).** A term's dense frequency array sorts its overflow rows (term frequency 255 or more), so a lookup no longer misses when the posting memo was partly warm. JR4 hit it 49 times under concurrent queries on the 5.4M-row FEVER corpus. Checked by a new test that failed before the fix and the full workspace tests.
- **v0.1.162: leaner cold reranks, honest cache charge, and a better Jev blend (QM1, JR3).** A rerank's full-precision rows are cached in row-sized blocks, so a cold NQ hybrid start peaks at 13.46 GiB instead of 15.16 GiB at parity. The cache charges disk blocks their filesystem blocks and index RAM, and memory blocks their key and node overhead. The `jev` provider blends Jev's probability 50/50 with first-stage position (dev mean nDCG@10 0.642 to 0.680) and counts its question suffix. A `multi_query` model rerank hands the provider RRF-ordered candidates. Checked by the full workspace tests and three interleaved EC2 pairs.

## 2026-12-08

- **v0.1.161: rerank tokens in `performance` (JR2).** A model `rerank_by` reports `reranking_tokens` and `reranking_ms`, the names turbopuffer uses (`rerank_ms` is renamed). The jev provider derives its request framing from the measured API and never builds a request past `max_input_tokens`. The `bench/jr` scoreboard now covers eight BEIR test sets against turbopuffer's best reranker per benchmark; the yes/no Jev config wins none yet (losses on FiQA, ArguAna, and Quora), recorded in bench/jr/LOG.md. Checked with the full workspace tests, clippy, and the macOS build.
- **v0.1.160: Jev reranking (JR1).** A `jev` model provider lets `rerank_by` score candidates with TypeSafe's System One model, batching candidates per request with the batch size derived from the model's input limit. The new `bench/jr` harness compares it with turbopuffer's hosted rerankers on identical candidates: on BEIR SciFact test, nDCG@10 0.824 against zerank-2's 0.803 (first stage 0.789); on NFCorpus, 0.441 against 0.437. Checked with the full workspace tests, clippy, and the macOS build.
- **v0.1.159: no warm graph build when recall sampling is off (SF9).** With `recall_sample_rate` 0 the warm graph could never be calibrated to serve, yet it was built and held its memory reservation (5.4 GiB on the NQ store); now it is not built. Checked with the full workspace tests, clippy, and the macOS build.
- **v0.1.158: hydrated hybrid queries 18 to 24% faster, with an honest columns cache charge (RS3, RS4, GV1).** The decoded columns cache keeps the rows hydration returns instead of whole zstd blocks, and is charged at their real size: on the NQ hybrid store hydrated hybrid rose from 278 to 344 q/s cold (291 to 346 warm), p90 14.0 to 10.7 ms, peak RSS 5 to 6% lower. `blowfish_ann_staging_total` now counts staging that capacity declines and exact copies that fail, and the warm graph's calibration replay logs why it stopped. Checked with the full workspace tests, clippy, and the macOS build.
- **v0.1.157: cold peak memory 35% lower, and a warm graph build finishes under steady load (RS2, SF8).** A published ANN stage frees the range cache blocks it now serves from local disk: on the 2.68M-row NQ store the PL3 four-shape cold peak RSS fell from 17.7 to 11.5 GiB, answers identical, q/s and p90 within noise. The warm graph build's workers run at normal priority and rest only while the foreground needs their cores: a 1-client build takes 1.07x main's time with p99 at parity, and under 16 saturating clients construction finishes where it used to starve. Checked with the full workspace tests, clippy, and the macOS build.

- **v0.1.156: `/metrics` shows where the decoded cache's and the graph builds' memory goes (RS1).** New gauges `blowfish_decoded_cache_bytes{pool}` and `blowfish_graph_memory_bytes{kind}`. RS1 used them to attribute the PL3 four-shape run's 19 GiB peak: range cache memory tier 5.6, graph build reservation 5.4, decoded cache 3.5, warm exact 1.2, and query working memory 2.2 GiB; fragmentation is under 1 GiB. Checked with the full workspace tests, clippy, and the macOS build. Notes from BM10 and HY3 (both killed at their first measurement) are in docs/benchmarks.md.

## 2026-12-07

- **v0.1.155: staged BM25 rounds share their work through one queue (BM8), 16-client q/s up 4 to 10 percent.** Each stage of each segment in a staged BM25 round is claimed from a queue, so a thread that finishes early takes the next segment instead of waiting at the stage barrier with its fixed stripe. On an m7gd.2xlarge with NQ, 16-client throughput rose 4 to 10 percent across BM25, boosted BM25, and hybrid, p99 fell 10 to 25 percent, 1-client latency was unchanged, and digests matched. A round whose segments all finished no longer fails when a late thread never started. BM8's profile also showed the BM25 k=50 leg is 1.4 ms of fixed work plus 5.1 ms divided by threads.

- **v0.1.154: warm hybrid runs its legs on separate cores (HY2), 1-client p50 6.8 to 5.7 ms.** A hybrid query forks its ANN leg and divides cores with BM25 whenever cores are spare (at most half the CPUs busy with queries), warm or cold, decided once per request; under saturation the legs run inline. On an m7gd.2xlarge with NQ, warm hybrid eventual 1-client p50 fell from 6.8 to 5.7 ms (1.20x, under Qdrant's 6.1 ms in PL3), 4 clients were 1.04x, 16-client q/s 1.01x, vector-only and BM25-only rows at parity, and digests matched over all 3,452 hybrid queries in both consistency modes. The BM25 k=50 leg is now the long pole.

- **v0.1.153: the warm graph is ready 1.8x sooner, and S3 recluster is about 1.3x faster (GB2, RC3).** The warm graph build borrows idle cores through the same elastic phase as recluster: helpers park while any query, write, or index pass runs, their CPU counts in the build cost, and recluster takes the spare cores back at once. On a c7a.2xlarge with 1M NQ rows, time until the graph is usable fell 1.79x quiet and 1.76x at 4 q/s, with 4 q/s p90 at 1.03x main, 16-client q/s at 0.993x, and recall equal after calibration. Recluster now packs each slab beside the next slab's encoding and overlaps uploads within the slab memory budget (never less overlap than before), aborts stranded multipart uploads, and runs a fused RaBitQ butterfly (5.9 to 3.2 us, bit-identical). A quiet 1M-row S3 build was 1.31x faster (median of three pairs) and 1.13x on a 500 MB/s local disk, with slab objects byte-identical to main.

- **v0.1.152: strong Euclidean queries during bulk ingest are 11 to 12x faster (TQ3).** Euclidean-squared tail scans now use the same certified i8 screen as cosine, with an O(1) norm-gap prefilter and an i8 lower bound; survivors get the exact f32 kernel, so results are bit-identical. On a c7a.2xlarge loading 1M NQ vectors, strong Euclidean p50 fell from 271-292 ms to 24-25 ms with one client, and from 1,082-1,124 ms to 48-50 ms with four (14x the queries). Non-unit norms gained 9.5x, eventual p50 fell from 4.6 to 2.0 ms, cosine and warm queries were at parity, and 3,600 frozen-tail comparisons matched main bit for bit.

- **v0.1.151: recluster borrows idle cores (RC2).** The recluster pool keeps half the cores as guaranteed workers. Spare cores join as helpers that claim whole, latency-bounded batches and park while any query, write, or index pass runs; one core stays clear for foreground work. Without spare cores, batches keep their previous sizes. On a c7a.2xlarge from one checkpoint, the quiet build fell from 37.18 s to 30.41 s (1.22x), p90 at 4 q/s during the build stayed within 1.14x of main, saturated build and q/s were at parity or better, a 1M-row bulk load into another namespace was no slower, and two CPUs were at parity. Slab objects and coarse centers were byte-identical on 6 and 2 cores.

- **v0.1.150: strong queries during bulk ingest are 4 to 5x faster (TQ2).** Strong cosine queries reuse certified i8 screens of WAL tail rows across appends and checkpoints, and concurrent queries share one prepared copy of the tail. On a c7a.2xlarge loading 1M NQ vectors, strong p50 fell from 274-280 ms to 58-65 ms with one client, p90 fell 55-62%, and ingest rose 1.3x. With 4 and 16 strong clients the server answered 3.2x and 1.9x the queries, and large-tail queries took 32 ms instead of 1.2 s and 136 ms instead of 3.6 s. Euclidean and warm queries are at parity, and all 6,904 frozen-tail comparisons matched main bit for bit.

- **v0.1.149: compact write parsing and a bounded write reserve (SF7).** v2 write rows and columns now deserialize straight into compact typed values, so a write's parse peak fell from about 16.5 to about 3.2 times its decoded size, with stored rows, inferred schemas, WAL bytes, and error responses unchanged. Fully received write bodies then wait in FIFO order for a shared parse and commit reserve sized by `max_unindexed_bytes`, and keep their charge through durable commit; a write larger than the reserve takes it whole at the head of the queue. Receiving is uncharged, bounded by the 512 MiB limit, and 60 seconds of upload silence returns 408. Namespace writes never get a 429 from this reserve. Paired on one c7a.2xlarge: 1 MB batches 0.99x and 10 MB batches 1.05x main's throughput; sixteen concurrent 50 MB writes used 44 percent less peak memory (1,493 vs 2,661 MiB) and took 1.6 times as long, all accepted first time. Round RC1 (notes only) found an all-core recluster pool 1.3 times faster when quiet but 14 to 27 percent slower under saturating load.

## 2026-12-06

- **v0.1.148: eventual queries during bulk ingest no longer reset the writer (TQ1).** An eventual query over a tail larger than its scan cap used to replace the writer's resident state with a capped replay under the state lock, which blocked commits and made every later commit replay from storage. Now it reads a capped view: either derived from the resident tail when the later WAL entries only add new rows, or replayed and cached in the decoded cache, charged only for what it owns. Strong reads are unchanged. Round IG1 found queries during a 1M-row NQ load at about 770 ms p50, bound by this replay; with the change, eventual p50 runs 9 to 13 times faster, p90 45 percent lower, and ingest 2.5 to 2.8 times faster. A seeded differential test compares resident-derived views with bounded replay. Round BM7 (notes only) found batched small-term scoring cut instructions but not Graviton q/s.

- **v0.1.147: boosted BM25 bounds windows with exact popularity ceilings (BS2).** Boosted BM25 used to add the global maximum bonus to every window's bound, which kept nearly every window competitive (Round BP1: about 45% of boost k=50 work). Rows are now grouped in memory into popularity strata with exact per-stratum bonus ceilings, kept on the segment reader and keyed by its filters file, so writes that change corpus statistics don't rebuild them; they take at most a quarter of the 8 MiB bound budget. Term skipping now applies to both the plain and the boost gate. Paired 1,500-query NQ runs: boost k=50 1.15x fewer local cycles and 1.09x ARM q/s; plain BM25 level to 3.7% fewer instructions. Every ordered ID and `$dist` bit matched. Round CY3 (notes only) found that RaBitQ intervals are statistical, so certified rerank elision for cold hybrid isn't possible.

- **v0.1.146: late cold hybrid on S3 is 1.18x faster at p50 (CY2).** Round CY1 found the two legs contending for CPU: the ANN scan took 35.5 ms inside hybrid against 14.0 ms alone. Now a cold hybrid query on a remote store starts its ANN leg first on its own owned continuation (aborted at its next await if the request is dropped), and staged BM25 divides the cores among the request's legs. One predicate gates both, so warm queries are unchanged. Dense BM25 window bounds also keep one minimum length per term frequency. Paired on one m7gd.2xlarge against same-region S3, NQ late cold queries: hybrid p50/p90 101.5/139.8 to 85.8/121.4 ms, BM25 k=50 55.1/92.3 to 43.4/75.7 ms, ANN k=50 71.4 to 69.8 ms, ANN k=10 level. Every ordered ID and score matched.

- **v0.1.145: mixed-term BM25 has one small-term scan, and the window-maxima cache has one budget (BM6).** The fallback scan and the recompute-at-scoring branch are gone: every small-term scan saves each posting's exact score, from a per-thread scratch pool. Exact frame maxima, compact window maxima, and term summaries now share the one 8 MiB per-reader budget with least-recently-used eviction, replacing fixed 4 and 4 MiB halves, so terms that arrive after the cache fills still get compact maxima. Paired c7i runs, 1,500 distinct NQ queries: cycles within 0.98 to 1.00x of main, instructions equal or lower, and every digest matched. New tests overfill the cache and fail if eviction breaks.

- **v0.1.144: the BM25 window scoring loop does less work per window (BM5).** It seeks each term's first overlapping posting frame instead of scanning the term's span, skips terms with no posting in the window, and finds dense candidate rows eight at a time. Paired local NQ runs, 1,500 distinct queries, 16 clients: plain BM25 at `k=50` runs 6.9% fewer instructions per query (1.08x cycles), and boost improves 3 to 4%; hybrid is level within noise. Every ordered ID and `$dist` bit matched, and an independent review found the boundaries exact. Round CY1 (notes only) found that late cold hybrid on S3 is slower than its slower leg because the two legs contend for CPU: the ANN scan takes 35.5 ms inside hybrid against 14.0 ms alone, with no client-pool queueing or connection setup.

- **v0.1.143: mixed-term BM25 prefilters windows with compact one-byte saturation maxima (BM4).** Each small term keeps one rounded-up byte per 128-row window, inside the existing 8 MiB per-reader bound budget (largest charge seen 2.88 MiB). Windows whose compact bound cannot reach the floor are skipped, and only the survivors get exact row-aligned bounds, so the number of queued windows stays at main's. Exact small-term scores are reused in dictionary order, so every answer is bit-identical. Paired ARM NQ runs, 1,500 distinct queries, 16 clients: plain BM25 1.23x q/s at k=10 and 1.06x at k=50, boost 1.16x and 1.00x, hybrid 1.13x and 1.12x. An independent review found the bounds safe for every valid k1, b, and length; follow-ups (one fallback path left, the pool split, eviction, and edge-case tests) are queued.

- **v0.1.142: a strong ANN query whose typed path declines late makes one WAL probe instead of two (SP2), and masked BM25 finds occupied windows with one bitmap seek each (BM3 follow-ups).** The typed path hands its post-arrival probe to the general path through a ticket bound to the request's own arrival; the ticket is refused when `seq`, `manifest_seq`, the slot key, or the namespace's creation time changed, or when its probe started before the request arrived. Each refusal reason has its own test, including a write by a second node. Checked by the full debug workspace suite (1,106 passed).

## 2026-12-05

- **v0.1.141: a cancelled cold ANN decode or scan step stops instead of running on detached, and three load-sensitive tests are now deterministic (SF6).** SF5's review found one more place where a cancelled query's work kept running: a cold decode or scan step parked on I/O kept its worker permit after a speculative copy lost or a request was dropped, and could panic if the runtime shut down underneath it. It now uses the same owned run that stops at its next await. The owned-run regression test fails cleanly instead of hanging when the fix is reverted, and `sum_round_overlap` measures each read's real dependency depth. Checked by the full debug workspace suite (1,098 passed) and each changed test 20 times under load.

- **v0.1.140: plain and boosted BM25 do 4 to 12 percent fewer instructions per query with identical answers, and a profile shows where the rest of BM25's time goes (BM2).** BM2 profiled plain BM25 on the local NQ text store: 43 percent of cycles (22 percent of instructions) is the up-front bound pass over small-term postings, which scores about 128 thousand postings to bound 40 thousand windows of which 724 are scored, and is bound by memory latency; per-segment setup is 13 percent. The changes: stored text configurations compare before parsing, segment readers keep only the key and sizes, sorted score lists replace a hash map, window bounds take one f64 pass, and masked searches scan only windows that hold an allowed row. Plain BM25 takes 1.14 times fewer instructions at k 10 and 1.09 at k 50, boost 1.12 and 1.05, with identical digests on 1,500 queries; cycles and q/s did not move beyond noise. Checked by an independent review and the full debug workspace suite (1,098 passed).

- **v0.1.139: hybrid search is about 2.1 times faster on NQ, the warm graph serves 1.37 times sooner with a calibration that no longer depends on luck, and boosted BM25 takes up to 1.24 times fewer instructions (HY1, GH1, VX1, VX2, BP1).** HY1 found that a plain vector pass filled the compiled tier's shared exact-row cache, so a 50-candidate hybrid shortlist hit the bulk admission limit and one missing exact row forced the vector leg into the fallback scan; hybrid shortlists now get their own exact-row cache, reserved on demand inside the decoded view budget. GH1 found that the graph's build-cost estimate was 3.3 times too high and its rate EWMA wasn't bias-corrected; the estimate now comes from measured builds per namespace and attribute, scaled by vector width. GH1b found that the calibrated beam was decided by the draw of a 512-query window; the bank is now a deterministic bottom-k sample by hash, and VX1 fixed a bank smaller than its size never promoting. On one m7gd.2xlarge (VX2): hydrated hybrid 2.07 times faster strong and 2.10 eventual with all 3,452 answers matched; NQ graph first served at 585 s instead of 803; NB1 usable at 350 s instead of 370; at matched beam, vector serving is 1.008 to 1.054 times faster, and the stock calibration now picks beam 75, the only one that meets IVF's recall. BP1 profiled boosted BM25 and replaced per-value bitmap intersections with a per-segment entry table (1.24 times fewer instructions at k 10, 1.15 at k 50, identical answers). Checked by independent reviews and the full debug workspace suite (1,096 passed).

- **v0.1.138: strong vector queries pay one S3 HEAD instead of two, so strong p50 falls from 20.4 to 12.1 ms and throughput rises 1.61 times under an 8 GiB cap; a cancelled query's fan-out now stops instead of detaching (SP1, SF5).** SP1 traced a strong ID-only ANN query: when the warm graph wasn't ready, the typed shortcut probed the WAL slot, declined, and the general path probed the same slot again. The shortcut now checks graph readiness before its probe. On NQ at 16 clients on one m7gd.2xlarge, strong went from 20.38 to 12.13 ms p50 and 726 to 1,167 q/s at 8 GiB, and from 21.07 to 12.31 ms and 663 to 1,029 q/s uncapped; one client went from 18.80 to 9.42 ms; eventual held and every ordered answer matched. SF5 found that a speculative copy of a multi-segment `Sum` query, when cancelled, left its parallel shares running past the query, its worker permit, and the runtime, which hung shutdown (4 hangs in 120 loaded runs, 0 in 300 after). Shares now stop at their next await. The tail, `sum_round_overlap`, and cold ANN tests bound progress instead of wall time. Checked by independent reviews and the full debug workspace suite (1,073 passed).

## 2026-12-04

- **v0.1.137: the first cold hybrid query after a start is 1.30 times faster on S3, and the filtered retry from v0.1.136 is hardened (CF2, F8b).** CF2 mapped the first cold query's chain of dependent S3 round trips. On a namespace whose recluster tier covers every segment, a hybrid query's snapshot held the vector half for about 378 ms behind a 64 MB text-index wave; the vector half now starts at once, as it already did on a namespace with segment ANN directories. The S3 connection warmer also starts before the format check and write probe instead of after them, with the same pool size. On NQ 2.68M on S3 over 20 fresh starts per arm: hybrid first query p50 728 to 560 ms (1.30 times; three other paired runs 1.30 to 1.46), p90 813 to 658; ANN first query 294 to 245 ms (1.20 times, not claimed); late cold and warm rows level; answers identical. CF2 also found that the total of the first ten queries is bimodal (about 1.2 s or 3.8 s, even between identical arms); CF3 is looking for the cause. F8b makes `HotGraph::retry_filtered` skip beam nodes outside its graph, counts a retry as complete only after the exact rerank, and tests the engine wiring.
- **v0.1.136: at 10M rows, a broad filtered vector query whose walk fills its beam with disallowed rows retries from nearby eligible rows instead of answering from IVF (p99 692 to 10 ms at one client, q/s 8 to 13 times) (F8).** On the 10M Wikipedia vectors (cosine, f16) with a filter keeping the longer half of documents, about 3.5 percent of walks ended with 0 to 6 eligible rows in an 800-slot beam. At 10M, F7's exact scan of allowed codes is over budget, so those queries went to IVF and set the p99. F8's retry seeds from the eligible beam rows and their neighbors, starts at the best eligible seed, and follows eligible edges only, bounded by the original beam; the exact rerank is unchanged. Paired against main on one m7gd.4xlarge: p99 691.7 to 10.1 ms at one client and 765.7 to 11.7 at 16, q/s 35.4 to 289.9 and 238.5 to 3,074, recall@10 0.9915 to 0.9925; the complementary half fell from 690.9 to 9.5 ms p99 with equal recall, and no request reached IVF. Unfiltered 10M and NB1 controls held within 0.986 to 1.003 times. `blowfish_warm_filtered_walk_retry_total{outcome}` counts retries. CF1 (notes only) found that a wider leaf gap halves first-query GETs but is 14 percent slower, because a parallel cold wave waits on its slowest GET.
- **v0.1.135: WAL garbage collection reads a legacy JSON-inline slot in one request, and broad-filter fallback tests (SF4).** GC and deleted-namespace cleanup now read each slot with replay's first-read size, so a v2 or v3 slot over 256 bytes left from before v0.1.133 costs one GET instead of two on its first checkpoint after the upgrade. SF4 also adds tests for F7's broad-scan fallback (affordability edges, declines when narrow or starved, and an answer with deleted, overwritten, and tail rows) and makes the read-cache wave test deterministic under load (20 of 20 with other tests running).
- **v0.1.134: cold BM25 answers that ask for IDs only are 2.7 times faster at p50 on S3, broad filtered vector queries whose walk fails stay off IVF (p99 3.4 times lower at 16 clients), and a multi-query top-level `limit.per` is honored by every leg (CB1, CB1b, F7, F6, MX1).** CB1 profiled cold BM25 on NQ 2.68M on S3: a late query spent most of its time hydrating winners with one dependent read of the documents id column, although most segments hold a consecutive run of integer IDs. A pure `Sum` of BM25 clauses asked for IDs only now drops its projection columns, an IDs-only projection of a consecutive run computes its IDs, and the cold prefetch hint shares the same decision (cold p50 65.7 to 24.1 ms, hybrid 110.1 to 91.1, same ID and distance digests). Its review found that a multi-query request's top-level `limit.per` never reached the legs' IDs-only and projection decisions, so RRF grouping could collapse into one group; that is fixed for every leg kind. F6 refuted walk shedding (zero sheds: a slot is always free under the query permit) and found that 3 percent of `len_bucket<50` walks fill an 800-slot beam with disallowed rows. F7 sends those to an exact scan of the graph's allowed codes inside the existing walk budget (p99 14.1 to 4.1 ms at one client and 46.4 to 13.7 at 16, q/s 1.14 and 1.22 times, recall unchanged, rows identical). MX1 refuted permit starvation by cold queries (warm q/s 3.9 percent lower at 20 cold q/s; permits never run out) and adds a gauge of permits held by path. CV1 found that a late cold ANN query is bound by its exact rerank wave, where coalescing trades GETs for bytes with no latency win (notes only).
- **v0.1.133: a write with up to 320 KiB of encoded WAL payload commits in one conditional PUT, so a 68-row upsert on S3 is 1.55 times faster at p50; the bucket format marker rises to 7 (U1, U1b, U1c).** Before, any batch whose JSON passed 64 KiB uploaded its payload to `wal-data/` and then wrote the slot: two sequential PUTs on the acknowledged path. Now the compressed payload rides inside a version 4 slot, written with one create-only PUT; larger payloads keep the staged path, which uploads outside the namespace lock so concurrent large writers overlap. Readers fetch a slot in one GET (the first read is sized to hold a whole inline slot), scans and GC read bounded headers, and an ambiguous slot PUT never deletes a payload a durable slot may reference. On S3 from EC2 in us-west-2, paired against main: 68 rows 1.55 times faster at p50 (p90 194 to 150 ms), 1 row and 1,000 rows faster at p50 and p90, eight concurrent large writers 13 to 16 percent more writes a second, a strong read catching up 32 one-row slots 237 to 180 ms, and a cold open 189 to 107 ms. Any writable startup raises the bucket format to 7, and older releases refuse a generation 7 bucket: rolling back needs a pre-upgrade backup. Checked with crash, conflict, ambiguous-PUT, mixed-version, and GC tests, the real v0.1.131 binary refusing an upgraded bucket, three independent reviews, and the full suite (1,055 passed).
- **v0.1.132: on AArch64, repeated warm vector filters scan packed sign codes four rows at a time, 1.14 to 1.36 times faster on NB1 and exact (F5, F5b).** When a filter mask repeats, the warm graph keeps a packed copy of the allowed rows' one-bit codes next to F4's ordered node list, and the screen scores four rows per NEON batch with the same shortlist and tie order; x86_64 keeps the per-row path. The copy is built outside the cache lock on a mask's second sighting (36 ms at 2.5M allowed rows on Apple silicon), charged to the shared memory allowance, and released as soon as its mask is gone. On NB1 1M (16 clients, paired against main on one Graviton box, median of three): `bucket<50` 1.36 times, `lang=de` 1.18, `bucket<10` 1.14; the broad walk (`len_bucket<50`) and unfiltered queries are unchanged. Same-box Qdrant 1.20: blowfish's scans are exact; at Qdrant's first setting over 0.99 recall it served 1,699 q/s on `bucket<50`, against blowfish's 3,100. A walk stop that bought 1.02 times on the broad filter at a 0.0012 recall cost was tried and dropped. Checked with an end-to-end packed-against-unpacked test on x86_64 and AArch64, identical ordered IDs and distances on every scanned filter, two independent reviews, and the full suite (1,042 passed).
- **v0.1.131: warm filtered vector scans reuse ordered node lists, 1.14 to 1.43 times faster on NB1 and exact (F4, F4b).** A filtered scan over the warm graph now visits the allowed rows' one-bit codes in storage order from a list cached per filter mask. A mask is admitted on its second sighting, so one-off masks (a write stream's shadowed masks, speculative snapshots) cost what they did before, and a list is never built while the cache's lock is held. The lists are charged to the shared memory allowance and bounded at one entry per graph row in total. On NB1 1M (eventual, 16 clients, paired against main on one m7gd.2xlarge, median of three): `bucket<50` 1.43 times, `lang=de` 1.35, `bucket<10` 1.37, `len_bucket<50` 1.14; all 1,500 exact scan responses identical. These filters now run at 66 to 85 percent of Qdrant's NB1 rates. Per scan, a cached hit takes 0.17 and 0.31 CPU-ms against main's 0.29 and 0.55; a miss costs the same as main. Also merged: Round H4's BM25 profile and five bound prototypes, none of which cleared its bar. Checked with cache tests (admission, eviction, a dead mask, a refused reservation, hits not waiting on a build, cached equal to cold), an independent review, and the full suite (1,039 passed).

## 2026-12-03

- **v0.1.130: filtered and projected vector queries use the typed warm-graph path, byte-identical to the general path (SF2, SF2b).** Any filter, and `include_attributes` of up to eight scalar or string columns, now take the path that writes the winners' values straight into the response bytes; anything else declines to the general path unchanged. On NB1 1M (eventual, 16 clients, paired against main on one m7gd.2xlarge): `bucket<50` 1.12 times, `lang=de` 1.04 times, `["bucket","lang"]` 1.12 times, and unfiltered `["id"]` 1.05 times at matched beam. Filtered queries are scan- or walk-bound (2 to 4 CPU-ms), so the next gain there must come from the scan; that is Round F4. The review fixes: typed filtered queries now refresh their graph's heat (a filtered-only namespace kept its graph ready for 35 minutes and 127,092 queries), CPU is metered per poll, ineligible queries decline before taking a permit, filtered tail scoring runs on the CPU workers, and non-adjacent duplicate IDs decline. Also merged: SF3's tests that fail if a text-search pruning bound is tightened. Checked with byte-parity tests over 250 random shapes at three tail stages, 6,000 typed-against-general row pairs on EC2, two independent reviews, and the full suite (1,031 passed).
- **v0.1.129: BM25 over two fields takes 1.7 to 1.8 times less CPU, boosted BM25 4.5 times less, and hybrid about 2 times less (H3, HV1).** H3 stages the cheap clause of a two-field `Sum` behind a per-window gate on the expensive clause's bound, and stages a boost the same way, so most windows are never fully scored; answers match exhaustive scoring on every property-test seed. HV1 lets a hybrid request's vector leg heat, calibrate, and be served by the warm graph like a plain vector query, so a hybrid-only namespace earns its graph: 28 against 55 CPU-ms per hybrid query at 16 clients on NQ 2.68M, nDCG@10 unchanged. Also merged: Round GR2's notes and tools (behind the bf-vector `diag` feature): steering the walk with a query-to-corpus shift and adding query-aware edges did not help held-out NQ questions. Checked with the reconciled text property test (staged boosts in single and hybrid legs against exhaustive), a hybrid heating test that fails on v0.1.128, and the full suite (1,016 passed; one wave-count test that is sensitive to load passed three of three alone and is being made deterministic).
- **v0.1.128: under a memory limit of 4 to 12 GiB, vector queries on a large namespace keep the compiled tier, at 96 to 98 percent of unconstrained speed (MC1), and a hybrid answer no longer loses a row a filtered or boosted leg ranked (HB1).** The general decoded cache and the in-memory ANN tiers (one per namespace and attribute) now share one allowance. A tier is reserved from before its build until its last holder drops, one build runs per family, and when text readers need room only the least recently used tiers are dropped, recorded per family until the displaced entries stop being requested. On NQ 2.68M on S3 (m7gd.2xlarge, 16 clients): 1,412 and 1,438 q/s at 4 and 8 GiB, against 278 on main; hybrid at 4 GiB without OOM and with no tier rebuilds; a second namespace's tier admitted after hybrid load on the first. HB1: when two legs of a hybrid returned the same row, the narrower leg's document replaced the other's, so a filtered or boosted text leg was re-ranked without its own fields; legs now union a row's attributes. Also merged: Round GR1's measurement tools (behind the bf-vector `diag` feature) and its finding that the warm graph's misses are query-side. Checked with eight memory-cap regression tests, a hybrid test that fails on v0.1.127, and the full suite (1,015 passed).
- **v0.1.127: a plain vector query that asks only for `id` takes the typed ID path, about 2 times the warm q/s (SF1).** `include_attributes: ["id"]` (and `[]`) returns the same payload as omitting it, but it used to send every such query through the general path (a request clone, a document per hit, the general evaluator, and a JSON DOM). On NQ 2.68M on S3 with the warm graph serving, eventual, m7gd.2xlarge: 3,581 to 7,452 q/s at 16 clients (2.08 times; Qdrant measured 4,441 at lower recall), and p50 at 1 client from 1.3 to 0.7 ms. The wal_probe switching test no longer depends on scheduling. Checked with byte-for-byte parity against the general path under strong, eventual, and sole-writer consistency, and the full suite (994 passed).
- **v0.1.126: BM25 over two fields takes half the CPU, and hybrid about half (H2).** For a `Sum` of two BM25 clauses over several text segments, a staged round lists the cheap field above a floor shared by every segment, scores the dear field exactly for those rows, and uses their totals as a proven lower bound on the k-th best, so the dear field is searched above that bound from the start (about 21 windows per segment instead of 160). Answers are unchanged (ids and score bits). On NQ 2.68M at 16 clients: BM25 limit 10 from 151 to 330 q/s, limit 50 2.0 times, hybrid 1.9 times; cold S3 p50 6 to 8 percent faster. A segment that fails or panics opens the round's barriers, so the query errors promptly instead of hanging. Also merged: Round PL2's players rows on v0.1.125 (the warm graph serves NQ at 1.4 ms and 3,597 q/s; every NB1 filter at 61 to 131 percent of Qdrant). Checked with the text property test across schedules and segment layouts, a panic test, and the full suite (994 passed).
- **v0.1.125: a small namespace with no recluster tier answers vector queries from a resident exact scan from its second query, about 5 times less CPU (ST1).** The first real query of a cold small namespace records a touch; the second reads its index once to build a resident block, and later queries scan it exactly. Speculative and reference runs never count as touches or build, builds are bounded by half the query workers and run on the query pool, and first touches age out across two generations. Checked with a cold-open test with speculation on, scan-versus-index equality over tail upserts, overwrites, deletes, and include_attributes, and the full suite (991 passed).
- **v0.1.124: filtered vector search reaches at least half of Qdrant on every NB1 filter, and 10,000 tenants index in minutes (F3, MT1).** A 64-row pilot walk sizes a broad filter's beam from the query's own pass rate, or hands the query to the code scan, which now answers filters up to 1 in 4 rows; `lang = de` goes from 288 to 1,237 q/s with recall 0.998. The indexer visits namespaces concurrently, rotating fairly, within one memory bound shared by every project; idle namespaces cost one HEAD, and index passes read without filling the memory cache. On 10,000 tenants every row is indexed 140 s after the load, against over 40 minutes, and memory after indexing falls from 7.3 to 1.0 GB. Checked with a starvation test that fails on the old loop, filtered recall against exact truth, and the full suite (987 passed).
- **v0.1.123: faster ingest, BM25, hybrid, and filtered vector queries, and a clean shutdown (W17, H1, F2, FX1, IP1).** A commit shares the unindexed tail instead of copying it (bulk ingest 1.87 times). BM25 and hybrid are 4 to 10 times faster at 16 clients: text readers are charged their real size, the compiled tier is admitted only where the cache keeps it, and a multi-segment `Sum` is decided once globally. Filtered-only namespaces now promote their warm graph, a hot tier ends its dwell early, and the graph's source read is 6.5 times faster (filtered q/s 4 to 64 times). SIGTERM runs an ordered shutdown, so no blocking thread touches a runtime that is shutting down. The ID-only fast path serves eventual queries and sole-writer strong queries without a WAL probe. Checked with property tests against exhaustive scoring, a shutdown test that fails on the old code, and the full suite (970 passed).
- **v0.1.122: a single writer answers strong queries without the per-query WAL probe (SC1).** A server in single-writer mode trusts its in-memory state for 5 seconds after a commit or refresh, so a strong query skips the bucket round trip; strong 1-client p50 falls by about 8 ms in-region and matches eventual. An append error drops the trust, in case the slot landed. Read-only replicas and multi-writer servers still probe. Checked with `tests/sole_writer.rs` and the full suite (954 passed).

## 2026-12-02

- **v0.1.121: a cold ANN tier is fast in about 4 s (C60).** C59's 14.5 s was the fsync of 1.6 GB to a 125 MB/s volume; the S3 transfer is about 2.5 s at about 650 MB/s. The stager now publishes a live stage over the same files once every range has landed, been checksummed, and had its source identity rechecked, serves it from the page cache, and swaps in the sealed stage when it is durable; a failed fsync or seal withdraws the live stage, and a restart never adopts an unsealed directory. Cold 10M ANN on c6in.2xlarge: time to the fast path 13.8 to 15.2 s down to 3.8 to 4.3 s; 1-client cold p50 about 185 to about 100 ms; 15-minute mean at 16 clients 120 to 116 ms. C59b's low findings fixed (tails evicted before their code stage on a tie, no orphan tail, deferred tiers parked). Review fix: eviction is least recently used first, so a hot tier's tail is not evicted for a cold tier's code stage. Also measured and not kept today: C61 (filtered scalars from filter dictionaries, 0 to 5 percent) and C62 (hybrid RRF hydration after fusion, 0 to 6 percent).
- **v0.1.120: a cold ANN tier is fast in about 15 s, not about 6 minutes (C59, C59b), and the exact rerank reads f16 directly on ARM (G54).** The local ANN stager now publishes routing and codes first (unpaced), then copies the exact-vector tails as a second stage, paced behind queries; reads join the two and fall back to S3 for anything not staged, so results are bit-identical. Cold 10M ANN at 16 clients on c6in.2xlarge: time to the fast path 341 to 356 s down to 14.5 s (bound by the volume's write rate), mean latency over the first 15 minutes 174 to 119 ms (1.46 times), p99 about 790 to about 305 ms; a restart mid-copy keeps the code stage (p50 228 to 125 ms). Review fixes (C59b): exact copies no longer block other tiers' code stages, startup keeps code stages before tails and never a tail alone, and the tests are strict again. A tier now uses two or three of the 256 stage slots. The load-aware hedging test found hedges were the normal 15 percent budget, not CPU queueing, so nothing changed there. G54: a NEON kernel scores stored f16 bytes directly in the exact rerank, bit-identical: 1.075 times q/s at top_k 100 on the M4 (a review fixed a latent inline-asm register constraint). Next, C60: serve the code stage from RAM while it persists.
- **v0.1.119: the ANN stager yields to queries, and blocks spill on second fetch (C58).** The background ANN stager takes about 170 s to stage a 10M namespace and is network-bound, so it competed with the cold queries it is meant to speed up. While a query reads from object storage, the stager now copies one range at a time instead of four (it still finishes: 335 s under steady 16-client load), and a block goes to the disk tier only on its second fetch (two 2 MiB Bloom filters). Cold 10M ANN at 16 clients: p50 697 to 620 ms, CPU per query 289 to 239 ms; 1 client no worse. Pacing alone was 1.03 to 1.06 times p50; the second-fetch spill carries it over. Review fix: the stager's single-file downloads also read directly, so they are paced and never mark the cache busy. Also: an ID-only vector query with `vector_encoding: "base64"` takes the fast path (it declined before). Next, C59: serve from staged routing and codes before the exact vectors land (about 8.5 s instead of about 170 s).
- **v0.1.118: cheaper disk-tier writes (C57).** A CPU profile of cold 10M ANN at 16 clients on 8 vCPUs found the local disk tier, not TLS, was the top cost: 37 percent of CPU per query (one flat directory lock, temp file plus rename per block, and a background stager that starts on the first query). Blocks now go into 256 shard directories with one vectored write and no rename; a read takes exactly header plus length and checks magic and CRC, so a partial file is a miss. CPU per query 282 to 255 ms, p50 695 to 658 ms; 1 client unchanged. Pacing or admission for the stager and spills (both off: about 1.47 times less CPU) is Round C58. An independent review found no bugs.
- **v0.1.117: deletes by ID read row IDs, not documents (W14).** A plain `deletes: [ids]` write only needs liveness: the WAL records IDs, and BM25 statistics and filter indexes are rebuilt from segments and live masks. Hydration was 45 to 60 percent of delete time; now 2.3 to 3.1 times the IDs per second at 10k and 100k per batch (local 1M rows). Conditional deletes and requests with a filter keep loading rows. An independent review found that a consecutive ID run ending at `u64::MAX` skipped its last ID in the new range lookup; fixed, with tests for that and for concurrent deletes meeting in-flight upserts and patches. Also this morning: FL5 and FL6 fixed four flaky tests (all test bugs); C56 found no duplicate in-flight reads on cold paths at scale (notes only); W15 found Hamerly bounds would skip about 1 percent of flush k-means rows (notes only; half the time is the final assignment pass).

## 2026-12-01

- **v0.1.116: CAL1 merged; G53 notes.** CAL1 measured the warm graph effort controller: it settles in 46 s on a 1M x 768 fixture and stays under 1 percent of CPU once settled, so it was never the 230 to 310 percent T10 saw (that was the uncovered-segment IVF inside each replay plan, fixed in v0.1.115). Replay now keeps its IVF and 2x-IVF answers per banked query for one snapshot (compact rows, 8 MiB cap per namespace and attribute, charged to the warm budget, freed when the replay ends) and measures cost on one sample in eight once the trial has a block: settle 66 to 29 s, walk after a swap 20 to 4.4 s, accepted efforts unchanged. A graph that can never reach IVF parity is retired and retried every 30 to 40 minutes (bounded, about 5 to 10 percent of a core). An independent review found a cost-stride bug that could drop a serving graph and an unbounded cache, both fixed in CAL1b. G53: x86 VNNI and VPOPCNTDQ kernels are exact but speed the walk only 1.04 to 1.18 times (it is memory-bound at scale), so they were not kept.
- **v0.1.115: T10 and T11 merged; RR12 notes.** T10 profiled warm vector queries under steady writes with indexing on: the unindexed tail is tiny (10 to 890 rows, 0.1 to 2.7 percent of samples), but about half of query CPU went to small index segments that no recluster tier covers yet (the delta trigger waits for 4 percent of the base, so a 1M namespace holds up to 40k such rows by design), each answered through IVF plus a full exact rerank on every query, and the typed ID path declined whenever one existed. T11 keeps those segments prepared in the decoded cache (vectors, eight-bit screen codes, and norms) and scores them exactly with the tail's certified screen, in both paths. M4, 1M x 768, about 6k uncovered rows: 5.2 times with no writes, 4.6 times under 50 upserts/s, and 2.1 times under 500 rows/s, at equal recall. An independent review found no correctness bugs; its memory finding (the cache cap was checked after building the blocks, so a small node could thrash and run slower than before) was fixed in T11b with an up-front size estimate, a single shared screen bound, and single-flight builds. RR12: narrower first-pass recluster routing saves at most 1.17 times and loses recall (killed).
- **v0.1.114: G52 merged; RR11 and FL4 notes.** After a delta's finished graph swapped in under load, the stitched walk was missing for 144 s (G50's run) to 700 s (G52's M4 baseline), because stitch builds ran on the two background-priority threads that a saturating query load starves. Stitch builds now have their own normal-priority threads (139.6 s to 1.32 s in process under starvation), a finished delta reuses its first pass's bridges when its codes and row order are the same allocation (bit-identical; bridges never read the delta's own links), and verification prepares the stitch before the swap, only when the finished graph has earned an effort. The server A/B of the new build was not run (the fixture had aged out). An independent review found no correctness bugs. RR11: an exact local drift bound certifies only 0.1 percent of recluster's second-pass rows (killed). FL4: the filtered-writes group test assumed concurrent writes commit in submission order; it now accepts any serial order.
- **v0.1.113: G51 merged.** The review's leftovers from G50: a hub that holds two stitches now drops a non-serving one first, so verifying two candidate graphs at once no longer pushes out the stitch that serves queries; a serving plan's stitch restarts every member's effort window when it lands, so a window never mixes per-tier and stitched samples; and tests that `trim` and `make_room` sweep stale stitches, and that eviction keeps the serving plan across a third and fourth plan.
- **v0.1.112: G49 and G50 merged.** With a delta tier, a warm vector query walked the base and delta graphs separately, and at degree 48 the delta's walk cost nearly the base's (45 to 49 percent of walk plus rerank). G49 measured one stitched walk at 1.7 to 1.9 times in process and found that 32 bridges per delta row are needed to keep new rows' recall. G50 shipped it: one beam over base and deltas, one shortlist and rerank, shadowing applied at query time, and bridges rebuilt in the background when a tier changes. M4 server A/B (NQ, 5 percent delta): 1.18 times at `top_k` 10 (about 1.15 at equal recall), 1.48 times at `top_k` 100, new-row recall 0.978 against 0.985, and rows near the writes 0.957 against 0.873. An independent review found no wrong-results bugs, plus two stitch-management bugs (a verify replacing the serving stitch, and a trial walked at the wrong effort) and a memory-accounting leak, all fixed in G50b before the merge.
- **v0.1.111: BW41 merged; G48 measured; G49 under way.** BM25 with two or more numeric boosts. A boost group nested inside the sum (`Sum(BM25, Sum(a, b))`, `Max(a, b)`) was a single row-wise term with no stream, so it scanned (about 250 ms against 16 for one boost on 1M MS MARCO). Each monotone piece now gets its own stream, scored by the same evaluator in the same order. Stream values are computed once per dictionary value. With two or more streams, a bound check at three depths skips straight to the scan when the lists cannot decide. Results: 10 to 27 times on the nested shapes, about 2 times on flat sums, and 1.46 times on negatively correlated boosts, with identical results. An independent review found no bugs. G48 (notes): a 128-bit prefix screen in the filtered scan is too noisy to save time at matched recall. G49 found that with degree 48 the delta tier walks the base's beam (`TIER_FLOOR` 64 is above today's effort of about 50), so it is 45 to 49 percent of a warm query with a delta; the retune is being measured.
- **v0.1.110: G46 merged (warm graph degree 48); G47 measured.** On today's two-pass build, raising the degree alone gained only 1.04 to 1.09 times, because the second pass's beam of 24 starves a 48-link list. With a first-pass beam of 96 it is 1.20 times the full in-process q/s at recall@10 0.965 and 1.24 times at 0.975 (three builds against four). The cost: the first pass takes 53 s instead of 33 (first serving after an install comes about 20 s later), and links grow 64 bytes a row. Retuned alongside it: the effort controller starts at 48 with a floor of 32, a `top_k` above 30 gets a beam of 2 times k, and the filtered walk's multiplier is 40. An independent review found no production bug. It restored the shadow test's exact distance checks, and a controller that inherited an effort is no longer "fresh". G47 (notes): ramping the first-pass beam or pruning with one-bit distances loses about 1 percent of final q/s for every 1 percent of first-pass time saved, so the build cost stays. BW41 is building ranked streams for BM25 with two or more numeric boosts; today `Sum(BM25, Sum(a, b))` falls back to a 500 to 600 ms scan.
- **v0.1.109: FL3 merged; G45, RV3, and G46 measured.** Two flaky tests had real causes. A disk-cache write behind a read released its "pending" guard before its handle on the disk index, so `flush_cache` could return while the cache was still held (3 in 512 runs failed under load before, 0 in 512 after). The read-wave test took a CPU-starved producer's silence for the end of a wave; it now ends a wave only when nothing in the process can run (30 in 64 before, 0 in 128 after). G45 (notes): the warm graph has no hubs, so splitting them cannot pay. RV3 (notes): rebuilding a base by reference would cut its object writes 91 percent but its time at most 4 percent. G46 (kill test passed): a graph degree of 48 instead of 32 is 1.34 to 1.47 times the walk's q/s at matched recall for 3 percent more build time and 5 percent more graph memory; the production change is being measured.
- **v0.1.108: G40 to G41c merged; G43 and G44 measured.** After a tier replacement, the warm graph serves about 6 times sooner: 788 s mean install-to-serving on v0.1.101, 219 s with G40b's replay calibration from banked queries, then 1.6 to 1.9 times less with G41's serve-after-pass-one. The finished graph is a candidate. It is replayed at the first pass's effort and must clear the recall lower bound before `swap_in`. Live queries never walk it. A failed verification schedules a rebuild after 30 minutes. Banks are capped at 4,096 queries and 18 MiB. Two independent reviews confirmed the serving invariant. G43 (notes): packing each node's data into one record, or a rolling prefetch, is 0.80 to 0.98 times. The SQ8 prefetch already hides memory latency, so the walk is compute-bound. G44 (notes): variance-ordered dimensions with chunked early abort is 0.71 to 0.79 times. The one-bit screen is the cheap filter that matters. G42, G43, and G44 together exhaust the per-node walk micro-optimizations. G45 is testing hub splitting, to score fewer nodes.

## 2026-11-30

- **FL3 (unreleased): two load-sensitive tests.** `facade_reports_bytes_hits_evictions_errors_and_lifetimes` was a product ordering race: a disk spill signaled `flush` before it dropped its `Arc<Disk>`, so the disk gauge lagged a dropped store (3 of 512 failed under load, 0 of 512 after). `directory_cost_and_publication_do_not_grow_with_segment_count` was a test assumption: the wave counter took 50 ms without a new read as the end of a wave, but a CPU-starved producer is silent too, so late reads of the same wave counted as waves 4 to 6 (30 of 64 failed under load, 0 of 128 after). The counter now also requires that no thread in the process is runnable; one reader per wave does the watching.
- **v0.1.107: FL1 and FL2 merged; G42 and C55 measured.** A prefetch test failed about one run in ten under load. FL1 found a test race and a process-wide speculation slot (now per engine). FL2 found the rest was not a hang: a cancelled speculative run's background task could finish its decode and refill the decoded caches after `drop_caches`. The speculation now holds its slot until its last task ends, and a cache clear advances a generation that rejects older inserts; 208 runs under extreme load passed with none failing (3 to 8 in 64 before). Remaining unfenced paths (inserts from rayon threads, tail vector blocks, the range cache) only affect cold benchmarks. G42 (notes): expanding 2 to 8 graph nodes per step costs 2 to 21 percent at matched recall, and score-ahead prefetch adds nothing. C55 (notes): S3 serves bytes within about 2 to 4 MiB of a recent read faster for about a second, but placing exact vectors beside their codes would save only about 11 percent of a cold 10M query while tripling code reads, so the format stays.
- **v0.1.106: BW40 merged; C54 measured.** BW40: `contains_all_tokens` read every posting block of every token serially in query order. Running rarest first and skipping blocks with no row in the running set cut posting blocks read on a rare-plus-two-dense filter from 8,869 to 1,395 and warm CPU to 0.31 to 0.37 times, with identical bitmaps; cold boolean filters did not speed up (posting blocks are about 65 bytes, so they share 256 KiB cache blocks and the GETs are the same), while cold phrase filters gained 1.2 to 1.5 times from resolving terms in one wave. C54 (measurement): after a quiet spell there are no dead sockets (hyper drops S3's closed connections first), slow start costs under 2 ms a read, and a new connection costs 10 to 13 ms; the larger cost is S3's own, about 60 ms more for the first read of a byte range it has not served lately, cold again within a minute and not warmed by touching neighbors. Rebuilding the pool after a quiet spell gained 1.10 times on fresh 10M ANN, short of the bar, so only notes changed.
- **v0.1.105: C53 and C53b merged; C52 measured.** C53 found the disk cache's index lock held across file create, write, and rename, so a fresh 10M ANN query's lookups waited 1.86 s in total behind its own fills. Moving file I/O outside the lock made cache-cold queries 1.07 times faster, but skipping every fill left the fresh-process penalty unchanged, so the lock is not that penalty. An independent review found no way to serve wrong bytes and two robustness gaps, fixed in C53b: a batch could overshoot the disk budget (fills now reserve and commit block by block) and a reservation dropped without committing leaked its bytes and name (it now gives them back and removes its files). C52 (measurement): cold BM25 after a 90 s idle gap is slower because S3 closes idle connections after about 5 s and because the first read of a byte range is slow on S3's side; a 3 s keepalive kept every connection open but made the query no faster, so only comments and docs changed. C54 is measuring the remaining fresh and idle costs.
- **v0.1.104: C51 merged.** A cold `id Eq` on a 2M-row namespace took 166 to 189 ms and 53 GETs, about 100 ms of it seeking the ID in each of 28 segments (two serial bounds GETs apiece). C51 records `consecutive_ids_from` in a segment's manifest entry when its IDs are exactly a consecutive integer run, so Eq, In, range, IDs-only hydration, and the tail shadow check compute rows directly: empty tail Eq 1.69 to 1.84 times, 16-ID In 1.93 to 2.20 times, 32-entry tail 1.22 to 1.33 times, segments without a run 0.96 to 1.04 times, identical digests. An independent review confirmed the field is computed in one place from the written rows and every rewrite either rebuilds it or keeps rows unchanged. Older binaries refuse the new field (`deny_unknown_fields`), so rollback needs a pre-upgrade backup. The per-segment min/max skip for gapped IDs was not built (a later round). The prefetch test `stalled_nonwinning_projection_is_canceled_after_winner_hydration` flakes about 10 percent under load on main as well; it gets its own fix.
- **v0.1.103: C49 and C49b merged; C50 measured.** On a cold strong open about 93 ms passed before the tail's commit records were read: the manifest GET, then a 2-slot and a 4-slot probe. C49 listed `wal/` at t=0, which works only while a namespace has under 1,000 commit slots (commit records are never deleted: they are the writer fence). C49b lists only `wal-data/`, which GC keeps to the recent payloads, and reads records up to 8 slots past the highest listed payload in one wave, with a 32-wide payload window: on a 2,500-commit namespace a 32-entry ID lookup is 1.61 times faster and BM25 1.37 times, with identical digests and no change on empty tails. An independent review confirmed no payload is used unless a commit record names it, and that the tail still ends at a slot read after the manifest; one cost fix (stop reading a run at its first missing slot) went in before the merge. C50: the fresh-process cold penalty is not the connection pool (a 256-connection warmer already runs; connections are about 7 percent of the gap). It found cold BM25 twice as slow after a 90 s idle gap, now Round C52.
- **v0.1.102: BW39 merged.** A common-phrase filter cost 148 ms of CPU per query on 1M MS MARCO with a cold phrase cache: 51 percent building per-term trees of rows and positions, 23 percent decoding positions, and 14 percent probing. The matcher now merges the position streams in row order (0.30 to 0.37 times the CPU in process; 1.74 times the q/s on bigrams and 1.41 times on trigrams over HTTP, identical answers, reviewed independently). Tests that left empty directories in `.scratch/` now remove them.
- **v0.1.101: G38 merged.** After a tier replacement, the warm graph took 1,197 s to serve again on NQ: a 601 s heat gate, a 270 s build, and 326 s of calibration, with warm queries on IVF throughout. The replacement now inherits the replaced tier's measured demand, and retiring a graph for masked rows no longer resets it: 490 s (2.44 times). The build and calibration are next (Round G40).

## 2026-11-29

- **v0.1.100: RZ1 merged; G39 measured and killed.** AS1's notes reported a row left unassigned by recluster. RZ1 found that the NQ data was fine (the row came from AS1's measurement hook), and that the real trigger is a euclidean f32 vector with huge finite components: its squared norm overflows, every expansion distance is infinite or NaN, and refine panicked on the unassigned row. Such rows are now placed by exact distance at all three assignment sites. G39 (scan only the closest leaves' node ranges for warm filtered ANN): the exact filtered top 10 sits in the top 400 of 13,392 leaves only 92 to 95 percent of the time, so 0.995 recall needs over 15 percent of the leaves.
- **v0.1.99: WS3, WS3b, WS3c, WS3d, and WS3e merged; AS1, BW38, and C48 measured and killed.** A cold strong vector or BM25 query now searches the checkpoint while its WAL tail is confirmed (cold ANN 1.28 times, filtered 1.31 times, BM25 1.08 to 1.11 times with a 32-entry tail). The EC2 load test exposed a 0-CPU hang: a parked group fetch held its permit, and `futures` `Shared` loses a wakeup when a clone is dropped after a cross-task wake. The range cache now has its own shared-fetch primitive, reviewed twice (the second review found a cancelled-poller hand-off that WS3e fixed with a regression test), and warm-up polls its filter reads. AS1 (certified batch assignment): at 1,024 dimensions at most 0.3 percent of rows could be certified. BW38 (leader-first BM25 segments): 0.97 to 1.07 times the CPU, and a perfect floor would only be 0.82 times. C48 (a leaf-occupancy sidecar for cold filters): about 640 rows per leaf at 10M, so it prunes nothing above 0.2 percent selectivity.
- **v0.1.98: CW1 merged.** RV2 saw a mask-free tier run 16 to 29 percent slower than a masked one and blamed the compiled warm path. CW1 found it is not slower per query in steady state (1.07 times faster after this round): a fresh tier's first pass paid twice, because a compiled attempt that found a probed leaf or exact row missing from the sparse exact cache had already planned, scanned, and pruned the query (about 2.4 of 3.7 ms) before rerunning it on the plain path. A decline gate stops those attempts while the cache fills, and the fast-scan table reset that every query after a worker's first took now uses AVX-512 like the first build. A fresh tier is 1.33 times faster on its first pass, with identical answers.
- **v0.1.97: RV2 and RV2b merged; G36 measured and stopped.** Deleted vectors used to wait for a masked full recluster (1,555 s on 10M rows at 40 percent deleted). Now, once a fifth of a tier is masked, the auto-recluster repacks its slabs without the dead rows and keeps the trained centroids: 68 s, half the bytes written, recall@10 0.974 against 0.970 for the masked tier. A base holding under half the rows its leaves were trained on (the new `leaf_rows` manifest field) is rebuilt over the live rows instead. An independent review found that a staged repack's directory was not held against GC, the retrain count used the coarse cells' rows, and some layouts could not be repacked; RV2b fixed all three. RV2 also found that a fresh tier's first warm pass runs at half speed (CW1 is fixing it). G36 found the request layers around the warm graph walk are 11 percent of server CPU (1.02 times when all three are removed) and that idle rayon workers spin in 9 to 26 percent of busy samples (G37).
- **v0.1.96: XB1 merged; G34, G35, and BW36 measured and killed.** x86 servers never used the certified BF16 matrix kernels: the capability check allowed only Arm's. XB1 ran a guarded sweep (17,550 calls per CPU with canaries around the output, widths 1 to 130, tile boundaries, five dimensions) on Sapphire Rapids, Genoa, and Zen 4, found no stray writes and a largest error of 0.28 of the certified bound, and enabled the AVX-512 BF16 family (not AMX). Bulk ingest is 1.08 to 1.12 times faster on those CPUs and a 100K-row segment build 1.30 to 1.37 times, byte-identical; recluster gains only 1.02 to 1.04 times because leaf k-means does not use the matrix path yet. G34 found that the graph edges useful to one query do not predict those useful to another (3.5 percent overlap), G35 that hops from exact winners add at most 0.0002 recall, and BW36 that only 37 percent of BM25 candidate rows have every term once.
- **v0.1.95: WS2, WS2b, and MB1 merged.** WS1 traced a cold strong ID lookup (32-entry tail, S3) and found about 95 to 100 ms of checkpoint work (the ID seek, the shadow check's index reads, row hydration) that started only after the WAL tail was confirmed, though none of it needs the tail. WS2 starts it at the manifest in the snapshot's warm wave, warming the caches the unchanged scan reads, so answers are identical by construction: p50 1.37 to 1.48 times faster with a 32-entry tail, 1.60 to 1.66 with 8, 1.20 to 1.31 with none, GETs unchanged with a tail. WS2b (after an independent review found no wrong-answer path) limits it to cold opens, drops it when the tail rewrites every requested ID, and adds tests that fail if it stops running. MB1: the reindex document pass published one segment per fenced batch (two full manifests each); it now publishes 16 per batch (or every 30 s): 256 segments 25.5 to 1.58 MB of manifests and 29.1 to 3.2 s, about 166 GB of manifest writes avoided at 100M. Also merged as notes: RV1 (the masked auto-recluster already reclaims dead vectors a minute after a 40 percent delete; a repack prototype that needs no format change is 8 times faster and continues in RV2). 809 tests.
- **v0.1.94: W13 and W13b merged.** A traced 16-client NQ bulk load spent about 5 of each 7.7 s indexer pass in serial CPU work on the async thread. The biggest steps were packing each row's vector (20.6 s per load) and sizing each document by serializing it (8.8 s); Neon's four suspects added up to 11.5 s. Segment builds now size documents with a counting writer and pack vectors, encode document blocks, and build filter columns (with typed keys) in parallel on the build pool, and the ANN job returns the final object. On 2.68M 1,024-dimensional rows on S3 (8 vCPUs): 16 clients 39,075 against 31,075 rows per second (1.26 times, p90 2.45 against 3.46 s), 4 clients 1.15 times, segment builds 51.5 instead of 65.5 s, identical objects and answers (independent review clean). W13b: with vector queries running during a load, the tail's prepared vector blocks (up to 16) lived outside the cache budget and RSS reached 10 to 13 GB. They are now charged to half the budget and released when superseded: peak RSS 0.56 times v0.1.92's at 4 clients and 0.83 times at 16, rows per second still 1.24 times. Also merged as notes: WS1 (killed: skipping untouched WAL bodies saves at most about 21 percent), BW35 (killed: the BM25 window loop is under 12 percent of warm CPU). 793 tests.
- **v0.1.93: TF2 and TF2b merged.** Token-set filters (`ContainsAllTokens`, `ContainsAnyToken` on WordV3 and WordV4) used to rebuild each segment's subword index from its whole term dictionary on a cold read, which was 81 percent of a cold one-token filter on 10M rows. Text segment format 9 stores that index beside the dictionary in fenced 16 KB chunks (about 1 percent of the object), so a cold filter reads only its tokens' chunks: on 10M rows on S3, 4,408 to 934 ms and 2,562 to 1,297 MB for one token, about 5 times faster for three tokens and `ContainsAnyToken`, identical answers. Formats 7 and 8 stay current (no rewrite on upgrade; they move to 9 as compaction rewrites them), and C47's guard still ends the upgrade pass. TF2b charges decoded subword chunks to the read cache and keeps one copy of each word (40.9 to 21.7 MB live heap on a 300K-row segment) and adds format-7 and format-8 token-filter and header-open tests. Also merged as notes: G33 (killed: a higher Vamana second-pass alpha lowers recall at every `ef`) and W12c and W12d (killed: neither pacing rule beat v0.1.92's at 16 clients). 790 tests.

## 2026-11-28

- **v0.1.92: a text-upgrade loop fixed, plus C47, G31, G32, WP1, and W12 merged.** C47 found that v0.1.87 (text format 8) reported format-7 text objects as needing an upgrade that returns them unchanged, so a v0.1.87 to v0.1.91 writer re-uploaded the same object about 700 times a minute without publishing (fixed: format 7 is current, and a no-op upgrade errors; verified on a fresh copy of the old 10M fixture; GC reclaims the copies). G31 and G32: a 5 percent delta store keeps both graphs promoted at 12,254 q/s (1.61 times), with one effort controller per plan and evidence-only withdrawal. WP1: strong queries on S3 share a WAL-next probe on a 600 microsecond tick from 24 waiting (HEADs 8 times fewer at 256 clients, 1.18 times q/s), reviewed and pinned by direct tests. W12 and W12b: the commit worker's serial work 1.6 times shorter, the per-write tail copy under the state lock removed, and pacing past half the window (bulk load 1.27, 1.62, and 1.24 times at 4, 8, and 16 clients; p90 matches the base).
- **v0.1.91: MF1 merged.** A server with embedding or rerank models configured used to send every vector query down the general path; now a request that needs no model work (`models::needs_models`, which walks the same rank tree as the model path: no `embed` anywhere and no model `rerank_by`) takes the typed ID-only and resident warm-graph paths. 100K NQ, 16 clients: 8,491 to 9,766 q/s (1.15 times), identical answers.
- **v0.1.90: W10 and W11 merged.** W10: WAL replay decodes and sizes each entry once on a bounded pool of blocking threads and moves documents into the state; before, the polling task decoded serially and re-serialized every entry three times just to count bytes. A 500K-row backlog replays in 4.1 s instead of 26.6 s at equal peak memory, and a cold strong read on a 32-entry tail falls from 64 to 31 ms p50. Review follow-ups: the decode permit lives inside the blocking task, and decode panics re-raise. W11: grouping bulk writes was ruled out (a closed loop of 4 clients leaves 0.34 requests queued); payloads up to 20 MiB now upload as one PUT (W11's measured crossover), with uploads 230 to 155 ms and load throughput unchanged. Next ingest lead: the serial commit worker's 140 ms per entry.
- **v0.1.89: BW34 merged.** Grouped BM25 (`limit.per`) stops once a segment holds the page's capped winners above every unseen score (two-column 15.3 to 8.4 ms p50, three-column 26.3 to 10.7 ms, 16 clients 1.6 to 2.8 times). A `multi_query` sweeping boost weights over one text clause scores each window once (four weights 1.31 to 1.46 times at 16 clients); BW34b bounded its scores to small blocks per opened window, released per segment, which costs 6 to 9 percent of the sweep gain but keeps memory flat at 100M rows. Boosted windows with no text match that can only tie the kth total are skipped (2.3 to 2.8 times). Answers are identical throughout.
- **v0.1.88: RM1 merged.** A restart with a large unindexed WAL backlog replayed the whole backlog into memory before building its first segment (the catch-up had no cap, though writes are bounded by `max_unindexed_bytes`). It now replays whole-entry prefixes up to that budget, publishes each through the ordinary fenced path, and releases it: on full NQ with all 2,681,468 rows unindexed, the peak falls from 20.8 GB to 4.3 GB (2.2 GB under an 8 GB cgroup), indexing finishes in 152 to 156 s instead of 196 s, and a `kill -9` between prefixes loses nothing. RM1b boxed the new catch-up future after the merge gate caught it overflowing the default test stack. G31 found why warm graphs never stay beside a delta tier: the cost model charged only the query thread, so IVF searches on blocking workers looked nearly free.
- **v0.1.87: BW33, TF1, and RA1 merged.** Attribute-boosted BM25 stays on the window path when some rows lack the attribute (181 to 325 ms down to 18 to 32 ms warm), and segments share the running kth total (39.5 percent of candidate windows opened instead of 59.2, up to 2.07 times at 1 client). Text segment format 8 drops checksums the bundle CRC already covers, FST padding, and explicit short-term offsets: 20 percent smaller text segments and 24 percent fewer cold dictionary bytes, identical answers (older binaries refuse format 8). A restarted server adopts a recluster build that finished uploading instead of rebuilding it (3.7 s against 33.2 s on 600K NQ rows), with GC holding the adopted objects until the install is decided; an independent review found four issues before merge, all fixed. G30 found that a 5 percent rewrite drops warm NQ to 0.40 times because the delta tier never keeps a graph (G31 is on it), and RM1 found that a restart with a large unindexed backlog replays it all before indexing (20.1 GB on full NQ).
- **v0.1.86: BW32 merged.** `Sum(BM25, weight * attribute)` over a non-filterable numeric attribute spent 97 percent of its time projecting the attribute column for every allowed row. Each segment now caches the column (8.06 MB per million rows per attribute, charged to the read cache and capped at an eighth of it), and per-window attribute maxima let the walk open only the text windows that can still reach the kth total. 1M MS MARCO: 175 to 195 ms down to 10 to 25 ms warm at 1 client (7.4 to 19.2 times), 9.9 to 20.7 times at 16 clients, 3.3 to 4.3 times cold; identical ordered IDs and score bits on 4,800 queries.
- **v0.1.85: RR9 and G28 merged.** Recluster's second assignment scores each leaf's rows against its 80 nearest leaves (NQ install 163 to 128 s, 1.27 times, recall within 0.0003). On the warm graph, an ID filter's per-segment masks come from one cached lookup (a scattered 1 percent ID-range filter 6.3 times, 50 percent 5.1 times), and ordinary string IDs stay on the graph path through a packed table (2.5 times at `top_k` 10, 6.6 times at 100). C44, C45, and C46 measured S3's cold latency floor: small objects, whole-segment packs, and priming reads do not shorten a cold wave enough to pay.
- **v0.1.84: G27 merged.** A filter that keeps more than one row in eight used to send warm queries to IVF; the warm graph now walks once with a beam widened for the filter, filters its exact-scored candidates, and falls back to IVF when fewer than `top_k` survive. On BEIR NQ on the M4, a 50 percent filter rises from 1,135 to 3,095 q/s and a 20 percent filter from 508 to 1,226, at recall above IVF's.
- **v0.1.83: C42 and BW30 merged.** A cold BM25 search's first posting read covers every window within 0.3 of the segment's best bound, so most queries skip the refinement wave: on a million MS MARCO passages on S3, cold p50 144 to 114 ms (1.26 times), 40 percent fewer GETs, identical results. `limit.per` over several scalar columns groups by a tuple of integer codes (about 5 times), and over one BM25 clause it searches only until every group is full (4 to 6 times less CPU), with identical results.
- **v0.1.82: C40 and T2 merged.** Cold leaf scans read exact byte ranges with a 64 KiB merge gap, cached per range, instead of 256 KiB blocks: on 10M rows on S3 a 7.9 percent filter reads 802 MB instead of 1,106 MB and runs 1.18 times faster cold, with identical results and no slower warm repeats. T2 found the root causes of four load-sensitive test failures (`docs/testing.md`). C41: cold BM25 is four serial S3 reads at a 23 ms floor, and a text hint cannot remove one (killed).
- **v0.1.81: G26 merged.** The warm graph's paired recall check accepted the lowest effort on the sign of a 128-query mean (interval about plus or minus 0.022), so on BEIR NQ the graph served recall@10 of 0.943 to 0.949 against IVF's 0.961, below decision 29's requirement. A trial is now accepted only on a positive lower bound or a full 512-query window: the graph settles at `ef` 125, recall 0.965, about 18,400 q/s at `top_k` 10 on the M4, and promotion takes about 19 minutes instead of 2. The graph also serves `top_k` plus `offset` up to 256 (4.4 to 7.9 times IVF at higher recall).

## 2026-11-27

- **v0.1.80: BW29 merged.** BM25 with `limit.per` groups rows by each segment's integer codes for low-cardinality columns instead of building a JSON key per candidate (4.3 to 5 times faster, warm and cold), and `ContainsAllTokens` and `ContainsTokenSequence` filters start from the first token's postings instead of a bitmap over every row (2 to 2.5 times and 1.6 times with BM25). Identical results. A filter fused into the BM25 search was slower and was not kept.
- **v0.1.79: C38 merged.** Cold filtered vector queries read the slabs' row maps beside the directory, and translate filtered rows into tier rows and count matches per cluster in parallel: on 10M rows on S3, `text_length` 1.20x and a 7.9 percent filter 1.07x at p50, identical results, equal bytes. The rest of the filtered scan is bandwidth-bound (about 956 MB, from about 18 times more probed leaves), which Round C39 is measuring.
- **v0.1.78: BW28, G23, and C36 merged.** BW28: scalar-boost streams, `Dist(BM25)` from both ends, and an ordinal scorer close the last BM25 shapes that scored every row (104 to 678 times faster; peak memory 1.8 GB at 16 clients). G23: a local store answers `head` with a `stat` instead of tokio's blocking pool (an 18 percent yield spin), and metric handles are resolved once: warm `top_k` 10 1.22x and `top_k` 100 1.15x on the M4, identical rows. C36: no live-set GET for never-deleted segments, and the live read overlaps every filter's reads (6 to 7 percent fewer GETs on cold filtered queries). Also: C35 and C37 (killed offline) showed exact cold queries cannot skip the rerank wave.
- **v0.1.77: BW27 merged.** `ContainsAllTokens` and `ContainsAnyToken` on `word_v3` and `word_v4` scanned each segment's whole term dictionary per query; a resident per-segment subword index for punctuated terms (29 MB per 1M rows, charged to the cache) makes them 16 to 55 times faster, identical results, no format change. Also removes a private hostname from the Round G22 notes.
- **v0.1.76: DF2 merged.** A write group that is only a `delete_by_filter` commits the validated ID set directly, found again on every retry, and loads no rows (10 percent of 1M rows: 948 -> 107 ms, 8.9x, RSS 704 -> 95 MB). `patch_by_filter` keeps each match's segment and row ordinal and hydrates directly in parallel chunks (10 percent: 1.9x). Results identical.
- **v0.1.75: BW26 merged.** One monotone expression evaluator with strict bounds (grown from `sum_text.rs`) puts constants, nested `Sum`/`Max`/`Product`/`Saturate`, recency and popularity boosts, a third predicate, and `Decay(BM25)` on the list paths: 113 to 595 times faster at 16 clients on 12 of 14 shapes that scored every row, exact. Still on the all-rows path: a boost that dominates the text, `Dist(BM25)`, a bare `Attribute`, and `limit.per`. Also: C34 (the cold rerank tail is S3 first-read latency; hedging cannot fix it), G22 (the warm wall is compute, not contention), and a fix for a load-sensitive storage metrics test (the connection warmer no longer holds the store).
- **v0.1.74: C33, BW25, and G21 merged.** C33: remote streamed scans start single-flight reads of the nearest leaves while the WAL tail is checked; 10M cold unfiltered `top_k` 10 p50 258.7 -> 209.4 ms on S3 (1.24x), exact. BW25: `Saturate` of BM25 and weighted predicate bonuses take the list paths (57 to 215x for bonuses, 12 to 15x for `Saturate`, about 6x for `Saturate` inside `Sum`). G21: the typed ID path serves canonical UUID IDs from a 16-byte resident table (3.68x at `top_k` 100) and engines with disk staging.
- **v0.1.73: C32 merged (and G20's driver).** `id In` lists resolve through the sorted-ID seek with shared probe and region reads, planned against the dictionary's bytes. 10M cold p50: 4 IDs 3.66 -> 0.42 s, 32 IDs 11.3 -> 0.59 s, 256 random IDs 68.1 -> 1.01 s, all exact. G20 (no engine change): a native load driver (`examples/native_drive.rs`) is now the M4 benchmark driver; the Python clients were not the ceiling, and on the native driver blowfish leads Qdrant 1.20.0 by 1.97x at `top_k` 10 and 2.46x at `top_k` 100.
- **v0.1.72: DF1 merged.** `delete_by_filter` and `patch_by_filter` resolve their candidate IDs with the query engine's filter evaluation (indexes, live-row masks, and the WAL tail) plus every row an earlier write in the group names, and load only those rows; the full scan stays only as a fallback when a filter cannot be resolved. 1M rows with 128-d vectors, 0.1 percent selectivity: delete 4,451 -> 175 ms and 2.50 GB -> 166 MB peak RSS; patch 4,650 -> 233 ms and 2.51 GB -> 173 MB.
- **v0.1.71: G19 and BW24 merged.** G19: the typed ID-only path merges an unindexed tail and shadowed rows through the shared tail scorer, which now screens rows with an eight-bit dot product and a certified bound; under 50 writes/s on the M4 that is 2.0 to 2.4x v0.1.68, with no missed read-your-writes probe in 1,320. The general path validates without a second evaluation and allocates no cache or WAL keys (1.05x). BW24: constant positive `Product` weights on BM25 clauses keep the `Max` and `Sum` list paths (115 to 1,030x), and `Max` shares score floors across segments and skips tie widening on segments whose validated ID order is row order (about 4x at 16 clients); `Sum` fell back 0 percent of the time on MS MARCO.
- **v0.1.70: BW23 merged.** `Sum` of plain BM25 clauses takes each clause's top N per segment (N = max(64, k + offset), growing 4x to 4,096), scores their union exactly, and accepts only when the kth union score beats the sum of the clauses' Nth scores (WAL tail included), else falls back to the full scorer; only winners are hydrated. 1M MS MARCO: two-clause 1.30 -> 147 q/s at 16 clients, three-clause 0.81 -> about 50; identical IDs and score bits. The warm_graph tests no longer read the host cgroup, so they pass on a busy machine.
- **v0.1.69: BW22 merged.** `Max` of plain BM25 clauses returns each clause's top `k + offset` per segment (cutoff ties widened) instead of scoring and hydrating every allowed row. 1M MS MARCO: two-clause `Max` 1.39 -> 675 q/s at 16 clients, three-clause 1.02 -> 497; identical IDs and score bits on 700 queries. `Sum` still scores every row (BW23).
- **v0.1.68: G18 merged.** Plain ID-only vector queries that the warm graph serves go from graph hits straight to response bytes (`Engine::query_ids`), with no `Document`, request clone, or second result pass; anything else declines to the general path, and a test compares whole response bodies. M4 NQ 16 clients: top_k 10 12,271 -> 17,266 q/s (602 -> 393 us CPU per query), top_k 100 4,994 -> 8,088; vs Qdrant 1.20.0 at matched recall 2.01x and 2.26x.
- **v0.1.67: C31 merged.** The cold ID-range seek reads a few block-first IDs and the last block in one wave, then the bracketing region as one coalesced range, overlapped with the live-row load. 10M cold `id < 1000` p50 405 -> 320 ms (1.27x), 145 -> 110 MB per query, GETs +6%; identical results.
- **v0.1.66: G17 and CS1 merged.** G17: strong queries share one WAL-next probe (a query joins only a probe that starts after it arrived), lineage placements and tier masks are memoized per segment list, and there is no getentropy per query. M4 NQ 16 clients: top_k 10 9,442 -> 12,090 q/s (896 -> 537 us CPU per query), top_k 100 4,692 -> 5,315; vs Qdrant 1.39x and 1.53x. CS1: compaction of tier-owned rows skips vector rehydration and throwaway ANN builds (10M: 956 -> 98 s, 59 -> 1.1 GB read); larger segments were rejected (cold ID 1.31x slower; SPEC 31).
- **v0.1.65: G15b merged.** The filtered screen splits into chunks over the query pool under the IVF probes' `fan_out` rule (a forced split lost 16-client throughput). One client at 10%: 291 vs IVF 145 q/s (hash), 359 vs 154 (id); the one-client crossover moves from ~7% to ~20%, so the cutoff returns to 1 in 8. 16 clients unchanged. Also fixed a test flaky since G16: the deep-page graph check now allows the approximate walk (first ten exact, deep pages >= 95% overlap, ordered, no repeats).
- **v0.1.64: G16 merged.** One-bit neighbor screen in warm graph navigation (Hamming <= mean of the beam's 8 worst + sqrt(bits)/2); about 35% of SQ8 reads remain. M4 NQ 16 clients: top_k 10 9,430 -> 10,248 q/s, top_k 100 4,630 -> 4,870; vs Qdrant 1.20 1.29x and 1.36x at matched recall. About 380 of 733 us of server CPU per query is outside the graph (Round G17 next).
- **v0.1.63: C30 merged.** Bulk Roaring construction from sorted rows (one private `Membership::from_sorted_rows`), streaming BFR1 decode into it. c7gn.4xlarge, repaired 10M fixture: 16 clients length 1.64x, title 1.26x; 80 cold pairs each, all p50 ratios 0.95-0.99. The C29 id delay was not reproduced on c7gn (likely c7gd network shaping). BC1 killed at profile (cold BM25 metadata already overlaps).
- **v0.1.62: G15 merged.** Filtered queries up to 1 in 16 of the graph's rows screen its resident one-bit codes (Hamming histogram cutoff), rescore 5,000 + 100k with SQ8, rerank exactly. c7g.4xlarge NQ, 16 clients, recall 1.000: hash 2% 323 -> 2,577 q/s, 5% 244 -> 1,872. The rule was lowered from G15's 1 in 8 to 1 in 16 at merge because one client was 1.4x slower than IVF at 10% (single-core scan). The one-bit codes are now charged in the build peak and the retained bytes. Next: split the screen across cores (G15b) to lift the one-client crossover.
- **v0.1.61: TL1 merged.** Prepared tail vectors (validity, zero flag, norm in kernel order) and a per-snapshot prepared block; one dot per tail row per query, bit-identical. c7g.4xlarge NQ, 50 upserts/s, indexer off: top_k 10 2,730 -> 4,760 q/s, top_k 100 992 -> 2,046; indexer on within noise. Remaining tail cost is the dot over 4 KB per row (f16 storage is the next lever). C29 recorded (tests and docs only; the global row-location format was rejected).
- **v0.1.60: G13 merged (via M13).** `ann::graph_mask` hides tail-shadowed rows from the warm graph's shortlist (per snapshot, incremental, single-flight), so `graph_k == k`; the G14 filtered scan takes the same mask. c7g.4xlarge NQ, 50 upserts/s, 16 clients: top_k 100 494 (IVF) -> 1,038 q/s on the graph, top_k 10 unchanged 2,825. Next bound: tail scoring (`merge_tail`) is ~80% of CPU under writes (Round T1).

## 2026-11-26

- **v0.1.59: GM1 merged.** The warm graph admits at 8 GiB (reservation = measured construction peak + 1/16, reclaimable page cache excluded, ID table charged). M4 Lima 8 GiB NQ: built in 399 s, peak anon 4.21 GiB, 16 clients 7,899 q/s (IVF was 2,702; MEM2 Qdrant 6,023). 6 GiB still refuses. Open: clean Qdrant re-run at 8 GiB; foreground q/s during a build.
- **v0.1.58: G14 merged.** Filtered vector queries leaving at most 1/64 of the graph's rows scan the resident SQ8 codes plus exact rerank instead of IVF: 16 clients on NQ, hash 0.5% 502 -> 3,350 q/s, 1% 388 -> 1,966, id 1% 714 -> 2,920, recall 1.000. Above 1/64 IVF answers (they tie near 8%). Open: Qdrant filtered comparison; filtered-only namespaces never build a graph.
- **v0.1.57: C28 merged.** Cold 10M filtered ANN p50: id<1000 6,177 -> 397 ms (15.6x), length 1,669 -> 843 (1.98x), title 1,867 -> 1,369 (1.36x), empty 803 -> 202 (3.97x), identical results; 16-client filtered q/s and unfiltered latency within noise. Gaps: title still reads 1.65 GB (needs per-leaf bounds or direct code streaming), nonempty filters still load every membership map.
- **v0.1.56: G12 merged.** Resident row-to-ID table for ID-only graph queries, graph queries up to 100 rows inline, include_attributes:false reads nothing. M4 NQ 16 clients: top_k 100 2,733 -> 4,627 q/s, top_k 10 8,512 -> 9,796; vs Qdrant 1.20 at matched recall, ahead at both (k100 4,511 vs ~3,491; k10 9,776 vs ~8,566). Next: GM1 (graph under an 8 GiB cap), G13 (graph under writes), C28.
- **v0.1.55: GB1, IN1, and C27 merged.** GB1 warm graph build 3.6x faster on the M4 (17.2 -> 4.8 min, promoted 46.5 -> 25 min), serving equal or better. IN1: removal accounting stops reading covered vectors. C27: quiet writable namespaces publish missing slab row maps without writes; repaired 10M cold filtered p50 title 2,014 ms, length 1,837, id<1000 6,697, empty 841, unfiltered 313. Next: C28 (id mask, filtered streaming), G12 (top_k 100).
- **C26 cold filtered ANN profile (merged, no release).** On the retained 10M fixture (served read-only, so its slab row maps were never published), every cold filtered query rebuilds memberships from 1.64 GB of slabs (2.4-2.8 s), even for an empty filter. The proposed overlap fixes are worth under 30%. With published maps a small namespace answers in 82-230 ms. Stage tracing kept. C27 measures the repaired 10M baseline.
- **G11 Qdrant head to head on the M4 (merged).** NQ, 16 clients, ordinary promotion: top_k 10 blowfish 8,417 q/s vs Qdrant ~7,740 at matched recall (p99 4.7 vs 6.6 ms), blowfish ahead; top_k 100 Qdrant ahead (~3,625 vs 2,200-2,750). Fixed: graph stopped serving when top_k mix changed (cost saving now a ratio on calibration blocks). Next: G12 top_k 100.
- **C25 256 KiB cache blocks (merged).** 1 MiB blocks fetched 205 MB for 42 MB per cold 10M query. 256 KiB x 32 coalescing: 16-client pure-S3 17.3 -> 25.6 q/s (1.48x), CPU/query 335 -> 224 ms, p90 1,267 -> 823 ms; single client p50 1.21x. 64 KiB was faster cold (2.1x) but +14% warm CPU and 4x disk-tier files.
- **G10 union-truth graph calibration (merged).** Samples use exact top-k of graph + IVF + IVF 2x probes; 1-in-16 exhaustive audit; separate clocks. M4 NQ ordinary heat: promoted at 32 min (calibration 4.5 min) vs ~107 h estimated on v0.1.51. top_k 10 8,106 q/s (recall 0.9552), top_k 100 2,799 q/s (0.9533). Remaining time to promote is the heat gate and the 17-minute build (GB1).
- **C24/C24b sibling hedging (merged).** Hedge a read once 70% of reads started within 50 ms finished and it outlasts them, any size; lock-free 10 ms slot ring (review caught C24's O(n) mutex verdict: 16-client 17.3 -> 14.0 q/s; C24b back to 17.3). Pure-S3 cold p90 1.32x IDs / 1.34x attrs; CPU/query +6%; hedge_budget default 0.15.
- **G8/G9 graph top_k 100 and promotion fix (merged).** Graph serves k+offset <= 100 (beam max(cal, 2.56k), shortlist 1.5k); M4 NQ top_k 100 883 -> 2,806 q/s, recall@100 0.9523 -> 0.9530. Promotion cost test now compares graph and IVF at steady state (busy servers never promoted before). Calibration speed is G10.
- **W9/W9b speculative WAL body reads (merged).** Bodies from the payload listing start during slot confirmation; accepted only on exact payload key and size; permits held until consumed (W9b fixed a review finding that released them at GET end). Concurrency 8 -> 16, same byte budget. 32 x 150 KB cold 1.28x vs v0.1.47; short tails unchanged.
- **C23 cold staged attribute hydration (merged).** Exact-size column reads, IDs from the staged map, one early exact top-k prefix instead of 3k speculative rows, concurrent winner hydration. 10M staged attrs 92.7/128.3 -> 66.5/93.9 ms (1.39x/1.37x) on production 1 MiB blocks; C21's 4 KB harness config 1.05x (its 1.3x target unmet). Pure-S3 IDs neutral (16-process control).
- **W8 WAL tail discovery by listing (merged).** One LIST (concurrent with the second probe wave) plus one read wave replaces waves 3-5; conditional reads still fence the tail. 32 external payloads 325 -> 255 ms cold (1.27x); 32 inline 1.5x; short tails unchanged.
- **BW20 warm BM25 scoring loop (merged).** Stack candidate mask, lazy window order, touched-row bounds: 1.23x warm 16-client, 1.10x one client, exact. The merge gate caught a last-lane bound overflow in debug builds (release wrapped harmlessly); fixed at merge. The compact saturation table was bit-identical but 0.8% slower and was dropped.
- **D4b/D4c one copy of every vector (merged, bucket generation 6).** Covered segments' ANN objects retired in a fenced publication; locator, filtered tier ANN with resident slab row maps, tier-aware maintenance, copy pins, restore-before-drop. NQ settled 16.91 -> 8.30 GB with identical results; 10M filtered cold 1.27-1.44x faster. Independent review findings (branch row maps in the source prefix, legacy wedge, fallbacks) fixed in D4c and re-reviewed. Issue #3's disk target met.
- **W6/W7 concurrent WAL payload fetch (merged).** Cold strong query with 32 external payloads 1,033 -> about 300 ms (3.2x); in flight bounded by 8 payloads and 64 MiB stored bytes (commit records carry `payload_bytes`; old records fetch serially). Peak RSS at 8 x 64 MiB 720 -> 397 MiB.
- **WC1/WC2 warm exact-vector cache (merged).** A top_k 100 pass flooded the sparse tier's exact cache (2.77M inserts, 1.80M evictions) and TinyLFU kept those rows. Bulk queries (k at least 4x the recent median, or a shortlist over 1/512 of the budget) now fill only free space in one shared budget. Issue #3 protocol: 592-601 -> 1,112-1,148 q/s; pure top_k 100 1.3x; memory-neutral.
- **BW18 (not merged), BW19 (killed).** Cold phrase waves 1.04-1.15x; warm BM25 shared-state costs about 3% of CPU.

## 2026-11-25

- **T9 legacy spill sweep (merged).** Startup deletes loose spill files from older releases once idle for an hour; locked per-process spill directories were already on main.

- **T8 BF16 kernel pinning (merged).** NumKong's SME matrix kernel overwrote partial tiles on the M4 (observed error 145.8x the bound); recluster now pins reviewed kernels and excludes SME and AMX. BF16 subnormals flushed explicitly. Full suite passes on x86, the M4, and Graviton.
- **I3 issue #3 re-measure (docs).** v0.1.39 on BEIR NQ: 16 clients 512 q/s, warm p99 10.7 to 16.4 ms, recall 0.962, disk 14.18 GB settled (not met: vectors stored twice). Follow-ups D4b, WC1, and T9.
- **BW17 (negative).** Phrase shortlist holds 10 matches for only 24 to 27% of queries.

- **T7 query cancellation (merged).** `run_io` aborts a plan's I/O continuation when its caller is dropped, for every caller; C21's separate cancellable helper and flag are removed (one way). Warm A/B within noise.
- **BW16 (negative).** Ideal precomputed shadow masks under 1,000 upserts/s give only 1.15x BM25 p50.

- **C21 speculative staged cold search (merged).** Routing, local scan, and rerank run on the stage's confirmed checkpoint while the manifest and WAL checks are in flight; accepted only if generation, indexed-through, and final WAL sequence agree, else the confirmed path reruns. 10M staged IDs-only, 200 groups: p50/p90 52.69/61.82 -> 32.13/35.92 ms (p90 ratio CI 0.516-0.613), 3,200 replies identical; pure-S3 ABBA flat. Since C18 this morning, 10M staged cold p90 went 103.4 -> 35.9 ms.
- **G7, BW14, BW15 (negative).** Padding SQ8 graph rows: 0.92-0.99x. BM25 bound caches do not churn once warm. One 1M-row text segment: 1-client 0.52x, so segment fan-out stays.

- **C20 cold staged path (merged).** WAL tail checks overlap the manifest GET using the stage-persisted indexed-through sequence (kept only if the manifest confirms it); cold fully staged final-rerank reads run on bounded workers. 10M staged IDs-only, 200 groups: p50/p90 54.8/73.0 -> 49.7/67.3 ms (first run 58.4/83.9 -> 49.6/58.6), rerank p90 9.62 -> 2.64 ms, one GET wave instead of two, identical; pure-S3 ABBA flat (p90 CI 0.906-1.091).
- **G6 (negative).** A synchronous resident-graph fast path left warm M4 throughput within about 1%; kept on branch `g6-sync-path`.

- **RR8 recluster spill skips dead rows (merged).** The copy pass wrote deleted rows into the spill; it now packs only live rows with global row IDs preserved. 30% dead: spill bytes 70% of baseline, slab digest identical.

- **C18 lossless exponent codec for staged exact vectors (merged, with C18b).** 15-bit packing per 16 KiB block when the high f16 exponent bit is clear, raw otherwise; physical block ends, CRCs over stored bytes, stage identity `ann-staging-v3`; writer-side prestaging encodes too; XFS preallocation trimmed; `include_attributes: ["id"]` uses staged row IDs. 10M, c7gd.4xlarge, 200 cold pairs: full coverage 10M vectors in 19.50 GiB (control 9.50M), IDs-only p50/p90 57.8/103.4 -> 57.5/88.5 ms, 4.90 -> 3 GETs per query, identical, recall 0.9700; pure S3 flat.
- **C19 (killed).** RaBitQ sign bits are incompressible: best 127.84 B/row of 128 on 100M samples; the per-dimension entropy bound is 126.67.

- **C17 writer-side local prestaging (merged).** recluster writes each slab's stageable ranges to the local stage during upload; the manifest commit activates them, and failures, cancellations, and crashes discard them. 10M on c7gd.4xlarge, paired: codes usable 87.4 -> 2.3 s (38x), fully staged 88.1 -> 3.0 s (29x), recluster 498.4 -> 497.5 s, 5,023 replies identical. `BF_PRESTAGE=0` is the benchmark control.

- **BW13 filtered BM25 (merged).** Direct scoring of allowed rows for sparse, scattered masks (<= 1/4 of rows, < 24 allowed per touched window); `filter_live` cache key no longer serializes the whole Segment (19% of filtered-query CPU). 1M MS MARCO, c7g.4xlarge A/B/B/A, 16 clients: random 0.5% 823 -> 4,153 q/s (5.0x), contiguous 0.5% 4,981 -> 8,621 (1.73x), random 10% 1,169 -> 1,660 (1.42x), contiguous 10% 4,059 -> 6,230 (1.54x), unfiltered 2,475 -> 2,463. Bit-identical.

- **C13/C14 S3 latency diagnosis (merged; warmer 15 s).** 16 KiB range-GET latency is S3-side and follows the total span of a wave's reads, not the client (object_store, raw hyper, 16-IP spread, boto3 all ~100 ms) or object size (16 MiB to 1.5 GB alike): within ~1 GiB 25-50 ms, over 2-4 GiB or more 80-100 ms. Lead for C16: cluster-local placement of exact vectors. Warmer refresh 45 -> 15 s.

- **BW11 dense-term frequency arrays (merged).** A term dense in a segment earns a byte-per-row TF array (overflow table for >= 255) on its second use, 32 per reader, within the BW9 memo pool and charged through the memo hook; exact per-window (tf, length) frontiers. c7g.4xlarge A/B/B/A: warm 16 clients 1,947 -> 2,465 q/s (1.27x), 1 client 776 -> 875 (1.12x), cold first query 231 -> 200 ms median, restart 82 vs 83 ms, steady-write p50 equal. Frozen 4,000-query check and 144,000 warm replies bit-identical. Prototype was BW10 (both advisors proposed it).

- **BW9 honest BM25 memo accounting (merged).** `resident_bytes()` charged a flat `MEMO_POSTING_BYTES * 4` per reader; now `DecodedCache::recharge` charges actual memo bytes, and memo pools are 1/32 of the general budget (8-64 MiB). At a 64 MiB memo the old charge caused 16,087 reader evictions per 4,000 queries (memo hit 4%); now 0 (hit 97.6%). Warm 1M MS MARCO, c7g.4xlarge A/B/B/A: 16 clients 1,433 -> 1,966 q/s (1.37x), 1 client 645 -> 797 (1.24x), p90 -27%/-37%. Bit-identical; writes not slower. Essential-first decode killed (cold blocks_read -7.7%).

- **W4 ingest (merged).** Exact BF16 matrix screening in segment-build k-means (byte-identical blobs; build 2.2x at 100K), WAL encoding 2 (lossless f16 packing for f16 vectors; WAL bytes -29%, compress 316 -> 65 ms per group), and vector normalization without a JSON number per element (100 -> 41 ms per group). Full NQ load on one c7gd.2xlarge: 17,357 -> 24,489 rows/s (1.41x), write p90 1,150 -> 892 ms, server CPU 724 -> 338 CPU-s, zero backpressure retries. Bucket format 5 (fenced; one-way per SPEC 25).

- **C9 packed staging companions (merged).** One local pack per tier for docs directories and row-to-ID maps, identity-checked whole-object GETs, and two-phase publication (codes first). 100M: codes usable 154.5 -> 79.1 s, fully ready 88.5 s (78-97 s run to run), staged descriptors 4,217 -> 325. Live queries during staging equal; identical results. Steady p50 10M +1.1%, 100M +3.2% (edge of noise, one repetition).

- **G5 warm graph navigation (merged).** Cached norms, bitset plus contiguous beam, four-accumulator ARM int8 dot (567 -> 275 instructions per dot), neighbor-code prefetch (160 -> 55 ns per dot), dense locations, `/status` hot_graphs. M4 production binary, matched recall 0.944: 8,720 vs Qdrant 8,407 q/s (+3.7%), +9-11% over main controls, 2.65M vs 1.96M instr/q (G4 3.57M). RSS ~4.4 GB vs Qdrant ~5.6 GB. Untried: graph-walk packing, progressive precision.

- **BW6 per-window posting offsets (merged).** Decoded posting blocks carry a per-window offset table (no per-window binary search), offset-keyed maps use a cheap hasher, and the span cache is compact. 1M MS MARCO, paired A/B/B/A on one c7g.4xlarge: 16 clients 1,100 -> 1,258 q/s (1.14x), p50 12.2 -> 10.9 ms; 1 client 531 -> 582 q/s, p50 1.29 -> 1.24 ms. Bit-identical; the frozen 4,000-query check passes. BW4 and BW5 (docs only) showed global window scheduling and setup cuts were not material.

- **C8 staged hydration companions (merged).** Stages hold covered segments' docs.bfc directories and an 8 B/row row-to-ID map (numeric IDs), admitted before exact vectors under the same cap and records (`FileRecord.base`/`source`, serde-default). 10M cold IDs-only p50 126.9 -> 58.0 ms (2.19x; repeat 2.25x), GETs 37.9 -> 4.5; title/text 139.6 -> 101.6 ms; 100M IDs-only 396.4 -> 309.4 ms. +92 MB at 10M. 100M first staging 92 -> 172 s; ~3,900 of 4,096 descriptor budget. Identical results; restart adoption unchanged.

- **T5 deterministic load-sensitive tests (merged).** The cold-ANN directory test uses explicit read-round barriers (a release channel prevents hangs) instead of a 50 ms quiet window; recall-sampler, hedge, and recluster-shutdown tests check state instead of sleeping. 20 loaded repetitions (140 executions, four CPU hogs) all passed. Remaining quiet-window tests in read_cache.rs are listed in the T5 report.

- **C7 staged exact vectors and a shared staging pool (merged).** Whole exact-vector objects are staged when they fit the existing cap (codes first); one bounded 4-range pool across slabs. Original 10M (2x200 pairs): p50 162.7/151.1 -> 125.1/121.6 ms (1.27x pooled), p90 -30%, GETs 107 -> 40; 9.5M of 10M rows staged. First staging 131/139 -> 68/62 s (10M), 128/124 -> 73/73 s (100M) with live queries unchanged. 100M covers 1.1% of rows (cap-limited). Identical results.

- **BW3 BM25 under writes (merged).** Captured cache handles, query-local immutable WAL summaries, and bounded parallel tail gathering on the query CPU pool. 1M MS MARCO at 1,000 text upserts/s: p50 31.4 -> 22.0 ms (1.43x), p90 44.0 -> 34.0 ms; warm +0.3%; write service +1.3%/+0.8% p50/p90; 4,000 frozen queries bit-identical. Parallel shadow correction killed (+10.6% write p90).

- **P2 profile-guided builds by default (merged).** Dockerfile and `scripts/pgo-build.sh` train on a 16K synthetic loopback workload (`crates/blowfish/examples/pgo_train.rs`, ~72 s native, 80-126 s in Docker) with content-hashed profiles and a pinned compiler. vs plain on 8 Graviton cores: warm +4.7%, filtered +98.5%, BM25 +16.0%, durable writes +3.5%; 85-101% of a fresh full-NQ profile; identical responses. bf-models links cpp-httplib and its TLS deps for instrumented local-models builds. Both architectures' images and real model smokes pass.

- **C6 staged ANN files survive restarts (merged).** ann-staging-v2 with SHA-256 completion records binding manifest tier, object identities (ETags/versions), lengths, and CRC tables; atomic fsynced publication; startup removes partials and validates against the manifest, WAL deletions, and parallel HEADs. After restart, original 100M: adopt p50 412 ms vs restage 789 ms (steady 434), time-to-fast 0.96 s vs 118 s; 10M 0.61 s vs 9.2 s. 600 adopted queries with zero tier GETs, identical results, fixed footprint.

- **W3 byte-bounded WAL groups (merged).** A 32 MiB estimated-document-byte budget per group (FIFO collector, existing flight-depth limit applied before backlog consumption). Full NQ, four clients: write p90 2,067/2,125 -> 1,125/1,079 ms (-46%); throughput 16,652/17,148 vs. 16,741 rows/s control. Compression p90 640 -> 330 ms, preparation 255 -> 130 ms. Offload and parallel preparation screened and removed (their gains were within run-to-run variance).

## 2026-11-24

- **C5 cold critical path (merged).** Reused staged-file handles with merged positional reads (CRC checks kept), I/O advice overlapped with the WAL check, four-leaf batches, and bounded speculation for fully staged scans. Original staged layouts, cache and page-cache evicted per query: 10M (200 pairs) p50 200.4 -> 182.8 ms, GETs -14%; 100M (60 pairs) p50 443.4 -> 364.9 ms, p90 523 -> 468, GETs -17%; identical IDs and distances. Fresh-layout 10M 170.5 -> 151.7 ms.

- **L1 durable local writes (merged).** Writable `file://` stores always enable object_store's file and directory fsync, persist the configured root and parent chains, and sync recovered identical writes before success. NVMe full-NQ load: -0.8% and -1.6% throughput across two pairs; 2,000 sequential one-row writes p50 0.67 -> 0.81 ms. SIGKILL/restart counts exact; strace-verified syncs. S3 unchanged.

- **G4 automatic warm graphs (merged).** One bounded whole-tier SQ8 Vamana constructor (two idle-priority workers), heat-based admission with process-wide memory and disk reservations, paired recall monitoring that picks the serving effort, bounded warm cost blocks for CPU payback, eviction, and full IVF fallback; no setting, import, or promotion control. Final M4 (one binary, fresh self-built graphs, three paired HTTP repetitions): 0.957474 recall 8,133 vs. Qdrant 8,183 q/s (-0.6%); 0.95156 vs. 0.95119 recall 8,558 vs. 8,907 q/s (-3.9%); IVF baselines 2,940 and 3,502 q/s. Memory 4.44 GB vs. Qdrant 5.68 GB; ~3.57M vs. 2.04M instructions/query (G5 target). Build 1,027 s on M4 (4.1% foreground loss) and 1,884 s on 8-core EC2 (1.6%, cgroup peak 9.0 GB). Cold ABBA identical. SPEC decision 29.

- **P1 profile-guided builds (merged, recipe only).** Atomic-counter mixed-workload PGO: 8-core full-NQ warm HTTP 2,339 -> 2,464 q/s (+5.35%), filtered +105%, BM25 +16%, serial writes +4%, simulated-cold p50 -1.8%; L1I refills -30%, front-end stalls -32%; 828,480 responses identical. Vector-only training slows writes 1.4%; BOLT on top is negative (-0.75% warm, BM25 -5.4%). Recipe: scripts/pgo-build.sh and docs/pgo.md. Release and Docker builds do not use it yet.

- **H1 HTTP wrapper study (merged, negative).** HTTP-minus-native CPU on full NQ is about 384 us/query, mostly front-end bound: L1I refills ~20,600 vs ~1,600 native, front-end stalls ~396K vs ~52K cycles; kernel ~60-70 us (per-task perf counting itself adds ~100 us system time, so use CPU-wide counters). Disproven or neutral: serde flatten buffering (absent), codec bypass (+0.7%), borrowed slabs, single-pass ANN at full NQ, cold error outlining (-0.3%), fat LTO with one codegen unit (+1.25%), and a dedicated HTTP core (7-core native bound below current HTTP). Tooling: process user/system CPU fields and CPU-wide profiling in the native and HTTP benches; method in crates/blowfish/benches/http-wrapper.md. Next: P1 (profile-guided builds).

- **F1 cheaper filtered ANN (merged).** Fixed-width table chunks plus a bounded per-scan membership bitset. CPU/query main -> F1 (two reversed orders, 28 arms, 100% PMU): ID1 4.74 -> 3.90 ms, ID10 12.09 -> 8.81, ID50 19.90 -> 14.11, hash1 67.18 -> 40.33 (instructions -61%, q/s16 98.9 -> 167.7), hash10 45.78 -> 43.62, hash50 22.93 -> 17.55; unfiltered 3.48 -> 3.55 (+2.2%). 768/768 identical. Open: ID1 q/s16 -11.8% despite lower CPU (unexplained; snapshot HEAD latency suspected), hash50 pooled q/s -2.1%.

- **RR4 exact recluster speedup (merged).** BF16 screening with certified conversion and roundoff bounds plus FP32 verification of every possible winner; candidate work grouped by leaf group; coarse neighbors cached. Live NQ ABBA on 4 threads: assignment 175.8 -> 97.4 s (1.81x), ack to full tier 254.5 -> 176.9 s (1.44x), recall 0.9507/0.9606 at 48/64. Frozen replay byte-identical. 10M assignment-only 570 -> 349 s (1.63x). Drift pruning certified only 0.02% of rows (not shipped). Follow-ups: x86 AVX-512 BF16 path, idle-priority all-core assignment.

- **Q4 per-core serving (merged).** Warm compiled-tier queries run on per-core reactors; cold continuations, tier rebuilding, and background work stay on shared I/O. Final pinned-5c5fec8 matrix: 12 cells, 662,784 identical responses; full NQ +2.2/+2.3% (4 cores), +5.5/+6.2% (8), +20.9/+20.7% (16) at 48/64 probes; 10K up to +33% at 16 cores. Cold S3 replay: 160 identical pairs, median change +0.8% and -0.5% (within noise). Native matched gap still 11-12%; round H1 targets the HTTP wrapper next.

- **Local ANN staging (C4, merged from wt/c4).** After a tier is first queried, a disposable generation-keyed copy of its routing directory and vector codes is staged under `<disk_dir>/ann-staging-v1/` (budget min(20 GiB, free/4); checksummed; owner-locked directories, orphans swept at startup; S3 fallback on any failure; skipped on the local mapped backend). Final gates on m6id.16xlarge against 557fc8f, identical fresh 640-row tiers, filesystem pages evicted before each sample: 10M (200 pairs) p50/p90 324.9/451.8 -> 219.6/312.5 ms, GETs 350.7 -> 140.2, bytes 47.5 -> 5.8 MB, recall 0.968 both; 100M (60 pairs) 714.9/1,022.9 -> 399.8/508.3 ms, GETs 909.8 -> 157.4, recall 0.965 both; every ordered ID, distance, and planned-row count identical. Stage publication 13.4 s (1.6 GB) at 10M and 143.6 s (16.3 GB) at 100M. Warm NQ +4.8%/+3.7% at 48/64 probes. Killed along the way: directory codes, leaf bounds, early witnesses. Cost about $9 (cap $10).

- **BM25 concurrency (T4, merged from wt/t4).** An advisor flagged, and the code confirmed, that `bf-text` held the `saturation.maxima` mutex across the whole per-term scoring loop, and each query allocated a segment-sized `row_bounds` vector. Scoring now reads a shared bound snapshot and publishes new frame maxima afterward, and per-thread scratch is reused (cleared by touched rows). 1M MS MARCO, c7g.4xlarge, 1,000 queries, paired ABBA with a persistent Rust HTTP driver: 16-client 743.6 -> 2,134.1 q/s (2.87x), 1-client p50 2.124 -> 1.111 ms, instructions 27.2M -> 19.8M per query; lock wait 7.8 s -> 45 ms and scratch allocation 4.34 GB -> 89 MB per 1,000 queries; cold p50 +0.97%, p90 -3.55%. 12,240 responses match exhaustive IDs and score bits. Measurement note: the earlier asyncio HTTPX client was the bottleneck at 16 clients (client p50 ~29 ms vs server ~2.5 ms), so earlier multi-client BM25 q/s figures understated the server; the Rust driver is checked in under `crates/bf-text/examples/`.

- **Balanced warm slab scans (RR3, cherry-picked 91bca2d).** RR3 traced a warm p90 regression to task skew: each resident slab scan was one CPU task, and the query's largest task (64-82K rows at p90) set the tail while other workers idled. Fan-out resident non-exact scans now split into row-balanced batches (minimum 512 KiB of codes; target rows from queried rows, workers, and in-flight queries); streamed cold plans are unchanged. Largest task at p90 drops from 82,350 to 7,326 rows. BEIR NQ, main layouts (4- and 8-way loads), 200 paired samples: warm p90 -12.8 to -17.3%, real-S3 cold p90 -4.6 to -11.8%, cold medians -1 to -7% except 4/48 at +0.6% (paired bootstrap 95% CI -3.6 to +4.1%); 10,000-request throughput 854 -> 856 q/s (4 clients) and 1,477 -> 1,468 (16). All 3,452 ordered IDs identical. RR3's deterministic (canonical) assignment is not merged: its 4-client cold regression failed the cold gate.

- **Filtered ANN recall planner (D4, merged from wt/d4-plan).** The segment-directory planner's fixed three-times probe cap lost neighbors on selective distributed filters. The probe budget now scales with inverse selectivity from the membership maps, plus a witness margin; `BF_FILTER_PROBE_CAP` is removed (one way per thing). BEIR NQ, 48 probes: hash 1% recall 0.936 -> 1.0, hash 10% 0.961 -> 0.989, ID 1%/10% stay 1.0, 50% unchanged. Matched-recall cost (main at 256 probes vs planner at 48): hash 1% CPU/query 46.4 -> 64.1 ms (+38%), hash 10% 42.8 -> 39.5 ms (recall 0.994 vs 0.989), ID 10% 9.6 -> 11.3 ms (+18%, both 1.0), 50% flat. A 40,000-vector regression test checks distributed filters against exhaustive truth. Next: cut the planner's extra work on ID-local filters, where it adds CPU without recall.

- **BM25 under heavy writes another 1.65x faster** (round BW2; `docs/benchmarks.md`, "Round BW2"). Correcting
  corpus statistics for indexed rows that the WAL tail replaced or deleted was the largest remaining stage. It
  now reads indexed lengths and the exact masked postings of the query's own terms, and reuses the snapshot's
  shadow bitmap when masking hits. On 1M MS MARCO with 1,000 text-changing upserts/s: p50/p90 49.0/70.0 to
  29.7/40.8 ms (the shadow stage 22.4 to 6.3 ms p50), bit-identical on all 4,000 validation queries, write p90
  +2.6%, idle BM25 unchanged. No format change.

- **Warm queries stay compiled after compaction, and a core is kept for completions** (round Q3; `docs/benchmarks.md`,
  "Round Q3"). After a compaction that fully covered a recluster tier's segments, the tier's live mask came back as
  "everything" instead of none, which silently sent warm queries off the compiled fast path. Fixed, with a regression
  test at both leaf sizes. The query CPU pool also uses `N - 1` workers on hosts with 8 or more CPUs. Paired on 8 CPUs
  with 16 clients at 48/64 probes, identical results: after compaction +22%/+19% q/s and p90 -24%/-23%; freshly
  published +3%/+2% q/s and p90 -8%/-11%. Cold queries are unchanged; the 4-CPU shape is flat within noise.

- **Filtered queries 100x faster in throughput: immutable predicate results are cached** (from round D4). A filter's
  result over an immutable segment was recomputed for every query, and snapshot warm-up and query planning
  each did it separately. They now share one cached result keyed by the segment files, live generation, schema,
  and filter, held in a protected share of the column cache (unused bytes stay available to columns); WAL
  shadows are applied afterward. On full NQ with an ID-range filter at normal retention: warm p50 1,522 to
  12 ms, and 16-client throughput 5 to 601 q/s, with identical results.

- **Truthful index status in namespace metadata** (round MD1). Metadata always said `"index": {"status":
  "up-to-date"}`, so a client polling for indexing to finish could be told it was done while the WAL tail still
  held unindexed rows. It now reports `{"status": "updating", "unindexed_bytes": ..., "unindexed_rows": ...}`
  from counts the snapshot already holds (no new I/O or format change), and `up-to-date` once the tail is
  published. Metadata polling also refreshes the checkpoint while data is pending, so a reader sees another
  node's index publication without a new write. The official Python SDK parses both states (`compat/`).

- **BM25 under heavy writes 9.5x faster** (round BW1; `docs/benchmarks.md`, "Round BW1"). BM25 over an
  unindexed write tail recomputed full-vocabulary statistics and re-tokenized tail rows on every query. Queries
  now compute statistics for their own terms only and reuse cached per-row term counts from immutable tail
  objects (a bounded CLOCK pool taking one eighth of the decoded-cache budget). On 1M MS MARCO with 1,000
  text-changing upserts/s: p50 539 to 57 ms, p90 721 to 82 ms, with bit-identical results on 4,000 validation
  queries across four million-row snapshots and every offered write acknowledged. Idle BM25 is unchanged.

- **Memory-capped servers 1.2-3.6x faster on warm vector queries** (round MEM2; `docs/benchmarks.md`, "Round MEM2").
  Immutable local objects are now memory-mapped and share the operating system's page cache instead of being
  copied into the heap, through two views of the same pages: normal read-ahead for contiguous reads of 64 KiB or
  more, and random-access advice for small and sparse reads (plain read-ahead evicted hot pages at 2 GiB). The
  decoded cache default rises from limit/8 to limit/4 (512 MiB to 4 GiB). On the Apple M4 with NQ at recall
  0.950 and hard cgroup limits: 2 GiB 622 to 2,235 q/s, 4 GiB 1,987 to 2,305, 8 GiB 1,974 to 2,702, and 12 GiB
  1,959 to 2,592, all results identical. Disk-cold p50 falls from 1,068 to 331 ms. Qdrant measured 6,023 q/s at
  recall 0.944 in the same 8 GiB setup.

- **Coarser leaves for large tiers, chosen automatically** (round C3; `docs/benchmarks.md`, "Round C3"). Recluster
  now uses 200-row leaves below 10M live vectors and 640-row leaves at or above, and the planner maps the probe
  count to the stored layout (64 becomes 70 on 640-row leaves), with no setting. At 10M, against a fresh 200-row
  control at matched recall (0.9690 vs 0.9700), cold p50 falls from 378 to 325 ms (-13.9%), GETs from 621 to 355,
  and bytes from 58.4 to 47.6 MB per query; the build is 23.6% faster with lower peak memory. NQ keeps 200-row
  leaves and its warm speed (+0.9-1.4%). Existing tiers change on their next normal recluster. Upgraded tiers no
  longer download a redundant 5.35 MB segment-directory hint per cold query.

- **Bulk loads no longer start reclustering early** (round RR2; `docs/benchmarks.md`, "Round RR2"). Load detection
  now holds through each 429's advertised Retry-After, compaction stays deferred across those retries, and the
  quiet period starts when queued writes actually complete instead of when their batch was prepared. On full NQ
  with four clients the load takes 150 s instead of 168, with write p90 808 ms instead of 1,961. With eight
  clients, the first base covers all 2.68M rows instead of a premature 730K-row base plus a merge, and the
  index is ready in 219 s instead of 266. Single-assignment recluster (64, 96, and 112 samples per leaf) and
  coarse pre-partitioned ingest were measured and rejected. Recall across five loads of the unchanged algorithm
  varies by up to 0.0017, so layout-deterministic sampling is a follow-up.

- **Warm vector queries 17-19% faster over HTTP** (round Q2; `docs/benchmarks.md`, "Round Q2"). Warm query
  plans now run on a fixed pool of CPU workers (polled once there, handed back to the I/O path on a cache miss),
  and the engine admits twice the available CPUs in queries at once, with a floor of 8. On NQ at 8 cores:
  1,832 to 2,148 q/s at 48 probes and 1,584 to 1,886 at 64, with identical results, lower p90, and no cold
  regression. A tier whose exact vectors fit the decoded-cache budget now keeps all of them, instead of sizing
  that cache from code bytes and thrashing: a 10K-row namespace goes from 4,067 to 8,163 q/s. The measured
  per-query server overhead on a fully warm tier is about 0.9M instructions; batching leaf scans across
  concurrent queries, request coalescing, TCP_NODELAY, and CPU work on I/O workers were measured and rejected.

- **Two more exact-BM25 ideas measured and rejected** (round B6; `docs/benchmarks.md`, "Round B6"). Fagin's
  threshold algorithm with a forward term-frequency index stays exact but costs 1.58x the p90 cycles and needs
  78-100 MB of extra index on 1M passages; bitmap score bands cut posting reads 25% but add more bound work than
  they save (19.1M vs 18.2M instructions per query). No code changes; the prototypes are in commit 83c6574.

- **Cold-query layout study** (round C2; `docs/benchmarks.md`, "Round C2"). Two ideas tested on owned copies of
  the 10M and 100M namespaces. Routing data in the first response was rejected: even with the directory pages
  free, 100M cold p50 only falls from 688 to 606 ms. Leaves of 640 rows instead of 200, at 56 probes, cut 10M
  cold p50 from 387 to 301 ms (1.29x), halve GETs (658 to 326), read 25% fewer rows, and keep recall (0.9620
  vs 0.9615). That just misses the 1.30x gate, but it is better on every measure, so a follow-up round makes
  leaf size automatic. Adds an owned-copy recluster example for layout comparisons.

- **Row graphs for hot tiers: measured, not shipped yet** (round G3; `docs/benchmarks.md`, "Round G3", and
  `docs/design/hot-tier-graph.md`). An HNSW graph over a hot tier's rows, with 8-bit codes and an exact f16
  rerank of the top 30, searches NQ about 4.5x faster than IVF at equal recall in-process (EC2, 32 cores:
  44,610 vs 9,992 q/s at recall 0.950), and 15,142 q/s at 0.950 on the Apple M4. Over HTTP on the M4 it
  serves 5,472 q/s at 0.950 against Qdrant's 8,502: the remaining gap is per-query server overhead, which
  round Q2 is working on. A bounded partition-and-stitch Vamana build fits in 0.89 GiB but takes 350 s on 32
  cores. A graph over 32-row packets was rejected. The prototype stays out of main until it is automatic
  (round G4); the design doc has the shipping sequence.

- **Fix: WAL payloads orphaned after a failed write group** (round WF1). When a group's slot commit failed,
  the pipeline cancelled the later groups' uploads and deleted their payloads at once; a PUT already in flight
  could land after the DELETE and stay forever. Cleanup now lets an abandoned upload finish before deleting its
  payload, and GC reclaims expired payloads that no committed slot references, independent of checkpoint
  progress (including after a restart and before the first manifest). Before deleting a payload in an empty
  slot range, GC fills the gap with empty WAL entries, so a paused writer loses its conditional commit instead of
  publishing a reference to deleted data. Acknowledged-write semantics are unchanged. A deterministic test forces
  the PUT-after-DELETE ordering (20 of 20 failures before, none after), and the pipeline tests passed 200 runs in
  a row under CPU contention (4% failure before).

- **Text format 7: 1.69x smaller text indexes** (round B5; `docs/benchmarks.md`, "Round B5"). Partial posting
  blocks now store only their real rows (LEB128 row deltas and term frequencies) instead of padding to 128, and
  block directories use variable-width records with offsets derived from frame sizes. On 1M MS MARCO
  passages, the text index went from 336.3 MB to 198.8 MB (a further 40.9% on top of format 6), lossless for
  every posting and all 56.7M phrase occurrences, with identical scores and ordered hits on 1,000 queries,
  flat warm CPU, unchanged cold latency (154.8 vs 156.7 ms p50), and build cost +4.4%. Format-6 segments
  upgrade automatically in the background (about 4 s for 1M rows). Two other ideas were tested and rejected:
  block-max pruning over clustered 64-document forward blocks (2.2x more instructions) and cross-segment cold
  term packing (1.04x, below its gate). The BM25 CPU and cold latency targets stay open.

- **Recluster readiness after bulk loads, 2.94x sooner** (round RR1; `docs/benchmarks.md`, "Round RR1").
  An active bulk load now defers recluster builds instead of building and discarding intermediate tiers, and the
  first base starts as soon as the load goes quiet, ahead of the remaining segment compaction (its sources are
  protected before the task yields). Leaf assignment uses a four-row dot-product kernel with independent FMA
  chains (NEON, AVX2, and AVX-512), and training and coarse assignment run in bounded 128-row matrix batches.
  Spill files are owned per build with a lock and cleaned up on every exit path, including panics, and
  abandoned ones are swept at startup. On NQ (c7gd.2xlarge, in-region S3): full-tier readiness after the last
  acknowledged write went from 756.7 s to 257.5 s, the full build from 426.4 s to 255.0 s (1.67x; the 2x build
  target was not met), and recall@10 from 0.9494 / 0.9602 to 0.9501 / 0.9603 at 48 / 64 probes. New metric:
  `blowfish_recluster_stage_seconds{stage}`.

- **Compiled warm tiers** (round X1; `docs/benchmarks.md`, "Round X1"). Once a recluster tier is resident, the
  engine compiles a generation-scoped view of it (codes, factors, leaf metadata, and a sparse cache of exact
  vectors charged to the decoded-cache budget) and runs warm queries on it synchronously, with reusable
  per-thread scratch and no I/O; any miss falls back to the normal planner. Paired on a c7g.2xlarge, all 3,452
  NQ queries at 16 clients, on top of the cold-streaming and shared-bound work: +31.2% q/s at 48 probes and
  +27.6% at 64, with 10.1% fewer instructions per query, recall 0.9517 / 0.9618, and every ordered top 10
  identical. Cold queries are unchanged (120 paired cold queries, identical results, no detectable shift). Peak
  RSS is about 0.9 GB higher, within the cache budget. A resident ceiling harness
  (`crates/bf-engine/examples/resident_ceiling.rs`) shows the server still reaches about 58% of the same scan
  run in-process; that gap is the next round's target.

- **BM25: impact-ordered postings and SIMD scoring, tested and rejected** (round B4; `docs/benchmarks.md`,
  "Round B4"). On 1,000 MS MARCO queries (c7g.2xlarge, paired), exact term-at-a-time scoring over
  impact-ordered blocks cost 127.7M instructions per query against 17.8M for the current reader, because
  exactness still has to complete every touched candidate's partial score. Dense NEON scoring in the real reader
  saved only 4.7% instructions, and plain cached scalar code did as well. Text format 6 and the reader are
  unchanged; the BM25 cost target stays open.

- **Binary WAL vectors: tested and rejected** (round I2; `docs/benchmarks.md`, "Round I2"). Writing vectors
  to the WAL as binary at their declared precision, instead of JSON, reached at best 1.09x acknowledged rows/s
  on paired 500K-row NQ loads (in-region S3, c7g.2xlarge), and the other candidate run was slower than the
  baseline, so the codec was removed and the WAL format is unchanged. The profile shows where ingest time goes:
  vector distances while indexing during the load are 29% of CPU cycles, text index construction 5.7%, and
  JSON string escaping 1.3%. The round leaves a repeatable HTTP ingest benchmark
  (`crates/bf-wal/benches/http_ingest.py`) and a WAL replay check (`crates/bf-wal/examples/replay_check.rs`).

- **Cold vector queries stream their slab scans** (round C1; `docs/benchmarks.md`, "Round C1"). On a cold
  slab search, scan reads are reserved nearest leaf first and each batch of leaves is scanned as its bytes
  land, and bounded rerank and document reads start before the slowest scan read returns. In-region
  (c7gd.2xlarge, cache-cold, paired): 10M p50/p90 554/701 to 425/544 ms (1.30x) with GET attempts +11.5%;
  100M 1,028/1,166 to 715/907 ms (1.44x) with GET attempts +1.6%. Recall@10 unchanged (0.9615 and 0.9540),
  and all 500 final pairs returned identical IDs and distances. Calibrated hedging and a straggler cutoff
  were tried and removed. No format change; small and resident searches keep the per-slab path.

- **Fast queries under steady writes** (round W1; `docs/benchmarks.md`, worker harness
  `crates/bf-engine/bench/steady_writes.py`). Queries over the unindexed WAL tail decoded every resident
  vector from base64 on each query. A byte-bounded cache of decoded tail vectors (inside the existing decoded
  cache budget), a bounded global top-k, and parallel exact scoring of wide tails fix that, with identical
  results. Steady writes are no longer mistaken for a bulk load, removal-statistics scans are bounded,
  maintenance reads decode only the fields they need, and unchanged full-text statistics are reused. On NQ at
  1,000 upserts a second (quiet VM), ANN query p50/p90 went from 156/451 ms to 15/28 ms, with recall@10
  0.9511 vs 0.9517 over 300 matched queries (no detected shift); at 300/s, 160/280 to 29/41 ms under load.
  BM25 under 1,000 writes/s: 4.2/9.2 s to 1.7/2.1 s. All 3.79M writes across 40 runs were acknowledged.
  Indexing defaults (five-second flush age, 2,048-row flat threshold, ANN overfetch) are unchanged.

- **Text format 6: compressed phrase positions** (`docs/benchmarks.md`, "Round T1"). Phrase positions were
  stored as two raw `u32`s per token occurrence, 62% of the text index. Format 6 drops the element index for
  scalar string fields and delta-codes positions, losslessly. On 1M MS MARCO, text indexes go from 743.5 MB to
  348.2 MB (2.14x smaller) and whole segments from 932.5 MB to 537.2 MB (1.74x). Formats 4 and 5 upgrade
  automatically through the background upgrade pass. All 8,480 HTTP responses match exact IDs and score
  bits; cold phrase queries read 28.7% fewer objects and 18.4% fewer bytes (p90 560 to 541 ms); segment
  build time is unchanged. BM25 seed lists, document reordering by graph bisection, and exact per-window
  bounds were measured and rejected (1.09x to 1.28x).

- **Compaction through recluster tiers, and bucket format 4** (`docs/benchmarks.md`, "Round AR3";
  `docs/design/auto-recluster.md`, R4). Compaction now merges segments that a tier covers instead of skipping
  them. It records where each merged segment's surviving rows went (lineage), so the tiers keep answering
  without a rebuild, and a later merge folds the record forward. A delta can now build beside a base rebuild
  and survive the base's install. The manifest gains `lineage`, so the manifest and bucket formats move to 4,
  upgraded automatically; v0.1.15 refuses an upgraded bucket. On NQ, compaction took 51 segments to 33 with
  both tier keys unchanged, recall@10 0.9521 before and after, and instructions per query flat (23.17M to
  23.09M on the least loaded pair). Ten minutes at about 850 upserts a second left no stale tier. `kill -9`
  at the first lineage map and at the first lineage manifest both restarted cleanly from the tiers (recall
  0.955), and GC removed only orphaned maps. Retiring covered segments' ANN objects (D4, about 6 GB on NQ)
  is planned in `docs/design/disk-footprint.md`, not built. Formatting, full-workspace clippy, and all Rust
  tests pass.

- **NQ profiling harness, round Q1.** `bench/nq/profile.py` owns its read-only server and profiler,
  records exact recall, result IDs, cache statistics, microsecond traces, and hardware counters,
  and cleans up its child processes. The benchmark write-up preserves the full before/after
  curve, cold comparisons, rejected experiments, and throughput limits. The harness was used
  for the final ABAB, full-quality, and trace runs; all Rust checks remain passing.

- **Shared ANN candidate bounds, round Q1.** Completed slabs pass a witnessed upper bound to later
  scans, and scans discard candidates accepted under earlier, looser bounds before merging. Combined
  with shared metadata, warm NQ uses 12.5% fewer VM instructions at 48 probes and 12.7% fewer at 64.
  All 31,068 top-10 ID lists match across the full probe curve. Cold 25 ms S3-facade p50/p90 is
  382/524 versus 389/544 ms at 48 probes and 426/518 versus 437/528 ms at 64. Formatting,
  three-crate all-target clippy, and all 217 tests pass (six ignored). The 1.5× throughput gate
  remains unmet; M4 throughput is unmeasured. Details are in `docs/benchmarks.md`, "Round Q1".

- **Shared ANN query metadata, round Q1.** Partial indexes share immutable cluster ranges and
  retain only installed payloads, preserving cluster IDs and encoded objects. On warm NQ,
  alternating VM passes use 5.9% fewer instructions at 48 probes and 5.5% fewer at 64, with
  all 4,000 top-10 lists identical. Fresh-process 25 ms S3-facade comparisons show similar
  median latency; no M4 throughput improvement is claimed. Independent-view regression tests,
  formatting, three-crate clippy, and the crate test suites validate the change.

- **Warm ANN profiling, round Q1.** `BF_TRACE_STAGES` now reports microsecond ANN and HTTP timings,
  distinguishes scanned rows from accepted candidates, and separates rerank vector reads from scoring.
  The HTTP response stays unchanged. Formatting, clippy for `bf-vector`, `bf-engine`, and `blowfish`
  with all targets and warnings denied, and the three crates' test suites pass. The full NQ profile
  and measured optimizations follow in the Round Q1 benchmark entry.

- **Apple M4 memory budgets** (`docs/benchmarks.md`, "Memory budgets: blowfish and Qdrant on an Apple M4").
  I compare v0.1.15 and Qdrant 1.20.0 under 2/4/8/12 GiB query limits, including file cache,
  with server swap disabled and uncached VZ backing disks. At recall near 0.95, blowfish gives
  710/1,799/1,805/1,795 q/s; Qdrant with vectors on disk gives 83/224/5,616/5,702 q/s. Mapping
  its graph too gives 96/712/5,752/5,707 q/s at slightly lower recall. I include native cache
  profiles, query peak RSS and cgroup memory, a 51.8 ms first query, and the historical build/query
  memory distinction. All 77 records finish, quality repeats exactly, and store hashes pass before
  and after. Formatting, full clippy, 324 Rust tests, and three harness regressions pass. No engine
  code or README changes.

- **Apple M4 NQ at v0.1.15** (`docs/benchmarks.md`, "Apple M4 at v0.1.15"). I reran the tagged release,
  Qdrant 1.20.0, and LanceDB 0.41.0 one at a time on the same 10-core Mac. Blowfish gives 1,801–1,827 q/s
  at 64 probes, recall@10 0.9611, and 1.3–1.4 / 1.6 / 1.9–2.0 ms p50 / p90 / p99; at 48 probes,
  2,075–2,128 q/s at recall 0.9512. Qdrant ef 64 gives 7,481–8,023 q/s at 0.9497, and LanceDB 120 probes
  276–279 q/s at 0.9489. HTTP load takes 89.9 s, and the final automatic tier takes 580.9 s to build,
  installing about 706 s after the first write; load/build peak RSS is 2.73 GB. The write-up includes
  repeated passes, limits, intermediate builds, memory, and comparison caveats. Both harnesses now report
  p90. Formatting, full-workspace clippy, and all 324 Rust tests pass; no engine code or root README changes.

## 2026-11-23

- **Automatic recluster, round R3** (`docs/benchmarks.md`, "Automatic recluster, round R3"). Rows written after
  the base get a delta tier on the base's coarse cells once they reach 4% of the base (and a quarter of the delta);
  it builds in 6 to 11 s on NQ. The delta merges into a new base at half the base, and a base whose rows are a fifth
  masked is rebuilt (on NQ, 373 s on the old cells). The bulk-load guard is kept in the manifest (`bulk_load_at`),
  and build records are deleted once their tier is installed or discarded. Beside its base, the delta probes
  `sqrt(its share)` of a standalone probe, and the two share one rerank bound and one hydration. With 5% of NQ
  rewritten, a query costs 11.3% more instructions than with a base over every row (gate: 10%), at recall@10 0.960
  against 0.961; 4.8 points of that is the masked rows any rewrite leaves in the base. The side search it replaces
  cost 36% more. A `kill -9` during a delta build leaves the tiers answering, and the restarted build installs.
  New tests cover delta, merge, masked rebuilds, the guard across restarts, and an all-deleted delta.
  Under 1,000 upserts a second on NQ for 25 minutes, no write was rejected, deltas every two to three minutes held
  the rows outside the tiers at or under 5.4%, and recall@10 stayed at 0.945 to 0.962. An 11-minute masked rebuild let them
  reach 24% while it ran, and p50 latency was 50 to 300 ms, mostly reading the unindexed WAL tail.

- **IN1 measured NQ updates and ingest** (`docs/benchmarks.md`, "Round IN1"). I run two alternating
  old/new HTTP pairs on 681,468 NQ rows, four clients, CPUs 6–7, and a 12 GiB scope. Median overwrite
  peak RSS falls from 6.40 to 3.14 GiB, about 13% above the new insert peak of 2.78 GiB. Plain insert
  acknowledgement throughput is 5,181 to 5,735 rows/s; through full indexing it is 4,601 to 5,033.
  Combined server CPU and instruction ranges overlap. I verify exact f16 vector bytes and changed
  titles at three boundary IDs in every arm, and finish all arms at 681,468 indexed rows. I also
  drain launched text-conversion peers after an error before a retry can spend their memory budget.
  This adds a regression for failed batches without changing formats or compaction policy.
  Formatting, scoped clippy, all 168 engine/text tests, and compatibility 121/121 in both modes pass,
  including SDK retry checks and TypeScript smoke and retry checks.

- **IN1 resident WAL overlays.** I preserve resident document Arcs across maintenance publications and
  advancing checkpoints whose WAL prefix is already known. I reject stale generations, gaps, copy
  overlays, and unknown checkpoints, and preserve capped-read behavior. A follow-up heap profile
  attributes 828 MiB to checkpoint replay after old-row hydration is removed. The counted-store
  regression now observes zero WAL-payload downloads after a maintenance file replacement. I update
  the compact-reader flag on adoption, and leave compaction selection unchanged. Formatting, scoped
  clippy, all 167 engine/text tests, and compatibility 121/121 in both modes pass, including retries
  and TypeScript checks.

- **IN1 update memory.** I remove old-row hydration from unconditional upserts, and stream overwritten-row
  statistics in 4,096-row chunks through bypassing readers. I count dense float-vector JSON widths from
  current ANN metadata, and move term-frequency maps into the merge worker. Metadata uses the same
  bounded accounting. Jemalloc profiling attributes 59.6% of a 300K-row update snapshot's live heap to
  old-document projection. I retain exact statistics, conditional writes, sparse and legacy-vector
  handling, and the existing WAL and bucket formats. Formatting, scoped clippy, all 164 engine/text
  tests, and compatibility 121/121 in both modes pass, including SDK retries and TypeScript checks.

- **IN1 text upgrades** (`docs/benchmarks.md`, "Round IN1"). I repack format-4 postings directly into
  existing format 5, and upgrade up to 32 segments and their compact ID maps per fenced publication.
  Independent segments share a CPU and memory budget; fields within a segment run sequentially.
  On 960K synthetic text rows in 16 segments, alternating runs improve wall throughput by 13.0× and
  fields per CPU-hour by 8.5×, with 21.2× fewer instructions. I compare all 932.48 MB of output text
  bytes exactly and retain overlap@10 of 1.000. Peak process RSS falls from 1,985 to 1,009 MiB.
  I keep format 5 and fence generation 3, with older text formats read only for automatic migration.
  Formatting, scoped clippy, crate tests, and compatibility in both modes pass.

- **D2/D3 measurements** (`docs/benchmarks.md`, "Rounds D2 and D3"). I measure 200K synthetic rows and
  all 2,681,468 NQ passages with canonical schemas. As loaded, I reduce indexed bytes/row from 5,406 to
  2,887 on synthetic data, and from 5,945 to 3,581 on NQ. NQ text compresses by 2.53×. Reclustered
  synthetic data drops from 7,637 to 5,118 bytes/row; D4 still needs to retire its covered segment ANN
  objects to reach the reclustered target. I run alternating warm/cold queries with hardware counters,
  both vector encodings, actual old/new compaction code, and the fenced upgrader. All 6,656 timed
  responses and 280 cold responses match, with zero document-vector scans. The full NQ document upgrade
  rewrites 557.85 MB in 17.14 s at 206 MiB peak RSS; a second run changes nothing. All 198 Rust tests,
  strict clippy, both 121-scenario compatibility modes, both TypeScript smokes, and nine Python unit
  tests pass. Warm timings and NQ compaction vary on the shared VM; I retain their full run spread.

- **Bounded document-upgrade reads.** I batch up to 64 source column ranges through the bypassing
  reader, so adjacent document blocks share aligned reads. I retain each block's checksum check and
  test a corrupt legacy source explicitly. Formatting, strict clippy, and all 198 Rust tests in
  `bf-engine`, `bf-vector`, and `blowfish` pass.

- **Document footprint, rounds D2 and D3.** I write document-v2 without dense-vector payloads, compress string
  and string-array blocks with zstd level 3, and remove the redundant `ids.bfi` Bloom filter. Vector projection
  and compaction read checksummed ANN vectors at their declared precision. The automatic upgrade and
  `blowfish reindex` convert ANN first, then publish one document/ID pair at a time, leaving indexed queries,
  ANN directories, tiers, live masks, and WAL checkpoints intact. Generation stays at 3.
  I test byte-identical f16/f32/i8 projection, missing vectors, compressed-block corruption, negative ID lookups
  that never open `ids.bfi`, compaction round trips, automatic startup conversion, and indexed queries at 0%,
  50%, and 100% document conversion. I also inject failed and unresolved ambiguous publications, and verify
  that referenced objects survive. Strict clippy and the three changed crates’ tests pass; all 121 compatibility
  scenarios pass in both normal and forced-indexing modes, both TypeScript runs pass, and all nine compatibility
  unit tests pass. I record footprint, query, compaction, and upgrade measurements in `docs/benchmarks.md`.

- **Stored-precision ANN projection.** I added `Index::read_packed_rows`: sparse projection reads checked
  vector ranges, while bulk reads stream whole leaves and restore segment row order. I verify whole-leaf
  checksums for recluster and compaction reads. The f16, f32, i8, sparse-row, and corruption tests pass,
  alongside strict clippy and formatting.

- **Automatic recluster, rounds R1 and R2** (`docs/design/auto-recluster.md`, `docs/benchmarks.md`).
  - The server reclusters by itself. After each publication the indexer checks the trigger, from manifest numbers
    only. It builds a base tier when a first base would gain enough (100,000 rows and two or more segments), when rows
    outside the tier reach a quarter of it, or when the tier is in an older format. It waits during a bulk load and
    while compaction is pending, and a deferral comes due again after a minute.
  - The build runs on half the cores and waits between slabs while the indexer works. It sizes slabs from the memory
    left after the caches, checks free disk for its spill file, writes a build record that keeps GC off its objects,
    and hands the tier to the indexer's next fenced publication, which installs it only if the segments it covers are
    still live. There is no epoch claim, no setting, and no manual mode; `Engine::recluster` runs the same job in the
    foreground. Metrics are under `blowfish_recluster_*`.
  - Queries: unfiltered ANN searches the tier's slabs and the segments outside it at once, and merges them. Compaction
    leaves covered segments alone. Manifest and bucket format 3: `ann_tiers` replaces `ann_slabs`, which is read once
    and rewritten.
  - `examples/recluster.rs`, `examples/repage.rs`, and the recluster's epoch claim are deleted.
  - NQ, unattended: loaded in 269 s, base built 231 s later with at most 791 MB RSS during the build, then recall@10
    0.962 and 587 q/s at 16 clients (main reclustered by hand: 0.961 and 574). With 5% of rows rewritten, 20.9 M
    instructions a query against 15.5 M fully covered, at recall@10 0.959. A 25% rewrite triggered a rebuild after the
    bulk window, in 287 s.
  - Crash safety: `kill -9` during a rebuild on NQ (during assignment, and after all 32 slabs were uploaded but
    before install) left the old tier answering at once with every referenced object present, and the restarted
    server rebuilt in 227–260 s.
  - Checked after merging D1: fmt, workspace clippy, and `cargo test --workspace` (285 passed, including
    fault-injection tests for a build that dies midway and for failed and ambiguous install publications); compat
    121/121.

- **G2: a graph over leaf centers, studied offline** (`docs/design/graph-study.md`). On all of BEIR NQ, 64-row leaves
  with exhaustive center ranking scan 32.7% fewer rows at recall@10 0.95, but a degree-16 center graph costs 30–84%
  of scan time to rank, against a 10% gate. G3 (the graph in the directory format) is on hold until center search
  is cheaper. Graph-guided recluster assignment ran 1.59x faster at a 100M-sized cell shape, with routing coverage
  0.949 → 0.949 at 1,024 probes; it needs a full-pipeline check before it replaces anything.
- **Iteration 22: the fixed costs of a warm vector query** (`docs/benchmarks.md`).
  - A warm reclustered NQ query takes 15.3 M instructions against main's 25.5 M (−40%), and 21.4 M cycles against
    26.6 M (−20%), with the same results (recall@10 0.961). At 16 clients on a shared VM that was 574 against 509 q/s,
    and 657 q/s at 48 probes (recall@10 0.951). The 1,000 q/s gate is not met: a query still costs about 7 ms of CPU at
    64 probes and 5.9 ms at 48. The default stays at 64 probes until recall at 10M and 100M layouts supports 48.
  - Changes: a typed reader for plain `rank_by` vectors, query bodies parsed without `serde_path_to_error`, vectorized
    fast-scan bookkeeping with factors checked once a cluster, one batched kernel for directory center dots, integer
    probe-pick keys, stub lists built once a section, and the per-slab SipHash of the query vector removed from the
    scan memo key.
  - Checked: fmt, workspace clippy, and `cargo test --workspace` (256 passed); compat 121/121; the branch serves
    main's reclustered store with identical recall; and the `bench` ladder against main (same recall at 10K, 50K, and
    200K rows, with warm ANN p50 lower).

- **Iteration 21: one recluster assignment at every size, and a lighter query path** (`docs/benchmarks.md`).
  - `recluster` trains a large cell's leaves two-level and assigns rows across cells in blocks of 4, against leaf groups.
    Cross-cell assignment is now the only one. At 32 cells on BEIR NQ it takes 138 s against main's 253 s, at the same
    recall@10 (0.961). At 8 cells (10M-sized cells) it gives 0.961 against the old per-cell 0.950, at about the same
    time and memory. A 100M-shaped cell run (about 16,000 leaves a cell) puts a 100M assignment at about 5 hours on 8
    vCPUs, against 1.7 hours for the last full 100M recluster.
  - Queries: k-means, center distances, and rerank use new 16-lane f32 kernels in place of numkong's. The text stats header
    is shared instead of copied into every query's state. Rerank checks a whole cluster's CRC once, and the
    decoded-cluster cache hashes with foldhash. On NQ, reclustered q/s at 16 clients went from 580 to 616 at the same
    recall, and as-loaded 1-client p99 went from 27.9 to 9.3 ms.
  - Per SPEC decision 25, these settings are removed: `BF_RECLUSTER_GLOBAL`, `BF_RECLUSTER_GROUPS`,
    `BF_RECLUSTER_REFINE`, `BF_ANN_DIRECTORY`, `BF_ANN_BLOCKS`, `BF_ANN_SLABS`, `BF_ANN_PAGED`, `BF_ANN_SCAN_MEMO`,
    `BF_ANN_SPECULATE`, `BF_READER_COPY`, `BF_ANN_SEGMENT_SPREAD`, `BF_IVF_CLUSTER_FACTOR`, and `BF_NO_AVX512`. They are
    listed in `docs/configuration.md`.
  - Checked: fmt, workspace clippy, and `cargo test --workspace` (252 passed); compat 121/121; the branch serving main's
    store gives the same recall; and the `bench` ladder against main
    (same recall at 10K, 50K, and 200K rows, with warm ANN p50 a little lower).
- **BM25 round: local measurements** (`docs/benchmarks.md`). I loaded 1M MS MARCO passages,
  matched both arms to six segments, and ran the 1,000 dev queries on CPUs 6–7 at nice 10.
  - Warm c1 p50/p90: 45.5/99.8 ms before, 18.4/44.1 ms after. Warm c16: 658.5/827.4 ms before,
    326.3/441.3 ms after. Strict overlap@10 is 1.000 for every query at both client counts.
  - Fresh-process queries through a local read-only S3 facade with 25 ms per request: 457/670 ms
    before, 255/353 ms after; 189 to 117 reads, 4.35 to 3.61 MB, and 3.25 to 3.02 mean waves.
    The mean RTT-only floor is 81.3 to 75.4 ms. The facade models dependencies, and does not model
    AWS tails, throughput, TLS setup, or the in-region CPU. All 60 cold queries match exact truth.
  - Live text index size: 730.4 to 743.8 MB (+1.8%), plus 246 bytes of compact ID maps. An earlier
    copy-based bundle prototype grew indexes 33% and was replaced with the single-copy layout.
    The warm 13/18 ms and two-wave targets remain open; AWS confirmation remains outstanding.
    Other jobs shared the VM, so timings are sensitive to contention.
  - New local runners (`bench/scale/bm25_local.py` and `local_s3.py`) keep temporary logs under
    `.scratch/`, bound client and process waits, stop their exact child PIDs, and clean up on exit.

- **Compact IDs for BM25:** text segments now store a checksummed row-to-ID map using numeric
  strides or string prefixes, admitted under a fixed 128 KiB encoded-size budget. ID-only BM25
  opens that map with text metadata and skips document footers and winner-ID column reads.
  Larger maps record a 17-byte marker and use existing ranged ID reads, with no operator switch.
  - The normal indexer backfills older segments once, and checkpoint comparison notices the new
    file role. The manifest schema and bucket fence remain unchanged. The six local 1M-row
    segments upgraded automatically; their ID maps total 246 bytes.
  - Checked: formatting, release clippy for `bf-text` and `bf-engine`, all targets, and warnings
    denied; 136 Rust tests; compat 121/121 in normal and forced modes; SDK retry checks 4/4 in
    each mode; and TypeScript smoke and retry checks in each mode. The read-count regression
    requires zero document reads, unchanged answers, and a backfill followed by an idle no-op.

- **Exact BM25 bounds and bundled text reads:** text format 5 keeps dictionaries, term directories,
  and up to 32 posting blocks per term together, with one stored copy of every payload. Bundles
  contain at most 128 terms and use an estimated 32 KiB budget; large directories occupy their own
  bundle. Long postings and phrase positions remain independent.
  - Sparse contributions are summed at the same row before taking window bounds. Dense scoring skips
    rows below the remaining-score bound. Term weights and cached exact f64 saturation factors avoid
    repeated logarithms and divisions while preserving reference score bits. Immutable decoded sparse
    postings use a bounded cache charged to the engine metadata budget.
  - The background indexer rebuilds one older text field per fenced publication. Checkpoint comparison
    notices replaced text objects even when segment IDs and live masks stay unchanged, so later passes
    adopt the upgrade instead of repeating it. All six active indexes of the local 1M-row namespace
    upgraded automatically. The manifest schema and bucket fence versions are unchanged.
  - Checked: formatting, clippy for `bf-text` and `bf-engine` with all targets and warnings denied,
    132 Rust tests, compat 121/121 in normal and forced modes, SDK retry checks 4/4 in each mode,
    and TypeScript smoke and retry checks in each mode. Both c1 and c16 match exhaustive BM25 on all
    1,000 dev queries. All 60 fresh-process cold queries also match.

- **Bucket format fence:** format-2 manifests rename the required checkpoint field to `checkpoint_wal`,
  and every manifest decoder rejects unsupported versions. Writers and maintenance tools cannot republish
  unfamiliar manifests. Legacy format-1 manifests remain readable and upgrade on publication.
  - Append-only, create-only `_system/format/<version>.json` markers raise the deployment's required
    generation monotonically. Startup checks before its mutating probe; writes, indexing, and GC check
    again. Project-scoped engines share the root fence. Observing a newer marker disables all mutations
    through that process. Read-only startup never raises the marker.
  - Verified against a real binary built from tag `v0.1.13`: it created a legacy local bucket, this branch
    read and upgraded it, and the old binary then failed decoding with `missing field indexed_through`.
    Queries and writes returned 500, indexing and GC deferred, and all object hashes stayed unchanged
    during the old-binary run. The new binary still returned both acknowledged rows afterward.
  - Writable and read-only startup refused a newer marker without changing the bucket. All verification
    used local filesystem storage. The upgrade and backup requirements are in `docs/operations.md`.
  - Checked formatting, workspace clippy with all targets and warnings denied, and workspace tests
    (243 passed, 4 ignored). Compat passed 121/121 in both normal and forced-indexing modes, alongside
    SDK retry checks and the TypeScript smoke suite. Idle indexing still performs no object-store I/O.

- **Automatic upgrade of old vector indexes** (`docs/operations.md`, "Bucket format 3: what the upgrade does"). Indexes in the older
  row-major layout only became fast-scan when compaction or `recluster` rewrote them, so a read-only namespace stayed
  on the old layout. The background indexer now rewrites each per-segment index and each `recluster` slab in the
  fast-scan layout by itself, from the stored codes (no retraining), one index at a time. It writes new objects, then
  swaps a batch into the manifest with the fenced publish the indexer uses, retires the old objects for garbage
  collection, and rebuilds the ANN directories. It skips indexes already upgraded. `blowfish reindex [NAMESPACE|--all]
  [--dry-run]` runs the same upgrade now and reports counts and bytes per layout.
  - Per SPEC decision 25 (one way to do each thing): `BF_ANN_FASTSCAN` and the row-major writer are gone, and there is no
    way back to the old layout. Reading it stays, so it can be upgraded. Tests make old-layout files with
    `bf_vector::downgrade_layout`, which only the `legacy-fixtures` feature builds.
  - Checked: `bf-engine/tests/reindex.rs` (answers identical, a rerun is a no-op, writes racing an upgrade are kept,
    slabs upgraded, and a server with indexing on upgrades by itself) and `bf-vector/tests/relayout.rs`.

- **Iteration 20: more q/s on BEIR NQ** (`docs/benchmarks.md`). This used the same VM and limits as iteration 19, with
  interleaved runs against main.
  - Reclustered: 573 q/s at 16 clients at recall@10 0.954, against main's 395 at 0.955. At the default 64 probes,
    recall@10 is 0.960, up from 0.955.
  - As loaded at default settings: 387 q/s against 269, at the same recall (0.958).

  What changed:
  - New indexes use a fast-scan code layout. It holds 32-row transposed blocks scored with 4-bit table shuffles
    (AVX-512BW, NEON, and scalar, all with the same sums), and it is about 3 times faster per row (5 times on an Apple
    M4). The table rounding is part of the error bound, and the candidates are rescored with a fine table where the
    rounding matters.
  - The scan applies the cut inside its block loop.
  - Cached reads are zero-copy, the query is rotated once per query, and f16 converts a block at a time.
  - `recluster` assigns rows to their nearest leaf across their four nearest cells. It does this by default only when
    cells hold at most 1,024 leaves, so the 10M and 100M layouts are unchanged. Forced on with 10M-size cells, it took
    5 times the per-cell job.
  - The decoded cache now stays within `BF_DECODED_CACHE_BYTES`.

  Old indexes still read: the branch on main's reclustered store gives the same recall.

  Checked:
  - `cargo test --workspace`, clippy, and the compat suite (121/121);
  - the `bf-vector` and `bf-engine` tests on an Apple M4 (NEON);
  - the `bench` ladder against main (same recall at 10K, 50K, and 200K rows).

  New settings (`BF_RECLUSTER_GLOBAL`, `BF_RECLUSTER_GROUPS`, and `BF_RECLUSTER_REFINE`) were added here and
  removed again in iteration 21.

## 2026-11-22

- **Iteration 19: BEIR Natural Questions on one machine** (`docs/benchmarks.md`). I reproduced Kerry Kurian's outside
  benchmark ("Blowfish on BEIR Natural Questions") on this VM: 2.68M f16 vectors at 1,024 dimensions, a server on 6
  pinned CPUs with 12 GB. Then I fixed what it found. Reclustered at 64 probes, recall@10 is 0.955 (was 0.954):
  - warm p50/p95/p99 went from 28.7/457/732 to 8.3/13.3/18.1 ms;
  - 16-client throughput went from 27 to 444 q/s.

  As loaded at default settings, recall@10 went from 0.907 to 0.960: the default probe count now scales up, by at most
  4 times, for independently clustered segments. An explicit probe count is used as given, and reclustered layouts are
  unchanged. The causes:
  - the recall sampler's exhaustive scans;
  - 1 MiB rerank blocks;
  - a store-wide lock on fully cached reads;
  - per-query decode and allocation;
  - hydrating unprojected text;
  - rayon fan-out under load.

  The fixes added AVX-512 and NEON RaBitQ kernels, both bit-identical to the scalar path, and a bounded scan. On the
  same VM, Qdrant 1.20 at ef 64 serves about 6 times blowfish's q/s, and LanceDB 0.41 at 120 probes about a sixth of
  it. On an Apple M4, with all three engines, blowfish went from 38 to
  870 q/s at 16 clients (p99 656 to 4.1 ms), against LanceDB's 281 and Qdrant's 7,572 q/s at the same recall.
  blowfish now also raises its open-file limit at startup. macOS's default of 256 made as-loaded queries on about a
  hundred segments fail with a 503.

  Checked:
  - `cargo test --workspace`, clippy, the compat suite (121/121), and the Python and TypeScript SDK smokes;
  - the small `bench` ladder (10K to 200K rows, against main): same recall, lower warm ANN latency, and cold ANN within
    run-to-run spread.

  New settings are in `docs/configuration.md`.

## 2026-11-21

- **Issue #2 root cause found and fixed.** The cold-start segfault came from jemalloc 5.3: blowfish set decay with
  the `arena.4096.*` (all-arenas) shortcut, which jemalloc accepts but then reads one past the end of its arena array,
  into `arenas_lock`. After any contention for that lock, its wait-time counter was used as an arena pointer. The
  decay thread first runs 500 ms after start, so builds before 0457539 crashed about half a second after "ready" on
  some starts. Reproduced on x86_64 (11 of 20 runs at 16 contending threads, 13 of 20 at 64); the per-arena code
  already on main had 0 failures in 80 runs, and a regression test now covers it.
- **Crash reports on fatal signals (issue #2).** blowfish now writes the signal, fault address, thread, and stack frames
  to stderr before dying on SIGSEGV, SIGBUS, SIGILL, or SIGFPE, then hands the signal back so the exit status and Rust's
  stack-overflow message stay the same. Issue #2 (a segfault on 14 of 68 cold restarts on an M4 Max, arm64 Docker) did
  not reproduce: 0 crashes in 120 cold restarts on an M4 across the same Docker image (small and 100K x 768 namespaces,
  8 concurrent queries at startup) and a native macOS build. Checked: real null fault, stack overflow, and kill on Linux,
  and real fault on macOS. Also: turbopuffer's 100M namespace still reported warm (201 ms) after a day idle.

## 2026-11-20

- **turbopuffer at 100M, measured by me.** I loaded the same 100M rows into turbopuffer (14.7 h, 450.4 GB billable, 4,846
  429 retries) and measured recall and latency (`docs/benchmarks.md`, "turbopuffer at 100M, measured by me"). Warm ANN
  server time is 14 / 19 ms p50 / p90 with recall@10 of 0.9465; blowfish's current warm p50 / p90 is 72.6 / 90.4 ms at 48 probes. The
  namespace never reported cold over idle gaps up to 19,200 s (503 ms server time, warm). `scale_load.py` now retries any
  5xx through the shared backpressure limiter and sums turbopuffer's write billing.
- **Docker on Apple Silicon, and macOS (issue #1).** The image now builds on arm64: trixie base images, clang, and
  numkong's SME targets off on arm64 (GCC 12 rejected numkong's inlined NEON dot-product intrinsics). CI builds and
  smoke-tests the image on x86_64 and arm64 runners and builds and tests natively on macOS. Testing on a real Mac
  found two macOS bugs, now fixed: the adaptive jemalloc decay never switched (macOS rejects the all-arenas mallctl
  shortcut, so arenas are now set one by one), and a compaction test depended on host memory. Checked: CI green on all
  jobs, the full test suite on an M-series Mac, and the official Python SDK running vector and BM25 queries against a
  native macOS build.

## 2026-11-19

- **100M run (branch `wt/scale100m`): load, recluster, and cold and warm ANN, in-region and over the internet.**
  - **Load:** 100M Cohere Wikipedia rows (English, then de, fr, es, ru) into S3 on one c7gd.2xlarge in 20,445 s, 4,891 docs/s on average (6,000 to 6,600 docs/s to 50M, 2,000 over the last 5M). Peak server RSS 6.8 GB.
  - **Bug fixed:** the WAL payload GC re-read the whole log serially every pass, stalling indexing for minutes past 22M rows. Now `Manifest::pruned_through` plus 32-way concurrency (`Wal::prune_payloads_from`, tested).
  - **Recluster:** 6,248 s, 160 slabs, 499,920 clusters, 98.7 MB directory, peak RSS 6.0 GB.
  - **Cold ANN, 100M, in-region, 48 probes:** fresh 3,105 / 4,051 ms, cache-cold 2,698 / 3,071, warm 333 / 378 (10M: 662 / 991, 574 / 652, 70.7 / 84.1). Recall@10 0.941 (200 queries); 64 probes 0.9555 and 2,899 / 3,806 fresh. A cold query reads 294 MB (10M: 50.7): the two directory hints are 186 MB of it.
  - **Over the internet (not like-for-like):** fresh 6,399 / 8,929 ms, warm 448 / 513. The 100M data stays under `big/` in the bucket until Kyle has seen the results.
  - **Checked:** truth spot-checked against brute force on nine shards; `cargo test -p bf-wal -p bf-engine`, clippy.

## 2026-11-17

- **Perf iteration 11 (10M): block fragments, fewer requests per cold ANN query.**
  - **Diagnosis:** a cold ANN query made 1,069 requests and read 75 MB at 64 probes (2,076 and 153 MB at 160). The scan wave is almost all of it: each probed cluster cost two reads (blob from the fragment, codes from the index object), and 64 probes are about 540 clusters over 70 segments. The rerank is about 50 small reads.
  - **Changes:** block fragments (`annfrag2:`, directory `ann2:`, one read per probed cluster, blocks in nearest-neighbor tour order); the scan's reads start during the WAL tail read; no documents' footers in the scan wave; reranks off the CPU workers; every segment starts at once. Old binaries and filtered queries keep using the plain objects. The 10M namespace was upgraded in place (additive).
  - **10M cold, same-session A/B, 30 queries:** 64 probes p50 / p90 2,421 / 3,291 to 1,502 / 1,834 ms (1,112 to 462 requests, 67.6 to 52.9 MB); 160 probes p50 5,422 to 3,280 ms (2,104 to 879 requests, 137.9 to 106.5 MB), with a heavy R2 tail on the p90. Recall is unchanged (0.8855 at 64, 0.9465 at 160). The stop rule is still not met.
  - **Checked:** fmt, clippy, `cargo test`, compat 121/121 in both modes, and a test that upgrades a namespace without block fragments.

- **Perf iteration 10 merged (10M): ingest and the first full 10M run.**
  - **Pipelined WAL:** up to `BF_WAL_PIPELINE` (8) groups upload at once, and slots still commit in order. On 200K docs, ingest went from 1,152 to 2,040 docs/s. The remaining limit is the VM's upload bandwidth to R2, about 14 MB/s.
  - **Other changes:** an adaptive warm pool (floor `BF_WARM_FLOOR`), and a cold open now fetches the ANN directory in parallel with the manifest.
  - **10M cold, p50 / p90:**
    - ANN: 3,000 / 4,380 ms;
    - BM25: 4,380 / 5,820 ms;
    - hybrid: 4,160 / 4,770 ms;
    - selective: 6,560 / 8,710 ms.

    A cold query makes 1,100 to 2,600 requests and reads 61 to 268 MB. The target is ANN p50 ≤ 1,224 ms, so this is not there yet.
  - **Recall at 10M:** ANN is 0.886 at 64 probes and 0.947 at 160, against turbopuffer's 0.943. Selective is 0.968 at 64 probes and 0.992 at 160.
  - **Memory:** RSS reaches 13 to 16 GB past 7M rows and spikes during compaction. A heap profile comes next.
  - **Fix:** prefix search on an empty chunked text dictionary no longer panics. A proptest found it.

## 2026-11-16

- **Native embedding and model reranking merged.**
  - **Registry:** a `[models]` registry maps turbopuffer model names to providers: `local` (in-process llama.cpp GGUF, cargo feature `local-models` or `local-models-native`), `openai_embeddings`, and `rerank`.
  - **turbopuffer surface:** `embed` in the schema, write-time embedding (256-row cap, embedded before conditions), `["Embed", ...]` in ANN and kNN, `rerank_by {model, attribute, query}` on single and multi-queries, and `embedding_tokens` and `embedding_ms`.
  - **Real check on CPU** (EmbeddingGemma 2 and Qwen3-Reranker-0.6B):
    - query embedding: median 35 ms;
    - reranking: about 0.8 s per candidate, so use a GPU or a hosted rerank provider for real traffic;
    - memory: about 1.6 GiB RSS with both models loaded.
  - **Open:** patches don't re-embed; rerank runs candidates one at a time with no prefix reuse; and the 256-row cap applies even when vectors are supplied.

- **Perf iteration 9 merged (1M): R2 tail latency.**
  - **Floor model:** one GET is 72 ms p50 and 309 ms p99. A wave of 256 parallel GETs takes about 290 ms on warm connections and about 1.05 s on fresh ones; a new TLS connection costs about 65 ms.
  - **Changes:**
    - A warm connection pool (`BF_WARM_CONNECTIONS`, default 256).
    - Hedged ranged reads, capped at 10% extra requests.
    - The ANN half of hybrid no longer waits for BM25 term warm-up.
    - An interleaved A/B harness (`bench/scale/ab.py`).
  - **Same-session cold p50 / p90 at 1M:**

    | Query | Before | After |
    |---|---|---|
    | ANN | 1,392 / 1,950 ms | 1,278 / 1,593 ms |
    | BM25 | 1,069 / 1,816 ms | 869 / 1,594 ms |
    | hybrid | 1,635 / 2,714 ms | 1,188 / 1,752 ms |
    | selective | 1,958 / 2,642 ms | 1,973 / 2,600 ms |

  - **Recall and parity:** unchanged.
  - **Open:** selective needs a new structure (1,900 requests); the cold ANN layout should put blobs next to codes; the manifest and directory are read in sequence; and the warm pool is fixed and always on, costing about $5 a month in R2 HEADs even when idle.

- **Projects, keys, and the admin console merged and deployed.**
  - **Model:** org superadmin keys; projects with isolated namespaces under `projects/<id>/`, with `default` mapping to the root; and project `admin`, `read_write`, and `read` keys.
  - **API:** `whoami`, the admin API, and `docs/api/admin.openapi.yaml`.
  - **Webapp:** the Go app in `webapp/` with magic-link sign-in through the exe.dev email gateway.
  - **Deployment:** live serves the console at `/console/` through Caddy, run by the `blowfish-webapp` systemd unit. It uses a minted superadmin key named "console".
  - **Checks:** the turbopuffer SDK smoke test passed after the upgrade.

- **Live instance upgraded** to main (f5b08a9), from abb3cfd. The previous binary is kept for rollback, and the `live/` prefix was backed up first. The turbopuffer SDK smoke test passed for upsert, ANN, BM25, and filtered queries. Unauthenticated requests still get 401.
- **New docs:**
  - `docs/design/projects-and-keys.md`: org, projects, project keys, the admin API, and the Go admin webapp with magic-link login.
  - `docs/open-source-checklist.md` (removed 2026-11-20).

- **Perf iteration 8 merged (1M).**
  - **Changes:**
    - FTS dictionaries are chunked (2,048 terms) and corpus statistics are chunked, with the chunk index in the manifest.
    - BM25 term prefetch runs in the snapshot wave, and the ANN half of hybrid no longer waits for statistics.
    - Document lengths are bit-packed.
    - Compaction produces evener segments: 9 instead of 15.
  - **Bytes per cold query:** BM25 38 → 6.5 MB, hybrid 61 → 28 MB. Requests are flat: ANN 374, selective 1,899.
  - **Latency:** no measurable change. R2 varied about 2× between sessions; cold ANN ranged from 1,472 to 2,656 ms on the same layout.
  - **Recall:** ANN 0.952 and selective 1.000.
  - **Open:** selective request count, cold ANN probe requests, warm p50 (71-113 ms, unexplained), and peak RSS (5.4-9.6 GB).

- **Perf iteration 7 merged (1M).**
  - **Ingest:** 740 → 1,199 docs/s over the whole load. The tail is no longer cloned or re-downloaded, bulk loads build large segments, and flush and compaction run concurrently. GET bytes during the load fell from 5.1 GB to 1.5 GB.
  - **Tail writes:** an unindexed tail keeps the ANN directory path.
  - **BM25:** large segments take hit IDs from the docs `id` column, so BM25 reads 38 MB per cold query, down from 49 MB.
  - **Cold p50 at 1M** (best of two sessions): ANN 1,118 ms, BM25 1,212 ms, hybrid 1,525 ms, selective 1,699 ms. No cold-latency gain this round.
  - **Recall:** ANN 0.949 against turbopuffer's 0.939; broad 0.978 against 0.977.
  - **Open:** chunked FTS dictionaries and stats (28 MB + 5.9 MB read whole), selective filters (1,949 requests), cold ANN request count, vectors stored twice, and WAL upload bytes.

- **Perf iteration 6 merged (1M).**
  - **Changes:**
    - The disk cache writes behind reads with a bounded queue. Awaiting block writes had cost 400-900 ms per cold wave.
    - Filtered ANN goes through the directory.
    - Row-to-cluster maps in fragments make small filters exact and fetch their vectors directly.
  - **Cold p50 / p90 at 1M** (quiet session; R2 noise swung results up to 40%):

    | Query | Before | After |
    |---|---|---|
    | ANN | 2,000 / 2,355 ms | 1,065 / 1,257 ms |
    | BM25 | 2,371 / 2,712 ms | 1,240 / 1,428 ms |
    | Hybrid | 2,404 / 2,983 ms | 1,478 / 1,576 ms |
    | Selective | 3,800 / 4,310 ms | 1,623 / 2,053 ms |

  - **Warm p50:** about 48-53 ms.
  - **Recall:** ANN 0.942 against turbopuffer's 0.938 at 1M; selective 1.000; broad 0.973 against 0.977.
  - **Parity overlap:** ANN 0.929, BM25 0.990.
  - **Ingest:** 740 docs/s, falling as N grows.
  - **Open for 10M:**
    - Unindexed tail upserts disable the directory path.
    - BM25 reads 49 MB per cold query (ID indexes, lengths, and statistics), which grows linearly.
    - Selective filters need about 1,900 requests.
    - Ingest is bound by bytes uploaded per doc.

- **Perf iteration 5 merged (100K): scale-ready ANN directory.**
  - **Changes:**
    - Directory centers are 1-bit codes: 196 B per leaf, down from about 1.1 KB. The 100K directory is 139 KB; projected at 10M it's about 4.4 MB.
    - Segments write fragments, so publication never reopens existing segments. A 60-segment test shows cold ANN stays at 3 waves.
    - Flat-segment vectors are prefetched in parallel.
  - **Cold p50 / p90:** ANN 1,044 / 1,681 ms, within run-to-run noise of iteration 4 (829-1,088 ms); BM25 943 / 1,429 ms; hybrid 1,023 / 1,141 ms; selective 1,120 / 1,260 ms.
  - **Warm p50:** about 59 ms, of which the strong-consistency HEAD is about 55 ms.
  - **QPS at concurrency 32:** 107-172.
  - **Recall and parity:** ANN recall 0.984. Parity overlap: ANN 0.968, BM25 0.982.
  - **Open:** filtered ANN through the directory, sparse rerank ranges, and BM25 block-max.

- **Perf iteration 4 merged (100K): namespace ANN directory.**
  - **Changes:** a persisted leaf directory per publication, referenced from the manifest. Cold unfiltered ANN opens no segment index: 3 waves in a 20-segment test. Reranking is error-bounded, and hydration reads the docs `id` column instead of the ID index.
  - **Cold p50:** ANN 1,937 → about 900 ms (old path in the same session: 1,160 ms); BM25 1,415 → 725 ms; hybrid 2,167 → 1,080 ms; selective 1,616 → 1,172 ms.
  - **Requests:** cold ANN GETs per query 240 → 129.
  - **Ingest:** 616-655 → 798-920 docs/s, with 0 429s.
  - **Recall and parity:** recall@10 0.984, parity ANN overlap 0.962. The old path scores the same on this reload.
  - **Open:** filtered ANN still uses the per-segment path; directory centers are int8 (about 1 KB per leaf); directory rebuilds reopen segments; ID indexes are still read whole on upserts.

- **turbopuffer reference at 1M and 10M loaded.** These are kept namespaces for later blowfish comparisons at the same sizes.
  - **Recall@10 for turbopuffer:** ANN 0.938 at 1M and 0.943 at 10M; selective 0.998 and 0.993; broad 0.977 and 0.971.
  - **Server p50:** about 12 ms at 1M, all hot. At 10M, 53-172 ms across query types, mostly warm, with tails of 300-900 ms.
  - **BM25 IDF:** the constant +0.169 offset from 100K doesn't reappear at 1M or 10M. Only the rarest terms differ much, so it isn't a document-count factor.
  - **Tooling:** `oracle_compare.py` gained `--tpuf-only`, `--data`, and `--cold-probe`. New: `make_oracle_truth.py` and `bm25_idf_tpuf_only.py`. Details are in `docs/benchmarks.md`.
- **Perf iteration 3 merged (100K).**
  - **Changes:**
    - The manifest slot is inline (13 KB, down from 867 KB), and term statistics moved to an FST object.
    - Text segments are now v2, with lazy per-term records.
    - Snapshot, tail probe, and hydration are overlapped, and hybrid subqueries run concurrently.
  - **Cold results:**
    - BM25 is 1.42 s and 7 MB (was 1.64 s and 24 MB).
    - Hybrid is 2.17 s and 22 MB (was 2.71 s and 39 MB).
    - Selective is 1.62 s (was 2.46 s).
    - ANN is flat, at about 1.9 s.
    - R2 latency was about 25 ms higher during the run, and quiet single traces show ANN about 1.1 s and BM25 about 0.9 s.
  - **Waves:** still 5-6.
  - **Recall@10:** ANN 0.988.
  - **Eventual-consistency warm:** ANN 35 ms and BM25 9 ms, against about 100 ms strong.
  - **turbopuffer parity:** unchanged.
  - **BM25 scores:** for about 40% of terms, turbopuffer's IDF is a constant +0.169 higher, with identical ordering. Its namespace reports 100,000 rows, so the cause is still open.
  - **Compatibility:** older binaries can't read the new text segments and manifests.
  - **Checks:** clippy, 161 tests, and compat 121/121 in both modes.
- **turbopuffer reference (100K) added.**
  - **Namespace:** the same 100K docs, loaded once into a kept turbopuffer namespace.
  - **Comparison:** `bench/scale/oracle_compare.py` compares parity, recall, and latency at each milestone.
  - **First result against main:**
    - overlap@10 is 0.963 (ANN), 0.982 (BM25), 0.973 (hybrid), 0.998 (selective), and 0.992 (broad).
    - Recall@10 for blowfish vs turbopuffer is 0.980 vs 0.963 (ANN), 1.000 vs 0.998 (selective), and 0.995 vs 0.996 (broad).
    - Warm client p50 is about 75 ms on both sides, but turbopuffer's server time is about 15 ms, while about 70 ms of blowfish's is the R2 consistency HEAD.
    - BM25 scores run 1.5-2% below turbopuffer's, with identical top-1. Corpus statistics are suspected; to be fixed.
- **Perf iteration 2 merged (100K docs on R2, with inner loops).**
  - **IVF format:** rotated centers, compact codes stored contiguously, a popcount scan, and merged reads.
  - **Manifests:** large ones are zstd-compressed.
  - **ANN defaults:** nprobe 64 and rerank 32. Recall@10 is 0.966 at 100K; re-sweep at larger scale.
  - **Cold ANN:** 1,021 to 238 R2 requests, 31 to 16 MB, and 2.5 to 1.84 s p50.
  - **Warm p50:** about 75 ms, of which about 70 ms is the strong-consistency HEAD.
  - **Ingest:** 660-830 docs/s with zero 429s.
  - **Compatibility:** new index files need this binary; older binaries can't read them, but this one reads old files.
  - **Checks:** clippy, 160 tests, and compat 121/121 in both modes.
  - **Next:** cold read waves (about 6), lazy BM25 term dictionaries, term stats out of the manifest, and chunked ID indexes.
- **Perf iteration 1 merged (measured on 4.86M docs on R2).**
  - **Cross-segment ANN:** instead of running IVF in every segment, it ranks cluster centers across all
    segments, scans only the globally nearest clusters, and reranks one merged pool. Default nprobe is now
    512, chosen from a recall sweep at 10M.
  - **Block cache:** lock-free and batched, with CRC blocks and exact-size reads.
  - **Decoded-metadata cache:** charges resident size.
  - **Auth:** rare key refresh when auth is disabled.
  - **Ingest:** pipelined builds and multipart uploads, and a skipped catch-up LIST before commits.
  - **Harness:** a reusable `bench/scale/`.
  - **Warm results:**
    - BM25 is 82 ms p50 (was 4.45 s).
    - ANN is about 255-321 ms (was 1.24 s), with recall@10 0.98-0.99.
  - **Cold results:**
    - ANN is 27.7 s with 5,067 R2 requests and 419 MB per query (was 44.6 s and about 30,000 requests).
    - Hybrid is 6,752 requests per query (was about 20,200).
  - **Ingest:** about 600 docs/s.
  - **Checks:** clippy, 158 tests, and compat 121/121 in both modes.
  - **Next:** iteration 2 at 500K, with inner loops at 100K. Targets are cold bytes and requests per query,
    warm ANN CPU, and WAL commit serialization.

## 2026-11-15

- **10M-document R2 baseline merged (iteration 0).** 10M real Wikipedia passages with 1024-dim
  embeddings loaded in 5 h 33 min (500 docs/s end to end), with 1,279 backpressure retries and no
  OOMs. The retained namespace is 56.25 GB, or 5,625 bytes/doc, in 60 segments. ANN recall@10 is
  0.997. Warm ANN p50 is 1.24 s and warm BM25 p50 is 4.45 s at concurrency 1. Cold single queries
  take 45-50 s. Fixes merged with it: bounded segment builds and compaction, compact resident
  vectors, shared BM25 corpus stats, batched column reads, quieter idle indexers, filtered ANN
  skipping unused columns, and a tunable decoded-metadata cache. Raising that cache's budget
  alone took warm BM25 from 4.1 s to 83 ms in a probe. Full numbers are in `docs/benchmarks.md`.
  The query matrix was cut short when Codex ran out of credits. Checked with clippy, 156 tests,
  and compat 121/121 in both modes (new `scripts/compat_both.sh`). Next: at least five
  profile, fix, wipe, and reload iterations.

- **R2 10M-document scale test started, running alone.** It uses real text and embeddings on a
  separate, memory-capped instance under the bucket's `scale/` prefix, and doesn't touch the live
  service. Afterward, harden and then perf2 resume one at a time, with perf2's local benchmarks capped at
  100k docs.

## 2026-11-14

- **Always-on deployment documented and verified.** Added systemd and Caddy guidance covering
  stable release installation, root-only credentials, resource limits, readiness, and redeployment.
  A live S3-compatible deployment passed official Python SDK upsert, ANN, BM25, and filter checks
  through Caddy, including query recovery after a restart. Object placement was checked directly,
  and the test namespace was deleted. Existing upstream private access controls were preserved.
  Verified: release build, formatting, strict Clippy, and the Rust test suite.

- **perf2 partially merged.** These committed pieces are in:
  - Per-query backend diagnostics.
  - Batched, planned BM25 posting reads for cold queries.
  - Warm strong-consistency WAL checks that run alongside the cached index search.
  - A paused-copier crash test.

  Verified: 149 Rust tests, and compat **121/121 in both modes**.
- **⚠️ Workers stopped by low memory.** The VM ran low on memory (likely the 1M×768 benchmark running
  next to a second worker's build). Claude Code stopped the perf2 and harden workers. Their committed
  work is safe; their uncommitted work is still in their worktrees. They are paused until Kyle says to
  resume.
- **Security audit merged.** An independent pass fixed 11 real issues, each with a regression test.
  - **High:**
    - Scoped `keys` managers could inspect and revoke broader keys.
    - Stale key caches failed open.
    - Array grouping could expand exponentially.
    - Highlights could amplify memory.
    - A computed `id` could corrupt rows and panic RRF.
  - **Medium:** compressed-body limits, vector dimension caps, value and document size caps,
    expression depth limits (with a 512-case proptest harness), and fuzzy and highlight work budgets.
  - **Docs:** `docs/security.md` covers the threat model, a route-by-route auth matrix, limits, and
    how to report vulnerabilities.
  - **Secrets:** no credentials or private hostnames anywhere in git history (targeted scan).
  - **Verified on main:** 143 Rust tests pass, and compat was 121/121 in both modes on the audit
    branch.
  - **Open gaps** (being worked next):
    - **High:** aggregate admission control and namespace-handle eviction.
    - **Medium:** async operations don't resume after a crash; `read_only` isn't serialized with
      writes; historical values aren't revalidated when `filterable` is enabled; and branch pins are
      permanent.
- **Final wave launched:**
  - **Audit:** an independent security and correctness audit, fixing what it finds, covering RBAC on
    every route, path traversal into object keys, DoS limits, WAL and GC safety, panics, and secrets.
  - **perf2:** the R2 warm-path latency, batched cold BM25 prefetch, default tuning, and branch-pin
    reclamation.
- **Perf merged (M5).**
  - **Changes:**
    - Segment reads go through the byte cache with known lengths, so no HEAD requests.
    - A decoded-metadata LRU keeps IVF centroids, FSTs, ID indexes, and filter dictionaries in memory
      (512 MiB default).
    - Segments are searched in parallel on a blocking worker pool, and scalar order-by, aggregates,
      and group_by now stream.
    - Small WAL commits (64 KiB or less) are a **single PUT**: GC later erases the inline payload in
      place while keeping the slot fence. The WAL slot format is now v3, so upgrade all readers
      before writers.
  - **Local 1M×768:**

    | | Before | Now |
    |---|---|---|
    | BM25 p50 | 113 ms | **8 ms** |
    | ANN p50, 32 probes (recall 0.99) | | **23 ms** |
    | ANN p50, default 128 probes | 238 ms | **47 ms** |

  - **R2, 100k×768:**
    - Warm ANN p50 is 466 ms and warm BM25 is 190 ms, which still looks too slow. I'm investigating.
    - Cold ANN takes 1.7 s and cold BM25 0.86 s.
    - Small-commit p50 is 184 ms, down from 1,017 ms.
  - **Integration fixes found while merging with m7:**
    - Highlights lost their source text after indexing, because perf's IDs-only fast path didn't know
      about `compute_attributes`. Fixed.
    - A fail-closed test assumed the cache would miss, so it now checks a cold node.
  - **Verified on main:** 129 Rust tests, and compat **121/121 in both modes**. The Python and
    TypeScript SDK smoke tests pass in both modes.
- **M7 merged: compat is now 121/121 in both normal and forced-indexing modes.**
  - **Pattern filters:** fuzzy, regex, glob, and iglob, with trigram indexes. They also work as ranking
    scores.
  - **Vectors:** sparse f16 vectors with indexed `SparseKNN`, native `i8` vectors, and cosine late
    interaction over multi-vectors (exhaustive).
  - **Highlights:** `Highlight` computed attributes with fragment ranking and offsets.
  - **Branching:** `branch_from_namespace`, with same-bucket copies sharing segments copy-on-write.
  - **Plans:** real `explain_query` output.
  - **Hosted models:** clear errors for `Embed` and model reranking.

  I also fixed a security bug found during the merge: a namespace-scoped key could branch an
  out-of-scope source, because only `copy_from_namespace` checked source access. Both now do, with a
  regression test that fails without the fix. Known limit: branch pins are never reclaimed, so shared
  storage from deleted branches is kept indefinitely (documented in the engine README).
- **Multinode merged.** Every engine and cache setting can now be set in `blowfish.toml`, by CLI flag,
  or through a `BLOWFISH_*` environment variable. Metrics recording is installed before the engine
  starts. Tests and docs:
  - **Multi-node:** `scripts/multinode.sh` runs three nodes on one SeaweedFS bucket behind Caddy
    round-robin and passes **111/111**.
  - **Crash test:** a node was killed and restarted during concurrent writes. All 67 acknowledged writes
    survived, and exactly one conditional update won.
  - **CI and docs:** a GitHub Actions workflow and `docs/compatibility.md`.

  Point-in-time restore isn't implemented, and the docs now say so; the retention window is only a GC
  grace period.
- **Wave 4 launched:**
  - **perf:** cache wiring, decoded in-memory segment structures, parallel segment search, streaming
    order-by and aggregates, single-PUT WAL commits, and R2 cold/warm benchmarks.
  - **m7:** fuzzy, regex, and glob with trigram indexes; sparse and i8 vectors; `Highlight`; branching;
    real `explain_query` plans; and multi-vector search.
  - **multinode:** full config exposure, a three-node compat run on SeaweedFS behind a proxy,
    kill/restart tests, a single-writer-mode check, a compatibility matrix doc, and GitHub Actions CI.
- **M2–M4 merged: blowfish is now a real indexed engine.**
  - **Segments:** immutable segments (columnar docs, ID index plus bloom filter, roaring filter
    bitmaps, and live-row generations) published through epoch-fenced manifests.
  - **Indexer:** a background indexer with row, byte, and age thresholds, tiered compaction, GC with a
    retention window, and cold starts from the manifest plus the WAL tail. A node never replays full
    history.
  - **Indexes:** IVF with RaBitQ (`.bfv`) and BM25 postings (`.bft`, with namespace-wide corpus
    statistics) per segment. Write backpressure returns 429. Recall sampling is reported as
    `blowfish_ann_recall`.
  - **Tests:** fault injection at every storage step (acknowledged writes survive exactly once), and
    differential tests comparing indexed and exhaustive results.
  - **Compat:** **111/111 with indexing forced on** (`BF_INDEX_ROWS=1`). 103 Rust tests pass.
  - **First 1M×768 benchmark (local disk):** recall@10 0.99, ANN p50 238 ms, BM25 p50 113 ms, and cold
    open 10 ms. The latency comes from reads that bypass the cache and from sequential segment search,
    which is the next wave.
- **Extras merged. Compat is now 111/111.** That's the original 96 plus 15 new scenarios recorded from
  turbopuffer.
  - **Async operations:** `POST /v2/namespaces/{ns}/async` plus operation polling, with state kept in
    the bucket so any node can answer a poll. Both current SDKs poll transparently.
  - **`PATCH` metadata:** `read_only` is enforced; pinning is accepted and echoed back but does nothing.
  - **Legacy v1 API shim:** columnar writes, nested query rows, cursor export, and `HEAD` metadata. It
    was tested end to end with the old turbopuffer 0.1.37 Python SDK.
- **Ops merged.** Auth, admin, metrics, packaging, and docs are in:
  - **Auth:** RBAC API keys enforced on every route, plus the super key (`BLOWFISH_ADMIN_KEY`) and
    `--require-auth`. Without a super key, blowfish runs in dev mode with a loud warning.
  - **Admin API:** `/_blowfish/v1/keys` and `/_blowfish/v1/status`.
  - **CLI:** `blowfish keys create|list|revoke`.
  - **Metrics:** Prometheus at `/metrics`, gated by key, or open on a separate `--metrics-listen` port.
  - **Docker:** a 63 MB non-root Docker image, and Compose for a local volume or SeaweedFS S3 (which
    passed the CAS probe).
  - **Docs:** quickstart, configuration, auth, metrics, and operations under `docs/`.
- **Cache merged (M5 library).** It has two tiers: memory (moka) and a checksummed disk tier, read in
  1 MiB aligned blocks. Missing blocks are coalesced into ranged GETs, and concurrent fetches of one
  block share a single request. It also supports prefetch, object-store and cache metrics, and
  turbopuffer-style `cache_temperature`. The engine will use it when the index worker's segments land.
- **Verified on main:** compat **96/96 with auth enforced**, using a key minted by `blowfish keys
  create`. `/metrics` returns 401 without a key and works with the super key, and unknown keys get 401.
- **Compat: 96/96 🎉** blowfish M1 passes every scenario against the recorded turbopuffer fixtures,
  and also when diffed live against real turbopuffer. The official Python and TypeScript SDK smoke
  tests pass. The fixes:
  - Numeric constants in score expressions, `Decay` over signed attributes, and `ForEachUnique` null
    grouping.
  - `rows_remaining` omission and nanosecond datetimes.
  - 400 and 415 for malformed requests, and a JSON error for unknown routes.

  Two deliberate differences, both documented in `compat/README.md`:
  - **Exact metadata counts:** turbopuffer reports 0 until it has indexed; blowfish reports exact counts.
  - **`explain_query` on unindexed namespaces:** turbopuffer errors; blowfish returns a plan.
- **M1 merged: blowfish serves the turbopuffer API.**
  `blowfish serve --storage-url file:///path` (or `s3://bucket/prefix`) works today.
  - **Storage:** CAS on object storage, verified on real R2, with single-writer mode as a fallback.
  - **Writes:** a write-ahead log with group commit that stays serializable across nodes (tested with
    two engines racing on one namespace).
  - **Queries:** every write and query feature in DESIGN.md §2, computed by exhaustive scan.
  - **HTTP:** gzip, turbopuffer-shaped errors, and the official Python SDK smoke test passing.
  - **First compat run:** **84/96 passing**. The fix worker is closing the remaining 12.
  - **Known cost:** each commit is two PUTs (a payload, then a small CAS slot record), so that deleting
    a namespace can physically erase its data. This is a perf follow-up.
- **Wave 2 launched:** compat fixes (aiming for 96/96); RBAC wiring, the admin API, the keys CLI,
  Prometheus metrics, Docker, and docs; and the foyer memory+NVMe range cache (M5).
- **`bf-vector` merged.** It provides vector distance math and the IVF index with RaBitQ.
  - **Distances:** SIMD kernels for f32 and f16, covering cosine and squared Euclidean distance.
  - **Index build:** deterministic seeded k-means, with a two-level centroid tree from 262k vectors.
  - **Codes:** RaBitQ 1-bit codes with correction factors and error bounds.
  - **Format:** checksummed immutable `.bfv` blobs, with coalesced range reads.
  - **Search:** filter-aware, with an exact fallback when the filter is selective.
  - **Quality:** recall@10 is **0.973** on 100k GloVe vectors with held-out queries.
  - **Speed:** on 1M×768 vectors, p50 is 5 ms at nprobe 16 and 20 ms at nprobe 128 (warm, in memory).
    The engine integration comes in wave 2.
- **`bf-text` merged.** It covers tokenization, BM25 scoring, and the immutable posting-list segment
  format.
  - **Tokenizer:** `word_v4` is built on turbopuffer's own published tokenizer crate, `alyze`. It
    handles all 18 languages and every documented tokenizer.
  - **Scoring:** BM25 includes `k3` and prefix matches. It is checked against 715 cases recorded
    from real turbopuffer, 712 of which match. English scores agree to float precision, and the
    other scores are within 1%. The three exceptions are documented in `crates/bf-text/README.md`.
  - **Segment format:** an FST dictionary and 128-posting bit-packed blocks searched with block-max
    MAXSCORE, plus phrase positions and checksums.
  - **Speed:** on 1M docs, the index takes 39 bytes per doc and a query takes 3.9 ms at p50 (in
    memory). The engine doesn't use it yet; that's wave 2.
- **Compat suite expanded to 96 scenarios**, passing 96/96 when run live against real turbopuffer itself.
  New coverage:
  - Namespace listing and cursor pagination, recall, cache warming, copy, and type round-trips (f16
    vectors included).
  - Malformed HTTP requests, gzip, and unknown query parameters.
  - ID-based export.
  - A seeded 2,000-vector ANN recall@10 check.
  - A TypeScript SDK smoke test (`compat/smoke-ts/run.sh <base-url>`).

  Two oracle quirks are now captured in the fixtures: successful copies omit `performance`, and
  `explain_query` returns 400 on a fresh, unindexed namespace.
- **`compat/` merged.** This is the compatibility suite: 81 scenarios driving the official turbopuffer
  Python SDK, with golden responses recorded from real turbopuffer. It has three commands: `uv run compat
  record`, `uv run compat check --base-url ...`, and `uv run compat diff-live`. Each scenario uses a
  throwaway namespace that is deleted afterward, and I verified that no oracle namespaces were left
  behind. Known gaps, queued for a follow-up worker:
  - Scenarios for namespace listing, pagination, recall, and copy.
  - Round-tripped values for more types.
  - ANN recall-based comparison.
  - A TypeScript smoke test (Node isn't installed).
- **`bf-auth` merged.** It provides role-based API keys:
  - **Roles:** turbopuffer's `admin`, `write`, `read`, and `list`, plus blowfish's `metrics` and `keys`.
  - **Scopes:** keys can be limited to namespace prefixes, and can expire.
  - **Storage:** SHA-256 hashed secrets with constant-time checks, kept in the bucket under
    `_system/keys/`, and an external super key.
  - **Delegation:** a key can never create a key more powerful than itself.

  Revocation reaches other nodes on the next background refresh. The library is tested (`cargo test
  -p bf-auth`), but the server doesn't use it yet; it gets wired in wave 2.
- **Wave 1 launched.** Five parallel workers, each in its own git worktree and branch:
  - core (M1: types, storage, WAL, exhaustive engine, and the HTTP server)
  - `bf-text` (tokenizers, BM25, and the posting index)
  - `bf-vector` (distances, and IVF with RaBitQ)
  - `bf-auth` (role-based API keys)
  - `compat/` (the official-SDK compatibility suite, with recorded turbopuffer fixtures)
- **Kickoff.** DESIGN.md approved, with Kyle's decisions recorded in §11: MIT, turbopuffer as the
  upgrade path, built-in role-based API keys and metrics, and single-writer mode for stores without
  conditional writes. The Cargo workspace skeleton and crate boundaries are in place.

## Perf iteration 12 (10M): namespace-wide recluster

`Engine::recluster` repartitions every row into 32 spatial slabs (about 200-row leaves) beside the segments (`Manifest::ann_slabs`);
unfiltered ANN answers from them while they cover the live segments. 10M cold, fresh process: p50 2,916 to 1,082 ms and p90 4,358 to
1,592 ms at recall 0.945 (goal met), 880 to 383 requests, 116 to 47 MB. Details and the offline curves in `docs/benchmarks.md`.

## Milestones

| # | Milestone | Status |
|---|---|---|
| M1 | Walking skeleton: WAL, full API, exhaustive search, compat harness | ✅ done, compat 96/96 |
| M2 | Segments, indexer, and GC | ✅ done |
| M3 | Vector index (IVF + RaBitQ) | ✅ done (perf tuning next) |
| M4 | Full-text index | ✅ done (perf tuning next) |
| M5 | Cache and performance | ✅ done locally; R2 warm-path tuning next |
| M6 | Multi-node, auth, metrics, and packaging | in progress |
| M7 | The "later" list | ✅ done (hosted Embed and model rerank intentionally unsupported) |

## Perf iteration 13: cold BM25 at 1M (branch `wt/perfiter13`)

- Cold BM25 over R2 from this VM went from 839 / 1,080 / 1,425 ms (p50 / p90 / p99, fresh process) to 673 / 923 / 1,167 in a same-session A/B,
  with 14.7 MB per query down to 4.3 MB and overlap@10 against exhaustive BM25 at 1.0000 over 1,000 queries. Goal (p50 395 or p90 476) not met from
  this VM; the chain is five hops instead of seven, so in-region it projects to about 260 to 330 ms.
- New: text segment version 4 (records beside postings), manifest text headers, `manifest-latest` copy, window-pruned posting reads, segments
  processed concurrently. Older segments and namespaces keep working. Details and next steps: `docs/benchmarks.md`, "Iteration 13".
- New namespace under `scale/bm25/` (`msmarco-1m`, 1M MS MARCO passages, 9 segments).
- Iteration 14 (memory), partial: jemalloc (`bf-alloc`) with stats and an optional heap profiler; segment rows, build concurrency, unindexed tail, and
  recluster slab size follow the memory limit; `IndexBuilder::build_owned`. 1M recluster peak RSS 8.4 GB to 2.5 GB; 1M ingest fits 4 GiB (3.4 GB), 3M ingest still
  OOMs at 1.5M rows (compaction working set and text statistics). 10M on c7gd.large not validated. Cold BM25 at 1M in-region: 380 / 526 ms fresh, 301 / 369 cache-cold,
  overlap 1.0. Details: `docs/benchmarks.md`, "Iteration 14 (memory)".
- Iteration 15 (memory): 10M loads and reclusters on a c7gd.large with swap off, no OOM: ingest peak 2.26 GB (VmHWM), recluster 1.76 GB (target 3.5 GB). Packed f16 index
  builder (`build_packed`), vectors packed through compaction, streamed text statistics merge, scans bypass the block cache, flat BM25 postings, smaller recluster sample.
  Cold ANN at 48 probes, 10M on the large: 769 / 973 ms fresh, 623 / 740 cache-cold, recall 0.9545. Ingest took 11,568 s (864 docs/s average, decaying with size).
  Details: `docs/benchmarks.md`, "Iteration 15 (memory)".
- Iteration 16 (ingest): ingest stays flat as the namespace grows. 10M on a c7gd.xlarge loads in 2,222 s (4,501 docs/s average, 4,540 over the last 1M against 4,187 to 4,683
  at 1M) instead of 4,704 s (2,126 average, 921 over the last 1M); on the c7gd.large 3,427 s instead of 11,568 s, peak RSS 2.3 GB. Per-segment ID filter (`idfilter.bff`: range plus a
  24-bit Bloom, so existence checks no longer read ID lists), bulk loads flush at three quarters of a larger unindexed limit (memory / 8) and defer compaction to 1,024 segments (each
  row built once), the text statistics merge runs in parallel beside the builds, and the ANN directory layouts are written together. Recluster (2,967 s, 1.2 GB) and cold ANN
  (600 / 751 ms cache-cold, recall 0.956) are unchanged. Projection: about 6 hours for 100M if flat, 10 to 14 hours with the remaining linear terms (statistics object, directories,
  manifest). Details: `docs/benchmarks.md`, "Iteration 16 (ingest)".
- Iteration 17 (100M): cold and warm ANN at 100M, in-region on a c7gd.2xlarge. Cache-cold p50 / p90 at 64 probes (recall@10 0.954) went from 2,677 / 2,953 ms to 1,164 / 1,348,
  fresh process from 3,366 / 4,111 to 1,228 / 1,411, warm from 378 / 425 to 168 / 201 (48 probes: 949 / 1,131 cache-cold, 1,047 / 1,223 fresh, 123.5 / 142.9 warm at recall 0.941).
  Bytes per cold query fell from 327 MB to 163 MB. New: a paged slab directory (a 4 MB header with one one-bit code per cell, then one page per cell of about 24 clusters; `repage` adds it to
  an existing recluster in 39 s), hints that drop the layouts not in use, a manifest read that lists only what follows the fixed-key copy, directory pages and scan reads that start from the
  hint before the manifest arrives, scans that run while a cold query's reads arrive, and namespace-state clones that share the segment list. Cold targets met (1,200 and 1,500 ms); warm
  at 64 probes misses its 150 ms target. 10M does not regress (cache-cold 561 / 683 against 665 / 911, warm 43.2 / 55.8 against 47.4 / 59.0). Details: `docs/benchmarks.md`, "Iteration 17 (100M)".
- Iteration 18 (100M warm and manifest): warm p50 / p90 at 100M and 64 probes (recall@10 0.954) went from 163.0 / 195.3 ms to 99.7 / 162.8 (48 probes: 119.6 / 138.0 to 72.6 / 90.4). Warm
  queries used about two of eight cores: the scan stage's per-slab tasks were polled from one future, and cache-hit reads never yield, so their copies and decodes ran on one thread. Each task now
  runs on the runtime. Also: adaptive jemalloc decay (1 s while writing or building and for 15 s after, 30 s while only querying; no measurable warm gain alone), a cheaper `PlaneQuery`
  construction, and a compact `manifest-latest` copy without per-segment text headers (375 KB instead of 3.4 MB at 100M; written on publish, `examples/readercopy.rs` for older namespaces; older binaries
  read it unchanged). Cold 100M did not move beyond noise (1,201 / 1,391 cache-cold, 1,243 / 1,370 fresh at 64 probes); 10M does not regress (533 / 656 cache-cold, 680 / 907 fresh, 36.6 / 50.8 warm).
  Details: `docs/benchmarks.md`, "Iteration 18 (100M)".

## SDK compatibility: retry and backpressure headers (branch `wt/sdkcompat`)

- Every 429 and 503 now carries `Retry-After` (whole seconds, at least 1) and `retry-after-ms`; `x-should-retry` is `true` on 408, 409, 429, 502, 503, and 504 and `false` on 500.
  For the unindexed-WAL limit the delay is the backlog divided by the indexer's smoothed throughput, clamped to 0.5 to 30 s (1 s before the first publish).
  `ApiError` gained `retry_after_ms` and `should_retry` (builders `with_retry_after_ms`, `with_should_retry`); `HttpError` renders the headers.
- Tests: Rust (`backpressure_429_carries_retry_headers`, `retry_headers_by_status`, `drain` unit test); `compat/src/compat/sdk_retry.py` (4 scenarios, the official Python SDK sync and async
  retrying a 429 and waiting the advertised time) and a TypeScript smoke section, both against a second server with a 1-byte limit that `scripts/compat_both.sh` starts in each mode.
- Audit of every behavior the SDKs rely on: `docs/research/sdk-compat-audit.md`; open items in `SPEC.md` section 2.
- `scale_load.py`: one limiter shared by all in-flight threads, honors `retry-after-ms` / `Retry-After` (also on 503), full-jitter backoff, gradual ramp-up, and reports 429 / 503 counts and
  sample header values in its progress line. The checkpoint format is unchanged (one optional `retries_503` field).

## D1: one ANN object per segment and slab

I write one `ann.<column>.bfa` object per vector attribute, with resident directory metadata and dense
membership, checksummed leaf blobs followed by their codes in locality order, one vector region, and a
version-2 footer. I removed the ANN `.bff` and `.bfb` writers, the plain/block layout choice, the block
backfill, and the old per-segment ANN planner. Flat and paged slab directories keep their encodings.

I extended `reindex` and the background upgrade to convert every legacy ANN object, including fast-scan,
flat, and pre-compact indexes, without retraining. Each fenced publication installs `annv2:` files and
retires the old index and fragment entries. Slab batches can resume before the final directory is ready.
I also fixed per-attribute cleanup after a concurrent replacement and resident generation adoption when
successive batches have no complete directory. Mixed segment formats can temporarily use document scans;
I document that migration latency limit in operations. Document vectors remain for D2.

I raised the bucket and manifest fences to 3. The CLI reports current objects separately from legacy
code layouts, and a dry run opens storage read-only, leaving an older bucket's marker unchanged.

Validation: `cargo fmt`, strict clippy over `bf-vector`, `bf-engine`, `bf-storage`, `bf-wal`, and `blowfish`,
and their tests (224 passed, 4 ignored). The compatibility suite passes 121/121 in both normal and forced
indexing modes, both TypeScript smoke runs pass, and the Python compatibility unit tests pass 9/9.
I cover exact code/vector preservation, f16/f32/i8, filtered queries, sparse slab IDs, corrupt leaf blobs
and footers, older headers, concurrent publication, resumable slabs, and idempotence.


### D1 measurements

I measured 200K-row, 1,024-dimensional f16 namespaces against the parent: live indexed bytes/row fell
from 4,602.05 to 4,420.90 on synthetic data, from 4,599.68 to 4,419.72 on the NQ embedding slice, and
from 7,015.65 to 6,652.72 after recluster. ANN objects fell from 3 to 1, and from 15 to 7 with six slabs.
The upgrades wrote 443.07 / 442.83 / 889.21 MB in 3.11 / 4.80 / 10.19 seconds, at 911 / 878 / 875 MiB RSS.

I used four alternating old/new query rounds on shared CPUs 6–7. All 3,072 paired warm responses and
60 paired cold responses matched IDs and scores; recall@10 stayed identical. Median instructions/query
changed +0.18%, +0.15%, and -0.45%, and latency stayed within the observed spread. Cold requests fell
in every case. Synthetic unfiltered reads grew 6.0% (4.3% reclustered), while NQ unfiltered reads were
nearly flat and filtered bytes fell 9.5–24.2%; I document that coalescing/alignment tradeoff explicitly.
Details and reproduction: `docs/benchmarks.md`, “Round D1”. The full 2.68M NQ corpus remains unmeasured.

## 2026-11-23 — BM25 round 2

I add exact block-max MaxScore candidate selection, direct window metadata, and one-pass accumulation
when every selected posting list is available. A bounded cache keeps normalization maxima per row
window, independent of IDF and query frequency, and resets when normalization parameters or average
length change. I retain reference f32 addition order, prefix semantics, live-row filtering, and ties.
The text crate also exposes a shared top-k score floor for disjoint live segments. Existing segment
formats and the bucket fence stay unchanged. Property tests and targeted regressions cover long
posting lists, broad prefixes, changed statistics, and concurrent segment searches.

I wire the shared floor across engine BM25 segments and apply the engine's existing fanout rule,
reducing worker handoffs as concurrent queries increase. Independent multi-query branches execute
together, and RRF's ANN branch starts while text statistics load. Explicit ID-only projections use
compact IDs without hydrating document columns. I compare hybrid and RRF results with the exhaustive
evaluator across indexed rows and the WAL tail. Formatting, clippy with warnings denied, and all
172 tests in `bf-text` and `bf-engine` pass; three benchmark tests remain ignored.

I extend the local harness with measured-pass perf counters or call stacks, selectable client counts,
and elapsed-time throughput summaries. An aligned NQ workload generator emits BM25, ANN, two-list
multi-query, and server-side RRF requests from the prepared benchmark data. Profile outputs stay
under `.scratch/`, and profiler attachment uses the harness's exact server PID.

I retain validated dense frames in a separate 8 MiB CLOCK cache, preserving the sparse cache's own
8 MiB allowance. This avoids repeating common-word decoding and range-cache bookkeeping. Sparse
partial bounds use f32 storage; the conservative margin covers rounding in both partial and final
sums, while result scoring keeps its reference operation order. New regressions verify cache
budgets, sparse-frame protection, changed statistics and masks, and exact rankings with interleaved
dense and sparse terms. All 175 tests and both compatibility modes pass. The harness also records
peak server RSS and keeps perf's build-ID cache under the run's scratch directory.

I measure the production-profile binaries in A/B/A/B order on the same immutable 1M MS MARCO store.
Server instructions fall 72.6% at one client and 74.2% at 16 clients; 16-client throughput rises
from 50.2 to 99.9 queries/s. Median warm p50/p90 is 18.4/42.4 to 11.3/21.8 ms, with substantial
wall-time variation recorded in the benchmark doc. Both new p50 repeats are below 13 ms; the
18 ms p90 target remains open. Peak c16 RSS rises from 582 to 640 MiB. The 25 ms local facade
measures 258/372 to 251/366 ms cold, within the observed variation. All 12,240 responses match
exhaustive IDs and baseline scores exactly across the 1,000 unique queries.

On 100K NQ, two-list hybrid instructions fall 31.8%, and RRF instructions fall 32.1%; cold RRF
moves from 335/392 to 303/366 ms, with reads falling from 233 to 193 per query. All NQ lists,
scores, and independently fused RRF results match. Full methodology, paired repetitions, cache
budgets, and the remaining p90 gap are in `docs/benchmarks.md`, "BM25 round 2". I update only the
README's local BM25 paragraph; the in-region figures retain their existing measurements.

## 2026-11-24 — v0.1.15 hardening (H2)

Shipped in v0.1.15. SIGTERM now stops every background job (indexer, compaction, upgrades, recluster, GC,
and the recall sampler) within seconds; a recluster build used to hold shutdown for minutes, and NQ now
stops in 0.1 s. The recall sampler skips its first interval after startup and then waits at least 50 times
its last run, so a restart no longer rereads every row (about 5.5 GB on NQ). An end-to-end upgrade from a
real v0.1.14 bucket found and fixed a blocker: v0.1.14 cluster blobs carry no checksum, and main rejected
them, so every ANN query failed after upgrading. The read-cache tests now count request waves by
dependency instead of timing. Upgrade steps and timings are in `docs/operations.md`, "Upgrading to v0.1.15".

## 2026-11-24 — BM25 round 3

`bf-text` probes dense posting caches only for selected windows, caches per-term normalization summaries
inside the existing 8 MiB budget, sweeps posting frames in one pass, and reuses directory endpoints. On a
10-core Apple M4, warm 1-client p50/p90 moves from 1.70/3.10 to 1.47/3.00 ms and 16-client throughput from
506 to 520 q/s; VM instructions per query fall 8.0% (1 client) and 5.9% (16 clients). All 17,840 checked
responses match exhaustive results exactly. Details in `docs/benchmarks.md`, "BM25 round 3".

## v0.1.14 in-region rerun: harness

- Added a checkpoint-only S3 copy runner for the 10M vector, 100M vector, and 1M MS MARCO namespaces. It copies current manifests, live files, matching ANN hints, and bucket format markers beneath `v014/`, rejects an uncheckpointed WAL tail, and checks source stability after copying. Retired objects and checkpointed WAL are excluded.
- Added a bounded fresh-process, cache-cold, warm c1, and warm c16 runner using the existing cold-query and warm-query methods. Results include exact-truth overlap, NumPy percentiles, throughput, and server RSS high-water marks. The existing cold runner now bounds child shutdown, readiness, and client subprocesses.
- Validation: formatting, workspace clippy with warnings denied, all 263 Rust tests, three checkpoint-copy regressions, and Python syntax checks pass. Performance measurements and cleanup are recorded in the following rerun entry.


## v0.1.14 in-region rerun: results

- Archived release code only; copied 17,073 current-checkpoint objects (921.2 GB) beneath `v014/`, with originals unchanged. Vector upgrade wall time: 385.7 s at 10M and 9,379.9 s at 100M. Shared text migration completed MS MARCO in 96.3 s and 10M in 742.1 s. The 100M text upgrade took 11 h 33 m end to end, including an AWS spot interruption; migration resumed from durable state without losing rows or changing geometry.
- 10M, 48 probes: 625.5 / 924.3 ms fresh, 454.3 / 533.6 ms cache-cold, and 18.2 / 25.7 ms warm; recall@10 0.9525, and 216.1 queries/s at c16. Both 48- and 64-probe arms and an actual 4 GB `c7gd.large` cold check completed.
- 100M, 64 probes: 1,251.6 / 1,429.1 ms fresh and 1,149.3 / 1,341.7 ms cache-cold. The 8 GiB cache warm prewarm OOMed under the required 10 GiB cgroup; reported warm fallback uses 7 GiB (150.0 / 228.5 ms, recall 0.9540), slower than prior warm results. A separately labeled 12 GiB memory diagnostic is in `docs/benchmarks.md`; it does not replace the constrained results.
- MS MARCO 1M: 249.4 / 449.1 ms fresh, 206.5 / 261.2 ms cache-cold, and 11.2 / 14.2 ms warm, with overlap@10 1.0000 over 1,000 exact-reference queries.
- Normal release GC reclaimed 705.9 GB. Retained `v014/`: 27,202 current objects, 1,113,976,881,229 bytes, about $23.86/month. Estimated run cost including a $5 S3 request reserve: $10.99. All three sequential instances, root volumes, the key pair, and the security group are gone; the spot request is closed, and no incomplete copied-prefix uploads remain. Object-tagging and bucket-version inventory permissions are unavailable, as documented.
- Validation: formatting, workspace Clippy across all targets with warnings denied, 263 Rust tests passed (four ignored), three copier regressions, Python syntax, exact-reference coverage, response-ID checks, and source checkpoint/ETag stability. Full methods, comparison tables, upgrade accounting, provenance, and limitations: `docs/benchmarks.md`, “v0.1.14 in-region.”
