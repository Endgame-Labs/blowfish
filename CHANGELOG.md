# Changelog

Notable changes per release, newest first. Dates are Pacific time (PT); details and benchmark methodology are in [docs/benchmarks.md](docs/benchmarks.md).

## [Unreleased]

## [0.1.189] - 2026-12-13

### Changed

- Cold BM25 reads of a text index file (`.bft`) cache in blocks four times the configured size (1 MiB by default), so a cold query's terms share more GETs with the queries before it. On the 1M MS MARCO fixture from an in-region host, 100 cold queries issue 266 GETs instead of 650, the cold p50 goes from 29.6 to 10.6 ms, and the p90 of the 60 queries after the first 40 from 39 to 12 ms (under a 64 MiB memory cap the late p50 goes from 34 to 10 ms). The memory tier holds 8 percent more bytes, and the first query fetches 33 MB instead of 9 MB. Warm throughput at 16 clients is unchanged. Vector and document files keep their block sizes.

## [0.1.188] - 2026-12-13

### Changed

- The sync of the unindexed tail's BM25 state after a write is 2 times cheaper (a 1,000-row append on a 300,000-row tail: 18 to 23 ms down to 10.5 to 15 ms of one thread, and the sync stage's p90 in a live query mix 1.4 to 2 times lower). The prepared tail keeps its slots in shared chunks of 4,096, so the next snapshot copies only the last chunk (and the chunks a replacement or delete touches) instead of all rows, and the per-write term counts are keyed by hash and found without sorting strings. Scores are bit-identical.

## [0.1.187] - 2026-12-13

### Changed

- A query ordered by `id` with a glob, `IGlob`, or regex filter and a limit reads the first block of live rows while the trigram plan reads. Once the plan has opened the index, one block's worth of the segment's first live rows (at most two blocks, in the order asked) is verified beside it; when it holds `limit + offset` matches, those are the segment's first matches and the query ends there, dropping the plan's reads. Otherwise the plan answers as before, and the block it read is in the cache. A common pattern no longer pays the index's sequential reads before it can stop at its limit: on S3 at 200,000 rows (10 segments), the 8-character common `IGlob` that TR3 measured at 882 ms, 21 requests, and 1.84 MB takes 562 ms, 20 requests, and 0.78 MB. No format change and no setting. Details in [docs/benchmarks.md](docs/benchmarks.md) (Round TR4).

## [0.1.186] - 2026-12-13

### Changed

- A long case-insensitive pattern uses the trigram index. An `IGlob` or `(?i)` regex (of any length, and any with a wildcard: a glob's regex was too big to enumerate its case variants, so it matched every row) now looks up the folded trigram map for each window of three characters of its literal pieces, spelled as the index spells them (lowercase, with the sigmas, the long s, and `İ` handled so no true match is dropped). At 200,000 rows on S3, an 8 to 32 character `IGlob` or a `(?i)` alternation reads 14 to 22 times fewer cold bytes (49 to 62 MB down to 2.8 to 3.6 MB) and answers 2.2 to 3.4 times sooner. A common 8-character `IGlob` reads about 10 percent more (the index's bitmaps, where main scanned the first rows and stopped). No format change. Randomized IGlob and `(?i)` patterns of 1 to 40 characters, ASCII and not, are checked against a full scan, and the cold-index tests now cover fuzzy queries, block edges, a fence longer than the first read, and a flipped fence length.

## [0.1.185] - 2026-12-12

### Changed

- A cold glob, regex, or fuzzy query reads a map's key blocks it needs, not the whole key table. The trigram index is written in a new format, `BFTG0004`: each map's keys are in blocks of 256 (about 4 KiB), with a fence (each block's first key and where it sits) at the start of the file, which the first read lands, and a CRC on the fence and on each block. A cold query reads the fence and only the blocks its trigrams fall in. On S3 at 200,000 rows of 600-byte text (10 segments), an absent glob reads 4.5 times fewer bytes (4.64 to 1.04 MB), a rare glob 2.0 times fewer (6.43 to 3.17 MB), and a common glob 1.9 times fewer, with the first-query time level or lower; requests go up by about 1.3 to 1.6 times. The first read of the index is now a fixed 64 KiB (it was up to 1 MiB). Older indexes (`BFTG0001` to `BFTG0003`) read as before until compaction rewrites them. **Downgrade:** a binary older than this one cannot read a segment written by this one (its trigram index is refused), so downgrading needs the pattern attributes' indexes rebuilt.
- The pattern planner drops impossible branches before it fetches any bitmap: a conjunction with a missing trigram, an empty part of a concatenation, an empty branch of an alternation, and a fuzzy query with too few present trigrams read none of their bitmaps, and a plan that is empty everywhere reads none at all. The answer is the same (checked against about 1,100 randomized patterns); a rare glob or alternation makes 29 to 40 percent fewer requests (83 to 59), and the bytes are level.

## [0.1.184] - 2026-12-12

### Changed

- BM25 over the unindexed tail scores integers instead of comparing term strings. A row's cached analysis now holds one word per distinct term (a 48-bit hash and a 16-bit count) instead of the term text, so the scoring loop does a binary search over `u64`s with no string compares, and each analysis is smaller. Scores, counts, and document lengths are bit-identical: a per-namespace registry of the tail's distinct terms proves which hashes belong to one term, a hash shared by two terms falls back to checking the row's tokens, and a count over 65,535 is kept in full (never saturated). Measurements are in `docs/benchmarks.md` (Round TH1).
- A burst of BM25 queries on a tail whose statistics were dropped (after a drain or a schema change) now does the rebuild once. Every query that started before the first one published used to count the whole tail itself and throw its copy away, so eight concurrent queries on a 300,000-row tail tokenized it eight times; now one counts and the rest wait for its result (a builder that is cancelled or panics hands over to the next query). Each new row is also tokenized once instead of twice: the count's tokens make the row's cached analysis too. A prefix query finds its terms with a range scan of a sorted index instead of a pass over every term of the field, and a namespace whose older segments have no text index now gets the same registry, so its prefix queries no longer re-tokenize every tail row to confirm a match. Eight concurrent queries after a drain took 1.1 to 1.7 s and 6.7 to 10 s of CPU, against 1.3 to 7.5 s and 8 to 50 s (instructions 3 to 5 times fewer over the run). Measurements are in `docs/benchmarks.md` (Rounds TH1 and TH1b).
- A query that orders by `id` alone skips segments that cannot beat the rows it already holds. Segments are opened by their lowest possible ID (highest for descending); once `limit + offset` live rows are held, every segment whose ID range lies past the k-th best ID is not opened. Each new segment records its lowest and highest ID in the manifest (`id_range`, additive, but an older binary rejects a manifest that carries it: do not downgrade below this version after it has written to a bucket; older segments count as "could hold anything" unless they are a consecutive run). Segments whose ranges overlap are still opened together, in at most three waves. On 200,000 rows in 10 segments over S3, time-ordered IDs: unfiltered cold queries 2 to 4.7 times faster (3 to 2.5 times fewer bytes), a 1-in-10 filter up to 2 times; random IDs: 2 times fewer bytes and the same time. Details in `docs/benchmarks.md` (Round IE2).

## [0.1.183] - 2026-12-12

### Changed

- A cold glob, regex, or fuzzy query reads a small part of the trigram index instead of the whole file. The first query used to fetch the whole index (19 MB per 20,000-passage segment of 600-byte text) before it read any bitmap. It now reads the directory and the start of the file together, then each map's keys and where each bitmap sits (about 16 bytes a trigram), then only the bitmaps the pattern needs, as exact ranges merged when at most 64 KiB apart. A first query that matches nothing reads 16 times fewer bytes at 150,000 rows of text (125 MB to 7.9 MB across its segments), and a rare pattern 11 times fewer. The first query is up to 2 times faster on S3 when the pattern is absent, and level where verifying candidate rows dominates. No setting, and warm queries are unchanged. New trigram files are written in a checked form (`BFTG0003`): a CRC-32 over each map's keys and tables and one after each bitmap, so the ranged read, which skips the block's own CRC, still verifies every byte it uses (damage is an error, never a short answer). The file is 0.9 percent larger (4 bytes a trigram). Older trigram files (`BFTG0001` and `BFTG0002`) keep the old whole-file read, which the block CRC checks, until compaction rewrites them; a version before this one cannot read the new form.

## [0.1.182] - 2026-12-12

### Changed

- The shared BM25 tail stays fast when the analysis cache is under pressure. An evicted analysis used to leave its slot in the shared tail dead for good (and an upsert of identical content left a stale one), so every later query paid a cache lookup per dead row, and a row the cache lacked was analyzed and admitted again, evicting rows the tail held alive. Readers now count their misses and analyze a missing row for themselves without admitting it, and once the misses have paid for it the tail is rebuilt with those slots made good (one repair runs at a time per tail, it admits in stages and stops at the first the cache does not hold, and a repair that does not stick, because the cache has no room, doubles the wait for the next up to a bound, so it recovers when the pressure lifts). With the cache holding half of a 300,000-row tail's analyses, one reader runs **1.9 times faster** (714 to 380 ms) and four readers 1.95 times (2.9 to 1.5 s per batch); with no pressure and in live appends it is level (live peak RSS +2.6 percent), with identical scores. No setting. A one-pass lookup of all query terms in a row was measured and did not pay. Round TW5 in [docs/benchmarks.md](docs/benchmarks.md).
- A query that orders by `id` alone (either direction, no per-group limit) reads only as many rows as the answer needs. Each segment's rows are in ID order, so its first `limit + offset` live rows hold everything it can contribute; before, every row the filter kept was read and ranked. A glob, case-insensitive glob, or regex filter also stops verifying: the trigram index narrows the rows, and their stored text is checked in at most three sequential waves (one block, a wave sized from the first one's hit rate, then the rest) until enough match, so a rare pattern costs at most two round trips more than before. The waves spend on the same value-dictionary rental as the full path (a resident dictionary is compared first, and the block bytes they decode count toward buying it), and the segments' waves overlap. Over 200,000 rows on local files, a cold `id asc, limit 10` glob or regex that matches 1 row in 10 runs 7 to 10 times faster (827 to 26 requests, 8.6 to 5.7 MB, the rest being the trigram index) and 18 to 26 times faster warm; with no filter it runs 22 times faster cold (3.1 MB to 264 KB). Rare and absent matches read the same bytes or fewer. The same rows, in both directions, with deletes, replacements, and the WAL tail; segments that mix integer and string IDs are read in full. No setting. Round IE1 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.181] - 2026-12-12

### Changed

- A glob or regex filter over a filterable string attribute is matched once per distinct value of the segment's value dictionary, and the rows of the values that pass are the answer, instead of verifying every trigram candidate's text. The same rows (arrays pass when any string does, missing values and negations as before). Over 200,000 rows with 10 or 1,000 distinct values, a warm case-insensitive glob runs 25 to 45 times fewer instructions (1,085 M to 43 M at 1,000 distinct), a warm regex 7 to 15 times fewer, and a case-sensitive glob 1.7 to 1.9 times fewer; the first query is 2.3 to 29 times faster in memory storage. At 100,000 distinct values the choice stays with the trigram index (level, +2 percent instructions). The choice is per segment from bytes the code already knows (ski rental between the dictionary and the trigram index, then between the dictionary and the candidates' docs blocks), with no new setting. No cold S3 win was measured: the first query's 5 to 9 s floor is shared by both paths. The choice corrects itself: a glob narrowed by an `And` to a few rows verifies them instead of matching every distinct value; a dictionary the cache cannot hold is never bought, and one evicted after it was bought restarts its rental (so the cost stays under twice the better choice); one unit (bytes of JSON decoded) prices both sides; a decoded dictionary is charged its measured size, not 32 times its stored bytes; and the trigram builder's two 8 MiB tables are counted as foreground memory. At 100,000 distinct values the dictionary is now bought after a few queries and then runs a case-insensitive glob 3.5 to 14 times fewer instructions.
- Building a trigram index uses an integer key for ASCII windows (a direct table, with the exact and lowercase keys rolled in one pass) instead of a `String` per window. The bytes written are identical. A 40,000-passage build takes 3.8 to 5.1 times less time (27.8 to 5.5 s and 31.2 to 8.2 s in two runs on a loaded VM), at up to 16 MiB of tables per active build.

## [0.1.180] - 2026-12-12

### Changed

- A stitched Euclidean walk now treats each far tier on its own instead of giving up on all of them. A delta whose rows the hub's frame would code more than 2 times coarser keeps its own codes at full resolution, and the walk codes the query in that frame too and adds each frame's half squared distance to the center back, so every tier is on the scale of the true half squared distance; the other deltas share the hub's frame as before (before, one far delta un-stitched every delta). A stitch that cannot be built at all (graphs under different rotations, or rows past the norm limit in the hub's frame) is remembered per member set, logged once at info, counted in `blowfish_warm_graph_stitch_refused_total`, and never retried (before, it was rebuilt every 20 s, re-reserving memory and re-coding every row, only to fail the same way). The re-coding writes straight into its final arrays, with no allocation per row, and the memory estimate for its peak now matches a measured Euclidean build (a new test). Re-coding refuses graphs whose rotation seeds differ, so a future per-graph seed cannot corrupt scores silently, and it stops when the build is cancelled. Cosine, and Euclidean tiers that share the hub's frame, are unchanged. No setting. Round WG1c in [docs/benchmarks.md](docs/benchmarks.md).
- A stitch or one-bit build that was cancelled for a moment can no longer be installed with skipped rows. The build workers skipped rows while the cancel flag was up, and the final check read the flag again, so memory pressure that passed in between let a stitch with zero rows through (a zero row scores as if on the hub's centre, and zero ratios pulled a far tier into the hub's frame). The first cancel is now latched, in the re-coding, the mean, the one-bit codes, and the bridge loop, and the build errs as interrupted and is retried. A refused tier set is also checked before `schedule` spawns a task for it, the query rotation of an own-frame tier is built once per stitch instead of per query, and the refusal tests now check what their comments say. Round WG1d.
- BM25 and hybrid queries over an unindexed tail share the tail's per-row analyses between queries instead of gathering them again for each one: a query on an unchanged snapshot reuses them as they are, and the next snapshot extends them by diff (analyzing only the rows that changed). On a 300,000-row tail one reader runs about **2 times faster** (101 to 142 ms down to 46 to 77 ms), four readers about 2 times, and live p50 with four clients and appends **1.5 times** (202 to 133 ms), with identical scores and peak RSS within 5 percent. The shared rows are weak references, so the analysis cache still decides what stays resident.

## [0.1.179] - 2026-12-12

### Changed

- The warm graph serves Euclidean and f32 namespaces, not only cosine f16. On 1,000,000 SIFT rows (128 dimensions, Euclidean, f32; one `m7gd.2xlarge`, both servers on the same box, three alternating 24,000-request passes at 16 clients), warm queries run **6,233 against 3,730 q/s (1.67 times)** at recall@10 of 0.9951 against 0.9960 (10,000 queries), with p50 1.04 against 1.52 ms. On 500,000 NQ rows re-declared Euclidean f32 (1,024 dimensions) they run **12,705 against 3,080 q/s (4.1 times)** at 0.9724 against 0.9674. Euclidean f16 on SIFT is 1.6 to 1.9 times. The graph is the same one cosine uses, with these differences for Euclidean: a row keeps its own magnitude, its half squared norm is stored beside its codes (4 bytes a row, which the memory reservation charges to every graph), the codes are translated by the mean of the first cluster read, and a row or query whose squared norm is over 1e30 (or not finite) is left to IVF so nothing overflows into NaN. Cosine f16 is unchanged (the same walk costs 154.8 against 156.8 microseconds a query at a fixed effort, with no change to the codes it builds). The `cosine_distance` gate and the f16 gate in the engine are gone, and so is the cosine-only check on the typed ID-only path. No setting, no format change. Round WG1 in [docs/benchmarks.md](docs/benchmarks.md).
- A stitched walk over a Euclidean hub and its delta tiers now scores every tier in one coordinate frame. Each Euclidean graph translates its rows by the mean of the first cluster it read, so a delta's codes were in another frame than the hub's, and one query scored against both mixed them: with tiers about a spread apart, recall@10 of the new rows fell to 0.05 to 0.19 (one graph over the same rows: 0.83 to 0.96). The stitch now re-codes each delta's rows in the hub's frame when it is built (a derived copy, about the size of the delta's codes, charged to the stitch's reservation), so the walk, the bridges, and the one-bit screen all compare like with like, and the recall of the new rows matches one graph over the same rows within 0.01. A tier whose rows would code more than 2 times coarser in the hub's frame (its data lie far from the hub's) is not stitched and keeps its own walk. On SIFT1M with 900,000 rows indexed and 100,000 appended, recall@10 of the new rows is 0.9985 (0.9947 before), at the same speed (9,515 against 9,005 q/s, within the VM's noise). Cosine is unchanged, and the cosine entry point is no longer normalized a second time, so its codes are again byte-identical to main's. Round WG1b in [docs/benchmarks.md](docs/benchmarks.md).
- BM25 and hybrid queries on a namespace with an unindexed tail are about 3 times faster at a 300,000-row tail (one reader 330 to 112 ms, four readers 1.43 s to 0.45 s per batch, three alternating pairs), with identical scores. Scoring the tail was one thread walking every row, looking each up in a map of 300,000 entries that every query rebuilt; the rows are now kept in a flat list in the tail's own order (one pointer check per row, no map), and scoring fans out over the query pool with each chunk keeping its own best rows, merged under the same total order, so the answer does not depend on the split. During live appends with four BM25 clients, p50 fell from 296 to 199 ms (1.5 times, five alternating pairs). The analysis cache also charged each row 3,400 bytes against 2,250 held; it now derives the charge from the sizes of what a row allocates (checked against the allocator by a test), so the same cache budget holds about 1.3 times as many rows, and peak RSS in the live runs was 7 percent lower in the median, not higher. No setting. Round TW3 in [docs/benchmarks.md](docs/benchmarks.md).
- A trigram index stores each bitmap with run containers where those are smaller. Over rows in id order (an ordered category, sequential ids, or paths and emails that count up) the trigram bytes fall by 70 to 99.6 percent (40,000 rows: 1.33 MB to 0.40 MB for counting ids and paths, 288 KB to 1 KB for a four-value column); random passages shrink 0.1 percent, so nothing else changes. Run containers are part of Roaring's portable format, so the file format is the same and every earlier reader opens these files unchanged (a test decodes them through the ordinary reader). Build time and instructions per query are level (40,000-row build 8.6 to 9.3 s against 8.7 to 10.2 s before; the 20,000-row query harness gives the same instructions to within 1 percent). No setting. Round RO1 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.178] - 2026-12-11

### Changed

- Glob and regex filters verify each candidate row against a matcher compiled once, not once per row. A case-insensitive glob over every row of a 40,000-row segment takes 0.11 s instead of 9.4 to 12.2 s (96.9 G to 0.4 G instructions), a case-sensitive glob 2.6 ms instead of 310, and a regex 3.5 ms instead of 38 (warm), and the first glob or regex query on a cold segment is 1.6 to 2.3 times faster. The rows and errors are the same (Round PV1 in [docs/benchmarks.md](docs/benchmarks.md), which also reports that verifying a small candidate set directly instead of opening the trigram index was 1.5 to 8.8 times faster cold in memory but level on S3, so it was not kept).
- BM25 and hybrid queries on a namespace with an unindexed tail are 1.8 times faster at a 300,000-row tail (one reader 680 to 370 ms, four readers 2.63 to 1.6 s per batch), with identical scores. During live appends with four BM25 clients, p50 fell from 425 to 244 ms (1.7 times, three alternating runs, 150,000 rows preloaded and 40,000 appended), and the 40,000 appends finished 1.2 to 1.8 times sooner; peak RSS is the same within 1 percent in the median. Each query used to walk every tail row and binary-search every query term in it to fold the tail into the document count, total length, and document frequencies (about 360 ms at 300,000 rows). The namespace now keeps those counts for its tail, per text field, and updates them by diffing the tail against the one it last counted, so a query reads its few terms from a map and only changed rows are analyzed again. The counts are integers, so scores are bit-identical (a randomized test with inserts, replaces, deletes, and drains compares them with a fresh walk). The index holds one entry per distinct term in the tail, and lets go of the old tail once writes outnumber its rows or a publication drains it. No setting. Round TW2 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.177] - 2026-12-11

### Changed

- The trigram index is 41 percent smaller again (50.8 to 30.0 MB at 40,000 passages of 600 bytes, 163.6 to 97.2 MB at 150,000; a segment is 28 percent smaller at 40,000 rows and 26 percent at 150,000), with the harness's peak RSS 13 to 16 percent lower and the heap left by the first query 38 percent lower. The two case modes now share one map: a lowercase trigram's case-sensitive rows are the folded map's rows less a stored difference (the few rows that have it only as `Seg` or `SEG`), and only trigrams with an uppercase letter or a non-ASCII character are stored exact. Candidates are identical to before (a test asserts it for case-sensitive and case-insensitive fuzzy, glob, and regex filters, including `İ`, `ß`, and Greek final sigma), and every query costs the same instructions, within 1 percent. New segments write `BFTG0002`; older segments stay readable and are rewritten as compaction and recluster rebuild them. No setting. **Format note:** as with the binary index in v0.1.176, the bucket format marker does not change, but v0.1.176 and older cannot read this one (it refuses it with a corrupt-index error on the first fuzzy, regex, or glob query), so after this release writes to a bucket, do not go back to an older binary. Round TB2 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.176] - 2026-12-11

### Changed

- The trigram index behind fuzzy, regex, and glob filters is stored in binary, so it is 67 to 68 percent smaller (154.6 to 50.8 MB at 40,000 passages of 600 bytes, 512 to 163.5 MB at 150,000) and the first such query on a segment is 2.9 to 3.3 times faster (229 to 72 ms at 40,000 rows, 754 to 259 ms at 150,000), with the harness's peak RSS 43 to 45 percent lower. The file was the JSON of two maps with every Roaring bitmap written as decimal numbers; it is now a sorted key table with offsets and each bitmap in Roaring's portable serialization, read lazily and in one object as before. Warm queries and answers are unchanged (the same candidates from both forms on 14 pattern filters). New segments are written in binary, and segments written by older releases stay readable until compaction or recluster rewrites them. No setting. **Format note:** the bucket format marker does not change, but v0.1.175 and older cannot read a binary trigram index (they refuse it with a corrupt-index error on the first fuzzy, regex, or glob query), so after this release writes to a bucket, do not go back to an older binary. Round TB1 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.175] - 2026-12-11

### Changed

- Filtered vector queries on the warm graph are 1.05 to 1.14 times faster at 16 clients on 1,000,000 multilingual 1,024-dimension rows, with recall@10 identical to the previous release on every filter (one `m7gd.2xlarge`, one server and one graph, three alternating 24,000-request passes per arm): `bucket < 50` 4,630 to 5,297 q/s (1.14 times), `bucket < 10` 6,929 to 7,659 (1.11), `lang = de` 2,222 to 2,429 (1.09), `len_bucket < 50` 2,146 to 2,252 (1.05). Unfiltered queries run the same code (1.01 times, within noise). Recall@100 on the same filters, and filtered recall@10 on warm NQ (2.68 million rows, filters of 50, 25, and 5 percent), are identical. Two changes, neither of which changes a format or a setting:
  - A filtered scan's and a filtered walk's exact-rerank shortlist is twice `k` (20 at `k` 10, was 30), which cuts the exact rerank by a third.
  - The scan picks the rows to rescore in one pass over the Hamming distances instead of three, with the same rows and ties (the existing chunk, packing, and tie tests pass unchanged).

  Round QF1 in [docs/benchmarks.md](docs/benchmarks.md), which also reports that main v0.1.173 already runs 1.12 to 1.43 times Qdrant 1.20's rate at its first recall@10 of 0.95 on all four filters (1.72 to 2.91 times at 0.99), and what the walk-beam, scan-screen, and allowed-only-walk leads that did not ship did.

## [0.1.174] - 2026-12-11

### Fixed

- A recluster whose spill lands in a memory-backed directory no longer overshoots the memory limit. With no disk cache configured, the spill goes to the system's temporary directory, which is a `tmpfs` on Amazon Linux 2023: at 1M rows that is 2 to 3 GiB of shared memory that no write limit sees, and a 10 GiB cgroup killed the server for it. The build now detects `tmpfs` and `ramfs` (`statfs`) and subtracts the spill's size from the memory it sizes slabs from, deferring when too little is left. On an `m7gd.2xlarge` at 1M rows the recluster takes the same time with the spill in `/tmp` as on disk (31.3 s each, two runs), and slabs shrink from 559,240 to 388,573 rows at a 10 GiB limit; that load did not OOM main at 10, 8, or 6 GiB, so the kill itself is not reproduced. Disk-backed directories and macOS are unchanged, and there is no new setting.
- Writers wait for memory headroom. The unindexed-tail limit is the configured `max_unindexed_bytes`, lowered when the process is within reach of its memory limit: the tail may grow by a quarter of the room between the cgroup's anonymous plus shared memory and 80 percent of the memory limit, summed over every namespace's tail (never below an eighth of the configured limit, split among the namespaces holding a tail). The 429, the pacing, and the flush trigger all read it, so an append burst is paced, then refused with `Retry-After`, instead of OOM-killed. A warm 1M-row NQ namespace that takes 600,000 more rows with four hybrid clients, in a 10 GiB cgroup, was OOM-killed twice in three runs on main and now runs 3 of 3 with peak RSS 8.5 to 8.8 GiB at 80 to 94.5 percent of main's 20 GiB append rate (pre-append memory varies by instance); at 20 GiB the rate is within 1.6 percent and the limit does not engage. The cgroup's memory is read only when it has its own numeric limit at or below host RAM; a host shared with other services (`memory.max = max`) uses the allocator's live bytes instead, so unrelated memory cannot throttle writes. No new settings.

## [0.1.173] - 2026-12-11

### Changed

- Text indexing is 1.33 times faster to indexed on the NQ text-only load (33.1 to 24.9 s on an `m7gd.2xlarge`, three interleaved pairs), with 34 percent fewer CPU-seconds (182 to 120), 12 percent lower peak RSS, and an identical 300-query result hash, row count, and logical byte count. The hybrid load is 1.16 times faster (86.8 to 75.0 s, one run each). Five changes, none of which changes a format or adds a setting:
  - A flush takes its text statistics from the counts its segment builds return (each term's document count, the field's documents, and its total length), instead of tokenizing every document a second time (an oracle test checks them against the per-document function, through several segments and with missing, null, empty, array, and non-string values).
  - A text segment's `finish` writes the final bundled layout in one pass. It used to build an intermediate layout, then decode, verify, and lay it out again, which was about a tenth of all CPU. The segment bytes are the ones v0.1.170 wrote (pinned), and a test compares the new path with the old one on segments of 1 to 12,000 rows, with and without positions.
  - `build_segments` sizes documents a chunk at a time and starts each segment's build as soon as its last row is sized, instead of sizing the whole flush first (2.4 to 3.0 s of one-sided work per large flush).
  - Namespace metadata reuses the tail's logical-byte count while the tail has not changed, instead of serializing every tail document on each call. A client that polls `metadata` to wait for indexing used to cost the server a core while it indexed.
  - The statistics merge folds per worker instead of per chunk of documents, and the merge reads the previous statistics object while the flush is still running.

  Round PB4 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.172] - 2026-12-11

### Changed

- The BM25 analysis of an unindexed tail row (`DocumentTerms`) is a sorted term string with an offset-and-count table instead of a tree of owned strings: about 8 bytes per distinct term plus the term, down from about 130. A warm 1M-row NQ namespace that takes 600,000 more rows while four clients run hybrid queries peaks at 12.8 GiB RSS instead of 15.6 GiB (17.5 percent lower, three interleaved pairs on an `m7gd.2xlarge`), with append rows per second 8 percent higher and query p99 down by about half. BM25 results are identical. Round FM1 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.171] - 2026-12-10

### Added

- Google Cloud Storage buckets work natively as `gs://bucket/prefix` (PR #5). Create-only writes map to GCS generation preconditions, so the startup probe finds conditional writes and several writers are safe. Credentials follow the `GOOGLE_*` variables, then application default credentials, then the metadata server; `storage.endpoint` selects an emulator. See SPEC decision 34.
- An experimental, opt-in Postgres metadata catalog (`storage.catalog_url`, off by default) for multi-writer deployments (PR #6). Metadata keys (WAL commit records, manifests, leases, and settings) live in one Postgres table while data stays in the bucket, and unconditional upserts that keep the schema commit at the next free slot instead of racing for it. Object-storage-only mode remains the default, with no database dependency. See SPEC decision 35 and `docs/design/postgres-catalog.md`.

### Fixed

- A multi-query weight sweep over a BM25 clause (the same text clause with different boosts) no longer hangs. Its subqueries share scored text windows with a cap on how many segments hold them at once, and a slow subquery could wait forever for a slot held by segments only it could release. Waiters now re-check for a share a sibling has already created, so the sweep always advances, and sharing still happens on a single-segment namespace.

### Changed

- Text indexing is 1.22 times faster to indexed on the NQ text-only load (41.2 to 33.6 s on an `m7gd.2xlarge`, two interleaved pairs) with 2 percent less CPU and the same peak RSS, and 1.13 times on the hybrid load (94.9 to 84.0 s, earlier prototype), with an identical 300-query result hash. Three changes: a text segment's `finish` (term compression, dictionary transcoding, and the term sort) runs on the thread pool instead of one thread, with byte-identical segment bytes whatever the pool size; segment builds run in a sliding window of `build_concurrency` instead of groups with a barrier (an unordered stream, so a slow early build never holds back a later one), so the next segment starts while the previous one is in its serial tail; and publishing a checkpoint rebuilds the in-memory overlay from the few ids written after it instead of probing and removing every indexed id, which shortens the write-lock stall by about a second per million-row flush. No format change, no setting. Round PB3b in [docs/benchmarks.md](docs/benchmarks.md).
- The first fuzzy, regex, or glob query on a segment is 2.4 times faster at 150,000 rows of 600 bytes (2.08 to 0.87 s on a loaded VM) and 2.5 times faster at 40,000 (0.66 to 0.26 s), and the index it leaves in the decoded cache is 9 to 17 times smaller (about 5 MB at 40,000 rows, against 65 MB, and under 12 MB at 150,000, against 195 MB). The cold query used to parse every digit of the 512 MB trigram file into bitmaps (most of its CPU time) and keep all of them as a map. Now one pass notes where each trigram's bitmap sits, which takes about 70 ms at 150,000 rows, and a query reads and decodes only the 10 or so bitmaps it asks for, which the cached entry keeps and charges as they arrive. What is left of a cold query is reading the file (0.72 s of the 0.87 s here, and the transfer on S3). Warm queries and answers are unchanged, and a trigram the cache has not seen yet costs one read and decode of its bitmap (0.1 to 1.5 ms). No format change, no setting. Round TG2 in [docs/benchmarks.md](docs/benchmarks.md).
- A small write completes sooner while large uploads are in flight. The server used to read every upload as fast as the sender sent it, so on a burst of sixteen 50 MB writes a 1 KiB write waited up to 1.7 to 2.6 s behind their socket reads. The server now holds a bounded pool of read-ahead bytes (an eighth of the write reserve, 128 MiB for the default 1 GiB), and an upload that finds it full is not read, so TCP (or the HTTP/2 stream window) pushes back on the sender. Bodies of at most 4 MiB draw on a pool of their own, and a sender that holds its read-ahead for 6 s without finishing gives it back, so a slow upload cannot keep a fast one waiting. Over six interleaved burst pairs the worst 1 KiB write during the burst fell from a median of 1.4 s to 0.28 s (5.2 times, and 3.6 to 5.7 times in single pairs) with no retries and the same peak RSS (1.02 times); over HTTP/2 it fell from 2.1 s to 0.19 s. Single-writer throughput is unchanged (10 MB bodies 1.08 times). Uploads still hold no write permit while they upload. On HTTP/2 (h2c), the server now sizes the flow-control windows so that uploads waiting for the pool cannot use up a connection's window: each stream keeps hyper's default 1 MiB window (so one upload is not held to a smaller window per round trip), a connection holds at most 64 streams, and the connection window is those two multiplied (64 MiB at most), so a small write on a connection shared with queued big uploads still completes at once. Gzip and chunked uploads, whose decoded size is not declared, are now charged to the pool as they grow (starting from their wire length when they have one, and staying in the small lane while they fit it), and wait unread when it is full, instead of growing uncharged. Every charge ends with its lease: 6 s from admission, with no renewal, after which the body gives everything back and reads the rest as before, so a trickling sender can never pin the pool, and that includes a body that has been fully received and is waiting for the write reserve. On HTTP/1.1, a client that stalls while sending its request headers is now dropped after 30 s (hyper's default, which needed a timer that was not set); the same timer also closes an HTTP/1.1 keep-alive connection that sits idle for 30 s. With 64 concurrent 50 MB uploads the worst 1 KiB write fell 7 to 11 times (about 3 s to 0.3 s). No setting. Rounds BB1, BB1b, BB1c, BB1d, BB1e, BB1f, and BB1g in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.170] - 2026-12-10

### Fixed

- Fuzzy, regex, and glob filters no longer decode their trigram index again on every query once the index is large (at 40,000 passages of 600 bytes on a 1.6 GiB decoded cache). The decoded index was charged to the decoded-value cache at 16 times its file size, but the file is JSON (each bitmap byte is written as a number), so the decoded index is only about 0.4 of the file: at 40,000 passages of 600 bytes the charge was 2.5 GB for 62 MB of heap, over the cache's general budget, so every query paid a full decode (about 1 second, even with zero candidates). It is now charged at its resident size, measured against the allocator (within 0.9 to 1.05 times what the allocator reports, tested for an ordinary index and for rare trigrams scattered across many containers), and a warm zero-candidate query takes 0.1 to 0.7 ms at 40,000 and 150,000 rows instead of 1.0 to 1.9 s and 3.6 to 4.0 s. A cold decode is also about twice as fast, because bitmap byte arrays are parsed directly instead of one serde element at a time. Results are identical, and the index format is unchanged. No setting. Round TG1 in [docs/benchmarks.md](docs/benchmarks.md).
- A multi-query leg with its own `limit.per` now sees the `per` attributes on every merged candidate, so per-group limits no longer treat the other legs' candidates as Null-grouped. Round HD1c in [docs/benchmarks.md](docs/benchmarks.md).

### Changed

- The indexer's text statistics update is 1.33 times faster to indexed on the NQ text-only load (107.8 to 81.3 s on an `m7gd.2xlarge`), with 20 percent fewer CPU-seconds and the same BM25 results. It used to tokenize every document again on one thread and update the per-term document-frequency map once per token, and size each document with `serde_json` on the same thread. Now documents are tokenized once on the thread pool, each task counts its own terms, the counts merge pairwise, and the namespace's map is updated once per distinct term. The statistics are identical to the old per-document function (an oracle test). No format change, no setting. Round TA1 in [docs/benchmarks.md](docs/benchmarks.md).
- Text segments build their postings in parallel by term: the NQ text-only load is 2.0 times faster to indexed (84.4 to 42.3 s on an `m7gd.2xlarge`, on top of the statistics change above), with 31 percent fewer CPU-seconds, 3 percent less peak RSS, and identical BM25 results. The segment builder used to insert every token into one ordered map on one thread. Now each document's tokens are grouped by term on the rayon pool, each hash shard (one per pool thread, and a term never spans two) appends its terms' postings in row order in parallel, and the shards merge into term order when the segment is finished. The segment bytes do not depend on the shard or thread count, so there is no format change and no setting. The hybrid load is 1.7 times faster to indexed (166 to 98 s).

## [0.1.169] - 2026-12-10

### Changed

- Server-side native embeddings (`embed` on string attributes and `["Embed", ...]` in queries) now match turbopuffer's SDK and API contract. The default generated vector column is named `$embed_<attribute>` (previously `embed_<attribute>`), and schemas and rows accept that generated name while still rejecting other `$`-prefixed names. Query-time `["Embed", text, {"model": "..."}]` overrides now work with any configured model whose vector dimensions match the attribute. `compute_attributes` resolves `Embed` expressions inside `VectorDist`, `ANN`, and `kNN`. Writes to an existing embedded namespace on a server without `[models]` now return a clear HTTP 400. See [docs/models.md](docs/models.md).
- A hybrid request (`multi_query` with `RRF`) whose legs all return the same attributes now reads those attributes for the fused winners only, not for every candidate of every leg. Each leg used to hydrate its 50 candidates (about 100 rows, 200 cells) to keep 10; now the legs run ID-only and one by-ID query reads the winners. Requests whose legs differ in attributes, filter, or group by attributes are unchanged. On the 2.68M-row NQ store on an `m7gd.2xlarge` with 16 clients, hydrated hybrid (`title` and `text`, 10 rows) over all 3,452 test queries rose from 231 to 353 q/s (1.53 times cold, 1.54 times warm; 124M to 54M instructions a query), id-only hybrid is unchanged (375 against 380 q/s), peak RSS is not higher, and the answers match the old path (0 of 300 differ). Replaying 2,000 queries, which the row cache already served at a 100 percent hit rate, gained 1.03 times. Details and the profile are in `docs/benchmarks.md`, Round HD1.

### Fixed

- `patch_rows`, `patch_columns`, and `patch_by_filter` now reject patches to embedded source attributes with HTTP 400 (matching turbopuffer; upsert the row to re-embed).
- A fused (`RRF`) request with a leg ranked by an attribute order (`["n", "asc"]`), an `Attribute` term, or a `Filter` term returned wrong rows when another leg found candidates that lacked that column (they sorted first as null, so true top rows fell out). Each candidate now carries every column any leg's ranking reads, whatever `include_attributes` says; output projection is unchanged. The bug predates the entry above (it needed an ANN leg and an order key missing from the legs' names); the faster hybrid path would have widened it, so it is fixed at the root. Legs whose names differ only by `id` now use the fast path too.
- Boosted BM25 weight sweeps now bound in-flight shared segments to `search_concurrency` even on low-core hosts (`fan_out == false`), preventing transient memory spikes when fast weights run ahead of slow ones.
- Foreground `Engine::repack` rebuilds now fall back to `MIN_SLAB_ROWS` instead of returning HTTP 409 when concurrent background indexing tightens the slab memory budget.

## [0.1.168] - 2026-12-10

### Changed

- A warm graph is usable sooner under a query burst. On the 2.68M-row NQ store on an `m7gd.2xlarge` with 16 clients querying throughout, the median time to a usable graph fell from 847 to 366 s, and the first 20 minutes served 4.2 M queries instead of 2.5 M, at the same recall and steady q/s. The graph build's workers no longer rest while the cores are contended (a graph pays back about three times the CPU of the IVF path, so a rest only prolongs the slow path), and the calibration's IVF reference answers are computed while the first pass builds instead of at the foreground's pace afterwards. The cost: q/s while the graph builds is lower (908 against 1,228 on the final code), for less than half as long. Re-measured on the final code (Round TU1b): median time to usable 851 to 384 s, 2.33 M to 4.21 M queries in the first 20 minutes, during-build p90 7.6 to 7.05 ms, and an idle build at parity (the earlier "bimodal" idle build was the probe reading the first pass's graph or the finished one). A verification of a graph that already serves stays paced, a calibration replay no longer queues for several query permits at once, and the IVF warm-up stops when the snapshot moves or a replay starts. See Rounds TU1 and TU1b in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.167] - 2026-12-10

### Changed

- `Fuzzy` filters verify candidates 1.5 to 3 times faster end to end, with identical results. The verifier no longer fills a dynamic-programming table for every query character on every text character. It prepares the query once (case folded, with a bit mask per character), checks each text with bit-parallel matching (Myers, in Hyyrö's blocked form for queries over 64 characters), and, for ASCII text, first looks for the query's `distance + 1` pieces, of which one must survive intact within `distance` edits, and runs the bit-parallel scan only on windows around those hits. On 600-byte passages the verifier fell from 7.7 to 16.6 µs per row to 0.6 to 2.1 µs. Semantics are unchanged: Unicode lowercasing as before, plain Levenshtein distance counting scalar values, and the same work limit. No setting. Round FZ1 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.166] - 2026-12-09

### Changed

- Building a warm graph costs 26.5 percent fewer CPU seconds. On the 2.68M-row NQ store on an `m7gd.2xlarge` (8 Graviton3 cores), with 16 clients querying throughout, the server's own `build_cpu_seconds` fell from a median of 1,176 s (five runs, 1,152 to 1,207) to 864 s (three runs, 862 to 865), and the build's wall time from 654 to 491 s. Recall@10 (0.9836 against 0.9829), steady q/s and p90 (inside the base runs' own spread), and peak RSS (11.07 against 11.12 GiB) are unchanged, and the foreground ran as fast during the build as before (981 against 910 q/s). Nothing about the graph changes: every true distance is the same integer dot product, scored four rows at a time against one anchor row on aarch64 with `dotprod` (`Codes::between_many`, 1.25 loads per multiply instead of 2). The construction search requests 12 one-bit rows ahead instead of 3, requests the adjacency record of the node it will expand next, and filters visited neighbors without a branch (serving shares that filter), the reverse-edge pass requests its targets' lists before locking them, and the SQ8 codes and one-bit codes ask for huge pages (`MADV_HUGEPAGE`, Linux), which also made in-process serving about 7 percent faster. No setting. Round GC1 in [docs/benchmarks.md](docs/benchmarks.md) has the profile and what did not pay (grouping the insertion order by cell, 512-bit steering).

## [0.1.165] - 2026-12-09

### Fixed

- A graph's calibration replay and the recall sampler no longer rebuild the compiled tier. Both run a plain IVF reference query with the graph disabled, and each counted as a first or second sighting of the tier, so a server whose graph had just become usable built the 1.64 GiB view (codes and validated exact vectors, at 2.68M rows of 1,024 dimensions) about 2,100 times during one replay, and each build was released by the next query the graph served. A reference run now reads a resident tier but is never a sighting, as a speculative run never was. On the NQ hybrid store (m7gd.2xlarge, three interleaved pairs) tier builds by graph done fell from 1,714 to 2,125 (three runs) to 1 or 2 (three runs), with RSS, p90, and instructions per query unchanged; q/s did not move beyond the run-to-run spread (the churn is in the replay window, not the graph build). No setting.

## [0.1.164] - 2026-12-09

### Changed

- A tier's compiled view (its codes and validated exact vectors, 1.64 GiB charged at 2.68M rows of 1,024 dimensions) is released as soon as a usable graph serves the tier, and none is admitted while it does: once a graph serves, no query reads the view. If the graph stops serving, queries take the plain IVF path and two new queries build the view again, as for a first admission. On the NQ hybrid store (m7gd.2xlarge, two interleaved pairs per start) steady RSS fell from 8.68 to 6.98 GiB cold and from 7.63 to 6.30 GiB warm, with q/s, p90, and recall at parity. The peak (the graph build, which holds the view for its queries) does not change. No setting.

## [0.1.163] - 2026-12-09

### Fixed

- A BM25 query no longer panics ("query worker panicked", `DenseFrequencies::get`) on a term whose frequency is 255 or more in a few rows. Building a term's dense frequency array filled its overflow list from the blocks the posting memo held first and from the blocks it read after, so the list was out of row order when the memo was partly warm, and the binary search for an overflow row missed. The list is now sorted by row. Concurrent queries on a 5.4M-row corpus hit it.

## [0.1.162] - 2026-12-09

### Changed

- A rerank's full-precision vector rows are cached in blocks the size of a row (the stored width rounded up to a power of two: 2 KiB at 1,024 dimensions of f16) instead of 16 KiB sparse blocks, through a new `RangeRead::read_batch_rows`, and a GET of such small blocks covers the bytes it covered before, so a merged range of rows makes the same requests. A server whose exact-vector tails are not staged yet (a cold start under sustained load, where the paced copy does not finish) reads those rows through the range cache, and held 3.9 GiB of 16 KiB blocks around them. On the NQ hybrid store (2.68M rows, 1,024-dimension f16, m7gd.2xlarge) a cold start's peak RSS fell from 15.16 to 13.46 GiB and its steady RSS from 14.08 to 12.34 GiB (medians of three interleaved pairs), with q/s, p90, and recall at parity (instructions per query +1.9 percent on id-only hybrid, +13 percent on dense). A server with its tails staged is unchanged. No setting.
- The cache now charges its blocks honestly. A disk block costs the filesystem blocks its file occupies (read from the filesystem) plus the index's RAM for its entry, about 225 bytes, where it cost the file's length: a 2 KiB row block takes a 4 KiB filesystem block, so the disk tier could use twice its budget once it held row blocks. A memory block is weighed with its key and node overhead (about 7 percent at 2 KiB), not its payload alone. `disk_bytes` therefore holds fewer small blocks than before. `BF_SPARSE_BLOCK_BYTES` no longer affects vector reads, which use row-sized blocks (documented).
- The `jev` provider now blends each candidate's yes/no probability with its first-stage position, half and half (`$dist` is `0.5 * jev + 0.5 * (1 - i / (n - 1))` for the candidate at position `i` of `n`). Jev alone throws away what the first stage knew, and the two signals are different, so the average beats either (tie-breaking Jev's two-decimal answers by first-stage rank gained only 0.004). On four dev sets this lifted mean nDCG@10 from 0.642 to 0.680, against 0.645 for the first stage alone. No setting: equal weights scored best on dev, and 0.3 or 0.4 on Jev came within 0.004. See `docs/models.md`.
- The `jev` request-size estimate now counts the ` (document dN)` question suffix it appends to every candidate: 24 tokens of keys per candidate (was 15, measured without the suffix) and 291 of framing (was 286), so a request's estimate no longer runs about 9 tokens per candidate under Jev's count. The context floor rises from 1,204 to 1,260.

### Fixed

- A `multi_query` with a model `rerank_by` now hands the provider its candidates in RRF order over the subquery ranks (`rank_constant` 60, the same code as the `RRF` `rerank_by`), instead of subquery results concatenated. The `jev` blend's position signal therefore means first-stage rank for multi queries too; before, a hybrid query's second retriever had its best hits penalized. Providers that score each candidate alone (`rerank`, `local`) are unaffected.

## [0.1.161] - 2026-12-08

### Changed

- `performance` now reports `reranking_tokens` for a model `rerank_by`, the tokens the reranking provider counted for the query, as turbopuffer's response does. The field that reported the model call's time, `rerank_ms`, is renamed `reranking_ms`, the name turbopuffer uses, so a client written for turbopuffer reads both. For the `jev` provider, `reranking_tokens` equals the sum of the provider's `usage.input_tokens` (checked against a logging proxy on 6 queries, 118,783 tokens each way).
- Startup now rejects `instructions` on any provider but `jev`, a `jev` model with `max_input_tokens` under 1,260, and `jev` `instructions` longer than a quarter of the context budget.

## [0.1.160] - 2026-12-08

### Added

- A `jev` model provider for `rerank_by`: TypeSafe's System One API (`POST {base_url}/v1/systemone`) asked one yes/no question per candidate, scored by the probability of yes. Candidates are packed into requests from the model's `max_input_tokens`, so the fixed prompt is paid once per batch and `batch_size` only caps it. The request framing is measured against the API (286 tokens per request and 15 per candidate), the query is cut to a quarter of the budget, and each candidate to what remains, so even a one-candidate request never passes `max_input_tokens`. One optional field, `instructions`, sets the question. See [models](docs/models.md).

## [0.1.159] - 2026-12-08

### Fixed

- With `recall_sample_rate` set to 0, the warm graph is no longer built. Replay returns at once at that rate, so a graph could never be calibrated to serve, yet it was still built and held its memory reservation (RS1 saw 5.4 GiB). No setting.

## [0.1.158] - 2026-12-08

### Changed

- The decoded columns cache is charged for what it holds, and holds the rows hydration returns instead of whole blocks. It charged 48 bytes a row and ignored string payloads (RS2 measured 3.45 times too little), and hydration parsed all 256 rows of a zstd block of `title` or `text` (about 140 KB for NQ text) to keep the one or two rows a query wanted. A compressed string column now caches each returned row (one value, charged at its real size, with a known-empty row cached as such), and a miss reads the block, checks its CRC, and parses only the wanted rows, skipping the rest. A block with half or more of its rows wanted (a full scorer, a grouped ordinal scan) keeps the whole-block path, so bulk reads cost no more than before, and hits and misses stay in the same units for `cache_hit_ratio`. Numeric blocks and the ID column (whatever its type) keep whole-block entries, now charged at their slots plus string heap. The charge is within 0.88 to 0.92 of jemalloc's live bytes. On an m7gd.2xlarge with the NQ hybrid store, hydrated hybrid rose from 278 to 344 q/s cold (291 to 346 warm) with p90 14.0 to 10.7 ms, every other cell within the noise, and peak RSS fell 5 to 6 percent. No new setting.
- The warm graph's calibration replay ends with a log line that says why it stopped (`why`) and how long it waited for query permits (`permit_wait_s`). Under 16 saturating clients that wait was under a millisecond over 1,266 samples, so replay and verification are not starved.

### Added

- `blowfish_ann_staging_total` counts two more outcomes: `declined`, when the staging capacity (a quarter of the cache disk's free space, at most 20 GiB) leaves a tier without a stage or without some of its exact-vector tails, and `error`, now also when an exact-vector copy fails. Before, both were silent (a debug log line at most), so a server whose stage never published looked the same as one whose stage was still copying. On the NQ store, with 17 GiB of free cache disk, a cold start peaks at 13.1 GiB instead of 11.7, because the tails that do not fit stay in the range cache (RS4 in docs/benchmarks.md).

## [0.1.157] - 2026-12-08

### Changed

- A published ANN stage frees the range cache's memory-tier copies of the bytes it now serves from local disk (`blowfish_ann_staging_released_bytes_total`). While a tier stages, queries read its slabs through the cache and admit those blocks, and nothing read them again once the stage answered, so a cold start kept 3.8 GiB of dead blocks pinned. On an m7gd.2xlarge with the 2.68M-row NQ store, the four-shape peak from a cold disk cache falls from 17.7 to 11.5 GiB (-35 percent, within 5 percent of a warm start), with identical answers and q/s and p90 within the run-to-run noise on all four shapes, id-only and hydrated, cold and warm (RS2 in docs/benchmarks.md).

### Fixed

- A warm graph build no longer starves while queries keep every core busy. Its two to six workers ran at idle priority, which under steady load gets about a thousandth of a core, so a build could hold its memory reservation for ten minutes or more and serve nothing. The workers now run at normal priority and rest after each batch, for eight times the batch's CPU time (a query's p50 over the batch budget), but only while the queries, writes, and index passes in flight plus the workers need more cores than the machine has. With cores to spare nobody rests, so a light load costs the build no time. Under contention each worker takes at most a ninth of a core, and no batch holds a core for longer than an eighth of a query's p50. Helper threads on spare cores still run at idle priority and park. In process, 30,000 rows of 128 dimensions against 16 saturating query threads: the old build had not finished after 400 s and the new one took 63 s, with foreground p50, p90, and p99 unchanged. No setting.

## [0.1.156] - 2026-12-08

### Added

- `/metrics` reports where the decoded cache's memory is (`blowfish_decoded_cache_bytes{pool}`: general, views, clusters, columns, predicates, tail_vectors, and text_terms) and what graph builds have reserved (`blowfish_graph_memory_bytes{kind}`: reserved, and the foreground charge builds plan against), beside the existing `blowfish_alloc_bytes` and `blowfish_cache_bytes`, so resident memory can be set against what each cache says it holds. The separate unauthenticated metrics listener now takes the engine, so it publishes the same gauges.

## [0.1.155] - 2026-12-07

### Changed

- A staged BM25 round hands out each stage of each segment from one queue, so a thread that finishes early takes the next segment instead of waiting at the stage barrier with a fixed stripe. Results are bit-identical. On an m7gd.2xlarge with NQ, 16-client throughput rose 4 to 10 percent across BM25, boosted BM25, and hybrid, and p99 fell 10 to 25 percent; 1-client latency is unchanged. A round whose segments all finished no longer fails because a late thread never started.

## [0.1.154] - 2026-12-07

### Changed

- A hybrid query forks its ANN leg onto its own thread whenever the server has spare cores (at most half the CPUs busy with queries, itself included), warm as well as cold and on any store, so the two legs overlap instead of running one after the other. The same decision, made once per request, divides the cores between the legs. Under load the legs still run inline. On an m7gd.2xlarge with the NQ hybrid store (2.68M rows, eventual consistency, ABBA against main), 1-client p50 fell from 6.8 to 5.7 ms (1.20 times), 4-client p50 1.04 times and 16-client throughput 1.01 times better, vector-only and BM25-only queries unchanged, and every answer (IDs and scores) bit for bit the same. No setting.

## [0.1.153] - 2026-12-07

### Changed

- Automatic recluster lays out and packs each slab beside the next slab's encoding, and uploads as many slabs at once as the slab memory budget holds (one before). On a c7a.2xlarge, a quiet 1M-row build is 1.31 times faster on S3 (median of three pairs) and 1.13 times faster on a 500 MB/s local disk, with identical slab objects and unchanged query latency at 4 queries a second. One upload in flight never holds back the next slab's encoding, whatever the slab size, so large namespaces keep at least the previous overlap. A failed slab upload stops the build at the next slab, and a failed or cancelled multipart upload aborts itself, leaving no incomplete upload in the bucket (the operations guide also recommends an `AbortIncompleteMultipartUpload` lifecycle rule as a backstop for a crash). Local prestage copies are still written one at a time, in slab order.
- The RaBitQ rotation runs its butterfly passes fused (eight coordinates, then two strides at a time) instead of one pass at a time: the same additions in the same order, so every code and score is bit for bit the same, and the transform takes 3.2 microseconds instead of 5.9 (1,024 dimensions, AVX-512). It is used by every row encode and every query.
- The warm graph build borrows spare cores the way automatic recluster does: its guaranteed workers always run, and helper threads on the other cores (all but one) claim latency-bounded batches of points while no query, write, or index pass is in flight, and park between batches when one arrives. On a c7a.2xlarge server (six cores, 1M NQ rows) the graph becomes servable 2.1 to 2.2 times sooner (53 s instead of 114 s, whole build 73 s instead of 160 s), time until usable 1.8 times sooner, with p90 at 4 q/s 1.03 times main's and 16-client throughput 0.993 times main's. With two cores the build is unchanged. At a fixed `ef`, five to seven concurrent builders lose 0.004 to 0.007 recall@10, which calibration absorbs. The build is not deterministic across thread counts, and was not before.
  The build cost that sizes promotion and rebuild decisions counts the helpers' CPU, automatic recluster takes the spare cores from a graph build's helpers at once, and the graph reservation charges one visitation bitset per building thread.

## [0.1.152] - 2026-12-07

### Changed

- Strong Euclidean-squared queries during bulk ingest use the certified `i8` screen of WAL tail rows that cosine already had, with an O(1) norm-gap prefilter, so they skip rows that provably cannot enter the top `k` and score the rest exactly (results are bit-identical). On a c7a.2xlarge with a 1M-row load, strong p50 fell from 271 to 25 ms with one client and from 1.1 s to 48 ms with four, and ingest was 1.2 to 1.3x faster.

## [0.1.151] - 2026-12-07

### Changed

- Automatic recluster uses spare cores for independent batches while no query, write, or index pass is running, and keeps one core clear for queries. Batches are sized to hold a helper for at most 262 microseconds, so a light query load sees about the same p90 as before (2.8 vs 2.5 ms at 4 q/s). On a six-core, 1M-row NQ run, the median quiet build fell from 37.2 to 30.4 seconds, the saturated build from 63.0 to 57.1 seconds, and a bulk load into another namespace ingested no slower (24.1 vs 20.7 thousand rows/s, median of two). A machine with no spare core (two cores) keeps main's large batches and builds as fast as main. No setting and no format change.

## [0.1.150] - 2026-12-07

### Changed

- Reuse certified cosine screens across WAL appends and checkpoints to speed up strong queries during bulk ingest. Concurrent queries share one screen build, other metrics keep a prepared exact block, and overwrite-heavy loads replace mostly dead slabs.

## [0.1.149] - 2026-12-07

### Changed

- Namespace writes wait in FIFO order for a shared parse and commit reserve after the server receives the full body. A write whose estimated working set exceeds the reserve takes it exclusively, and writes retain their charge through durable commit. Uploads can be up to 512 MiB, and 60 seconds of silence between upload frames returns HTTP 408. The server still returns HTTP 429 for unindexed WAL backpressure.
- v2 writes parse rows and columns into compact values. Packed, in-process, and embedding writes use the same document-size estimate for WAL grouping and pacing.

## [0.1.148] - 2026-12-06

### Fixed

- Eventual queries during bulk ingest reuse capped WAL snapshots and prepared vectors while commits and indexing keep the full resident WAL head. Lagging query nodes reuse remote checkpoints across text and non-text queries, and the decoded cache charges for reader-owned allocations.

## [0.1.147] - 2026-12-06

### Changed

- Staged BM25 prunes eligible numeric boosts with exact popularity ceilings for physical windows and virtual bands. A segment keeps its popularity layout in memory, capped at a quarter of the 8 MiB bound budget and kept when a write changes corpus statistics, and the per-term maxima share the existing bound cache. The term-skipping gate also applies to plain staged BM25. Exact scores use the original summation order.

## [0.1.146] - 2026-12-06

### Changed

- Cold hybrid queries (the first search of a namespace on a remote store) start ANN on its own query continuation, give staged BM25 a share of the available cores, and group dense BM25 term frequencies before building exact window bounds. On paired S3 NQ runs, hybrid p50 fell from 101.5 to 85.8 ms, p90 fell from 139.8 to 121.4 ms, and ordered IDs and scores matched.

## [0.1.145] - 2026-12-06

### Changed

- Mixed-term BM25 has one scan for small terms: every scan saves each posting's exact score, and the recompute-at-scoring branch is gone. The window-maxima cache now holds exact frame maxima, compact maxima, and derived summaries under one 8 MiB budget with every byte charged, and evicts the least recently used entries, so terms that arrive after the cache fills are no longer refused for the reader's lifetime. Answers are bit-identical, and on a quiet EC2 host cycles were within 2% of the previous build in every cell (instructions equal or lower).

## [0.1.144] - 2026-12-06

### Changed

- The BM25 window scoring loop seeks each term's first overlapping posting frame, skips terms with no posting in the window, and finds dense candidate rows eight at a time. Plain BM25 at `k=50` runs 6.9% fewer instructions per query, and every ordered ID and `$dist` bit is unchanged.

## [0.1.143] - 2026-12-06

### Changed

- Mixed-term BM25 uses compact saturation maxima to reject windows before computing exact bounds. On paired ARM NQ runs, plain BM25 throughput rose 23% at `k=10` and 6% at `k=50`. Boost throughput at `k=50` stayed level, and all ordered IDs and `$dist` bits matched.

## [0.1.142] - 2026-12-06

### Changed

- **A strong ANN query whose typed path declines late no longer probes the WAL twice.** When the warm graph passes its readiness check but the walk then declines (too few eligible rows, duplicate IDs, or a lost slot), the typed path already knows the next WAL slot is missing, and the general path now reuses that probe through a decline ticket instead of issuing a second HEAD. The ticket is accepted only if the probe was called no earlier than the query's arrival, the slot key is the one the general path would probe, and the namespace is the same incarnation with unchanged `seq` and `manifest_seq`; otherwise the general path probes as before. Eventual queries are unchanged.
- Masked BM25 finds occupied scoring windows with one bitmap seek per window.

## [0.1.141] - 2026-12-05

### Fixed

- A cancelled cold decode or scan step of an ANN query (a lost speculative copy or a dropped request) now ends at its next await and frees its worker permit, instead of running on detached. If the runtime was dropped while such a step waited on a timer, it could panic with "being shutdown".

## [0.1.140] - 2026-12-05

### Changed

- **Plain and boosted BM25 do 4 to 12 percent fewer instructions per query: the stored text configuration is compared before it is parsed (it was parsed twice per segment and clause), segment readers no longer copy the manifest's chunk indexes, score lookups use a sorted list in place of a hash map, window bounds are computed in one `f64` pass, and a search of a mask's rows skips windows with none of its rows.** On the local NQ text store at 16 clients (paired, four server starts): plain BM25 41.8 to 36.7 M instructions at `k` 10 and 55.8 to 51.0 at `k` 50, boost 47.3 to 42.3 and 86.7 to 83.0; ids and `$dist` identical on 1,500 queries at `k` 1, 10, 50, and 100. Cycles and q/s did not move beyond noise.

## [0.1.139] - 2026-12-05

### Changed

- **Hybrid ANN keeps a separate exact-vector working set for wider shortlists.** Sparse compiled tiers reserve space on demand, account for outstanding views, and preserve the general-cache share as they grow. Hydrated NQ throughput rose 2.07× with strong consistency and 2.10× with eventual consistency. See [Round VX2](docs/benchmarks.md#round-vx2--sf5-gh1c-and-hy1b-on-arm).
- **Warm graphs can start building sooner.** The gate estimates CPU per row per dimension from the last build for the same namespace and attribute, with a floor of half the prior. The forecast horizon grows with the age of the observed query rate. On the ARM comparison, the NQ graph reached usable in 585 seconds versus 803 seconds on main. See [Round VX2](docs/benchmarks.md#round-vx2--sf5-gh1c-and-hy1b-on-arm).
- **Boosted BM25 (`Sum` of two BM25 clauses and a `Product` of an attribute) reads each row's attribute value from a per-segment table of dictionary entries (two bytes per row, counted in the decoded cache), not 100 dictionary-bitmap intersections and 100 scorer calls per segment.** On the local NQ text store it takes 1.24 times fewer instructions per query at `k` 10 and 1.15 times at `k` 50, with identical answers; plain BM25 is unchanged. See [Round BP1](docs/benchmarks.md#round-bp1-boosted-bm25s-extra-time-was-popularity-reads-not-scoring-fixing-them-gives-123-times-fewer-instructions-at-k-10-and-115-times-at-k-50-and-the-rest-is-the-popularity-bound).

### Fixed

- **Warm-graph calibration replays distinct queries in hash order.** The bank samples with a process-seeded hash and hashes each vector in one write. A short bank can replay across more candidate beams and make a decision after one distinct pass at a beam. Acceptance of a short window still requires the recall confidence bound. See [Round VX1](docs/benchmarks.md#round-vx1--joint-arm-verification-of-gh1b-and-hy1b).

## [0.1.138] - 2026-12-05

### Fixed

- A query that is cancelled (a speculative run that the real query outran, or a dropped request) no longer leaves its fan-out threads running: the per-segment shares of a multi-segment `Sum`, the per-segment fan-out, and the request-scoped recall query now stop at their next await when the caller goes. Before, those threads kept their CPU past the query's worker permit, and one that outlived its runtime could hang its shutdown.
- Strong ID-only ANN queries fall back to the general search before probing the WAL when the warm graph is unavailable. On NQ at 8 GiB, median strong p50 fell from 20.38 to 12.13 ms and throughput rose from 726 to 1,167 queries/s at 16 clients, with one WAL HEAD per query and identical ordered rows. See [Round SP1](docs/benchmarks.md#round-sp1).

## [0.1.137] - 2026-12-04

### Changed

- **A hybrid query on a namespace whose recluster tier covers every segment no longer holds its vector half behind the text warm-up, and an S3 store warms its connection pool while it opens.** The text half already ran behind the query for a namespace with a segment ANN directory, but a tiered one has none, so the snapshot waited for the whole text index wave (64 MB on NQ 2.68M) before the vector leg could read its first leaf. The split now applies whenever a fully covering tier answers for the segments. Separately, the connection warmer starts before the format check and the write probe instead of after them, so a first query finds its connections made. Round CF2 (NQ 2.68M on S3, m7i.2xlarge, 20 fresh starts per arm): first hybrid query p50 728 to 560 ms (1.30 times; 1.42 to 1.46 times in two 10-start runs), p90 813 to 658 ms; first ANN query p50 294 to 245 ms (1.20 times); open takes 3 to 21 ms longer at the median; late cold and warm rows are level. Answers are identical, nothing new is fetched, and the bucket format does not change. See [Round CF2](docs/benchmarks.md#round-cf2-a-tiered-hybrid-query-held-its-vector-half-behind-the-text-warm-up-and-a-first-query-paid-for-the-handshakes).

### Fixed

- **`blowfish_warm_filtered_walk_retry_total{outcome="complete"}` now counts a retry only when the exactly reranked page holds `k` rows.** It used to count when the shortlist did, before the rerank.

## [0.1.136] - 2026-12-04

### Fixed

- **Broad filtered ANN retries an over-budget warm-graph miss from a nearby eligible row.** The retry caps expansions at the first walk's beam width and reranks the shortlist exactly. See [Round F8](docs/benchmarks.md#round-f8-broad-filtered-vector-queries-at-10m-ec2).

## [0.1.135] - 2026-12-04

### Fixed

- **WAL garbage collection reads each slot with replay's first-read size, so a legacy JSON-inline slot takes one request instead of two.** Pruning payloads and cleaning up a deleted namespace used to read a 256-byte prefix and then the whole object for any version 2 or 3 slot over 256 bytes. Current version 4 slots now cost one ranged read of up to 264 KiB instead of 256 bytes, which adds bandwidth but no requests.

## [0.1.134] - 2026-12-04

### Changed

- **Cold BM25 `Sum` queries that ask for IDs only no longer read the documents file for their winners.** A `Sum` of BM25 clauses with no bonus or attribute term now hydrates without attribute columns, as a plain BM25 rank already did, and a segment of consecutive IDs computes the winners' IDs instead of reading them. On the NQ store (2.68M rows) on S3 in the same region, cold p50 fell from 68.2 to 21.8 ms (3.1×) and p90 from 191 to 140 ms for the title-and-text `Sum`, and hybrid cold p50 fell from 121.4 to 104.3 ms (1.16×), with identical IDs and `$dist` and warm throughput 1.015× and 1.04×. See [Round CB1](docs/benchmarks.md#round-cb1-cold-bm25-and-hybrid-first-answers-on-s3-profile-and-fix).

### Fixed

- **Broad filtered ANN queries can recover a short warm-graph walk by scanning the graph's allowed codes within the existing walk budgets.** Both query paths rerank the shortlist exactly. `blowfish_warm_filtered_scan_fallback_total{outcome}` tracks these scans. See [Round F7](docs/benchmarks.md#round-f7-broad-filtered-walks-crowd-out-allowed-rows-ec2).
- **A multi-query request's top-level `limit.per` no longer collapses its fused rows into one group.** Each leg of a request with `rerank_by: ["RRF"]` and `limit: {per: {...}}` used to decide on its own whether it needed documents, so a leg asked for IDs only dropped the attribute columns the grouping reads, and every row got the same group key (one row returned instead of five). Plain BM25, `Sum` of BM25, and ANN legs now keep those columns. A cold IDs-only `Sum` query also no longer prefetches the documents file it does not read: the cold open and execution share one IDs-only decision. Round CB1b: cold BM25 p50 65.7 to 24.1 ms on the NQ store on S3 (2.7 times) holds, with identical answers. See [Round CB1b](docs/benchmarks.md#round-cb1b-review-fixes-and-a-paired-re-measure).

### Added

- **`blowfish_query_permits_held{path}` shows how many query permits each plan kind holds.** `general` is the plan that keeps its permit across storage awaits, and `columnar` is the typed resident scan. Round MX1 used it to show that cold requests at 20 a second hold about 1.2 of 12 permits, and cost a concurrent warm scan 3.9% of its throughput (at 50 a second, 13.9%, from CPU use rather than permits), so the permit scope is unchanged.
- **Two counters explain why a warm-graph query reaches IVF.** `blowfish_warm_graph_shed_total{site}` counts walks that found no free slot, and `blowfish_warm_filtered_declined_total{reason}` counts filtered queries the graph declined. Round F6 found the first at zero under 32 clients and the second at about 3% of `len_bucket < 50` queries. See [Round F6](docs/benchmarks.md#round-f6-warm-graph-walks-are-not-shed-to-ivf-under-load-ec2).

## [0.1.133] - 2026-12-04

### Changed

- **Writes with up to 320 KiB of encoded WAL payload now commit in one conditional object-store PUT.** Shut down older readers and writers before starting a writable server against the shared bucket. Any writable startup with this release raises the bucket format marker to 7, even if the server never receives a write. The new reader accepts older WAL slots. Earlier releases since v0.1.14 refuse to open a generation 7 bucket, including after checkpointing and GC redact all version 4 slots. After a writable startup, rolling back to an older release requires restoring a pre-upgrade backup compatible with that release.

## [0.1.132] - 2026-12-04

### Changed

- **Repeated warm vector filters pack sign codes for four-row NEON scans on AArch64.** The scan keeps the same shortlist and tie order. A walk stop that bought 1.02× on a broad filter was tried and dropped for its recall cost. In the F5 same-box runs, NB1 throughput at 16 clients rose 36% for `bucket < 50` and 18% for `lang = de`, with the stop included. Dead filter masks now release their memory promptly. See [Round F5](docs/benchmarks.md#round-f5--warm-filtered-vector-search-on-nb1-ec2).

## [0.1.131] - 2026-12-04

### Changed

- **Warm filtered vector scans reuse bounded node lists in code order.** NB1 throughput at 16 clients rose 43% for `bucket < 50`, 35% for `lang = de`, and 37% for `bucket < 10`. A list is built only when a filter mask repeats and never under a lock, so changing masks (a write stream) scan no slower than before. The scan checks returned identical ranked IDs and distances. See [Round F4](docs/benchmarks.md#round-f4-where-filtered-warm-vector-queries-spend-cpu-ec2) and [Round F4b](docs/benchmarks.md#round-f4b-review-fixes-admit-on-the-second-sighting-no-build-under-the-lock).

## [0.1.130] - 2026-12-03

### Changed

- **Filtered vector queries and scalar or string projections can use the typed warm-graph path.** It writes the winners' values directly into response bytes and accepts up to eight named attributes. Filtered traffic keeps its graph warm, and graph search, hydration, and tail scoring share a CPU-worker dispatch. In the SF2b NB1 rerun, `bucket < 50`, `lang = de`, and the unfiltered `["bucket","lang"]` projection improved by 11.5%, 4.0%, and 12.0% at 16 clients. Unfiltered `["id"]` was 10.2% slower with a wider independently calibrated beam and 4.9% faster at matched `ef=232`. `blowfish_typed_queries_total{shape}` counts typed answers. See [Round SF2](docs/benchmarks.md).

## [0.1.129] - 2026-12-03

### Changed

- **A hybrid request's vector leg now heats, calibrates, and is served by the warm graph, so a namespace queried only with hybrid requests earns its graph.** Hybrid 50 plus 50 on NQ 2.68M costs 1.95 times less server CPU at 16 clients (28 against 55 CPU-ms, eventual, paired on one m7gd.2xlarge), with nDCG@10 0.5171 against 0.5170 and no plain-vector regression. Round HV1 in [docs/benchmarks.md](docs/benchmarks.md).
- **BM25 over two fields takes 1.7 to 1.8 times less CPU at limit 10 and limit 50, boosted BM25 takes 4.5 times less, and hybrid (BM25 plus vector, RRF) 1.4 times less, on a namespace of a few dozen segments (BEIR NQ, 2.68M rows, paired against v0.1.126 at 16 clients: BM25 limit 10 8.8 against 14.7 CPU-ms and 510 against 321 q/s, limit 50 12.9 against 23.4 and 359 against 209 q/s, `Sum` of both fields plus `0.05 * popularity` 12.8 against 58.3 and 341 against 97 q/s, hybrid 26.9 against 38.1 and 191 against 137 q/s; every answer is bit-identical).** A staged round now passes the first clause's per-window score bounds to the second: a window (and a row) in which the first clause at its cap plus the second clause's bound cannot reach the lower bound for the `k`th total is skipped, about 10 times fewer windows scored. A boost over both fields (a monotone function of one attribute, bounded by the attribute's actual largest value) takes the staged path instead of the unstaged ladder. The small-term bound pass prefetches the row lengths it reads, a reader memoizes its term lookups, a term no longer builds a per-window span table on every call, and the first staged list is 1,024 rows at every limit up to 64. No setting was added and no format changed.

## [0.1.128] - 2026-12-03

### Fixed

- **Under a 12 GiB memory limit or less, queries on a large namespace ran on the plain reader instead of the compiled tier, because the tier (0.9 GB for 2.68M 1,024-dimension rows) was held to three eighths of the decoded cache and refused.** The compiled tier now lives in its own pool of the decoded cache's size (a quarter of the limit), and its exact-vector cache takes what is left beside the codes. On 2.68M NQ rows at 16 clients, 8 GiB goes from 300 q/s to 1,520 and 4 GiB from 268 to 1,504, the same as with 24 GiB (1,513), with the same top 10 for 1,000 queries. The pool shares one allowance with the general cache, so a tier cannot sit beside a hot set of text readers in a small limit (BM25 and hybrid at 4 GiB were killed by the kernel in the first draft; now they match the numbers without the tier, 43 to 45 q/s BM25 and 26 q/s hybrid, against 39 and 26). A new version of a tier replaces the old one at once, and the pool's resident bytes count against the warm graph and slab builds. Details are in [Round MC1b](docs/benchmarks.md).
- **A hybrid (RRF) query could lose a row from one leg when the other leg returned the same row.** The legs read different columns (an ANN leg that names no attributes reads none), and when both returned an ID the later leg's narrower document replaced the earlier one's, so the first leg was ranked again without the attributes its filter or boost reads (a boosted BM25 leg with a filter lost its top rows, which then ranked once instead of twice in the fusion). The legs' documents are now merged, keeping every attribute either read. The same leg alone, plain BM25, an attribute-only rank, and a filtered ANN leg were never affected on their own. The property test now includes boosts and a filtered ANN leg.

## [0.1.127] - 2026-12-03

### Changed

- **A plain vector query that sends `include_attributes: ["id"]` (or `[]`) now takes the typed ID-only path, about 2.1 times the q/s with eventual consistency on a warm graph (BEIR NQ, 2.68M rows, 16 clients, paired against v0.1.126: 7,452 against 3,581 q/s; p50 at one client 0.7 against 1.3 ms).** The benchmark client sends this list, and it used to run the general path. Answers are identical (byte for byte in tests, strong and eventual). Strong queries are unchanged, since the bucket check dominates them. No setting and no format change. See Round SF1 in `docs/benchmarks.md`.

## [0.1.126] - 2026-12-03

### Changed

- **BM25 over two fields takes half the CPU at limit 10 and limit 50, and hybrid (BM25 plus vector, RRF) about half, on a namespace of a few dozen segments (BEIR NQ, 2.68M rows, paired against v0.1.125 at 16 clients: BM25 limit 10 15.5 to 16.5 against 30.3 to 33.9 CPU-ms and 301 to 330 against 151 to 164 q/s, limit 50 21.5 to 22.4 against 42.9 to 45.1, hybrid 27.4 to 28.7 against 54.4 to 57.3 and 175 to 188 against 89 to 98 q/s), because a two-field `Sum` over several segments runs in stages that share one floor per clause.** The cheap clause (`title`) is listed above a floor shared by every segment, the expensive clause (`text`) is scored for those rows, and their `k`th total gives a lower bound that fixes the floor the expensive clause is searched with, so it scores about 21 windows per segment instead of about 160. Answers are identical (the ids and distances of 100 NQ queries, and the property test against the exhaustive path); no setting and no format change. See Round H2 in docs/benchmarks.md.

## [0.1.125] - 2026-12-03

### Changed

- **A small namespace with no recluster tier answers vector queries from the resident exact scan, about 5 times less CPU per query (8.2 to 1.6 ms) for tenants of 1,000 to 5,000 rows.** The scan (Round T11) used to run only beside a tier, so every small tenant went through the IVF plan, which reads, checks, and converts every row of a segment that small. Now a namespace with no tier whose segments are all small (16,384 rows or fewer) and an unfiltered cosine query is scored exactly from prepared blocks in the decoded cache. A segment's block is built on its second query, so tenants asked about once never occupy the cache. The second query of a cold small namespace therefore reads its index object to build the block (one extra read round, once), and speculative, recall-sample, and other non-admitting runs neither count as a touch nor build. Builds are bounded to half the query workers at a time and run their CPU work on the worker pool. Recall@10 is 1.0000. The hot set is now resident (about 3 KB per row, charged to the decoded cache). No setting and no format change. See Round ST1 in `docs/benchmarks.md`.

## [0.1.124] - 2026-12-03

### Changed

- **`lang = de`-style filters (a fifth of the rows, correlated with the vectors) answer 4 times faster on the warm graph (298 to 1,184 queries per second at 16 clients, recall 0.982 to 0.999, p90 22.8 ms to 3.3 ms on NB1's 1M rows), and the 1-to-5 percent filters 1.2 to 1.4 times.** A filter between 1 in 8 and 1 in 3 of the rows first walks a 64-row pilot: a query whose neighbors pass gets a beam sized to its own pass rate (about 400 where it was 2,000), and one whose neighbors do not goes to the code scan, which now answers filters up to 1 in 4 of the rows instead of running its whole beam, finding too few rows, and falling to the IVF probes. The scan's screen is 1,000 rows plus 100 per wanted row where it was 5,000 (recall@10 0.9998 or better on NB1's 1 to 5 percent filters). Heat now charges each tier its own vector stage instead of the whole query's CPU once per tier, and counts a filtered query only where a graph could serve it (a page of more than 10 rows under a filter broader than 1 in 8 no longer does).
- **A node with 10,000 tenants (987K rows, a Zipf-like mix of 20 to 3,000 rows each) has every row in a segment 140 s after a load ends instead of 259K of them after 40 minutes, holds 1.0 GB of RSS after indexing instead of 7.3 GB, and answers a tenant's first query as fast as a repeat (long-tail p90 14 ms instead of 63 ms), because the indexer works on namespaces concurrently instead of one at a time.** The sweep did every step for one namespace at a time (about two dozen dependent object-store round trips for a 40-row namespace, and every namespace's garbage collection inline every 60 s), so it was a single request stream. Now each namespace's work runs in its own task, at most one at a time per namespace so its publications stay in order, with as many tasks as the store's connection budget allows (`fetch_concurrency` divided by the 8 requests a pass has in flight at its peak, 64 by default) and a memory budget on the tails they build (`max_unindexed_bytes`, so a large namespace builds under the bound it always had). Namespaces with work go first; an idle namespace is checked for another writer with one HEAD of the next WAL slot, at most 100 a second in total (it was a whole pass of requests per namespace per sweep), and garbage collection is spread over its half-retention round. A pass reads without admitting to the block caches (it reads each segment once and then retires it), which kept 2 GB of one-pass blocks out of memory at 10,000 tenants. After a namespace of at most 1,024 rows is first indexed, one nearest-neighbor query (and one text query) warms the **disk** block cache only (nothing enters memory), so a first query costs one round trip instead of three; without a disk cache nothing is primed. No setting changes. New metrics: `blowfish_indexer_visits_total{class}` and `blowfish_indexer_passes_total`. Measured on one m7gd.2xlarge with real S3 and NB3's dataset; ingest and warm queries of a single namespace are unchanged (Round MT1 in `docs/benchmarks.md`).

## [0.1.123] - 2026-12-03

### Changed

- **Bulk ingest with indexing off is 1.87 times faster, and 1.13 times faster end to end at 16 clients, because a commit no longer copies the whole unindexed tail.** Publishing a write used to deep-copy the namespace's unindexed rows (the document, mark, and shadow maps) and then drop the old copy: 14 ms per 5,000-row commit at 100,000 rows in the tail, 70 ms at 700,000, with the commit's lock held the whole time, which capped writers at about 25K rows per second whatever the CPU. The tail is now held in persistent maps, so a commit shares the earlier rows (replay at 800,000 rows falls from 70 to 2.4 ms), and the commit's byte count comes from the vector strings' lengths instead of serializing the entry a second time (45 to 4 ms). On the W16 load (800,000 rows, 5,000-row bodies of 1,024-dimension f16, 16 clients) ingest alone goes from 22.9K to 43.0K rows per second with write p90 0.41 times, and end to end from 27.4K to 31.0K rows per second with p90 unchanged and 1.16 times the peak memory. Documents and query results are identical. No setting and no format change. See Round W17 in `docs/benchmarks.md`.
- **BM25 over two fields and hybrid (BM25 plus vector, RRF) queries are 4 to 10 times faster at 16 clients on a namespace of a few dozen segments (BEIR NQ, 2.68M rows: BM25 78 against 19.9 q/s and hybrid 47.3 against 8.7 q/s with NB2's parameters, 9.6 and 10.1 times when paired), because the decoded cache no longer evicts the text readers on every query and a `Sum` over several segments is decided once.** A text reader was charged a flat 17 MB for window maxima it holds only as they grow, so 50 readers overflowed the cache and each query rebuilt their dense-term arrays; the warm ANN tier and the readers then evicted each other in a hybrid query, and each segment proved and hydrated its own top 10. Readers are now charged their real size, a large view displaces only entries unused for 1,024 accesses, and one decision across all segments accepts against the global kth score and hydrates only the winners. Answers (ids, order, and score bits) are identical, checked against the exhaustive path by a random-request test.
- **A namespace that is queried only with filters now gets its warm graph, and a hot one gets it in about 8 minutes instead of 16 (or never).** Filtered vector queries (up to `top_k` 100) now count as heat, and the 10-minute heat dwell ends early (never under 60 s) once a tier's queries have cost a quarter of its build's estimated CPU. On 1M multilingual 1,024-d vectors, filtered queries at 16 clients ran 4 to 64 times faster than the same server before it had a graph (for example 1,830 against 38 q/s at a 5 percent filter), with recall unchanged to within 0.02. Quiet namespaces wait the full 10 minutes as before. No new setting.
- **The warm graph's source read is 6.5 times faster (181 s to 28 s for 1M rows), so a graph is built 1.7 times sooner (384 s to 232 s) and serves about 150 s earlier.** The build read each leaf cluster from object storage one round trip at a time; it now keeps up to 16 reads in flight, in order, with the bytes in flight capped at 32 MiB. The graph is the same.
- Eventual-consistency ID-only vector queries are now answered from the resident warm graph with no WAL probe, as the general path answers them (about 3 times faster at 1 client on a local fixture), and strong queries on a trusted single writer skip the probe too.

### Fixed

- **`blowfish serve` no longer panics on SIGTERM against S3 with "A Tokio 1.x context was found, but it is being shutdown".** Shutdown dropped the I/O runtime while blocking threads that drive yielded queries (and reactor threads whose requests had timers and sockets registered on their own runtimes) were still polling it, which only shows when a request waits on the network or timers, as S3 requests do. Shutdown now stops accepting, drains requests for the grace period, drops the connections of any that remain and joins the reactor threads, cancels yielded queries, and waits for every blocking thread that drives one before the runtime is dropped. If one is still running (a long CPU-bound step), the process exits without shutting the runtime down. Acknowledged writes are in the WAL before they are acknowledged, so none are lost.

## [0.1.122] - 2026-12-03

### Changed

- A single-writer server answers strong-consistency queries from its in-memory state, with no request to the bucket, while that state was committed or refreshed in the last 5 seconds. Strong 1-client p50 falls by one bucket round trip (about 8 ms in-region) and is within noise of eventual. Read-only replicas and multi-writer servers still probe the WAL on every strong query.

## [0.1.121] - 2026-12-02

### Changed

- **A cold 10M ANN query is served from its routing and codes about 4 s after the first query instead of 14 s, because the stager serves the verified bytes from the page cache while they are written to disk.** The 14 s was the `fsync` of 1.6 GB to a 125 MB/s volume (the S3 transfer is about 3 s). The tier is published once every range has landed, been checksummed, and its source identities were rechecked; each read still verifies every block, and the durable stage replaces the live one when it is synced. A crash before then leaves no completion record, so the next start downloads again. 1-client cold p50 falls from 179-192 to 86-112 ms, and the 15-minute mean at 16 clients is no worse (115.8 against 120.1 ms). Details are in [Round C60](docs/benchmarks.md).
- Capacity eviction takes the least recently used stage, and a tier's exact-vector tail before its code stage when both were last used together (so a tail never outlives the code stage it extends), a tail finished after its code stage was evicted is dropped, and a tier waiting for the tail slot no longer re-plans on every query.

## [0.1.120] - 2026-12-02

### Changed

- **A cold 10M ANN query on a node with a disk cache is served from staged routing and codes after about 15 s instead of 340 s, because the stager now publishes them as soon as they are verified and copies the exact vectors afterwards.** Until the vector tails land (as a second stage, still paced behind queries), the rerank reads the exact vectors from object storage, and the answer is the same bit for bit. On a cold 10M ANN over S3 with 16 steady clients on 8 vCPUs, the mean latency over the first 15 minutes falls from 174 to 119 ms (1.46x), and 1-client cold p50 is unchanged. A restart before the vectors finish now keeps the routing and codes stage (restart p50 228 to 125 ms), where it used to discard everything. Details are in [Round C59](docs/benchmarks.md).

- **On Apple silicon and other ARM servers, a warm vector query's exact rerank reads stored f16 vectors directly instead of decoding them into a buffer first.** A NEON kernel widens and multiplies in the same order as before, so distances are bit-identical. On the warm NQ benchmark (2.68M x 1024, an M4, 16 clients), top_k 100 queries went from 10,200 to 10,970 per second (1.075 times) with 7.7 percent less server CPU per query; top_k 10 is unchanged to 1.02 times. x86 keeps the existing path.

## [0.1.119] - 2026-12-02

### Changed

- **A cold query on a node with a disk cache uses about 1.2 times less CPU and has about 1.1 times lower p50 under load, because the background ANN stager now yields to queries and a block spills to disk on its second fetch.** While a query is reading from object storage, the stager copies one range at a time instead of four (it still finishes: 335 s instead of 171 s under steady 16-client load, and 168 s with no load, as before), and a block fetched for the first time stays in memory and is written to the disk tier only when it is fetched again. On a cold 10M ANN over S3 with 16 clients on 8 vCPUs, p50 went from 697 to 620 ms and CPU per query from 289 to 239 ms; with 1 client, p50 stayed at about 225 ms and CPU fell from 816 to 606 ms. Restart warmth was no worse in the ANN restart tests, but a block that was read only once before a restart is no longer on disk afterwards. There is no new setting.

### Fixed

- **A plain vector query that asks for `vector_encoding: "base64"` now takes the fast ID-only path.** The setting only changes how returned vectors are encoded, and an ID-only answer returns none, but the fast path declined such requests, so they ran on the general path. Answers are byte-identical.

## [0.1.118] - 2026-12-02

### Changed

- **A cold query run on a node with a disk cache uses about 10 percent less CPU (19 percent with 4 KB blocks), because the disk tier writes its blocks more cheaply.** On a cold 10M ANN over S3 with 16 clients on 8 vCPUs, one flat directory of block files made every cache spill queue on a single directory lock, each block took a temp file, four writes, and a rename, and the stager's f16 packing ran one word at a time. Blocks now live in 256 shard directories, are written with one vectored write and no rename, and the stager packs four words per step; staged bytes are identical and query results do not change. CPU per query went from 282 to 255 ms and p50 from 695 to 658 ms in the default configuration (1 client: 742 to 702 ms, p50 unchanged). The disk cache changes layout: existing cache files are removed at startup and refill on use, so a restart after the upgrade starts with a cold disk tier (the ANN stage is separate and stays).

## [0.1.117] - 2026-12-02

### Changed

- **Deleting rows by ID is 2.3 to 3.1 times faster.** A plain `deletes: [ids]` write (no `delete_condition`, no filter in the same request) used to read the whole document of every row it deleted. It only needs to know which IDs are live, so it now reads row IDs alone, and it no longer copies the namespace's shadowed set for each commit. Responses, deleted IDs, BM25 scores, filter results, and the WAL record are identical. On a local 1M-row namespace, IDs per second at 10k per batch went from 215k to 499k with one writer and from 256k to 789k with eight; at 100k per batch, from 374k to 1.0M.

## [0.1.116] - 2026-12-01

### Changed

- **A warm graph's calibration replay after an install or a swap takes about 2.3 times less time and 2.5 times less CPU.** The effort controller replays banked queries against a new graph, running the IVF plan and the 2x-probe IVF plan for each. Those answers do not depend on the graph, so a replay now keeps them for the snapshot it ran on and the next replay (the walk after a swap) reuses them, and the replay measures serving cost on one sample in eight instead of every sample. What the controller accepts is unchanged: the same answers feed the same lower-bound rule. On a 1M x 768 fixture on an M4 under 16 clients, a fresh graph settled in 25 s instead of 46 s and the walk after the swap in 4 s instead of 20 s (CPU 8.4 s instead of 20.9 s); on a fixture where IVF recall is 1.000 the first replay took 151 s instead of 562 s.

## [0.1.115] - 2026-12-01

### Changed

- **A warm vector query no longer rescores the small index segments that no recluster tier covers through the IVF plan, which cost about half of its CPU under steady writes.** A namespace with a tier and steady writes holds a handful of segments (hundreds to thousands of rows each) the indexer flushed since the tier was built, until a delta tier takes them in at 4 percent of the base. Each query read, checksummed, converted, and scored essentially all of their rows. They are now prepared once (vectors, eight-bit screen codes, norms) and kept in the decoded cache, and a query scores them exactly with the tail's certified screen; the typed ID-only path no longer declines when a tier does not cover every segment. On a 1M x 768 cosine namespace with about 6k uncovered rows (Apple M4), 8 clients: 10,956 versus 2,096 q/s with no writes, 6,708 versus 1,470 q/s under 50 upserts/s, and 3,757 versus 1,776 q/s under 500 rows/s, at the same recall and overlap. Cosine, unfiltered queries; larger uncovered segments still use the IVF plan. No new setting.

## [0.1.114] - 2026-12-01

### Fixed

- **A namespace with a delta tier no longer serves the slower per-tier walk for minutes after its delta graph is installed under heavy load.** The stitch that joins a base graph to its delta graphs was built on the two background-priority build threads, which a saturating query load starves (139.6 seconds against 0.18 idle in process; 700 seconds on the M4 server). Stitch builds now run on their own normal-priority threads (1.32 seconds in the same test), and a delta's finished graph reuses its first-pass graph's bridges bit for bit instead of rebuilding them (they depend on the hub and the delta's codes, not its links), so the swap installs a ready stitch. A repack, a reorder, or a different slab still builds its own.

## [0.1.113] - 2026-12-01

### Fixed

- **A namespace with a delta tier no longer rebuilds its stitched graph while two replacement graphs are being verified.** When two candidates were verified at once, the stitch that serves queries could be dropped, so queries went back to the slower per-tier walk until it was rebuilt. The serving plan's stitch is now kept, and its effort measurement restarts when the stitch lands, so it no longer mixes per-tier and stitched samples.

## [0.1.112] - 2026-12-01

### Changed

- **A namespace with a delta tier answers a warm vector query from one walk across the base and the delta graphs, about 1.15 to 1.18 times as fast.** A base and its delta tiers used to walk each graph separately and rerank 30 rows per tier, and a delta holding 5 percent of the rows cost nearly as much as the base because its beam could not narrow. Now the graphs are joined by 32 links from each delta row into the base (and links back), and one beam, one shortlist of 30, and one exact rerank answer for the whole plan. On the 2,681,468-row NQ fixture with a 5 percent delta (134,072 rows) on an Apple M4, through the HTTP server with 16 connections at `top_k` 10: 17,704 queries per second against v0.1.111's 14,975 (1.18 times; about 1.15 times at equal recall, 0.9636 against 0.9619 to 0.9651), 1.48 times at `top_k` 100 (9,456 against 6,370 at recall@100 0.9586 against 0.9597). Rows next to the writes are found more often on the whole (recall@10 over queries near the delta's rows 0.957 against 0.873) but new embeddings that sit between existing rows are found 0.5 to 0.7 points less often (0.978 against 0.985). The bridges are built in the background in about 4 seconds, take 62 MB on a 3.9 GB base graph, and are rebuilt when a tier is replaced, and each tier answers from its own graph meanwhile. Filtered queries are unchanged. A single graph with no delta is 0.7 percent slower.

## [0.1.111] - 2026-12-01

### Changed

- **A BM25 query that adds two or more numeric boosts streams its candidates from ranked lists instead of scanning every row.** A boost group nested inside the sum, such as `Sum(BM25, Sum(popularity, freshness))` or `Sum(BM25, Max(a, b))`, had no ranked stream and scanned every matching row. Each monotone boost now gets its own stream. On 1M MS MARCO rows (100 queries per shape, one client), the nested shapes went from 245 to 247 ms at the median to 9 to 24 ms, 10 to 27 times faster. Flat sums such as `Sum(BM25, a, b)` are about 2 times faster (50 to 25 ms). Boosts that cancel each other out (negatively correlated) now give up on the lists early, 1.46 times faster. Results are identical: the same IDs, tie order, and score bits on all 2,300 paired queries.

## [0.1.110] - 2026-12-01

### Changed

- **The warm graph's out-degree is 48 instead of 32, and it answers a query about 1.2 times as fast, but it takes about 23 seconds longer to build.** On the 2,681,468-row NQ fixture on an Apple M4 (in process: query rotation, graph walk, and the exact rerank of 30 rows, 10 threads; three builds of the new graph against four of the old), the graph reaches recall@10 of 0.965 at `ef` 45 to 54 instead of 74 to 89 and 0.975 at `ef` 69 to 76 instead of 108 to 125, which is 51,500 instead of 43,000 queries per second on average at 0.965 (1.20 times) and 41,900 instead of 33,700 at 0.975 (1.24 times), because the one-bit screen makes the extra edges cheap. The graph's links grow by 64 bytes a row (172 MB on this fixture, 4.9 percent of the graph). A denser list needs a wider first-pass build beam (96, it was 64), so the first pass takes 53 seconds instead of 33 and the whole build 80 instead of 57. A tier's warm graph starts serving after the first pass, so it starts serving about 20 seconds later after an install. The serving effort controller now starts at 48 and may go as low as 32, a `top_k` above 30 widens its beam to 2 times `top_k` (it was 2.56), and a filtered search that walks the graph widens its beam by 40 times `top_k` over the filter's share (it was 80), because the denser graph reaches the same recall with narrower beams. Graphs live in memory, so a server that upgrades rebuilds each one at the new degree when its namespace next heats.

## [0.1.109] - 2026-12-01

### Fixed

- **`flush_cache` no longer returns while a background disk write still holds the cache.** A disk-cache write started behind a read signaled "finished" before it released its handle on the disk index, so a store dropped right after `flush_cache` kept its disk-bytes gauge for a moment longer. The write now releases the index first. Query results were never affected.

## [0.1.108] - 2026-12-01

### Changed

- **After a recluster replaces a tier, its warm graph serves about 6 times sooner.** On a 2.68M-row, 1,024-dimension tier on an Apple M4, the time from a tier's install to its warm graph serving fell from 788 seconds on average to about 2 minutes. Two changes stack. First, a new graph is calibrated by replaying a bank of the namespace's recent queries (seconds) instead of waiting for live traffic to sample every effort (G40, 3.6 times sooner). Second, the graph serves after one Vamana pass while the second pass finishes in the background (G41, a further 1.6 to 1.9 times). The finished graph must then earn its own effort on a replay, judged by the lower confidence bound of its recall, while the first pass's graph keeps serving. It is swapped in only when it does, and the first pass's graph is freed at the swap. A live query is only ever answered by a graph at an accepted effort, or by IVF. Until the swap, the first-pass graph serves at a higher effort for the same recall, about 20 percent fewer queries per second. A failed verification keeps the first pass's graph serving and retries the build 30 minutes later. Banked queries are capped by count and by bytes (18 MiB), and are freed when a namespace goes idle. A replaced tier stops its replay, and a tier that starts at an inherited effort no longer resets its sibling's serving effort.

## [0.1.107] - 2026-11-30

### Fixed

- **A cold search's background speculation no longer outlives its slot, and clearing the caches really clears them.** When a cold search's speculative run was cancelled, a background read that was already decoding could finish afterwards: the engine's single speculation slot was released early, and the read could put data back into the decoded caches after an operator or benchmark had just cleared them. The speculation now keeps its slot until every background read has finished, and each cache rejects data from requests that began before the latest clear. Query results were never affected.

## [0.1.106] - 2026-11-30

### Changed

- **Multi-token text filters read only the posting blocks that can still match.** `ContainsAllTokens` and phrase filters used to fetch and decode every posting block of every token, one token at a time in query order, even after the intersection had shrunk to a few rows. They now start with the rarest token and, for each later token, read only the posting blocks whose rows overlap the rows still matching, with no format change and identical results. Warm CPU on a three-token filter with a rare token falls to about a third (0.31 to 0.37 times); phrase filters resolve all their terms in one wave, which makes cold phrase filters 1.2 to 1.5 times faster on S3. Filters made only of common tokens are unchanged.

## [0.1.105] - 2026-11-30

### Changed

- **Disk-cache fills no longer block reads.** A fill used to create, write, and rename its file while holding the disk cache's index lock, which every cached read also takes, so a cold query's later read waves queued behind its own fills (one fresh 10M query waited 1.86 s in total on that lock). A fill now reserves its block under the lock, writes and renames the file outside it, and publishes the block under the lock; readers only ever see complete files. Cold 10M ANN queries with an empty in-memory cache are 1.07 times faster (p50 234 to 218 ms on S3). Fills reserve and commit block by block, so disk use never passes the cache budget, and a fill that is abandoned partway gives back its bytes and removes its files.

## [0.1.104] - 2026-11-30

### Changed

- **ID lookups on consecutive integer IDs skip the ID index.** When a segment's IDs are exactly a run of consecutive integers (for example rows upserted with IDs 0, 1, 2, ...), its manifest entry records the first ID, and `id` Eq, In, and range filters, IDs-only results, and the check for rows overwritten by unindexed writes compute each row from its ID with no reads. On a 2M-row namespace on S3, a cold `id Eq` query is 1.7 to 1.8 times faster and a 16-ID `In` 1.9 to 2.2 times; with a 32-entry unindexed tail, 1.2 to 1.3 times. Segments with string IDs or gaps keep today's path at the same speed.

### Upgrade notes

- Segments written by v0.1.104 can carry the new manifest field, and v0.1.103 and older refuse a manifest with a field they do not know. To roll back after v0.1.104 has indexed a namespace, restore a backup of its prefix taken before the upgrade.

## [0.1.103] - 2026-11-30

### Changed

- **Cold strong queries with an unindexed WAL tail find it in one round.** A cold strong open used to probe the tail's slots in two serial waves after the manifest read (about 70 ms) before it read the commit records and their payloads. It now lists the namespace's `wal-data/` beside the manifest read and, when the manifest lands, reads the whole tail (its commit records, the slot that proves where it ends, and up to 32 payload bodies) in one wave. With a 32-entry tail on S3, a cold ID lookup is 1.5 to 1.6 times faster and BM25 1.4 to 1.55 times, on namespaces with a long history as well as new ones. Tails made only of small writes (under 64 KiB each, stored inline) keep today's path, as does an empty tail, at the same latency. The end of the tail is still proven by a slot read issued after the manifest, so strong consistency is unchanged.

## [0.1.102] - 2026-11-30

### Changed

- **Phrase filters (`ContainsTokenSequence`) on common phrases are 1.41 to 1.74 times faster.** The matcher built a tree of rows and position lists for every term and then probed them, about half of its CPU. It now merges the terms' position streams in row order with reusable buffers. On 1M MS MARCO passages with a cold phrase cache, 16-client throughput rose 1.74 times for common two-word phrases and 1.41 times for three-word phrases, with 1.5 to 1.8 times less server CPU per query and identical results. Other query shapes are unchanged.

## [0.1.101] - 2026-11-30

### Changed

- **After a recluster or repack, warm vector queries return to the graph 2.44 times sooner** (490 s instead of 1,197 s on NQ). The replacement tier used to earn the 10-minute demand gate again before its graph was built, and a graph retired for masked rows reset that clock as well; until then warm queries ran on IVF (p90 40 to 52 ms instead of 13). The replacement now inherits the demand the replaced tier measured. Recall, peak memory, and foreground p90 during the build are unchanged or slightly lower.

## [0.1.100] - 2026-11-29

### Fixed

- Recluster no longer panics on a row whose distances to every candidate leaf are non-finite. A euclidean f32 vector with huge components (about 3e19 or more) overflowed the norm, so every distance was infinite or NaN, the row was left without a leaf, and the refine step panicked. Such rows are now placed by exact distance; every other row is assigned exactly as before.

## [0.1.99] - 2026-11-29

### Changed

- **Cold strong ANN queries with an unindexed WAL tail are about 1.3 times faster.** A cold vector or BM25 query with `consistency: strong` waited for the tail to be confirmed before it began searching the checkpoint. It now searches the checkpoint while the tail is read and merges the tail's rows when they arrive, with identical answers: cold ANN 1.28 times, filtered ANN 1.31 times, and BM25 1.08 to 1.11 times faster with a 32-entry tail on S3 (one such early search runs at a time per process, because uncapped they competed for bandwidth and raised filtered p90). Warm queries and queries without a tail are unchanged.

### Fixed

- Cold queries could hang forever with 0 percent CPU when a request sharing a coalesced object-store read was cancelled (client disconnect, timeout, or an aborted early search) while another request waited on the same read, or while a read held a fetch permit nobody was polling; under concurrent cold ANN and filtered ANN load this stalled whole requests. One cause was a lost wakeup in `futures` `Shared` (0.3.34) when a clone is dropped right after another task's wake. The range cache now uses its own shared-fetch primitive: no lost wakeup (a cancelled waiter hands off any pending wake), it never blocks a worker thread while a fetch is polled, and a panic inside a fetch fails its waiters instead of leaving them pending. A filtered ANN query on a namespace whose recluster tier covers only some segments could also stall warm-up on unpolled filter reads; warm-up now polls them.

## [0.1.98] - 2026-11-29

### Changed

- Warm vector queries on a freshly built or reclustered tier are 1.33 times faster while the tier's exact-vector cache fills: the compiled warm path no longer plans and scans a query it then has to rerun on the plain path. Its fast-scan tables are also built with AVX-512 on x86 for every query (1.07 times in steady state). Answers are unchanged.

## [0.1.97] - 2026-11-29

### Changed

- Deleted vectors are reclaimed by repacking: once a fifth of an IVF tier is masked, the auto-recluster rewrites its slabs without the dead rows and keeps the trained centroids, instead of rebuilding the tier. On 10M rows with 40 percent deleted that takes 68 s instead of 1,555 s (22.9 times faster) and writes half the bytes, with recall@10 0.974 (the masked tier: 0.970). When a base holds under half the rows its leaves were trained on, it is rebuilt over the live rows instead. The masked rebuild is gone.
- A base build now records the rows its leaves were trained on (`leaf_rows` in the manifest). Once a base build has written it, v0.1.96 and older cannot read that manifest, so do not roll back past this release after it has run a base build.

## [0.1.96] - 2026-11-29

### Changed

- x86 servers with AVX-512 BF16 (AMD Genoa and Intel Sapphire Rapids and newer) now use the same certified BF16 matrix kernels as Arm for segment k-means and recluster assignment. Bulk ingest is 1.08 to 1.12 times faster on those CPUs and a 100K-row segment build 1.30 to 1.37 times faster, with byte-identical segments.

## [0.1.95] - 2026-11-29

### Changed

- **Cold strong ID lookups are 1.4 to 1.7 times faster.** A cold `id Eq` or short `id In` query (up to 256 IDs) with `consistency: strong` waited for the unindexed WAL tail to be confirmed before it began seeking the IDs in the checkpoint and reading their rows, about a third of the query. It now starts that seek and row read as soon as the manifest arrives, in parallel with the tail, warming the same caches the unchanged read path then uses, so answers are computed exactly as before. On S3 with a 32-entry tail, p50 is 1.37 to 1.48 times faster; with an 8-entry tail, 1.60 to 1.66 times; with no tail, 1.20 to 1.31 times. It runs only when the namespace is opened cold, and it is dropped when the tail rewrites every requested ID.

- **A document reindex writes 16 times fewer manifest bytes.** `blowfish reindex` converted documents one segment at a time and published each one in its own fenced transaction (two full manifest writes per segment), so a pass over N segments wrote 2N manifests. On a 100M-row namespace with 1,787 segments and a 46.5 MB manifest, that is about 166 GB of manifest writes. Segments still convert one at a time, but their replacements now publish 16 at a time (or every 30 seconds). On 256 segments, manifest bytes fall from 25.5 to 1.58 MB, the pass from 29.1 to 3.2 s, and query p50 during it from 37.7 to 19.5 ms. A crash before a batch publishes leaves its converted objects for GC, and the next pass converts them again.

## [0.1.94] - 2026-11-29

### Changed

- **Bulk ingest is up to 1.26 times faster.** A segment build used to run most of its CPU work one step after another on the async thread: sizing each document, packing its vector, compressing document blocks, building filter columns (keyed by each value's string form), and re-parsing the finished ANN object. These steps now run in parallel on the build pool, filter columns use typed keys, and the ANN job returns the final object. On 2.68M 1,024-dimensional NQ rows on S3 (8 vCPUs), a 16-client bulk load runs at 39,075 rows per second instead of 31,075 (write p90 2.45 s instead of 3.46 s) and a 4-client load 1.15 times faster; segment builds take 51.5 s instead of 65.5 s. Objects and answers are unchanged.

### Fixed

- **The unindexed tail's prepared vector blocks count against the cache budget.** Vector queries over the unindexed tail keep a prepared block of its vectors per namespace, and up to 16 of them could live outside the decoded-cache budget. With faster segment builds keeping the tail small enough to use them, a bulk load with vector queries running reached 10 to 13 GB of RSS. Blocks are now charged to half of the budget (the decoded-vector cache gets the other half), superseded blocks are released when a newer snapshot replaces them, and a block that does not fit falls back to the per-row path. With queries running during the load, peak RSS is 0.56 times the previous release's at 4 clients and 0.83 times at 16, and query p90 is lower.

## [0.1.93] - 2026-11-29

### Changed

- **Cold token-set filters are 4.7 times faster: text segment format 9 stores the subword index.** `ContainsAllTokens` and `ContainsAnyToken` on WordV3 and WordV4 used to build each segment's subword index by scanning its whole term dictionary, so a cold query read every segment's dictionary. Format 9 writes that index beside the dictionary in small fenced chunks (about 1 percent of the text object), and a cold query reads only the chunks for its tokens. On a 10M-row namespace on S3, a cold one-token filter falls from 4,408 to 934 ms and from 2,562 to 1,297 MB read; three tokens and `ContainsAnyToken` are about 5 times faster. Answers are identical. New segments are written in format 9; formats 7 and 8 stay readable and are left as written, so existing segments gain as they are rewritten. **Format note:** v0.1.92 and older cannot read format-9 text segments, so after this release writes to a bucket, do not go back to an older binary.

## [0.1.92] - 2026-11-29

### Fixed

- **A writer on v0.1.87 to v0.1.91 could re-upload the same text segment forever:** v0.1.87 (text format 8) began treating format-7 text objects, which the releases just before it wrote, as needing an upgrade, but the upgrade returns format 7 unchanged by design. So the first time a v0.1.87 to v0.1.91 writer opened a namespace holding one, its text upgrade uploaded an identical copy of the object under a new name about 700 times a minute without ever publishing a manifest, holding that namespace's indexer and writing objects without bound. Format 7 now counts as current, and an upgrade whose result would still need upgrading fails with an error instead of looping. If you ran v0.1.87 to v0.1.91 on such a bucket, upgrade now: the copies it left are unreferenced, and garbage collection removes them once they are older than the retention window. Namespaces created by v0.1.87 or later are not affected.

### Changed

- **A warm graph over a base and its delta tiers stays promoted and runs 1.6 times faster:** a busy build slot now retries in 20 s instead of giving up, a plan with two graphs calibrates both against the whole plan, the cost model counts the CPU that IVF search spends on worker threads (it saw IVF at about a quarter of its price), and the typed ID-only path serves a base and its deltas together. The effort controller now runs one controller per plan, needs 2.4 to 3.5 standard errors before stepping down, and withdraws a serving effort only on evidence (a coin flip at parity used to withdraw it, which kept a plain store from promoting for an hour). On a 5 percent delta store of NQ 2.68M, 16 connections, plain `top_k 10`: 7,630 to 12,254 q/s (1.61 times), both graphs usable for the whole 30-minute run, recall@10 mean 0.9651.
- **Strong queries on S3 share their WAL check under load:** every strong query checks that no newer WAL entry exists, which on S3 is one HEAD request per query. With 24 or more queries waiting, they now share probes that start on a 600 microsecond tick, several in flight at once, and a query only uses a probe sent after it arrived, so strong consistency is unchanged. On a warm 200K-row NQ graph on S3 at 256 clients, HEADs fall from 12,130 to 1,525 per second (8 times fewer, which also cuts S3 request charges), throughput rises from 12,149 to 14,334 q/s (1.18 times), and p90 falls from 25.7 to 21.5 ms. At 16 clients nothing changes; at 64 clients HEADs fall 6.3 times, and throughput is 13 percent lower because each query waits up to one tick (p50 +1.5 ms). Local disk stores are unchanged.
- **Past half the unindexed-WAL window, a bulk load's commit groups are paced to the indexer's drain rate:** each group waits up to 2 s (its bytes divided by the indexer's smoothed rate, scaled by how far the tail is into the second half of the window) instead of running the tail into the limit and then sleeping through a whole index pass together. On a full NQ load (c7gd.2xlarge, alternating with v0.1.91) write p90 at 8 clients is 2.2 s against 2.4 s (the unpaced W12 change: 4.1 s), at 4 clients 1.04 s against 1.10 s, and at 16 clients 3.8 s against 3.7 s (unpaced: 5.6 to 7.4 s); rows per second are 1.27, 1.62, and 1.24 times v0.1.91 at 4, 8, and 16 clients. Peak RSS is 1.5 to 1.6 times v0.1.91 because the faster writer keeps the whole 2 GB window full: a jemalloc heap profile puts 60 to 74 percent of the live heap in the tail's documents, and a 1.3 GB window brings it to 1.13 to 1.18 times for 7 to 10 percent of rows per second.
- **A bulk load's commit worker does 1.6 times less serial work per entry, and a lone write behind a bulk load waits half as long:** a plain write of 64 KiB or more is expanded and normalized on the blocking pool before it queues (the worker reuses the rows only when the schema is still the one they were checked against), the entry's size is counted while its payload uploads, and its documents move into the state at replay instead of being cloned. On a c7gd.2xlarge, W4's full NQ load at 16 clients ran 1.18 times faster (28.0K against 23.7K rows per second) with the lone write at 1.6 s against 3.2 s at p50; the load is now limited by the indexer, and peak RSS is 1.4 times higher because the writer fills the 2 GB unindexed window.
- **A write no longer copies the whole unindexed WAL tail under the state lock before it queues:** the read-only check at the top of every write took a strong snapshot, which cloned the tail's maps (hundreds of thousands of entries during a bulk load) once per request. It now uses the published state after one shared WAL probe, as queries do. State-lock wait per entry fell from 30 to 8 ms at 16 clients, and WAL serialization and compression run off the reactor threads. Together with the changes above, the full NQ load at 16 clients runs 1.29 times faster than v0.1.90 (30.3K against 23.5K rows per second), 1.59 times at 8 clients, with the lone write at 1.0 s against 3.2 s at p50.
- **A backpressure 429 tells the writer when the running index pass will publish, not when the whole unindexed tail would be indexed:** `Retry-After` was 12.8 to 14.6 s on a 2 GB tail while the pass had about 7 s left, so 16 clients slept 59 of 129 s.

## [0.1.91] - 2026-11-28

### Changed

- **A server with embedding or rerank models configured keeps the fast vector paths:** a query that asks for no model work (no `embed` expression anywhere in its ranking or subqueries, and no model `rerank_by`) now takes the same ID-only and resident warm-graph paths as on a server without models. Before, any configured model sent every vector query down the general path. On 100K NQ at 16 clients, plain `top_k 10` ID queries rise from 8,491 to 9,766 q/s (1.15 times). Answers are identical.

## [0.1.90] - 2026-11-28

### Changed

- **WAL replay is 6.6 times faster, and a strong read of a cold WAL tail is twice as fast:** each WAL entry is now decoded and sized once, on a small bounded pool of blocking threads, and its documents move into the namespace state instead of being cloned. Before, the polling task decoded every entry serially and re-serialized it three times just to count its bytes. Replaying a 500,000-row unindexed backlog falls from 26.6 to 4.1 s at the same peak memory, and a cold strong read whose reply waits on a 32-entry tail falls from 64 to 31 ms p50. The byte budgets count the same bytes as before, and replies and state are identical.
- **WAL payloads upload as one PUT up to 20 MiB (was 8 MiB):** on a c7gd.2xlarge in the bucket's region a 10 MiB payload takes 114 ms as one PUT and 208 ms as multipart, and the two cross at about 20 MiB. A full NQ load's uploads fall from about 230 to 155 ms; end-to-end load throughput is unchanged, because uploads overlap and the serial commit worker sets the pace.

## [0.1.89] - 2026-11-28

### Changed

- **Grouped BM25 (`limit.per`) stops once the page is full:** a segment stops when it holds `limit.total + offset` capped winners above every score it has not seen yet, and its first shortlist is sized by the page. On 1M MS MARCO, a two-column grouped query falls from 15.3 to 8.4 ms p50 at 1 client, a three-column one from 26.3 to 10.7 ms, and 16-client throughput rises 1.6 to 2.8 times. Answers are identical.
- **A `multi_query` that sweeps boost weights over one text clause scores each text window once:** subqueries that differ only in the weight on the same attribute share window bounds and text scores, held as small per-window blocks that are released when every subquery has finished a segment (memory grows with the windows opened, not with the namespace). Two weights run 1.05 to 1.16 times and four weights 1.31 to 1.46 times the bundles per second at 16 clients. Answers are identical.
- **Attribute-boosted BM25 skips windows with no text match that could only tie the `k`th total with higher IDs:** 2.3 to 2.8 times faster p50 on tie-heavy queries with no text match. Answers are identical.

## [0.1.88] - 2026-11-28

### Changed

- **A server with a large unindexed WAL backlog indexes it in bounded prefixes instead of decoding all of it first:** The indexer's catch-up replayed every unindexed WAL entry into memory before it built the first segment, so a restart on 2.68 million NQ rows (1,024-dimensional) with the whole load unindexed peaked at 20.8 GB. It now replays whole entries up to `max_unindexed_bytes` (the writers' own backpressure limit), builds and publishes that prefix through the ordinary fenced publication, releases it, and repeats, so a kill between prefixes leaves the earlier ones installed and the rest in the WAL. The same restart peaks at 4.3 GB on a 32 GB machine and 2.2 GB under an 8 GB limit, and is ready to recluster in 156 s instead of 196 s. Every row was present after a `kill -9` between prefixes. A strong read that arrives while the backlog drains still decodes what is left. No setting and no format change. See Round RM1 in `docs/benchmarks.md`.

## [0.1.87] - 2026-11-28

### Changed

- **Attribute-boosted BM25 stays fast when some rows have no value for the attribute:** `Sum(BM25, weight * attribute)` used to fall back to the ordinal scorer for a whole segment if one row lacked the attribute (130 to 330 ms on 1M rows). A missing value reads as 0, as it always did, so the segment now keeps the numbers with a presence bitmap and counts 0 in the maximum of every window that holds a missing row. One missing value per segment, half missing, and nine in ten missing run at 18 to 32 ms warm p50 (5.7 to 10.9 times faster), with identical answers and scores on 5,400 measured queries. A sparse column costs 1.02 MB per million rows at 10 percent coverage (8.06 at 100 percent). No setting and no format change.
- **Segments of an attribute-boosted BM25 query share the `k`th best total:** each segment's window walk now stops at the larger of its own `k`th total and the `k`th among every segment's scored rows, so 39.5 percent of the candidate windows are opened instead of 59.2, server CPU per query falls 12 to 44 percent, and 16-client throughput rises 1.2 to 1.6 times. Answers and scores are identical on 6,400 measured queries.

- **Text segments are 20 percent smaller, and a cold BM25 query reads 24 percent fewer dictionary bytes (text segment format 8):** New text segments drop the checksums the dictionary bundle's CRC already covers (a size word and CRC per term record, a CRC per short-term posting block), the FST padding, and the fields a reader can derive (each short term's posting offset, a position offset as a varint from the bundle's base). Every byte a query reads is still checksummed: short-term postings are served only from a bundle that passed its CRC, and long-term and position blocks keep their own. On the same 1M MS MARCO passages the text segments are 20.3 to 20.5 percent smaller, with identical ordered IDs and score bits on 400 queries (phrase filters included), and warm and cold times within 2 percent of v0.1.86. Format-7 segments stay readable. **Downgrade:** v0.1.86 and older refuse a format-8 segment with `unknown text segment format` (they never misread it), and there is no path back: going to an older release means rebuilding the text indexes.

- **A restarted server adopts a recluster build that finished but was not installed, instead of rebuilding it:** A server killed after the last slab upload and before the install used to rebuild the tier from scratch and leave the uploaded slabs for GC. The job now writes a record of the finished tier (`ns/<ns>/indexer/built-<id>.json`) with a fingerprint of its source and a checksum of each object's edges. On restart, before the first index pass, the server adopts the tier if no row was written or deleted, no branch was taken, and every object is intact, and installs it through the ordinary fenced publication; otherwise it rebuilds as before. On 600,000 NQ rows an unchanged restart installs in 2.4 s instead of 38.7 s with no slab uploaded. A tier waiting to install stays safe from GC until its install is decided, and a manual `recluster` with explicit settings adopts only a build made with exactly those. No setting and no format change to the manifest. See Round RA1 in `docs/benchmarks.md`.

## [0.1.86] - 2026-11-28

### Changed

- **Attribute-boosted BM25 is 7 to 19 times faster warm and 3 to 4 times faster cold when the attribute has no filter dictionary:** `Sum(BM25, weight * attribute)` (a non-negative weight, `Max`, `Saturate`) over a numeric attribute with `filterable: false` used to project the attribute for every row (175 to 200 ms on 1M rows). It now reads the column once per segment into the read cache (8 MB per million rows) and opens only the 128-row text windows whose bound (text bound plus the boost at the window's maximum) can still reach the `k`th total. Answers and scores are identical on all 4,800 measured queries; plain BM25 is unchanged. No setting and no format change.

## [0.1.85] - 2026-11-28

### Changed

- **Recluster is 1.27 times faster:** After refining its leaf centers, recluster assigned every row to a leaf a second time from scratch. Rows that move land only in nearby leaves, so the second pass now scores each leaf's rows against its 80 nearest leaves. On BEIR NQ (2.7M rows, 1,024-dimensional) on an 8-core instance, installing a tier takes 128 s instead of 163 s, recall@10 is within 0.0003, and query latency is unchanged. About 12 percent of rows land in a different leaf than before, which changes no format. See Round RR9 in `docs/benchmarks.md`.
- **Warm vector queries with ID-range filters or string IDs are 2.5 to 6.6 times faster:** A filter on ID ranges built a key and took a cache lock per segment; it now serializes the filter once and makes one cached lookup per query, so a scattered 1 percent ID-range filter on BEIR NQ rises from 845 to 5,363 queries per second on the M4 (a 50 percent one 5.1 times). Ordinary string IDs (not integers or UUIDs) sent warm queries through a slower projection path; the warm graph now keeps them in a packed table and resolves only the winners: on a million rows, 2.5 times faster at `top_k` 10 and 6.6 times at `top_k` 100. Identical results. See Round G28 in `docs/benchmarks.md`.

## [0.1.84] - 2026-11-28

### Changed

- **Broadly filtered vector queries are 2.4 to 2.7 times faster on a warm graph:** A filter that keeps more than one row in eight used to send the query to IVF. The warm graph now walks once with a beam widened for the filter, applies the filter to the exact-scored candidates, and falls back to IVF only if fewer than `top_k` survive. On BEIR NQ (2.7M rows) on the M4, a 50 percent filter rises from 1,135 to 3,095 queries per second and a 20 percent filter from 508 to 1,226, at recall above IVF's. Narrower filters keep the graph's filtered scan. See Round G27 in `docs/benchmarks.md`.

## [0.1.83] - 2026-11-28

### Changed

- **Cold BM25 is 1.26 times faster on object storage:** A cold search's first posting read now covers every window whose score bound is at least 0.3 of the segment's best (at least 24 windows, capped at about 4 MiB) instead of a fixed 24, so most queries no longer wait for a second, refining read; that read stays as the exact fallback. On a million MS MARCO passages on S3, cold p50 falls from 144 to 114 ms and p90 from 174 to 136 ms, with 40 percent fewer GETs, 3 percent more bytes, and identical results. Warm searches are unchanged. See Round C42 in `docs/benchmarks.md`.
- **BM25 with `limit.per` is 4 to 6 times cheaper again:** `limit.per` over several scalar columns now groups by a tuple of each segment's integer codes instead of building a JSON key per candidate (about 5 times faster on two columns), and `limit.per` over a single BM25 clause runs a top-K search that widens until every group holds its rows above the cut, instead of scoring every match (4 to 6 times less CPU). Identical results, ties and offsets included. See Round BW30 in `docs/benchmarks.md`.

## [0.1.82] - 2026-11-28

### Changed

- **Cold filtered vector queries are up to 1.18 times faster:** Leaf scans read each probed leaf's exact byte ranges, merging only gaps under 64 KiB, instead of whole 256 KiB cache blocks, and cache those ranges in memory and on disk, so a warm repeat still reads nothing. On 10M rows on S3, a 7.9 percent filter reads 802 MB instead of 1,106 MB, and its cold p50 falls from 695 to 590 ms, with identical results. See Round C40 in `docs/benchmarks.md`.

### Fixed

- **Four load-sensitive test failures:** Unit-test engines each charged a quarter of memory to the shared admission budget, so under load no test graph could be admitted; read-only test engines ran a background indexer that raced the forced index pass; a speculative-read test could cancel the read before it started; and a bulk-load test depended on a wall-clock write rate. See `docs/testing.md` (Round T2).

## [0.1.81] - 2026-11-28

### Fixed

- **The warm graph no longer serves below IVF's recall:** The paired recall check that picks the graph's serving effort accepted a trial when the mean of 128 sampled queries showed no deficit, but at that size the interval is about plus or minus 0.022, so it accepted the lowest effort by chance. On BEIR NQ (2.7M rows) the graph served recall@10 of 0.943 to 0.949 against IVF's 0.961. A trial is now accepted only on a positive lower bound or a full 512-query window with no deficit: the graph settles at a higher effort and serves 0.965, at about 18,400 queries per second at `top_k` 10 on the M4 (the earlier, faster figures were below IVF's recall). Promotion takes about 19 minutes instead of 2.

### Changed

- **Deep pages stay on the warm graph:** The graph now serves `top_k` plus `offset` up to 256 instead of 100: `top_k` 128 is 7.9 times faster than IVF and 256 is 6.7 times, and the offset forms 4.4 to 5.2 times, all at higher recall. See Round G26 in `docs/benchmarks.md`.

## [0.1.80] - 2026-11-27

### Changed

- **BM25 with `limit.per` is 4 to 5 times faster, and BM25 with an all-tokens filter 2 to 2.5 times:** A BM25 query that keeps the best rows per group built a JSON key from each candidate's group value; it now uses each segment's integer codes for low-cardinality group columns, built once from the existing filter dictionary and counted in the cache's memory budget. A `ContainsAllTokens` or `ContainsTokenSequence` filter built a bitmap over every row before intersecting its tokens; it now starts from the first token's postings. On a million MS MARCO passages, `limit.per` is 4.3 to 5 times faster warm and cold, `ContainsAllTokens` plus BM25 2 to 2.5 times, and `ContainsTokenSequence` plus BM25 1.6 times, with identical results. See Round BW29 in `docs/benchmarks.md`.

## [0.1.79] - 2026-11-27

### Changed

- **Cold filtered vector queries are up to 1.2 times faster:** A cold filtered query on object storage read the slab directory before it started reading the slabs' row maps, translated its filtered rows into each tier's row numbers on one thread, and counted matching rows per cluster one slab at a time. The row maps are now read beside the directory, and the translation and the counts run in parallel. On 10M rows on S3, a `text_length` filter is 1.2 times faster and a filter matching 7.9 percent of rows 1.07 times faster at p50, with identical results and the same bytes read; unfiltered queries are unchanged. See Round C38 in `docs/benchmarks.md`.

## [0.1.78] - 2026-11-27

### Changed

- **Warm vector queries are 1.22 times faster at `top_k` 10 and 1.15 times at `top_k` 100:** Every query checks the namespace's WAL tail with a `head` request, and on a local or staged store `object_store` ran it on tokio's blocking pool. At 16 connections, the server's reactor threads spent about 18 percent of their time spinning on that pool's lock. A local store now answers `head` with one file `stat` on the calling thread, and the server resolves its metric handles once instead of on every call. On an M4 Mac mini with NQ and 16 connections, `top_k` 10 went from 14,769 to 18,002 q/s and `top_k` 100 from 9,032 to 10,348 q/s, with identical rows and the same `/metrics` names and series. See Round G23 in `docs/benchmarks.md`.
- **Cold filtered queries make fewer GETs:** A segment that has never had a delete has every row live, but a filtered query still fetched its live set from object storage and waited for it before reading its filter. Those segments now need no GET, and the live read of other segments overlaps the filter's own reads, for every filter. On 10M rows on S3, filtered queries make 6 to 7 percent fewer GETs and a filter matching nothing makes 70 fewer (1.12 times faster); latency is otherwise unchanged and results are identical. See Round C36 in `docs/benchmarks.md`.
- **The last BM25 rank shapes that scored every row now take list paths, or an ordinal scorer:** A scalar boost that dominates the text (`Sum(BM25, 200 * Saturate(Attribute(pop)))`), a bare `Attribute` in a `Sum`, and `Dist(BM25, t)` took 2.0 to 2.7 s on a million passages. A boost on a `filterable` numeric attribute now lists its best rows from the attribute's sorted values as a second source of candidates, and `Dist` takes the best scores and the lowest-ID rows that match nothing, under the same strict bound, so they take 3.5 to 16 ms at one client (154 to 678 times faster, 98 to 441 times at 16 clients). Plain BM25 with `limit.per` and the other all-rows ranks score rows by ordinal and hydrate only the winners: 16 times faster at one client, and peak memory at 16 clients is 1.8 GB instead of 13.8 GB. Results are identical to the full scorer (IDs and scores).

## [0.1.77] - 2026-11-27

### Changed

- **Token-set filters on the default tokenizer are 16 to 55 times faster:** `ContainsAllTokens` and `ContainsAnyToken` (and their prefix forms) with `word_v3` or `word_v4` read and scanned every segment's whole term dictionary on each query, because a stored term with internal punctuation can contain the query token as a subword. On a million MS MARCO passages, a one-token filter took 229 ms at p50 even when nothing matched. Each segment now keeps a small resident index from subwords to the punctuated terms that contain them (29 MB per million rows, counted in the cache's memory budget), so the filter looks its tokens up directly: one token went from 229 to 14 ms, three tokens from 604 to 9 ms, and `ContainsAnyToken` with three tokens from 629 to 14 ms, 12.7 to 55 times faster at 16 clients, and 10 to 50 times faster cold. Results are identical, and there is no format change. See Round BW27 in `docs/benchmarks.md`.

## [0.1.76] - 2026-11-27

### Changed

- **Filtered deletes are 6 to 9 times faster with 7 times less memory, and filtered patches up to 1.9 times faster:** Since v0.1.72, `delete_by_filter` and `patch_by_filter` find their matching rows with the query engine's filter, then load those rows to test the filter again. A write group that is only a `delete_by_filter` now loads no rows at all: the validated ID set is the delete batch, found again on every commit retry. A `patch_by_filter` keeps each match's segment and row from the filter pass and loads the rows directly, in parallel chunks for large patches. On a million rows with 128-dimension vectors, deleting 10 percent went from 948 to 107 ms with peak memory 704 to 95 MB, deleting 1 percent is 6.6 times faster, and patching 10 percent went from 1,354 to 700 ms. Results are identical. See Round DF2 in `docs/benchmarks.md`.

## [0.1.75] - 2026-11-27

### Changed

- **Most remaining BM25 rank expressions take the list paths, 113 to 595 times faster at 16 clients:** `Decay` of BM25, constants (`Sum(BM25, 0.1)`, `Max(BM25, 5)`), nested `Sum`, `Max`, `Product`, and `Saturate` (`Saturate(Sum(...))`, `Sum(Max(...), ...)`), a recency or popularity boost (`Sum(BM25, w * Decay(Dist(ts, now)))`, `Sum(BM25, w * Saturate(Attribute(pop)))`), and a third predicate scored and hydrated every allowed row (1.7 to 2.7 s on a million passages). One expression evaluator now bounds the whole tree (every node is non-decreasing in its children), row-wise terms get a static upper bound and are evaluated exactly for the listed rows, and `Decay` of text takes the first `k` rows that match no text. The last round scores only the rows that match some clause, so a `Sum` that no bound can prove (a tie-heavy corpus, or a `Saturate` that compresses the scores) no longer reaches the full scorer: two-clause `Sum` went from 37 to 72 q/s at one client. `Sum` of two `Saturate` clauses is 9x (against BW25's 16-client rate) to 14x faster. IDs and score bits match v0.1.74. A boost that dominates the text, `Dist` of BM25, a bare `Attribute`, and `limit.per` keep the old path. See Round BW26 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.74] - 2026-11-27

### Changed

- **Warm vector queries on UUID IDs take the fast path, 3.7 times faster at `top_k` 100:** Since v0.1.68, plain ID-only vector queries served by the warm graph go from graph hits straight to response bytes, but only when IDs are integers. The resident ID table now also holds canonical lowercase UUIDs as 16 bytes each, through the tail merge too, and formats only the winners. On the M4 with NQ loaded under UUID IDs, `top_k` 100 went from 2,316 to 8,530 q/s and `top_k` 10 is 1.59 times faster, with byte-identical responses. The table costs 16 bytes per row, counted in the graph's memory budget. Engines with disk staging configured also take the fast path now. See Round G21 in `docs/benchmarks.md`.
- **Cold vector queries on object storage are 1.24 times faster at p50:** A cold query on a namespace of 100,000 rows or more waited for the manifest and the WAL-tail check before reading any leaf, because the scan's prefetch returned early for remote stores. It now starts single-flight reads of the leaves the query would read first while the tail is checked, and the query's own scan attaches to them, so nothing is fetched twice. On the 10M fixture on S3, unfiltered `top_k` 10 went from 258.7 to 209.4 ms at p50 (95 percent interval 1.13 to 1.33 times) with 7 percent fewer GETs, and `top_k` 100 is 1.13 times faster. Filtered and ID-range queries are unchanged, and all 400 paired answers are identical. See Round C33 in `docs/benchmarks.md`.
- **BM25 plus a weighted predicate, and `Saturate` of BM25, take the list paths:** `["Sum", [BM25, ["Product", 5, ["field","Lt",x]]]]` scored and hydrated every allowed row (1.6 to 2.3 s on a million passages). Rows are now split by whether they match the predicate, each side is searched with the same statistics under its constant bonus, and the strict bound decides the answer, including boosted rows that match no text (lowest IDs first). 57 to 215 times faster at 16 clients. `Saturate` of a BM25 clause (alone, in `Max`, or in `Sum`) keeps each clause's order, so its top lists are trusted where the transformed scores are strictly separated, widening on rounding ties: 160 to 460 times faster for `Saturate` alone and in `Max` (12 to 15 times with 4 percent forced-tie queries, which still use the full scorer), but only about 6 times for `Sum` of `Saturate` clauses, where the compressed scores loosen the bound and about 40 percent of queries fall back. IDs and score bits match v0.1.71. See Round BW25 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.73] - 2026-11-27

### Changed

- **Cold `id In` filters are 9 to 140 times faster:** A cold vector query filtered by a list of IDs decoded every segment's whole ID dictionary, which was 84 percent of the 639 MB it read for four IDs. A list of IDs now goes through the sorted-ID seek that range filters use since v0.1.67, with the IDs sharing the probe and region reads, and the planner keeps the dictionary only where it would read fewer bytes. On the 10M fixture at p50: 4 IDs went from 3.66 to 0.42 s, 32 IDs from 11.3 to 0.59 s, and 256 random IDs from 68.1 to 1.01 s (0.47 s when they are clustered), reading 110 to 180 MB instead of about 640 MB. Results are identical, and range and single-ID filters are unchanged. See Round C32 in `docs/benchmarks.md`.

## [0.1.72] - 2026-11-27

### Changed

- **Filtered deletes and patches load only the rows they change, 20 times faster and 15 times less memory at 0.1 percent selectivity:** `delete_by_filter` and `patch_by_filter` loaded every document of the namespace, vectors included, to test the predicate. They now find the matching IDs with the query engine's filter evaluation (indexes, live-row masks, and the WAL tail) and load only those rows. On a 1M-row namespace with 128-dimension vectors, a 0.1 percent delete went from 4.5 s and 2.5 GB peak RSS to 0.18 s and 166 MB, a patch from 4.7 s to 0.23 s. Responses, counts, limits, and retry behavior are unchanged. See Round DF1 in [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.71] - 2026-11-27

### Changed

- **Warm vector queries keep the fast path while the namespace is being written to, 2.0 to 2.4 times faster under steady writes:** Since v0.1.68, plain ID-only vector queries go from graph hits straight to response bytes, but any unindexed WAL tail sent them back to the general path. They now merge the tail and shadowed rows themselves. The tail scan, shared with the general path, screens each row with an eight-bit dot product and a certified error bound, and computes the exact distance only for rows that could reach the top k. On the M4 with full NQ, 16 clients, and 50 writes per second (a 3,000- to 12,000-row tail), `top_k` 10 and 100 were 2.0 to 2.4 times v0.1.68's throughput. Frozen-tail answers are identical, and none of 1,320 read-your-writes probes missed a write. The general query path also validates a request without a second evaluation, builds cache and WAL keys without allocating, and takes the cache lock once per query: about 5 percent more throughput for queries that return attributes. See Round G19 in `docs/benchmarks.md`.
- **`Max` and `Sum` of weighted BM25 clauses take the fast paths, over 100 times faster:** a clause wrapped in a positive constant, `["Product", 2.0, ["text","BM25",q]]` (either operand order, nested constants too), made the whole query score and hydrate every matching row, 2 to 3 seconds on a million-passage corpus. Weights keep each clause's order and ties, so the per-clause lists and the strict `Sum` bound work on raw scores and the weights apply where scores combine, multiplied innermost first in `f64` exactly as the full scorer does. Weighted `Sum` went from 0.4 to 124 to 150 q/s at one client (two clauses), weighted `Max` from 0.5 to about 440 (over 100 times faster in every case), and every reply (IDs and score bits) matches v0.1.70's. A weight of 0, outside `1e-9` to `1e9`, or nested more than four deep keeps the old path. See [docs/benchmarks.md](docs/benchmarks.md), Round BW24.
- **`Max` of BM25 clauses is about 4 times faster at 16 clients:** the segments of a query now share a score floor per clause and the `k` best combined scores found so far, so a segment skips rows that cannot enter the answer, and a segment whose rows are verified to be in ID order no longer widens its lists for cutoff ties. Two-clause `Max` went from 348 to about 1,400 q/s at 16 clients.

## [0.1.70] - 2026-11-27

### Changed

- **`Sum` of BM25 clauses is decided from short per-clause lists, about 110 times faster at 16 clients:** `["Sum", [["text","BM25",a],["text","BM25",b]]]` scored and hydrated every matching row of every clause, about 1.9 seconds per two-clause query on a million-passage corpus. Each segment now returns each clause's best `max(64, k + offset)` rows, the union is scored exactly under every clause, and the answer is accepted when the `k + offset`th total is strictly above the sum of the clauses' cutoffs (no row outside the lists can reach the top, not even on a tie). Otherwise the lists grow 4x up to 4,096 rows and then the full scorer runs. Only the winning rows are hydrated. Two-clause queries went from 0.52 to 80 q/s at one client and from 1.3 to 147 q/s at 16 clients, three-clause from 0.37 to 34 and from 0.81 to about 50, and every reply (IDs and score bits) matches v0.1.69's. See [docs/benchmarks.md](docs/benchmarks.md), Round BW23.

## [0.1.69] - 2026-11-27

### Changed

- **`Max` of BM25 clauses no longer scores and hydrates every matching row:** `["Max", [["text","BM25",a],["text","BM25",b]]]` made each segment return every allowed row of every clause and read each row's document, about 3.5 CPU seconds per two-clause query on a million-passage corpus. Each clause now returns its own top `k + offset` rows (plus any rows tied with the cutoff) and the merge takes the per-row maximum, which is exact: a row outside every clause's list cannot reach the combined top. Two-clause queries went from 2.0 seconds to 2 ms at one client and from 1.4 to 680 q/s at 16 clients, three-clause from 2.7 seconds to 3 ms, and every reply (IDs and score bits) matches v0.1.66's. `Sum` and nested expressions are unchanged. See [docs/benchmarks.md](docs/benchmarks.md), Round BW22.

## [0.1.68] - 2026-11-27

### Changed

- **Plain ID-only vector queries skip the document path, 41 percent more `top_k` 10 queries at 16 clients and 62 percent more at `top_k` 100, with byte-identical responses and the lead over Qdrant at 2.0x:** A profile of v0.1.66 on the M4 showed an ID-only query that the warm graph serves still built `Document` and `BTreeMap` rows, ran the general result evaluator twice, cloned the request (with its 1,024 floats) twice, and serialized through `serde_json::Value`. A new typed path (`Engine::query_ids`) takes the graph's `(row, distance)` hits to `(ID, distance)` pairs and writes the response body straight into one buffer. It applies only when every condition of the general path is plainly met (a single approximate vector rank, `top_k` 1 to 100, no filters or attributes, an empty unindexed tail, one tier, a ready graph with its ID table); anything else takes the general path as before. On one promoted server with the path switched on and off, `top_k` 10 went from 12,271 to 17,266 q/s (p99 2.68 to 1.85 ms) and `top_k` 100 from 4,994 to 8,088 q/s (p99 6.61 to 4.05 ms); server CPU per query fell from 602 to 393 us and from 1,766 to 985 us. The rows of all 3,452 queries are identical, and a test compares whole response bodies for every `top_k` from 1 to 100. At matched recall that is 2.01x Qdrant 1.20.0's q/s at `top_k` 10 and 2.26x at `top_k` 100. See [docs/benchmarks.md](docs/benchmarks.md), Round G18.

## [0.1.67] - 2026-11-27

### Changed

- **Cold ID-range filters are 1.27 times faster:** A cold query filtered on a range of IDs used to binary-search each segment's sorted ID column one small read at a time, and those dependent reads were two thirds of its critical path. It now reads the first ID of a few evenly spaced blocks and the column's last block in one wave, then the bracketing region in one coalesced range, and it starts while the segment's live rows load. On the 10M fixture at p50, `id < 1000` went from 405 to 320 ms over 80 exact pairs (95% interval 1.21 to 1.33 times), and read 110 MB per query instead of 145 MB, with 6 percent more GETs. Results are identical, and the other filter shapes are unchanged within noise. No format change. See Round C31 in `docs/benchmarks.md`.

## [0.1.66] - 2026-11-27

### Changed

- **Warm vector queries do less work outside the graph, 28 percent more `top_k` 10 queries at 16 clients, with the lead over Qdrant at 1.39x:** A profile of v0.1.64 on the M4 put about half of a query's CPU outside the graph walk and rerank, and two items were 15 points of it. Every strong query issued its own check that the next WAL entry does not exist, which on a local store is a task on tokio's blocking pool and, with sixteen busy HTTP reactors, a spin on that pool's one mutex. Concurrent queries now share one probe per namespace: a query that arrives while a probe is running joins the next one, which starts only after it arrived, so every answer still comes from a probe that began after its query did. A joiner waits at most 2 ms, and a store whose probes keep taking longer (an object store over a network) is recognized and probed per query as before. Every query also re-resolved the lineage placement of each recluster tier through the read cache's one lock; the placement and the tier's live-row mask are now kept with the checkpoint's segment list. With both on, one server and the same graph: `top_k` 10 went from 9,442 to 12,090 q/s (p99 3.80 to 2.66 ms) and `top_k` 100 from 4,692 to 5,315 q/s (p99 8.02 to 6.08 ms), the server's CPU per query fell from 896 to 537 us at `top_k` 10, and the rows of all 3,452 queries, IDs and distances, are identical. At matched recall that is 1.39x Qdrant 1.20.0's q/s at `top_k` 10 and 1.53x at `top_k` 100. The recall sampler's coin flip also stopped making a system call per query. A faster parse of the query vector, measured and found to give nothing at the server, is not included. See [docs/benchmarks.md](docs/benchmarks.md), Round G17.
- **Compaction of indexed vectors is about 10 times faster and reads 98 percent fewer bytes:** When a vector index tier already owns every row being compacted, compaction used to read every vector back through the tier and build a segment ANN index, then throw it away. It now keeps the tier through lineage and skips both steps. On a 10M-row fixture, eight compactions took 98 s instead of 956 s, read 1.1 GB instead of 59 GB (1,253 GETs instead of 363,291), and peaked at 0.94 GB of memory instead of 1.69 GB. Query results are identical, including while row maps are still being backfilled. Segment sizes are unchanged: fewer, larger segments made cold ID filters 1.31 times slower in the same round. See Round CS1 in `docs/benchmarks.md`.

## [0.1.65] - 2026-11-27

### Changed

- **Filtered vector queries up to 12.5 percent of the rows use the warm graph, and one client is up to 2.3 times faster than IVF there:** The scan of a filtered query's allowed rows now splits into chunks over the query worker pool while few queries are in flight, which is the rule the IVF probes already use. Under load it runs on one core. The merged shortlist is identical to the single-core one. On an on-demand Graviton3 host with full BEIR NQ, v0.1.62 sent hash 10 percent to IVF (one client: 145 q/s, 6.8 ms p50), and it now runs on the graph at 291 q/s (3.4 ms). Hash 5 percent went from 158 to 339 q/s for one client. At 16 clients, throughput matches v0.1.62 at every filter, and is 3.4 times IVF at 10 percent. Recall@10 stays 1.000. The cutoff moves from 1 row in 16 to 1 in 8. See Round G15b in `docs/benchmarks.md`.

## [0.1.64] - 2026-11-27

### Changed

- **Warm graph navigation screens neighbors with the one-bit codes, 9 percent more queries at `top_k` 10, with the lead over Qdrant at 1.29x:** Once the beam is full, an unseen neighbor is now scored with its 1,024-byte SQ8 code only if the Hamming distance between its resident 128-byte one-bit code and the query's signs is at most the mean Hamming distance of the beam's eight worst members plus `sqrt(bits) / 2` (16 bits for 1,024-d). Neighbors the rule rejects are never scored. About 35 percent of the SQ8 reads remain, and recall moved by 0.0001 at `top_k` 10 and -0.0013 at `top_k` 100 with the beam unchanged. On full BEIR NQ (2.68M x 1024-d) on the M4 at 16 clients, paired on one server, `top_k` 10 went from 9,430 to 10,248 q/s and `top_k` 100 from 4,630 to 4,870 q/s; against Qdrant 1.20.0 at matched recall that is 1.29 and 1.36 times its q/s. The walk is now about a third of the CPU a query uses, so the gain at the server is smaller than the 1.56 times the walk and the rerank gain in isolation. See Round G16 in `docs/benchmarks.md`.

## [0.1.63] - 2026-11-27

### Changed

- **Cold filtered vector queries under concurrency are up to 1.6x faster:** Resident row sets for slab memberships and filter intersections were built one row at a time, which was up to a quarter of a cold query's CPU. They are now built in bulk from already sorted rows. Row maps decode straight into the resident columns, with no intermediate tuple vector, no re-sort, and no second validation pass (CRC, length, ordering, and cluster bounds are still checked). On a 10M-row S3 fixture with a network-optimized 16-vCPU Graviton host, 16 clients served 1.64x the queries per second on a text-length filter and 1.26x on a title filter. Single cold queries are no slower in any case: 0.95 to 0.99x of their p50 latency across ID, title, length, absent-title, and unfiltered cases (80 paired queries each). Results are identical. See Round C30 in `docs/benchmarks.md`.

## [0.1.62] - 2026-11-27

### Changed

- **Filtered vector queries up to 6.25 percent of the rows use the warm graph, up to 8 times faster than IVF at 16 clients, with the same recall:** The graph now keeps the one-bit codes it builds with (128 bytes per row, 10 percent more memory). A filtered query screens the allowed rows by Hamming distance to the query's signs, rescores the nearest `5,000 + 100k` with SQ8, and reranks exactly. That reads an eighth of the bytes per allowed row that v0.1.58's SQ8 scan read, so the cutoff moves from 1 row in 64 to 1 in 16. On an on-demand Graviton3 host with full BEIR NQ (2.68M x 1024-d), 16 clients, and recall@10 1.000: hash 2 percent went from 323 to 2,577 q/s, and hash 5 percent from 244 to 1,872 (p99 96 to 13 ms). Below 2 percent it is 1.2 to 1.7 times faster than v0.1.58's scan. One client is faster too, at every share the scan answers. At 10 percent the screen would still be 3.5 times faster at 16 clients, but 1.4 times slower for one client, because IVF spreads one query over every core. So IVF still answers there, until the scan is split across cores. See Round G15 in `docs/benchmarks.md`.

## [0.1.61] - 2026-11-27

### Changed

- **Vector queries over a long unindexed tail are up to 2x faster:** Every query used to score the whole unindexed WAL tail with the reference distance kernel. That kernel re-validated both vectors, recomputed their norms, and took a lock, a hash lookup, and three reference-count updates per row. Each tail vector now gets its validity, zero flag, and norm prepared once, in the kernel's own accumulation order, so a query does one dot product per row. Each snapshot also gets one shared block of prepared rows. Results are bit-identical. On BEIR NQ (2.68M x 1024-d) on a 16-vCPU Graviton host, with 50 upserts per second and the indexer off (so the tail grows to about 9,000 rows), 16 clients went from 2,730 to 4,760 q/s at `top_k` 10 and from 992 to 2,046 q/s at `top_k` 100. With the indexer at its default interval the tail stays small, and throughput moved within noise (1.02 to 1.06x). Write latency is unchanged. See Round TL1 in `docs/benchmarks.md`.

## [0.1.60] - 2026-11-27

### Changed

- **`top_k` 100 stays on the warm graph under writes, 2.1x faster:** While unindexed writes shadowed indexed rows, the graph was asked for `k + max(2k, 20)` rows, and the shadowed ones were dropped afterwards. The graph returns at most 100 rows, so `top_k` above 33 fell back to IVF whenever a write was pending. The shadowed rows are now removed from the rows the graph may return. This is computed once per snapshot and shared by concurrent queries, and each newer snapshot resolves only the IDs added since the previous one. The graph still walks through those rows, so navigation is unchanged, and it is asked for exactly `k`. The filtered graph scan from v0.1.58 takes the same mask. On BEIR NQ (2.68M x 1024-d) on a 16-vCPU Graviton host, with 50 upserts per second, 16 clients at `top_k` 100 went from 494 q/s (IVF) to 1,038 q/s on the graph. p50/p99 went from 28.0/67.1 ms to 13.0/32.1 ms, and recall@100 from 0.9507 to 0.9545. `top_k` 10 and write latency are unchanged. See Round G13 in `docs/benchmarks.md`.

## [0.1.59] - 2026-11-26

### Fixed

- **The warm graph now builds and serves on an 8 GiB host:** Admission overstated a build's memory and refused it. The reservation charged both build-time adjacency forms for the whole build and then added a quarter. The memory gate counted reclaimable page cache as used, and it also demanded a fifth of the limit free on top of the reservation. The reservation is now the measured construction peak plus a stated sixteenth, the gate ignores reclaimable page cache, and the resident row-to-ID table is charged to the graph. On an Apple M4 with BEIR NQ (2.68M x 1024-d) in an 8 GiB cgroup, the graph built in 399 s under live load, peaking at 4.21 GiB of anonymous memory, with no OOM or swap. 16 clients then served 7,899 q/s at recall@10 0.961, against 2,702 q/s for IVF before, and against 6,023 q/s for Qdrant 1.20 in the same setup in Round MEM2. A 6 GiB cgroup still refuses the build. See Round GM1 in `docs/benchmarks.md`.

## [0.1.58] - 2026-11-26

### Changed

- **Selective filtered vector queries are 3.7 to 5.9 times faster at 16 clients, with the same recall:** When a warm graph is ready, a filtered query whose filter leaves at most 1 row in 64 of the tier (1.56 percent) no longer runs IVF. It scores only the allowed rows' resident SQ8 codes, keeps the best `max(3k, 30)`, and reranks them exactly, with the same shadowed-row and deletion handling as the graph path. On an on-demand Graviton3 host with full BEIR NQ (2.68M x 1024-d), 16 clients, hash-distributed filters: 502 to 2,954 q/s at 0.5 percent, 388 to 1,807 at 1 percent, and 304 to 1,121 at 2 percent (p99 66.5 to 19.6 ms), recall@10 1.000 in both. Above 1.56 percent IVF answers: the scan reads every allowed row's 1 KiB code, so its cost grows with the filter while IVF's stays flat, and the two tie near 8 percent. A single client sees little change below 1 percent. See Round G14 in `docs/benchmarks.md`.

## [0.1.57] - 2026-11-26

### Changed

- **Cold filtered vector queries are 1.4 to 15 times faster:** Filters on `id` seek the sorted per-segment IDs instead of decoding every segment's full ID dictionary, filtered queries use the parallel, coalesced, nearest-first slab scan that unfiltered queries already used, a filter that matches nothing reads no slab row maps, and lineage and filter translation touch only the rows that match. On 10M x 1024-d vectors in pure S3, cold, single client, with identical ordered IDs and distances, p50 went from 6,177 to 397 ms for `id < 1000`, 1,669 to 843 ms for a broad numeric filter (`text_length >= 300`), 1,867 to 1,369 ms for a 0.4% equality filter, and 803 to 202 ms for a filter matching nothing. Throughput with 16 clients and unfiltered latency are unchanged within measurement noise. See Rounds C26, C27, and C28 in `docs/benchmarks.md`.

## [0.1.56] - 2026-11-26

### Changed

- **`top_k` 100 on the warm graph is 1.7 times faster, and `top_k` 10 15 percent faster, with identical results:** An ID-only query answered by the warm graph used to hydrate each result row's ID from the document files, 32 segments at a time; the first such query now builds a resident row-to-ID table in the background (8 bytes per row, unsigned IDs only), and later queries read the final rows' IDs from it. Graph queries up to 100 rows also stay on the HTTP reactor now (the gate was 10). On an Apple M4 with BEIR NQ (2.68M x 1024-d), 16 clients, IDs only, one promoted server: `top_k` 100 went from 2,733 to 4,627 q/s with p99 11.6 to 8.3 ms, and `top_k` 10 from 8,512 to 9,796 q/s with p99 4.3 to 3.5 ms, at the same recall to seven digits. Against Qdrant 1.20 at matched recall, blowfish now serves 29 percent more q/s at `top_k` 100 (p99 8.3 against 17.4 ms) and 14 percent more at `top_k` 10. See Round G12 in `docs/benchmarks.md`.

### Fixed

- **`include_attributes: false` no longer hydrates every attribute:** Asking for no attributes read all scalar columns of the result rows and then dropped them, while leaving the field out read none. Both now read none.

### Benchmarks

- **Against Qdrant on an Apple M4, now at both `top_k` 10 and 100:** On BEIR NQ (2.68M x 1024-d), 16 clients, IDs only, at matched recall, blowfish served `top_k` 100 at 4,511 q/s against about 3,491 for Qdrant 1.20 (p99 8.3 against 17.4 ms), and `top_k` 10 at 9,776 against about 8,566 (p99 3.8 against 5.8 ms). See Round G12 in `docs/benchmarks.md`.

## [0.1.55] - 2026-11-26

### Changed

- **The warm graph builds 3.6 times faster:** Graph construction steers its beam search with one-bit codes and shares one beam core with serving, and its build pool is a third of the cores (two to six). On an Apple M4 with BEIR NQ (2.68M x 1024-d), the build took 4.8 minutes instead of 17.2, used 2.8 times less CPU, and the graph began serving after 25 minutes instead of 46.5. Serving speed and recall are unchanged or slightly better (`top_k` 10: 8,439 q/s against 8,104; `top_k` 100: 2,765 against 2,685; recall within 0.003). See Round GB1 and Round G12 in `docs/benchmarks.md`.

### Fixed

- **Overwrites and deletes no longer read old vectors just to count them:** Since v0.1.45, removing rows from a segment whose vectors live in a reclustered tier projected each removed row's vector out of the slabs to compute its size for namespace statistics. The size is now computed from the slab row lists that are already resident, with no vector reads, and the statistics are unchanged.
- **Quiet namespaces publish missing slab row maps:** A test now proves that a writable namespace with no new writes still publishes row maps that a bucket written before v0.1.45 lacks, so cold filtered queries stop rebuilding them. Read-only servers never repair; open the namespace once with a writer. On a repaired 10M layout, cold filtered vector queries took about 1.8 to 2.0 s at p50 instead of 3.4 to 3.6 s (Rounds C26 and C27 in `docs/benchmarks.md`).

## [0.1.54] - 2026-11-26

### Fixed

- **The warm graph could stop serving when the request mix changed:** The promotion test compared the graph's CPU, measured on whatever `top_k` recent queries used, with an IVF baseline measured on other requests. After a run of `top_k` 10 traffic, a later run of `top_k` 100 made the graph look more expensive than IVF, and it stopped serving after a few minutes. The saving is now a ratio of graph to IVF cost measured on the same calibration blocks. The status field `graph_cpu_seconds` is replaced by `graph_cost_ratio`.

### Benchmarks

- **Against Qdrant on an Apple M4:** On BEIR NQ (2.68M x 1024-d), 16 clients, IDs only, with the graph promoted the ordinary way, blowfish served `top_k` 10 at 8,417 q/s (recall 0.958, p99 4.7 ms) against about 7,740 q/s for Qdrant 1.20 at the same recall (p99 6.6 ms). At `top_k` 100 Qdrant is ahead (about 3,625 against 2,200-2,750 q/s at recall 0.953). See Round G11 in `docs/benchmarks.md`.

## [0.1.53] - 2026-11-26

### Changed

- **Cold S3 queries fetch far fewer bytes:** The range cache filled misses in 1 MiB blocks, so a cold 10M-row vector query fetched about 205 MB to use 42 MB. The default block is now 256 KiB, and up to 32 blocks (still 8 MiB) coalesce into one GET, so dense reads stay large while scattered reads stop dragging in whole megabytes. A block that is the whole response, or that the cache does not keep, now shares the response buffer instead of being copied. On 10M x 1024-d pure-S3 cold queries on same-region S3 at 16 concurrent clients, throughput went from 17.3 to 25.6 q/s (1.48x), server CPU per query from 335 to 224 ms, and p50 / p90 from 887 / 1,267 to 592 / 823 ms. A single client is 1.21x faster at p50. Warm repeat queries still hit the cache (about 3 percent more CPU). The defaults `storage.cache.block_size` and `storage.cache.max_coalesce_blocks` change accordingly; disk-cache entries from older releases are keyed by block size, so they are not reused and age out under the disk budget.

## [0.1.52] - 2026-11-26

### Changed

- **Busy namespaces reach the warm graph in minutes, not days:** Every recall sample used to compare the graph and IVF answers against an exhaustive scan, paced at 50 times its own duration, so on BEIR NQ (2.68M x 1024-d) a sample came about every 10 minutes and calibration would have needed about 107 hours. A sample now compares both answers against the exact-distance top-k of the union of the graph's answer, IVF's answer, and IVF at twice the probes (all reranked exactly), which costs milliseconds. One sample in 16 is still checked against an exhaustive scan. Offline over all NQ queries, the union-driven controller settles at least as close to exhaustive calibration as exhaustive calibration does against itself on a different query stream, and on the high side (+0.0012 recall on average). On an Apple M4 under ordinary 16-client load, the graph was serving 32 minutes after load (calibration 4.5 minutes), at 8,106 q/s for `top_k` 10 and 2,799 q/s for `top_k` 100.

## [0.1.51] - 2026-11-26

### Changed

- **Cold S3 queries hedge their slowest reads:** A cold query's parallel read wave ends when its slowest GET does. Hedging used to fire only after a per-store p90 learned from at least 24 samples, and never for reads over 1 MiB, so it rarely helped cold scans (which coalesce into reads of up to 8 MiB). A read is now duplicated once 70 percent of the reads that started within 50 ms of it have finished and it has outlasted their latencies, at any size; the p90 timer remains for reads with too few siblings. The bookkeeping is a lock-free ring of 10 ms slots, so it stays cheap under concurrency. On 10M x 1024-d pure-S3 cold queries on same-region S3, p90 improved 1.32x for IDs-only and 1.34x with attributes (single client, 8 fresh process pairs), with 16-client throughput unchanged. Server CPU per query rises about 6 percent from the extra GETs. The default `storage.cache.hedge_budget` rises from 0.10 to 0.15 extra requests per request.

## [0.1.50] - 2026-11-26

### Changed

- **The warm graph serves `top_k` up to 100:** Requests above 30 rows used the IVF tier. The graph now serves `top_k + offset` up to 100, widening its beam and exact-rerank shortlist with the request (beam about 2.56x `k`, never below the calibrated beam; shortlist 1.5x `k`). Requests of 30 rows or fewer are unchanged. On BEIR NQ (2.68M x 1024-d) on an Apple M4 at 16 clients, `top_k` 100 went from 883 to 2,806 q/s (3.2x) with recall@100 0.9523 to 0.9530.

### Fixed

- **Busy namespaces could never promote the warm graph:** The promotion cost test timed the IVF path, kept warm by ordinary traffic, against the graph's first, cold touch after a truth scan, so the busier the namespace, the more it favored IVF (measured on NQ: graph 3.3 ms against IVF 1.7 ms at 520 q/s, while at steady state the graph is faster). Both paths now run their trial block once untimed and are costed at steady state.

## [0.1.49] - 2026-11-26

### Changed

- **Cold queries read a long WAL tail's payloads sooner:** When a cold reader finds a long tail, it now also lists the payload prefix and starts reading payload bodies while the commit slots are still being confirmed. A body is used only when its confirmed commit record names exactly that payload (sequence and write ID) and, when recorded, the same size; anything else is dropped. Every body, speculative or not, counts against the in-flight byte budget until the replay has consumed it, so memory stays bounded. Up to 16 payload reads run at once (was 8), within the same byte budget. On same-region S3, a cold read of 32 pending 150 KB payloads is 1.28x faster than v0.1.47; empty and short tails are unchanged.

## [0.1.48] - 2026-11-26

### Changed

- **Cold staged vector queries that return attributes are about 1.4x faster:** When exact vectors are staged on local disk, a cold query returning attributes used to read each 2-200 KB column block as a whole 1 MiB cache block, fetch the `id` column even though the staged row-to-ID map already had it, and start speculative document reads for about three times `top_k` unreranked candidates before the roughly 2 ms local rerank named the winners. It now reads column blocks at their exact size, takes IDs from the verified staged map (falling back to the stored column if the map is retired), takes one exact top-k prefix early in the scan instead of guessing, and hydrates the winning segments concurrently. On a 10M x 1024-d cold staged setup on same-region S3, attribute queries went from 92.7 / 128.3 to 66.5 / 93.9 ms p50 / p90. IDs-only and unstaged cold queries are unchanged (a 16-process paired control: 0.99x, CI includes 1.0). Every measured reply matched exactly.

## [0.1.47] - 2026-11-26

### Changed

- **Cold queries find a long WAL tail faster:** A cold reader found committed but unindexed writes by probing slots in growing waves (2, 4, 8, 16, then 32), one round trip each. When the first two waves are full, it now also lists the WAL prefix and reads the whole listed run in one wave. Conditional slot reads still decide where the tail ends, so a stale listing only falls back to probing. On same-region S3, a cold strong query with 32 pending external payloads went from 325 to 255 ms (1.27x), and with 32 inline entries 1.5x faster. Empty and short tails are unchanged.

## [0.1.46] - 2026-11-26

### Changed

- **Faster warm BM25:** The scoring loop no longer allocates a candidate list per window, orders windows only as far as the score threshold needs, and folds row bounds over touched rows only. Results are identical (ordered IDs and score bits). On 1M MS MARCO on a 16-vCPU Graviton host, warm throughput went from 2,654 to 3,264 q/s at 16 clients (1.23x) and from 918 to 1,012 q/s at one client (1.10x). Cold queries are unchanged.

## [0.1.45] - 2026-11-26

**Bucket format change: generation 6 (manifest format 5).** The upgrade is automatic and one way: the first publication by v0.1.45 upgrades the bucket, after which older releases refuse to open it. Stop every older server against a bucket before you start v0.1.45 on it.

### Changed

- **Every vector is stored once:** After a recluster, each covered row's vector used to live both in its segment's ANN object and in the namespace-wide tier. Covered segments' ANN objects are now retired in a fenced publication, and the tier becomes the only copy. Projection, exact search, filtered search, writes, recluster, compaction, branches, and copies all read covered vectors through the tier. On 2.68M BEIR NQ, the settled store went from 16.9 GB to 8.3 GB, with identical results on all 3,452 test queries, unchanged recall, and unchanged warm and cold latency.
- **Filtered vector search runs on the tier:** Each slab gets a small resident row map (about 6 bytes a row), so a filtered query probes the tier instead of falling back to the segments' own indexes. On a 10M pure-S3 cold run, selective filters went from 2.94 s to 2.32 s p50 (recall 1.000), and broad filters from 2.63 s to 1.83 s, with recall up from 0.950 to 0.992.
- **Branches and copies pin the tiers they depend on,** and a tier is never dropped before the segments it covers get their own vector objects back.

## [0.1.44] - 2026-11-26

### Changed

- **Cold queries read pending writes in parallel:** A strong-consistency query on a cold node fetched each committed but not yet indexed write payload one at a time. With 32 such payloads in S3, cold p50 was about 1,013 ms, about 800 ms of it in serial fetches. Payloads are now fetched concurrently and applied strictly in WAL order: the same case takes about 300 ms (3.2x faster), with identical results, and empty or small WAL tails are unchanged.
- **The concurrency is bounded by bytes:** At most 8 payloads and 64 MiB of stored payload bytes are in flight. A larger payload still proceeds, alone. New commit records carry their payload's stored size. Records from older releases have no size and are fetched one at a time. With 8 payloads of 64 MiB each, peak memory is 397 MiB, down from 720 MiB with a count-only bound. Older binaries ignore the new field.

## [0.1.43] - 2026-11-26

### Fixed

- **A pass of large `top_k` queries no longer halves warm vector speed:** On a tier whose exact vectors do not all fit in memory, a run of top_k 100 queries filled the exact-vector cache and evicted the rows ordinary queries need, and the cache kept the large-query rows afterwards. On 2.68M BEIR NQ, warm top_k 10 fell from about 1,400 to about 600 q/s at 16 clients and did not recover. Large queries are now recognized relative to the tier's recent workload and fill only free space in the same memory budget, so ordinary queries keep their rows. After a top_k 100 pass, warm top_k 10 stays within 4% of a fresh server, a workload of only top_k 100 queries is about 1.3x faster, and memory use is unchanged. New metrics count exact-row cache lookups, inserts, evictions, and the reasons a query leaves the compiled warm path.

## [0.1.42] - 2026-11-25

### Fixed

- **Leftover recluster spill files are cleaned up:** Releases before the locked spill directories wrote loose `spill-<uuid>.bin` files into the system temporary directory, and an interrupted build left them behind (one test machine had 25 GB of them). Startup now deletes loose spill files that have been untouched for an hour. `docs/operations.md` describes where spills live and how they are recovered.

## [0.1.41] - 2026-11-25

### Fixed

- **Recluster on Apple M-series (SME) no longer corrupts assignments:** The BF16 matrix kernel that NumKong 7.8.7 selects on CPUs with SME (Apple M4) writes whole output tiles even when the last tile is partial. It overwrote the next row's first distances and wrote past the end of the output buffer, so recluster could assign rows to the wrong center. blowfish now selects reviewed BF16 kernels itself (x86 Haswell, Skylake, and Genoa, Arm NEON BFDOT, and a portable fallback) and never uses SME or AMX, without changing NumKong's global dispatch. Graviton and x86 were not affected by the overwrite.
- **BF16 subnormals are flushed explicitly in the screening bound:** A tiny BF16 input multiplied by a large one could exceed the certified error bound on x86. Conversion now flushes subnormals to zero and counts the loss in the bound, so screening stays exact.

## [0.1.40] - 2026-11-25

### Fixed

- **Dropped queries release their workers:** When a query's caller went away (a client disconnect, a timeout, or shutdown) while its plan waited on I/O, the plan kept running on the blocking pool and held its worker permits until it finished. Every query plan is now aborted at its next await point when its caller is dropped, and releases its permits promptly. Results of queries that complete are unchanged, and warm throughput is unchanged within noise.

## [0.1.39] - 2026-11-25

### Changed

- **Cold queries on a staged node search while the manifest loads:** A cold vector query on a node with a ready local stage now runs routing, the local scan, and the rerank against the stage's last confirmed checkpoint while the manifest read and WAL tail checks are still in flight. The result is returned only if the manifest confirms the same generation and indexed-through sequence and the WAL checks find no newer writes; otherwise blowfish discards it and runs the normal path. On a fully staged 10M-vector namespace, cold IDs-only p50 / p90 went from 52.7 / 61.8 ms to 32.1 / 35.9 ms (200 cold query groups), with identical results. Pure object-storage latency is unchanged within run-to-run variance.

## [0.1.38] - 2026-11-25

### Changed

- **Faster cold queries on a staged node:** A cold query on a node with a ready local stage now starts its WAL tail checks at the same time as the manifest read, using the indexed-through sequence saved with the stage, and keeps their results only if the manifest confirms that sequence and generation. Without a ready stage, nothing changes. The final rerank's local reads now run on the bounded worker pool; before, they ran one after another even though they looked concurrent. On a fully staged 10M-vector namespace, cold IDs-only p50 / p90 went from 54.8 / 73.0 ms to 49.7 / 67.3 ms (200 cold query groups), and final-rerank p90 from 9.6 to 2.6 ms. Results are identical, and pure object-storage latency is unchanged within run-to-run variance.

## [0.1.37] - 2026-11-25

### Changed

- **Recluster spill skips deleted rows:** Recluster copied every row's vector into its local spill file, including rows already deleted, and filtered them out later. It now writes only live rows, keeping their global row IDs, so the output is byte-identical. With 30% of rows deleted, the spill takes 70% of the bytes it did.

## [0.1.36] - 2026-11-25

### Changed

- **All 10M exact vectors fit in the local stage:** The local ANN stage now stores exact vectors with a lossless 15-bit packing: when every f16 value in a 16 KiB block has a clear high exponent bit, as normalized embeddings do, that bit is dropped; any other block is stored as-is. Reads reconstruct the exact bits. On a 10M-vector namespace the whole stage now takes 19.50 GiB, under the unchanged 20 GiB cap, where before 9.50M of the 10M vectors fit. Cold IDs-only queries went from 57.8 / 103.4 ms to 57.5 / 88.5 ms p50 / p90, with 3 object reads per query instead of 4.9 and identical results. Pure object-storage latency is unchanged. Object storage bytes are unchanged; older local stages are rebuilt automatically. Recluster's writer-side staging uses the same packing.
- **Named ID projection uses staged row IDs:** A query with `include_attributes: ["id"]` now takes the same staged row-ID path as a default IDs-only query, instead of reading documents from object storage.

### Fixed

- **Local stage disk accounting on XFS:** Streamed stage files held open kept the filesystem's speculative preallocation beyond their end (a 65 MiB file occupied about 128 MiB). Each stage file is now truncated to its stored length before the final sync.

## [0.1.35] - 2026-11-25

### Changed

- **New recluster tiers are query-ready in seconds:** When the node that runs recluster also serves queries, it now writes each slab's routing directory, codes, and exact vectors to its local stage while uploading them, and activates them when the manifest commit publishes the tier. Before, the first query fetched them back from object storage. On a 10M-vector namespace, the new tier's codes became usable 2.3 s after the commit instead of 87.4 s, and it was fully staged in 3.0 s instead of 88.1 s. Recluster time and query results are unchanged. A failed commit, a cancelled build, or a crash discards the local files. Nodes that only serve queries are unchanged, and there is no bucket format change.

## [0.1.34] - 2026-11-25

### Changed

- **Much faster filtered BM25:** When a filter admits few, scattered rows of a text segment (at most a quarter of its rows, and fewer than 24 per touched window), blowfish scores those rows directly instead of walking windows. On a 1M-document MS MARCO namespace at 16 clients, a random 0.5% filter rose from 823 to 4,153 queries/s and a random 10% filter from 1,169 to 1,660. Unfiltered queries are unchanged. Scores and order are bit-identical. No format change and no setting.

### Fixed

- **Filter cache key cost:** The cache key for a segment's filter result was built by serializing the whole segment description, including its dictionary chunk indexes, on every filtered query: about a fifth of the CPU of a selective filter. The key now uses the segment's immutable object keys, sizes, WAL range, and live-row generation. This alone made contiguous 0.5% filters 1.73x faster (4,981 to 8,621 queries/s) and also applies to filtered vector queries.

## [0.1.33] - 2026-11-25

### Changed

- **Connection warmer refresh 45 s to 15 s:** S3 closes idle connections after 20 to 40 seconds, so the warmer now refreshes before that happens. No measurable end-to-end change in-region; it keeps the first cold query after a quiet spell from paying for new connections.

## [0.1.32] - 2026-11-25

### Changed

- **Faster warm BM25 for common terms:** When a term is dense in a text segment, its second use builds a byte-per-row array of term frequencies (with an overflow table for large values), up to 32 terms per segment reader, within the decoded-posting budget and charged to the cache like any other decoded data. Windows score those terms straight from the array instead of decoding postings, and exact per-window (tf, length) frontiers keep the block bounds tight. On a 1M-document MS MARCO namespace, warm full-text throughput at 16 clients rose from 1,947 to 2,465 queries/s and single-client throughput from 776 to 875 queries/s; the median cold first query fell from 231 to 200 ms. Restart time and write latency are unchanged. Scores and order are bit-identical. No format change and no setting.

## [0.1.31] - 2026-11-25

### Fixed

- **Warm BM25 cache accounting (up to 1.37x faster):** Each text segment reader was charged a fixed estimate for its decoded-posting memo, four times the memo's limit, instead of the bytes it actually held. The general cache filled with charges for memory that did not exist and evicted whole readers, so the memo had to stay small. Readers are now charged what their memos hold as they grow and shrink, and memo pools are sized from the cache budget (1/32 of it, 8 to 64 MiB). On a 1M-document MS MARCO namespace, warm full-text throughput at 16 clients rose from 1,433 to 1,966 queries/s and single-client throughput from 645 to 797 queries/s, with p90 down 27 and 37 percent. Scores and order are bit-identical, and writes are not slower. No format change and no setting.

## [0.1.30] - 2026-11-25

### Changed

- **Faster bulk ingest (about 1.4x):** Three CPU costs on the write path are gone. Index builds find each row's nearest center with a certified BF16 matrix screen and recompute only the surviving centers with the original kernel, so every assignment and every index byte is unchanged (segment-build time per row about halves on Graviton). Large WAL payloads store the vectors of f16 attributes as f16 base64 (exactly the same values in half the bytes), which halves the JSON, leaves little for zstd to do, and cuts uploaded WAL bytes by 29%. Vector values are normalized straight to base64 instead of through a JSON number per element. On a full Natural Questions load (2.68M rows of 1,024-d f16 vectors, four clients of 5,000-row writes, one c7gd.2xlarge), paired against v0.1.29: 17.4K to 24.5K rows/s, write p90 about 1,150 to 890 ms, with no backpressure retries, and 53% less server CPU. Query results are unchanged. No setting.
- **Bucket format 5 (WAL encoding 2):** Large WAL payloads can now be written in encoding 2 (see above), so the bucket format moves to 5: writable startup writes `_system/format/5.json`. v0.1.29 and older refuse the bucket with `BucketFormat { required: 5, supported: 4 }`, and there is no in-place downgrade. Stop older writers and back up the prefix before upgrading, as for format 4. New binaries read every existing WAL payload.

## [0.1.29] - 2026-11-25

### Changed

- **Faster warm graph search:** The resident graph index caches vector norms, keeps its beam in a contiguous buffer with a bitset of visited nodes, prefetches neighbor codes, stores locations densely, and uses a four-accumulator int8 dot product on ARM. On an Apple M4 with the Natural Questions benchmark and the production server, 16-client throughput at recall 0.944 is 8,720 queries/s versus Qdrant's 8,407 on the same machine, 9 to 11 percent above v0.1.28, at 2.65M instructions per query (was 3.57M). Memory is unchanged (about 4.4 GB versus Qdrant's 5.6 GB). `/status` now reports each cached namespace's resident graph state.
- **Faster, lighter local ANN staging:** A tier's staged companions (document directories and row-to-ID maps) now live in one local pack file with an offset table, fetched with whole-object GETs whose identity is checked against the recorded segment. The stage publishes in two phases, so scan codes are usable before companions finish. On a cold 100M-vector S3 namespace, scan codes are usable after 79 s instead of 155 s and the stage is complete after about 89 s, with 325 open staging files instead of about 3,900. Live queries during staging and results are unchanged. Stages written by v0.1.27 and v0.1.28 are adopted as they are.

## [0.1.28] - 2026-11-25

### Changed

- **Faster warm BM25 scoring:** Each decoded posting block now carries a small table of where every 128-row scoring window starts, so scoring a window no longer binary-searches each block. Offset-keyed caches use a cheaper hasher, and the span cache is more compact. On a 1M-document MS MARCO namespace, warm full-text throughput at 16 clients rose from 1,100 to 1,258 queries/s (p50 12.2 to 10.9 ms), and single-client throughput from 531 to 582 queries/s. Scores and order are bit-identical. No format change and no setting.

## [0.1.27] - 2026-11-25

### Changed

- **Faster cold result hydration:** Local ANN stages now also hold each covered segment's document column directory and, for numeric IDs, an 8-byte-per-row row-to-ID map, admitted before exact vectors under the same staging limit, CRC checks, and adoption records. IDs-only queries finish without any storage request after the scan, and attribute queries read the directory locally and fetch only data blocks. On a cold, staged 10M-vector S3 namespace, IDs-only p50 fell from 127 to 58 ms (2.2x) with GETs per query down from 38 to 4.5, and queries returning title and text fell from 140 to 102 ms; at 100M, IDs-only p50 fell from 396 to 309 ms. Results are identical. The extra files make first staging of the 100M namespace take about 172 s instead of 92 s; scan codes are still staged first. String-ID segments keep the previous path. There is no setting.

## [0.1.26] - 2026-11-25

### Changed

- **Faster cold queries with staged exact vectors:** Local ANN staging now also stages whole exact-vector objects when they fit in the existing staging limit, after the scan codes, so the exact rerank reads them from local disk instead of S3. Staging downloads now share one bounded pool across slabs. On a cold, staged 10M-vector S3 namespace (95% of its exact vectors fit), p50 fell from 163 to 125 ms and 151 to 122 ms in two 200-query runs (about 1.27x), and p90 fell about 30%, with identical results and 60% fewer GET requests. Staging an empty disk took 68 instead of 131 s at 10M and 73 instead of 128 s at 100M, without slowing live queries. At 100M only about 1% of the exact vectors fit, so most still come from S3. Stages from v0.1.24 are adopted unchanged; exact vectors are added when a namespace is staged again. There is no setting.

## [0.1.25] - 2026-11-25

### Changed

- **Faster BM25 under writes:** Full-text queries now gather term statistics from unindexed WAL entries once per query, in parallel on the existing query workers, and reuse them for ranking. Under 1,000 text upserts per second on 1M MS MARCO passages, BM25 p50 fell from 31.4 to 22.0 ms and p90 from 44.0 to 34.0 ms, with bit-identical scores and order. Write latency changed by about 1%, within run-to-run variation.
- **Profile-guided builds by default:** The Dockerfile and `scripts/pgo-build.sh` now build blowfish with profile-guided optimization, trained in about one to two minutes on a small built-in workload (16K synthetic vectors, BM25, filters, and writes over loopback HTTP). Against the plain release build on 8 cores: filtered vector queries +98.5%, BM25 +16.0%, warm vector queries +4.7%, and durable writes +3.5%, with identical results. The small trainer keeps 85 to 101% of the gain of a profile trained on full BEIR NQ. Plain `cargo build --release` still works and is not profile-guided; see [docs/pgo.md](docs/pgo.md).

### Fixed

- **Local model build links:** Profile-instrumented `local-models` builds now link the HTTP archive omitted by llama.cpp's install step and forward its enabled TLS dependencies. The affected bindings have been used since v0.1.12; ordinary uninstrumented release builds discard the unused HTTP paths and are unaffected by this link failure.

## [0.1.24] - 2026-11-25

### Changed

- **Staged ANN files survive restarts:** Locally staged cold ANN tiers are now kept across restarts, deploys, and crashes. On startup, blowfish removes partial stages, checks each completed stage against the current manifest, the WAL, and object ETags or versions with HEAD requests, and adopts it without downloading the tier again; every 16 KiB block is still CRC-checked on read. On cold S3 namespaces after a restart, 100M-vector p50 fell from 789 to 412 ms, and the time until queries were fast again fell from 118 s to under 1 s (10M: 9.2 s to 0.6 s). Disk use stays within the existing staging limit. There is no setting.

## [0.1.23] - 2026-11-25

### Changed

- **Lower bulk write latency:** WAL group commit now also bounds each group by about 32 MiB of estimated document bytes, so large bulk upserts stop queueing behind one oversized group. Loading full BEIR NQ (2.68M 1,024-dimension vectors, four clients), write p90 fell from 2,067–2,125 ms to 1,079–1,125 ms (about 46%) with throughput unchanged within run-to-run variation. Every acknowledged row survives SIGKILL, and loaded data matches the source exactly. There is no setting.

### Fixed

- **Docker image build:** `Cargo.lock` paired bindgen's syn 3 with prettyplease 0.2 (built on syn 2), so builds with the `local-models` feature, including the Docker image, failed to compile in v0.1.16 through v0.1.22. prettyplease is now 0.3.

## [0.1.22] - 2026-11-24

### Changed

- **Faster cold vector queries:** Staged ANN files keep their handles open and are read with positional reads that merge overlapping extents while still checking every 16 KiB block. Local read-ahead starts during the snapshot's WAL check, and fully staged scans speculate on at most `min(4k, 40)` vectors and no early documents. On cold, staged S3 namespaces, p50 fell from 443 to 365 ms (-17.7%) at 100M vectors and from 200 to 183 ms (-8.8%) at 10M, with 14 to 17% fewer GET requests; results are identical.

### Fixed

- **macOS build:** Local ANN staging failed to compile on macOS since v0.1.16 because `statvfs` field widths differ there; both fields are now widened before multiplying.
- **Durable local writes:** `file://` stores now always fsync file data and publication directories before acknowledging WAL, manifest, and segment writes. Newly created directory chains and identical-write recovery also require successful syncs; a visible object can no longer hide an fsync failure. There is no durability toggle. Two dedicated NVMe full-NQ load pairs measured 0.8–1.6% less throughput and 1.8–3.3% higher write p90; sequential one-row writes added 0.14–0.17 ms at p50/p90. S3-compatible stores are unchanged. See [local filesystem durability](docs/operations.md#local-filesystem-durability) for ordering, tests, and measured cost.

## [0.1.21] - 2026-11-24

### Added

- **Automatic warm graphs:** When a cosine-f16 tier stays hot, blowfish builds an in-memory SQ8 Vamana graph for it in the background at idle priority, checks its recall against IVF on live traffic, and serves unfiltered vector queries from it once a serving effort passes. Nothing is written to the bucket; restarts, eviction, and refused builds fall back to IVF, and filtered, exact, and other-metric queries stay on IVF. On full BEIR NQ on an Apple M4, warm HTTP throughput rose from about 2,940 to 8,133 q/s at recall 0.9575 and from 3,502 to 8,558 q/s at 0.9516, within 0.6% and 3.9% of Qdrant at matched recall while using 22% less memory. Building the NQ graph reserves about 5.0 GB of RAM and 5.5 GB of temporary disk and slowed live queries by 1.6% on 8 Linux cores. There is no setting; see [docs/operations.md](docs/operations.md) and [docs/design/hot-tier-graph.md](docs/design/hot-tier-graph.md).

## [0.1.20] - 2026-11-24

### Added

- **Profile-guided build recipe:** `scripts/pgo-build.sh` builds a profile-guided blowfish binary trained on a mixed workload (warm vector, filtered, BM25, writes, and cold queries) from public NQ data. On full NQ at 8 cores, warm HTTP vector search rises 5.4% (2,339 to 2,464 q/s), filtered search 105%, BM25 16%, and writes 4%, with identical results; instruction-cache refills drop 30%. Official release builds do not use it yet. See [docs/pgo.md](docs/pgo.md).

## [0.1.19] - 2026-11-24

### Performance

- **Cheaper filtered vector search:** Filtered ANN scans now use fixed-width table chunks and a bounded per-scan membership bitset (at most 8 bytes per scanned row; widely spaced IDs fall back to bitmap merging). On full NQ, CPU per query drops 20 to 40% across ID and hash filters at 1%, 10%, and 50% selectivity. The hardest case, a 1% hash filter, goes from 67 to 40 ms and uses 61% fewer instructions, and its 16-client throughput rises from 99 to 168 q/s. All 768 per-query comparisons return identical rows and distances. Unfiltered queries cost about 2% more CPU. See [docs/benchmarks/filtered-ann.md](docs/benchmarks/filtered-ann.md).

## [0.1.18] - 2026-11-24

### Performance

- **Faster recluster, exactly:** Leaf assignment screens candidates with full-dimensional BF16 matrix scores and certified error bounds, then recomputes every possible winner with the original FP32 kernel, so assignments stay byte-identical. On ARM CPUs with native BF16 (selected automatically; other CPUs keep the original kernel), full NQ assignment drops from 176 s to 97 s and the time from the last write's acknowledgment to the full index drops from 255 s to 177 s (1.44x), at unchanged recall. A 10M assignment check went from 570 s to 349 s.

## [0.1.17] - 2026-11-24

### Changed

- **New home and license holder:** The repository moved from `dorkitude/blowfish` to [`endgame-labs/blowfish`](https://github.com/endgame-labs/blowfish); old URLs, clones, and remotes redirect. The MIT license's copyright holder is now Endgame Labs, Inc.

### Performance

- **Per-core query serving:** Warm queries on compiled tiers now run on per-core reactors instead of a shared pool, while cold, nonresident, and background work stays on shared I/O. On full NQ at 16 clients, throughput rises 2% on 4 cores, 5 to 6% on 8 cores (p90 8.0 to 6.9 ms), and 21% on 16 cores (3,709 to 4,486 q/s), with identical ordered results. Cold S3 latency is unchanged within noise. See [docs/benchmarks.md](docs/benchmarks.md).

## [0.1.16] - 2026-11-24

### Upgrade notes

- **Bucket and manifest format 4:** Stop every older writer and back up the entire prefix before upgrading. Compaction through recluster tiers adds `lineage` to the manifest, moving the manifest and bucket formats to 4. Writable startup writes `_system/format/4.json`, and v0.1.15 refuses the upgraded bucket with `BucketFormat { required: 4, supported: 3 }`. There is no in-place downgrade.
- **Background text index upgrades (formats 6 and 7):** Existing format-4, format-5, and format-6 text indexes are repacked directly into format 7 in the background, combining lossless phrase-position compression with compact short posting lists (the format-6-to-7 test took about 4 s for 1M rows).
- **Measured v0.1.15 upgrade:** Separate local-disk and S3 stores with 200K NQ rows, 1,024-dimensional vectors, text, six segments, and 32 slabs reached text format 7 in 30.24 and 27.11 s under continuous query traffic. Recall@10 stayed 0.9725 and 0.9775, respectively; every BM25 check matched 40/40, and 42,640 candidate requests had zero errors or exhaustive fallbacks. Both old-binary restarts refused cleanly. Text shrank about 3.50x; old objects remain until GC. See [Upgrading to v0.1.16](docs/operations.md#upgrading-to-v0116) for marker timings, byte totals, and the limits of `reindex --dry-run`.

### Added

- **Local ANN staging:** With an S3-compatible backend and a disk cache directory, blowfish copies each recluster tier's routing directory and vector codes to local disk after the tier is first queried, and serves later cold queries from that copy while full vectors stay in object storage. The budget is the smaller of 20 GiB and a quarter of free disk, in `<disk_dir>/ann-staging-v1/`, with no setting. In-region on S3 with identical results, cold p50/p90 drops from 325/452 to 220/312 ms at 10M vectors (GETs per query 351 to 140, bytes 47.5 to 5.8 MB) and from 715/1,023 to 400/508 ms at 100M (GETs 910 to 157), using 1.6 GB and 16.3 GB of disk.
- **Compaction through recluster tiers:** Compaction now merges segments covered by a recluster tier instead of skipping them, recording surviving row lineage so tiers keep answering without a rebuild, and delta tiers can now build beside a base rebuild and survive its install. On BEIR NQ (2.68M rows), compaction reduced 51 segments to 33 with both tier keys unchanged, recall@10 unchanged at 0.9521, and instructions per query flat (23.17M to 23.09M).
- **Truthful index status in namespace metadata:** Namespace metadata now reports `{"status": "updating", "unindexed_bytes": ..., "unindexed_rows": ...}` while unindexed rows remain in the WAL tail and switches to `up-to-date` once published, instead of always reporting `up-to-date`. Polling metadata also refreshes the checkpoint while data is pending so a reader sees index publications from another node without a new write.

### Changed

- **Text index format 6 (compressed phrase positions):** Drops the element index for scalar string fields and delta-codes phrase positions losslessly. On 1M MS MARCO passages, text indexes shrink from 743.5 MB to 348.2 MB (2.14x smaller) and whole segments from 932.5 MB to 537.2 MB (1.74x smaller), with identical IDs and score bits across 8,480 HTTP responses and cold phrase queries reading 28.7% fewer objects and 18.4% fewer bytes (p90 560 to 541 ms).
- **Text index format 7 (compact partial blocks and directories):** Partial posting blocks now store only their real rows (LEB128 row deltas and term frequencies) instead of padding to 128, and block directories use variable-width records with offsets derived from frame sizes. On 1M MS MARCO passages, text indexes shrink a further 1.69x from 336.3 MB to 198.8 MB (−40.9%), lossless across every posting and all 56.7M phrase occurrences with identical scores and ordered hits across 1,000 queries.
- **Bulk-load scheduling across retries:** Bulk-load detection and deferred compaction now hold across each `429` response's advertised `Retry-After`, and the quiet period starts when queued writes complete rather than when batches are prepared. On full BEIR NQ with four clients, load time drops from 168 to 150 s and write p90 drops from 1,961 to 808 ms (2.4x lower); with eight clients, the first base covers all 2.68M rows instead of building a premature 730K-row base plus a merge, and the index is ready in 219 s instead of 266 s.
- **Published benchmarks:** Added in-region AWS benchmarks for v0.1.14 (10M and 100M vector search, 1M MS MARCO BM25, and upgrade timings), Apple M4 BEIR NQ comparisons at v0.1.15 against Qdrant 1.20.0 and LanceDB 0.41.0, and matched 2–12 GiB memory-budget comparisons against Qdrant on an Apple M4.

### Performance

- **BM25 under concurrent queries:** BM25 scoring no longer holds the segment's bound-cache lock while it scores, reading a shared snapshot of cached bounds and publishing new ones afterward, and it reuses per-thread scratch buffers instead of allocating about 4 MB per query. On 1M MS MARCO passages (warm, 1,000 queries), 16-client throughput rises from 744 to 2,134 q/s (2.87x), single-client p50 drops from 2.12 to 1.11 ms, and instructions per query drop 27%, with identical ordered IDs and score bits. Cold p50 is within 1% (161 to 163 ms) and cold p90 drops from 224 to 216 ms.
- **Balanced warm slab scans:** A warm vector query's resident slab scans now split into row-balanced CPU batches, sized by the workers and the queries already in flight, instead of one task per slab, so one crowded slab no longer sets the tail. On BEIR NQ (same index, identical ordered results on all 3,452 queries), warm p90 drops 12.8–17.3% at 48 and 64 probes, real-S3 cold p90 drops 4.6–11.8%, and throughput at 4 and 16 clients is unchanged.
- **Warm queries stay on the compiled path after compaction:** A compaction that fully covered a recluster tier's segments made the tier look partially masked, which silently disabled compiled warm queries. On BEIR NQ (8 CPUs, 16 clients) after compaction, throughput rises 22% at 48 probes and 19% at 64 with p90 about 23% lower, and the query CPU pool now leaves one core for completions on hosts with 8 or more CPUs (p90 8-11% lower on freshly published tiers), with identical results.
- **Cached immutable predicate results:** Filter results over immutable segments are now cached and shared between snapshot warm-up and query planning in a protected share of the column cache, with WAL shadows applied afterward. On full BEIR NQ with an ID-range filter at normal retention, warm p50 drops from 1,522 to 12 ms and 16-client throughput rises from 5 to 601 q/s with identical results.
- **Memory-mapped local objects and larger decoded cache:** Immutable local objects are now memory-mapped into the OS page cache using sequential read-ahead for reads of 64 KiB or more and random-access advice for smaller sparse reads, and the decoded-cache default rises from `limit/8` to `limit/4` (512 MiB to 4 GiB). On BEIR NQ at recall@10 0.950 on an Apple M4 under hard cgroup memory limits, warm throughput rises from 622 to 2,235 q/s at 2 GiB, 1,987 to 2,305 q/s at 4 GiB, 1,974 to 2,702 q/s at 8 GiB, and 1,959 to 2,592 q/s at 12 GiB (1.2–3.6x), while disk-cold p50 drops from 1,068 to 331 ms (3.2x lower) with identical results.
- **Compiled warm tiers and synchronous warm queries:** Resident recluster tiers now compile into a generation-scoped view with a sparse exact-vector cache and execute warm queries synchronously with reusable per-thread scratch, falling back to the normal planner on any miss. On BEIR NQ (16 clients, `c7g.2xlarge`), warm throughput increases by 31.2% at 48 probes and 27.6% at 64 probes with 10.1% fewer instructions per query, identical ordered top-10 results, and about 0.9 GB higher peak RSS within the cache budget.
- **Dedicated CPU thread pool, core-derived admission, and full small-tier exact caches:** Warm query plans now run on a fixed pool of CPU threads with query admission sized to twice the available cores (floor of 8), and tiers whose exact vectors fit in the decoded-cache budget keep all of them instead of sizing from code bytes. On 8-core BEIR NQ, HTTP warm throughput rises from 1,832 to 2,148 q/s at 48 probes and 1,584 to 1,886 q/s at 64 probes (+17–19%, identical results); a 10K-row namespace rises from 4,067 to 8,163 q/s.
- **Streaming cold slab scans and overlapped rerank:** Cold vector slab searches now reserve reads nearest leaf first, scan leaf batches as bytes arrive, and begin bounded rerank and document reads before the slowest scan read finishes. On in-region `c7gd.2xlarge` (cache-cold, paired), p50/p90 drops from 554/701 to 425/544 ms (1.30x; GET attempts +11.5%) at 10M vectors and from 1,028/1,166 to 715/907 ms (1.44x; GET attempts +1.6%) at 100M vectors, with unchanged recall@10 (0.9615 and 0.9540) and identical IDs and distances.
- **Automatic 640-row leaves for 10M+ vector tiers:** Recluster now uses 640-row leaves at 10M live vectors or above (keeping 200-row leaves below 10M), maps probe counts to the stored layout (64 becomes 70 on 640-row leaves), and skips a redundant 5.35 MB segment-directory hint per cold query on upgraded tiers. At 10M vectors (matched recall@10 0.9690 vs. 0.9700 against a 200-row control), cold p50 drops from 378 to 325 ms (−13.9%), GETs drop from 621 to 355 (1.75x fewer), bytes per query drop from 58.4 to 47.6 MB, and the build is 23.6% faster.
- **Shared partial-index metadata and candidate bounds:** Partial ANN indexes now share immutable cluster ranges, and completed slabs pass witnessed upper bounds to later scans to discard non-competitive candidates before merging. On warm BEIR NQ, this cuts instructions per query by 12.5% at 48 probes and 12.7% at 64 probes with identical top-10 ID lists across all 31,068 tested queries.
- **Fast queries under steady writes:** Added a byte-bounded decoded WAL vector cache, bounded global top-k, and parallel exact scoring over wide tails, while preventing steady writes from triggering bulk-load mode and reusing unchanged full-text statistics. On BEIR NQ at 1,000 upserts/s, ANN p50/p90 drops from 156/451 to 15/28 ms (at 300 upserts/s, 160/280 to 29/41 ms); BM25 under 1,000 writes/s drops from 4.2/9.2 s to 1.7/2.1 s.
- **BM25 under heavy writes:** BM25 queries over an unindexed WAL tail now compute statistics only for query terms, reuse cached per-row term counts from immutable tail objects in a bounded CLOCK pool (one-eighth of the decoded-cache budget), and correct for replaced or deleted indexed rows from the query terms' masked postings and stored lengths. On 1M MS MARCO at 1,000 text-changing upserts/s, p50/p90 drops from 539/721 ms to about 30/41 ms (18x faster p50) with bit-identical results across 4,000 validation queries.
- **Selective BM25 posting-cache probes and reused normalization bounds:** BM25 readers now probe the posting cache selectively and reuse normalization bounds across scoring passes.
- **Faster recluster readiness after bulk loads:** Active bulk loads now defer recluster until writes go quiet, prioritize the first base build ahead of remaining segment compaction, use a four-row SIMD dot-product kernel (NEON, AVX2, and AVX-512) with 128-row training batches, and manage per-build spill files with lock-guarded cleanup and startup sweeping. On BEIR NQ (`c7gd.2xlarge`, in-region S3), time from the last acknowledged write to a ready full tier drops from 756.7 to 257.5 s (2.94x sooner) and full build time drops from 426.4 to 255.0 s (1.67x); added the `blowfish_recluster_stage_seconds{stage}` metric.

### Fixed

- **Recall on selective filtered vector queries:** Filtered ANN queries no longer cap their probe count at three times the unfiltered count. The probe budget now grows with the filter's selectivity (counted from segment membership maps), plus a margin for one more surviving neighbor, and the `BF_FILTER_PROBE_CAP` setting is removed. On BEIR NQ at default probes, recall@10 for a filter matching 1% of rows by hash rises from 0.936 to 1.0, and for 10% from 0.961 to 0.989; 50% filters are unchanged. The extra recall costs search work: at 1% the CPU per query is 38% higher than raising the unfiltered probe count to reach the same recall, and an ID-range filter matching 10% uses 18% more CPU at unchanged recall.
- **Orphaned WAL payloads after failed write groups:** When a write group's slot commit failed, cancelling later uploads and deleting their payloads immediately could let an in-flight `PUT` land after the `DELETE` and leave an orphan object behind. Cleanup now waits for an abandoned upload to finish before deleting its payload, and GC reclaims expired unreferenced payloads after filling empty slot ranges with empty WAL entries so a paused writer loses its conditional commit.

## [0.1.15] - 2026-11-23

### Upgrade notes

- **Bucket and manifest format 3 (no in-place downgrade):** Stop all older writers and back up the full prefix before starting v0.1.15; writable startup writes `_system/format/3.json`, causing v0.1.14 and older binaries to refuse the bucket with `BucketFormat { required: 3, supported: 2 }`. ANN objects, old manual recluster slab sets (adopted as a tier without rebuilding), v2 documents, and older text indexes upgrade automatically in the background while queries stay indexed (`blowfish reindex --dry-run` reports remaining legacy counts).

### Added

- **Automatic, always-on recluster with base and delta tiers:** A background job now builds a reclustered base tier once a namespace reaches 100K rows across 2+ segments with an estimated gain of at least 1.25, maintains a delta tier on the base's coarse cells (merging into a new base at half the base size or rebuilding once updates or deletes mask one-fifth of rows), and runs one unified query plan across base, delta, and uncovered segments. On BEIR NQ (2.68M 1,024-dim `f16` rows), the automatic base build took 231 s at 791 MB RSS after a 269 s load, reaching 587 q/s at recall@10 0.962; with 5% of rows rewritten, instructions per query rose 11.3% (down from 36% with the earlier side search), and new `blowfish_recluster_*` metrics report progress.

### Changed

- **Single `.bfa` ANN object and vector-free, compressed `docs.bfc` v2:** Each segment and slab ANN index is now one range-read `.bfa` object (blobs, codes, and vectors), while `docs.bfc` v2 drops vector columns, compresses string columns with zstd, and drops the Bloom filter from `ids.bfi`. Storage footprint drops from 5,945 to 3,581 bytes/row (−40%) on BEIR NQ and from 5,406 to 2,887 bytes/row on the synthetic set, where cold float projection falls from 165.54 to 44.22 ms.
- **Graceful shutdown for background jobs:** On `SIGTERM` or `SIGINT`, all background jobs (indexer, compaction, upgrades, recluster, GC, and recall sampler) stop within seconds with a shared 5 s budget for in-flight work instead of blocking shutdown for minutes during a recluster build. Measured shutdown on BEIR NQ is 0.1 s, and interrupted work resumes safely on restart.
- **Recall sampler skips startup burst:** The background recall sampler now skips its first interval after startup and uses at most about 2% of the time thereafter, avoiding rereading about 5.5 GB on BEIR NQ right after every restart.

### Performance

- **Lower warm vector query overhead:** Added a typed `rank_by` reader, a batched center-ranking kernel, and single-pass query vector hashing. On warm BEIR NQ (16 clients, 6 vCPUs, 64 probes), instructions per query drop from 25.5M to 15.3M (−40%) at 574 q/s.
- **Exact MaxScore BM25 pruning and concurrent hybrid queries:** Added exact MaxScore-style pruning with window maxima and shared score floors, and parallelized hybrid multi-query branches with shared cutoffs. On local 1M MS MARCO (2 CPUs), warm 1-client p50/p90 drops from 18.4/42.4 to 11.3/21.8 ms, 16-client throughput rises from 50.2 to 99.9 q/s (−73% instructions/query), and all 12,240 responses match exhaustive results; on 100K BEIR NQ hybrid queries, warm multi-query p50/p90 drops from 14.8/22.6 to 12.0/15.8 ms (RRF 12.3/18.8 to 10.5/14.0 ms; cold RRF 335/392 to 303/366 ms).
- **Faster text index repacking and lower update memory:** Format-4 text indexes repack into format 5 without re-tokenizing in bounded batches (960K rows in 16 segments upgrade in 4.8 s instead of 62.7 s at 1.0 GB vs. 2.0 GB peak, byte-identical), and unconditional upserts no longer load old rows (on 681K BEIR NQ rows, update peak memory drops from 6.40 to 3.14 GiB and post-update RSS from 4.52 to 0.67 GiB).

### Removed

- **Manual recluster examples:** Removed `examples/recluster.rs` and `examples/repage.rs`, replaced by automatic background reclustering.

## [0.1.14] - 2026-11-23

### Upgrade notes

- **Bucket and manifest format 2 (no in-place downgrade):** Stop all older processes and back up the entire deployment prefix before starting v0.1.14; writable startup writes `_system/format/2.json` and moves manifests to format 2 (renaming `indexed_through` to `checkpoint_wal`), which v0.1.13 and older binaries cannot read or write. Legacy row-major vector indexes and format 1–4 text indexes remain readable while upgrading automatically in the background (or immediately via `blowfish reindex`).

### Added

- **Automatic vector index upgrade and `blowfish reindex`:** Writable servers now rewrite legacy row-major per-segment `.bfv` indexes and recluster slabs into the fast-scan layout automatically one index at a time from stored quantized codes without retraining, and `blowfish reindex [NAMESPACE|--all] [--dry-run]` runs or inspects the upgrade on demand.
- **Apple Silicon Docker images and fatal signal backtraces:** Docker images now build and smoke-test on `arm64` alongside `x86_64` (plus native macOS CI), and fatal signals (`SIGSEGV`, `SIGBUS`, `SIGILL`, and `SIGFPE`) print the signal, fault address, thread, and stack frames to stderr before exiting.

### Changed

- **Cross-cell recluster assignment:** Recluster now trains cells above 1,024 leaves two-level, assigns rows in 4-row blocks across their 4 nearest cells (12 nearest leaf groups), and runs one center-recompute and reassignment pass. On BEIR NQ at 64 probes, recall@10 reaches 0.961 at 32 cells (138 s build vs. 158 s per-cell at 0.955) and 0.961 at 8 cells (230 s vs. 216 s per-cell at 0.950), though 100M-shaped cells project to about 5 hours on 8 vCPUs compared to 1.7 hours previously.
- **Auto-scaled probes for unreclustered multi-segment namespaces:** Default `ann_nprobe` now scales by `min(S^0.3, 4)` on unreclustered multi-segment namespaces (leaving explicit `ann_nprobe` values and reclustered slabs unchanged), raising default as-loaded BEIR NQ recall@10 from 0.907 to 0.956–0.960.
- **Unified memory-limit detection:** Every memory-sized default, including the block cache, now uses the smaller of host RAM and the process's own cgroup `memory.max`, and macOS reads `hw.memsize` instead of assuming 4 GiB.

### Performance

- **Fast-scan vector index layout and 16-lane SIMD distance kernels:** New `.bfv` indexes transpose 1-bit RaBitQ codes into 32-row blocks with four precomputed `f32` factors scored via 4-bit lookup tables (`vpshufb` on AVX-512BW, `TBL` on NEON), and 16-lane AVX-512 distance kernels replace `numkong` `f32` distances (about 65 ns vs. 300–700 ns per 1,024-dim pair). Per-row scanning drops from 24 to 5 ns on x86-64 and from 26.5 to 5.4 ns on Apple M4, and older row-major indexes also gain AVX-512 and NEON popcount paths.
- **Multi-client vector query throughput:** Paced the background recall sampler, switched rerank reads to 16 KiB sparse blocks, skipped the store-wide planning lock on cached batches, moved decoded clusters to a sharded CLOCK cache, hydrated only projected columns, capped slab fan-out under load, and enforced `BF_DECODED_CACHE_BYTES` across all three decoded caches. On BEIR NQ (2.68M passages, 6 vCPUs, 16 clients), throughput rose from 27.1 to 616 q/s reclustered (recall@10 0.954 to 0.961; 1-client warm p50 28.7 to 5.3 ms) and from 27.7 to 400 q/s as loaded (recall@10 0.907 to 0.956; 1-client warm p50 23.5 to 5.2 ms).
- **Text index format 5 and BM25 latency:** Format-5 `.bft` indexes bundle FST dictionaries, term directories, and short posting lists, add compact `text_keys` row-to-ID maps fetched in the opening read wave, and precompute term weights and exact `f64` saturation tables with row-level pruning. On local 1M MS MARCO (2 CPUs, `overlap@10` 1.000), warm 1-client p50/p90 drops from 45.5/99.8 to 18.4/44.1 ms, fresh cold p50/p90 against a 25 ms/request local S3 facade drops from 457/670 to 255/353 ms, and mean cold reads per query drop from 189.0 to 117.2.

### Fixed

- **macOS file-descriptor exhaustion:** Startup now raises the soft open-file limit to the hard limit (256 to 61,440 on the test Mac), fixing `EMFILE` and `503` errors on ~100-segment `file://` namespaces.
- **jemalloc arena decay crash:** Adaptive jemalloc decay now configures arenas individually instead of via `arena.4096.*`, fixing macOS `mallctl` support and an intermittent jemalloc 5.3 cold-start segfault.

### Removed

- **Legacy layout and tuning environment variables:** Removed `BF_RECLUSTER_GLOBAL`, `BF_RECLUSTER_GROUPS`, `BF_RECLUSTER_REFINE`, `BF_ANN_FASTSCAN`, `BF_ANN_DIRECTORY`, `BF_ANN_BLOCKS`, `BF_ANN_SLABS`, `BF_ANN_PAGED`, `BF_ANN_SCAN_MEMO`, `BF_ANN_SPECULATE`, `BF_READER_COPY`, `BF_ANN_SEGMENT_SPREAD`, `BF_IVF_CLUSTER_FACTOR`, and `BF_NO_AVX512`; setting them now has no effect.

## [0.1.13] - 2026-11-19

### Upgrade notes

- **Additive on-disk changes and active `BF_*` variables:** New objects (`idfilter.bff`, paged slab directories, compact `manifest-latest` copies, and `Manifest::pruned_through`) are additive so existing namespaces open unchanged without re-ingestion; existing reclustered namespaces can add paged directories and compact manifest copies via `examples/repage.rs` and `examples/readercopy.rs`. Review deployment environments for leftover `BF_*` variables because `blowfish serve` now honors all of them.

### Added

- **100M-document scale on a single node:** blowfish now loads, reclusters, and queries 100M 1,024-dim `f16` documents on one `c7gd.2xlarge` (8 vCPU, 16 GB RAM, and local NVMe) against same-region AWS S3. Loading took 5.7 h (4,891 docs/s average, 6.8 GB peak RSS), recluster took 1.7 h (160 slabs, 499,920 clusters, 6.0 GB peak RSS), and 64-probe queries (recall@10 0.954) run at 1,243/1,370 ms fresh cold (1,201/1,391 ms cache-cold) and 99.7/162.8 ms warm (72.6/90.4 ms warm at 48 probes, recall@10 0.941).
- **Official SDK retry headers:** Every `429` and `503` response now sends `Retry-After` and `retry-after-ms` (estimated from WAL backlog and drain rate, clamped to 0.5–30 s), and `x-should-retry` is set to `true` on `408`, `409`, `429`, `502`, `503`, and `504` and `false` on `500`, verified against the official Python and TypeScript SDKs.

### Changed

- **Memory-sized defaults and jemalloc with adaptive decay:** Linked jemalloc (`bf-alloc`) with adaptive dirty/muzzy page decay and derived segment row caps, flush thresholds, build concurrency, caches, and recluster slabs from host RAM or cgroup memory. Combined with a packed `f16` index builder, streamed text-statistics merges, flat BM25 postings, and cache-bypassing scans, a 4 GB `c7gd.large` (swap off) holds a 10M load and recluster at 2.3–2.9 GB peak RSS (down from 13–16 GB for ingest and 16.9 GB for recluster).
- **`blowfish serve` honors all `BF_*` engine variables:** Server startup now initializes from `EngineConfig::from_env()` so all `BF_*` engine knobs take effect, with CLI flags and TOML settings retaining precedence.

### Performance

- **Flat ingest throughput at scale:** Per-segment ID Bloom filters (`idfilter.bff`), larger bulk flushes, deferred compaction up to 1,024 segments, parallel text-statistics merges, and concurrent ANN directory writes keep ingest flat as namespaces grow. On 10M rows, ingest throughput rises from 2,126 to 4,501 docs/s on `c7gd.xlarge` (4,704 to 2,222 s) and to 2,918 docs/s on `c7gd.large` (11,568 to 3,427 s).
- **Paged slab directory and compact manifest copy:** Recluster now writes a tour-ordered paged slab directory for namespaces with at least 100,000 clusters (4.0 MB header at 100M; about 18 MB fetched per 64-probe cold query instead of 185.7 MB) alongside a compact `manifest-latest` copy (375 KB instead of 3.4 MB at 100M) and speculative scan reads. Cold 100M reads drop from about 327 MB to 159.9 MB per query, and 10M in-region vector cold p50/p90 reaches 680/907 ms fresh and 533/656 ms cache-cold (recall@10 0.953–0.956).
- **Parallel slab scans for warm vector queries:** Probed slabs now run on separate runtime tasks with `as_chunks` bit-plane transposition. Warm p50/p90 drops from 163.0/195.3 to 99.7/162.8 ms at 100M (64 probes), from 119.6/138.0 to 72.6/90.4 ms at 100M (48 probes), and from 42.2/54.7 to 36.6/50.8 ms at 10M (48 probes).
- **Faster cold BM25 queries:** Co-located term records, manifest text headers, window-pruned posting reads, concurrent segment reads, and the fixed-key manifest copy cut in-region 1M MS MARCO fresh cold p50/p90 from 453/569 ms in v0.1.12 to 380/526 ms fresh and 301/369 ms cache-cold (17.1/34.5 ms warm; `overlap@10` 1.000).

### Fixed

- **WAL payload GC stalls:** `Manifest::pruned_through` now tracks reclaimed WAL progress so GC reads and deletes only `(pruned_through, through]` with 32-way concurrency instead of scanning serially from sequence 1 on every pass, which previously stalled indexing for 30–230 s per pass at 22M–25M rows.

[Unreleased]: https://github.com/endgame-labs/blowfish/compare/v0.1.189...HEAD
[0.1.189]: https://github.com/endgame-labs/blowfish/compare/v0.1.188...v0.1.189
[0.1.188]: https://github.com/endgame-labs/blowfish/compare/v0.1.187...v0.1.188
[0.1.187]: https://github.com/endgame-labs/blowfish/compare/v0.1.186...v0.1.187
[0.1.186]: https://github.com/endgame-labs/blowfish/compare/v0.1.185...v0.1.186
[0.1.185]: https://github.com/endgame-labs/blowfish/compare/v0.1.184...v0.1.185
[0.1.184]: https://github.com/endgame-labs/blowfish/compare/v0.1.183...v0.1.184
[0.1.183]: https://github.com/endgame-labs/blowfish/compare/v0.1.182...v0.1.183
[0.1.182]: https://github.com/endgame-labs/blowfish/compare/v0.1.181...v0.1.182
[0.1.181]: https://github.com/endgame-labs/blowfish/compare/v0.1.180...v0.1.181
[0.1.180]: https://github.com/endgame-labs/blowfish/compare/v0.1.179...v0.1.180
[0.1.179]: https://github.com/endgame-labs/blowfish/compare/v0.1.178...v0.1.179
[0.1.178]: https://github.com/endgame-labs/blowfish/compare/v0.1.177...v0.1.178
[0.1.177]: https://github.com/endgame-labs/blowfish/compare/v0.1.176...v0.1.177
[0.1.176]: https://github.com/endgame-labs/blowfish/compare/v0.1.175...v0.1.176
[0.1.175]: https://github.com/endgame-labs/blowfish/compare/v0.1.174...v0.1.175
[0.1.174]: https://github.com/endgame-labs/blowfish/compare/v0.1.173...v0.1.174
[0.1.173]: https://github.com/endgame-labs/blowfish/compare/v0.1.172...v0.1.173
[0.1.172]: https://github.com/endgame-labs/blowfish/compare/v0.1.171...v0.1.172
[0.1.171]: https://github.com/endgame-labs/blowfish/compare/v0.1.170...v0.1.171
[0.1.170]: https://github.com/endgame-labs/blowfish/compare/v0.1.169...v0.1.170
[0.1.169]: https://github.com/endgame-labs/blowfish/compare/v0.1.168...v0.1.169
[0.1.168]: https://github.com/endgame-labs/blowfish/compare/v0.1.167...v0.1.168
[0.1.167]: https://github.com/endgame-labs/blowfish/compare/v0.1.166...v0.1.167
[0.1.166]: https://github.com/endgame-labs/blowfish/compare/v0.1.165...v0.1.166
[0.1.165]: https://github.com/endgame-labs/blowfish/compare/v0.1.164...v0.1.165
[0.1.164]: https://github.com/endgame-labs/blowfish/compare/v0.1.163...v0.1.164
[0.1.163]: https://github.com/endgame-labs/blowfish/compare/v0.1.162...v0.1.163
[0.1.162]: https://github.com/endgame-labs/blowfish/compare/v0.1.161...v0.1.162
[0.1.161]: https://github.com/endgame-labs/blowfish/compare/v0.1.160...v0.1.161
[0.1.160]: https://github.com/endgame-labs/blowfish/compare/v0.1.159...v0.1.160
[0.1.159]: https://github.com/endgame-labs/blowfish/compare/v0.1.158...v0.1.159
[0.1.158]: https://github.com/endgame-labs/blowfish/compare/v0.1.157...v0.1.158
[0.1.157]: https://github.com/endgame-labs/blowfish/compare/v0.1.156...v0.1.157
[0.1.156]: https://github.com/endgame-labs/blowfish/compare/v0.1.155...v0.1.156
[0.1.155]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.155
[0.1.154]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.154
[0.1.153]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.153
[0.1.152]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.152
[0.1.151]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.151
[0.1.150]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.150
[0.1.149]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.149
[0.1.148]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.148
[0.1.147]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.147
[0.1.146]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.146
[0.1.145]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.145
[0.1.144]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.144
[0.1.143]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.143
[0.1.142]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.142
[0.1.141]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.141
[0.1.140]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.140
[0.1.139]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.139
[0.1.138]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.138
[0.1.137]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.137
[0.1.136]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.136
[0.1.135]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.135
[0.1.134]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.134
[0.1.133]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.133
[0.1.132]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.132
[0.1.131]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.131
[0.1.130]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.130
[0.1.129]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.129
[0.1.128]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.128
[0.1.127]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.127
[0.1.126]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.126
[0.1.125]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.125
[0.1.124]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.124
[0.1.123]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.123
[0.1.122]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.122
[0.1.121]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.121
[0.1.120]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.120
[0.1.119]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.119
[0.1.118]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.118
[0.1.117]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.117
[0.1.116]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.116
[0.1.115]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.115
[0.1.114]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.114
[0.1.113]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.113
[0.1.112]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.112
[0.1.111]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.111
[0.1.110]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.110
[0.1.109]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.109
[0.1.108]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.108
[0.1.107]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.107
[0.1.106]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.106
[0.1.105]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.105
[0.1.104]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.104
[0.1.103]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.103
[0.1.102]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.102
[0.1.101]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.101
[0.1.100]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.100
[0.1.99]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.99
[0.1.98]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.98
[0.1.97]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.97
[0.1.96]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.96
[0.1.95]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.95
[0.1.94]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.94
[0.1.93]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.93
[0.1.92]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.92
[0.1.91]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.91
[0.1.90]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.90
[0.1.89]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.89
[0.1.88]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.88
[0.1.87]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.87
[0.1.86]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.86
[0.1.85]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.85
[0.1.84]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.84
[0.1.83]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.83
[0.1.82]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.82
[0.1.81]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.81
[0.1.80]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.80
[0.1.79]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.79
[0.1.78]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.78
[0.1.77]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.77
[0.1.76]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.76
[0.1.75]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.75
[0.1.74]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.74
[0.1.73]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.73
[0.1.72]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.72
[0.1.71]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.71
[0.1.70]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.70
[0.1.69]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.69
[0.1.68]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.68
[0.1.67]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.67
[0.1.66]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.66
[0.1.65]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.65
[0.1.64]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.64
[0.1.63]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.63
[0.1.62]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.62
[0.1.61]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.61
[0.1.60]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.60
[0.1.59]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.59
[0.1.58]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.58
[0.1.57]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.57
[0.1.56]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.56
[0.1.55]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.55
[0.1.54]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.54
[0.1.53]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.53
[0.1.52]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.52
[0.1.51]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.51
[0.1.50]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.50
[0.1.49]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.49
[0.1.48]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.48
[0.1.47]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.47
[0.1.46]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.46
[0.1.45]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.45
[0.1.44]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.44
[0.1.43]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.43
[0.1.42]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.42
[0.1.41]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.41
[0.1.40]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.40
[0.1.39]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.39
[0.1.38]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.38
[0.1.37]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.37
[0.1.36]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.36
[0.1.35]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.35
[0.1.34]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.34
[0.1.33]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.33
[0.1.32]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.32
[0.1.31]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.31
[0.1.30]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.30
[0.1.29]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.29
[0.1.28]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.28
[0.1.27]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.27
[0.1.26]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.26
[0.1.25]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.25
[0.1.24]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.24
[0.1.23]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.23
[0.1.22]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.22
[0.1.21]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.21
[0.1.20]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.20
[0.1.19]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.19
[0.1.18]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.18
[0.1.17]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.17
[0.1.16]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.16
[0.1.15]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.15
[0.1.14]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.14
[0.1.13]: https://github.com/endgame-labs/blowfish/releases/tag/v0.1.13
