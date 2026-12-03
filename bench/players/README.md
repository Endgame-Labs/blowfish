# Players: the engines I compare blowfish against

One file for every "players" round (PL1, NB1, NB2, and NB3). Each round keeps its own section. Add yours under its
heading and do not edit another round's.

## Common rules

- **Hardware:** one AWS `m7gd.2xlarge` (8 Graviton3 vCPUs, 32 GB of RAM, local NVMe), Ubuntu 24.04 arm64, in
  us-west-2. Engines one at a time: each is started, loaded, measured, stopped, and then deleted or left idle. The
  engine is pinned to CPUs 0 to 5 and the load generators to CPUs 6 and 7. Engine memory is capped at 24 GiB
  (Docker `--memory`, or a systemd scope for blowfish and LanceDB), page cache included, swap off, unless the benchmark
  sets its own cap.
- **Clients:** Python, one keep-alive connection per client process, request bodies encoded before the clock starts
  (`bench/nq/measure.py`).
- **Settings:** each engine gets its documented production settings. Every engine with a speed and recall knob is swept,
  and compared at matched recall.

## PL1: the existing benchmarks against OpenSearch and ParadeDB

| Engine | Version | Where it runs | Settings |
| --- | --- | --- | --- |
| blowfish | v0.1.121 (main at `3dd17b1`), release build, `target-cpu=neoverse-v1` | native, in a systemd scope | Defaults. S3 bucket in the same region, local NVMe disk cache, `BLOWFISH_ANN_NPROBE` swept (32 to 128) |
| Qdrant | 1.20.0 | official Docker image | HNSW `m=16`, `ef_construct=100`, `float16` vectors in RAM, one indexed segment; `hnsw_ef` swept; text payload index for upserts; server-side `qdrant/bm25` for BM25 |
| LanceDB | 0.41.0 | in-process Python | IVF-PQ, 1,600 partitions, 128 sub-vectors, cosine, `nprobes` and `refine_factor` swept; native full-text index for BM25; local NVMe, and S3 for cold |
| OpenSearch | 3.10.1 (Lucene 10.6) | official Docker image | One shard, no replica, Faiss HNSW `m=16`, `ef_construction=100`, `sq` encoder with 16 bits (fp16), cosine; JVM heap half of the cap; `ef_search` swept per query; force-merged to one segment and warmed with the k-NN warm-up API; `standard` analyzer and the default BM25 (`k1=1.2`, `b=0.75`) for text |
| ParadeDB | `paradedb/paradedb:latest`: Postgres 18.7, pgvector 0.8.6, pg_search 0.27.1 | official Docker image | `halfvec(1024)` with HNSW `m=16`, `ef_construction=64` (the pgvector default), `hnsw.ef_search` swept; `shared_buffers` a third of the cap, `maintenance_work_mem` 6 GB, 5 parallel maintenance workers, `work_mem` 64 MB; pg_prewarm after the build; `pg_search` BM25 index for text. Rows labeled "pgvector (ParadeDB)" for vectors |

The harness is `bench/nq/` (vectors; loaders `qdrant.py`, `lance.py`, `opensearch.py`, `paradedb.py`) and
`bench/players/` (`engines.sh`, `capped.sh`, `bf_serve.sh`, `run_nq.sh`, `bm25.py`, `upsert.py`, and `cold.py`).
Results are in `docs/benchmarks.md`, section "PL1".

## MC1: throughput under a memory cap

`mc1_run.sh LABEL MEM_GIB [VAR=val ...]` starts blowfish in a cgroup of `MEM_GIB` (cold disk cache), runs a warm-up pass, the
latency and throughput parts, and a result digest (`digest.py`), and keeps the metrics, `memory.stat`, and `smaps_rollup` of
each phase in `~/results/mc1/LABEL/`. It reads `~/.pl_env` (`PL_BUCKET`, `PL_PREFIX`, `BLOWFISH_SINGLE_WRITER=true`); wait 35
seconds between runs, because single-writer mode keeps its lease for 30. Results are in `docs/benchmarks.md`, "Round MC1".

## MC1b: the compiled tier beside BM25 and hybrid under a memory cap

`mc1b_hybrid.sh LABEL MEM_GIB` starts blowfish (`BF_BIN` picks the binary) in a cgroup of `MEM_GIB` on the NB2 store (`title` and
`text` full-text plus `vector`, loaded with `bench/hybrid/load.py`), runs `bench/hybrid/measure.py` for the `bm25` and `hybrid`
shapes (400 latency and 1,000 throughput queries, 16 clients, ids only), and keeps `memory.events` and the cgroup's `memory.stat`.
A server killed for memory shows up as a refused connection and an empty `memory.stat`; check `journalctl -k` for the kill.
The vector bars use `mc1_run.sh` on the same store. Results are in `docs/benchmarks.md`, "Round MC1b".

## MC1d: the memory-cap branch after the MC1c fixes

`mc1_run.sh` writes under `~/results/${MC_ROUND:-mc1}`. `mc1d_hybrid.sh LABEL MEM_GIB` is `mc1b_hybrid.sh` with results in `~/results/mc1d`.
`mc1d_tierfirst.sh LABEL MEM_GIB` warms the vector tier, then starts the hybrid load without a restart, sampling the cgroup and the tier counters
(`blowfish_warm_tier_builds_total`) every 2 seconds. `mc1d_twons.sh LABEL MEM_GIB` queries two namespaces (`nq` and `nq2`, loaded separately:
a copy of the objects shares the first namespace's tier) at once. Results are in `docs/benchmarks.md`, "Round MC1d".
