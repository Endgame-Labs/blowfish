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

## PL2: blowfish re-measured on v0.1.125

Same box type and rules as PL1. Only blowfish ran, so the other engines' numbers are PL1's, NB1's, NB2's, and NB3's.

| Engine | Version | Where it runs | Settings |
| --- | --- | --- | --- |
| blowfish | v0.1.125 (main at `1abbad2`), release build, `target-cpu=neoverse-v1` | native, in a systemd scope, CPUs 0 to 5, 24 GiB (4, 8, and 16 GiB for the cap rows) | Defaults (`multi_writer`). S3 bucket in the same region, local NVMe disk cache. `BLOWFISH_ANN_NPROBE` 48, 96, and 256 set the recall the warm graph is calibrated to match |

Scripts (each runs on the box, after `ec2_setup.sh` and a release build; on Ubuntu 24.04 the link needs clang 19's builtins:
`RUSTFLAGS="-C target-cpu=neoverse-v1 -C link-arg=/usr/lib/llvm-19/lib/clang/19/lib/linux/libclang_rt.builtins-aarch64.a"`, from `libclang-rt-19-dev`):

- `pl2_nq.sh ivf` and `pl2_nq.sh graph [NPROBE]`: the NQ rows (IVF, and a server heated until the warm graph is usable). Set `NQ_CONSISTENCY=eventual` for `bench/nq/measure.py`.
- `pl2_nb1.sh load|measure`: NB1's filters, eventual and strong, graph on after the six-filter heat. It needs `truth_all.py` run once first.
- `pl2_bm25.sh`: MS MARCO 1M BM25, strong and eventual (`BM25_CONSISTENCY`). `pl2_hybrid.sh load|measure`: NB2's shapes (`HYB_CONSISTENCY`).
- `pl2_nb3.sh`: NB3's paced run. `pl2_caps.sh`: the memory-cap rows. `pl2_perf.sh bm25|hybrid`: a perf profile. `wait_idle.sh`: waits for indexing and reclustering to finish.
- Upsert: `run_upsert.sh blowfish`, unchanged from PL1.

Results are in `bench/players/results/pl2/` and in `docs/benchmarks.md`, section "Round PL2".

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

## MX1: a warm scan beside a fixed-rate cold stream

`mx1_drive.py DATA --url U --seconds 40 --cold-rate R` runs 16 closed-loop clients on `bucket < 50` (namespace `nb1`) and an open-loop
cold stream at R requests a second on a second namespace (`cold`, the same rows, behind a small cache so it misses to S3). It prints
warm q/s and p50/p90/p99, cold p50/p90/p99, the mean `blowfish_query_permits_held` gauges, and per-request answer digests for paired
comparison. Run it from `bench/filtered` with `uv run python -I ../players/mx1_drive.py ...`. `mx_serve.sh` starts an arm.
Results are in `docs/benchmarks.md`, "Round MX1".

## PL3: the gap table re-measured against Qdrant on one box

Same box type and rules as PL1 and PL2, with a 60 GB root volume beside the instance-store NVMe (`ec2_setup.sh` now picks the
unmounted NVMe disk, because the instance store is `nvme0n1` on some boots). blowfish and Qdrant 1.20.0 ran on the same instance, one at a time.
Scripts: `pl3_hybrid.sh load|measure` (set `REP=r2` for a repeat file), `pl3_nq.sh graph 48|96` (on the hybrid store, which holds the same
vectors beside the text), `pl3_caps.sh`, `pl3_nb1.sh load|measure`, and `pl3_perf.sh bm25|hybrid` (all blowfish, copies of the PL2 scripts with
the results renamed); `pl3_qdrant.sh load|hybrid|vector`, `pl3_caps_qdrant.sh`, and `pl3_nb1_qdrant.sh` (Qdrant); `pl3_report.py DIR` (tables from
the result files, median of the runs). `bench/nq/measure.py` takes `QDRANT_VECTOR_NAME=dense` to query the hybrid loader's collection.
Results are in `docs/benchmarks.md`, section "Round PL3".

## RG1: is warm hybrid at 16 clients slower on main than on v0.1.156?

`rg1_arm.sh NAME TAG` starts a fresh server of `~/bin/blowfish-NAME` on the NB2 hybrid store (warm disk cache, `rs2_arm.sh`'s cgroup
and pinning), then runs `rg1_drive.py` twice: **during** (heat pass, then measure while the graph builds) and **steady** (wait until
a graph is usable, none is building, and the reserved gauge holds for 30 s, then measure). Each pass gives 1-client latency and
16-client q/s, id-only and hydrated, with the server's CPU, cycles, and instructions per query (`perf stat -p`). Wait 40 s between
arms. `rg1_report.py rg1.jsonl` prints the paired tables. `rg1_sat.sh NAME TAG` (`SAT_MAX` seconds) is the continuous-saturation arm:
16 clients with no gaps from the first query. Results are in `docs/benchmarks.md`, "Round RG1".
