# NB1: filtered vector search across selectivity

How recall and speed hold up as a metadata filter narrows a 1M-vector corpus from 50 percent of rows to 0.1 percent,
including a filter correlated with the vectors. Results are in [docs/benchmarks.md](../../docs/benchmarks.md), section "NB1".

**Data.** 1,000,000 rows: the first 200,000 of each of en, de, fr, es, and ru from Hugging Face
`CohereLabs/wikipedia-2023-11-embed-multilingual-v3` (1,024-d, stored as f16, cosine). Attributes: `lang` (20 percent
each, correlated with the vectors), `len_bucket` (the text-length percentile, 0 to 99), `bucket` (crc32 of the article id
mod 1,000, uncorrelated), and `article`. 500 held-out queries: 100 per language, from a shard whose articles are not in
the corpus. The exact filtered top-10 truth for each filter is computed by brute force over the f16 vectors.

**Filters:** `len_bucket < 50` (50 percent), `lang = de` (20 percent), `bucket < 50` (5.1 percent), `bucket < 10`
(1.1 percent), `bucket = 7` (0.1 percent), and `lang = de AND bucket < 50` (1.03 percent).

```sh
uv sync --group others
./download.sh DATA                         # about 5.5 GB; set HF_ENDPOINT to use a mirror
uv run python prepare.py DATA              # corpus.f16, attrs.npz, queries.npy, truth_<filter>.npy (a few minutes)
uv run --group others python load.py ENGINE DATA --url ... [--namespace nb1] [--dsn ...] [--uri ...] [--bucket ...]
uv run --group others python measure.py ENGINE DATA --tag T --url ... --knobs "a;b;c" --mode sweep|full|cold
python report.py results.jsonl             # markdown tables
```

Engines: `blowfish`, `turbopuffer`, `qdrant`, `opensearch`, `paradedb`, `lancedb`, and `s3vectors`. `engines.py` holds each
engine's filter syntax and query adapter; `load.py` holds its loader and index settings. `measure.py` has three modes
(see its docstring): `sweep` (recall for every knob, then latency and throughput at the cheapest knob that reaches 0.95
and 0.99), `full` (all three at each knob), and `cold` (first 50 queries of a fresh process, with bytes received).

On the EC2 box (m7gd.2xlarge, Amazon Linux 2023, arm64, local NVMe), engines run one at a time pinned to CPUs 0 to 5 with
a 24 GiB cap, and the load generators on CPUs 6 and 7: `serve_blowfish.sh` and `run_blowfish.sh` (nprobe sweep),
`run_cold.sh` (both need `NB1_BUCKET`; cold from S3 for blowfish and LanceDB), `engine.sh` and `run_engine.sh` (Qdrant, OpenSearch, and ParadeDB in
Docker). Throughput is 2,000 queries over 16 clients (processes, one keep-alive connection each; threads for LanceDB, which
runs in-process). Latency is the 500 queries one at a time after the recall pass has warmed the engine. Every engine
returns only ids.

Hosted turbopuffer needs `TURBOPUFFER_API_KEY` (and optionally `TURBOPUFFER_URL`), or `--url` to a proxy that adds the key.
S3 Vectors needs `--bucket` and AWS credentials; the loader creates the vector bucket and index.

**Round F2 additions.** `heat.py` sends a steady query load (`--filter none|mix|<name>`) and polls the server's status until the warm graph is usable; it
shows how long a new user waits for the fast path. `truth_all.py` writes `truth_all.npy` (the exact unfiltered top 10), and `measure.py ... --filters all`
measures unfiltered queries. Set `NB1_CONSISTENCY=eventual` to leave the per-query storage check out of a blowfish measurement.

**Round F3 additions.** `f3_measure.sh TAG [FILTER]` measures one NB1 filter (or `all`, unfiltered) against the running server on the EC2 box and appends to `results-f3.jsonl`-style output
(set `NB1_CONSISTENCY=eventual`). The F3 sweeps (screen size, beam multiplier, scan cost ratio) ran on a feature-gated tuning build, commit ef6bcae; the next commit removes it.
