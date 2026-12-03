# Hybrid search benchmark: BM25 plus vector with RRF (round NB2)

How good and how fast is hybrid retrieval inside one engine, and how does it compare with the alternatives? Data is
BEIR NQ: 2,681,468 passages (`title`, `text`, and a Cohere embed-english-v3 vector, 1,024 dimensions, f16), 3,452 test
queries (text and vector), and their qrels. The data comes from `../nq/` (`download.sh`, `prepare.py`).

Query shapes, each at limit 10 unless noted:

- **bm25:** BM25 over `title` and `text`.
- **vector:** cosine ANN.
- **hybrid:** BM25 and vector, 50 candidates from each, fused with RRF (k = 60). blowfish and turbopuffer take it as
  one `multi_query` request with `rerank_by` RRF; the other engines use their own native hybrid.
- **boost:** BM25 plus `0.05 * popularity` (`popularity` is a deterministic uint in 0..99: `((row * 2654435761) mod 2^32) mod 100`).
  Only engines that can express it.

Metrics: nDCG@10 and recall@100 against the qrels (all queries; one quality pass at limit 100, whose first ten rows are
the limit-10 answer; hybrid takes 50 candidates per leg, and a second pass with 100 per leg gives its recall@100),
1-client p50 and p90 (one warm-up pass over the first 1,000 queries, then those 1,000 timed by the client), q/s at 16
client processes (2,000 queries, bodies encoded before the clock starts, one warm-up pass discarded), and peak RSS of
the engine's processes. Each is run returning `id` only, and again returning `title` and `text`.

```sh
D=../../.scratch/nq-data
uv sync --group others
uv run python load.py $D --url http://127.0.0.1:18200 --ns nq                 # blowfish or turbopuffer (--api-key)
uv run python load_qdrant.py $D | load_opensearch.py $D | load_paradedb.py $D | load_lance.py $D DB
uv run python measure.py $D --engine blowfish --url http://127.0.0.1:18200 --ns nq --tag blowfish \
    --rss-cgroup /sys/fs/cgroup/system.slice/UNIT.scope --out results.jsonl
```

`--subset N` (loaders) loads the first N rows plus every qrel-judged row, and `--rows-label` tags the result; use it
when an engine cannot take the whole corpus (hosted turbopuffer, for cost). Engines run one at a time on one
m7gd.2xlarge, pinned to CPUs 0 to 5 with a 24 GiB cap, and the clients on CPUs 6 and 7. Hosted turbopuffer is reached
from another machine and reports the server time too. Results are JSON lines, in `docs/benchmarks.md`.
