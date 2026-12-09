# bench/jr: Jev reranking on blowfish versus turbopuffer's hosted rerankers

Measures the same first-stage candidates reranked two ways: by blowfish's `rerank_by` with the `jev`
provider (TypeSafe System One), and by turbopuffer's hosted rerankers. Only the reranker differs. Results
and every config are in [LOG.md](LOG.md).

## Method

1. **Data:** BEIR datasets from the official zips (corpus, queries, qrels). Document text is `title\nbody`, and
   every system sees exactly that string.
2. **First stage:** embed with one open model (Qwen3-Embedding-8B through Fireworks, 1,024 dimensions, queries with the
   Qwen3 retrieval instruction), load a local blowfish namespace, and take the top 100 from dense ANN, BM25, or an RRF
   (k = 60) hybrid. The mode is picked on **dev**, then fixed. The 100 ids per query are saved in order.
3. **Rerank, blowfish:** `rank_by: ["id", "asc"]`, `filters: ["id", "In", <the 100 ids>]`, `top_k: 100`,
   `include_attributes: ["text"]`, and `rerank_by: {model: "jev/<variant>", attribute: "text", query}`.
4. **Rerank, turbopuffer:** the union of candidate docs (`id` and `text`, not filterable) is uploaded to
   `blowfish-oracle-jr-<dataset>`, and the identical request is sent with a turbopuffer model. The namespace is
   deleted in a `finally`, and the remaining `blowfish-oracle-jr-*` namespaces are listed afterward.
5. **Scoring:** `pytrec_eval` nDCG@10 and recall@100, BEIR settings (relevance 0 is non-relevant; Quora and ArguAna drop
   the query's own id).
6. **Splits:** tune on dev or train only (SciFact `train`, NFCorpus `dev`, a seeded 100-query sample), then run each
   official test split once per frozen config.

## Reproduce

```bash
cd bench/jr
export FIREWORKS_API_KEY=... TURBOPUFFER_API_KEY=... TYPESAFE_API_KEY=...   # never committed
# Defaults point at the public vendor hosts; override with JR_EMBED_URL, JR_TPUF_URL, JR_JEV_UPSTREAM.
# JR_JEV_USD_PER_MTOK sets the Jev price used for cost (0.10 until TypeSafe publishes one).
cargo build --release -p blowfish          # at the repo root
uv run python jr.py fetch scifact nfcorpus
uv run python jr.py embed scifact nfcorpus
uv run python jr.py serve                  # local blowfish on 18080 and a token-counting Jev proxy on 18081
uv run python jr.py firststage scifact --splits dev --limit 100
uv run python jr.py rerank-bf scifact --split dev --first-stage dense --variant v4
uv run python jr.py rerank-tpuf scifact --split dev --first-stage dense --models zeroentropy/zerank-2
```

`serve` records its PIDs in `.scratch/jr1/server/*.pid`: stop both with `kill $(cat ...)`. Data and runs live in
`.scratch/jr1/` (override with `JR_WORK`) and are not committed. Every run appends its config, git revision, and
date to `configs.jsonl`.

## Notes

- blowfish's response does not report rerank tokens, so the Jev provider points at `jevproxy.py`, which forwards to
  Jev and logs `usage.input_tokens` per request.
- turbopuffer reports no rerank tokens either (its `billing` is bytes queried and returned), so its cost is estimated
  from the pairs sent at 4 bytes per token and its list price per model.
- `typesafe/jev-1.13.0` is not enabled for this turbopuffer organization, so it is not a side column.
