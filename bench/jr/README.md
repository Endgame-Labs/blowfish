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
export FIREWORKS_API_KEY=... TURBOPUFFER_API_KEY=... TYPESAFE_API_KEY=...   # never committed; the Jev key is read by the server
# Defaults point at the public vendor hosts; override with JR_EMBED_URL, JR_TPUF_URL, JR_JEV_UPSTREAM.
# JR_JEV_USD_PER_MTOK sets the Jev price used for cost (0.10 until TypeSafe publishes one).
cargo build --release -p blowfish          # at the repo root
uv run python jr.py fetch scifact nfcorpus fiqa
uv run python jr.py embed scifact nfcorpus fiqa
uv run python jr.py serve                  # local blowfish on 18080 with the jev models
uv run python jr.py firststage scifact --splits dev --limit 100
uv run python jr.py rerank-bf scifact --split dev --first-stage dense --variant s1 --depth 50
uv run python jr.py rerank-tpuf scifact --split dev --first-stage dense --depth 50 --models zeroentropy/zerank-2
uv run python scoreboard.py scifact        # test runs: paired bootstrap against the dev-chosen opponent
```

`serve` records its PID in `.scratch/jr2/server/bf.pid`: stop it with `kill $(cat ...)`. Data and runs live in
`.scratch/jr2/` (override with `JR_WORK`) and are not committed. Every run appends its config, git revision, and
date to `configs.jsonl`.

## JR3: ranking resolution and fusion

`jr3.py collect` asks Jev directly (the same packing as the provider) and caches every raw answer per candidate under
`.scratch/jr3/jev/`: `s1` is JR2's prompt, `g4` and `c4` are graded questions (TREC-style 0 to 3 as a `score` and a
`choice`), and `m3` is three yes/no strictness levels. `fuse.py` scores any extractor and fusion form offline from that
cache (no spend), `scoreboard3.py [plain|inst]` runs the test scoreboard with paired bootstraps, and `verify.py` runs
the shipped provider (an ANN `rerank_by` query) and checks it against the offline numbers. `jr.py rerank-tpuf` now
saves each reranker's scores (`*.scores.json`), so the same fusion is applied to turbopuffer's output offline.

## Notes

- blowfish reports the rerank tokens itself (`performance.reranking_tokens`, the field turbopuffer uses), and the harness sums
  them; JR1 needed a logging proxy before that field existed. (That proxy's one-second p90 tail was its own listen backlog.)
- turbopuffer reports its own rerank tokens in `performance.reranking_tokens` too. Runs made before the harness read it have an
  estimate (4 bytes per token); `jr.py tpuf-tokens` measures the real count on a sample.
- `typesafe/jev-1.13.0` is not enabled for this turbopuffer organization, so it is not a side column.
- A candidate with no text cannot be reranked by voyage (HTTP 502 for the request), so both sides rerank the non-empty candidates
  and put the empty ones last.
- Splits with no dev set (ArguAna, SCIDOCS, TREC-COVID, Touché) refuse to run as `--split dev`: nothing is tuned on a test split.
- Touché has BM25 candidates only (its corpus is too large to embed within the cap): `firststage` falls back to BM25 when a dataset has no embeddings.

## JR4: big corpora, BRIGHT, and CQADupStack

`JR_WORK` points the harness at `.scratch/jr4`, `JR_JEV_UPSTREAM` and `JR_TPUF_URL` at a keyless credential proxy if you have one (otherwise the public hosts, with keys from the environment).
`jr.py fetch` downloads the BEIR zips, `big.py prep-msmarco` builds the TREC-DL 2019 and 2020 sets, `bright.py` and `cqa.py` write the 12 BRIGHT subsets and 12 CQADupStack forums in BEIR layout
(`uv run --with pyarrow python bright.py`). `big.py ingest|stage|drop` streams a corpus into the local blowfish (line numbers as ids, since BEIR ids can pass the 64-byte limit), saves BM25 top 100 per query and the
candidates' texts (so the harness never loads a big corpus). `run_ds.sh <dataset> "<E5 task>" <has_dev>` does the dev opponent choice (`choose.py`), Jev collection, and the opponent's test run; `scoreboard4.py`
and `scoreboard_multi.py bright|cqa` print the rows with paired bootstraps; `verify4.py` runs the shipped provider on a sample.
