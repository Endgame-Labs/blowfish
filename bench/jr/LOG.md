# JR1 log: Jev reranking on blowfish versus turbopuffer's rerankers (pilot, 2026-12-08)

## Scoreboard (official test splits, nDCG@10, run once each with the frozen config)

| Benchmark | Queries | First stage only (dense, top 100) | blowfish + Jev (v4) | turbopuffer best (zerank-2) | Result |
|---|---|---|---|---|---|
| BEIR SciFact | 300 | 0.7887 | **0.8238** | 0.8027 | **Win** (+0.021, paired bootstrap 95% CI +0.001 to +0.041) |
| BEIR NFCorpus | 323 | 0.4094 | **0.4407** | 0.4370 | **Win by 0.004, not significant** (95% CI -0.009 to +0.017) |

Both sides rerank the same 100 candidates per query. The first stage is one dense run on a local blowfish
(Qwen3-Embedding-8B at 1,024 dimensions, cosine), so first-stage-only is identical for both sides. Recall@100 of the
candidates: SciFact 0.973, NFCorpus 0.378 (NFCorpus has many relevant documents per query, which caps nDCG@10).

Only two benchmarks were run; this is a pilot, so it does not meet the 10-benchmark goal. Jev won both on point
estimate, and one of the two clearly.

## Latency and cost per query (test run, one query at a time, the full rerank call over 100 candidates)

| Side | SciFact p50 / p90 | NFCorpus p50 / p90 | Tokens per query | Cost per query |
|---|---|---|---|---|
| blowfish + Jev (local server, Jev through the integration) | 203 / 1,172 ms | 191 / 1,170 ms | 41,800 / 43,400 (about 420 and 430 per pair, batched) | $0.0042 / $0.0043 at an **assumed** $0.10 per M tokens |
| turbopuffer zerank-2 (through the integration) | 511 / 660 ms | 542 / 582 ms | about 40,700 / 41,100 (estimated) | $0.0010 / $0.0010 at its list price of $0.025 per M tokens |

- Jev's p90 is 5 to 6 times its p50: some queries take a slow batch (the p50 was 350 to 480 ms at concurrency 4 in dev).
  I did not investigate the tail.
- turbopuffer reports no rerank tokens (its `billing` is bytes queried and returned), so its tokens are my estimate: the
  query once per candidate plus the document, at 4 bytes per token, as its docs describe.
- Jev's price is unknown. At $0.10 per M tokens it costs about 4 times zerank-2 per query. It breaks even at
  $0.024 per M tokens.

## Frozen config (chosen on dev only)

- **First stage:** dense ANN, depth 100, cosine, Qwen3-Embedding-8B (`accounts/fireworks/models/qwen3-embedding-8b`,
  1,024-dimension truncation, renormalized), queries prefixed with the Qwen3 retrieval instruction. Chosen over BM25
  and RRF hybrid on dev (mean of the two dev sets):

  | Dev set (100 queries, seed 1) | dense nDCG / recall@100 | BM25 | RRF hybrid |
  |---|---|---|---|
  | SciFact `train` | 0.7537 / 0.990 | 0.6688 / 0.870 | 0.7018 / 0.970 |
  | NFCorpus `dev` | 0.3938 / 0.399 | 0.2337 / 0.177 | 0.3573 / 0.373 |

- **Jev:** `jev-latest` through the new `jev` provider, prompt **v4**, batch size derived from `max_input_tokens` (8,192
  default; no cap). Four prompt variants tried, all on dev (tuning used the 100-query dev samples):

  | Variant (question asked about each candidate) | SciFact train | NFCorpus dev |
  |---|---|---|
  | v1 "Is this document relevant to the query?" | 0.8182 | 0.4166 |
  | v2 "Does this document contain information that answers the query?" | 0.8064 | 0.4093 |
  | v3 "Would a careful reader judge this document a helpful, on-topic result for the query, one that directly addresses what the query asks?" | 0.8082 | 0.4287 |
  | **v4** "Does this passage address the specific topic, entities, and information need of the query?" | **0.8233** | **0.4317** |

  Batch size on v4 (cap on candidates per request; the derived default packs about 13 candidates per request):

  | Cap | SciFact train | NFCorpus dev | Dev p50 (SciFact) |
  |---|---|---|---|
  | 5 | 0.8081 | 0.4273 | 913 ms |
  | 10 | 0.8146 | 0.4238 | 478 ms |
  | 20 (not binding, equals derived) | 0.8137 | 0.4297 | 377 ms |
  | derived, no cap | 0.8233 | 0.4317 | 348 ms |

  (Caps of 20 were not exactly the derived run on SciFact because Jev's scores are not bit-stable between runs; the
  gap of 0.0096 between two runs of the same batching on the same queries is a measure of run-to-run noise at 100 queries.
  The dev differences between prompts are therefore small, and v4 was chosen for the best mean.)

- **Opponent selection (dev, same dense candidates):**

  | turbopuffer model | SciFact train | NFCorpus dev | Dev p50 (SciFact) | List price per M tokens |
  |---|---|---|---|---|
  | cohere/rerank-v3.5 | 0.7275 | 0.3463 | 659 ms | $0.10 |
  | voyage/rerank-3 | 0.7901 | 0.4102 | 232 ms | $0.05 |
  | voyage/rerank-3-lite | 0.7525 | 0.3891 | 204 ms | $0.02 |
  | **zeroentropy/zerank-2** | **0.7966** | **0.4169** | 524 ms | $0.025 |

  zerank-2 was the best on both dev sets, so it ran on test. `typesafe/jev-1.13.0` is not enabled for this turbopuffer
  organization (HTTP 400), so there is no Jev-on-turbopuffer side column.
- **Candidate text:** `title\nbody`, the same string on every side. turbopuffer's `text` attribute is `filterable: false`
  (its 4 KiB filterable limit rejects long documents otherwise).
- **Request (both servers):** `rank_by ["id","asc"]`, `filters ["id","In",<100 ids>]`, `top_k 100`,
  `include_attributes ["text"]`, `rerank_by {model, attribute: "text", query}`.
- **Seeds and versions:** dev sample seed 1 (100 queries, sorted). blowfish at the release binary built from this branch
  (base v0.1.158 plus the `jev` provider). `jev-latest` on 2026-12-08. Every run's config, git revision, and date are in
  [configs.jsonl](configs.jsonl).

## Spend (running tally, whole round)

| Item | Amount | Cap |
|---|---|---|
| Jev | 86.4 M input tokens, **$8.64** at the assumed $0.10 per M (dev tuning 59.9 M, test 26.6 M) | $10 |
| turbopuffer | about $2.2 estimated at list price (dev 1.6, test 0.6), plus uploads and queries at their usual rates | $15 |
| Fireworks embeddings | 3.1 M corpus and 0.13 M query tokens, **$0.31** at an assumed $0.10 per M | $5 |

## Observations and gaps

- The Jev provider batches about 13 candidates per request and needs about 420 tokens per pair on these corpora (the
  fixed prompt is small; documents dominate).
- blowfish's `performance` does not report rerank tokens (only `rerank_ms`), so tokens came from a logging proxy
  (`jevproxy.py`). A `rerank_tokens` field in `bf-engine`'s `ModelStats` would remove it (outside this round's scope).
- Cohere v3.5 scored below the first stage on SciFact dev (0.7275 against 0.7537). Cohere's context on turbopuffer is 4,096
  tokens; I did not check whether truncation explains it.
- Two datasets cannot show a pattern. The NFCorpus margin is inside the noise. The full scoreboard needs many more benchmarks,
  and a published Jev price.
