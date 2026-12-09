# JR log: Jev reranking on blowfish versus turbopuffer's rerankers

JR2 (2026-12-09) is first and is the current result. The JR1 pilot (2026-12-08) is kept below for history: its config
(prompt v4, candidate depth 100) was replaced on dev, so none of its numbers belong in the JR2 scoreboard.

# JR2

## Scoreboard (official test splits, nDCG@10, every test set run once with the one frozen config)

Frozen config: Jev (`jev-latest`, which was `jev-1.14.0` on 2026-12-09), prompt **s1**, candidate depth **50**, derived batching
(8,192-token context, no cap). Candidates: dense top 50 from Qwen3-Embedding-8B, the same ids on both sides.
Touché has BM25 candidates (see the notes). "Opponent" is the turbopuffer model that won that benchmark's dev split, or
the best mean over all dev splits when the benchmark has none (**voyage/rerank-3**). The paired bootstrap has 10,000
resamples over queries.

| Benchmark | Queries | First stage | blowfish + Jev | Opponent | Opponent nDCG@10 | Jev minus opponent (95% CI) | Result |
|---|---|---|---|---|---|---|---|
| SciFact | 300 | 0.7887 | 0.8146 | zerank-2 (dev) | 0.7997 | +0.015 (-0.006 to +0.036) | Lead (not significant) |
| NFCorpus | 323 | 0.4094 | 0.4384 | zerank-2 (dev) | 0.4360 | +0.002 (-0.010 to +0.015) | Lead (not significant) |
| FiQA-2018 | 648 | 0.6071 | 0.5336 | voyage-3 (dev) | 0.6393 | -0.106 (-0.124 to -0.087) | **Loss** |
| ArguAna | 1,406 | 0.7348 | 0.4298 | voyage-3 (best dev mean) | 0.6808 | -0.251 (-0.267 to -0.236) | **Loss** |
| SCIDOCS | 1,000 | 0.2715 | 0.2427 | voyage-3 (best dev mean) | 0.2415 | +0.001 (-0.007 to +0.009) | Lead (not significant) |
| TREC-COVID | 50 | 0.9062 | 0.8856 | voyage-3 (best dev mean) | 0.9056 | -0.020 (-0.046 to +0.006) | Behind (not significant) |
| Touché-2020 (v2) | 49 | 0.3686 (BM25) | 0.3160 | voyage-3 (best dev mean) | 0.3490 | -0.033 (-0.088 to +0.021) | Behind (not significant) |
| Quora | 10,000 | 0.8721 | 0.8202 | cohere v3.5 (dev) | 0.8719 | -0.052 (-0.056 to -0.047) | **Loss** |

**Wins in the sense of the scoring rule (CI excludes 0): none.** Three leads are point estimates only (SciFact, NFCorpus,
SCIDOCS), three losses are clear (FiQA, ArguAna, Quora), and two are behind with CIs that include 0 (TREC-COVID, Touché). This is far from 10 wins.
Jev beat its own first stage on SciFact (+0.026, CI +0.001 to +0.051) and NFCorpus (+0.029, CI +0.014 to +0.044) and lost to it
on FiQA (-0.074), ArguAna (-0.305), SCIDOCS (-0.029), TREC-COVID, Touché, and Quora. The first stage here is strong
(Qwen3-Embedding-8B), which leaves a reranker little to add.

JR1's frozen config (prompt v4, depth 100) had a significant SciFact win (0.8238 against 0.8027, CI +0.001 to +0.041). It is not
in the table: depth 50 and prompt s1 were chosen on dev for tokens, and on the SciFact test split they scored 0.8146.

### Both opponents on test (so a different dev choice would not change the read)

| Benchmark | zerank-2 | voyage-3 | cohere v3.5 | Jev minus zerank-2 (95% CI) | Jev minus voyage-3 (95% CI) |
|---|---|---|---|---|---|
| SciFact | 0.7997 | 0.8053 | n/a | +0.015 (-0.006 to +0.036) | +0.009 (-0.012 to +0.031) |
| NFCorpus | 0.4360 | 0.4304 | n/a | +0.002 (-0.010 to +0.015) | +0.008 (-0.004 to +0.021) |
| FiQA | 0.5210 | 0.6393 | n/a | +0.013 (-0.004 to +0.029) | -0.106 (-0.124 to -0.087) |
| ArguAna | 0.4520 | 0.6808 | n/a | -0.022 (-0.038 to -0.006) | -0.251 (-0.267 to -0.236) |
| SCIDOCS | 0.2253 | 0.2415 | n/a | **+0.017 (+0.010 to +0.025)** | +0.001 (-0.007 to +0.009) |
| TREC-COVID | 0.8938 | 0.9056 | n/a | -0.008 (-0.039 to +0.018) | -0.020 (-0.046 to +0.006) |
| Touché | 0.3982 | 0.3490 | n/a | -0.082 (-0.125 to -0.040) | -0.033 (-0.088 to +0.021) |
| Quora | not run | 0.8822 | 0.8719 | n/a | -0.062 (-0.066 to -0.058) |

Against zerank-2, Jev is significantly ahead on SCIDOCS only. zerank-2 was the dev opponent on SciFact and NFCorpus only, and it
lost to voyage-3 on the other dev splits, so that SCIDOCS row is not a win under the rule.

## Frozen config and how it was chosen (dev only)

Dev sets: SciFact `train`, NFCorpus `dev`, and FiQA `dev` (100 queries each, seed 1), plus Quora `dev` for the opponent. No test
split was read before the config was frozen. The old SciFact and NFCorpus tests were re-run with the new config, which the
brief allows because the config was chosen on dev.

**First stage:** dense won again on FiQA dev (dense 0.5659 / recall@100 0.840; BM25 0.2199 / 0.483; RRF hybrid 0.4315 / 0.814)
and on Quora dev (dense 0.8594 / 0.990; BM25 0.7500 / 0.956; hybrid 0.8467 / 1.000), as on the JR1 dev sets. Dense is used for every
benchmark that has embeddings. (Quora dev, informational: Jev with the frozen config 0.8392 against a first stage of 0.8594.) **Touché is BM25 only:** its 382,545 documents are 164 M tokens, about $16 to embed, which
alone passes the $10 embedding cap, and it has no dev split to pick a mode on. The BEIR paper also found BM25 ahead of dense retrievers on it. Both rerankers see the same BM25 top 50.

**Jev settings tried on dev** (nDCG@10; mean is over the three sets; tokens are per query on SciFact train):

| Prompt, depth, context | SciFact train | NFCorpus dev | FiQA dev | Mean | Tokens |
|---|---|---|---|---|---|
| first stage only | 0.7537 | 0.3938 | 0.5659 | 0.5711 | none |
| v4, 100 (JR1) | 0.8095 | 0.4266 | 0.5382 | 0.5914 | 41.1 k |
| v4, 50 | 0.8214 | 0.4279 | 0.5517 | 0.6003 | 20.6 k |
| v4, 30 | 0.8072 | 0.4107 | 0.5508 | 0.5896 | 12.4 k |
| v4, 20 | 0.8157 | 0.4099 | 0.5682 | 0.5979 | 8.4 k |
| s1 "Does this passage address the query?", 100 | 0.8051 | 0.4288 | 0.5412 | 0.5917 | 40.0 k |
| v4, 100, 32 k context | 0.8191 | 0.4222 | 0.5406 | 0.5940 | 39.6 k |
| v4, 50, 32 k context | 0.8159 | 0.4094 | 0.5458 | 0.5904 | 19.9 k |
| s1, 50, 32 k context | 0.8291 | 0.4210 | 0.5516 | 0.6006 | 19.4 k |
| **s1, 50 (frozen)** | 0.8141 | 0.4139 | 0.5794 | **0.6025** | 20.1 k |
| s2 "Relevant to the query?", 50 | 0.8143 | 0.4184 | 0.5502 | 0.5943 | 20.1 k |
| s3 "Is this passage a good answer to the query?", 50 | 0.7559 | 0.4090 | 0.5177 | 0.5609 | 20.3 k |
| s4 "Does this passage help answer the query?", 50 | 0.8250 | 0.4115 | 0.5414 | 0.5926 | 20.2 k |
| s5 "...answer the query, or contain information that is directly useful for answering it?", 50 | 0.8313 | 0.4191 | 0.5468 | 0.5991 | 20.7 k |

- **Depth.** Pooled over the 300 dev queries, depth 50 minus depth 100 is +0.009 (CI -0.007 to +0.024), depth 20 is +0.007
  (-0.011 to +0.023), and depth 30 is -0.002 (-0.017 to +0.013). No depth hurt on dev, so the tokens halve at 50 for free. I did not
  go below 50: NFCorpus has many relevant documents per query, and 20 and 30 were each the lowest on it.
- **Prompt.** A shorter question saves 3 to 5 percent of tokens and changed nothing beyond noise (s1 minus v4 at depth 100: +0.0003,
  CI -0.011 to +0.012). The prompts that ask for "an answer" (s3, s4) were not better, including on FiQA. s1 had the best mean, so it
  is frozen. Nine prompts (v1 to v4, s1 to s5) have now been tried on dev in two rounds.
- **Batching.** A 32 k context packs 3 times more candidates per request (about 107 to 119 requests per 100 queries at depth 50,
  against about 415) and does not change quality or tokens: the fixed 286 tokens a request is under 2 percent of 400 tokens a pair
  once about 13 candidates share a request. It cuts the dev p50 at concurrency 4 from 375 to 249 ms at depth 100, but at depth 50
  the p50 was the same (209 against 219 ms). Not adopted: no gain worth a larger default.
- **Where the tokens are.** About 400 tokens a pair, nearly all of it the document; the prompt is under 15 percent. Only depth
  and truncating documents move the total, and truncating documents is a quality risk I did not test.
- **Run-to-run noise.** The same config on the same 100 queries differed by up to 0.002 (v4, 50: 0.8214 then 0.8202 on SciFact,
  0.4279 then 0.4260 on NFCorpus). A 0.01 difference on one 100-query dev set is noise.

**Opponent selection on dev (turbopuffer, depth 50, same candidates):**

| Model | SciFact train | NFCorpus dev | FiQA dev | Mean | Quora dev | List price per M tokens |
|---|---|---|---|---|---|---|
| cohere/rerank-v3.5 | 0.7216 | 0.3494 | 0.5616 | 0.5442 | **0.8922** | $0.10 |
| **voyage/rerank-3** | 0.7887 | 0.4126 | **0.6707** | **0.6240** | 0.8873 | $0.05 |
| voyage/rerank-3-lite | 0.7517 | 0.3920 | 0.6532 | 0.5990 | 0.8789 | $0.02 |
| zeroentropy/zerank-2 | **0.7962** | **0.4152** | 0.5474 | 0.5863 | 0.6873 | $0.025 |
| zerank-2 at depth 100 | 0.7966 | 0.4169 | 0.5402 | 0.5846 | not run | $0.025 |

So the opponent is zerank-2 on SciFact and NFCorpus, voyage-3 on FiQA, cohere v3.5 on Quora, and voyage-3 on the four benchmarks
with no dev split (it has the best mean). Depth 100 did not help zerank-2 on dev (0.5846 against 0.5863), so giving the opponent
50 candidates does not handicap it. JR1 picked zerank-2 from the first two dev sets alone; FiQA dev changed the mean winner.
For Jev, the dev sets: FiQA dev 0.5794 (frozen config) against voyage-3's 0.6707 already showed where the test would land.

**Other fixed settings:** embedding `accounts/fireworks/models/qwen3-embedding-8b` at 1,024 dimensions, renormalized, queries
with the Qwen3 retrieval instruction; request `rank_by ["id","asc"]`, `filters ["id","In",<50 ids>]`, `top_k 50`,
`include_attributes ["text"]`, `rerank_by {model, attribute: "text", query}`; text is `title\nbody`; scoring is `pytrec_eval` with
BEIR settings (Quora and ArguAna drop the query's own id). Every query in the split with a relevant document counts, and a query
with no results counts as 0. Every run's config, git revision, and date are in `configs-jr2.jsonl` (JR1's are in `configs.jsonl`).

## Notes that change how to read the scoreboard

- **Empty documents (FiQA).** 38 FiQA test candidate slots (across all queries) have no text. voyage rejects an empty document with HTTP 502 for the whole
  request, which crashed the first turbopuffer FiQA run. The fix is symmetric: both sides rerank only the non-empty candidates, and
  the empty ones go last. The FiQA Jev test had already run once before the fix (0.5288, empty documents sent to Jev), so it ran
  twice, and the table has the second (0.5336). No other test set has an empty candidate (checked on all of them).
  One of the 648 FiQA test queries has an empty relevant document.
- **Latency percentiles** are one query at a time (Quora: concurrency 4 for Jev and 2 for turbopuffer, so its percentiles are
  not comparable and are not used). Jev p50 / p90 is 130 to 175 ms / 165 to 250 ms on every benchmark; zerank-2 is 230 to 380 ms
  / 270 to 560 ms, and voyage-3 is 171 to 202 ms / 207 to 259 ms. Jev's JR1 p90 of 1.17 s was a harness artifact (next section).
- **Spend** is in the table at the end.
- **First-stage and dev numbers** are comparable to JR1's: SciFact 0.7887 and NFCorpus 0.4094 test, identical to four digits.
- **Jev version drift.** `jev-latest` moved from `jev-1.13.0` (JR1) to `jev-1.14.0` between rounds. Dev numbers for JR1's v4
  at depth 100 (0.8095 SciFact against JR1's 0.8233) moved with it, so JR1 and JR2 numbers are not interchangeable.

## Jev's p90 tail (task 3): the harness, not the provider

JR1's one-at-a-time p90 was 1.17 s against a p50 of 0.2 s. Re-running SciFact dev at concurrency 1 reproduced it (p50 181 ms,
p90 1,123 ms), and showed where it is:

- `performance.rerank_ms` was 1,126 ms on the slow queries and about 125 ms on a typical one, and a query without `rerank_by`
  took 30 to 39 ms. So the time is in the rerank call.
- The logging proxy recorded every upstream Jev request at 248 ms or less (749 requests, p99 173 ms): none over 600 ms. The vendor
  has no slow tail.
- The 8 batches of a query go out at once, and the proxy was Python's `ThreadingHTTPServer`, whose listen backlog is 5. Dropped
  connections retry after one second. Setting the backlog to 256 took the same 100 queries from p50 / p90 181 / 1,123 ms to
  175 / 231 ms.

So the cause was the measuring proxy. The provider needed no change (and no setting). The final harness has no proxy: it
reads `performance.reranking_tokens` from blowfish (task 4). The reported JR1 Jev p90 should be read as about 230 ms.

## Rerank tokens in the response (task 4)

turbopuffer does report them: `performance.reranking_tokens` and `performance.reranking_ms` on a query with a model `rerank_by`
(for a two-document query, `reranking_tokens` was 6 and `reranking_ms` 68). JR1 missed it because it read only `billing`, which
is bytes. blowfish now reports both in the same place, with the same names (`rerank_ms` was renamed `reranking_ms`). On 6 queries
the response's `reranking_tokens` summed to 118,783, exactly the logging proxy's sum of Jev's `usage.input_tokens`, and a
SciFact dev run through the final harness reported 2,011,206 tokens, the same as the proxy run of the same config.

turbopuffer's real counts, 30 test queries per benchmark at depth 50 (mean tokens per query), against the 4-bytes-per-token
estimate used before and Jev's measured tokens at depth 50 in the test run:

| Benchmark | zerank-2 (real) | voyage-3 (real) | Estimate (JR1 method) | Jev (test run) |
|---|---|---|---|---|
| SciFact | 18,554 | 18,340 | 20,611 | 20,579 |
| NFCorpus | 18,307 | 18,136 | 20,312 | 21,089 |
| FiQA | 10,936 | 10,752 | 12,411 | 12,388 |
| ArguAna | 22,359 | 22,152 | 28,184 | 13,606 |
| SCIDOCS | 11,540 | 11,381 | 15,416 | 13,669 |
| TREC-COVID | 15,392 | 15,200 | 17,508 | 17,163 |

The estimate runs 10 to 35 percent high. Jev and turbopuffer use about the same tokens a query at the same depth (Jev is 10 to 15
percent higher on SciFact and NFCorpus, and lower on ArguAna, whose long queries turbopuffer repeats once per candidate and Jev sends
once per request). So Jev's JR1 cost of "about 4 times zerank-2" was depth 100 plus price: at depth 50 it uses half the tokens, and
the rest of the gap is the assumed $0.10 against $0.025 per M tokens.

## Cost per query at the assumed prices (test, depth 50)

| Benchmark | Jev tokens | Jev at $0.10 per M | zerank-2 at $0.025 | voyage-3 at $0.05 |
|---|---|---|---|---|
| SciFact | 20,579 | $0.0021 | $0.0005 | $0.0009 |
| NFCorpus | 21,089 | $0.0021 | $0.0005 | $0.0009 |
| FiQA | 12,388 | $0.0012 | $0.0003 | $0.0005 |
| ArguAna | 13,606 | $0.0014 | $0.0006 | $0.0011 |
| SCIDOCS | 13,669 | $0.0014 | $0.0003 | $0.0006 |
| TREC-COVID | 17,163 | $0.0017 | $0.0004 | $0.0008 |

Jev's price is still assumed. It would match zerank-2 at about $0.022 per M tokens and voyage-3 at about $0.045.

## Spend (this round)

| Item | Amount | Cap |
|---|---|---|
| Jev | 183.8 M input tokens, **$18.38** at the assumed $0.10 per M (dev tuning 96.1 M, test 87.7 M, including FiQA twice and Quora's 23.7 M) | $30 |
| turbopuffer | about **$9.0** at list prices (211 M tokens across dev and test, the real count where recorded and the estimate otherwise; the estimate runs 10 to 35 percent high), plus uploads and queries at their usual rates | $20 |
| Fireworks embeddings | 72.5 M tokens, **$7.25** at an assumed $0.10 per M (Quora 0.90, TREC-COVID 4.20, FiQA 1.03, SCIDOCS 0.59, ArguAna 0.23, SciFact 0.17, NFCorpus 0.14) | $10 |

No cap was reached. Touché was not embedded because its corpus alone (about $16) would have passed the embedding cap.

## Gaps and honest caveats

- No benchmark is a win under the scoring rule. Reaching more would take a better reranker for Jev's weak sets (argument retrieval and
  community question answering reward answers over topical relevance), or a weaker first stage. The Jev prompt is the one lever
  I tuned, on three dev sets, and it did not close FiQA on dev.
- ArguAna's -0.31 against the first stage is large. The task asks for the counter-argument to the query's argument. On the one
  query I looked at (8 candidates, a raw call), Jev scored the relevant counter-argument 0.63, sixth of eight, below five other
  arguments of the same debate (0.94, 0.81, 0.79, 0.72, and 0.64). A prompt aimed at "the opposing argument" would be tuned to the test set, which has no dev split, so I
  did not try one.
- Touché (49 queries) and TREC-COVID (50) are small, so their CIs are wide and include 0. Touché has no dense first stage.
- The turbopuffer side has one namespace per dataset (`blowfish-oracle-jr-*`), all deleted; none were left at the end.

# JR1 (history, superseded)

The pilot (2026-12-08), on dense top 100 with prompt v4:

| Benchmark | Queries | First stage | blowfish + Jev (v4, depth 100) | turbopuffer zerank-2 | Result |
|---|---|---|---|---|---|
| BEIR SciFact | 300 | 0.7887 | 0.8238 | 0.8027 | Win (+0.021, CI +0.001 to +0.041) |
| BEIR NFCorpus | 323 | 0.4094 | 0.4407 | 0.4370 | Lead (not significant; CI -0.009 to +0.017) |

JR1 chose zerank-2 from SciFact train and NFCorpus dev alone (cohere v3.5 0.7275 / 0.3463, voyage-3 0.7901 / 0.4102, voyage-3-lite
0.7525 / 0.3891, zerank-2 0.7966 / 0.4169, all at depth 100), and prompt v4 from four variants (v1 to v4: SciFact train 0.8182,
0.8064, 0.8082, 0.8233; NFCorpus dev 0.4166, 0.4093, 0.4287, 0.4317). Its latency (p50 / p90 203 / 1,172 ms Jev, 511 / 660 ms
zerank-2) and its "4 times the cost" read are corrected above. JR1's first-stage mode table (dense over BM25 and RRF hybrid) held in
JR2. JR1's spend was $8.64 of Jev tokens at the assumed price, $2.2 of turbopuffer (estimated), and $0.31 of embeddings.
