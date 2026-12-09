# JR log: Jev reranking on blowfish versus turbopuffer's rerankers

JR4 (2026-12-09) is first: ten more benchmarks, frozen Config B, 0 new wins. JR3 (2026-12-09) is the config that ships: Jev's score blended with the first stage (shipped), and a task-aware config. JR2 follows it. The JR1 pilot (2026-12-08) is kept below for history: its config
(prompt v4, candidate depth 100) was replaced on dev, so none of its numbers belong in the JR2 scoreboard.

# JR4 (2026-12-09)

JR4 adds ten benchmarks to the Jev scoreboard, all with the **frozen JR3 Config B, unchanged**: the shipped 50/50 blend with first-stage position, depth 50,
JR2's short yes/no prompt (s1), derived batching, and the published E5 task description in the query on both sides (`Instruct: ...\nQuery: ...`, verbatim from
`microsoft/unilm` `e5/utils.py`). Nothing was tuned on a test split. **Result: 0 wins against the raw opponent on all ten, so the total stays at 5 of 18.** Against the
same-fusion opponent, 3 of the ten are wins (NQ, DL20, CQADupStack). The goal of 10 wins was not reached; the reason is below, and it is not a matter of more benchmarks.

## What was run

- **First stage: BM25 on blowfish for every new benchmark** (all corpora are over 1M docs except BRIGHT and CQADupStack, which use it too, for one way of doing it). No embeddings were made, so Fireworks spend is **$0**.
  The corpus was streamed into a local blowfish (46K to 55K rows per second, 4.6M to 8.8M docs), indexed, and the top 100 per query saved; both sides get the identical top 50.
  Blowfish's own BM25 is weaker than BEIR's published Elasticsearch BM25 on the same sets (DBPedia 0.271 against 0.313, NQ 0.278 against 0.329, MS MARCO dev nDCG 0.219 against 0.228), so first-stage numbers here are blowfish's, not BEIR's.
- **Instruction per set** (E5): DBPedia "Given a query, retrieve relevant entity descriptions from DBPedia"; NQ "Given a question, retrieve Wikipedia passages that answer the question"; HotpotQA "Given a multi-hop question, retrieve documents that can help answer the question";
  FEVER "Given a claim, retrieve documents that support or refute the claim"; Climate-FEVER "Given a claim about climate change, retrieve documents that support or refute the claim"; CQADupStack "Given a question, retrieve detailed question descriptions from Stackexchange that are duplicates to the given question".
  **MS MARCO dev, DL19, DL20, and BRIGHT use E5's MS MARCO instruction** ("Given a web search query, retrieve relevant passages that answer the query"); BRIGHT has no published E5 instruction, so this is the generic fallback the brief names.
- **Opponent:** chosen on the benchmark's dev split where it has one (100 seeded queries, all four turbopuffer rerankers, with the instruction): DBPedia dev voyage-3 (0.478; zerank-2 0.470, voyage-3-lite 0.473, cohere 0.448), HotpotQA dev cohere v3.5 (0.780; voyage-3 0.778, voyage-3-lite 0.771, zerank-2 0.700),
  FEVER dev voyage-3-lite (0.756; cohere 0.755, voyage-3 0.754, zerank-2 0.739), MS MARCO a 100-query sample of its train queries (cohere 0.311; voyage-3 0.307). Where there is no dev split (NQ, Climate-FEVER, DL19, DL20, BRIGHT, CQADupStack) it is voyage-3, JR3's rule.
  Several dev gaps are inside the noise, but the rule is the rule.
- **Splits:** NQ, HotpotQA, FEVER, Climate-FEVER, and DBPedia test as in BEIR (their qrels and queries). **MS MARCO dev** is the 6,980 official dev queries (BEIR's `dev` qrels). **DL19** is BEIR's `msmarco` test qrels (43 judged queries), **DL20** is NIST's 2020 passage qrels with the track's queries (54 judged),
  both over the 8.8M passages, scored with the graded judgments. **BRIGHT** is the 12 subsets of `xlangai/BRIGHT` (1,384 queries, `gold_ids`, each query's `excluded_ids` removed from the ranking; the repo's data corrections of November 2026 were not applied), one score: the mean over subsets of each subset's mean nDCG@10.
  **CQADupStack** is BEIR's 12 forums (13,145 queries), one score: the mean over forums. For both, the bootstrap resamples queries within each subset and recomputes the mean of means.
- **Jev** is `jev-1.14.0` (the model name the API reported on every collection run). Answers were collected with `jr3.py collect` (the provider's packing), as in JR3.

## Scoreboard (every benchmark so far; Config B; nDCG@10; "fused" is blowfish + Jev as shipped)

Wins use the rule: paired bootstrap 95% CI (10,000 resamples) for fused minus opponent excludes 0 on the high side. The columns "vs same fusion" apply the identical blend to the opponent's scores. "A" is JR3's no-instruction config (run only on the first eight).

| Benchmark | Queries | First stage | Jev alone | Fused (B) | Opponent | Opponent | Fused minus opponent (95% CI) | Result | Opponent + same fusion | Fused minus opponent fused (95% CI) | Result | Config A result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SciFact | 300 | 0.7893 | 0.8104 | 0.8213 | zerank-2 | 0.7985 | +0.023 (+0.005 to +0.041) | **Win** | 0.7996 | +0.022 (+0.007 to +0.037) | **Win** | Win |
| NFCorpus | 323 | 0.4094 | 0.4365 | 0.4436 | zerank-2 | 0.4303 | +0.013 (+0.002 to +0.025) | **Win** | 0.4362 | +0.007 (-0.001 to +0.015) | Lead (n.s.) | Lead (n.s.) |
| FiQA-2018 | 648 | 0.6045 | 0.5639 | 0.6359 | voyage-3 | 0.6225 | +0.013 (-0.003 to +0.030) | Lead (n.s.) | 0.6427 | -0.007 (-0.020 to +0.006) | Behind (n.s.) | Behind (n.s.) |
| ArguAna | 1,406 | 0.7348 | 0.7570 | 0.8341 | voyage-3 | 0.7951 | +0.039 (+0.027 to +0.052) | **Win** | 0.8104 | +0.024 (+0.014 to +0.034) | **Win** | Loss |
| SCIDOCS | 1,000 | 0.2716 | 0.2509 | 0.2889 | voyage-3 | 0.2497 | +0.039 (+0.031 to +0.047) | **Win** | 0.2715 | +0.017 (+0.012 to +0.023) | **Win** | Win |
| TREC-COVID | 50 | 0.9040 | 0.8791 | 0.9064 | voyage-3 | 0.9028 | +0.004 (-0.011 to +0.018) | Lead (n.s.) | 0.9033 | +0.003 (-0.009 to +0.015) | Lead (n.s.) | Lead (n.s.) |
| Touché-2020 (v2) | 49 | 0.3686 (BM25) | 0.3175 | 0.4508 | voyage-3 | 0.3872 | +0.064 (+0.020 to +0.108) | **Win** | 0.4482 | +0.003 (-0.022 to +0.027) | Lead (n.s.) | Win |
| Quora | 10,000 | 0.8725 | 0.8514 | 0.8739 | voyage-3 | 0.8892 | -0.015 (-0.018 to -0.012) | **Loss** | 0.8933 | -0.019 (-0.022 to -0.017) | **Loss** | Loss |
| DBPedia-entity | 400 | 0.2705 (BM25) | 0.4060 | 0.3757 | voyage-3 | 0.4165 | -0.041 (-0.052 to -0.030) | **Loss** | 0.3825 | -0.007 (-0.014 to +0.001) | Behind (n.s.) | not run |
| NQ | 3,452 | 0.2783 (BM25) | 0.5372 | 0.5040 | voyage-3 | 0.5587 | -0.055 (-0.062 to -0.048) | **Loss** | 0.4894 | +0.015 (+0.009 to +0.020) | **Win** | not run |
| HotpotQA | 7,405 | 0.5833 (BM25) | 0.7300 | 0.7161 | cohere v3.5 | 0.7323 | -0.016 (-0.019 to -0.013) | **Loss** | 0.7176 | -0.002 (-0.004 to +0.001) | Behind (n.s.) | not run |
| FEVER | 6,666 | 0.5063 (BM25) | 0.7812 | 0.7242 | voyage-3-lite | 0.7878 | -0.064 (-0.068 to -0.059) | **Loss** | 0.7316 | -0.007 (-0.011 to -0.004) | **Loss** | not run |
| Climate-FEVER | 1,535 | 0.1376 (BM25) | 0.1993 | 0.1910 | voyage-3 | 0.2307 | -0.040 (-0.048 to -0.032) | **Loss** | 0.2133 | -0.022 (-0.027 to -0.018) | **Loss** | not run |
| TREC-DL 2019 | 43 | 0.4513 (BM25) | 0.6940 | 0.6386 | voyage-3 | 0.7149 | -0.076 (-0.111 to -0.046) | **Loss** | 0.6366 | +0.002 (-0.017 to +0.020) | Lead (n.s.) | not run |
| TREC-DL 2020 | 54 | 0.4789 (BM25) | 0.6589 | 0.6463 | voyage-3 | 0.6735 | -0.027 (-0.053 to +0.001) | Behind (n.s.) | 0.6267 | +0.020 (+0.003 to +0.036) | **Win** | not run |
| MS MARCO dev | 6,980 | 0.2191 (BM25) | 0.3302 | 0.3189 | cohere v3.5 | 0.3582 | -0.039 (-0.045 to -0.034) | **Loss** | 0.3378 | -0.019 (-0.023 to -0.015) | **Loss** | not run |
| BRIGHT (mean of 12) | 1,384 | 0.1016 (BM25) | 0.2096 | 0.1707 | voyage-3 | 0.2084 | -0.038 (-0.046 to -0.030) | **Loss** | 0.1752 | -0.004 (-0.009 to +0.001) | Behind (n.s.) | not run |
| CQADupStack (mean of 12) | 13,145 | 0.3145 (BM25) | 0.4331 | 0.4188 | voyage-3 | 0.4408 | -0.022 (-0.025 to -0.019) | **Loss** | 0.4106 | +0.008 (+0.006 to +0.010) | **Win** | not run |

Config B, 18 benchmarks: **5 wins against the raw opponent** (all from JR3), **6 against the same-fusion opponent** (SciFact, ArguAna, SCIDOCS, NQ, DL20, CQADupStack), 1 clear loss in JR3's eight (Quora) and 9 clear losses among the ten new sets
(DBPedia, NQ, HotpotQA, FEVER, Climate-FEVER, DL19, MS MARCO dev, BRIGHT, and CQADupStack lose to the raw opponent; DL20 is not significant). MS MARCO dev on the official metric, **MRR@10**: first stage 0.1763, fused 0.2745, cohere v3.5 0.3147 (fused minus cohere -0.040, CI -0.047 to -0.034), a loss as well.
Paired against the first stage, fused is +0.053 to +0.226 on every new set (the BM25 candidates are much improved by Jev), so the product is still a large gain over BM25; it just does not beat the best hosted rerankers.

**Why 0 of 10, and why more benchmarks will not fix it.** Two things differ from the dense sets of JR3:
1. **The blend with a BM25 rank hurts Jev here.** On all ten new sets Jev alone scores above the fused score (NQ 0.537 against 0.504, FEVER 0.781 against 0.724, DL19 0.694 against 0.639, BRIGHT 0.210 against 0.171, CQADupStack 0.433 against 0.419). JR3 tuned the 50/50 weight on dense candidates, where first-stage position is a strong, independent signal; a BM25 position over a 4M to 9M passage corpus is a weak one.
2. **Even Jev alone does not beat the raw opponent anywhere.** Post hoc, from the cached answers (not a result, since the config was frozen first): Jev alone minus opponent is DBPedia -0.011 (CI -0.019 to -0.002), NQ -0.022, HotpotQA -0.002 (-0.005 to +0.000), FEVER -0.007, Climate-FEVER -0.031, DL19 -0.021 (n.s.), DL20 -0.015 (n.s.), MS MARCO dev -0.028, BRIGHT +0.001 (n.s.), CQADupStack -0.008 (-0.011 to -0.005). No significant wins, so choosing a better blend weight for BM25 candidates would turn some losses into ties (HotpotQA, DL19, DL20, BRIGHT) but not into wins.
The 10 wins goal therefore is not reachable on these benchmarks with this model and config. A candidate round, pending a decision: pick the blend weight per first-stage kind on dev (BM25 against dense), which can only close the gap to ties here.

## Latency and cost per query

Jev costs are input tokens at the assumed 0.10 US dollars per million (JR1 to JR3's assumption); the opponent's are tokens at turbopuffer's list price (voyage-3 0.05, voyage-3-lite 0.02, cohere v3.5 0.10). A `*` marks tokens estimated at 4 bytes per token
(cohere does not report `reranking_tokens`). The opponent's latency is turbopuffer's query latency for the 50-document rerank through the integration with 8 clients; the **cohere rows' p90 (3.4 s) is the harness waiting out rate-limit retries (HTTP 429), not the model's latency**.
Jev through the shipped provider, measured on 100 NQ test queries (BM25 top 50 with `rerank_by`, 4 clients): **p50 201 ms and p90 292 ms**, 7,799 rerank tokens per query against 7,824 in the collection run.
Its nDCG there was 0.4245 against 0.4330 from the cached answers for the same 100 queries (the same candidates; Jev's answers are not bit-stable between calls, and JR3's SciFact check matched to 0.0001, so 0.0085 on 100 queries is within the noise a query-level standard error of about 0.03 allows).

| Benchmark | Queries | Jev input tokens per query | Jev USD per query | Opponent | Opponent tokens per query | Opponent USD per query | Opponent p50 / p90 ms |
|---|---|---|---|---|---|---|---|
| dbpedia-entity | 400 | 5,685 | $0.00057 | voyage/rerank-3 | 4,835 | $0.00024 | 159 / 194 |
| nq | 3,452 | 7,690 | $0.00077 | voyage/rerank-3 | 6,778 | $0.00034 | 165 / 201 |
| hotpotqa | 7,405 | 5,767 | $0.00058 | cohere/rerank-v3.5 | 6,238* | $0.00062 | 230 / 3440 |
| fever | 6,666 | 8,920 | $0.00089 | voyage/rerank-3-lite | 8,063 | $0.00016 | 153 / 193 |
| climate-fever | 1,535 | 13,127 | $0.00131 | voyage/rerank-3 | 12,637 | $0.00063 | 181 / 221 |
| msmarco-dl19 | 43 | 5,757 | $0.00058 | voyage/rerank-3 | 4,872 | $0.00024 | 161 / 270 |
| msmarco-dl20 | 54 | 5,871 | $0.00059 | voyage/rerank-3 | 5,051 | $0.00025 | 168 / 266 |
| msmarco | 6,980 | 5,874 | $0.00059 | cohere/rerank-v3.5 | 5,758* | $0.00058 | 229 / 3483 |
| bright | 1,384 | 21,669 | $0.00217 | voyage/rerank-3 | 29,104 | $0.00146 | 210 / 266 |
| cqa | 13,145 | 13,559 | $0.00136 | voyage/rerank-3 | 12,702 | $0.00064 | 185 / 236 |

## Spend (assumed Jev price)

- **Jev:** 400.9M input tokens on the test splits (no Jev spend on dev: dev was used only to choose the opponent), **40.09 US dollars** of the 80 cap. Collection used 16 clients and no query failed.
- **turbopuffer:** about **22.8 US dollars** of rerank tokens (dev opponent selection on 4 sets plus the ten test runs; cohere runs priced from the 4-byte estimate), under the 40 cap. Only the union of candidate docs was uploaded (4K to 315K docs a set, ids shortened to ordinals because turbopuffer limits ids to 64 bytes, and some BEIR ids are longer).
  Every namespace was `blowfish-oracle-jr-*` and deleted in a `finally`; the final listing of that prefix was empty. The three `blowfish-oracle-wiki*` namespaces seen on the account are not mine and were left alone.
- **Fireworks:** 0 (BM25 only).
- Running total with JR1 to JR3 (about 51 Jev, 22 turbopuffer, 15 Fireworks): about 91 Jev, 45 turbopuffer, 15 Fireworks.

## Things found along the way

- **A blowfish bug, not fixed (this is a measurement round):** under concurrent BM25 queries against the 5.4M-row FEVER namespace, the server logged 49 panics, and queries returned HTTP 500 or 503 "query worker panicked" (17 seen by the FEVER first-stage client) from `crates/bf-text/src/segment.rs:234`
  (`DenseFrequencies::get` unwraps a `binary_search_by_key` on the overflow table, which has no entry for a row whose stored term frequency is 255). The harness retried each one and every retry succeeded, so no result is missing; but a retry should not be needed. Worth an issue for the owner of bf-text.
- Blowfish refuses a full-text query over 8,192 bytes, and one BRIGHT query of 8,000 bytes still failed; the first stage clips BRIGHT queries to 4,000 bytes at a word boundary (both rerankers still get the whole query). BRIGHT's BM25 numbers are therefore lower than published BM25 runs on the long posts.
- Blowfish rejects document ids over 64 bytes (DBPedia titles), so the corpus is loaded with line numbers as ids and mapped back.
- The BRIGHT query is long, and Jev's provider truncates a query to 6,144 bytes while the hosted rerankers see all of it (a slight edge to the opponents on BRIGHT).

# JR3 (2026-12-09)

JR3 asked whether Jev lost because its scores have no ranking resolution. The answer is mostly no (more resolution did not help), but blending Jev's
probability with the candidate's first-stage position helps a lot, as an ensemble. That fused config **ships in the `jev` provider** (one way, no setting).
A second, separate config, the published task description in the query on both sides, adds a lot more on ArguAna and a little elsewhere.

## Scoreboard (official test splits, nDCG@10, every test set run once per config)

Two configs, both with Jev prompt **s1**, dense top 50 (Touché: BM25 top 50), and derived batching, and both **blowfish + Jev (fused)**:
the 50/50 blend with first-stage position, applied by the shipped provider (checked below). "Opponent" is the turbopuffer model that won
that benchmark's dev split, or voyage-3 (the best dev mean, 0.690) when there is none. The "same fusion" columns apply the identical
blend to the opponent's scores on our side, so the reader can split the gain into fusion and Jev. CIs are paired bootstraps (10,000 resamples) over queries.
"Jev alone" is Jev's score with ties broken by id, as JR2 ran it (a tie order is arbitrary; see the Quora note).

**Config A, frozen first (no task description):**

| Benchmark | Queries | First stage | Jev alone | blowfish + Jev (fused) | Opponent | Opponent nDCG@10 | Fused minus opponent (95% CI) | Result | Opponent + same fusion | Fused minus opponent fused (95% CI) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SciFact | 300 | 0.7893 | 0.8095 | 0.8287 | zerank-2 | 0.8003 | +0.028 (+0.010 to +0.046) | **Win** | 0.8019 | +0.027 (+0.011 to +0.043) | **Win** |
| NFCorpus | 323 | 0.4094 | 0.4354 | 0.4417 | zerank-2 | 0.4360 | +0.006 (-0.005 to +0.017) | Lead (n.s.) | 0.4383 | +0.003 (-0.003 to +0.010) | Lead (n.s.) |
| FiQA-2018 | 648 | 0.6045 | 0.5666 | 0.6352 | voyage-3 | 0.6377 | -0.002 (-0.019 to +0.014) | Behind (n.s.) | 0.6499 | -0.015 (-0.027 to -0.002) | **Loss** |
| ArguAna | 1,406 | 0.7348 | 0.4155 | 0.6006 | voyage-3 | 0.6797 | -0.079 (-0.091 to -0.067) | **Loss** | 0.7216 | -0.121 (-0.132 to -0.110) | **Loss** |
| SCIDOCS | 1,000 | 0.2716 | 0.2238 | 0.2757 | voyage-3 | 0.2415 | +0.034 (+0.027 to +0.041) | **Win** | 0.2684 | +0.007 (+0.002 to +0.013) | **Win** |
| TREC-COVID | 50 | 0.9040 | 0.8761 | 0.9109 | voyage-3 | 0.9036 | +0.007 (-0.007 to +0.021) | Lead (n.s.) | 0.8999 | +0.011 (-0.001 to +0.024) | Lead (n.s.) |
| Touché-2020 (v2) | 49 | 0.3686 (BM25) | 0.3326 | 0.4319 | voyage-3 | 0.3489 | +0.083 (+0.042 to +0.125) | **Win** | 0.3900 | +0.042 (+0.015 to +0.069) | **Win** |
| Quora | 10,000 | 0.8725 | 0.7771 | 0.8497 | cohere v3.5 | 0.8721 | -0.022 (-0.026 to -0.018) | **Loss** | 0.8851 | -0.035 (-0.039 to -0.032) | **Loss** |

Mean nDCG@10 over the eight: first stage 0.6193, Jev alone 0.5546, **blowfish + Jev (fused) 0.6218**. **3 wins** under the rule against the raw
opponent (SciFact, SCIDOCS, Touché), and the same 3 against the fused opponent. Two clear losses (ArguAna, Quora), three not significant.

**Config B, task-aware (the published E5 task description in the query, on both sides):**

| Benchmark | Queries | First stage | Jev alone | blowfish + Jev (fused) | Opponent | Opponent nDCG@10 | Fused minus opponent (95% CI) | Result | Opponent + same fusion | Fused minus opponent fused (95% CI) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SciFact | 300 | 0.7893 | 0.8104 | 0.8213 | zerank-2 | 0.7985 | +0.023 (+0.005 to +0.041) | **Win** | 0.7996 | +0.022 (+0.007 to +0.037) | **Win** |
| NFCorpus | 323 | 0.4094 | 0.4365 | 0.4436 | zerank-2 | 0.4303 | +0.013 (+0.002 to +0.025) | **Win** | 0.4362 | +0.007 (-0.001 to +0.015) | Lead (n.s.) |
| FiQA-2018 | 648 | 0.6045 | 0.5639 | 0.6359 | voyage-3 | 0.6225 | +0.013 (-0.003 to +0.030) | Lead (n.s.) | 0.6427 | -0.007 (-0.020 to +0.006) | Behind (n.s.) |
| ArguAna | 1,406 | 0.7348 | 0.7570 | 0.8341 | voyage-3 | 0.7951 | +0.039 (+0.027 to +0.052) | **Win** | 0.8104 | +0.024 (+0.014 to +0.034) | **Win** |
| SCIDOCS | 1,000 | 0.2716 | 0.2509 | 0.2889 | voyage-3 | 0.2497 | +0.039 (+0.031 to +0.047) | **Win** | 0.2715 | +0.017 (+0.012 to +0.023) | **Win** |
| TREC-COVID | 50 | 0.9040 | 0.8791 | 0.9064 | voyage-3 | 0.9028 | +0.004 (-0.011 to +0.018) | Lead (n.s.) | 0.9033 | +0.003 (-0.009 to +0.015) | Lead (n.s.) |
| Touché-2020 (v2) | 49 | 0.3686 (BM25) | 0.3175 | 0.4508 | voyage-3 | 0.3872 | +0.064 (+0.020 to +0.108) | **Win** | 0.4482 | +0.003 (-0.022 to +0.027) | Lead (n.s.) |
| Quora | 10,000 | 0.8725 | 0.8514 | 0.8739 | voyage-3 | 0.8892 | -0.015 (-0.018 to -0.012) | **Loss** | 0.8933 | -0.019 (-0.022 to -0.017) | **Loss** |

Mean: first stage 0.6193, Jev alone 0.6083, **blowfish + Jev (fused) 0.6569**; opponents' mean 0.6344. **5 wins** against the raw opponent (SciFact,
NFCorpus, ArguAna, SCIDOCS, Touché), **3 against the fused opponent** (SciFact, ArguAna, SCIDOCS), one loss (Quora), and two not significant (FiQA, TREC-COVID).
That is not 10 wins, and it is the best result of three rounds. Quora's opponent here is voyage-3, not cohere (cohere was not re-run with the instruction, to save spend).

**How to read the two columns of wins.** Config B's 5 wins come partly from fusion: the opponent's own scores, fused on our side, close the gap on
NFCorpus and Touché. SciFact, ArguAna, and SCIDOCS survive it. Fusion is a blowfish feature (it ships for Jev), so "blowfish + Jev (fused)" against the raw
opponent is the product comparison, and against the fused opponent is the Jev comparison. Both are in the tables.

Both configs, paired against the first stage (fused minus first stage), and against Jev alone (fused minus Jev alone):

Config A:

- SciFact: +0.039 (+0.021 to +0.058) / +0.019 (+0.004 to +0.034)
- NFCorpus: +0.032 (+0.023 to +0.042) / +0.006 (-0.005 to +0.018)
- FiQA-2018: +0.031 (+0.018 to +0.043) / +0.069 (+0.052 to +0.084)
- ArguAna: -0.134 (-0.147 to -0.122) / +0.185 (+0.175 to +0.195)
- SCIDOCS: +0.004 (-0.001 to +0.010) / +0.052 (+0.043 to +0.060)
- TREC-COVID: +0.007 (-0.009 to +0.024) / +0.035 (+0.011 to +0.059)
- Touché-2020 (v2): +0.063 (+0.036 to +0.093) / +0.099 (+0.048 to +0.152)
- Quora: -0.023 (-0.026 to -0.020) / +0.073 (+0.069 to +0.076)

Config B:

- SciFact: +0.032 (+0.014 to +0.050) / +0.011 (-0.005 to +0.026)
- NFCorpus: +0.034 (+0.025 to +0.044) / +0.007 (-0.004 to +0.019)
- FiQA-2018: +0.031 (+0.018 to +0.045) / +0.072 (+0.056 to +0.087)
- ArguAna: +0.099 (+0.088 to +0.111) / +0.077 (+0.067 to +0.087)
- SCIDOCS: +0.017 (+0.011 to +0.024) / +0.038 (+0.029 to +0.047)
- TREC-COVID: +0.002 (-0.015 to +0.021) / +0.027 (+0.003 to +0.054)
- Touché-2020 (v2): +0.082 (+0.051 to +0.115) / +0.133 (+0.086 to +0.182)
- Quora: +0.001 (-0.001 to +0.004) / +0.022 (+0.020 to +0.025)

## What the dev sets said (SciFact train, NFCorpus dev, FiQA dev, and Quora dev, 100 queries each, seed 1; nothing from a test split)

**The resolution hypothesis is mostly wrong.** Jev's yes/no answers are rounded to two decimals, but they are not as clustered as I assumed:
only 1 to 5 percent of candidates score 0.9 or more, a query's 50 candidates carry 17 to 34 distinct values, and the top 10 carry about 8. So about
2 of 10 top candidates are tied. More resolution did not help either (table below). What helps is **fusion with the first stage**, and
it helps because it is an ensemble of two different signals: the same blend lifts turbopuffer's own rerankers (zerank-2 dev 0.612 to 0.645, cohere 0.631 to 0.656).

nDCG@10 on dev (the four sets, then their mean; every row at depth 50, prompt s1 unless noted):

| Config | SciFact | NFCorpus | FiQA | Quora | Mean | Extra tokens |
|---|---|---|---|---|---|---|
| first stage only | 0.7537 | 0.3938 | 0.5628 | 0.8694 | 0.6449 | none |
| s1 yes/no, alone (JR2's config) | 0.7928 | 0.4179 | 0.5681 | 0.7882 | 0.6418 | 0 |
| g4: graded `score` question, TREC 0 to 3 rubric, expected grade | 0.7885 | 0.4181 | 0.5507 | 0.7084 | 0.6164 | +28% |
| c4: the same rubric as a `choice`, expected grade from `probabilities` | 0.7828 | 0.4246 | 0.5514 | 0.6860 | 0.6112 | +35% |
| m3: three yes/no strictness levels ("mentions the topic", "partly answers", "fully answers"), averaged | 0.7804 | 0.4033 | 0.5360 | 0.7264 | 0.6115 | +12% |
| s1 + g4 averaged | 0.7909 | 0.4239 | 0.5613 | 0.7813 | 0.6394 | +28% |
| s1, ties broken by first-stage rank (bucket 0.01) | 0.7932 | 0.4191 | 0.5695 | 0.8018 | 0.6459 | 0 |
| s1, bucketed to 0.25 then first-stage rank | 0.7974 | 0.4331 | 0.5970 | 0.8478 | 0.6688 | 0 |
| **s1 + convex blend, 0.5 on Jev (frozen)** | 0.8046 | 0.4307 | 0.6188 | 0.8665 | **0.6802** | 0 |
| s1 + RRF (k = 10) with the first stage | 0.8048 | 0.4282 | 0.6076 | 0.8800 | 0.6802 | 0 |
| s1 + blend on logit z-scores, 0.5 | 0.8022 | 0.4316 | 0.6148 | 0.8488 | 0.6743 | 0 |
| g4 + convex blend, 0.5 | 0.8017 | 0.4290 | 0.6229 | 0.8537 | 0.6768 | +28% |
| s1 + g4 averaged, then blend 0.5 | 0.8060 | 0.4298 | 0.6271 | 0.8641 | 0.6818 | +28% |
| s1 + g4 + m3 averaged, then blend 0.5 | 0.8063 | 0.4291 | 0.6247 | 0.8573 | 0.6793 | +40% |

- **Graded and multi-question scores lost to the single yes/no question** (alone: 0.611 to 0.616 against 0.642) and, once blended, gained at most 0.0016 for
  28 to 40 percent more tokens. Not adopted. (A rubric is repeated per candidate, so graded questions cost more tokens; extra yes/no questions on the same candidate
  only add their own text and keys.) Graded questions were also worst on Quora (duplicate questions, where "answers the query" is the wrong frame).
- **Fusion form and weight.** The convex blend and RRF tie (0.6802); the blend keeps Jev's confidence and needs no rank of Jev's own, so it ships. On the
  three sets without Quora the weight on Jev scored 0.2: 0.6008, 0.3: 0.6096, 0.4: 0.6164, 0.5: 0.6180, 0.6: 0.6165, 0.9: 0.6035. With Quora: 0.2: 0.6699, 0.3: 0.6765, 0.4: 0.6799,
  **0.5: 0.6802**, 0.6: 0.6735. Equal weights it is, with no knob. The blend also holds at depth 20 and 30 (offline, from the cached answers: raw 0.6042 and 0.5973, blended 0.6063 and 0.6127, against raw 0.5894 and blended 0.6180 at 50, three sets).
- **Other yes/no prompts, under the blend** (mean of the four sets, alone then blended): s1 0.6418 / 0.6802, v4 0.6510 / 0.6778, s2 "Relevant to the query?" 0.6525 / 0.6851, s3 0.5723 / 0.6475,
  s4 0.6078 / 0.6637, s5 0.5858 / 0.6556, s6 "Does this passage directly answer the query?" 0.6141 / 0.6657, s7 "Is this passage relevant to the query?" 0.6571 / 0.6856. s2 and s7 are 0.005 ahead
  of s1, inside the noise (JR2 saw 0.002 run to run on one set), so **s1 stays** rather than choosing a noise winner; the prompts that ask for "an answer" are worst again, as in JR2.
- **Task-aware instructions** ("Instruct: {task}\nQuery: {query}", E5's published text from `microsoft/unilm` `e5/utils.py`, `task_name_to_instruct`, verbatim; used as Jev's query and in turbopuffer's `rerank_by.query`):
  Jev alone 0.6418 to 0.6530, blended 0.6802 to 0.6843 (SciFact 0.8073, NFCorpus 0.4317, FiQA 0.6191, Quora 0.8792). Neutral to slightly positive on dev (+0.004 blended, inside the noise), so it is reported as its own config (B), not folded into A.
  ArguAna has no dev split, so the instruction that was written for it ("Given a claim, find documents that refute the claim") could not be checked there before the test run.
- **Opponents on dev, same candidates** (alone / with the same blend): voyage-3 0.6901 / 0.6918 (so the blend barely helps it), zerank-2 0.6121 / 0.6454, cohere v3.5 0.6312 / 0.6561,
  voyage-3-lite 0.6692 / 0.6817. Per set, alone: SciFact zerank-2 0.7961, NFCorpus zerank-2 0.4152, FiQA voyage-3 0.6651, Quora cohere 0.8991 (voyage-3 0.8938). So the dev-chosen opponents are as in JR2:
  zerank-2 on SciFact and NFCorpus, voyage-3 on FiQA and on the four sets with no dev split, cohere on Quora. On dev, blowfish + Jev (fused) 0.680 is behind voyage-3 alone 0.690 and level with it fused (0.692).
- **MS MARCO dev was not used**: its 8.8 M passages would cost about $50 to embed (cap $10), and the 1 M BM25 fixture has a different first stage than the one this round compares. DBPedia-entity, BRIGHT, and TREC-DL were not run (time and the one-way rule on the frozen config).
- **Held-out ArguAna and Quora slices:** Quora's dev split is used (above). BEIR's ArguAna has only a test split, so there is no held-out slice.

## Frozen configs, and what ships

**Ships: the fused Jev score** (`docs/models.md`, CHANGELOG): `$dist` is `0.5 * jev + 0.5 * (1 - i / (n - 1))` for the candidate at position `i` of `n`. One way, no setting,
reported as "blowfish + Jev (fused)". It works because `rerank_by` already receives the candidates in first-stage order. A caller can no longer get the bare Jev
score; it lost to the first stage on 6 of 8 test sets in Config A.
**Does not ship: the task-aware instruction.** It lives in the caller's `rerank_by.query`, so there is nothing for blowfish to do; `docs/models.md` can tell users to put the task in the query.
By the brief's rule (freeze on dev mean) B edges A by 0.004 on dev; A was frozen and run first, and both were run on every test set once.

**The shipped provider matches the offline numbers.** On SciFact test (300 queries), `verify.py` sent an ANN query with `rerank_by` through the rebuilt release binary: nDCG@10 **0.8286**
against 0.8287 offline from the cached answers (the second figure is Config A's SciFact row), and 6.18 M rerank tokens against 6.20 M counted in the collection run (the provider packs
the context slightly differently). So the test numbers above, computed offline from one cached run of raw answers per config, are what the provider returns. The request
packing used for collection is the provider's (8,192-token context, 3 bytes per token estimate, the 291-token and 24-token constants).
That verification run's latency through the provider, 4 clients at once: p50 185 ms, p90 231 ms.

## Fixes from the JR2 review

- **The `(document d{i})` suffix was not counted.** I measured it against the API: with the suffix a one-candidate request is 294 tokens (289 without), and 50 candidates cost 1,452 (1,162 without), so the suffix adds about 5 tokens per candidate and the first constant (15, "measured") was measured without it.
  Per candidate it is now **24** (23.6 measured, rounded up) and the fixed framing **291**; the context floor rises from 1,204 to **1,260**. Text is still estimated at 3 bytes per token, a conservative estimate for English (about 4 measured), so real requests run under the estimate, not over it.
- **`reranking_tokens` and `reranking_ms`** are now in `docs/research/turbopuffer-api.md`'s performance fields, with the observed values.

## Notes that change how to read the scoreboard

- **Jev alone is not a stable baseline.** Ties are broken by id order, and a different tie order moved Quora dev "Jev alone" between 0.788 (my replay) and JR2's 0.839, on the same questions. The blended score has no ties among the top
  candidates that matter, so it does not have this problem. Test "Jev alone" on Quora is 0.7771 here (JR2: 0.8202); read both as tie noise, not as a version change (the model was jev-1.14.0 both times).
- **Candidates are the same ids on both sides** (the saved dense top 50 per query), but they are regenerated this round, so first-stage numbers differ from JR2's in the third decimal where the ANN differs (SciFact 0.7893 against 0.7887, FiQA 0.6045 against 0.6071); ArguAna matches, and Quora is 0.8725 against 0.8721.
- **The first stage was not given the task description** in either config (it keeps the generic web-search instruction), so ArguAna's first stage (0.7348) is the same for both; the instruction acts only through the reranker.
- **Config B's Quora opponent is voyage-3** (cohere was not re-run with the instruction).
- **Empty documents** are handled as in JR2: reranked only non-empty candidates, empties last (FiQA only).
- **Both opponents** (every benchmark with a second opponent run; "fused" is the same blend on that opponent's scores):

Config A:

- SciFact zerank-2: raw 0.8003, fused 0.8019; Jev fused minus raw +0.028 (+0.010 to +0.046), minus fused +0.027 (+0.011 to +0.043)
- SciFact voyage-3: raw 0.8053, fused 0.8142; Jev fused minus raw +0.023 (+0.008 to +0.039), minus fused +0.014 (-0.001 to +0.030)
- NFCorpus zerank-2: raw 0.4360, fused 0.4383; Jev fused minus raw +0.006 (-0.005 to +0.017), minus fused +0.003 (-0.003 to +0.010)
- NFCorpus voyage-3: raw 0.4296, fused 0.4344; Jev fused minus raw +0.012 (+0.000 to +0.024), minus fused +0.007 (+0.000 to +0.014)
- FiQA-2018 voyage-3: raw 0.6377, fused 0.6499; Jev fused minus raw -0.002 (-0.019 to +0.014), minus fused -0.015 (-0.027 to -0.002)
- ArguAna voyage-3: raw 0.6797, fused 0.7216; Jev fused minus raw -0.079 (-0.091 to -0.067), minus fused -0.121 (-0.132 to -0.110)
- SCIDOCS voyage-3: raw 0.2415, fused 0.2684; Jev fused minus raw +0.034 (+0.027 to +0.041), minus fused +0.007 (+0.002 to +0.013)
- TREC-COVID voyage-3: raw 0.9036, fused 0.8999; Jev fused minus raw +0.007 (-0.007 to +0.021), minus fused +0.011 (-0.001 to +0.024)
- TREC-COVID zerank-2: raw 0.8917, fused 0.9087; Jev fused minus raw +0.019 (-0.002 to +0.041), minus fused +0.002 (-0.009 to +0.015)
- Touché-2020 (v2) voyage-3: raw 0.3489, fused 0.3900; Jev fused minus raw +0.083 (+0.042 to +0.125), minus fused +0.042 (+0.015 to +0.069)
- Touché-2020 (v2) zerank-2: raw 0.3982, fused 0.3890; Jev fused minus raw +0.034 (-0.016 to +0.082), minus fused +0.043 (+0.020 to +0.067)
- Quora cohere v3.5: raw 0.8721, fused 0.8851; Jev fused minus raw -0.022 (-0.026 to -0.018), minus fused -0.035 (-0.039 to -0.032)

Config B:

- SciFact zerank-2: raw 0.7985, fused 0.7996; Jev fused minus raw +0.023 (+0.005 to +0.041), minus fused +0.022 (+0.007 to +0.037)
- SciFact voyage-3: raw 0.8078, fused 0.8116; Jev fused minus raw +0.014 (-0.003 to +0.030), minus fused +0.010 (-0.005 to +0.024)
- NFCorpus zerank-2: raw 0.4303, fused 0.4362; Jev fused minus raw +0.013 (+0.002 to +0.025), minus fused +0.007 (-0.001 to +0.015)
- NFCorpus voyage-3: raw 0.4306, fused 0.4326; Jev fused minus raw +0.013 (+0.001 to +0.026), minus fused +0.011 (+0.003 to +0.019)
- FiQA-2018 voyage-3: raw 0.6225, fused 0.6427; Jev fused minus raw +0.013 (-0.003 to +0.030), minus fused -0.007 (-0.020 to +0.006)
- ArguAna voyage-3: raw 0.7951, fused 0.8104; Jev fused minus raw +0.039 (+0.027 to +0.052), minus fused +0.024 (+0.014 to +0.034)
- SCIDOCS voyage-3: raw 0.2497, fused 0.2715; Jev fused minus raw +0.039 (+0.031 to +0.047), minus fused +0.017 (+0.012 to +0.023)
- TREC-COVID voyage-3: raw 0.9028, fused 0.9033; Jev fused minus raw +0.004 (-0.011 to +0.018), minus fused +0.003 (-0.009 to +0.015)
- Touché-2020 (v2) voyage-3: raw 0.3872, fused 0.4482; Jev fused minus raw +0.064 (+0.020 to +0.108), minus fused +0.003 (-0.022 to +0.027)
- Quora voyage-3: raw 0.8892, fused 0.8933; Jev fused minus raw -0.015 (-0.018 to -0.012), minus fused -0.019 (-0.022 to -0.017)

## Spend

| Item | Amount | Cap |
|---|---|---|
| Jev | 240 M input tokens, **about $24.0** at the assumed $0.10 per M (dev 73.5 M, test 160.4 M for the two configs, and 6.2 M for the provider check) | $30 |
| turbopuffer | about **$10.6** at list prices (dev 1.0, Config A test 4.9, Config B test 4.7; the real token count where recorded), plus uploads and queries at their usual rates | $15 |
| Fireworks embeddings | 72.5 M tokens, **$7.25** at the assumed $0.10 per M (Quora 0.90, TREC-COVID 4.20, SCIDOCS 0.59, FiQA 1.03, ArguAna 0.23, SciFact 0.17, NFCorpus 0.14) | $10 |

No cap was reached. No `blowfish-oracle-jr-` namespace is left (every run lists them after its `finally`, and the last listing was empty).

## Gaps and honest caveats

- **Not 10 wins.** The best config wins 5 of 8 against the raw opponent and 3 against the same-fusion opponent. Quora is a loss in both configs, and FiQA and TREC-COVID are ties. Touché has 49 queries and TREC-COVID 50, so their CIs are wide.
- **Config B's first test run was ArguAna's**, and its gain there is what led me to run the other seven; the instruction text is E5's published one, was fixed in advance, was checked on four dev sets (neutral to positive), and was not edited. It is a separate, labeled config, but a reader should weigh the ArguAna row as the one the instruction was designed for.
- **"Jev alone" is Jev's order with arbitrary ties** and is not a fair stand-alone score (see the notes).
- **Fusion is a blowfish feature and the opponent does not have it by default**; the same-fusion columns exist so the comparison is fair on that point, and the opponent's fused number is also a one-line change for any user.
- Cost: Jev's price is still assumed, and Config B's instruction adds about 30 tokens per request, not per candidate (it is in the query), so its tokens match Config A's within 1 percent.
- **Reproduce:** every config is in `configs-jr3.jsonl`; `jr3.py`, `fuse.py`, `scoreboard3.py`, and `verify.py` are the harness (README).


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

## JR3b: multi_query candidate order (checked)

The JR3 harness sends single queries with saved candidates in first-stage order (`rerank_by` with one `rank_by`, never `queries`), so
the `multi_query` ordering bug (subquery results concatenated, the second retriever's best hits at position 50 or later and penalized
by the blend) never touched a JR3 number. The JR3 scoreboards stand. The engine now orders merged `multi_query` candidates by RRF
(`rank_constant` 60) before the provider sees them.
