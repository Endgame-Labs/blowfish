"""JR4: run the shipped fused provider (a BM25 query with rerank_by jev/s1, the E5 task in rerank_by.query) on a seeded sample of test queries and
compare with the offline fusion of the cached answers. Prints nDCG, tokens per query, and latency (4 clients).  verify4.py <dataset> "<task>" [n]"""
import json, random, sys
import numpy as np
import common as C, jr as J, fuse as F, big
ds, task = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
queries = C.load_queries(ds)
cands = {q: i[:50] for q, i in J.load_cands(ds, "test", "bm25").items()}
qids = sorted(random.Random(1).sample(sorted(cands), min(n, len(cands))))
toks = []
def fn(q):
    r = J.bf_post(f"/v2/namespaces/{big.ns_of(ds)}/query", {"rank_by": ["text", "BM25", big.clip(queries[q])], "top_k": 50, "include_attributes": ["text"],
        "rerank_by": {"model": "jev/s1", "attribute": "text", "query": f"Instruct: {task}\nQuery: {queries[q]}"}})
    toks.append(r["performance"]["reranking_tokens"])
    ids = big.beir_ids_cache[ds]
    return [(ids[int(x["id"])], x["$dist"]) for x in r["rows"]]
big.beir_ids_cache = {ds: (C.WORK / "data" / big.corpus_ds(ds) / "ids.txt").read_text().split("\n")}
res = J.run_queries(fn, qids, 4)
qrels = C.load_qrels(ds, C.SPLITS[ds]["test"])
live = C.ndcg10(C.ranked_run({q: [d for d, _ in res[q][0]] for q in qids}), qrels, ds, qids)
data = F.load(ds, "test", "s1", 50, "inst")
off = F.evaluate(ds, "test", {q: data[q] for q in qids}, "noul", "convex", 0.5)
cached_tokens = sum(data[q]["tokens"] for q in qids)
print(json.dumps({"dataset": ds, "queries": len(qids), "provider_fused_ndcg": round(live["ndcg@10"], 4), "offline_fused_ndcg": round(float(np.mean([off[q] for q in qids])), 4),
                  "provider_tokens_per_query": round(sum(toks) / len(qids)), "collection_tokens_per_query": round(cached_tokens / len(qids)), "p50_ms": round(C.pct([ms for _, ms in res.values()], 50)), "p90_ms": round(C.pct([ms for _, ms in res.values()], 90))}))
