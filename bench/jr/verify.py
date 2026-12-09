"""JR3: run the shipped fused provider (rerank_by on an ANN query) and compare with the offline fusion of the cached answers."""
import json, sys, numpy as np, common as C, jr as J, fuse as F, jr3
ds, split = sys.argv[1], sys.argv[2]
emb = C.WORK / "emb" / ds
qids_all = json.loads((emb / "queries_ids.json").read_text()); qv = dict(zip(qids_all, np.load(emb / "queries.npy")))
queries = C.load_queries(ds)
cands = {q: i[:50] for q, i in J.load_cands(ds, split, "dense").items()}
qids = [q for q in C.split_queries(ds, split, 100, seed=1) if q in cands]
toks = []
def fn(q):
    r = J.bf_post(f"/v2/namespaces/jr-{ds}/query", {"rank_by": ["vector", "ANN", qv[q].tolist()], "top_k": 50, "include_attributes": ["text"],
        "rerank_by": {"model": "jev/s1", "attribute": "text", "query": queries[q]}})
    toks.append(r["performance"]["reranking_tokens"])
    return [(str(x["id"]), x["$dist"]) for x in r["rows"]]
res = J.run_queries(fn, qids, 4)
qrels = C.load_qrels(ds, C.SPLITS[ds][split])
live = C.ndcg10(C.ranked_run({q: [d for d, _ in res[q][0]] for q in qids}), qrels, ds, qids)
data = F.load(ds, split, "s1")
off = F.evaluate(ds, split, {q: data[q] for q in qids if q in data}, "noul", "convex", 0.5)
same = sum(1 for q in qids if q in data and [d for d, _ in res[q][0]] == data[q]["ids"] and False)
print(json.dumps({"dataset": ds, "queries": len(qids), "provider_fused_ndcg": round(live["ndcg@10"], 4), "offline_fused_ndcg": round(float(np.mean([off[q] for q in qids if q in off])), 4),
                  "provider_tokens": sum(toks), "p50_ms": round(C.pct([ms for _, ms in res.values()], 50)), "p90_ms": round(C.pct([ms for _, ms in res.values()], 90))}))
