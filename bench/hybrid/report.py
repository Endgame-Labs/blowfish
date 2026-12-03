"""Print markdown tables from results.jsonl files: python report.py results.jsonl [more.jsonl ...]"""

import json
import sys

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
shapes = ["bm25", "vector", "hybrid", "boost"]
f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"
for shape in shapes:
    rs = [r for r in rows if r["shape"] == shape]
    if not rs:
        continue
    print(f"\n### {shape}\n")
    print("| Engine | Rows | nDCG@10 | recall@100 | p50 ms | p90 ms | q/s (16 clients) | RSS GiB | hydrated p50/p90 ms | hydrated q/s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        q = r["quality"]
        r100 = q.get("recall100_qrels_leg100", q["recall100_qrels"])
        i, h = r["latency_id"], r["latency_hydrated"]
        qps = next(v for k, v in r.items() if k.startswith("qps") and k.endswith("_id"))
        qh = next(v for k, v in r.items() if k.startswith("qps") and k.endswith("_hydrated"))
        rss = max(x for x in (r.get("rss_gib_quality"), r.get("rss_gib_id"), r.get("rss_gib_hydrated")) if x is not None) if r.get("rss_gib_id") is not None else None
        print(f"| {r['engine']} | {r['rows']} | {q['ndcg10']:.4f} | {r100:.4f} | {f(i['p50'])} | {f(i['p90'])} | {f(qps)} | {f(rss, 2)} | {f(h['p50'])} / {f(h['p90'])} | {f(qh)} |")
