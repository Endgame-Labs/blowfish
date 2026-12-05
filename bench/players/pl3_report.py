"""Round PL3: print the markdown tables from the result files in DIR (default ~/results), median of the runs present.
Usage: python3 pl3_report.py DIR"""
import glob, json, statistics as st, sys
from collections import defaultdict
D = sys.argv[1] if len(sys.argv) > 1 else "."
med = lambda xs: st.median(xs)

# Hybrid harness: files pl3-hybrid.jsonl (run 1) and pl3-hybrid-r2.jsonl, -r3 (blowfish and Qdrant records in each)
runs = defaultdict(list)
for f in sorted(glob.glob(f"{D}/pl3-hybrid*.jsonl")):
    for l in open(f):
        d = json.loads(l)
        tag = d["engine"]  # the hybrid harness stores the --tag in `engine`
        if tag.endswith(("-r2", "-r3")):
            tag = tag[:-3]
        runs[(tag, d["shape"])].append(d)
print("| Shape | Engine / consistency | runs | nDCG@10 | recall@100 | p50 ms (runs) | p90 ms | q/s at 16 (runs) | RSS GiB |")
print("| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: |")
for shape in ["bm25", "vector", "hybrid", "boost"]:
    for (tag, sh), rs in sorted(runs.items()):
        if sh != shape:
            continue
        p50 = [r["latency_id"]["p50"] for r in rs]; p90 = [r["latency_id"]["p90"] for r in rs]; q = [r["qps16_id"] for r in rs]
        print(f"| {shape} | {tag} | {len(rs)} | {rs[0]['quality']['ndcg10']} | {rs[0]['quality']['recall100_qrels']} | "
              f"{med(p50):.1f} ({', '.join(map(str, p50))}) | {med(p90):.1f} | {med(q):,.0f} ({', '.join(f'{x:,.0f}' for x in q)}) | {rs[-1].get('rss_gib_id')} |")
print()
# NQ vector (bench/nq/measure.py)
print("| Tag | recall@10 | p50 / p90 ms | q/s at 1 / 4 / 16 |"); print("| --- | ---: | --- | --- |")
for f in ["pl3-nq", "pl3-qdrant"]:
    try:
        for l in open(f"{D}/{f}.jsonl"):
            d = json.loads(l)
            if "recall10_exact" in d.get("quality", {}):
                print(f"| {d['tag']} | {d['quality']['recall10_exact']} | {d['latency_ms']['p50']} / {d['latency_ms']['p90']} | {d['qps']['1']} / {d['qps']['4']} / {d['qps']['16']} |")
    except FileNotFoundError:
        pass
print()
# memory caps
for f in ["pl3-caps", "pl3-caps-qdrant"]:
    try:
        for l in open(f"{D}/{f}.jsonl"):
            d = json.loads(l); print(f"cap: {d['tag']} p50 {d['latency_ms']['p50']} ms, q/s {d['qps']}")
    except FileNotFoundError:
        pass
print()
# NB1
for f in ["pl3-nb1", "pl3-nb1-qdrant"]:
    try:
        for l in open(f"{D}/{f}.jsonl"):
            d = json.loads(l)
            if "latency_ms" in d and d.get("filter"):
                print(f"nb1 {d['engine']} {d['tag']} {d['filter']} knob={d.get('knob')} target={d.get('target')} recall={d.get('recall10')} "
                      f"p50/p90={d['latency_ms'].get('p50')}/{d['latency_ms'].get('p90')} q/s={d.get('qps16')}")
    except FileNotFoundError:
        pass
