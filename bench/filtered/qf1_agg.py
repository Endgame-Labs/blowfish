"""Round QF1: median q/s and lowest recall per (filter, arm) from qf1_pair.sh's lines. Usage: qf1_agg.py results.jsonl TAG_PREFIX"""
import json, statistics, sys, collections
rows = collections.defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    if not r["tag"].startswith(sys.argv[2]):
        continue
    arm = r["tag"].rsplit("-r", 1)[0].rsplit("-", 1)[1]
    rows[(r["filter"], arm)].append(r)
filters = sorted({f for f, _ in rows})
print("filter | base q/s | cand q/s | ratio | base recall | cand recall")
for f in filters:
    b, c = rows.get((f, "base"), []), rows.get((f, "cand"), [])
    if not b or not c:
        continue
    bq, cq = statistics.median(x["qps_median"] for x in b), statistics.median(x["qps_median"] for x in c)
    print(f"{f} | {bq:.0f} | {cq:.0f} | {cq / bq:.3f} | {min(x['recall10'] for x in b):.4f} | {min(x['recall10'] for x in c):.4f}  (passes {[round(x['qps_median']) for x in b]} / {[round(x['qps_median']) for x in c]})")
