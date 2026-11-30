"""Round C54: pair baseline and candidate outputs of measure.py (same arm, same queries).
Usage: compare.py ARM base-round1.json cand-round1.json [base-round2.json cand-round2.json ...]
Prints p50/p90 per round and pooled, the ratio, mean new connections when recorded, and whether every
query's answers (IDs and distances) match between the two sides."""
import json, sys

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))]

arm, files = sys.argv[1], sys.argv[2:]
side = {"base": [], "cand": []}
same = True
for i in range(0, len(files), 2):
    b, c = (json.load(open(f))["rows"] for f in files[i:i + 2])
    side["base"] += b; side["cand"] += c
    for rb, rc in zip(b, c):
        if rb["query_id"] != rc["query_id"] or rb["ids"] != rc["ids"] or rb["dists"] != rc["dists"]:
            same = False
    print(f"round {i // 2 + 1}: base p50 {pct([r['ms'] for r in b], 50):.0f} p90 {pct([r['ms'] for r in b], 90):.0f}"
          f"   cand p50 {pct([r['ms'] for r in c], 50):.0f} p90 {pct([r['ms'] for r in c], 90):.0f}")
p = {k: (pct([r["ms"] for r in v], 50), pct([r["ms"] for r in v], 90), len(v)) for k, v in side.items()}
print(f"{arm}: n={p['base'][2]} base {p['base'][0]:.1f} / {p['base'][1]:.1f}  cand {p['cand'][0]:.1f} / {p['cand'][1]:.1f}"
      f"  p50 ratio {p['base'][0] / p['cand'][0]:.3f}  p90 ratio {p['base'][1] / p['cand'][1]:.3f}  answers identical: {same}")
for k, v in side.items():
    c = [r["connects"] for r in v if r.get("connects") is not None]
    if c:
        print(f"  {k}: mean new connections per query {sum(c) / len(c):.1f}")
