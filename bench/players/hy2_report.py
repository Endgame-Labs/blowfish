"""Round HY2: tables from hy2.jsonl. Usage: uv run python hy2_report.py hy2.jsonl

Timing rows of each arm are averaged over the arm's runs (ABBA gives two each) and shown main -> cand; digests are checked
for equality across every run of the same consistency and shape.
"""

import json
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1])]
timing, digests = defaultdict(list), defaultdict(set)
for r in rows:
    if r["kind"] == "digest":
        digests[(r["consistency"], r["shape"])].add(r["sha256"])
    else:
        timing[(r["consistency"], r["shape"], r["clients"], r["arm"])].append(r)


def mean(key, field):
    runs = timing[key]
    return sum(r[field] for r in runs) / len(runs) if runs else float("nan")


print("| Consistency | Shape | Clients | p50 ms | p90 ms | p99 ms | q/s | p50 ratio | q/s ratio |")
print("| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: |")
for c in ("eventual", "strong"):
    for shape in ("hybrid", "vector", "bm25"):
        for n in (1, 4, 16):
            m, v = (c, shape, n, "main"), (c, shape, n, "cand")
            f = lambda k: f"{mean(m, k):.1f} -> {mean(v, k):.1f}"
            print(f"| {c} | {shape} | {n} | {f('p50')} | {f('p90')} | {f('p99')} | {f('qps')} | "
                  f"{mean(m, 'p50') / mean(v, 'p50'):.2f}x | {mean(v, 'qps') / mean(m, 'qps'):.2f}x |")
print()
for k, v in sorted(digests.items()):
    print(k, "identical" if len(v) == 1 else f"DIFFERENT {sorted(v)}", sorted(v)[0][:16])
