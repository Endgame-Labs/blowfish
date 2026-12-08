"""Round BM8: tables from bm8.jsonl. Usage: uv run python bm8_report.py bm8.jsonl [SKIP_LINES]

Timing rows of each arm are averaged over its runs (ABBA gives two each) and shown main -> cand; digests are checked for
equality across every run of the same consistency and shape. SKIP_LINES drops the first lines (earlier trial runs).
"""

import json
import sys
from collections import defaultdict

skip = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rows = [json.loads(line) for line in open(sys.argv[1])][skip:]
timing, digests = defaultdict(list), defaultdict(set)
for r in rows:
    if r["kind"] == "digest":
        digests[(r["consistency"], r["shape"])].add(r["sha256"])
    else:
        timing[(r["consistency"], r["shape"], r["clients"], r["arm"])].append(r)


def mean(key, field):
    runs = timing[key]
    return sum(r[field] for r in runs) / len(runs) if runs else float("nan")


print("| Consistency | Shape | Clients | p50 ms (main -> BM8) | p90 ms | p99 ms | q/s | p50 ratio | q/s ratio |")
print("| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: |")
shapes = sorted({k[1] for k in timing})
for c in sorted({k[0] for k in timing}):
    for shape in shapes:
        for n in (1, 4, 16):
            m, v = (c, shape, n, "main"), (c, shape, n, "cand")
            if not timing[m] or not timing[v]:
                continue
            cells = [f"{mean(m, f):.1f} -> {mean(v, f):.1f}" for f in ("p50", "p90", "p99", "qps")]
            print(f"| {c} | {shape} | {n} | " + " | ".join(cells) + f" | {mean(m, 'p50') / mean(v, 'p50'):.2f}x | {mean(v, 'qps') / mean(m, 'qps'):.2f}x |")
print()
for (c, shape), shas in sorted(digests.items()):
    print(f"digest {c} {shape}: {'identical' if len(shas) == 1 else 'DIFFER'} ({', '.join(s[:16] for s in sorted(shas))})")
