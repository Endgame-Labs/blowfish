"""Summarize w12b_sample.py output per run: RSS at its peak, the unindexed tail then, and the tail's own maximum.

Usage: python3 w12b_peak.py RUNS_DIR [PREFIX]
Prints per run: peak RSS (GB) and when, the unindexed bytes and rows at that moment, max unindexed bytes,
and mean RSS per GB of unindexed tail across samples (a slope of RSS on unindexed bytes).
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
prefix = sys.argv[2] if len(sys.argv) > 2 else ""
for run in sorted(root.glob(prefix + "*")):
    f = run / "samples.jsonl"
    if not f.exists():
        continue
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "rss_kb" in r]
    if not rows:
        continue
    peak = max(rows, key=lambda r: r["rss_kb"])
    tail = max(rows, key=lambda r: r.get("unindexed_bytes", 0))
    n = len(rows)
    xs = [r.get("unindexed_bytes", 0) / 1e9 for r in rows]
    ys = [r["rss_kb"] / 1e6 for r in rows]
    mx, my = sum(xs) / n, sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var if var else float("nan")
    print(
        f"{run.name:24} peak RSS {peak['rss_kb'] / 1e6:5.2f} GB at t={peak['t']:6.1f}s "
        f"(tail {peak.get('unindexed_bytes', 0) / 1e9:4.2f} GB, {peak.get('unindexed_rows', 0)} rows)  "
        f"max tail {tail.get('unindexed_bytes', 0) / 1e9:4.2f} GB  slope {slope:4.2f} GB RSS per GB tail  n={n}"
    )
