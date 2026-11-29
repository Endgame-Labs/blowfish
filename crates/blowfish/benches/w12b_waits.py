"""Where did each write's time go? Reads w11_run.sh outputs (requests.jsonl): 429 counts, advertised Retry-After,
and how much of the slow tail is retry sleep.

Usage: python3 w12b_waits.py RUNS_DIR [PREFIX]
Per run: requests, those that got a 429, 429 attempts, Retry-After min/p50/max (ms), mean sleep per 429 request,
total_ms p50/p90/p99 (sleeps included), final-attempt http_ms p50/p90 (queueing plus service, no sleeps), and the
share of requests above the total p90 that slept at least once.
"""
import json
import sys
from pathlib import Path


def pct(values, q):
    values = sorted(values)
    return values[int((len(values) - 1) * q)] if values else float("nan")


root = Path(sys.argv[1])
prefix = sys.argv[2] if len(sys.argv) > 2 else ""
for run in sorted(root.glob(prefix + "*")):
    f = run / "requests.jsonl"
    if not f.exists():
        continue
    reqs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if not reqs:
        continue
    total = [r["total_ms"] for r in reqs]
    last = [r["attempts"][-1]["http_ms"] for r in reqs]
    hit = [r for r in reqs if any(a["status"] == 429 for a in r["attempts"])]
    advised = [float(a["retry_after_ms"]) for r in reqs for a in r["attempts"] if a["status"] == 429 and a.get("retry_after_ms")]
    p90 = pct(total, 0.9)
    slow = [r for r in reqs if r["total_ms"] > p90]
    slow_slept = sum(1 for r in slow if r["retry_sleep_ms"] > 0)
    attempts = sum(1 for r in reqs for a in r["attempts"] if a["status"] == 429)
    mean_sleep = sum(r["retry_sleep_ms"] for r in hit) / len(hit) if hit else 0
    print(
        f"{run.name:24} n={len(reqs)} 429-requests={len(hit)} 429s={attempts} "
        f"retry-after ms min/p50/max={min(advised, default=0):.0f}/{pct(advised, .5):.0f}/{max(advised, default=0):.0f} "
        f"mean sleep {mean_sleep:.0f} ms | total p50/p90/p99 {pct(total, .5):.0f}/{p90:.0f}/{pct(total, .99):.0f} "
        f"| last-attempt p50/p90 {pct(last, .5):.0f}/{pct(last, .9):.0f} | above p90: {slow_slept}/{len(slow)} slept"
    )
