"""Round RV2: one markdown row per (delete set, arm) from a run.sh host's logs and results.

Usage: python3 summarize.py [ROOT]    (default ~/rv1)
"""

import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/rv1").expanduser()


def last_json(path):
    try:
        lines = [l for l in path.read_text().splitlines() if l.startswith("{")]
        return json.loads(lines[-1]) if lines else None
    except FileNotFoundError:
        return None


rows = []
for q in sorted((root / "results").glob("*.quality.json")):
    tag, mode = re.match(r"(.+)-(none|repack|recluster)\.quality\.json", q.name).groups()
    qual = last_json(q)
    if qual is None:
        continue
    step = last_json(root / "logs" / f"step-{tag}-{mode}-warm.json") or {}
    warm = last_json(root / "results" / f"{tag}-{mode}-warm.jsonl") or {}
    cold = last_json(root / "results" / f"{tag}-{mode}-cold.jsonl") or {}
    inv = (root / "logs" / f"inv-{tag}-{mode}.txt")
    total = re.search(r"total\s+([\d.]+) GB", inv.read_text()).group(1) if inv.exists() else ""
    desc = last_json(root / "logs" / f"describe-{tag}-{mode}.json") or {}
    detail = step.get("detail", {})
    lat = warm.get("latency_ms", {})
    clat = cold.get("latency_ms", {})
    rows.append(
        f"| {tag} | {mode} | {step.get('seconds', '')} | {round(step.get('write_bytes', 0) / 1e9, 2) if step else ''} | "
        f"{step.get('peak_rss_mib', '')} | {total} | {detail.get('rows_after', detail.get('rows', ''))} | "
        f"{qual['recall10']} | {qual['recall100']} | {lat.get('p50', '')} / {lat.get('p90', '')} | "
        f"{warm.get('qps', {}).get('16', '')} | {clat.get('first_query', '') and ''}{clat.get('p50', '')} / {clat.get('p90', '')} |"
    )
print("| deleted | arm | seconds | GB written | peak RSS MiB | settled GB | tier rows | recall@10 | recall@100 | warm p50 / p90 ms | q/s (16) | cold p50 / p90 ms |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
print("\n".join(rows))

print()
print("| deleted | arm | cold p50 / p90 ms, each run |")
print("|---|---|---|")
for c in sorted((root / "results").glob("*-cold.jsonl")):
    tag, mode = re.match(r"(.+)-(none|repack|recluster)-cold\.jsonl", c.name).groups()
    runs = [json.loads(l)["latency_ms"] for l in c.read_text().splitlines() if l.startswith("{")]
    print(f"| {tag} | {mode} | " + "; ".join(f"{r['p50']} / {r['p90']}" for r in runs) + " |")
