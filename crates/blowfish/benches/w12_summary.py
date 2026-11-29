"""Summarize W12 run directories: one row per run (rows/s, write p50/p90, lone write p50/p90, peak RSS, count check).

Usage: python3 w12_summary.py RUNS_DIR [PREFIX]   (RUNS_DIR holds the w11_run.sh outputs)
"""
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
prefix = sys.argv[2] if len(sys.argv) > 2 else ""


def pct(values, q):
    values = sorted(values)
    return values[int((len(values) - 1) * q)] if values else float("nan")


for run in sorted(root.glob(prefix + "*")):
    try:
        lines = (run / "load.json").read_text().splitlines()
        load = json.loads(lines[0])
        summary = json.loads(lines[-1])
    except Exception:
        continue
    probes = [json.loads(l) for l in (run / "probe.jsonl").read_text().splitlines() if l.strip()] if (run / "probe.jsonl").exists() else []
    lat = [p.get("ms", p.get("latency_ms")) for p in probes if p.get("status", 200) == 200]
    lat = [x for x in lat if x is not None]
    rss = re.search(r"(\d+)", (run / "rss.txt").read_text()).group(1) if (run / "rss.txt").exists() else "0"
    count = ""
    if (run / "count.json").exists():
        try:
            count = json.loads((run / "count.json").read_text())["aggregations"]["n"]
        except Exception:
            count = "?"
    expect = load["rows"] + len(lat)
    stages = summary.get("stages", {})
    mean = lambda k: round(stages[k]["mean_ms"], 1) if k in stages else ""
    print(
        f"{run.name:22} rows/s {load['acknowledged_rows_per_s']:8.0f}  p50 {load['write_p50_ms']:7.0f}  p90 {load['write_p90_ms']:7.0f}"
        f"  retries {load['retries']:3}  lone p50/p90 {pct(lat, .5):6.0f}/{pct(lat, .9):6.0f} (n={len(lat)})"
        f"  rss {int(rss) / 1e6:5.2f} GB  count {count} {'ok' if count == expect else 'EXPECTED ' + str(expect)}"
        f"  lock {mean('commit.state_lock')} prep {mean('commit.prepare')} replay {mean('commit.replay')} commit {mean('commit.append')}"
    )
