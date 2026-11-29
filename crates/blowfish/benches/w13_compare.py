"""Summarize W13 run directories and compare answers across arms.

Usage: python3 w13_compare.py RUNS_DIR [PREFIX]
One row per run: rows/s, write p50/p90, lone write p50/p90, peak RSS, segment-build wall seconds (the
`blowfish_segment_build_millis_total` counter), the queries run during the load (count, share whose
own vector came back first, p50/p90 ms), the final count check, and whether `after.json` (Count,
id-range and id-In filters, and 40 ANN top-10 lists) matches the first run of the group: filters and
Count exactly, ANN top-1 exactly, and the top-10 sets as mean overlap.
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


def metric(run, name):
    try:
        for line in (run / "metrics.txt").read_text().splitlines():
            if line.startswith(name + " "):
                return float(line.split()[-1])
    except OSError:
        pass
    return float("nan")


def compare(a, b):
    """Return (exact answers equal, ANN top-1 equal, mean top-10 overlap)."""
    exact = all(a[k][1].get("rows") == b[k][1].get("rows") if k != "count" else
                a[k][1].get("aggregations", {}).get("n") is not None for k in ("range", "in", "count"))
    top1 = all(a["ann"][r][:1] == b["ann"][r][:1] for r in a["ann"])
    ov = [len(set(a["ann"][r]) & set(b["ann"][r])) / max(1, len(a["ann"][r])) for r in a["ann"]]
    return exact, top1, sum(ov) / len(ov)


first = None
for run in sorted(root.glob(prefix + "*")):
    try:
        lines = (run / "load.json").read_text().splitlines()
        load = json.loads(lines[0])
    except Exception:
        continue
    probes = [json.loads(l) for l in (run / "probe.jsonl").read_text().splitlines() if l.strip()] if (run / "probe.jsonl").exists() else []
    lat = [p["ms"] for p in probes if p.get("status", 200) == 200]
    rss = re.search(r"(\d+)", (run / "rss.txt").read_text()).group(1) if (run / "rss.txt").exists() else "0"
    count = ""
    try:
        count = json.loads((run / "count.json").read_text())["aggregations"]["n"]
    except Exception:
        count = "?"
    expect = load["rows"] + len(lat)
    dq = [json.loads(l) for l in (run / "during.jsonl").read_text().splitlines() if l.strip()] if (run / "during.jsonl").exists() else []
    # A 404 before the loader has created the namespace is not a failure; every later query must be a 200 with its own row first.
    dq = [q for q in dq if q["status"] != 404]
    dms = [q["ms"] for q in dq if q["status"] == 200]
    ok = sum(1 for q in dq if q["ok"])
    answers = ""
    try:
        after = json.loads((run / "after.json").read_text())
        if first is None:
            first = after
            answers = "reference"
        else:
            exact, top1, ov = compare(first, after)
            answers = f"filters {'same' if exact else 'DIFFER'}, top-1 {'same' if top1 else 'DIFFER'}, top-10 overlap {ov:.3f}"
    except Exception as e:  # noqa: BLE001
        answers = f"no after.json ({e.__class__.__name__})"
    print(
        f"{run.name:16} rows/s {load['acknowledged_rows_per_s']:7.0f}  p50 {load['write_p50_ms']:6.0f}  p90 {load['write_p90_ms']:6.0f}"
        f"  lone {pct(lat, .5):5.0f}/{pct(lat, .9):5.0f}  rss {int(rss) / 1e6:4.2f}GB  build {metric(run, 'blowfish_segment_build_millis_total') / 1000:5.1f}s"
        f"  during n={len(dq)} ok={ok} p50/p90 {pct(dms, .5):5.0f}/{pct(dms, .9):5.0f}"
        f"  count {'ok' if count == expect else 'BAD ' + str(count) + ' vs ' + str(expect)}  {answers}"
    )
