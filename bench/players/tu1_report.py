"""Round TU1 report: python3 tu1_report.py RESULTS_DIR  (the probe-ARM-HHMMSS directories of tu1_probe.sh)."""
import glob
import json
import os
import re
import statistics
import sys

rows = []
for d in sorted(glob.glob(os.path.join(sys.argv[1], "probe-*")), key=lambda p: os.path.basename(p).split("-")[-1]):
    arm = os.path.basename(d).split("-")[1]
    if not os.path.exists(os.path.join(d, "probe.log")):
        continue
    line = [l for l in open(os.path.join(d, "probe.log")) if l.startswith("RESULT")]
    if not line:
        continue
    r = json.loads(line[-1][7:])
    r["arm"] = arm
    rows.append(r)
cols = ["time_to_usable_s", "build_ended_s", "queries_over_horizon", "during_qps", "during_p90", "after_qps", "after_p90", "recall10", "rss_peak_gib"]
print("arm", *cols, "build_wall_s", "steady_q16_med", "steady_p90", sep=" | ")
for r in rows:
    b = (r["build"] or [{}])[0] or {}
    print(r["arm"], *[r.get(c) for c in cols], round(b.get("build_wall_seconds") or 0), statistics.median(r["steady_q16"]), r["steady_latency"]["p90"], sep=" | ")
for arm in sorted({r["arm"] for r in rows}):
    sel = [r for r in rows if r["arm"] == arm]
    print("median", arm, *[statistics.median([r[c] for r in sel if r.get(c) is not None]) for c in cols], sep=" | ")
