# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.4"]
# ///
"""Round TF2: summarize tf2_pairs.sh runs. usage: tf2_analyze.py RUNS_DIR PREFIX CASE..."""
import json, sys
from pathlib import Path
import numpy as np

runs, prefix, cases = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
rng = np.random.default_rng(2)
for case in cases:
    rows = [json.loads(l) for l in (runs / f"{prefix}-{case}" / "rows.jsonl").read_text().splitlines()]
    arm = {a: {r["q"]: r for r in rows if r["arm"] == a} for a in ("base", "cand")}
    qs = sorted(set(arm["base"]) & set(arm["cand"]))
    b = np.array([arm["base"][q]["ms"] for q in qs]); c = np.array([arm["cand"][q]["ms"] for q in qs])
    ratios = [np.median(c[i]) / np.median(b[i]) for i in (rng.integers(0, len(qs), len(qs)) for _ in range(2000))]
    same = all(arm["base"][q]["ids"] == arm["cand"][q]["ids"] and arm["base"][q]["distances"] == arm["cand"][q]["distances"] for q in qs)
    mb = lambda a: np.median([arm[a][q]["bytes"] for q in qs]) / 1e6
    gets = lambda a: np.median([arm[a][q]["gets"] for q in qs])
    print(f"{case}: n={len(qs)} p50 base {np.median(b):.1f} cand {np.median(c):.1f} p90 base {np.percentile(b,90):.1f} cand {np.percentile(c,90):.1f} "
          f"ratio {np.median(c)/np.median(b):.3f} ({np.percentile(ratios,2.5):.3f}-{np.percentile(ratios,97.5):.3f}) "
          f"MB {mb('base'):.1f}/{mb('cand'):.1f} GETs {gets('base'):.0f}/{gets('cand'):.0f} identical={same}")
