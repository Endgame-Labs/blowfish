"""Round C58: median-of-reps summary of ab3.sh outputs. Usage: summarize.py OUTDIR CLIENTS TAG [TAG ...]"""
import json, statistics, sys
from pathlib import Path
d, clients, tags = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
base = None
for t in tags:
    rows = [json.loads(f.read_text())["summary"] for f in sorted(d.glob(f"{t}-r*-c{clients}.json"))]
    if not rows:
        continue
    p50 = [r["p50"] for r in rows]; p90 = [r["p90"] for r in rows]; cpu = [r["cpu_total_ms_per_query"] for r in rows]
    m = lambda x: statistics.median(x)
    line = f"{t} n={len(rows)} p50 {m(p50):.0f} (min {min(p50):.0f} max {max(p50):.0f}) p90 {m(p90):.0f} cpu/query {m(cpu):.0f} (min {min(cpu):.0f} max {max(cpu):.0f}) env={rows[0]['env']}"
    if base is None:
        base = (m(p50), m(cpu))
    else:
        line += f"  vs first: p50 {base[0] / m(p50):.2f}x cpu {base[1] / m(cpu):.2f}x"
    print(line)
