"""Round GC1: print the table of gc1_drive.py runs. Usage: python3 gc1_report.py gc1.jsonl [PEAKS.txt]
PEAKS.txt, if given, has lines `LABEL peak_gib steady_gib` (VmHWM and VmRSS of each run's server)."""
import json
import statistics as st
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
peaks = {}
if len(sys.argv) > 2:
    for line in open(sys.argv[2]):
        f = line.split()
        if len(f) == 3:
            peaks[f[0]] = (f[1], f[2])
runs = {}
for r in rows:
    runs.setdefault(r["label"], {})[r["phase"]] = r
print("| Run | Build CPU s | Build wall s | During: q/s | p90 ms | Minstr/query | Steady: q/s | p90 ms | Minstr/query | Recall@10 | Peak GiB | Steady GiB |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
table = []
for lab, p in runs.items():
    d, s = p.get("during"), p.get("steady")
    if not (d and s):
        continue
    b = (s.get("build") or [{}])[0]
    row = [lab, b.get("build_cpu_seconds"), b.get("build_wall_seconds"), d["q16_id"]["qps"], d["latency_id"]["p90"],
           round(d["q16_id"].get("instr_per_query", 0) / 1e6, 1), s["q16_id"]["qps"], s["latency_id"]["p90"],
           round(s["q16_id"].get("instr_per_query", 0) / 1e6, 1), s.get("recall10"), *peaks.get(lab, ("", ""))]
    table.append(row)
    print("| " + " | ".join("" if x is None else (f"{x:.1f}" if isinstance(x, float) and x > 5 else str(x)) for x in row) + " |")
for arm in ("base", "cand"):
    sel = [r for r in table if r[0].startswith(arm[0]) and r[0] != "run0"]
    if sel:
        med = [st.median(float(r[i]) for r in sel if r[i] not in (None, "")) for i in range(1, 10)]
        print("| **median " + arm + "** | " + " | ".join(f"{m:.1f}" if m > 5 else f"{m:.4f}" for m in med) + " | | |")
