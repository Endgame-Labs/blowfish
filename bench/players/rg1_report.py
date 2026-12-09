"""Round RG1: tables from rg1.jsonl (one line per pass of rg1_drive.py). usage: uv run python rg1_report.py rg1.jsonl"""
import json
import statistics as st
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(dict)  # (pair, arm, phase) -> row
for r in rows:
    lab = r["label"]
    if lab.startswith("fill"):
        continue
    pair, arm = lab.split("-", 1)
    by[(pair, arm, r["phase"])] = r
pairs = sorted({k[0] for k in by})
for phase in ("steady", "during"):
    print(f"\n### {phase}\n")
    print("| Pair | Shape | main q/s | v0.1.156 q/s | main / 156 | main cycles/q (M) | 156 cycles/q (M) | main instr/q (M) | 156 instr/q (M) | main CPU ms/q | 156 CPU ms/q | main p50 ms | 156 p50 ms |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    med = defaultdict(list)
    for p in pairs:
        m, o = by.get((p, "main", phase)), by.get((p, "156", phase))
        if not m or not o:
            continue
        for key, name in (("id", "id-only"), ("hydrated", "hydrated")):
            a, b = m[f"q16_{key}"], o[f"q16_{key}"]
            ratio = a["qps"] / b["qps"]
            med[key].append((ratio, a["qps"], b["qps"], a["cycles_per_query"] / b["cycles_per_query"], a["instr_per_query"] / b["instr_per_query"]))
            print(f"| {p} | {name} | {a['qps']} | {b['qps']} | {ratio:.3f} | {a['cycles_per_query']/1e6:.1f} | {b['cycles_per_query']/1e6:.1f} | "
                  f"{a['instr_per_query']/1e6:.1f} | {b['instr_per_query']/1e6:.1f} | {a['cpu_ms_per_query']} | {b['cpu_ms_per_query']} | "
                  f"{m['latency_'+key]['p50']} | {o['latency_'+key]['p50']} |")
    for key, v in med.items():
        print(f"\n{key}: median q/s ratio {st.median(x[0] for x in v):.3f}, median cycles ratio {st.median(x[3] for x in v):.3f}, "
              f"median instr ratio {st.median(x[4] for x in v):.3f}; main q/s {[x[1] for x in v]}, 156 q/s {[x[2] for x in v]}")
