"""Round HD1: one line per run of hd1_drive.py (results/hd1.jsonl): q/s, millions of instructions and CPU ms per query,
p50 and p90, and RSS, for hybrid id-only, hydrated (2,000-query replay), and hydrated over all 3,452 test queries."""
import json
import sys

for line in open(sys.argv[1]):
    d = json.loads(line)
    out = [d["label"]]
    for k in ("hybrid_id", "hybrid_hydrated", "hybrid_hydrated_all"):
        q = d.get("q16_" + k)
        if not q:
            continue
        lat = d.get("latency_" + k)
        out.append(
            f"{k.replace('hybrid_', '')}: {q['qps']} q/s, {q['instr_per_query'] / 1e6:.1f}M, {q['cpu_ms_per_query']} ms"
            + (f", p50/p90 {lat['p50']}/{lat['p90']}" if lat else "")
            + (f", cache {q['cache_delta']}" if "cache_delta" in q else "")
        )
    m = d.get("mem_hybrid_hydrated_all") or d["mem_hybrid_hydrated"]
    out.append(f"HWM {m['VmHWM']} RSS {m['VmRSS']}")
    if "unfused_mismatches_of_300" in d:
        out.append(f"unfused mismatches {d['unfused_mismatches_of_300']}")
    print(" | ".join(out))
