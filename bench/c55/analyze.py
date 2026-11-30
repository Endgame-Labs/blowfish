"""Round C55: summarize c54_probe layout output. Usage: uv run python bench/c55/analyze.py layout.jsonl"""
import json, sys, statistics as st

def pct(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p / 100 * len(v)))]

rows = [json.loads(l) for l in open(sys.argv[1])]
cold = [x for r in rows for x in r["hdr1"]]
print(f"first reads (cold, new sockets): n={len(cold)} p50={pct(cold,50):.0f} p90={pct(cold,90):.0f}")
print("gap_ms first second  off_KiB label   n  p50  p90  | save_vs_far_p50")
far = {}
for r in rows:
    if r["label"] == "far":
        far[(r["gap_ms"], r["first_len"])] = pct(r["hdr2"], 50)
for r in sorted(rows, key=lambda r: (r["gap_ms"], r["first_len"], r["second_len"], r["label"], r["off"])):
    f = far.get((r["gap_ms"], r["first_len"]))
    h = r["hdr2"]
    print(f"{r['gap_ms']:>5} {r['first_len']>>10:>5}K {r['second_len']>>10:>5}K {r['off']>>10:>7} {r['label']:<7} {len(h):>3} {pct(h,50):>4.0f} {pct(h,90):>4.0f}  | {f - pct(h,50) if f else float('nan'):>5.0f}")
