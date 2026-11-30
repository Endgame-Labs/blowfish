"""Phase breakdown and client timeline for one LABEL-timeline.jsonl from cutover.py.
Usage: python3 phases.py FILE"""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
polls = [r for r in rows if r["kind"] == "poll" and "graphs" in r]
drives = [r for r in rows if r["kind"] == "drive" and "p50" in r]
inst = [r["t"] for r in rows if r["kind"] == "installed"][::2]  # each event is printed once per file line
inst = sorted(set(inst))
serv = sorted(set(r["t"] for r in rows if r["kind"] == "serving"))
print("events:", [(r["kind"], r["t"]) for r in rows if r["kind"] not in ("poll", "drive")][:40])
for n, t0 in enumerate(inst[:2], 1):
    # the graph list after the install: first poll with building, first with calibration, serving event
    after = [p for p in polls if p["t"] > t0]
    b = next((p["t"] for p in after if any(g["building"] for g in p["graphs"])), None)
    c = next((p["t"] for p in after if any(g["cal"] for g in p["graphs"])), None)
    s = next((t for t in serv if t > t0), None)
    print(f"cutover {n}: installed {t0}; build starts +{b and round(b - t0)}s; graph built +{c and round(c - t0)}s; serving +{s and round(s - t0)}s")
    end = s or t0 + 1800
    win = [d for d in drives if t0 - 60 <= d["t"] <= end + 60]
    base = [d for d in drives if t0 - 120 <= d["t"] < t0 - 20]
    for name, sel in (("before", base), ("window", [d for d in win if t0 <= d["t"] <= end]), ("after", [d for d in drives if end + 10 <= d["t"] <= end + 100])):
        if sel:
            f = lambda k: round(sum(d[k] for d in sel) / len(sel), 2)
            print(f"  {name}: n={len(sel)} qps {f('qps')} p50 {f('p50')} p90 {f('p90')} p99 {f('p99')} recall {f('recall')} cpu_us/q {f('cpu_us_per_query')} rss_max {max(d['rss_mib'] for d in sel)}")
