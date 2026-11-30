"""Per-run read statistics from measure.py outputs (TRACE_HEDGE lines): reads over 100 ms, slowest read, hedges."""
import json, re, sys, statistics
for p in sys.argv[1:]:
    d = json.load(open(p))
    print(p, "p50 %.0f p90 %.0f" % (d["summary"]["p50"], d["summary"]["p90"]))
    for r in d["rows"]:
        el, hed = [], 0
        for l in r["trace"].splitlines():
            if l.startswith("TRACE_HEDGE"):
                f = l.split()
                el.append(int(f[5])); hed += int(f[6]) >= 0
        q = re.search(r"QUERY snapshot=(\d+)us exec=(\d+)us", r["trace"])
        print("  %5.0f ms  reads=%3d over100=%2d max=%4d hedged=%2d snap=%s exec=%s" % (
            r["ms"], len(el), sum(e >= 100 for e in el), max(el, default=0), hed,
            int(q[1]) // 1000 if q else "-", int(q[2]) // 1000 if q else "-"))
