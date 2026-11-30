"""Summarize c54_probe matrix output: per size and connection state, p50/p90 of time to headers,
body time (total minus headers), and total per GET, plus the wave's wall time (median).
Usage: analyze_matrix.py matrix.jsonl [strace.txt]
With a strace log (-ttt, trace=connect plus failed writes), also counts connect() calls to port 443 and
write errors (EPIPE, ECONNRESET) inside each wave's [t0, t1]."""
import json, re, statistics, sys
from collections import defaultdict

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))]

waves = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
ev = []
if len(sys.argv) > 2:
    for line in open(sys.argv[2]):
        m = re.match(r"(?:\[pid\s+\d+\]\s+|\d+\s+)?(\d+\.\d+)\s+(\w+)\((.*)\)\s+=\s+(-?\d+)(?:\s+(E\w+))?", line)
        if m:
            t, call, args, ret, err = float(m[1]), m[2], m[3], m[4], m[5]
            if call == "connect" and "htons(443)" in args:
                ev.append((t, "connect"))
            elif err in ("EPIPE", "ECONNRESET"):
                ev.append((t, err))
cells = defaultdict(list)
for w in waves:
    cells[(w["len"], w["state"])].append(w)
order = ["new", "hot", "g1", "g3", "g7", "g15"]
print(f"{'size':>7} {'state':>5} {'n':>4} | {'hdr p50/p90':>13} | {'body p50/p90':>13} | {'total p50/p90':>14} | wave p50 | connects/wave | epipe+reset/wave")
for (ln, st) in sorted(cells, key=lambda k: (k[0], order.index(k[1]))):
    ws = cells[(ln, st)]
    hdr = [x for w in ws for x in w["hdr"]]
    tot = [x for w in ws for x in w["tot"]]
    body = [t - h for h, t in zip(hdr, tot)]
    extra = ""
    if ev:
        c = sum(1 for w in ws for t, k in ev if k == "connect" and w["t0"] - 0.002 <= t <= w["t1"])
        e = sum(1 for w in ws for t, k in ev if k != "connect" and w["t0"] - 0.002 <= t <= w["t1"])
        extra = f" | {c / len(ws):13.1f} | {e / len(ws):8.2f}"
    print(f"{ln:>7} {st:>5} {len(ws):>4} | {pct(hdr,50):6.1f}/{pct(hdr,90):<6.1f} | {pct(body,50):6.1f}/{pct(body,90):<6.1f} | "
          f"{pct(tot,50):6.1f}/{pct(tot,90):<7.1f} | {statistics.median(w['wave_ms'] for w in ws):8.1f}{extra}")
