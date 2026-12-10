"""Round RB1: print a run's timeline from rb1_arm.sh's samples.txt: RSS, the range cache's memory tier by block class, and the
row blocks' hit counters (every `step` samples), then the peaks. usage: rb1_report.py samples.txt [step]"""
import re
import sys

GIB = 1 << 30
rows = []
for line in open(sys.argv[1]):
    t = line.split()[0]
    d = {m.group(1): float(m.group(2)) for m in re.finditer(r'((?:VmRSS|VmHWM|RssAnon):|[a-z_]+(?:\{[^}]*\})?)=?\s*([0-9.e+]+)', line) if m.group(1)}
    kv = dict((k.rstrip(':'), v) for k, v in d.items())
    rows.append((int(t), kv))
t0 = rows[0][0]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 6
print("  t_s  rss_gib  anon_gib  rows_gib  sparse_gib  full_gib  exact_gib  mem_gib  rows_hit%")
peak = {}
for i, (t, kv) in enumerate(rows):
    g = lambda k: kv.get(k, 0.0)
    rss = g("VmRSS") * 1024 / GIB
    cls = {c: g('cache_class_bytes{block="%s"}' % c) / GIB for c in ("rows", "sparse", "full", "exact")}
    mem = g('cache_bytes{tier="memory"}') / GIB
    h, m = g('cache_class_blocks_total{block="rows",result="memory"}'), g('cache_class_blocks_total{block="rows",result="miss"}')
    d = g('cache_class_blocks_total{block="rows",result="disk"}')
    for k, v in (("rss", rss), ("rows", cls["rows"]), ("mem", mem)):
        if v > peak.get(k, (0, 0))[0]:
            peak[k] = (v, t - t0)
    if i % step == 0:
        print(f"{t - t0:5d} {rss:8.2f} {g('RssAnon') * 1024 / GIB:9.2f} {cls['rows']:9.2f} {cls['sparse']:11.2f} {cls['full']:9.2f} {cls['exact']:10.2f} {mem:8.2f} {100 * h / max(1, h + m + d):9.1f}")
print("peaks (value GiB, at s):", {k: (round(v, 2), s) for k, (v, s) in peak.items()})
print("final VmHWM GiB:", round(rows[-1][1].get("VmHWM", 0) * 1024 / GIB, 2), " last rows GiB:", round(rows[-1][1].get('cache_class_bytes{block="rows"}', 0) / GIB, 3))
