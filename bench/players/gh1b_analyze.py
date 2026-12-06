"""Round GH1b: read the per-sample lines of the replay (`gh1x HASH TRIAL GRAPH IVF`) from one or more runs.

Usage: python gh1b_analyze.py LABEL=samples.txt [LABEL=samples.txt ...]
Prints, per run and effort: samples, distinct queries, mean graph recall, mean IVF recall, mean gap with its standard error, and
the first 512 samples' gap (the controller's first full window). Then, for every pair of runs, the gap at each shared effort
over the queries both runs sampled at it: if the windows differ only by which queries they drew, that gap agrees.
"""
import math
import re
import sys
from collections import defaultdict

LINE = re.compile(r"gh1x (\d+) (\d+) ([0-9.]+) ([0-9.]+)")


def load(path):
    rows = defaultdict(list)
    for line in open(path):
        m = LINE.search(line)
        if m:
            rows[int(m.group(2))].append((m.group(1), float(m.group(3)), float(m.group(4))))
    return rows


def stats(xs):
    n = len(xs)
    if n == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    g = sum(x[1] for x in xs) / n
    i = sum(x[2] for x in xs) / n
    d = [x[1] - x[2] for x in xs]
    mu = sum(d) / n
    se = math.sqrt(sum((v - mu) ** 2 for v in d) / max(n - 1, 1) / n)
    return n, g, i, mu, se


runs = {}
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    runs[label] = load(path)
for label, rows in runs.items():
    print(f"== {label}")
    for ef in sorted(rows):
        xs = rows[ef]
        n, g, i, mu, se = stats(xs)
        distinct = len({x[0] for x in xs})
        _, g5, i5, mu5, se5 = stats(xs[:512])
        print(f"  ef {ef:4d}: n {n:5d} distinct {distinct:5d} graph {g:.4f} ivf {i:.4f} gap {mu:+.4f} (se {se:.4f}) | first512 gap {mu5:+.4f} (se {se5:.4f})")
labels = list(runs)
for a in range(len(labels)):
    for b in range(a + 1, len(labels)):
        for ef in sorted(set(runs[labels[a]]) & set(runs[labels[b]])):
            ma = {x[0]: x for x in runs[labels[a]][ef]}
            mb = {x[0]: x for x in runs[labels[b]][ef]}
            both = sorted(set(ma) & set(mb))
            if len(both) < 50:
                continue
            ga = sum(ma[h][1] - ma[h][2] for h in both) / len(both)
            gb = sum(mb[h][1] - mb[h][2] for h in both) / len(both)
            print(f"shared at ef {ef}: {labels[a]} vs {labels[b]}: {len(both)} queries, gap {ga:+.4f} vs {gb:+.4f}")
