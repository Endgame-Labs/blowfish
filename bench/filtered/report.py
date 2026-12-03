"""Turn NB1 results.jsonl into markdown tables.

Usage: python report.py results.jsonl [--targets 0.95,0.99] [--exclude series,...] [--only series,...]
For every (filter, engine) it takes the `full` rows in file order (knobs go from cheapest to most thorough) and picks
the first that reaches each recall target; engines that never reach it show their best row, marked `best (< target)`.
Cold rows (`mode: cold`) print as a second table.
"""

import json
import sys
from collections import defaultdict

FILTERS = ["len50", "lang_de", "bucket_lt50", "bucket_lt10", "bucket_eq7", "de_bucket_lt50"]
LABEL = {"len50": "len_bucket < 50 (50%)", "lang_de": "lang = de (20%, correlated)", "bucket_lt50": "bucket < 50 (5%)",
         "bucket_lt10": "bucket < 10 (1%)", "bucket_eq7": "bucket = 7 (0.1%)",
         "de_bucket_lt50": "lang = de and bucket < 50 (1%)"}


def series(r):
    """The row's series: one per engine, except engines run with several settings groups (tags `engine-variant`)."""
    return "blowfish" if r["tag"].startswith("blowfish-nprobe") else r["tag"]


def main():
    path = sys.argv[1]
    targets = [0.95, 0.99]
    if "--targets" in sys.argv:
        targets = [float(x) for x in sys.argv[sys.argv.index("--targets") + 1].split(",")]
    rows = [json.loads(l) for l in open(path)]
    for flag, keep in (("--exclude", False), ("--only", True)):
        if flag in sys.argv:
            names = set(sys.argv[sys.argv.index(flag) + 1].split(","))
            rows = [r for r in rows if (series(r) in names) == keep]
    full = defaultdict(list)
    cold = []
    for r in rows:
        if r.get("mode") == "full":
            full[(r["filter"], series(r))].append(r)
        elif r.get("mode") in ("cold", "cold-s3-metric"):
            cold.append(r)
    engines = sorted({e for _, e in full})
    for t in targets:
        print(f"\n### Matched recall: first knob reaching recall@10 >= {t}\n")
        print("| Filter | Engine | Setting | recall@10 | p50 ms | p90 ms | q/s at 16 clients |\n|---|---|---|---|---|---|---|")
        for f in FILTERS:
            for e in engines:
                rs = [r for r in full.get((f, e), []) if not r["tag"].endswith("default")]
                if not rs:
                    continue
                hit = [r for r in rs if r["recall10"] >= t]
                r, mark = (hit[0], "") if hit else (max(rs, key=lambda r: r["recall10"]), f" best (< {t})")
                l = r["latency_ms"]
                knob = r["tag"].split("nprobe-")[-1] if "nprobe" in r["tag"] else r["knob"]
                print(f"| {LABEL[f]} | {e} | {knob}{mark} | {r['recall10']:.3f} | {l['p50']} | {l['p90']} | {r['qps16']} |")
    if cold:
        print("\n### Cold from S3 (fresh process, empty caches, first 50 queries)\n")
        print("| Filter | Engine | p50 ms | p90 ms | first query ms | MB received per query |\n|---|---|---|---|---|---|")
        for r in cold:
            if r["mode"] == "cold":
                l = r["latency_ms"]
                print(f"| {LABEL[r['filter']]} | {series(r)} | {l['p50']} | {l['p90']} | {l['first']} | "
                      f"{l['bytes_per_query'] / 1e6:.2f} |")


if __name__ == "__main__":
    main()
