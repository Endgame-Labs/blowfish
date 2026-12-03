"""Round F1: per-filter probe anatomy from a blowfish server started with BF_TRACE_STAGES=1.

Usage: uv run --group others python probe_trace.py DATA --url URL --log SERVER_LOG [--n 100]

Sends every (500 / n)th query for each filter one at a time (eventual consistency), reads the trace lines the query
added to the server log, and prints one JSON object per filter: the path taken, clusters planned and probed, allowed rows
per probed cluster, and how many of the nearest probed clusters held the final top 10 (`need`).
"""

import argparse
import json
import os
import re
import time

import numpy as np

import engines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--url", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--namespace", default=engines.NS_DEFAULT)
    p.add_argument("--filters", default=",".join(engines.FILTERS))
    a = p.parse_args()
    os.environ["NB1_CONSISTENCY"] = "eventual"
    q = np.load(f"{a.data}/queries.npy")
    e = engines.Blowfish(a.url, a.namespace)
    step = max(1, len(q) // a.n)
    for fname in a.filters.split(","):
        truth = np.load(f"{a.data}/truth_{fname}.npy")
        rows, hits = [], []
        for i in range(0, len(q), step):
            req = e.prep(q[i], fname)
            start = os.path.getsize(a.log)
            t0 = time.perf_counter()
            got = e.run(req)
            ms = (time.perf_counter() - t0) * 1e3
            time.sleep(0.02)
            with open(a.log, "rb") as f:
                f.seek(start)
                text = f.read().decode(errors="replace")
            r = {"ms": ms}
            for key, pat in [("matching", r"FILTER matching=(\d+)"), ("picked", r"F1PICK .*? picked=(\d+)"),
                             ("clusters", r"F1PICK .*clusters=(\d+)"), ("allowed", r"F1PICK .*allowed_in_picked=([\d.]+)"),
                             ("need", r"F1NEED need=(\d+)"), ("allowed_need", r"allowed_need=([\d.]+)"),
                             ("plan_rows", r"PLAN rows=(\d+)")]:
                m = re.search(pat, text)
                if m:
                    r[key] = float(m.group(1))
            for m in re.finditer(r"^STAGE (rank|plan|scan|rerank|slabs_mask|tiers_filter_masks) (\d+) us", text, re.M):
                r["t_" + m.group(1)] = float(m.group(2)) / 1e3
            r["path"] = "ivf" if "F1PICK path=ivf" in text else ("graph" if "F1PATH graph_walk_eligible=true" in text or "graph_scan_eligible=true" in text else "other")
            r["f1path"] = re.findall(r"F1PATH [^\n]*", text)[:2]
            rows.append(r)
            hits.append(len(set(got) & set(truth[i].tolist())) / 10)
        def med(k):
            v = [r[k] for r in rows if k in r]
            return [float(np.percentile(v, 50)), float(np.percentile(v, 90)), float(max(v))] if v else None
        print(json.dumps({"filter": fname, "n": len(rows), "recall": round(float(np.mean(hits)), 4),
                          "paths": sorted({r["path"] for r in rows}), "f1path": rows[0]["f1path"],
                          "p50_p90_max": {k: med(k) for k in ["ms", "matching", "clusters", "picked", "allowed", "need", "allowed_need", "plan_rows", "t_slabs_mask", "t_rank", "t_plan", "t_scan", "t_rerank"]}}),
              flush=True)


if __name__ == "__main__":
    main()
