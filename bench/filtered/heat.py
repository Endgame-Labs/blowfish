"""Round F2: how long a steady query load takes to get the warm graph serving.

Usage: uv run python heat.py DATA --url U [--namespace nb1] [--filter NAME|none|mix] [--clients 4] [--minutes 15] [--qps 0]

Sends queries (eventual consistency) from `clients` threads for up to `minutes`, and every 10 s reads
/_blowfish/v1/status. Prints one JSON line per poll (elapsed seconds, graphs, building, usable, heat, rate) and stops
once a graph is usable (plus 20 s). `--filter mix` rotates through every NB1 filter. `--qps` caps the total rate (0 = closed loop).
"""

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

import engines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--namespace", default=engines.NS_DEFAULT)
    p.add_argument("--filter", default="none")
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--qps", type=float, default=0)
    a = p.parse_args()
    q = np.load(a.data / "queries.npy")
    names = engines.FILTERS if a.filter == "mix" else [a.filter]
    stop, counts, ms = threading.Event(), [0] * a.clients, [[] for _ in range(a.clients)]

    def body(vec, f):
        b = {"rank_by": ["vector", "ANN", [float(x) for x in vec]], "top_k": 10, "include_attributes": ["id"],
             "consistency": {"level": "eventual"}}
        if f != "none":
            b["filters"] = engines.TPUF[f]
        return json.dumps(b).encode()

    def worker(k):
        h, path, i = engines.Http(a.url), f"/v2/namespaces/{a.namespace}/query", k
        gap = a.clients / a.qps if a.qps else 0
        while not stop.is_set():
            t = time.monotonic()
            h.call("POST", path, body(q[i % len(q)], names[i % len(names)]))
            ms[k].append((time.monotonic() - t) * 1000)
            counts[k] += 1
            i += a.clients
            if gap:
                time.sleep(max(0, gap - (time.monotonic() - t)))

    ts = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(a.clients)]
    t0 = time.monotonic()
    for t in ts:
        t.start()
    sh, ready_at = engines.Http(a.url), None
    while time.monotonic() - t0 < a.minutes * 60:
        time.sleep(10)
        st = json.loads(sh.call("GET", "/_blowfish/v1/status", b""))["hot_graphs"].get(a.namespace, {})
        gs = st.get("graphs", [])
        usable = any((g.get("calibration") or {}).get("usable") for g in gs)
        last = [x for m in ms for x in m[-50:]]
        print(json.dumps({"t": round(time.monotonic() - t0), "queries": sum(counts), "p50_ms": round(float(np.median(last)), 1) if last else None,
                          "graphs": [{k: g.get(k) for k in ("building", "heat_seconds", "query_rate", "ivf_cpu_seconds", "retry_seconds")} | {"ready": g.get("calibration") is not None, "usable": (g.get("calibration") or {}).get("usable")} for g in gs],
                          "answered": st.get("answered")}), flush=True)
        if usable and ready_at is None:
            ready_at = time.monotonic()
        if ready_at and time.monotonic() - ready_at > 20:
            break
    stop.set()


if __name__ == "__main__":
    main()
