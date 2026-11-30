"""Round CW1: steady-state throughput and 1-client latency, repeated passes over the NQ queries.

Usage: uv run --with numpy python -I passes.py DATA_DIR --nq-dir bench/nq --tag NAME [--clients 16] [--passes 6] [--cpus 6,7]

Runs `--passes` passes of all queries at top_k 10 with `--clients` closed-loop clients (the first pass warms the
server's caches and is reported but not summarized), then 1-client latency over the first 1,000 queries after
those passes. Prints one JSON line: per-pass q/s, the median of the later passes, and latency p50 / p90 / p99 in ms.
"""

import argparse
import json
import multiprocessing as mp
import queue
import statistics
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--nq-dir", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:18100")
    p.add_argument("--namespace", default="nq")
    p.add_argument("--clients", type=int, default=16)
    p.add_argument("--passes", type=int, default=6)
    p.add_argument("--cpus", default="")
    p.add_argument("--no-latency", action="store_true")
    a = p.parse_args()
    cpus = {int(x) for x in a.cpus.split(",") if x}
    sys.path.insert(0, str(a.nq_dir))
    import measure
    import numpy as np

    q = np.load(a.data / "queries.npy")
    bodies_all = [measure.body(v, 10) for v in q]
    ctx = mp.get_context("fork")
    rates = []
    for _ in range(a.passes):
        out = ctx.Queue()
        start = time.time() + 1.0 + 0.05 * a.clients
        ps = [
            ctx.Process(target=measure.worker, args=(a.base_url, a.namespace, bodies_all[k :: a.clients], cpus, start, out))
            for k in range(a.clients)
        ]
        for pr in ps:
            pr.start()
        ends = []
        while len(ends) < len(ps):
            try:
                ok, value = out.get(timeout=1)
            except queue.Empty:
                continue
            if not ok:
                raise RuntimeError(value)
            ends.append(value)
        for pr in ps:
            pr.join()
        rates.append(round(len(bodies_all) / (max(ends) - start), 1))
    result = {"tag": a.tag, "clients": a.clients, "qps_passes": rates, "qps_median": statistics.median(rates[1:])}
    if not a.no_latency:
        measure.pin(cpus)
        c = measure.Client(a.base_url, a.namespace)
        t = []
        for b in bodies_all[:1000]:
            s = time.perf_counter()
            c.query(b)
            t.append((time.perf_counter() - s) * 1000)
        pc = lambda x: round(float(np.percentile(t, x)), 2)
        result["latency_ms"] = {"p50": pc(50), "p90": pc(90), "p99": pc(99)}
    print(json.dumps(result))


main()
