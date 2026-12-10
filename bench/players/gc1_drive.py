"""Round GC1: the dense shape (vector ANN, id only) against a running server on the warm NQ store, around a graph build.

uv run --group others python gc1_drive.py DATA --url URL --pid PID --label NAME --phase during|steady [--heat] [--wait-graph]
  DATA holds queries.npy and truth.npy (the fixture's data/). Like rg1_drive.py, which it borrows from: --heat runs the
  quality pass that starts the warm graph and keeps the 16-client load going until a graph is building; --wait-graph drives
  the burst until the graph is done. Each phase times 1-client latency and 16-client q/s with the server's CPU and perf
  stat per query; the steady phase also measures recall@10 against the exact truth and records the graph's build CPU and
  wall seconds from the status endpoint. Run from bench/hybrid (it imports that directory's pieces).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rg1_drive as rg  # noqa: E402
from engines import make  # noqa: E402
from measure import latency, pin, quality, throughput  # noqa: E402


class Data:
    def __init__(self, path: Path):
        self.q = np.load(path / "queries.npy")
        self.qtext = [""] * len(self.q)
        self.truth = np.load(path / "truth.npy")


def build_cost(url, ns):
    st = json.loads(rg.get(url, "/_blowfish/v1/status"))
    out = []
    for g in st.get("hot_graphs", {}).get(ns, {}).get("graphs", []):
        c = g.get("calibration") or {}
        out.append({k: c.get(k) for k in ("build_cpu_seconds", "build_wall_seconds", "build_reservation_bytes", "ef", "usable")})
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--pid", type=int, required=True)
    a.add_argument("--label", required=True)
    a.add_argument("--phase", required=True)
    a.add_argument("--ns", default="nq")
    a.add_argument("--heat", action="store_true")
    a.add_argument("--wait-graph", action="store_true")
    a.add_argument("--perf", action="store_true")
    a.add_argument("--clients", type=int, default=16)
    a.add_argument("--cpus", default="6,7")
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    cpus = {int(x) for x in a.cpus.split(",")}
    pin(cpus)
    data = Data(a.data)
    eng = make("blowfish", data, url=a.url, ns=a.ns, api_key=None)
    prep = lambda n=2000: [eng.prepare("vector", i % len(data.q), 10, False) for i in range(n)]
    res = {"label": a.label, "phase": a.phase, "at": time.strftime("%H:%M:%S"), "graph_start": rg.graph_state(a.url, a.ns)}
    if a.heat:
        quality(eng, data, "vector", 0, 1000)
        t0, burst = time.time(), prep()
        while not (lambda s: s["building"] or s["usable"])(rg.graph_state(a.url, a.ns)):
            if time.time() - t0 > 1800:
                raise SystemExit("no graph build started in 30 minutes")
            throughput(eng, burst, a.clients, cpus, seconds=20)
        res["heat_extra_s"] = round(time.time() - t0, 1)
        res["graph_after_heat"] = rg.graph_state(a.url, a.ns)
    if a.wait_graph:
        res["graph_wait_s"], res["graph_done"] = rg.wait_graph(a.url, a.ns, (eng, prep(), a.clients, cpus))
        res["bursts"] = rg.BURSTS
        res["build"] = build_cost(a.url, a.ns)
    prepared = prep()
    res["latency_id"] = latency(eng, prepared[:1000])
    throughput(eng, prepared, a.clients, cpus)  # warm-up pass, discarded
    res["q16_id"] = rg.timed(eng, prepared, a.clients, cpus, a.pid, a.perf)
    res["graph_after"] = rg.graph_state(a.url, a.ns)
    print(a.label, a.phase, res["latency_id"], res["q16_id"], flush=True)
    if a.phase == "steady":
        found = quality(eng, data, "vector", 0)
        hits = sum(len(set(map(int, r[:10])) & set(map(int, t[:10]))) for r, t in zip(found, data.truth))
        res["recall10"] = round(hits / (10 * len(found)), 4)
        print(a.label, "recall@10", res["recall10"], flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
