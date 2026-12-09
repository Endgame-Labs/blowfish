"""Round QM1: memory and speed of one fresh server on the NB2 hybrid store, graph built.

uv run --group others python qm1_drive.py DATA --url URL --pid PID --label NAME --out FILE.jsonl
Heats the server with the 1,000-query hybrid quality pass, keeps 16-client load going until a graph builds, waits (as RG1's
rule says) until a graph is usable, none is building, and the reserved gauge holds still for 30 s, then measures at steady
state: recall (hybrid nDCG@10 and recall@100, dense recall@10 against the exact truth), and for hybrid id-only, hybrid
hydrated, and dense id-only the 1-client p50 and p90 and the 16-client q/s, with the server's cycles and instructions per
query. VmRSS and VmHWM (peak, build included) are read at the end of each stage. Run from bench/hybrid.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Data, score  # noqa: E402
from engines import make  # noqa: E402
from measure import latency, pin, quality, throughput  # noqa: E402
from rg1_drive import graph_state, timed, wait_graph  # noqa: E402


def mem(pid):
    out = {}
    for line in open(f"/proc/{pid}/status"):
        if line.startswith(("VmRSS", "VmHWM", "RssAnon")):
            k, v = line.split(":")
            out[k] = round(int(v.split()[0]) / 1048576, 3)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--pid", type=int, required=True)
    a.add_argument("--label", required=True)
    a.add_argument("--ns", default="nq")
    a.add_argument("--clients", type=int, default=16)
    a.add_argument("--cpus", default="6,7")
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    cpus = {int(x) for x in a.cpus.split(",")}
    pin(cpus)
    data = Data(a.data)
    eng = make("blowfish", data, url=a.url, ns=a.ns, api_key=None)
    res = {"label": a.label, "at": time.strftime("%H:%M:%S")}
    t0 = time.time()
    quality(eng, data, "hybrid", 50, 1000)
    res["mem_after_heat"] = mem(a.pid)
    burst = [eng.prepare("hybrid", i, 10, False) for i in range(2000)]
    while not (lambda s: s["building"] or s["usable"])(graph_state(a.url, a.ns)):
        if time.time() - t0 > 1800:
            raise SystemExit("no graph build started in 30 minutes")
        throughput(eng, burst, a.clients, cpus, seconds=20)
    res["heat_s"] = round(time.time() - t0, 1)
    res["graph_wait_s"], res["graph_done"] = wait_graph(a.url, a.ns, (eng, burst, a.clients, cpus))
    res["mem_graph_done"] = mem(a.pid)
    # Recall at steady state (all test queries, limit 100).
    got = quality(eng, data, "hybrid", 50)
    res["recall_hybrid"] = score(got, data.qrels)
    got = quality(eng, data, "vector", 0)
    res["recall_vector"] = score(got, data.qrels, data.truth)
    res["mem_after_quality"] = mem(a.pid)
    for shape, hydrate in (("hybrid", False), ("hybrid", True), ("vector", False)):
        key = shape + ("_hydrated" if hydrate else "_id")
        prepared = [eng.prepare(shape, i, 10, hydrate) for i in range(2000)]
        res[f"latency_{key}"] = latency(eng, prepared[:1000])
        throughput(eng, prepared, a.clients, cpus)  # warm-up pass, discarded
        res[f"q16_{key}"] = timed(eng, prepared, a.clients, cpus, a.pid, True)
        res[f"mem_{key}"] = mem(a.pid)
        res[f"graph_after_{key}"] = graph_state(a.url, a.ns)
        print(a.label, key, res[f"latency_{key}"], res[f"q16_{key}"], res[f"mem_{key}"], flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
