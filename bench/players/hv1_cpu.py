"""Round HV1: hybrid-only heat, then server CPU-ms per query, q/s, and nDCG for one blowfish server.

uv run python hv1_cpu.py DATA --url URL --pid PID --tag TAG --out FILE [--heat-minutes M] [--shapes hybrid,vector]

Run from bench/hybrid (it imports that harness). Eventual consistency: set HYB_CONSISTENCY=eventual.
1. Heat: hybrid queries only, 4 clients, until the server's status shows a usable graph or the time is up.
2. For each shape: quality over all queries (limit 100, hybrid 50 per leg), then 1 and 16 clients, 2,000 id-only
   queries (limit 10) each after a discarded pass, with the server's CPU (utime + stime of PID) per query.
"""
import argparse, json, os, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid"))
import measure as M  # noqa: E402
from common import Data, score  # noqa: E402
from engines import make  # noqa: E402


def cpu_s(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def status(url):
    return json.load(urllib.request.urlopen(url + "/_blowfish/v1/status")).get("hot_graphs", {})


def usable(url, ns):
    g = status(url).get(ns, {}).get("graphs", [])
    return bool(g) and all((x.get("calibration") or {}).get("usable") for x in g)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path); p.add_argument("--url", required=True); p.add_argument("--ns", default="nq")
    p.add_argument("--pid", type=int, required=True); p.add_argument("--tag", required=True)
    p.add_argument("--shapes", default="hybrid,vector"); p.add_argument("--heat-minutes", type=float, default=0)
    p.add_argument("--heat-shape", default="hybrid"); p.add_argument("--cpus", default="6,7")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cpus = {int(x) for x in a.cpus.split(",")}
    M.pin(cpus)
    data = Data(a.data)
    eng = make("blowfish", data, url=a.url, ns=a.ns)
    res = {"tag": a.tag, "consistency": "eventual" if os.environ.get("HYB_CONSISTENCY") == "eventual" else "strong"}
    if a.heat_minutes:
        t0, passes = time.time(), 0
        while time.time() - t0 < a.heat_minutes * 60:
            prep = [eng.prepare(a.heat_shape, i, 10, False) for i in range(len(data.q))]
            M.throughput(eng, prep, 4, cpus)
            passes += 1
            if usable(a.url, a.ns):
                break
        res["heat_s"] = round(time.time() - t0); res["heat_passes"] = passes
    res["usable_after_heat"] = usable(a.url, a.ns)
    res["hot_graphs"] = status(a.url).get(a.ns)
    for shape in a.shapes.split(","):
        got = M.quality(eng, data, shape, 50 if shape == "hybrid" else None)
        r = {"quality": score(got, data.qrels, data.truth if shape == "vector" else None)}
        prep = [eng.prepare(shape, i, 10, False) for i in range(2000)]
        for clients in (1, 16):
            n = len(prep) if clients > 1 else 1000
            M.throughput(eng, prep[:n], clients, cpus)  # discarded pass
            reps = []
            for _ in range(3):
                c0, t0 = cpu_s(a.pid), time.time()
                qps = M.throughput(eng, prep[:n], clients, cpus)
                reps.append({"qps": qps, "cpu_ms": round((cpu_s(a.pid) - c0) * 1000 / n, 2)})
            r[f"c{clients}"] = reps
        res[shape] = r
        print(shape, json.dumps(r), flush=True)
    res["used_graph_after"] = status(a.url).get(a.ns, {}).get("answered")
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


main()
