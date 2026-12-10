"""Round TU1 probe: time to usable and queries served over a fixed horizon while a warm graph builds under a 16-client burst.

uv run --group others python tu1_probe.py DATA --url URL --pid PID --out FILE [--horizon S] [--idle]
Heats the server until a graph is building (the clock starts there), then runs windows of S seconds of 16-client load
(each followed by 100 one-client queries for p50 and p90) until the horizon ends. Records per window: seconds since the
build began, q/s, the one-client latency, and the graph state; the seconds until the graph first reads usable and until the
build stops; queries served over the horizon (the sum of q/s times window seconds); then, once the graph is usable, the
steady pass (16-client q/s, one-client latency, recall@10 against the exact truth) and the server's peak RSS.
With --idle: no load after the heat pass; reports the build's wall seconds and CPU. Run from bench/hybrid.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rg1_drive as rg  # noqa: E402
from engines import make  # noqa: E402
from measure import latency, pin, quality, throughput  # noqa: E402


class Data:
    def __init__(self, path):
        self.q = np.load(path / "queries.npy")
        self.qtext = [""] * len(self.q)
        self.truth = np.load(path / "truth.npy")


def build_stats(url):
    st = json.loads(rg.get(url, "/_blowfish/v1/status")).get("hot_graphs", {}).get("nq", {}).get("graphs", [])
    return [g.get("calibration") and {k: g["calibration"].get(k) for k in ("build_cpu_seconds", "build_wall_seconds", "ef", "usable", "samples")} for g in st]


def rss_peak(pid):
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1048576


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--pid", type=int, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--horizon", type=int, default=1200)
    a.add_argument("--seconds", type=int, default=10)
    a.add_argument("--cpus", default="6,7")
    a.add_argument("--idle", action="store_true")
    a = a.parse_args()
    cpus = {int(x) for x in a.cpus.split(",")}
    pin(cpus)
    data = Data(a.data)
    eng = make("blowfish", data, url=a.url, ns="nq", api_key=None)
    prep = lambda n=2000: [eng.prepare("vector", i % len(data.q), 10, False) for i in range(n)]
    quality(eng, data, "vector", 0, 1000)
    burst = prep()
    t0 = time.time()
    while not (lambda s: s["building"] or s["usable"])(rg.graph_state(a.url, "nq")):
        throughput(eng, burst, 16, cpus, seconds=20)
    t_build = time.time()
    print("build started after", round(t_build - t0), "s", flush=True)
    res = {"heat_s": round(t_build - t0)}
    if a.idle:
        while rg.graph_state(a.url, "nq")["building"]:
            time.sleep(2)
        res["idle_build_s"] = round(time.time() - t_build)
        res["build"] = build_stats(a.url)
        print("IDLE", json.dumps(res), flush=True)
        a.out.write_text(json.dumps(res) + "\n")
        return
    rows, queries, usable_at, ended_at = [], 0.0, None, None
    while True:
        now = time.time() - t_build
        if now >= a.horizon and usable_at is not None and ended_at is not None:
            break
        if now >= a.horizon + 1800:
            break
        w0 = time.time()
        qps = throughput(eng, burst, 16, cpus, seconds=a.seconds)
        wall = time.time() - w0
        lat = latency(eng, burst[:100])
        s = rg.graph_state(a.url, "nq")
        at = round(w0 - t_build)
        if s["usable"] and usable_at is None:
            usable_at = at
        if not s["building"] and ended_at is None:
            ended_at = at
        if w0 - t_build < a.horizon:
            queries += qps * wall
        row = {"at": at, "qps": qps, "wall": round(wall, 1), "lat": lat, "building": s["building"], "usable": s["usable"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    during = [r for r in rows if usable_at is None or r["at"] < usable_at]
    after = [r for r in rows if usable_at is not None and r["at"] >= usable_at]
    med = lambda xs: round(float(np.median(xs)), 1) if xs else None
    res.update({
        "time_to_usable_s": usable_at, "build_ended_s": ended_at, "queries_over_horizon": round(queries), "horizon_s": a.horizon,
        "during_qps": med([r["qps"] for r in during]), "during_p90": med([r["lat"]["p90"] for r in during]),
        "after_qps": med([r["qps"] for r in after]), "after_p90": med([r["lat"]["p90"] for r in after]),
        "build": build_stats(a.url),
    })
    time.sleep(30)
    steady = prep()
    res["steady_latency"] = latency(eng, steady[:1000])
    throughput(eng, steady, 16, cpus)
    res["steady_q16"] = [throughput(eng, steady, 16, cpus) for _ in range(3)]
    found = quality(eng, data, "vector", 0)
    hits = sum(len(set(map(int, r[:10])) & set(map(int, t[:10]))) for r, t in zip(found, data.truth))
    res["recall10"] = round(hits / (10 * len(found)), 4)
    res["rss_peak_gib"] = round(rss_peak(a.pid), 2)
    print("RESULT", json.dumps(res), flush=True)
    a.out.write_text("\n".join(json.dumps(r) for r in rows) + "\n" + json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
