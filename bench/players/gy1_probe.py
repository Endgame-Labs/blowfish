"""Round GY1 probe: how the graph builder shares the cores while a build runs under a 16-client burst.

uv run --group others python gy1_probe.py DATA --url URL --pid PID --out FILE [--windows N] [--seconds S]
Heats the server until a graph is building, then runs N windows of S seconds of 16-client load, alternating the
builder's threads (names warm-graph-*, warm-stitch-*, bf-recluster-elastic-*) between their own scheduling (A) and
SCHED_IDLE (B) with chrt, ABAB inside one build so that the build's phase and the machine's noise cancel. Each window
records q/s, 1-client p50 and p90 afterward, and the CPU the server's threads used by thread-name group. Run from bench/hybrid.
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rg1_drive as rg  # noqa: E402
from engines import make  # noqa: E402
from measure import latency, pin, quality, throughput  # noqa: E402

HZ = os.sysconf("SC_CLK_TCK")
BUILDERS = ("warm-graph", "warm-stitch", "bf-recluster-e")


class Data:
    def __init__(self, path):
        self.q = np.load(path / "queries.npy")
        self.qtext = [""] * len(self.q)
        self.truth = np.load(path / "truth.npy")


def threads(pid):
    out = {}
    for t in os.listdir(f"/proc/{pid}/task"):
        try:
            s = open(f"/proc/{pid}/task/{t}/stat").read()
        except OSError:
            continue
        name = s[s.index("(") + 1 : s.rindex(")")]
        f = s[s.rindex(")") + 2 :].split()
        out[int(t)] = (name, int(f[11]) + int(f[12]))
    return out


def group(name):
    for b in BUILDERS:
        if name.startswith(b):
            return "builder:" + b
    return "other:" + name.rstrip("-0123456789")


def set_policy(pid, idle):
    n = 0
    for tid, (name, _) in threads(pid).items():
        if name.startswith(BUILDERS):
            subprocess.run(["sudo", "chrt", "-i" if idle else "-o", "-p", "0", str(tid)], check=False)
            n += 1
    return n


def split(before, after):
    g = collections.Counter()
    for tid, (name, ticks) in after.items():
        g[group(name)] += ticks - before.get(tid, (name, 0))[1]
    return {k: round(v / HZ, 1) for k, v in g.items() if v > 0}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--pid", type=int, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--windows", type=int, default=8)
    a.add_argument("--seconds", type=int, default=30)
    a.add_argument("--cpus", default="6,7")
    a.add_argument("--timeline", action="store_true", help="from the build's first second to its end, all windows in mode A, short latency")
    a.add_argument("--force", default="", help="A or B: every window in that mode (B: the builder's threads at SCHED_IDLE from the first window)")
    a.add_argument("--idle", action="store_true", help="after the heat pass that starts the build, send no load; report the build's wall seconds and CPU")
    a.add_argument("--after", type=int, default=0, help="windows to keep running after the build ends")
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
    print("build started after", round(time.time() - t0), "s", flush=True)
    if a.idle:
        b0 = time.time()
        c0 = sum(v[1] for v in threads(a.pid).values()) / HZ
        while rg.graph_state(a.url, "nq")["building"]:
            time.sleep(2)
        st = json.loads(rg.get(a.url, "/_blowfish/v1/status")).get("hot_graphs", {}).get("nq", {}).get("graphs", [])
        print("IDLE build wall", round(time.time() - b0), "s", json.dumps([g.get("calibration") and {k: g["calibration"].get(k) for k in ("build_cpu_seconds", "build_wall_seconds")} for g in st]), flush=True)
        a.out.write_text("idle\n")
        return
    if not a.timeline:
        # past the source read and encode: the passes are what a long build spends its time in
        while rg.graph_state(a.url, "nq")["building"] and time.time() - t0 < 120:
            throughput(eng, burst, 16, cpus, seconds=20)
    rows, extra, begun = [], a.after, time.time()
    for w in range(a.windows):
        if not rg.graph_state(a.url, "nq")["building"]:
            if extra <= 0:
                print("build ended", flush=True)
                break
            extra -= 1
        mode = a.force or ("A" if a.timeline or w % 2 == 0 else "B")
        n = set_policy(a.pid, mode == "B")
        before, t = threads(a.pid), time.time()
        qps = throughput(eng, burst, 16, cpus, seconds=a.seconds)
        wall = time.time() - t
        cpu = split(before, threads(a.pid))
        lat = latency(eng, burst[: 100 if a.timeline else 600])
        st = json.loads(rg.get(a.url, "/_blowfish/v1/status")).get("hot_graphs", {}).get("nq", {}).get("graphs", [])
        row = {"at": round(t - begun), "state": json.dumps(st)[:300] if w % 6 == 0 else "", "w": w, "mode": mode, "tids": n, "qps": qps, "wall": round(wall, 1), "cpu_s": cpu, "lat": lat, "building": rg.graph_state(a.url, "nq")["building"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    set_policy(a.pid, False)
    if a.timeline:
        # GC1's own measure of the steady state, a 2,000-query pass of 16 processes, next to the 10-second windows above
        for _ in range(3):
            print("GC1-style 2000-query pass", rg.timed(eng, prep(), 16, cpus, a.pid, False), flush=True)
    a.out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
