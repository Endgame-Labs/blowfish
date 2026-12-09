"""Round RG1: one pass of the hybrid shape (id-only and hydrated; 1 client and 16 clients) against a running server, with the
server's CPU time and (when the box has a PMU) cycles and instructions around each timed 16-client run.

uv run --group others python rg1_drive.py DATA --url URL --pid PID --label NAME --phase during|steady [--heat] [--wait-graph]
  --heat        run the 1,000-query quality pass first (4 threads), as measure.py does; it is what starts the warm graph.
  --wait-graph  wait until a graph is usable and none is building, and the reserved memory gauge holds still for 30 s.
Appends one JSON line to --out. Run from bench/hybrid (it imports measure.py's pieces).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid"))
from common import Data  # noqa: E402
from engines import make  # noqa: E402
from measure import latency, pin, quality, throughput  # noqa: E402

HZ = os.sysconf("SC_CLK_TCK")


def get(url, path):
    return urllib.request.urlopen(url + path, timeout=30).read().decode()


def graph_state(url, ns):
    st = json.loads(get(url, "/_blowfish/v1/status"))
    gs = st.get("hot_graphs", {}).get(ns, {}).get("graphs", [])
    building = any(g.get("building") for g in gs)
    usable = any((g.get("calibration") or {}).get("usable") for g in gs)
    m = get(url, "/metrics")
    reserved = sum(float(x) for x in re.findall(r'^blowfish_graph_memory_bytes\{kind="reserved"\} (\S+)', m, re.M))
    return {"building": building, "usable": usable, "reserved": reserved, "graphs": len(gs)}


COUNTERS = re.compile(r"^(blowfish_(?:view_diag_total|warm_tier_builds_total|warm_declined_total|ann_compiled_queries_total|graph_queries_total)\S*) (\S+)$", re.M)


def counters(url):
    """The tier-churn counters (Round TC1): view pool events, tier builds, declines, compiled queries."""
    return {k: float(v) for k, v in COUNTERS.findall(get(url, "/metrics"))}


BURSTS = []  # (seconds since the wait began, 16-client q/s of that burst, tier builds so far): Round TC1


def wait_graph(url, ns, burst=None, timeout=3000):
    """Wait for a finished graph. `burst` is (engine, prepared queries, clients, cpus): while the graph is not done, each
    poll drives 3 s of that load, so the graph builds under the traffic the timed passes see (Round QM2; before it the
    argument was ignored and the server sat idle)."""
    t0, quiet, last = time.time(), None, None
    while time.time() - t0 < timeout:
        s = graph_state(url, ns)
        # A finished graph keeps its own reservation (about its resident size), so "done" is: usable, not building, and
        # the reserved gauge unchanged for 30 s.
        done = s["usable"] and not s["building"]
        if done and last is not None and s["reserved"] == last:
            quiet = quiet or time.time()
            if time.time() - quiet >= 30:
                return round(time.time() - t0, 1), s
        else:
            quiet = None
        last = s["reserved"] if done else None
        if burst:
            eng, prepared, clients, cpus = burst
            qps = throughput(eng, prepared, clients, cpus, seconds=3)
            BURSTS.append((round(time.time() - t0, 1), round(qps, 1), counters(url).get("blowfish_warm_tier_builds_total", 0)))
        else:
            time.sleep(3)
    raise SystemExit("graph did not finish: " + json.dumps(graph_state(url, ns)))


def ticks(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / HZ


def timed(eng, prepared, clients, cpus, pid, perf):
    """One 16-client run with the server's CPU seconds, and perf stat cycles and instructions of the server if available."""
    p = None
    if perf:
        p = subprocess.Popen(["sudo", "perf", "stat", "-x,", "-e", "cycles,instructions", "-p", str(pid)], stderr=subprocess.PIPE, text=True)
        time.sleep(0.5)
    c0 = ticks(pid)
    qps = throughput(eng, prepared, clients, cpus)
    cpu = ticks(pid) - c0
    out = {"qps": qps, "cpu_ms_per_query": round(cpu * 1000 / len(prepared), 3)}
    if p:
        p.send_signal(2)
        err = p.communicate()[1]
        for line in err.splitlines():
            f = line.split(",")
            if len(f) > 2 and f[0].isdigit():
                out[f[2].split(":")[0]] = int(f[0])
        if "cycles" in out:
            out["cycles_per_query"] = round(out["cycles"] / len(prepared))
            out["instr_per_query"] = round(out.get("instructions", 0) / len(prepared))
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
    res = {"label": a.label, "phase": a.phase, "at": time.strftime("%H:%M:%S"), "graph_start": graph_state(a.url, a.ns), "counters_start": counters(a.url)}
    if a.heat:
        quality(eng, data, "hybrid", 50, 1000)
        # The build starts when the forecast gate opens (the dwell, then the payback), which v0.1.156 and main reach at
        # different times: keep the 16-client load going until a graph is building (or already usable), so the "during" pass
        # always overlaps a build. The seconds it took are recorded.
        t0, burst = time.time(), [eng.prepare("hybrid", i, 10, False) for i in range(2000)]
        while not (lambda s: s["building"] or s["usable"])(graph_state(a.url, a.ns)):
            if time.time() - t0 > 1800:
                raise SystemExit("no graph build started in 30 minutes")
            throughput(eng, burst, a.clients, cpus, seconds=20)
        res["heat_extra_s"] = round(time.time() - t0, 1)
        res["graph_after_heat"] = graph_state(a.url, a.ns)
        res["counters_after_heat"] = counters(a.url)
    if a.wait_graph:
        burst = (eng, [eng.prepare("hybrid", i, 10, False) for i in range(2000)], a.clients, cpus)
        res["counters_before_wait"] = counters(a.url)
        res["graph_wait_s"], res["graph_done"] = wait_graph(a.url, a.ns, burst)
        res["counters_graph_done"] = counters(a.url)
        res["bursts"] = BURSTS
    for hydrate in (False, True):
        key = "hydrated" if hydrate else "id"
        prepared = [eng.prepare("hybrid", i, 10, hydrate) for i in range(2000)]
        res[f"latency_{key}"] = latency(eng, prepared[:1000])
        throughput(eng, prepared, a.clients, cpus)  # warm-up pass, discarded
        res[f"q16_{key}"] = timed(eng, prepared, a.clients, cpus, a.pid, a.perf)
        res[f"graph_after_{key}"] = graph_state(a.url, a.ns)
        res[f"counters_{key}"] = counters(a.url)
        print(a.label, a.phase, key, res[f"latency_{key}"], res[f"q16_{key}"], flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
