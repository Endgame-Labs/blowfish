"""Round QM2: what a query does while a graph declines or rebuilds, on a server whose graph has served and released its compiled tier.

uv run --group others python qm2_fallback.py DATA --url URL --pid PID --label NAME --out FILE.jsonl
Heats the server, waits for a finished graph (driving the 16-client burst, as qm1_drive.py does), then runs one client of
dense id-only queries continuously while a second process re-upserts the first 130,000 rows (about 4.8 percent of the
store, over the auto-recluster's delta share, so a delta tier and a new graph follow). Every 5 s a window of the client's
latencies and the server's state is written to the timeline: RSS, whether a graph is usable or building, the compiled-tier
counters, and the compiled tier's bytes. The run ends 90 s after a graph serves again following a gap, or 15 minutes after the upsert started. Run from bench/hybrid, against a copy of the store (it writes).
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Data  # noqa: E402
from engines import make  # noqa: E402
from measure import pin, quality, throughput  # noqa: E402
from qm1_drive import mem  # noqa: E402
from rg1_drive import get, graph_state, wait_graph  # noqa: E402

COUNTERS = ("blowfish_ann_compiled_queries_total", "blowfish_warm_tier_builds_total", "blowfish_warm_declined_total")


def counters(url):
    m = get(url, "/metrics")
    out = {}
    for name in COUNTERS:
        out[name.removeprefix("blowfish_")] = sum(float(x) for x in re.findall(rf"^{name}(?:\{{[^}}]*\}})? (\S+)", m, re.M))
    out["view_bytes"] = sum(float(x) for x in re.findall(r"^blowfish_decoded_cache_bytes\{[^}]*view[^}]*\} (\S+)", m, re.M))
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
    a.add_argument("--rows", type=int, default=130000)
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    cpus = {int(x) for x in a.cpus.split(",")}
    pin(cpus)
    data = Data(a.data)
    eng = make("blowfish", data, url=a.url, ns=a.ns, api_key=None)
    res = {"label": a.label, "at": time.strftime("%H:%M:%S")}
    t0 = time.time()
    quality(eng, data, "hybrid", 50, 1000)
    burst = [eng.prepare("hybrid", i, 10, False) for i in range(2000)]
    while not (lambda s: s["building"] or s["usable"])(graph_state(a.url, a.ns)):
        throughput(eng, burst, a.clients, cpus, seconds=20)
    res["graph_wait_s"], res["graph_done"] = wait_graph(a.url, a.ns, (eng, burst, a.clients, cpus))
    res["mem_graph_done"] = mem(a.pid)
    res["counters_graph_done"] = counters(a.url)
    dense = [eng.prepare("vector", i, 10, False) for i in range(2000)]
    client = eng.client()
    for p in dense[:500]:
        client.run(p)
    start, window, lat, timeline, i = time.time(), time.time(), [], [], 0
    writer, ready_since, gap = None, None, False
    while True:
        now = time.time()
        if writer is None and now - start >= 30:
            writer = subprocess.Popen(
                ["taskset", "-c", "6,7", "uv", "run", "--group", "others", "python", "-I", "load.py", str(a.data), "--url", a.url, "--ns", a.ns, "--subset", str(a.rows)],
                cwd=Path(__file__).resolve().parents[1] / "hybrid", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            res["upsert_started_s"] = round(now - start, 1)
        s = time.perf_counter()
        client.run(dense[i % len(dense)])
        lat.append((time.perf_counter() - s) * 1000)
        i += 1
        if time.time() - window >= 5 and lat:
            g = graph_state(a.url, a.ns)
            row = {"t": round(time.time() - start), "n": len(lat), "p50": round(float(np.percentile(lat, 50)), 2),
                   "p90": round(float(np.percentile(lat, 90)), 2), "rss": mem(a.pid)["VmRSS"], "usable": g["usable"],
                   "building": g["building"], "graphs": g["graphs"], **counters(a.url)}
            timeline.append(row)
            print(a.label, json.dumps(row), flush=True)
            lat, window = [], time.time()
            # A gap is any sample with a graph building or none usable. The run ends 90 s after a graph serves again
            # following a gap, or 15 minutes after the upsert started (the gap may not come: the rows may not rebuild).
            gap = gap or (writer is not None and (g["building"] or not g["usable"]))
            serving = gap and g["usable"] and not g["building"]
            ready_since = (ready_since or time.time()) if serving else None
            if ready_since and time.time() - ready_since >= 90:
                break
            if writer is not None and time.time() - start > res["upsert_started_s"] + 900:
                break
    res["timeline"] = timeline
    res["mem_end"] = mem(a.pid)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
