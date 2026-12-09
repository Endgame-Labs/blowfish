"""Round RG1, item 2b: 16 clients with no gaps (id-only hybrid, 30 s chunks) from the first query until the warm graph is usable
and two chunks beyond, so the build and the foreground fully overlap. Records each chunk's q/s, the server's CPU per query, and the
graph state; the time from the first query to a usable graph is the build's price under saturation.
uv run --group others python rg1_sat.py DATA --url URL --pid PID --label NAME --out FILE   (run from bench/hybrid)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid"))
from common import Data  # noqa: E402
from engines import make  # noqa: E402
from measure import pin, throughput  # noqa: E402
from rg1_drive import graph_state, ticks  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("data", type=Path)
a.add_argument("--url", required=True)
a.add_argument("--pid", type=int, required=True)
a.add_argument("--label", required=True)
a.add_argument("--out", type=Path, required=True)
a.add_argument("--max-seconds", type=int, default=1800)
a = a.parse_args()
cpus = {6, 7}
pin(cpus)
eng = make("blowfish", Data(a.data), url=a.url, ns="nq", api_key=None)
prepared = [eng.prepare("hybrid", i, 10, False) for i in range(2000)]
t0 = time.time()
chunks, usable_at, after = [], None, 0
while time.time() - t0 < a.max_seconds and after < 2:
    c0, s = ticks(a.pid), time.time()
    qps = throughput(eng, prepared, 16, cpus, seconds=30)
    g = graph_state(a.url, "nq")
    chunks.append({"t": round(s - t0), "qps": qps, "cpu_cores": round((ticks(a.pid) - c0) / (time.time() - s), 2), "building": g["building"], "usable": g["usable"]})
    print(a.label, chunks[-1], flush=True)
    if g["usable"] and not g["building"]:
        usable_at = usable_at or round(time.time() - t0)
        after += 1
with open(a.out, "a") as f:
    f.write(json.dumps({"label": a.label, "usable_at_s": usable_at, "chunks": chunks}) + "\n")
