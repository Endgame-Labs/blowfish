"""Round HD1: hydrated and id-only hybrid on the NB2 hybrid store, one fresh server.

uv run --group others python hd1_drive.py DATA --url URL --pid PID --label NAME --out FILE.jsonl [--wait-graph] [--perf-record SECS]
Heats with the 1,000-query hybrid quality pass, optionally drives load until a graph serves (QM2's rule), then for hybrid
id-only and hybrid hydrated (`title` and `text`, 10 rows): the 1-client p50 and p90, the 16-client q/s with the server's
CPU, cycles, and instructions per query, and VmRSS and VmHWM. Also hashes the first 300 hydrated responses (the
`performance` field removed) so two builds can be compared byte for byte, and with --perf-record keeps the hydrated load
running while `perf record` samples the server. Run from bench/hybrid.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Data  # noqa: E402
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


def cache_counts(url):
    """The range cache's hit and miss counters (a row-cache hit counts one memory hit per block, at the block's length)."""
    import urllib.request

    out = {}
    for line in urllib.request.urlopen(url + "/metrics").read().decode().splitlines():
        if line.startswith(("blowfish_cache_hits_total", "blowfish_cache_misses_total")):
            k, v = line.rsplit(" ", 1)
            out[k.replace("blowfish_cache_", "")] = float(v)
    return out


def with_cache(url, f):
    before = cache_counts(url)
    r = f()
    after = cache_counts(url)
    r["cache_delta"] = {k: after[k] - before.get(k, 0) for k in after}
    return r


def digest(eng, prepared):
    """sha256 of the response bodies (the `performance` object removed), in order."""
    c, h = eng.client(), hashlib.sha256()
    for path, body in prepared:
        d = json.loads(c.post(path, body))
        d.pop("performance", None)
        for r in d.get("results", []):
            r.pop("performance", None)
        h.update(json.dumps(d, sort_keys=True).encode())
    return h.hexdigest()


def same_rows_unfused(eng, prepared):
    """How many of `prepared`'s answers differ (the `performance` object removed) from the same request whose second
    leg also names `id`: a different attribute set per leg, so it hydrates in the legs (the pre-HD1 path on any build)."""
    c, bad = eng.client(), 0
    for path, body in prepared:
        q = json.loads(body)
        legs = q["queries"]
        legs[1]["include_attributes"] = legs[1]["include_attributes"] + ["id"]
        answers = []
        for b in (body, json.dumps(q).encode()):
            d = json.loads(c.post(path, b))
            d.pop("performance", None)
            for r in d.get("results", []):
                r.pop("performance", None)
            answers.append(json.dumps(d, sort_keys=True))
        bad += answers[0] != answers[1]
    return bad


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--pid", type=int, required=True)
    a.add_argument("--label", required=True)
    a.add_argument("--ns", default="nq")
    a.add_argument("--clients", type=int, default=16)
    a.add_argument("--cpus", default="6,7")
    a.add_argument("--wait-graph", action="store_true")
    a.add_argument("--perf-record", type=int, default=0, help="seconds of perf record under hydrated load; output to --perf-dir")
    a.add_argument("--perf-dir", type=Path)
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
    if a.wait_graph:
        burst = [eng.prepare("hybrid", i, 10, False) for i in range(2000)]
        while not (lambda s: s["building"] or s["usable"])(graph_state(a.url, a.ns)):
            if time.time() - t0 > 1800:
                raise SystemExit("no graph build started in 30 minutes")
            throughput(eng, burst, a.clients, cpus, seconds=20)
        res["graph_wait_s"], res["graph_done"] = wait_graph(a.url, a.ns, (eng, burst, a.clients, cpus))
    hyd = [eng.prepare("hybrid", i, 10, True) for i in range(2000)]
    res["digest_hydrated"] = digest(eng, hyd[:300])
    res["unfused_mismatches_of_300"] = same_rows_unfused(eng, hyd[:300])
    res["digest_id"] = digest(eng, [eng.prepare("hybrid", i, 10, False) for i in range(300)])
    for hydrate in (False, True):
        key = "hybrid_" + ("hydrated" if hydrate else "id")
        prepared = [eng.prepare("hybrid", i, 10, hydrate) for i in range(2000)]
        res[f"latency_{key}"] = latency(eng, prepared[:1000])
        throughput(eng, prepared, a.clients, cpus)  # warm-up pass, discarded
        res[f"t0_{key}"] = time.time()
        res[f"q16_{key}"] = with_cache(a.url, lambda: timed(eng, prepared, a.clients, cpus, a.pid, True))
        res[f"t1_{key}"] = time.time()
        res[f"mem_{key}"] = mem(a.pid)
        print(a.label, key, res[f"latency_{key}"], res[f"q16_{key}"], res[f"mem_{key}"], flush=True)
    # The same hydrated query over every test query (3,452): a working set larger than the columns pool, so repeats do
    # not all hit (what traffic that does not repeat a query looks like).
    key = "hybrid_hydrated_all"
    allq = [eng.prepare("hybrid", i, 10, True) for i in range(len(data.q))]
    throughput(eng, allq, a.clients, cpus)  # warm-up pass, discarded
    res[f"t0_{key}"] = time.time()
    res[f"q16_{key}"] = with_cache(a.url, lambda: timed(eng, allq, a.clients, cpus, a.pid, True))
    res[f"t1_{key}"] = time.time()
    res[f"mem_{key}"] = mem(a.pid)
    print(a.label, key, res[f"q16_{key}"], res[f"mem_{key}"], flush=True)
    if a.perf_record:
        a.perf_dir.mkdir(parents=True, exist_ok=True)
        def load():
            throughput(eng, allq, a.clients, cpus, seconds=a.perf_record + 25)
        t = threading.Thread(target=load)
        t.start()
        time.sleep(3)
        subprocess.run(["sudo", "perf", "record", "-F", "999", "-g", "-p", str(a.pid), "-o", str(a.perf_dir / "perf.data"), "--", "sleep", str(a.perf_record)], capture_output=True)
        subprocess.run(["sudo", "perf", "record", "-F", "250", "--call-graph", "dwarf,24576", "-p", str(a.pid), "-o", str(a.perf_dir / "perf-dwarf.data"), "--", "sleep", "12"], capture_output=True)
        t.join()
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
