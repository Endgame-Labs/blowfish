"""Round F6: closed-loop NB1 driver with per-request latency and server counters.

Run from bench/filtered (it imports engines.py there):
  uv run --group others python ../players/f6_drive.py DATA --url U --filter NAME --clients N [--total 4000] --tag T --out FILE
  ... --answers FILE   also writes the ranked IDs of the 500 queries (one client) and their recall@10 to FILE.

One process per client with a keep-alive connection, request bodies encoded before the clock starts. The record holds
q/s, p50, p90, and p99 in ms, and the change of the server's shed and typed counters over the run.
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, os.getcwd())
import engines  # noqa: E402

COUNTERS = re.compile(r'^(blowfish_warm_graph_shed_total|blowfish_typed_queries_total)(\{[^}]*\})? ([0-9.e+]+)$', re.M)


def counters(url):
    text = urllib.request.urlopen(url + "/metrics", timeout=10).read().decode()
    return {m.group(1) + (m.group(2) or ""): float(m.group(3)) for m in COUNTERS.finditer(text)}


def worker(a, q, start, out, share, cpus):
    try:
        os.sched_setaffinity(0, cpus)
        e = engines.make("blowfish", a)
        reqs = [e.prep(v, a.filter) for v in share]
        e.run(reqs[0])
        while time.time() < start:
            time.sleep(0.0005)
        lat = []
        for r in reqs:
            s = time.perf_counter()
            e.run(r)
            lat.append((time.perf_counter() - s) * 1000)
        out.put((True, time.time(), lat))
    except Exception as error:  # noqa: BLE001
        out.put((False, repr(error), []))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--namespace", default="nb1")
    p.add_argument("--filter", default="all")
    p.add_argument("--clients", type=int, default=16)
    p.add_argument("--total", type=int, default=4000)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpus", default="6,7")
    p.add_argument("--answers", type=Path)
    a = p.parse_args()
    a.engine, a.dsn, a.uri, a.bucket = "blowfish", "", "", ""
    a.knobs = ""
    cpus = {int(x) for x in a.cpus.split(",")}
    os.sched_setaffinity(0, cpus)
    q = np.load(a.data / "queries.npy")
    if a.answers:
        e = engines.make("blowfish", a)
        got = [e.run(e.prep(v, a.filter)) for v in q]
        truth = np.load(a.data / f"truth_{a.filter}.npy")
        rec = float(np.mean([len(set(g) & set(t.tolist())) / 10 for g, t in zip(got, truth)]))
        a.answers.write_text(json.dumps({"recall10": rec, "ids": [[str(x) for x in g] for g in got]}))
    work = [q[i % len(q)] for i in range(a.total)]
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    start = time.time() + 2.0 + 0.1 * a.clients
    before = counters(a.url)
    ps = [ctx.Process(target=worker, args=(a, q, start, out, work[k::a.clients], cpus)) for k in range(a.clients)]
    for pr in ps:
        pr.start()
    ends, lat = [], []
    for _ in ps:
        ok, v, l = out.get(timeout=600)
        if not ok:
            raise RuntimeError(v)
        ends.append(v)
        lat += l
    for pr in ps:
        pr.join()
    after = counters(a.url)
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in after if after.get(k, 0) != before.get(k, 0)}
    pc = lambda x: round(float(np.percentile(lat, x)), 2)
    rec = {"tag": a.tag, "filter": a.filter, "clients": a.clients, "total": a.total, "qps": round(a.total / (max(ends) - start), 1),
           "p50": pc(50), "p90": pc(90), "p99": pc(99), "counters": delta, "at": time.strftime("%H:%M:%S")}
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
