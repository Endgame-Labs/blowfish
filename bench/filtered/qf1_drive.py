"""Round QF1 driver: one engine, some NB1 filters. Per filter: recall@10 (500 queries, 4 clients), a warmup, and N timed
passes of TOTAL requests at CLIENTS keep-alive clients. One JSON line per filter on stdout and appended to --out.
Usage: python qf1_drive.py ENGINE DATA --tag T --url U --filters f1,f2 [--knob EF] [--passes 3] [--total 24000] [--clients 16]
"""
import argparse, json, os, statistics, time
from pathlib import Path

import numpy as np

import multiprocessing as mp

import engines, measure


def _client(a, fname, knob, cpus, share, barrier, out):
    """Pre-encode every request, open the connection, then start together: timing covers only the requests."""
    try:
        os.sched_setaffinity(0, cpus)
        e = engines.make(a.engine, a)
        e.set_knob(knob)
        reqs = [e.prep(v, fname) for v in share]
        e.run(reqs[0])
        barrier.wait()
        start = time.time()
        for r in reqs:
            e.run(r)
        out.put((True, start, time.time()))
    except Exception as error:  # noqa: BLE001
        out.put((False, repr(error), 0))
        try:
            barrier.abort()
        except Exception:  # noqa: BLE001
            pass


def qps(a, q, fname, knob, clients, total):
    """Requests per second for `total` requests over `clients` processes, started together after encoding (the corrected driver)."""
    work = [q[i % len(q)] for i in range(total)]
    ctx = mp.get_context("fork")
    barrier, out = ctx.Barrier(clients), ctx.Queue()
    ps = [ctx.Process(target=_client, args=(a, fname, knob, a.cpus, work[k::clients], barrier, out)) for k in range(clients)]
    for p in ps:
        p.start()
    res = [out.get() for _ in ps]
    for p in ps:
        p.join()
    if not all(r[0] for r in res):
        raise RuntimeError([r[1] for r in res if not r[0]])
    return round(total / (max(r[2] for r in res) - min(r[1] for r in res)), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine"); p.add_argument("data", type=Path)
    p.add_argument("--tag", required=True); p.add_argument("--url", required=True)
    p.add_argument("--namespace", default="nb1"); p.add_argument("--filters", required=True)
    p.add_argument("--knob", type=int, default=None); p.add_argument("--passes", type=int, default=3)
    p.add_argument("--total", type=int, default=24000); p.add_argument("--warm", type=int, default=3000)
    p.add_argument("--clients", type=int, default=16); p.add_argument("--cpus", default="6,7")
    p.add_argument("--out", type=Path, default=Path("qf1.jsonl"))
    a = p.parse_args()
    a.cpus = {int(x) for x in a.cpus.split(",") if x}
    a.dsn = a.uri = a.bucket = ""
    os.sched_setaffinity(0, a.cpus)
    q = np.load(a.data / "queries.npy")
    for f in a.filters.split(","):
        truth = np.load(a.data / f"truth_{f}.npy") if f != "all" else np.load(a.data / "truth_all.npy")
        rec, extra = measure.recall(a, q, f, truth, a.knob)
        qps(a, q, f, a.knob, a.clients, a.warm)
        qs = [qps(a, q, f, a.knob, a.clients, a.total) for _ in range(a.passes)]
        rec2, _ = measure.recall(a, q, f, truth, a.knob)
        row = {"tag": a.tag, "engine": a.engine, "filter": f, "knob": a.knob, "recall10": rec, "recall10_after": rec2,
               "qps": qs, "qps_median": statistics.median(qs), "at": time.strftime("%H:%M:%S"), **extra}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as o:
            o.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
