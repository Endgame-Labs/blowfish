"""NB1 measurement: recall@10, 1-client latency, and 16-client throughput per filter, plus a cold mode.

Usage:
  uv run --group others python measure.py ENGINE DATA --tag T [--url U] [--namespace N] [--dsn D] [--uri URI]
      [--bucket B] [--knobs "a;b;c"] [--filters f1,f2] [--cpus 6,7] [--out results.jsonl] [--mode sweep|full|cold]

Modes:
- sweep: recall only, for every knob (500 queries per filter, four clients). Then, per filter, the cheapest knob
  (in the order given) that reaches recall 0.95, and the one that reaches 0.99, are measured in full.
- full: recall, 1-client latency (the 500 queries once, after the recall pass has warmed the engine), and 16-client
  throughput (2,000 queries), for each knob and filter. The knob is an engine setting; blowfish's nprobe is a server
  setting, so a blowfish sweep restarts the server and runs `full` once per value.
- cold: for a fresh process and an empty cache (the runner arranges it). Per filter, the first 50 queries one at a
  time: p50, p90, the first query's time, and the bytes received on the network interface per query (S3 traffic).
Knobs: qdrant and opensearch "ef"; lancedb "nprobes,refine"; paradedb "ef,max_scan_tuples".
Each filter's truth is the exact filtered cosine top 10 (`truth_<filter>.npy`). One JSON line per
(engine, filter, knob) goes to --out.
"""

import argparse
import json
import multiprocessing as mp
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import engines


def parse_knob(engine, s):
    s = s.strip()
    if engine in ("qdrant", "opensearch"):
        return int(s)
    if engine in ("lancedb", "paradedb"):
        a, b = s.split(",")
        return (int(a), int(b))
    return None


def net_rx():
    best = (0, None)
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, rest = line.split(":")
        name = name.strip()
        if name == "lo" or name.startswith(("docker", "veth", "br-")):
            continue
        rx = int(rest.split()[0])
        if rx >= best[0]:
            best = (rx, name)
    return best[0]


def recall_of(got, truth):
    return float(np.mean([len(set(g) & set(t.tolist())) / 10 for g, t in zip(got, truth)]))


def recall(a, q, fname, truth, knob):
    local = threading.local()

    def run(i):
        e = getattr(local, "e", None)
        if e is None:
            e = local.e = engines.make(a.engine, a)
        e.set_knob(knob)
        return e.run(e.prep(q[i], fname))

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(run, range(len(q))))
    empty = sum(1 for g in got if len(g) == 0)
    short = sum(1 for g, t in zip(got, truth) if len(g) < min(10, len(t)))
    return round(recall_of(got, truth), 4), {"empty": empty, "short": short}


def latency(a, q, fname, knob, n=None):
    e = engines.make(a.engine, a)
    e.set_knob(knob)
    reqs = [e.prep(v, fname) for v in (q if n is None else q[:n])]
    t, srv = [], []
    for r in reqs:
        s = time.perf_counter()
        e.run(r)
        t.append((time.perf_counter() - s) * 1000)
        if e.server_ms is not None:
            srv.append(float(e.server_ms))
    p = lambda x, v=t: round(float(np.percentile(v, x)), 1)
    out = {"p50": p(50), "p90": p(90), "p99": p(99), "mean": round(float(np.mean(t)), 1), "first": round(t[0], 1)}
    if srv:
        out["server_p50"], out["server_p90"] = p(50, srv), p(90, srv)
    return out


def _worker(a, q, fname, knob, cpus, start, out, share):
    try:
        if cpus:
            os.sched_setaffinity(0, cpus)
        e = engines.make(a.engine, a)
        e.set_knob(knob)
        reqs = [e.prep(v, fname) for v in share]
        e.run(reqs[0])
        while time.time() < start:
            time.sleep(0.0005)
        for r in reqs:
            e.run(r)
        out.put((True, time.time()))
    except Exception as error:  # noqa: BLE001
        out.put((False, repr(error)))


def qps(a, q, fname, knob, clients=16, total=2000):
    work = [q[i % len(q)] for i in range(total)]
    if engines.make(a.engine, a).inproc:
        es = []
        for _ in range(clients):
            e = engines.make(a.engine, a)
            e.set_knob(knob)
            es.append(e)
        barrier = threading.Barrier(clients + 1)

        def run(k):
            reqs = [es[k].prep(v, fname) for v in work[k::clients]]
            barrier.wait()
            for r in reqs:
                es[k].run(r)

        ths = [threading.Thread(target=run, args=(k,)) for k in range(clients)]
        for t in ths:
            t.start()
        barrier.wait()
        s = time.perf_counter()
        for t in ths:
            t.join()
        return round(total / (time.perf_counter() - s), 1)
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    start = time.time() + 2.0 + 0.1 * clients
    ps = [ctx.Process(target=_worker, args=(a, q, fname, knob, a.cpus, start, out, work[k::clients]))
          for k in range(clients)]
    for p in ps:
        p.start()
    ends = []
    try:
        while len(ends) < len(ps):
            try:
                ok, v = out.get(timeout=1)
            except queue.Empty:
                bad = [p.exitcode for p in ps if p.exitcode not in (None, 0)]
                if bad:
                    raise RuntimeError(f"workers exited: {bad}")
                continue
            if not ok:
                raise RuntimeError(v)
            ends.append(v)
    finally:
        for p in ps:
            if p.is_alive():
                p.terminate()
            p.join()
    return round(total / (max(ends) - start), 1)


def emit(a, rec):
    rec = {"engine": a.engine, "tag": a.tag, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine")
    p.add_argument("data", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--url", default="")
    p.add_argument("--namespace", default=engines.NS_DEFAULT)
    p.add_argument("--dsn", default="")
    p.add_argument("--uri", default="")
    p.add_argument("--bucket", default="")
    p.add_argument("--knobs", default="")
    p.add_argument("--filters", default=",".join(engines.FILTERS))
    p.add_argument("--cpus", default="")
    p.add_argument("--mode", default="full", choices=["sweep", "full", "cold"])
    p.add_argument("--cold-n", type=int, default=50)
    p.add_argument("--out", type=Path, default=Path("results.jsonl"))
    a = p.parse_args()
    a.cpus = {int(x) for x in a.cpus.split(",") if x}
    if a.cpus:
        os.sched_setaffinity(0, a.cpus)
    q = np.load(a.data / "queries.npy")
    knobs = [parse_knob(a.engine, k) for k in a.knobs.split(";")] if a.knobs else [None]
    fnames = a.filters.split(",")
    truths = {f: np.load(a.data / f"truth_{f}.npy") for f in fnames}

    if a.mode == "cold":
        for f in fnames:
            r0, t0 = net_rx(), time.time()
            lat = latency(a, q, f, knobs[0], n=a.cold_n)
            lat["bytes_per_query"] = round((net_rx() - r0) / a.cold_n)
            emit(a, {"filter": f, "knob": knobs[0], "mode": "cold", "n": a.cold_n, "latency_ms": lat})
        return

    if a.mode == "sweep":
        table = {f: [] for f in fnames}
        for k in knobs:
            for f in fnames:
                r, extra = recall(a, q, f, truths[f], k)
                table[f].append((k, r))
                emit(a, {"filter": f, "knob": k, "mode": "sweep", "recall10": r, **extra})
        chosen = {}
        for f in fnames:
            for target in (0.95, 0.99):
                hit = [k for k, r in table[f] if r >= target]
                chosen.setdefault(f, {})[target] = hit[0] if hit else None
            if all(v is None for v in chosen[f].values()):
                chosen[f]["best"] = max(table[f], key=lambda x: x[1])[0]
        for f in fnames:
            done = set()
            for target, k in chosen[f].items():
                if k in done and k is not None:
                    continue
                done.add(k)
                if k is None and target != "best":
                    emit(a, {"filter": f, "mode": "unreached", "target": target})
                    continue
                run_full(a, q, f, truths[f], k, target)
        return

    for k in knobs:
        for f in fnames:
            run_full(a, q, f, truths[f], k, None)


def run_full(a, q, f, truth, k, target):
    r, extra = recall(a, q, f, truth, k)
    lat = latency(a, q, f, k)
    emit(a, {"filter": f, "knob": k, "mode": "full", "target": target, "recall10": r, **extra, "latency_ms": lat,
             "qps16": qps(a, q, f, k)})


if __name__ == "__main__":
    main()
