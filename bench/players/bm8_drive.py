"""Round BM8 (from HY2): warm hybrid, BM25, and vector latency at 1, 4, and 16 clients, plus an answer digest.

Usage: HYB_CONSISTENCY=eventual|strong \
  uv run --group others python ../players/hy2_drive.py DATA_DIR --url http://127.0.0.1:18100 --arm LABEL --out FILE.jsonl

For each shape (hybrid, vector, bm25; IDs only, limit 10, 50 candidates per hybrid leg) it runs one digest pass over
the queries (4 clients, answers kept in query order: ids and `$dist` bits, SHA-256), then for each client count a
discarded warm-up pass and a timed pass. Latency is per request over all clients; q/s is requests over wall time.
"""

import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import struct
import time
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hybrid"))
from common import Data
from engines import make


def run_client(eng, items, cpus, out):
    os.sched_setaffinity(0, cpus)
    c = eng.client()
    res = []
    for idx, prepared in items:
        path, body = prepared
        t = time.perf_counter()
        raw = c.post(path, body)
        ms = (time.perf_counter() - t) * 1000
        d = json.loads(raw)
        rows = d["results"][0]["rows"] if "results" in d else d["rows"]
        res.append((idx, ms, [(r["id"], r.get("$dist")) for r in rows]))
    out.put((time.time(), res))


def drive(eng, prepared, clients, cpus):
    """Run `prepared` over `clients` processes; return (wall seconds, [(index, ms, rows)] sorted by index)."""
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    parts = [[(i, p) for i, p in enumerate(prepared) if i % clients == k] for k in range(clients)]
    t0 = time.time()
    ps = [ctx.Process(target=run_client, args=(eng, part, cpus, q)) for part in parts]
    for p in ps:
        p.start()
    got = [q.get() for _ in ps]
    for p in ps:
        p.join()
    wall = max(end for end, _ in got) - t0
    rows = sorted(itertools.chain.from_iterable(r for _, r in got), key=lambda r: r[0])
    return wall, rows


def digest(rows):
    h = hashlib.sha256()
    for _, _, answer in rows:
        for i, dist in answer:
            h.update(struct.pack("<qd", int(i), float("nan") if dist is None else float(dist)))
        h.update(b"|")
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18100")
    p.add_argument("--ns", default="nq")
    p.add_argument("--arm", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpus", default="6,7")
    p.add_argument("--shapes", default="hybrid,vector,bm25")
    p.add_argument("--digest-n", type=int, default=0, help="queries in the digest pass (0 = all)")
    a = p.parse_args()
    cpus = {int(c) for c in a.cpus.split(",")}
    os.sched_setaffinity(0, cpus)
    data = Data(a.data)
    eng = make("blowfish", data, url=a.url, ns=a.ns)
    consistency = os.environ.get("HYB_CONSISTENCY", "strong")
    n_all = len(data.q)
    sizes = {1: 1000, 4: 2000, 16: 3000}
    with a.out.open("a") as out:
        for shape in a.shapes.split(","):
            dn = a.digest_n or (n_all if shape.startswith("hybrid") else 1000)
            base, _, lim = shape.partition(":")
            lim = int(lim or 10)
            prep = [eng.prepare(base, i % n_all, lim, False) for i in range(dn)]
            _, rows = drive(eng, prep, 4, cpus)
            rec = {"arm": a.arm, "consistency": consistency, "shape": shape, "kind": "digest", "n": dn, "sha256": digest(rows)}
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + "\n")
            for clients, n in sizes.items():
                prep = [eng.prepare(base, i % 1000, lim, False) for i in range(n)]
                drive(eng, prep[: min(n, 1000)], clients, cpus)  # warm-up pass, discarded
                wall, rows = drive(eng, prep, clients, cpus)
                ms = np.array([r[1] for r in rows])
                pc = lambda x: round(float(np.percentile(ms, x)), 2)
                rec = {"arm": a.arm, "consistency": consistency, "shape": shape, "kind": "timing", "clients": clients, "n": n,
                       "p50": pc(50), "p90": pc(90), "p99": pc(99), "qps": round(n / wall, 1)}
                print(json.dumps(rec), flush=True)
                out.write(json.dumps(rec) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
