"""Cold-start latency of one query shape against a blowfish server (round H2b), standard library only.

Two modes:
  gen   DATA OUT.json   write the request bodies (the first N queries of the NQ test set, id only) for bm25 and hybrid;
                        run with uv from this directory (it uses common.py and engines.py)
  run   BODIES.json --url URL --shape bm25|hybrid [--n 100]
                        against a freshly started server with empty caches: time the first query, then the first N
                        queries one after another (cold), then the same N again (warm); print one JSON line

Latency is the client's wall time per request, over one connection.
"""

import argparse
import http.client
import json
import statistics
import time
from urllib.parse import urlparse


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def gen(args):
    from pathlib import Path

    from common import Data
    from engines import Turbopuffer

    data = Data(Path(args.data))
    e = Turbopuffer(data, "http://unused", "nq")
    out = {s: [{"path": p, "body": b.decode()} for p, b in (e.prepare(s, i, 10, False) for i in range(args.n))] for s in ("bm25", "vector", "hybrid")}
    Path(args.out).write_text(json.dumps(out))


def run(args):
    bodies = json.loads(open(args.bodies).read())[args.shape][: args.n]
    u = urlparse(args.url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)

    def one(b):
        t = time.perf_counter()
        conn.request("POST", b["path"], b["body"], {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:200]!r}")
        return (time.perf_counter() - t) * 1000

    cold = [one(b) for b in bodies]
    warm = [one(b) for b in bodies]
    print(json.dumps({
        "shape": args.shape, "n": len(bodies), "first_ms": round(cold[0], 1),
        "cold_p50_ms": round(statistics.median(cold), 1), "cold_p90_ms": round(pct(cold, 0.9), 1),
        "cold_mean_ms": round(statistics.fmean(cold), 1),
        "warm_p50_ms": round(statistics.median(warm), 1), "warm_p90_ms": round(pct(warm, 0.9), 1),
    }))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("gen")
    g.add_argument("data")
    g.add_argument("out")
    g.add_argument("--n", type=int, default=200)
    r = sub.add_parser("run")
    r.add_argument("bodies")
    r.add_argument("--url", required=True)
    r.add_argument("--shape", choices=["bm25", "hybrid"], required=True)
    r.add_argument("--n", type=int, default=100)
    a = p.parse_args()
    {"gen": gen, "run": run}[a.mode](a)
