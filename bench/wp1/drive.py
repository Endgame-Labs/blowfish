# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.4"]
# ///
"""Round WP1: closed-loop strong top_k 10 ID-only queries at N keep-alive clients, with the object-store
HEAD rate, status counts, and server CPU per query read around the timed window.

Usage: uv run drive.py --port 18443 --queries queries.npy --clients 64 --seconds 20 --server-pid PID \
           [--warmup 5] [--procs 16] [--namespace nq] [--label old] [--out results.jsonl]
Requests are encoded before the clock starts. Clients are `procs` processes, each running its share of
the connections on one asyncio loop with a hand-rolled HTTP/1.1 keep-alive reader (Content-Length bodies).
Prints one JSON line: q/s, queries the warm graph answered, p50/p90/p99 in ms, HEADs per second, HEAD statuses, errors, CPU ms per query.
"""
import argparse
import asyncio
import json
import multiprocessing as mp
import os
import re
import time
import urllib.request

import numpy as np


def body(q, k):
    return json.dumps({"rank_by": ["vector", "ANN", q.tolist()], "top_k": k, "include_attributes": False},
                      separators=(",", ":")).encode()


async def conn_loop(host, port, path, bodies, start_idx, t_start, t_warm, t_end, lat, errors):
    reader, writer = await asyncio.open_connection(host, port)
    head = f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: ".encode()
    i = start_idx
    n = len(bodies)
    while True:
        t0 = time.perf_counter()
        if t0 >= t_end:
            break
        b = bodies[i % n]
        i += 97
        writer.write(head + str(len(b)).encode() + b"\r\n\r\n" + b)
        raw = await reader.readuntil(b"\r\n\r\n")
        status = int(raw[9:12])
        m = re.search(rb"(?i)content-length: *(\d+)", raw)
        if not m:
            raise RuntimeError("response without Content-Length")
        await reader.readexactly(int(m.group(1)))
        t1 = time.perf_counter()
        if status != 200:
            errors.append(status)
        if t0 >= t_warm:
            lat.append(t1 - t0)
    writer.close()


def worker(args):
    (idx, conns, port, path, bodies, t_start, t_warm, t_end, q) = args

    async def main():
        lat, errors = [], []
        await asyncio.gather(*(conn_loop("127.0.0.1", port, path, bodies, idx * 1000 + c * 7, t_start, t_warm, t_end,
                                         lat, errors) for c in range(conns)))
        return lat, errors

    lat, errors = asyncio.run(main())
    q.put((np.array(lat, dtype=np.float64), len(errors)))


def metrics(port):
    raw = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10).read().decode()
    heads = {}
    for line in raw.splitlines():
        m = re.match(r'blowfish_object_store_requests_total\{(.*)\} (\S+)', line)
        if m and 'op="head"' in m[1]:
            st = re.search(r'status="([^"]*)"', m[1])
            key = st[1] if st else "?"
            heads[key] = heads.get(key, 0) + float(m[2])
    return heads


def answered(port, ns):
    """Queries the warm graph has answered so far (so a run can show the graph served them)."""
    raw = urllib.request.urlopen(f"http://127.0.0.1:{port}/_blowfish/v1/status", timeout=10).read()
    return json.loads(raw)["hot_graphs"].get(ns, {}).get("answered", 0)


def cpu_seconds(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--clients", type=int, required=True)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--warmup", type=float, default=5)
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--namespace", default="nq")
    p.add_argument("--server-pid", type=int, required=True)
    p.add_argument("--label", default="")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--out")
    a = p.parse_args()
    qs = np.load(a.queries)[:2000]
    bodies = [body(q, a.k) for q in qs]
    path = f"/v2/namespaces/{a.namespace}/query"
    procs = min(a.procs, a.clients)
    shares = [a.clients // procs + (1 if i < a.clients % procs else 0) for i in range(procs)]
    queue = mp.Queue()
    t_start = time.perf_counter() + 1.5
    t_warm = t_start + a.warmup
    t_end = t_warm + a.seconds
    workers = [mp.Process(target=worker, args=((i, shares[i], a.port, path, bodies, t_start, t_warm, t_end, queue),))
               for i in range(procs)]
    for w in workers:
        w.start()
    time.sleep(max(0, t_warm - time.perf_counter()))
    h0, c0, g0, w0 = metrics(a.port), cpu_seconds(a.server_pid), answered(a.port, a.namespace), time.perf_counter()
    time.sleep(max(0, t_end - time.perf_counter()))
    h1, c1, g1, w1 = metrics(a.port), cpu_seconds(a.server_pid), answered(a.port, a.namespace), time.perf_counter()
    lats, errors = [], 0
    for _ in workers:
        l, e = queue.get()
        lats.append(l)
        errors += e
    for w in workers:
        w.join()
    lat = np.concatenate(lats) * 1000
    wall = w1 - w0
    n_window = len(lat)
    heads = {k: h1.get(k, 0) - h0.get(k, 0) for k in set(h0) | set(h1)}
    out = {
        "label": a.label, "clients": a.clients, "queries": n_window, "qps": round(n_window / wall, 1),
        "p50_ms": round(float(np.percentile(lat, 50)), 3), "p90_ms": round(float(np.percentile(lat, 90)), 3),
        "p99_ms": round(float(np.percentile(lat, 99)), 3), "heads_per_s": round(sum(heads.values()) / wall, 1),
        "graph_answered": g1 - g0, "head_status": {k: int(v) for k, v in heads.items() if v}, "errors": errors,
        "server_cpu_ms_per_query": round((c1 - c0) / max(1, n_window) * 1000, 4),
    }
    print(json.dumps(out), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
