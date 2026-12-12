"""WG1 driver: load a Euclidean (or any) dataset into a running blowfish, wait for the index, heat the warm graph, and
measure recall@10 and throughput at 16 keep-alive clients.

Usage: python drive.py DATA --url U [--namespace ns] [--metric euclidean_squared] [--type f32] load
       python drive.py DATA --url U heat [--minutes 20]          # steady load until the warm graph is usable (or give up)
       python drive.py DATA --url U measure [--passes 3] [--total 24000] [--clients 16] [--cpus 6,7] [--tag T]
`measure` prints one JSON line: recall@10 before and after, q/s per pass, the median, p50 and p99 of one client, and the
server's resident memory when --pid is given. `status` prints the server's hot-graph status for the namespace.
"""
import argparse, base64, http.client, json, multiprocessing as mp, os, statistics, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


class Http:
    def __init__(self, base, timeout=900):
        u = urlparse(base)
        self.conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
        self.headers = {"Content-Type": "application/json"}

    def call(self, method, path, body=None):
        for attempt in range(4):
            try:
                self.conn.request(method, path, body, self.headers)
                r = self.conn.getresponse()
                data = r.read()
                if r.status == 429 or r.status >= 500:
                    time.sleep(1 + attempt * 2)
                    continue
                break
            except (OSError, http.client.HTTPException):
                self.conn.close()
                time.sleep(1)
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:300]!r}")
        return data


def qbody(vec, ns):
    return json.dumps({"rank_by": ["vector", "ANN", [float(x) for x in vec]], "top_k": 10, "include_attributes": ["id"],
                       "consistency": {"level": "eventual"}}).encode()


def load(a, base):
    n, dim = base.shape
    local = threading.local()
    path = f"/v2/namespaces/{a.namespace}"
    schema = {"vector": {"type": f"[{dim}]{a.type}", "ann": {"distance_metric": a.metric}}}

    def send(body):
        h = getattr(local, "h", None) or Http(a.url)
        local.h = h
        h.call("POST", path, json.dumps(body).encode())

    pool, pending, t0 = ThreadPoolExecutor(4), [], time.monotonic()
    for s in range(0, n, 5000):
        v = base[s : s + 5000]
        body = {"upsert_columns": {"id": list(range(s, s + len(v))),
                                   "vector": [base64.b64encode(x.astype("<f4").tobytes()).decode() for x in v]}}
        if s == 0:
            body["schema"], body["distance_metric"] = schema, a.metric
            send(body)
        else:
            pending.append(pool.submit(send, body))
            while len(pending) >= 8:
                pending.pop(0).result()
    for x in pending:
        x.result()
    print(f"loaded {n} rows in {time.monotonic() - t0:.0f}s", flush=True)


def status(a):
    return json.loads(Http(a.url).call("GET", "/_blowfish/v1/status", b""))["hot_graphs"].get(a.namespace, {})


def recall(a, q, truth, count=1000, clients=4):
    def one(i):
        h = Http(a.url)
        out = []
        for j in range(i, count, clients):
            d = json.loads(h.call("POST", f"/v2/namespaces/{a.namespace}/query", qbody(q[j % len(q)], a.namespace)))
            got = {int(r["id"]) for r in d["rows"]}
            out.append(len(got & set(truth[j % len(q)].tolist())) / 10)
        return out
    with ThreadPoolExecutor(clients) as p:
        r = [x for part in p.map(one, range(clients)) for x in part]
    return round(float(np.mean(r)), 4)


def client(a, share, barrier, out, cpus):
    try:
        os.sched_setaffinity(0, cpus)
        h = Http(a.url)
        reqs = [qbody(v, a.namespace) for v in share]
        path = f"/v2/namespaces/{a.namespace}/query"
        h.call("POST", path, reqs[0])
        barrier.wait()
        start = time.time()
        for r in reqs:
            h.call("POST", path, r)
        out.put((True, start, time.time()))
    except Exception as e:  # noqa: BLE001
        out.put((False, repr(e), 0))
        try:
            barrier.abort()
        except Exception:  # noqa: BLE001
            pass


def qps(a, q, total, clients, cpus):
    work = [q[i % len(q)] for i in range(total)]
    ctx = mp.get_context("fork")
    barrier, out = ctx.Barrier(clients), ctx.Queue()
    ps = [ctx.Process(target=client, args=(a, work[k::clients], barrier, out, cpus)) for k in range(clients)]
    [p.start() for p in ps]
    res = [out.get() for _ in ps]
    [p.join() for p in ps]
    if not all(r[0] for r in res):
        raise RuntimeError([r[1] for r in res if not r[0]])
    return round(total / (max(r[2] for r in res) - min(r[1] for r in res)), 1)


def rss_mb(pid):
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) // 1024


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path); p.add_argument("--url", required=True)
    p.add_argument("--namespace", default="wg1"); p.add_argument("--metric", default="euclidean_squared")
    p.add_argument("--type", default="f32"); p.add_argument("--passes", type=int, default=3)
    p.add_argument("--total", type=int, default=24000); p.add_argument("--clients", type=int, default=16)
    p.add_argument("--cpus", default="6,7"); p.add_argument("--tag", default=""); p.add_argument("--pid", type=int)
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--recall-queries", type=int, default=1000)
    p.add_argument("cmd", choices=["load", "heat", "measure", "status", "recall"])
    a = p.parse_args()
    cpus = {int(x) for x in a.cpus.split(",") if x}
    if a.cmd == "load":
        return load(a, np.load(a.data / "base.npy"))
    if a.cmd == "status":
        return print(json.dumps(status(a), indent=1))
    q = np.load(a.data / "queries.npy"); truth = np.load(a.data / "truth.npy")
    if a.cmd == "heat":
        stop, t0, ready_at = threading.Event(), time.monotonic(), None

        def worker(k):
            h, i = Http(a.url), k
            while not stop.is_set():
                h.call("POST", f"/v2/namespaces/{a.namespace}/query", qbody(q[i % len(q)], a.namespace)); i += 4
        ts = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(4)]
        [t.start() for t in ts]
        while time.monotonic() - t0 < a.minutes * 60:
            time.sleep(10)
            gs = status(a).get("graphs", [])
            usable = any((g.get("calibration") or {}).get("usable") for g in gs)
            print(json.dumps({"t": round(time.monotonic() - t0), "graphs": len(gs), "usable": usable,
                              "building": [g.get("building") for g in gs]}), flush=True)
            if usable and ready_at is None:
                ready_at = time.monotonic()
            if ready_at and time.monotonic() - ready_at > 20:
                break
        stop.set()
        return print("usable" if ready_at else "never usable", round(time.monotonic() - t0))
    os.sched_setaffinity(0, cpus)
    if a.cmd == "recall":
        return print(json.dumps({"tag": a.tag, "queries": a.recall_queries, "recall10": recall(a, q, truth, a.recall_queries)}))
    rec = recall(a, q, truth, a.recall_queries)
    qps(a, q, 3000, a.clients, cpus)
    qs = [qps(a, q, a.total, a.clients, cpus) for _ in range(a.passes)]
    h, lat = Http(a.url), []
    for j in range(500):
        t = time.monotonic(); h.call("POST", f"/v2/namespaces/{a.namespace}/query", qbody(q[j % len(q)], a.namespace))
        lat.append((time.monotonic() - t) * 1000)
    st = status(a)
    row = {"tag": a.tag, "recall10": rec, "recall10_after": recall(a, q, truth, a.recall_queries), "qps": qs, "qps_median": statistics.median(qs),
           "p50_ms": round(float(np.percentile(lat, 50)), 2), "p99_ms": round(float(np.percentile(lat, 99)), 2),
           "answered": st.get("answered"), "graphs": len(st.get("graphs", [])),
           "rss_mb": rss_mb(a.pid) if a.pid else None}
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
