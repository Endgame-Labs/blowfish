"""Round MX1: a closed-loop warm scan beside a fixed-rate cold stream, on one server.

Usage: uv run python -I mx1_drive.py DATA --url U --seconds 60 --cold-rate 20 [--warm-clients 16] [--out F] [--tag T]
Warm: N client processes, one keep-alive connection each, `bucket < 50` ANN on namespace `nb1` (ids only, eventual).
Cold: open-loop at --cold-rate requests a second on namespace `cold`: ANN from a random corpus row (so each request
touches different clusters), unfiltered, ids only, eventual. Replies are hashed per request index so two arms' answers
can be compared. Prints one JSON line: warm q/s and p50/p90/p99, cold p50/p90/p99 and the achieved rate, and the
server's `blowfish_query_permits_held` gauges sampled once a second.
"""
import argparse, hashlib, json, multiprocessing as mp, threading, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import http.client
import numpy as np


def body(vec, filters=None):
    b = {"rank_by": ["vector", "ANN", [float(x) for x in vec]], "top_k": 10, "include_attributes": ["id"],
         "consistency": {"level": "eventual"}}
    if filters:
        b["filters"] = filters
    return json.dumps(b).encode()


def call(conn, ns, payload):
    conn.request("POST", f"/v2/namespaces/{ns}/query", payload, {"Content-Type": "application/json"})
    r = conn.getresponse(); d = r.read()
    if r.status != 200:
        raise RuntimeError(f"{r.status}: {d[:200]!r}")
    return d


def digest(d):
    ids = [row["id"] for row in json.loads(d)["rows"]]
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:12]


def warm_worker(k, a, bodies, start_at, stop_at, q):
    host, port = a.url.split("//")[1].split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=120)
    lat, dig, i = [], {}, k
    while time.time() < start_at:
        call(c, "nb1", bodies[i % len(bodies)]); i += a.warm_clients
    while time.time() < stop_at:
        j = i % len(bodies)
        t = time.perf_counter(); d = call(c, "nb1", bodies[j]); lat.append((time.perf_counter() - t) * 1000)
        if j not in dig and len(dig) < 40:
            dig[j] = digest(d)
        i += a.warm_clients
    q.put(("warm", lat, dig))


def cold_worker(a, vecs, start_at, stop_at, q):
    host, port = a.url.split("//")[1].split(":")
    local = threading.local()
    lat, dig, lock = [], {}, threading.Lock()

    def one(j):
        c = getattr(local, "c", None) or http.client.HTTPConnection(host, int(port), timeout=300)
        local.c = c
        t = time.perf_counter()
        try:
            d = call(c, "cold", body(vecs[j]))
        except Exception:
            local.c = None
            return
        with lock:
            lat.append((time.perf_counter() - t) * 1000)
            if j < 40:
                dig[j] = digest(d)

    pool, j, n = ThreadPoolExecutor(256), 0, 0
    while time.time() < start_at:
        time.sleep(0.01)
    t0 = time.time()
    while a.cold_rate > 0 and time.time() < stop_at:
        pool.submit(one, j % len(vecs)); j += 1; n += 1
        time.sleep(max(0, t0 + n / a.cold_rate - time.time()))
    pool.shutdown(wait=True)
    q.put(("cold", lat, dig))


def gauges(url):
    out = {}
    for line in urllib.request.urlopen(url + "/metrics").read().decode().splitlines():
        if line.startswith("blowfish_query_permits_held"):
            out[line.split("{")[1].split("}")[0]] = float(line.split()[-1])
    return out


def pct(x, p):
    return round(float(np.percentile(x, p)), 2) if len(x) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path); p.add_argument("--url", required=True); p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--cold-rate", type=float, default=0); p.add_argument("--warm-clients", type=int, default=16)
    p.add_argument("--out"); p.add_argument("--tag", default=""); p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    import os; os.sched_setaffinity(0, {6, 7})
    flt = ["bucket", "Lt", 50]
    qs = np.load(a.data / "queries.npy")
    warm_bodies = [body(v, flt) for v in qs]
    corpus = np.load(a.data / "corpus.f16", mmap_mode="r")
    rng = np.random.default_rng(a.seed)
    rows = rng.integers(0, len(corpus), 20000)
    vecs = np.asarray(corpus[np.sort(rows)], dtype=np.float32)[rng.permutation(len(rows))]
    cold_bodies = vecs
    q = mp.Queue()
    start_at, stop_at = time.time() + 5, time.time() + 5 + a.seconds
    ps = [mp.Process(target=warm_worker, args=(k, a, warm_bodies, start_at, stop_at, q)) for k in range(a.warm_clients)]
    if a.cold_rate > 0:
        ps.append(mp.Process(target=cold_worker, args=(a, cold_bodies, start_at, stop_at, q)))
    for x in ps: x.start()
    samples = []
    while time.time() < start_at: time.sleep(0.1)
    while time.time() < stop_at:
        samples.append(gauges(a.url)); time.sleep(1)
    wl, cl, wd, cd = [], [], {}, {}
    for _ in ps:
        kind, lat, dig = q.get()
        (wl if kind == "warm" else cl).extend(lat); (wd if kind == "warm" else cd).update(dig)
    for x in ps: x.join()
    held = lambda path: round(float(np.mean([s.get(f'path="{path}"', 0) for s in samples])), 2) if samples else None
    res = {"tag": a.tag, "cold_rate": a.cold_rate, "warm_clients": a.warm_clients, "seconds": a.seconds,
           "warm_qps": round(len(wl) / a.seconds, 1), "warm_p50": pct(wl, 50), "warm_p90": pct(wl, 90), "warm_p99": pct(wl, 99),
           "cold_n": len(cl), "cold_qps": round(len(cl) / a.seconds, 2), "cold_p50": pct(cl, 50), "cold_p90": pct(cl, 90), "cold_p99": pct(cl, 99),
           "held_general": held("general"), "held_columnar": held("columnar"),
           "warm_digest": hashlib.sha1(json.dumps(sorted(wd.items())).encode()).hexdigest()[:12],
           "cold_digest": hashlib.sha1(json.dumps(sorted(cd.items())).encode()).hexdigest()[:12]}
    print(json.dumps(res), flush=True)
    if a.out:
        open(a.out, "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
