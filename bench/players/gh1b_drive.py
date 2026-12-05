"""Round GH1b: open-loop driver for the warm graph's heat and serving tests (NQ fixture).

  heat    --rate R --lo A --hi B   send queries [A, B) in order, paced at R q/s (open loop), poll the status every 10 s, and
                                   stop 20 s after a graph is usable. Prints one JSON line per poll.
  measure --rate R --lo A --hi B   send queries [A, B) over and over at R q/s for --seconds, then print recall@10 against
                                   the exact top 10, latency percentiles, and the server's CPU milliseconds per query.
  closed  --lo A --hi B            4 clients as fast as they go for --seconds; prints q/s (a capacity reading).
  recall  --lo A --hi B            one pass over [A, B) at a gentle rate; prints recall@10 (used for the IVF baseline).
  perquery --lo A --hi B --out F   one pass over [A, B); saves each query's recall@10 (index i - A) as a .npy file.

Common: --data DIR (queries.npy, truth.npy), --url, --ns, --pid (server PID, for CPU), --seconds.
Run with `uv run --with numpy python gh1b_drive.py ...`. Read-only against the server except the queries themselves.
"""

import argparse
import http.client
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


class Http:
    def __init__(self, url):
        u = urlparse(url)
        self.host, self.port = u.hostname, u.port
        self.c = http.client.HTTPConnection(self.host, self.port, timeout=120)

    def call(self, method, path, body=None):
        for attempt in range(3):
            try:
                self.c.request(method, path, body, {"content-type": "application/json"})
                return self.c.getresponse().read()
            except (http.client.HTTPException, OSError):
                self.c.close()
                self.c = http.client.HTTPConnection(self.host, self.port, timeout=120)
        raise RuntimeError("request failed")


def body(vec, k=10):
    return json.dumps({"rank_by": ["vector", "ANN", [float(x) for x in vec]], "top_k": k, "include_attributes": ["id"],
                       "consistency": {"level": "eventual"}}).encode()


def cpu_seconds(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / 100.0


class Run:
    """Open-loop sender: query j is due at start + j / rate, whatever the server's speed."""

    def __init__(self, a, q, truth):
        self.a, self.q, self.truth = a, q, truth
        self.lat, self.hits, self.n = [], [], 0
        self.lock = threading.Lock()

    def send(self, h, i):
        t = time.monotonic()
        raw = h.call("POST", f"/v2/namespaces/{self.a.ns}/query", body(self.q[i]))
        dt = (time.monotonic() - t) * 1000
        ids = [int(x["id"]) for x in json.loads(raw)["rows"]]
        hit = len(set(ids[:10]) & set(self.truth[i, :10].tolist())) / 10
        with self.lock:
            self.lat.append(dt)
            self.hits.append(hit)
            self.n += 1

    def go(self, stop, rate, workers=16, limit=None):
        lo, hi = self.a.lo, self.a.hi
        t0 = time.monotonic()
        counter = [0]
        clock = threading.Lock()

        def worker():
            h = Http(self.a.url)
            while not stop.is_set():
                with clock:
                    j = counter[0]
                    counter[0] += 1
                if limit is not None and j >= limit:
                    return
                due = t0 + j / rate
                wait = due - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self.send(h, lo + j % (hi - lo))

        ts = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
        for t in ts:
            t.start()
        return ts


def status(a):
    st = json.loads(Http(a.url).call("GET", "/_blowfish/v1/status"))["hot_graphs"].get(a.ns, {})
    gs = st.get("graphs", [])
    usable = any((g.get("calibration") or {}).get("usable") for g in gs)
    cal = next((g.get("calibration") for g in gs if g.get("calibration")), None)
    return gs, usable, cal


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["heat", "measure", "closed", "recall", "perquery"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--ns", default="nq")
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int, default=3452)
    p.add_argument("--rate", type=float, default=500)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--pid", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    q = np.load(a.data / "queries.npy")
    truth = np.load(a.data / "truth.npy")
    run = Run(a, q, truth)
    stop = threading.Event()
    if a.mode == "heat":
        run.go(stop, a.rate)
        t0, ready_at = time.monotonic(), None
        while time.monotonic() - t0 < a.minutes * 60:
            time.sleep(10)
            gs, usable, cal = status(a)
            with run.lock:
                last = run.lat[-500:]
                n = run.n
            print(json.dumps({"t": round(time.monotonic() - t0), "queries": n, "p50_ms": round(float(np.median(last)), 1) if last else None,
                              "building": any(g.get("building") for g in gs), "ready": cal is not None, "usable": usable,
                              "ef": (cal or {}).get("ef"), "trial_ef": (cal or {}).get("trial_ef"),
                              "build_cpu": (cal or {}).get("build_cpu_seconds"), "build_wall": (cal or {}).get("build_wall_seconds")}), flush=True)
            if usable and ready_at is None:
                ready_at = time.monotonic()
            if ready_at and time.monotonic() - ready_at > 20:
                break
        stop.set()
    elif a.mode == "recall":
        limit = a.hi - a.lo
        ts = run.go(stop, 100, 4, limit=limit)
        for t in ts:
            t.join()
        print(json.dumps({"mode": "recall", "n": run.n, "recall10": round(float(np.mean(run.hits)), 5)}))
    elif a.mode == "perquery":
        hits = np.zeros(a.hi - a.lo)
        nxt = [a.lo]
        lock = threading.Lock()

        def pq():
            h = Http(a.url)
            while True:
                with lock:
                    i = nxt[0]
                    nxt[0] += 1
                if i >= a.hi:
                    return
                ids = [int(x["id"]) for x in json.loads(h.call("POST", f"/v2/namespaces/{a.ns}/query", body(q[i])))["rows"]]
                hits[i - a.lo] = len(set(ids[:10]) & set(truth[i, :10].tolist())) / 10

        ts = [threading.Thread(target=pq) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        np.save(a.out, hits)
        print(json.dumps({"mode": "perquery", "n": len(hits), "recall10": round(float(hits.mean()), 5)}))
    elif a.mode == "measure":
        cpu0 = cpu_seconds(a.pid) if a.pid else 0
        t0 = time.monotonic()
        run.go(stop, a.rate)
        time.sleep(a.seconds)
        stop.set()
        wall = time.monotonic() - t0
        cpu1 = cpu_seconds(a.pid) if a.pid else 0
        with run.lock:
            n, lat, hits = run.n, np.array(run.lat), np.array(run.hits)
        print(json.dumps({"mode": "measure", "rate": a.rate, "n": n, "achieved_qps": round(n / wall, 1), "recall10": round(float(hits.mean()), 5),
                          "p50_ms": round(float(np.percentile(lat, 50)), 2), "p90_ms": round(float(np.percentile(lat, 90)), 2),
                          "p99_ms": round(float(np.percentile(lat, 99)), 2), "cpu_ms_per_query": round((cpu1 - cpu0) * 1000 / max(n, 1), 3)}))
    else:
        counts = [0] * 4

        def worker(k):
            h, i = Http(a.url), k
            while not stop.is_set():
                run.send(h, a.lo + i % (a.hi - a.lo))
                counts[k] += 1
                i += 4

        ts = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(4)]
        t0 = time.monotonic()
        for t in ts:
            t.start()
        time.sleep(a.seconds)
        stop.set()
        wall = time.monotonic() - t0
        print(json.dumps({"mode": "closed", "qps": round(sum(counts) / wall, 1), "recall10": round(float(np.mean(run.hits)), 5)}))


if __name__ == "__main__":
    main()
