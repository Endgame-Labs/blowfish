# /// script
# requires-python = ">=3.12"
# ///
"""Round TF1: interleaved A/B of two scale-server builds, each on its own store of the same corpus.

usage: tf1_ab.py BIN_A STORAGE_A BIN_B STORAGE_B OUT_DIR [--rounds 10] [--port 8340] [--cold 300]
Workload: 300 BM25 queries (bm25-msmarco.json 100..399) and 100 of them again with a two-word phrase filter
(`ContainsTokenSequence`). Both servers run at once (fresh processes), and every phase alternates between them at
the finest grain it has, so another worker's load on the shared VM lands on both arms alike:
  answers  all 400 queries once on each arm (ids and score values kept; the arms must match exactly),
  warm c1  --rounds passes, one client, each query timed on A and B back to back (the order flips per query),
  warm c16 --rounds passes, 16 clients, arms alternating per pass (throughput and latency),
  cold     the first --cold queries plus the phrase ones, `/_bench/drop_caches` then the query, A and B back to back
           (engine caches only; the OS page cache stays).
Servers are stopped by their recorded PID. Prints p50 / p90 per arm, the ratio B/A, and whether the answers match."""
import argparse, http.client, json, os, statistics, subprocess, sys, threading, time
from pathlib import Path

WORK = Path(os.environ.get("TF1_WORKLOAD", "bench/scale/data/bm25-msmarco.json"))


def workload():
    items = json.load(open(WORK))[100:400]
    out = []
    for w in items:
        out.append(dict(w["request"], include_attributes=["id"]))
    for w in items[:100]:
        r = dict(w["request"], include_attributes=["id"])
        words = w["request"]["rank_by"][2].lower().split()
        if len(words) >= 2:
            r["filters"] = ["text", "ContainsTokenSequence", " ".join(words[:2])]
            out.append(r)
    return out


class Client:
    def __init__(self, port):
        self.port = port
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)

    def post(self, path, body=None):
        self.conn.request("POST", path, body=json.dumps(body) if body is not None else None, headers={"content-type": "application/json"})
        r = self.conn.getresponse()
        return r.status, r.read()

    def query(self, req):
        t = time.perf_counter()
        status, data = self.post("/v2/namespaces/msmarco/query", req)
        ms = (time.perf_counter() - t) * 1000
        assert status == 200, (status, data[:200])
        return ms, data


def start(binary, storage, port, log):
    cfg = json.load(open(storage))
    cfg["read_only"] = True
    ro = Path(storage).with_suffix(".ro.json")
    ro.write_text(json.dumps(cfg))
    env = dict(os.environ, RAYON_NUM_THREADS="4", MALLOC_ARENA_MAX="2")
    p = subprocess.Popen([binary, str(ro), f"127.0.0.1:{port}"], stdout=log, stderr=log, env=env)
    for _ in range(300):
        time.sleep(0.2)
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            c.request("GET", "/"); c.getresponse().read()
            return p
        except Exception:
            pass
    p.kill(); raise SystemExit("server did not start")


def get_totals(port):
    """Object-store GET requests and bytes so far (the server's own counters)."""
    import re
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/metrics")
    n = b = 0.0
    for line in c.getresponse().read().decode().splitlines():
        m = re.match(r'blowfish_object_store_(requests|bytes)_total\{(.*)\} (\S+)', line)
        if m and 'op="get"' in m[2]:
            if m[1] == "requests":
                n += float(m[3])
            else:
                b += float(m[3])
    return n, b


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("sa"); ap.add_argument("b"); ap.add_argument("sb"); ap.add_argument("out")
    ap.add_argument("--rounds", type=int, default=10); ap.add_argument("--port", type=int, default=8340); ap.add_argument("--cold", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "servers.log", "ab")
    qs = workload()
    names = ("a", "b")
    procs = {"a": start(a.a, a.sa, a.port, log), "b": start(a.b, a.sb, a.port + 1, log)}
    ports = {"a": a.port, "b": a.port + 1}
    res = {n: {} for n in names}
    try:
        cl = {n: Client(ports[n]) for n in names}
        answers = {n: [[(r["id"], r.get("$dist")) for r in json.loads(cl[n].query(q)[1])["rows"]] for q in qs] for n in names}
        same = answers["a"] == answers["b"]
        per = {n: [[] for _ in qs] for n in names}
        for rnd in range(a.rounds):
            for i, q in enumerate(qs):
                for n in (names if (i + rnd) % 2 == 0 else names[::-1]):
                    per[n][i].append(cl[n].query(q)[0])
        for n in names:
            # `min` is each query's best time over the rounds (load from other workers only adds time).
            best = [min(x) for x in per[n]]
            every = [t for x in per[n] for t in x]
            res[n]["warm_c1"] = dict(p50=pct(every, .5), p90=pct(every, .9), min_p50=pct(best, .5), min_p90=pct(best, .9))
        lat = {n: [] for n in names}
        wall = {n: 0.0 for n in names}
        for rnd in range(a.rounds):
            for n in (names if rnd % 2 == 0 else names[::-1]):
                guard = threading.Lock()
                def worker(chunk):
                    c = Client(ports[n])
                    mine = [c.query(q)[0] for q in chunk]
                    with guard:
                        lat[n].extend(mine)
                t = time.perf_counter()
                threads = [threading.Thread(target=worker, args=(qs[i::16],)) for i in range(16)]
                [x.start() for x in threads]; [x.join() for x in threads]
                wall[n] += time.perf_counter() - t
        for n in names:
            res[n]["warm_c16"] = dict(p50=pct(lat[n], .5), p90=pct(lat[n], .9), qps=len(lat[n]) / wall[n])
        cq = qs[:a.cold] + qs[300:]
        cold = {n: [[] for _ in cq] for n in names}
        g0 = {n: get_totals(ports[n]) for n in names}
        for rnd in range(max(1, a.rounds // 2)):
            for i, q in enumerate(cq):
                for n in (names if (i + rnd) % 2 == 0 else names[::-1]):
                    cl[n].post("/_bench/drop_caches"); time.sleep(0.03)
                    cold[n][i].append(cl[n].query(q)[0])
        for n in names:
            g1 = get_totals(ports[n])
            best = [min(x) for x in cold[n]]
            every = [t for x in cold[n] for t in x]
            runs = len(every)
            res[n]["cold"] = dict(p50=pct(every, .5), p90=pct(every, .9), min_p50=pct(best, .5), min_p90=pct(best, .9),
                                  gets=(g1[0] - g0[n][0]) / runs, kb=(g1[1] - g0[n][1]) / runs / 1000)
    finally:
        for p in procs.values():
            p.terminate(); p.wait()
    print("answers identical across arms (ids and score values, %d queries):" % len(qs), same)
    for key in ("warm_c1", "warm_c16", "cold"):
        for m in ("p50", "p90") + (("min_p50", "min_p90") if key != "warm_c16" else ("qps",)) + (("gets", "kb") if key == "cold" else ()):
            va, vb = res["a"][key][m], res["b"][key][m]
            print(f"{key:9s} {m:4s} A {va:9.3f}  B {vb:9.3f}  B/A {vb / va:.3f}")
    json.dump(res, open(out / "summary.json", "w"))


main()
