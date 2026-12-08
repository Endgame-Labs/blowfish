# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.1"]
# ///
"""Round SF8b: warm ANN latency while a warm graph build runs, one arm per invocation.

Usage: measure.py BINARY STORE DATA OUT [--cpus 0-5] [--sat N] [--cap SECONDS] [--tail SECONDS]

Starts BINARY read-only on a copy of STORE (the caller copies it), heats the namespace with 16 closed-loop
clients until the graph build starts (t0), stops them, waits 30 s, then measures 1 client for 60 s, 4 clients
for 60 s, and 1 client until the build ends (or 30 minutes). With `--sat N` (Round SF8c) it instead runs N
closed-loop clients, recorded as phase "sat", from 30 s after the build starts until the build ends or `--cap`
seconds (default 900) have passed. Round GV1: the server runs with the default recall sampling (SF8b and SF8c set
the rate to 0, which switches the calibration replay off, so no graph could ever start serving), the first status
with calibration is recorded as `first_pass_s`, the first with a usable graph as `serving_s`, and `--sat` keeps its
clients (phase "sat_serving") for `--tail` seconds (default 120) after serving starts, then stops. Writes OUT/requests.jsonl (phase, t since t0 in s,
latency ms), OUT/status.jsonl, and OUT/summary.json. The caller owns and deletes OUT.
"""

import http.client, json, multiprocessing as mp, os, pathlib, signal, statistics, subprocess, sys, time
import numpy as np

binary, store, data, out = (pathlib.Path(a).resolve() for a in sys.argv[1:5])
cpus = sys.argv[sys.argv.index("--cpus") + 1] if "--cpus" in sys.argv else "0-5"
sat = int(sys.argv[sys.argv.index("--sat") + 1]) if "--sat" in sys.argv else 0
cap = float(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else 900.0
tail = float(sys.argv[sys.argv.index("--tail") + 1]) if "--tail" in sys.argv else 120.0
PORT = 18443
out.mkdir(parents=True, exist_ok=True)
queries = np.load(data / "queries.npy")
bodies = [
    json.dumps({"rank_by": ["vector", "ANN", q.tolist()], "top_k": 10, "include_attributes": False}, separators=(",", ":")).encode()
    for q in queries
]


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    try:
        c.request("GET", path)
        r = c.getresponse()
        raw = r.read()
        assert r.status == 200, raw[:300]
        return json.loads(raw)
    finally:
        c.close()


def status():
    return get("/_blowfish/v1/status")["hot_graphs"].get("nq", {"graphs": [], "answered": 0})


def client(offset, stride, stop_at, record, q):
    """Closed loop until `stop_at` (monotonic) or SIGTERM; puts a list of (monotonic, ms) at the end."""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    done = []
    flag = [False]
    signal.signal(signal.SIGTERM, lambda *_: flag.__setitem__(0, True))
    i = offset
    while not flag[0] and time.monotonic() < stop_at:
        t = time.monotonic()
        c.request("POST", "/v2/namespaces/nq/query", bodies[i % len(bodies)], {"content-type": "application/json"})
        r = c.getresponse()
        r.read()
        assert r.status == 200
        if record:
            done.append((t, (time.monotonic() - t) * 1e3))
        i += stride
    q.put(done)


def run_clients(n, seconds, record=True):
    q = mp.Queue()
    stop_at = time.monotonic() + seconds
    ps = [mp.Process(target=client, args=(k * 97, n, stop_at, record, q)) for k in range(n)]
    for p in ps:
        p.start()
    rows = [x for _ in ps for x in q.get()]
    for p in ps:
        p.join()
    return rows


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))]


toml = f"""listen = "127.0.0.1:{PORT}"
require_auth = false
[engine]
indexing = false
[storage]
url = "file://{store}"
read_only = true
[storage.cache]
memory_bytes = {4 * 2**30}
disk_bytes = 0
"""
(out / "server.toml").write_text(toml)
log = (out / "server.log").open("wb")
server = subprocess.Popen(["taskset", "-c", cpus, str(binary), "serve", "--config", str(out / "server.toml")], stdout=log, stderr=log, start_new_session=True)
summary = {}
try:
    for _ in range(120):
        try:
            status()
            break
        except Exception:
            assert server.poll() is None, "server exited"
            time.sleep(1)
    heat = []
    hq = mp.Queue()
    far = time.monotonic() + 3600
    heat = [mp.Process(target=client, args=(k * 211, 16, far, False, hq)) for k in range(16)]
    for p in heat:
        p.start()
    began = time.monotonic()
    while True:
        s = status()
        if any(g.get("building") for g in s["graphs"]):
            break
        assert time.monotonic() - began < 900, "build never started"
        time.sleep(1)
    t0 = time.monotonic()
    for p in heat:
        os.kill(p.pid, signal.SIGTERM)
    for p in heat:
        p.join()
    print("build started after", round(t0 - began), "s", flush=True)
    sf = (out / "status.jsonl").open("w")

    def snap():
        s = status()
        sf.write(json.dumps({"t": round(time.monotonic() - t0, 1), "status": s}) + "\n")
        sf.flush()
        return s

    snap()
    while time.monotonic() - t0 < 30:
        time.sleep(1)
    reqs = []
    for phase, n, seconds in (() if sat else (("one", 1, 60), ("four", 4, 60))):
        snap()
        reqs += [(phase, t - t0, ms) for t, ms in run_clients(n, seconds)]
    # One client until the build ends, in 10 s slices with a status read between them.
    ended = first_pass = serving = None
    while time.monotonic() - t0 < (30 + cap if sat else 1800):
        s = snap()
        now = time.monotonic() - t0
        if first_pass is None and any(g.get("calibration") for g in s["graphs"]):
            first_pass = now
        if serving is None and any((g.get("calibration") or {}).get("usable") for g in s["graphs"]):
            serving = now
        if not any(g.get("building") for g in s["graphs"]):
            ended = now
            break
        if sat and serving is not None and now - serving > tail:
            break
        phase = "sat_serving" if serving is not None else "sat"
        reqs += [(phase if sat else "tail", t - t0, ms) for t, ms in run_clients(sat or 1, 10)]
    final = snap()
    with (out / "requests.jsonl").open("w") as f:
        for r in reqs:
            f.write(json.dumps(r) + "\n")
    for phase in ("sat", "sat_serving") if sat else ("one", "four", "tail"):
        v = [ms for p, _, ms in reqs if p == phase]
        if not v:
            continue
        summary[phase] = {"n": len(v), "p50": pct(v, 0.5), "p90": pct(v, 0.9), "p99": pct(v, 0.99), "mean": statistics.fmean(v)}
    summary["build_ended_s_after_start"] = ended
    summary["first_pass_s"] = first_pass
    summary["serving_s"] = serving
    summary["final_status"] = final
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "final_status"}, indent=1))
finally:
    os.killpg(server.pid, signal.SIGTERM)
    server.wait(timeout=60)
