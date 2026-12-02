# /// script
# dependencies = ["numpy==2.5.4"]
# ///
"""Round T10: 16 query clients against a running server, optionally with a steady write stream.

Usage: uv run t10_drive.py RUN_DIR PORT SERVER_PID LABEL TOP_K SECONDS WRITE_RATE [PERF_SECONDS]
RUN_DIR/data holds queries.npy, truth.npy, new_vectors.npy (see t10_fixture.py). The writer sends
WRITE_RATE upserts/s, one row per request, alternating a rewrite of a random existing row (its own vector
plus small noise, so the exact truth barely moves) and a new row (fresh ID from 10,000,000 up).
Prints and saves RUN_DIR/LABEL.json: q/s, latencies, recall@k against the base truth, overlap with the
no-write result sets (RUN_DIR/baseline-k<k>.npy, written when WRITE_RATE is 0), server CPU per query, tail
size samples, and write latency. Environment: T10_ROWS (corpus rows, needed), T10_CLIENTS (default 16),
T10_WRITE_BATCH (rows per write request, default 1; the rate counts rows), T10_PERF_BIN (perf binary). With PERF_SECONDS and `T10_PERF=1`, records a perf profile mid-phase.
"""
import http.client, json, multiprocessing as mp, os, pathlib, subprocess, sys, threading, time
import numpy as np
import encodings.idna  # noqa: F401  (imported before any fork: a lazy import in a forked child deadlocks)
import socket
socket.getaddrinfo('127.0.0.1', 80)
mp.set_start_method("fork")  # macOS defaults to spawn, which re-runs this module-level script

run, port, pid, label, k, seconds, rate = sys.argv[1:8]
run, port, pid, k, seconds, rate = pathlib.Path(run), int(port), int(pid), int(k), float(seconds), float(rate)
perf_s = int(sys.argv[8]) if len(sys.argv) > 8 else 0
data = run / "data"
PERF = os.environ.get("T10_PERF_BIN", "/usr/lib/linux-tools/6.8.0-149-generic/perf")
HAVE_PERF = os.path.exists(PERF)  # macOS has no perf: instruction counters are then left out
CLIENTS = int(os.environ.get("T10_CLIENTS", "16"))
Q = np.load(data / "queries.npy")
TRUTH = np.load(data / "truth.npy")
NEW = np.load(data / "new_vectors.npy")
bodies = [json.dumps({"rank_by": ["vector", "ANN", q.tolist()], "top_k": k, "include_attributes": False},
                     separators=(",", ":")).encode() for q in Q]


def cpu():
    if not os.path.exists(f"/proc/{pid}/stat"):  # macOS: cumulative user + system time from ps
        t = subprocess.check_output(["ps", "-o", "time=", "-p", str(pid)], text=True).strip()
        days, _, t = t.rpartition("-")
        secs = [float(x) for x in t.split(":")]
        return sum(x * m for x, m in zip(reversed(secs), (1, 60, 3600))) + (float(days) * 86400 if days else 0)
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        c.request("GET", path)
        return json.loads(c.getresponse().read())
    finally:
        c.close()


def tail():
    try:
        return get("/v2/namespaces/nq/metadata").get("index", {}).get("unindexed_rows")
    except Exception:  # noqa: BLE001
        return None


def client(i, stop_at, out):
    try:
        client_loop(i, stop_at, out)
    except BaseException as e:  # noqa: BLE001
        print("client failed:", repr(e), file=sys.stderr, flush=True)
        out.put(([], {}))


def client_loop(i, stop_at, out):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    lat, res = [], {}
    while time.monotonic() < stop_at:
        qi = i % len(bodies)
        t = time.perf_counter()
        c.request("POST", "/v2/namespaces/nq/query", bodies[qi], {"content-type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        lat.append(time.perf_counter() - t)
        if r.status != 200:
            raise RuntimeError((r.status, raw[:200]))
        res[qi] = [int(row["id"]) for row in json.loads(raw)["rows"]]
        i += CLIENTS
    out.put((lat, res))


class Fx:
    """The fixture's generator (t10_fixture.py), copied so this script needs only numpy."""
    DIM, CENTERS, SIGMA, BLOCK = 768, 4096, 0.036, 50_000

    @staticmethod
    def centers():
        c = np.random.default_rng(1).standard_normal((Fx.CENTERS, Fx.DIM)).astype(np.float32)
        return c / np.linalg.norm(c, axis=1, keepdims=True)

    @staticmethod
    def block(b, c, n=50_000, salt=100):
        rng = np.random.default_rng(salt + b)
        x = c[rng.integers(0, Fx.CENTERS, n)] + Fx.SIGMA * rng.standard_normal((n, Fx.DIM)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x.astype(np.float16)


def writer(stop, lat, errors, counts):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    rng = np.random.default_rng(7)
    fx = Fx
    cen = fx.centers()
    blocks = {}
    due, n, nxt = time.monotonic(), 0, 10_000_000
    batch = int(os.environ.get("T10_WRITE_BATCH", "1"))  # rows per request; rate counts rows
    while not stop.is_set():
        rows = []
        for _ in range(batch):
            if n % 2 == 0:
                row = int(rng.integers(0, ROWS))
                b = row // fx.BLOCK
                if b not in blocks:
                    blocks[b] = fx.block(b, cen)
                v = blocks[b][row % fx.BLOCK].astype(np.float32) + 0.01 * rng.standard_normal(fx.DIM).astype(np.float32)
                v /= np.linalg.norm(v)
                counts[0] += 1
            else:
                row, v = nxt, NEW[(nxt - 10_000_000) % len(NEW)].astype(np.float32)
                nxt += 1
                counts[1] += 1
            n += 1
            rows.append({"id": row, "vector": np.round(v, 4).tolist()})
        body = json.dumps({"upsert_rows": rows}, separators=(",", ":"))
        t = time.perf_counter()
        try:
            c.request("POST", "/v2/namespaces/nq", body, {"content-type": "application/json"})
            r = c.getresponse()
            raw = r.read()
            if r.status != 200:
                errors.append((r.status, raw[:100]))
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        lat.append(time.perf_counter() - t)
        due += batch / rate
        stop.wait(max(0.0, due - time.monotonic()))


def writer_guard(*a):
    try:
        writer(*a)
    except BaseException as e:  # noqa: BLE001
        print("writer failed:", repr(e), file=sys.stderr, flush=True)


ROWS = int(os.environ["T10_ROWS"])


def burst(secs):
    q = mp.Queue()
    stop_at = time.monotonic() + secs
    ps = [mp.Process(target=client, args=(i, stop_at, q)) for i in range(CLIENTS)]
    [p.start() for p in ps]
    r = [q.get() for _ in ps]
    [p.join() for p in ps]
    return r


print("warm", flush=True)
burst(8)  # warm-up, untimed
print("warmed", flush=True)
stop, wlat, werr, counts = threading.Event(), [], [], [0, 0]
wt = None
if rate:
    wt = threading.Thread(target=writer_guard, args=(stop, wlat, werr, counts))
    wt.start()
    time.sleep(1)
tails = []
c0, t0 = cpu(), time.monotonic()
stop_flag = threading.Event()


def sample():
    while not stop_flag.is_set():
        tails.append((round(time.monotonic() - t0), tail()))
        stop_flag.wait(5)


threading.Thread(target=sample, daemon=True).start()
if perf_s and os.environ.get("T10_PERF"):
    threading.Timer(seconds / 3, lambda: subprocess.run(
        [PERF, "record", "-F", "199", "--call-graph", "dwarf,8192", "-p", str(pid), "-o", str(run / f"{label}.perf"),
         "--", "sleep", str(perf_s)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)).start()
def phases():
    try:
        d = get("/_blowfish/v1/status")["hot_graphs"]["nq"]
        c = d["graphs"][0]["calibration"]
        return d["answered"], c["phase_searches"], c["phase_cpu_seconds"], c["ef"], c["trial_ef"]
    except Exception:  # noqa: BLE001
        return None


ph0 = phases()
stat_file = run / f"{label}.stat"
stat = HAVE_PERF and subprocess.Popen([PERF, "stat", "-x,", "-e", "instructions,cycles", "-p", str(pid), "-o", str(stat_file),
                         "--", "sleep", str(seconds)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
res = burst(seconds)
if stat:
    stat.wait()
ph1 = phases()
elapsed, dcpu = time.monotonic() - t0, cpu() - c0
stop.set(), stop_flag.set()
if wt:
    wt.join()
lat = np.array(sorted(x for r in res for x in r[0]))
got = {}
for r in res:
    got.update(r[1])
n = len(lat)
hit = sum(len(set(ids[:k]) & set(map(int, TRUTH[qi][:k]))) for qi, ids in got.items()) / (k * len(got)) if k <= 10 else None
counters = {}
for line in (stat_file.read_text().splitlines() if HAVE_PERF else []):
    f = line.split(",")
    if len(f) > 2 and f[0].isdigit():
        counters[f[2].split(":")[0]] = int(f[0])
graph = None
if ph0 and ph1 and ph1[1] > ph0[1]:
    ns_ = ph1[1] - ph0[1]
    graph = {"answered": ph1[0] - ph0[0], "graph_searches": ns_, "ef": ph1[3], "trial_ef": ph1[4],
             "walk_us_per_search": round((ph1[2][0] - ph0[2][0]) / ns_ * 1e6, 1),
             "rerank_us_per_search": round((ph1[2][1] - ph0[2][1]) / ns_ * 1e6, 1),
             "other_phase_us_per_search": round((ph1[2][2] - ph0[2][2]) / ns_ * 1e6, 1)}
out = {"label": label, "graph": graph, "instr_per_query_k": round(counters.get("instructions", 0) / n / 1e3, 1),
       "cycles_per_query_k": round(counters.get("cycles", 0) / n / 1e3, 1), "top_k": k, "write_rate": rate, "queries": n, "qps": round(n / elapsed, 1),
       "p50_ms": round(float(lat[n // 2]) * 1e3, 2), "p99_ms": round(float(lat[int(n * 0.99)]) * 1e3, 2),
       "recall_vs_exact": round(hit, 4) if hit is not None else None,
       "server_cpu_us_per_query": round(dcpu / n * 1e6, 1), "tail_samples": tails,
       "writes": {"rewrites": counts[0], "new": counts[1], "errors": len(werr),
                  "p50_ms": round(float(np.median(wlat)) * 1e3, 2) if wlat else None}}
base = run / f"baseline-k{k}.npy"
if not rate:
    np.save(base, np.array([got.get(i, [-1] * k) + [-1] * (k - len(got.get(i, []))) for i in range(len(Q))], dtype=np.int64))
elif base.exists():
    b = np.load(base)
    out["overlap_vs_nowrite"] = round(float(np.mean([len(set(ids) & set(b[qi].tolist())) / k for qi, ids in got.items()])), 4)
print(json.dumps(out))
(run / f"{label}.json").write_text(json.dumps(out))
