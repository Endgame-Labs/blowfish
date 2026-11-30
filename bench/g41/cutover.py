# /// script
# dependencies = ["numpy==2.5.4", "httpx==0.28.1"]
# ///
"""Round G41 (from G40): three cutovers, and the build is timed to its last pass (a "built" event per "warm graph
constructed" log line; a graph that serves after its first pass keeps building).
Round G38: time a tier replacement under steady 16-client warm traffic.

Usage: uv run cutover.py RUN_DIR BINARY LABEL
RUN_DIR holds fixture/{store,data} and `drive` (the native_drive binary). The script clones the store (APFS
copy-on-write), starts the server with indexing on, drives 16 connections without pause, waits for the promoted
graph, then does two cutovers: delete a slice of rows (the repack trigger) and watch the replacement tier install
and its graph build, calibrate, and serve. Every 2 seconds it records the server's ann query counter, each tier's
graph status, and the installed tier keys (read from the store's manifest-latest). Results: RUN_DIR/LABEL-*.jsonl.
"""
import http.client, json, os, pathlib, re, signal, subprocess, sys, threading, time
import numpy as np

run, binary, label = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), sys.argv[3]
PORT = 18443
CAP = float(os.environ.get("G38_CAP_MIN", "45")) * 60
store = run / f"store-{label}"
data = run / "fixture/data"
t0 = time.time()
log = (run / f"{label}-timeline.jsonl").open("w")
lock = threading.Lock()


def emit(kind, **row):
    row = {"t": round(time.time() - t0, 1), "kind": kind, **row}
    with lock:
        log.write(json.dumps(row) + "\n")
        log.flush()
    if kind != "poll":
        print(json.dumps(row), flush=True)


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    try:
        c.request("GET", path)
        r = c.getresponse()
        return r.read()
    finally:
        c.close()


def post(path, body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    try:
        c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        assert r.status == 200, (r.status, raw[:200])
    finally:
        c.close()


def installs():
    """How many tiers the server's recluster job has installed (its log line), and how many builds started."""
    text = (run / f"server-{label}.log").read_bytes()
    return text.count(b"recluster: tier installed"), text.count(b"recluster: starting a build")


def built_count():
    return (run / f"server-{label}.log").read_bytes().count(b"warm graph constructed")


def ann_count():
    t = get("/metrics")
    return sum(float(v) for v in re.findall(rb'^blowfish_query_requests_total\{[^}]*kind="ann"[^}]*\} (\S+)', t, re.M))


seen_built = [0]


def poller(stop):
    last = None
    while not stop.is_set():
        try:
            s = json.loads(get("/_blowfish/v1/status"))["hot_graphs"].get("nq", {"graphs": []})
            nb = built_count()
            if nb != seen_built[0]:
                seen_built[0] = nb
                emit("built", count=nb)
            emit("poll", ann=ann_count(), installs=installs(), cpu=proc_cpu(server.pid),
                 graphs=[{"building": g["building"], "heat": round(g["heat_seconds"]),
                          "cal": g["calibration"] and {k: g["calibration"][k] for k in
                                ("ef", "usable", "samples", "build_wall_seconds", "resident_bytes")}}
                         for g in s["graphs"]])
        except Exception as e:  # noqa: BLE001
            emit("poll", error=repr(e))
        stop.wait(2)


def rss(pid):
    return int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout or 0) // 1024


truth = {"file": "truth.npy"}


def driver(stop, server_pid):
    """Paced steady traffic: 16 workers share RATE queries a second (IDs only, top_k 10); every WINDOW seconds one
    line with the achieved q/s, latency percentiles, and recall@10 against the live truth."""
    import asyncio
    import httpx
    rate = int(os.environ.get("G38_RATE", "800"))
    queries = np.load(data / "queries.npy")
    bodies = [json.dumps({"rank_by": ["vector", "ANN", q.tolist()], "top_k": 10, "include_attributes": False},
                         separators=(",", ":")).encode() for q in queries]
    truths = {}

    def truth_rows():
        f = truth["file"]
        if f not in truths:
            truths[f] = np.load(data / f)[:, :10]
        return truths[f]

    lat, hits = [], [0, 0]

    async def work(client, w):
        i, deadline = w, time.monotonic()
        while not stop.is_set():
            t = time.monotonic()
            r = await client.post("/v2/namespaces/nq/query", content=bodies[i % len(bodies)],
                                  headers={"content-type": "application/json"})
            lat.append(time.monotonic() - t)
            ids = [int(x["id"]) for x in r.json()["rows"]]
            want = set(int(x) for x in truth_rows()[i % len(bodies)] if x >= 0)
            hits[0] += len(want & set(ids))
            hits[1] += len(want)
            i += 16
            deadline += 16 / rate
            await asyncio.sleep(max(0, deadline - time.monotonic()))

    async def report():
        cpu0 = proc_cpu(server_pid)
        while not stop.is_set():
            await asyncio.sleep(10)
            l = np.array(lat) * 1e3
            n = len(l)
            lat.clear()
            c = proc_cpu(server_pid)
            emit("drive", qps=round(n / 10), p50=round(float(np.percentile(l, 50)), 2),
                 p90=round(float(np.percentile(l, 90)), 2), p99=round(float(np.percentile(l, 99)), 2),
                 recall=round(hits[0] / max(hits[1], 1), 4), truth=truth["file"],
                 cpu_us_per_query=round((c - cpu0) / max(n, 1) * 1e6), rss_mib=rss(server_pid))
            cpu0, hits[0], hits[1] = c, 0, 0

    async def main():
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=300,
                                     limits=httpx.Limits(max_connections=20)) as client:
            await asyncio.gather(report(), *(work(client, w) for w in range(16)))

    asyncio.run(main())


def proc_cpu(pid):
    out = subprocess.run(["ps", "-o", "cputime=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    parts = out.replace("-", ":").split(":")
    secs = 0.0
    for p in parts:
        secs = secs * 60 + float(p)
    return secs


def delete_slice(mod, rem):
    ids = [i for i in range(2_681_468) if i % mod == rem and i not in dead]
    dead.update(ids)
    # Bigger chunks keep the repack trigger (20 percent of the tier masked) from firing in the middle of
    # the deletes and installing a tier that is still 15 to 20 percent masked, which no graph serves.
    chunk = int(os.environ.get("G40_CHUNK", "20000"))
    for lo in range(0, len(ids), chunk):
        post("/v2/namespaces/nq", {"deletes": ids[lo:lo + chunk]})
    return len(ids)


def live_truth(path):
    t = np.load(data / "truth.npy")
    mask = np.zeros(2_681_468, bool)
    mask[list(dead)] = True
    out = np.full((len(t), 10), -1, np.int32)
    for i, row in enumerate(t):
        live = row[~mask[row]][:10]
        out[i, :len(live)] = live
    np.save(path, out)


dead = set()
if not store.exists():
    subprocess.run(["cp", "-cR", str(run / "store-settled"), str(store)], check=True)
(run / "tmp").mkdir(exist_ok=True)
(run / f"server-{label}.toml").write_text("\n".join([
    f'listen = "127.0.0.1:{PORT}"', "require_auth = false", "[engine]", "indexing = true", "ann_nprobe = 64",
    "[storage]", f'url = "{store.as_uri()}"', "[storage.cache]", f"memory_bytes = {4 * 2**30}", "disk_bytes = 0",
    "block_size = 4000", "max_coalesce_blocks = 512", "fetch_concurrency = 512"]) + "\n")
env = dict(os.environ, RAYON_NUM_THREADS="8", TOKIO_WORKER_THREADS="8", BF_ANN_NPROBE="64",
           BF_DECODED_CACHE_BYTES=str(4 * 2**30), TMPDIR=str(run / "tmp"))
sf = (run / f"server-{label}.log").open("wb")
server = subprocess.Popen([str(binary), "serve", "--config", str(run / f"server-{label}.toml")],
                          stdout=sf, stderr=sf, env=env, start_new_session=True)
(run / f"{label}.pid").write_text(str(server.pid))
stop = threading.Event()
try:
    for _ in range(300):
        try:
            get("/_blowfish/v1/status")
            break
        except OSError:
            time.sleep(1)
    emit("started", pid=server.pid)
    live_truth_done = False
    threading.Thread(target=poller, args=(stop,), daemon=True).start()
    threading.Thread(target=driver, args=(stop, server.pid), daemon=True).start()

    def usable():
        g = json.loads(get("/_blowfish/v1/status"))["hot_graphs"].get("nq", {"graphs": []})["graphs"]
        return bool(g) and all(x["calibration"] and x["calibration"]["usable"] for x in g)

    def wait_usable(what, start):
        while time.time() - start < CAP:
            if usable():
                emit("serving", what=what, after_s=round(time.time() - start))
                return True
            time.sleep(2)
        emit("timeout", what=what)
        return False

    begin = time.time()
    if not wait_usable("initial promotion", begin):
        raise SystemExit("never promoted")
    while built_count() < 1 and time.time() - begin < CAP:
        time.sleep(2)
    emit("final", n=0, after_s=round(time.time() - begin))
    time.sleep(60)
    for n, (mod, rem) in enumerate([(4, 0), (4, 1), (4, 2)][:int(os.environ.get('G41_CUTOVERS', '3'))], 1):
        before = installs()[0]
        emit("cutover_start", n=n)
        count = delete_slice(mod, rem)
        live_truth(data / f"truth_live{n}.npy")
        truth["file"] = f"truth_live{n}.npy"
        emit("deleted", n=n, rows=count)
        started = time.time()
        while installs()[0] == before and time.time() - started < 1800:
            time.sleep(1)
        installed = time.time()
        emit("installed", n=n, after_delete_s=round(installed - started))
        time.sleep(3)
        if not wait_usable(f"cutover {n}", installed):
            break
        # The graph that serves may be the first of two (the last pass still builds): wait for the last.
        want = n + 1
        while built_count() < want and time.time() - installed < CAP:
            time.sleep(2)
        emit("final", n=n, after_s=round(time.time() - installed))
        time.sleep(120)
finally:
    stop.set()
    time.sleep(1)
    try:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=60)
    except Exception:  # noqa: BLE001
        pass
