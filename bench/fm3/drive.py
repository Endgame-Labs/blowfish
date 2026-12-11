"""Round FM3 (from RP1's driver, plus a timestamped latency list, so query latency can be cut by phase: append, recluster, settled). Round RP1 (from FM2's driver, plus the recluster window: peak memory while a recluster runs against the load's own peak). FM2 (from FM1's driver, plus 429 counts and a series that survives an OOM kill): peak RSS by owner under a write-and-query load, or a warm read load.

Usage (from the repo root; DATA is a bench/nq data dir with corpus.f16 and raw/corpus/0000.parquet):
  uv run python -I bench/fm1/drive.py write --bin BIN --store DIR --data DATA --rows N --out OUT.json
  uv run python -I bench/fm1/drive.py read  --bin BIN --store DIR --data DATA --out OUT.json

`write` starts a server (a systemd scope with MemoryMax, swap off), loads N NQ rows (id, f16 vector,
title, text, category = id % 8) with BATCH-row writes while query clients run hybrid (BM25 + ANN, RRF)
queries, then samples while the server indexes. `read` serves an existing store, fills the caches with
vector-plus-filter queries, then measures. Both sample VmRSS, smaps, jemalloc, and the caches' own gauges
every 250 ms and write the peak of each, the time series, and the top-10 ids of a fixed query set.
"""

import argparse, base64, http.client, json, os, re, subprocess, sys, threading, time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq

DIM = 1024
NS = "nq"
SCHEMA = {
    "vector": {"type": f"[{DIM}]f16", "ann": {"distance_metric": "cosine_distance"}},
    "title": {"type": "string"},
    "text": {"type": "string", "full_text_search": True},
    "category": {"type": "int", "filterable": True},
}
tl = threading.local()
RETRIES = {"429": 0, "5xx": 0, "conn": 0}


def post(base, path, body, retry=True):
    u = urlparse(base)
    delay = 0.25
    while True:
        c = getattr(tl, "c", None)
        if c is None:
            c = tl.c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
        try:
            c.request("POST", path, body, {"Content-Type": "application/json"})
            r = c.getresponse()
            d = r.read()
        except (OSError, http.client.HTTPException):
            c.close(); tl.c = None
            RETRIES["conn"] += 1
            time.sleep(delay); delay = min(10, delay * 1.5); continue
        if retry and (r.status == 429 or r.status >= 500):
            RETRIES["429" if r.status == 429 else "5xx"] += 1
            time.sleep(delay); delay = min(10, delay * 1.5); continue
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {d[:300]!r}")
        return json.loads(d)


def get(base, path):
    u = urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    d = r.read()
    c.close()
    return r.status, d.decode()


def status_kb(pid):
    out = {}
    try:
        for l in open(f"/proc/{pid}/status"):
            k, _, v = l.partition(":")
            if k in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
                out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


METRIC = re.compile(r'^(blowfish_(?:recluster_running|alloc_bytes|cache_bytes|decoded_cache_bytes|graph_memory_bytes|warm_exact_bytes|[a-z_]*unindexed[a-z_]*|http_requests_in_flight))(\{[^}]*\})?\s+([0-9.eE+-]+)$')


def cgroup_dir(pid):
    try:
        for l in open(f"/proc/{pid}/cgroup"):
            if l.startswith("0::"):
                return "/sys/fs/cgroup" + l.strip()[3:]
    except OSError:
        pass


def cg_read(pid, name):
    d = cgroup_dir(pid)
    try:
        return open(f"{d}/{name}").read()
    except (OSError, TypeError):
        return ""


def sample(base, pid):
    s = {"t": time.monotonic()}
    s.update(status_kb(pid))
    ev = cg_read(pid, "memory.events")
    for l in ev.splitlines():
        if l.startswith("oom_kill "):
            s["oom_kill"] = int(l.split()[1])
    cur = cg_read(pid, "memory.current").strip()
    if cur:
        s["cg_current"] = int(cur)
    try:
        st, body = get(base, "/metrics")
        for l in body.splitlines():
            m = METRIC.match(l)
            if m:
                lab = re.sub(r'[^a-z0-9=,_]', "", (m.group(2) or "").replace('"', ""))
                s[m.group(1).replace("blowfish_", "") + lab] = float(m.group(3))
    except Exception:
        pass
    return s


def smaps_by_file(pid):
    """Resident kB per mapped file (or [anon]/[heap]), from /proc/PID/smaps."""
    out, cur = {}, None
    try:
        for l in open(f"/proc/{pid}/smaps"):
            f = l.split()
            if f and "-" in f[0] and len(f[0]) > 8 and f[0][0] in "0123456789abcdef" and ":" not in f[0]:
                cur = f[5] if len(f) > 5 else "[anon]"
            elif l.startswith("Rss:") and cur is not None:
                out[cur] = out.get(cur, 0) + int(f[1])
    except OSError:
        pass
    return out


class Server:
    def __init__(self, a):
        self.base = f"http://127.0.0.1:{a.port}"
        env = dict(os.environ)
        for kv in a.env:
            k, _, v = kv.partition("="); env[k] = v
        pin = ["taskset", "-c", a.cpus] if a.cpus else []
        self.log = open(a.out + ".server.log", "w")
        self.p = subprocess.Popen(
            ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={a.mem}", "-p", "MemorySwapMax=0", *pin,
             a.bin, "serve", "--listen", f"127.0.0.1:{a.port}", "--storage-url", a.store if "://" in a.store else f"file://{os.path.realpath(a.store)}"],
            env=env, stdout=self.log, stderr=subprocess.STDOUT)
        self.pid = self.p.pid
        for _ in range(600):
            try:
                if get(self.base, "/metrics")[0] == 200: return
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("server did not start")

    def stop(self):
        self.p.terminate()
        try: self.p.wait(60)
        except subprocess.TimeoutExpired: self.p.kill()


class Sampler(threading.Thread):
    def __init__(self, base, pid, every=0.25):
        super().__init__(daemon=True)
        self.base, self.pid, self.every, self.rows, self.stop_ = base, pid, every, [], False
    def run(self):
        n, self.maps = 0, []
        while not self.stop_:
            self.rows.append(sample(self.base, self.pid))
            if n % 20 == 0:
                top = sorted(smaps_by_file(self.pid).items(), key=lambda kv: -kv[1])[:6]
                self.maps.append((round(time.monotonic() - self.rows[0]["t"]), top))
            n += 1
            time.sleep(self.every)
    def summary(self):
        peak = {}
        t0 = self.rows[0]["t"] if self.rows else 0
        for r in self.rows:
            for k, v in r.items():
                if k != "t" and v > peak.get(k, (0, 0))[0]:
                    peak[k] = (v, round(r["t"] - t0, 2))
        return {k: {"peak": v[0], "at_s": v[1]} for k, v in peak.items()}


class Data:
    def __init__(self, d, rows):
        self.d = Path(d)
        self.vecs = np.load(self.d / "corpus.f16", mmap_mode="r")
        self.q = np.load(self.d / "queries.npy")
        self.f = self.d / "raw/corpus/0000.parquet"
        self.rows = min(rows or 10**9, pq.ParquetFile(self.f).metadata.num_rows)
        t = pq.read_table(self.f, columns=["title"]).slice(0, 4096).column("title").to_pylist()
        self.qtext = [" ".join(x.split()[:6]) or "the" for x in t]

    def batches(self, batch, offset=0):
        row = 0
        for b in pq.ParquetFile(self.f).iter_batches(batch_size=batch, columns=["title", "text"]):
            n = min(len(b), self.rows - row)
            if n <= 0: return
            v = np.asarray(self.vecs[row:row + n], dtype="<f4")
            ids = list(range(row + offset, row + offset + n))
            yield row, {"id": ids, "vector": [base64.b64encode(x.tobytes()).decode() for x in v],
                        "title": b.column("title").to_pylist()[:n], "text": b.column("text").to_pylist()[:n],
                        "category": [i % 8 for i in ids]}
            row += n


def load(base, data, batch, inflight, stats, offset=0, schema=True):
    from concurrent.futures import ThreadPoolExecutor
    pool, pend, first = ThreadPoolExecutor(inflight), [], True
    path = f"/v2/namespaces/{NS}"
    for row, cols in data.batches(batch, offset):
        body = {"upsert_columns": cols}
        if first and not schema:
            first = False
            pend.append(pool.submit(post, base, path, json.dumps(body).encode()))
        elif first:
            body["schema"] = SCHEMA; body["distance_metric"] = "cosine_distance"
            post(base, path, json.dumps(body).encode()); first = False
        else:
            pend.append(pool.submit(post, base, path, json.dumps(body).encode()))
        while len(pend) >= inflight * 2:
            pend.pop(0).result()
        stats["rows"] = row + len(cols["id"])
    for p in pend: p.result()
    stats["done"] = time.monotonic()


def query_body(kind, data, i):
    v, t = data.q[i % len(data.q)].tolist(), data.qtext[i % len(data.qtext)]
    bm = ["text", "BM25", t]
    if kind == "hybrid":
        legs = [{"rank_by": bm, "limit": 50, "include_attributes": ["id"]},
                {"rank_by": ["vector", "ANN", v], "limit": 50, "include_attributes": ["id"]}]
        return f"/v2/namespaces/{NS}/query?stainless_overload=multiQuery", {"queries": legs, "rerank_by": ["RRF", {"rank_constant": 60}], "limit": 10}
    if kind == "bm25":
        return f"/v2/namespaces/{NS}/query", {"rank_by": bm, "limit": 10, "include_attributes": ["id"]}
    return f"/v2/namespaces/{NS}/query", {"rank_by": ["vector", "ANN", v], "limit": 10, "include_attributes": ["id"],
                                          "filters": ["category", "Eq", i % 8]}


def rows_of(d):
    r = d["results"][0]["rows"] if "results" in d else d["rows"]
    return [int(x["id"]) for x in r]


def query_loop(base, data, kind, stop, out, tid, nthreads, base_i=0):
    i = tid
    while not stop.is_set():
        path, body = query_body(kind, data, base_i + i)
        t = time.monotonic()
        try:
            d = post(base, path, json.dumps(body).encode(), retry=False)
        except Exception as e:
            out["errors"].append(str(e)[:100]); i += nthreads; continue
        out["lat"].append((time.monotonic() - t) * 1000); out.setdefault("ts", []).append((round(t, 2), round((time.monotonic() - t) * 1000, 1))); i += nthreads


def pcts(l):
    if not l: return {}
    a = np.array(l)
    return {"n": len(l), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99))}


def fixed_results(base, data, kind, n=200):
    return [rows_of(post(base, *(lambda p, b: (p, json.dumps(b).encode()))(*query_body(kind, data, i)))) for i in range(n)]


def phases(rows, load_end):
    """Peak VmRSS and VmHWM-ish figures in the load, in the recluster window, and after it."""
    def pk(rs, k="VmRSS"):
        return max((r.get(k, 0) for r in rs), default=0)
    load = [r for r in rows if r["t"] <= load_end]
    rec = [r for r in rows if r.get("recluster_running", 0) >= 1 and r["t"] > load_end]
    rec_all = [r for r in rows if r.get("recluster_running", 0) >= 1]
    out = {"load_peak_rss": pk(load), "recluster_peak_rss": pk(rec), "recluster_peak_anon": pk(rec, "RssAnon"),
           "recluster_peak_alloc": pk(rec, "alloc_byteskind=allocated"), "recluster_peak_cg": pk(rec, "cg_current"),
           "recluster_samples": len(rec), "any_recluster_peak_rss": pk(rec_all)}
    if rec:
        out["recluster_start_s"] = round(rec[0]["t"] - load_end, 1)
        out["recluster_seconds"] = round(rec[-1]["t"] - rec[0]["t"], 1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["write", "read", "append"])
    p.add_argument("--bin", required=True); p.add_argument("--store", required=True); p.add_argument("--data", required=True)
    p.add_argument("--out", required=True); p.add_argument("--rows", type=int, default=0)
    p.add_argument("--port", type=int, default=18200); p.add_argument("--mem", default="10G")
    p.add_argument("--cpus", default=""); p.add_argument("--clients", type=int, default=2)
    p.add_argument("--batch", type=int, default=5000); p.add_argument("--inflight", type=int, default=4)
    p.add_argument("--settle", type=int, default=180, help="seconds to keep sampling after the load")
    p.add_argument("--warm-secs", type=int, default=120); p.add_argument("--measure-secs", type=int, default=60)
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--id-offset", type=int, default=1000000)
    a = p.parse_args()
    data = Data(a.data, a.rows)
    srv = Server(a)
    smp = Sampler(srv.base, srv.pid); smp.start()
    res = {"mode": a.mode, "rows": data.rows, "mem": a.mem, "bin": os.path.basename(a.bin)}
    try:
        stop = threading.Event()
        kind = "hybrid" if a.mode == "write" else "filter"
        out = {"lat": [], "errors": []}
        if a.mode == "write":
            stats = {"rows": 0}
            ths = [threading.Thread(target=query_loop, args=(srv.base, data, kind, stop, out, k, a.clients), daemon=True) for k in range(a.clients)]
            t0 = time.monotonic()
            # queries start once the first rows exist
            lt = threading.Thread(target=load, args=(srv.base, data, a.batch, a.inflight, stats)); lt.start()
            time.sleep(8)
            for t in ths: t.start()
            lt.join()
            res["load_s"] = round(stats["done"] - t0, 1)
            res["load_rows_per_s"] = round(data.rows / res["load_s"])
            time.sleep(a.settle)
            stop.set()
            res["query"] = pcts(out["lat"]); res["query_errors"] = len(out["errors"])
            res["results_hybrid"] = fixed_results(srv.base, data, "hybrid")
        elif a.mode == "append":
            # warm a built namespace with hybrid queries, then add rows (new ids, same content) while they keep running
            ths = [threading.Thread(target=query_loop, args=(srv.base, data, "hybrid", stop, out, k, a.clients), daemon=True) for k in range(a.clients)]
            for t in ths: t.start()
            time.sleep(a.warm_secs)
            res["before_append"] = {k: v for k, v in smp.rows[-1].items() if k != "t"}
            smp.mark = len(smp.rows)
            out["lat"].clear()
            stats = {"rows": 0}
            t0 = time.monotonic()
            res["t_load_start"] = round(t0, 2)
            load(srv.base, data, a.batch, a.inflight, stats, offset=a.id_offset, schema=False)
            load_end = time.monotonic()
            res["t_load_end"] = round(load_end, 2)
            res["load_s"] = round(time.monotonic() - t0, 1)
            res["load_rows_per_s"] = round(data.rows / res["load_s"])
            res["queries_during_load"] = len(out["lat"])
            res["query_during_load"] = pcts(out["lat"])
            res["results_bm25_tail"] = fixed_results(srv.base, data, "bm25")
            time.sleep(a.settle)
            stop.set()
            res["query"] = pcts(out["lat"]); res["query_errors"] = len(out["errors"])
            res["results_bm25_after"] = fixed_results(srv.base, data, "bm25")
            res["results_hybrid_after"] = fixed_results(srv.base, data, "hybrid")
            res["phases"] = phases(smp.rows[smp.mark:], load_end)
            res["lat_ts"] = out.get("ts", [])
            res["recluster_t"] = [round(r["t"], 2) for r in smp.rows[smp.mark:] if r.get("recluster_running", 0) >= 1]
            res["append_peak"] = {k: max(r.get(k, 0) for r in smp.rows[smp.mark:]) for k in ("VmRSS", "RssAnon", "alloc_byteskind=allocated", "decoded_cache_bytespool=text_terms", "cg_current")}
        else:
            # fill the caches, then measure at steady state
            ths = [threading.Thread(target=query_loop, args=(srv.base, data, kind, stop, out, k, a.clients), daemon=True) for k in range(a.clients)]
            for t in ths: t.start()
            time.sleep(a.warm_secs)
            out["lat"].clear()
            time.sleep(a.measure_secs)
            stop.set()
            res["query"] = pcts(out["lat"]); res["query_errors"] = len(out["errors"])
            res["results_filter"] = fixed_results(srv.base, data, "filter")
        smp.stop_ = True; smp.join()
        res["peaks"] = smp.summary()
        res["final"] = {k: v for k, v in smp.rows[-1].items() if k != "t"}
        res["vmhwm_server"] = status_kb(srv.pid).get("VmHWM")
        pk_cg = cg_read(srv.pid, "memory.peak").strip()
        res["cgroup_peak"] = int(pk_cg) if pk_cg else None
        json.dump({"series": smp.rows, "maps": smp.maps}, open(a.out + ".series.json", "w"))
    except BaseException as e:
        res["error"] = repr(e)[:300]
        smp.stop_ = True; smp.join()
        res["peaks"] = smp.summary()
        res["oom_kill_seen"] = max((r.get("oom_kill", 0) for r in smp.rows), default=0)
        res["server_alive"] = srv.p.poll() is None
        json.dump({"series": smp.rows[::2], "maps": smp.maps}, open(a.out + ".series.json", "w"))
    finally:
        smp.stop_ = True
        res["vmhwm"] = res.get("vmhwm_server")
        res["retries"] = dict(RETRIES)
        srv.stop()
    json.dump(res, open(a.out, "w"), indent=1)
    if "error" in res:
        print("RUN FAILED:", res["error"], "oom_kill seen:", res["oom_kill_seen"], "server alive:", res["server_alive"])
        print("VmRSS peak MiB", round(res["peaks"].get("VmRSS", {}).get("peak", 0) / 2**20), "retries", res["retries"])
        return
    pk = res["peaks"]
    print("retries", res["retries"])
    print(json.dumps({k: res[k] for k in ("rows", "load_s", "load_rows_per_s", "query", "query_errors") if k in res}))
    if "append_peak" in res:
        print("before append (MiB):", {k: round(v / 2**20) for k, v in res["before_append"].items() if k in ("VmRSS", "RssAnon", "cg_current")})
        print("append-phase peaks (MiB):", {k: round(v / 2**20) for k, v in res["append_peak"].items()})
    print("cgroup memory.peak MiB", round((res.get("cgroup_peak") or 0) / 2**20))
    print("VmHWM MiB", round((res["vmhwm_server"] or 0) / 2**20), "peak VmRSS MiB", round(pk.get("VmRSS", {}).get("peak", 0) / 2**20))
    for k, v in sorted(pk.items(), key=lambda kv: -kv[1]["peak"])[:14]:
        print(f"  {k:60s} {v['peak'] / 2**20:10.1f} MiB at {v['at_s']}s")


if __name__ == "__main__":
    main()
