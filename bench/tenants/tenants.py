"""NB3: many isolated tenants on one node. One harness, one adapter per engine.

Usage (from this directory):
  uv run python -I tenants.py ENGINE --data DATA --out results.jsonl [--tenants 10000] [--duration 1200] \
      [--phases load,traffic,recall,newtenant,delete] [--pid PID | --container NAME] [--url URL] [--tag TAG]

ENGINE is `http` (blowfish or turbopuffer: the turbopuffer wire protocol; `--url` picks which) or one of the
adapters in `engines.py`. Every phase appends one JSON line to --out.

Phases:
  load       create and fill every tenant (random order, --workers in parallel); samples RSS and open files at
             100, 1,000, 2,500, 5,000, 7,500, and 10,000 tenants; records the first error and its tenant count
  snap       RSS and open files of --pid or --container, with everything loaded and idle
  traffic    --duration seconds of mixed traffic (80 percent to the 100 largest tenants, 20 percent spread over the
             others, 85 percent vector top-10, 15 percent BM25 where the engine has it); closed loop, --clients
             processes; per-class latency, tail tenants split into first touch and repeat
  recall     recall@10 for --recall-n sampled queries (half hot, half tail) against the exact top 10 in the tenant
  newtenant  create and fill tenant 10,001 (40 rows) and 10,002 (2,500 rows), then time the first query
  delete     delete one medium tenant and one large tenant, time it, and check a query then fails

Data is made by prepare.py. Vectors are f16 cosine, 1,024 dimensions, with a `text` attribute for BM25.
Document ids are the global row number, so shared-table engines get unique ids.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DIM = 1024
HOT = 100


class Data:
    def __init__(self, d: Path):
        self.vec = np.load(d / "vectors.npy", mmap_mode="r")
        self.texts = (d / "texts.txt").read_text().split("\n")[:-1]
        t = json.loads((d / "tenants.json").read_text())
        self.sizes, self.offsets = t["sizes"], t["offsets"]
        self.q = np.load(d / "queries.npy")
        self.qtexts = (d / "queries.txt").read_text().split("\n")[:-1]

    def rows(self, t):
        return self.offsets[t], self.offsets[t + 1]


PREFIX = ""


def tname(t: int) -> str:
    return f"{PREFIX}t{t:05d}"


def extra_rows(data: Data, t: int, n: int):
    """Rows for a new tenant: n rows copied from the tenant `t` (ids start at 2,000,000)."""
    a, b = data.rows(t)
    n = min(n, b - a)
    return 2_000_000 + t * 10_000, data.vec[a : a + n], data.texts[a : a + n]


# ---------------- resources ----------------


def pid_of(a) -> list[int]:
    if a.container:
        out = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Pid}}", a.container], text=True)
        return [int(out)]
    return [os.getpid() if x == "self" else int(x) for x in a.pid.split(",")] if a.pid else []


def descendants(pid: int) -> list[int]:
    out = subprocess.run(["ps", "-eo", "pid,ppid"], capture_output=True, text=True).stdout.split("\n")[1:]
    kids = {}
    for line in out:
        p = line.split()
        if len(p) == 2:
            kids.setdefault(int(p[1]), []).append(int(p[0]))
    res, stack = [], [pid]
    while stack:
        x = stack.pop()
        res.append(x)
        stack += kids.get(x, [])
    return res


def snapshot(a) -> dict:
    """RSS (kB), open fds, and threads of --pid or --container and all their descendants."""
    rss = fds = thr = 0
    for root in pid_of(a):
        for p in descendants(root):
            try:
                st = Path(f"/proc/{p}/status").read_text()
                rss += int(next(l for l in st.split("\n") if l.startswith("VmRSS")).split()[1])
                thr += int(next(l for l in st.split("\n") if l.startswith("Threads")).split()[1])
                try:
                    fds += len(os.listdir(f"/proc/{p}/fd"))
                except PermissionError:  # a root-owned container process
                    fds += int(subprocess.run(f"sudo ls /proc/{p}/fd | wc -l", shell=True, capture_output=True,
                                              text=True).stdout or 0)
            except (OSError, StopIteration):
                pass
    return {"rss_mb": round(rss / 1024), "open_fds": fds, "threads": thr}


def emit(a, rec: dict):
    rec = {"engine": a.engine, "tag": a.tag, "tenants": a.tenants, **rec}
    line = json.dumps(rec)
    print(line, flush=True)
    with open(a.out, "a") as f:
        f.write(line + "\n")


# ---------------- engines ----------------


def make_engine(a):
    if a.engine == "http":
        from engines import HttpEngine

        return HttpEngine(a.url, a.key, a.opts.get("metrics", ""), int(a.opts.get("settle_cap", 2400)))
    import engines

    return getattr(engines, a.engine_class[a.engine])(a)


def pct(xs, p):
    return round(float(np.percentile(xs, p)), 2) if len(xs) else None


def summarize(lat):
    return {"n": len(lat), "p50_ms": pct(lat, 50), "p90_ms": pct(lat, 90), "p99_ms": pct(lat, 99)}


# ---------------- phases ----------------


def phase_load(a, data, eng):
    N = a.tenants
    order = list(range(N))
    random.Random(7).shuffle(order)
    marks = {c for c in (100, 1000, 2500, 5000, 7500, 10000) if c <= N} | {N}
    done = [0]
    lock = threading.Lock()
    err = {}
    t0 = time.monotonic()
    samples = []

    def one(t):
        if err:
            return
        a0, a1 = data.rows(t)
        try:
            eng.create_fill(tname(t), a0, np.asarray(data.vec[a0:a1]), data.texts[a0:a1])
        except Exception as e:  # noqa: BLE001
            with lock:
                if not err:
                    err.update(at_tenants=done[0], tenant=t, error=str(e)[:400])
            return
        with lock:
            done[0] += 1
            c = done[0]
            if c in marks:
                s = snapshot(a) if (a.pid or a.container) else {}
                samples.append({"loaded": c, "elapsed_s": round(time.monotonic() - t0, 1), **s})
                print("load", samples[-1], flush=True)

    eng.setup()
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, order))
    settle = eng.settle()
    rows = sum(data.sizes[t] for t in range(N))
    emit(a, {"phase": "load", "loaded": done[0], "rows": rows, "seconds": round(time.monotonic() - t0, 1),
             "samples": samples, "failure": err or None, "settle": settle})


def phase_snap(a, data, eng):
    emit(a, {"phase": "snap", **snapshot(a)})


def pick(rng, N, p, P, hot_frac=0.8):
    """(tenant, is_hot): hot tenants are shared, tail tenants are partitioned by process so first touch is known."""
    if rng.random() < hot_frac:
        return rng.randrange(HOT), True
    while True:
        t = rng.randrange(HOT, N)
        if t % P == p:
            return t, False


def client(a, p, P, deadline, q):
    data = Data(a.data_path)
    eng = make_engine(a)
    rng = random.Random(1000 + p)
    seen = set()
    rec = {}
    errors = {}
    gap = (P / a.rate) if a.rate else 0.0  # seconds between this client's queries
    nxt = time.monotonic()
    while time.monotonic() < deadline:
        if gap:
            nxt += gap
            time.sleep(max(0.0, nxt - time.monotonic()))
        t, hot = pick(rng, a.tenants, p, P)
        qi = rng.randrange(len(data.q))
        kind = "bm25" if (eng.bm25 and rng.random() < 0.15) else "vec"
        first = (not hot) and t not in seen
        seen.add(t)
        try:
            ms, srv = eng.query(tname(t), data.q[qi], data.qtexts[qi], kind, 10)
        except Exception as e:  # noqa: BLE001
            k = str(e)[:120]
            errors[k] = errors.get(k, 0) + 1
            continue
        cls = "hot" if hot else ("tail_first" if first else "tail_repeat")
        rec.setdefault((cls, kind), []).append((ms, srv))
    mine = ({"rss_mb": 0, "open_fds": 0, "threads": 0} if not getattr(eng, "inproc", False)
            else snapshot(argparse.Namespace(container="", pid=str(os.getpid()))))
    q.put(({f"{c}|{k}": v for (c, k), v in rec.items()}, errors, mine))


def phase_traffic(a, data, eng):
    P = a.clients
    q = mp.Queue()
    deadline = time.monotonic() + a.duration
    procs = [mp.Process(target=client, args=(a, i, P, deadline, q)) for i in range(P)]
    t0 = time.monotonic()
    for pr in procs:
        pr.start()
    merged, errors, inproc = {}, {}, {"rss_mb": 0, "open_fds": 0, "threads": 0}
    for _ in procs:
        r, e, mine = q.get()
        for k, v in mine.items():
            inproc[k] += v
        for k, v in r.items():
            merged.setdefault(k, []).extend(v)
        for k, v in e.items():
            errors[k] = errors.get(k, 0) + v
    for pr in procs:
        pr.join()
    wall = time.monotonic() - t0
    out = {}
    for k, v in sorted(merged.items()):
        out[k] = summarize([x[0] for x in v])
        srv = [x[1] for x in v if x[1] is not None]
        if srv:
            out[k]["server_p50_ms"], out[k]["server_p90_ms"] = pct(srv, 50), pct(srv, 90)
    hot = [x[0] for k, v in merged.items() if k.startswith("hot|") for x in v]
    tail = [x[0] for k, v in merged.items() if k.startswith("tail") for x in v]
    total = sum(len(v) for v in merged.values())
    emit(a, {"phase": "traffic", "offered_qps": a.rate or "closed-loop", "seconds": round(wall), "queries": total, "qps": round(total / wall, 1),
             "errors": errors, "hot_all": summarize(hot), "tail_all": summarize(tail), "by_class": out,
             **(snapshot(a) if (a.pid or a.container) else {}),
             **({"client_" + k: v for k, v in inproc.items()} if inproc["rss_mb"] else {})})


def exact_top(data, t, qv, k=10):
    a0, a1 = data.rows(t)
    m = np.asarray(data.vec[a0:a1], dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    s = m @ (qv / np.linalg.norm(qv))
    return set((a0 + np.argsort(-s)[:k]).tolist())


def phase_recall(a, data, eng):
    rng = random.Random(99)
    res = {"hot": [], "tail": []}
    n = a.recall_n // 2
    for cls, lo, hi in (("hot", 0, HOT), ("tail", HOT, a.tenants)):
        for _ in range(n):
            t, qi = rng.randrange(lo, hi), rng.randrange(len(data.q))
            truth = exact_top(data, t, data.q[qi])
            got, _ = eng.query_ids(tname(t), data.q[qi], 10)
            res[cls].append(len(truth & set(got)) / len(truth))
    emit(a, {"phase": "recall", "n_each": n, "hot_recall10": round(float(np.mean(res["hot"])), 4),
             "tail_recall10": round(float(np.mean(res["tail"])), 4), "k": 10})


def phase_newtenant(a, data, eng):
    out = {}
    for name, n in (("small_40_rows", 40), ("large_2500_rows", 2500)):
        t = a.tenants + (1 if n == 40 else 2) - 1
        base, v, tx = extra_rows(data, 5 if n == 40 else 6, n)
        nm = tname(t)
        t0 = time.monotonic()
        try:
            eng.create_fill(nm, base, np.asarray(v), tx)
            t1 = time.monotonic()
            ms, _ = eng.query(nm, data.q[0], data.qtexts[0], "vec", 10)
            out[name] = {"tenant": t + 1, "create_fill_s": round(t1 - t0, 2), "first_query_ms": round(ms, 1),
                         "fill_plus_first_query_s": round(time.monotonic() - t0, 2)}
        except Exception as e:  # noqa: BLE001
            out[name] = {"tenant": t + 1, "error": str(e)[:300]}
    emit(a, {"phase": "newtenant", **out})


def phase_delete(a, data, eng):
    out = {}
    for name, t in (("medium", 500), ("large", 10), ("new_small", a.tenants), ("new_large", a.tenants + 1)):
        nm = tname(t)
        t0 = time.monotonic()
        try:
            eng.delete(nm)
            dt = time.monotonic() - t0
            try:
                eng.query(nm, data.q[0], data.qtexts[0], "vec", 10)
                gone = False
            except Exception:  # noqa: BLE001
                gone = True
            out[name] = {"tenant": t, "delete_s": round(dt, 3), "query_after_fails": gone}
        except Exception as e:  # noqa: BLE001
            out[name] = {"tenant": t, "error": str(e)[:200]}
    emit(a, {"phase": "delete", **out})


def phase_cleanup(a, data, eng):
    """Delete every tenant (including 10,001 and 10,002), ignoring ones already gone."""
    t0 = time.monotonic()
    fails = [0]

    def one(t):
        try:
            eng.delete(tname(t))
        except Exception as e:  # noqa: BLE001
            if "404" not in str(e) and "not found" not in str(e).lower():
                fails[0] += 1

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, range(a.tenants + 2)))
    emit(a, {"phase": "cleanup", "seconds": round(time.monotonic() - t0, 1), "failures": fails[0]})


PHASES = {"cleanup": phase_cleanup, "load": phase_load, "snap": phase_snap, "traffic": phase_traffic, "recall": phase_recall,
          "newtenant": phase_newtenant, "delete": phase_delete}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tenants", type=int, default=10000)
    ap.add_argument("--duration", type=int, default=1200)
    ap.add_argument("--phases", default="load,snap,traffic,recall,newtenant,delete")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--rate", type=float, default=0, help="offered load in queries per second across all clients (0: closed loop)")
    ap.add_argument("--recall-n", type=int, default=200)
    ap.add_argument("--url", default="http://127.0.0.1:18100")
    ap.add_argument("--key", default="")
    ap.add_argument("--prefix", default="", help="namespace/index name prefix (turbopuffer: blowfish-oracle-nb3-)")
    ap.add_argument("--pid", default="")
    ap.add_argument("--container", default="")
    ap.add_argument("--opt", action="append", default=[], help="engine option KEY=VALUE")
    a = ap.parse_args()
    global PREFIX
    PREFIX = a.prefix
    a.data_path = Path(a.data)
    a.opts = dict(o.split("=", 1) for o in a.opt)
    a.engine_class = {"qdrant": "QdrantEngine", "qdrant_single": "QdrantSingleEngine", "lancedb": "LanceEngine",
                      "s3vectors": "S3VectorsEngine", "opensearch": "OpenSearchEngine",
                      "opensearch_single": "OpenSearchSingleEngine", "paradedb": "ParadeEngine",
                      "paradedb_single": "ParadeSingleEngine"}
    data = Data(a.data_path)
    eng = make_engine(a)
    if a.pid or a.container:
        def sampler():
            t0 = time.monotonic()
            while True:
                try:
                    rec = {"engine": a.engine, "tag": a.tag, "t_s": round(time.monotonic() - t0), **snapshot(a)}
                    with open(a.out + ".rss.jsonl", "a") as f:
                        f.write(json.dumps(rec) + "\n")
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(30)

        threading.Thread(target=sampler, daemon=True).start()
    for ph in a.phases.split(","):
        PHASES[ph](a, data, eng)


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
