"""Measure one engine on the hybrid benchmark.

uv run --group others python -I measure.py DATA --engine blowfish --url http://127.0.0.1:18200 --ns nq --tag NAME \
    [--rss-cgroup /sys/fs/cgroup/...|--rss-pid PID|--rss-docker NAME] [--shapes bm25,vector,hybrid,boost]

For each shape, with `id` only: quality (all 3,452 queries, limit 100, four threads; hybrid takes 50 candidates per
leg, then a second pass with 100 per leg for recall@100), one warm-up pass over the first 1,000 queries, then those
1,000 at one client (p50 and p90), then 2,000 queries at 16 client processes (q/s). Then the same latency and
throughput with `title` and `text` returned at limit 10. Peak RSS of the engine is sampled throughout.
Each shape appends one JSON line to --out.

For a sustained blowfish load, pass `--shapes hybrid --heat-seconds 300`. This cycles the
queries for five minutes and appends their throughput without running the other passes.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import queue
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import Data, score
from engines import SHAPES, make


class Rss:
    """Samples the summed resident set (VmRSS) of an engine's processes; `reset` starts a new peak."""

    def __init__(self, pids_fn, cgroup=None):
        self.pids_fn, self.cgroup, self.peak, self.stop = pids_fn, cgroup, 0, False
        if pids_fn:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stop:
            self.sample()
            time.sleep(0.2)

    def sample(self):
        total = 0
        if self.cgroup:
            # Resident memory without double counting shared pages (a Postgres backend's VmRSS counts shared_buffers
            # again): anonymous, shared-memory, and file-mapped pages of the whole cgroup.
            st = dict(line.split() for line in open(f"{self.cgroup}/memory.stat"))
            total = sum(int(st[k]) for k in ("anon", "shmem", "file_mapped"))
            self.peak = max(self.peak, total)
            return total
        for pid in self.pids_fn():
            try:
                for line in open(f"/proc/{pid}/status"):
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) * 1024
            except OSError:
                pass
        self.peak = max(self.peak, total)
        return total

    def reset(self):
        self.peak = 0

    def gib(self):
        return round(self.peak / 2**30, 2) if self.pids_fn else None


def cgroup_of(a):
    cg = a.rss_cgroup
    if a.rss_docker:
        cid = subprocess.check_output(["docker", "inspect", "-f", "{{.Id}}", a.rss_docker], text=True).strip()
        cg = f"/sys/fs/cgroup/system.slice/docker-{cid}.scope"
    return cg


def pids_for(a):
    if a.rss_pid:  # -1: this process (an in-process engine such as LanceDB)
        return lambda: [os.getpid() if a.rss_pid < 0 else a.rss_pid]
    cg = cgroup_of(a)
    if cg:
        return lambda: [int(x) for x in open(f"{cg}/cgroup.procs").read().split()]
    return None


def pin(cpus):
    if cpus:
        os.sched_setaffinity(0, cpus)


def quality(eng, data, shape, leg, n=0):
    import threading as th
    local = th.local()

    def run(i):
        c = getattr(local, "c", None) or eng.client()
        local.c = c
        return c.run(eng.prepare(shape, i, 100, False, leg=leg) if shape == "hybrid" else eng.prepare(shape, i, 100, False))

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(run, range(n or len(data.q))))


def latency(eng, prepared):
    c = eng.client()
    for p in prepared:
        c.run(p)
    t, srv = [], []
    for p in prepared:
        s = time.perf_counter()
        c.run(p)
        t.append((time.perf_counter() - s) * 1000)
        if c.server_ms is not None:
            srv.append(c.server_ms)
    pc = lambda x, q: round(float(np.percentile(x, q)), 1)
    out = {"p50": pc(t, 50), "p90": pc(t, 90), "p99": pc(t, 99), "mean": round(float(np.mean(t)), 1)}
    if srv:
        out["server_p50"], out["server_p90"] = pc(srv, 50), pc(srv, 90)
    return out


def _worker(eng, prepared, cpus, start, out, seconds):
    try:
        pin(cpus)
        c = eng.client()
        c.run(prepared[0])
        while time.time() < start:
            time.sleep(0.0005)
        if seconds:
            end = start + seconds
            count = 0
            for p in itertools.cycle(prepared):
                if time.time() >= end:
                    break
                c.run(p)
                count += 1
        else:
            for p in prepared:
                c.run(p)
            count = len(prepared)
        out.put((True, (time.time(), count)))
    except Exception as e:
        out.put((False, repr(e)))


def throughput(eng, prepared, clients, cpus, seconds=0):
    if eng.threads:
        parts = [prepared[k::clients] for k in range(clients)]
        bar = threading.Barrier(clients + 1)
        cl = [eng.client() for _ in range(clients)]

        def run(c, part):
            bar.wait()
            for p in part:
                c.run(p)

        ths = [threading.Thread(target=run, args=(c, p)) for c, p in zip(cl, parts)]
        for t in ths:
            t.start()
        bar.wait()
        s = time.perf_counter()
        for t in ths:
            t.join()
        return round(len(prepared) / (time.perf_counter() - s), 1)
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    start = time.time() + 1.0 + 0.05 * clients
    ps = [ctx.Process(target=_worker, args=(eng, prepared[k::clients], cpus, start, out, seconds)) for k in range(clients)]
    for p in ps:
        p.start()
    ends = []
    try:
        while len(ends) < len(ps):
            try:
                ok, v = out.get(timeout=1)
            except queue.Empty:
                bad = [p.exitcode for p in ps if p.exitcode not in (None, 0)]
                if bad:
                    raise RuntimeError(f"workers died: {bad}")
                continue
            if not ok:
                raise RuntimeError(v)
            ends.append(v)
    finally:
        for p in ps:
            if p.is_alive():
                p.terminate()
            p.join()
    return round(sum(count for _, count in ends) / (max(end for end, _ in ends) - start), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--engine", required=True)
    p.add_argument("--url", default="")
    p.add_argument("--ns", default="nq")
    p.add_argument("--tag", required=True)
    p.add_argument("--shapes", default=",".join(SHAPES))
    p.add_argument("--cpus", default="6,7")
    p.add_argument("--clients", type=int, default=16)
    p.add_argument("--rss-pid", type=int)
    p.add_argument("--rss-cgroup")
    p.add_argument("--rss-docker")
    p.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY"))
    p.add_argument("--opt", action="append", default=[], help="engine option KEY=VALUE")
    p.add_argument("--nq", type=int, default=0, help="use only the first N queries (smoke test)")
    p.add_argument("--rows-label", default="all 2,681,468")
    p.add_argument("--lat-n", type=int, default=1000)
    p.add_argument("--qps-n", type=int, default=2000)
    p.add_argument("--quality-n", type=int, default=0, help="quality pass over the first N queries only (hosted cost)")
    p.add_argument("--no-leg100", action="store_true", help="skip the 100-candidate hybrid pass")
    p.add_argument("--no-qps-warm", action="store_true", help="no discarded throughput warm-up pass")
    p.add_argument("--no-hydrate", action="store_true")
    p.add_argument("--heat-seconds", type=int, default=0, help="cycle one blowfish query shape for this long and report q/s")
    p.add_argument("--out", type=Path, default=Path("results.jsonl"))
    a = p.parse_args()
    cpus = {int(x) for x in a.cpus.split(",") if x}
    pin(cpus)
    data = Data(a.data)
    if a.nq:
        data.q, data.qtext = data.q[: a.nq], data.qtext[: a.nq]
    opts = dict(x.split("=", 1) for x in a.opt)
    eng = make(a.engine, data, url=a.url, ns=a.ns, api_key=a.api_key, **opts)
    if a.heat_seconds:
        if a.engine != "blowfish" or "," in a.shapes or a.heat_seconds < 0:
            p.error("--heat-seconds needs a positive duration and one blowfish query shape")
        if not 0 < a.clients <= len(data.q):
            p.error("--heat-seconds needs at least one query per client")
        prepared = [eng.prepare(a.shapes, i, 10, False) for i in range(len(data.q))]
        qps = throughput(eng, prepared, a.clients, cpus, seconds=a.heat_seconds)
        result = {
            "engine": a.tag,
            "namespace": a.ns,
            "shape": a.shapes,
            "seconds": a.heat_seconds,
            "clients": a.clients,
            "qps": qps,
        }
        with open(a.out, "a") as f:
            f.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
        return
    rss = Rss(pids_for(a), cgroup_of(a))
    for shape in a.shapes.split(","):
        res = {"engine": a.tag, "shape": shape, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": a.rows_label}
        legs = (50, 100) if shape == "hybrid" and not a.no_leg100 else (50,) if shape == "hybrid" else (None,)
        for leg in legs:
            rss.reset()
            got = quality(eng, data, shape, leg, a.quality_n)
            sc = score(got, data.qrels, data.truth if shape == "vector" else None)
            if leg == 100:
                res["quality"]["recall100_qrels_leg100"] = sc["recall100_qrels"]
            else:
                res["quality"] = sc
        res["rss_gib_quality"] = rss.gib()
        print(shape, res["quality"], flush=True)
        for hydrate in ([False, True] if not a.no_hydrate else [False]):
            key = "hydrated" if hydrate else "id"
            prepared = [eng.prepare(shape, i, 10, hydrate) for i in range(min(a.qps_n, len(data.q)))]
            rss.reset()
            res[f"latency_{key}"] = latency(eng, prepared[: a.lat_n])
            if not a.no_qps_warm:
                throughput(eng, prepared, a.clients, cpus)  # warm-up pass, discarded
            res[f"qps{a.clients}_{key}"] = throughput(eng, prepared, a.clients, cpus)
            res[f"rss_gib_{key}"] = rss.gib()
            print(shape, key, res[f"latency_{key}"], res[f"qps{a.clients}_{key}"], flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")
    rss.stop = True


if __name__ == "__main__":
    main()
