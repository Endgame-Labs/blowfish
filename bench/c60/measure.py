"""Round C57 (from C56, adds CPU ticks per query and --perf): split the cold-query penalty into connection setup and the rest.

Arms (one cold query per run, a distinct query each run):
  fresh      a new server process and an empty disk cache for every query (settle seconds after readiness)
  cachecold  one server; POST /_bench/drop_caches before each query (process and connections stay warm)
  warm       one server; each query is run once, then measured again with its caches warm
  idle       one server; drop caches, then sit idle for --idle seconds, then query

With --strace the server runs under `strace -f -e trace=connect --seccomp-bpf`, and each run records how
many connect() calls to port 443 (S3) the query itself made, and how many ESTABLISHED S3 sockets existed
just before it. Standard library only. Storage URL and region come from arguments, never from files.

Usage: measure.py --binary B --url s3://BUCKET/PREFIX --region R --namespace NS --workload W.json \
         --arm fresh --runs 20 --out out.json [--settle 1.5] [--idle 90] [--strace] [--env K=V ...]
"""
import argparse, http.client as hc, json, os, re, shutil, signal, statistics, subprocess, sys, time
from pathlib import Path

PORT = int(os.environ.get("C50_PORT", "8392"))


def http(method, path, body=None, timeout=600):
    c = hc.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        c.request(method, path, body=json.dumps(body) if body is not None else None,
                  headers={"content-type": "application/json"})
        r = c.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"{method} {path} -> {r.status} {data[:200]!r}")
        return data
    finally:
        c.close()




def estab_s3():
    out = subprocess.run(["ss", "-Htn", "state", "established", "( dport = :443 )"],
                         capture_output=True, text=True).stdout
    return len([l for l in out.splitlines() if l.strip()])


class Server:
    def __init__(self, a, work, tag):
        self.a, self.work, self.tag = a, work, tag
        if not (a.arm == "restart" and work.exists()):  # a restart keeps its disk cache and ANN stage
            shutil.rmtree(work, ignore_errors=True)
        (work / "cache").mkdir(parents=True, exist_ok=True)
        cfg = {"url": a.url, "region": a.region, "read_only": True,
               "cache": {"memory_bytes": int(a.memory_gib * 2**30), "disk_bytes": 48 * 2**30,
                         "disk_dir": None if a.no_disk else str(work / "cache"), "block_size": a.block_size,
                         "max_coalesce_blocks": a.coalesce, "coalesce_gap_blocks": 0, "fetch_concurrency": 512}}
        (work / "storage.json").write_text(json.dumps(cfg))
        env = dict(os.environ, MALLOC_ARENA_MAX="2", BF_ANN_NPROBE=str(a.probes))
        for kv in a.env:
            k, v = kv.split("=", 1)
            env[k] = v
        cmd = [a.binary, str(work / "storage.json"), f"127.0.0.1:{PORT}"]
        self.strace = work / f"strace-{tag}.txt"
        if a.strace:
            cmd = ["strace", "-f", "-qq", "-e", "trace=connect", "--seccomp-bpf", "-ttt", "-o", str(self.strace)] + cmd
        self.log = open(work / "server.log", "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError("server exited before readiness")
            try:
                http("GET", "/", timeout=1); break
            except Exception:
                time.sleep(0.2)
        else:
            raise TimeoutError("readiness")
        self.ready_at = time.time()

    def connects(self, t0, t1):
        """connect() calls to port 443 with start time in [t0, t1]."""
        if not self.a.strace or not self.strace.exists():
            return None
        n = 0
        for line in self.strace.read_text().splitlines():
            m = re.match(r"(?:\[pid\s+\d+\]\s+|\d+\s+)?(\d+\.\d+)\s+connect\(.*sin_port=htons\((\d+)\)", line)
            if m and m[2] == "443" and t0 <= float(m[1]) <= t1:
                n += 1
        return n

    def stop(self):
        # strace (if any) is the group leader; signal the whole group we started, so the server dies too.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(timeout=15); break
            except subprocess.TimeoutExpired:
                continue
        self.log.close()
        if self.a.keep_logs:
            shutil.copy(self.work / "server.log", self.a.keep_logs / f"server-{self.tag}.log")


def proc_stats(pid):
    """CPU ticks, page faults, and context switches of a process (all threads) from /proc."""
    f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    out = {"utime": int(f[11]), "stime": int(f[12]), "minflt": int(f[7]), "majflt": int(f[9])}
    vol = invol = 0
    for t in Path(f"/proc/{pid}/task").iterdir():
        try:
            lines = (t / "status").read_text().splitlines()
        except FileNotFoundError:  # the thread exited between listing and reading
            continue
        for line in lines:
            if line.startswith("voluntary_ctxt_switches"):
                vol += int(line.split()[1])
            elif line.startswith("nonvoluntary_ctxt_switches"):
                invol += int(line.split()[1])
    threads = int(next(l for l in Path(f"/proc/{pid}/status").read_text().splitlines() if l.startswith("Threads:")).split()[1])
    out.update(vol=vol, invol=invol, threads=threads)
    return out


def scrape_requests():
    """Per-op (count, summed seconds) of object-store requests from the server's /metrics."""
    out = {}
    for line in http("GET", "/metrics").decode().splitlines():
        m = re.match(r'blowfish_object_store_request_seconds_(sum|count)\{.*op="(\w+)".*\}\s+([0-9.e+-]+)', line)
        if m:
            out.setdefault(m[2], {})[m[1]] = float(m[3])
    return out


def scrape_counters():
    """Store-wide counters of the server: exact-read join counts, object-store requests and bytes."""
    out = {}
    for line in http("GET", "/metrics").decode().splitlines():
        m = re.match(r'(blowfish_exact_reads_total)\{kind="(\w+)"\}\s+([0-9.e+-]+)', line)
        if m:
            out["exact_" + m[2]] = float(m[3])
        m = re.match(r'blowfish_object_store_requests_total\{.*op="(\w+)".*status="ok".*\}\s+([0-9.e+-]+)', line) or \
            re.match(r'blowfish_object_store_requests_total\{.*status="ok".*op="(\w+)".*\}\s+([0-9.e+-]+)', line)
        if m:
            out["req_" + m[1]] = float(m[2])
        m = re.match(r'blowfish_object_store_hedges_total\{.*\}\s+([0-9.e+-]+)', line)
        if m:
            out["hedges"] = float(m[1])
        m = re.match(r'blowfish_ann_speculative_rows_total\{outcome="(\w+)"\}\s+([0-9.e+-]+)', line)
        if m:
            out["spec_" + m[1]] = float(m[2])
        m = re.match(r'blowfish_object_store_bytes_total\{.*op="(\w+)".*\}\s+([0-9.e+-]+)', line)
        if m:
            out["bytes_" + m[1]] = float(m[2])
    return out


def conc_round(a, srv, items):
    """Drop caches, then send len(items) distinct queries at once. Returns per-query ms and counter deltas."""
    import threading
    http("POST", "/_bench/drop_caches")
    before = scrape_counters()
    cpu0 = proc_stats(srv.proc.pid)
    ms = [None] * len(items)
    def run(i):
        t = time.monotonic()
        http("POST", f"/v2/namespaces/{a.namespace}/query", items[i]["request"])
        ms[i] = (time.monotonic() - t) * 1000
    ts = [threading.Thread(target=run, args=(i,)) for i in range(len(items))]
    for t in ts: t.start()
    for t in ts: t.join()
    after = scrape_counters()
    cpu = {k: proc_stats(srv.proc.pid)[k] - cpu0[k] for k in ("utime", "stime")}  # clock ticks, whole process
    return {"ms": ms, "cpu_ticks": cpu, "delta": {k: after[k] - before.get(k, 0) for k in after}}


def one(a, srv, item):
    estab = estab_s3()
    mbefore = scrape_requests() if a.metrics else None
    before = proc_stats(srv.proc.pid) if a.proc else None
    t0 = time.time()
    t = time.monotonic()
    body = http("POST", f"/v2/namespaces/{a.namespace}/query", item["request"])
    ms = (time.monotonic() - t) * 1000
    t1 = time.time()
    rows = json.loads(body).get("rows", [])
    reqs = None
    if mbefore is not None:
        mafter = scrape_requests()
        reqs = {op: {"n": v["count"] - mbefore.get(op, {}).get("count", 0),
                     "mean_ms": 1000 * (v["sum"] - mbefore.get(op, {}).get("sum", 0))
                                / max(1, v["count"] - mbefore.get(op, {}).get("count", 0))}
                for op, v in mafter.items() if v["count"] > mbefore.get(op, {}).get("count", 0)}
    proc = None
    if before:
        after = proc_stats(srv.proc.pid)
        proc = {k: after[k] - before[k] for k in after}
    return {"proc": proc, "reqs": reqs, "query_id": item["query_id"], "ms": ms, "t0": t0, "t1": t1, "estab_before": estab,
            "ids": [r.get("id") for r in rows], "dists": [r.get("$dist") for r in rows]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True); p.add_argument("--url", required=True)
    p.add_argument("--region", required=True); p.add_argument("--namespace", required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--arm", choices=["fresh", "cachecold", "idle", "warm", "restart", "conc"], required=True)
    p.add_argument("--runs", type=int, default=20); p.add_argument("--settle", type=float, default=1.5)
    p.add_argument("--idle", type=float, default=90); p.add_argument("--probes", type=int, default=48)
    p.add_argument("--memory-gib", type=float, default=4); p.add_argument("--strace", action="store_true")
    p.add_argument("--env", action="append", default=[]); p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage-wait", type=float, default=30, help="restart arm: seconds the seed run waits for staging")
    p.add_argument("--metrics", action="store_true", help="record object-store request counts and mean latency per query")
    p.add_argument("--proc", action="store_true", help="record CPU ticks, page faults, and context switches per query")
    p.add_argument("--seed-queries", type=int, default=1, help="restart arm: queries the seed run sends (no cache drops) before it waits for staging")
    p.add_argument("--clients", type=int, default=16, help="conc arm: concurrent queries per round")
    p.add_argument("--perf", type=Path, help="conc arm: write a perf record of the server's measured rounds here")
    p.add_argument("--block-size", type=int, default=4000, help="cache block size (production default 262144)")
    p.add_argument("--coalesce", type=int, default=512, help="max_coalesce_blocks (production default 32)")
    p.add_argument("--no-disk", action="store_true", help="no disk tier (no spills, no ANN staging)")
    p.add_argument("--wait-stage", choices=["ready", "companions", "exact"], help="conc arm: after the first query, wait until the ANN stager reports this outcome before the measured rounds (Round C59)")
    p.add_argument("--keep-logs", type=Path, help="copy each server's log here (for BF_TRACE_STAGES runs)")
    a = p.parse_args()
    if a.keep_logs:
        a.keep_logs.mkdir(parents=True, exist_ok=True)
    if any(e.startswith("BF_C59_CODES_ONLY") for e in a.env) and not a.wait_stage:
        a.wait_stage = "ready"
    items = json.loads(a.workload.read_text())
    if a.arm == "conc":  # a short workload is cycled; every round starts with dropped caches
        items = (items * (a.runs // len(items) + 1))[: a.runs]
    items = items[: a.runs]
    rows, srv = [], None
    try:
        if a.arm == "fresh":
            for i, item in enumerate(items):
                srv = Server(a, a.work, f"{i}")
                time.sleep(a.settle)
                r = one(a, srv, item)
                r["connects"] = srv.connects(r["t0"], r["t1"])
                r["connects_startup"] = srv.connects(0, r["t0"])
                rows.append(r); srv.stop(); srv = None
                print(json.dumps({k: r[k] for k in ("ms", "connects", "estab_before", "proc", "reqs")}), flush=True)
        elif a.arm == "restart":
            # Seed a disk cache and ANN stage, then restart the process over it before every query.
            shutil.rmtree(a.work, ignore_errors=True)
            srv = Server(a, a.work, "seed")
            seed, items = items[: a.seed_queries], items[a.seed_queries:]
            for it in seed or [items[-1]]:
                one(a, srv, it)
            # Wait for the ANN stage to settle (the companions pack), up to --stage-wait seconds.
            t_end = time.time() + a.stage_wait
            while time.time() < t_end:
                if 'outcome="exact"' in http("GET", "/metrics").decode():
                    break
                time.sleep(1)
            time.sleep(3)
            srv.stop()
            for i, item in enumerate(items):
                srv = Server(a, a.work, f"{i}")
                time.sleep(a.settle)
                r = one(a, srv, item)
                r["connects"] = srv.connects(r["t0"], r["t1"])
                rows.append(r); srv.stop(); srv = None
                print(json.dumps({k: r[k] for k in ("ms", "connects", "estab_before", "proc", "reqs")}), flush=True)
        elif a.arm == "conc":
            srv = Server(a, a.work, "all")
            time.sleep(a.settle)
            http("POST", "/_bench/drop_caches")
            one(a, srv, items[-1])  # throwaway: opens the namespace and fills the pool
            if a.wait_stage:
                t_w = time.time()
                while time.time() - t_w < 600 and f'outcome="{a.wait_stage}"' not in http("GET", "/metrics").decode():
                    time.sleep(0.25)
                print(json.dumps({"waited_for": a.wait_stage, "s": time.time() - t_w}), flush=True)
                time.sleep(1)
            n = a.clients
            perf = None
            if a.perf:  # sample the server (all threads) during the measured rounds only
                perf = subprocess.Popen(["perf", "record", "-F", "1999", "-p", str(srv.proc.pid), "-o", str(a.perf)],
                                        stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
                time.sleep(1)
            cpu_start = proc_stats(srv.proc.pid); t_start = time.monotonic()
            for r in range(len(items) // n):
                row = conc_round(a, srv, items[r * n:(r + 1) * n])
                rows.append(row)
                print(json.dumps(row), flush=True)
            http("POST", "/_bench/drop_caches")  # drains the last round's disk spills
            cpu_end = proc_stats(srv.proc.pid); wall = time.monotonic() - t_start
            if perf:
                perf.send_signal(signal.SIGINT); perf.wait()
            tick = os.sysconf("SC_CLK_TCK")
            allms = sorted(m for row in rows for m in row["ms"])
            keys = {k for row in rows for k in row["delta"]}
            tot = {k: sum(row["delta"].get(k, 0) for row in rows) for k in keys}
            q = len(allms)
            pct = lambda x: allms[min(q - 1, int(round(x / 100 * (q - 1))))]
            summary = {"arm": a.arm, "clients": n, "n": q, "p50": pct(50), "p90": pct(90), "env": a.env,
                       "cpu_total_ms_per_query": 1000 * sum(cpu_end[k] - cpu_start[k] for k in ("utime", "stime")) / tick / (len(items) // n * n),
                       "wall_s": wall,
                       "cpu_ms_per_query": {k: 1000 * sum(row["cpu_ticks"][k] for row in rows) / tick / q
                                            for k in ("utime", "stime")},
                       "per_query": {k: v / q for k, v in sorted(tot.items())}}
            a.out.write_text(json.dumps({"summary": summary, "rows": rows}))
            print(json.dumps(summary))
            return
        else:
            srv = Server(a, a.work, "all")
            time.sleep(a.settle)
            http("POST", "/_bench/drop_caches")
            one(a, srv, items[-1])  # throwaway: opens the namespace and fills the pool
            for item in items:
                http("POST", "/_bench/drop_caches")
                if a.arm == "idle":
                    time.sleep(a.idle)
                if a.arm == "warm":  # run the query once to warm every cache, then measure it again
                    http("POST", "/_bench/drop_caches")
                    one(a, srv, item)
                    time.sleep(a.settle)
                r = one(a, srv, item)
                r["connects"] = srv.connects(r["t0"], r["t1"])
                rows.append(r)
                print(json.dumps({k: r[k] for k in ("ms", "connects", "estab_before", "proc", "reqs")}), flush=True)
    finally:
        if srv:
            srv.stop()
        shutil.rmtree(a.work, ignore_errors=True)
    ms = sorted(r["ms"] for r in rows)
    pct = lambda q: ms[min(len(ms) - 1, int(round(q / 100 * (len(ms) - 1))))]
    summary = {"arm": a.arm, "n": len(ms), "p50": pct(50), "p90": pct(90), "mean": statistics.mean(ms),
               "settle": a.settle, "idle": a.idle if a.arm == "idle" else None, "env": a.env,
               "mean_connects": statistics.mean(r["connects"] for r in rows) if a.strace else None}
    a.out.write_text(json.dumps({"summary": summary, "rows": rows}))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
