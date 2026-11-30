"""Round C50: split the cold-query penalty into connection setup and the rest.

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
        shutil.rmtree(work, ignore_errors=True)
        (work / "cache").mkdir(parents=True)
        cfg = {"url": a.url, "region": a.region, "read_only": True,
               "cache": {"memory_bytes": int(a.memory_gib * 2**30), "disk_bytes": 48 * 2**30,
                         "disk_dir": str(work / "cache"), "block_size": 4000, "max_coalesce_blocks": 512,
                         "coalesce_gap_blocks": 0, "fetch_concurrency": 512}}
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
        for line in (t / "status").read_text().splitlines():
            if line.startswith("voluntary_ctxt_switches"):
                vol += int(line.split()[1])
            elif line.startswith("nonvoluntary_ctxt_switches"):
                invol += int(line.split()[1])
    out.update(vol=vol, invol=invol)
    return out


def one(a, srv, item):
    estab = estab_s3()
    before = proc_stats(srv.proc.pid) if a.proc else None
    t0 = time.time()
    t = time.monotonic()
    body = http("POST", f"/v2/namespaces/{a.namespace}/query", item["request"])
    ms = (time.monotonic() - t) * 1000
    t1 = time.time()
    rows = json.loads(body).get("rows", [])
    proc = None
    if before:
        after = proc_stats(srv.proc.pid)
        proc = {k: after[k] - before[k] for k in after}
    return {"proc": proc, "query_id": item["query_id"], "ms": ms, "t0": t0, "t1": t1, "estab_before": estab,
            "ids": [r.get("id") for r in rows], "dists": [r.get("$dist") for r in rows]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True); p.add_argument("--url", required=True)
    p.add_argument("--region", required=True); p.add_argument("--namespace", required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--arm", choices=["fresh", "cachecold", "idle", "warm"], required=True)
    p.add_argument("--runs", type=int, default=20); p.add_argument("--settle", type=float, default=1.5)
    p.add_argument("--idle", type=float, default=90); p.add_argument("--probes", type=int, default=48)
    p.add_argument("--memory-gib", type=float, default=4); p.add_argument("--strace", action="store_true")
    p.add_argument("--env", action="append", default=[]); p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--proc", action="store_true", help="record CPU ticks, page faults, and context switches per query")
    p.add_argument("--keep-logs", type=Path, help="copy each server's log here (for BF_TRACE_STAGES runs)")
    a = p.parse_args()
    if a.keep_logs:
        a.keep_logs.mkdir(parents=True, exist_ok=True)
    items = json.loads(a.workload.read_text())[: a.runs]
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
                print(json.dumps({k: r[k] for k in ("ms", "connects", "estab_before", "proc")}), flush=True)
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
                print(json.dumps({k: r[k] for k in ("ms", "connects", "estab_before", "proc")}), flush=True)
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
