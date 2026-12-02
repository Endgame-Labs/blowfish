"""Round C59: how long the background ANN stager takes to finish under no, steady, or bursty cold load.

Starts a server (measure.Server), sends one query to start staging, then runs the load mode while a
poller records the staging counters (ready = routing and codes, companions = the second phase, which
settles the tier). Reports seconds from the first query to each, and the per-round query latency.
Usage: timeline.py --binary B --url s3://BUCKET/PREFIX --region R --namespace NS --workload W.json \
         --mode none|steady|bursty --out out.json [--clients 16] [--cap 900] [--env K=V ...]
Standard library only; bucket and region come from arguments.
"""
import argparse, json, re, threading, time
from pathlib import Path
import measure as m


def staging():
    out = {}
    for line in m.http("GET", "/metrics").decode().splitlines():
        r = re.match(r'blowfish_ann_staging_total\{.*outcome="(\w+)".*\}\s+([0-9.e+-]+)', line)
        if r:
            out[r[1]] = float(r[2])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True); p.add_argument("--url", required=True)
    p.add_argument("--region", required=True); p.add_argument("--namespace", required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--mode", choices=["none", "steady", "bursty"], required=True)
    p.add_argument("--clients", type=int, default=16); p.add_argument("--cap", type=float, default=900)
    p.add_argument("--burst-on", type=float, default=5); p.add_argument("--burst-off", type=float, default=5)
    p.add_argument("--memory-gib", type=float, default=4); p.add_argument("--probes", type=int, default=48)
    p.add_argument("--block-size", type=int, default=262144); p.add_argument("--coalesce", type=int, default=32)
    p.add_argument("--post-rounds", type=int, default=0, help="after staging settles, run this many 16-client rounds (stage kept, caches dropped)")
    p.add_argument("--window", action="store_true", help="steady mode: keep sending rounds for the whole --cap seconds, even after the stage settles")
    p.add_argument("--env", action="append", default=[]); p.add_argument("--work", type=Path, default=Path("work-t"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keep-logs", type=Path, default=None, help="copy server.log into this directory")
    a = p.parse_args()
    a.arm, a.strace, a.no_disk, a.metrics, a.proc = "timeline", False, False, False, False
    if a.keep_logs:
        a.keep_logs.mkdir(parents=True, exist_ok=True)
    items = json.loads(a.workload.read_text())
    srv = m.Server(a, a.work, "t")
    t0 = time.monotonic()
    events, rounds, done = [], [], threading.Event()
    seen = {}

    def poll():
        while not done.is_set():
            s = staging()
            if s != seen:
                seen.clear(); seen.update(s)
                events.append({"t": time.monotonic() - t0, "staging": dict(s)})
            time.sleep(0.25)
    th = threading.Thread(target=poll); th.start()
    try:
        time.sleep(1.5)
        m.http("POST", "/_bench/drop_caches")
        t0 = time.monotonic()
        m.http("POST", f"/v2/namespaces/{a.namespace}/query", items[-1]["request"])  # starts staging
        i = 0
        while time.monotonic() - t0 < a.cap:
            if seen.get("exact", 0) >= 1 and not a.window:
                break
            if a.mode == "none":
                time.sleep(0.5); continue
            if a.mode == "bursty":
                end = time.monotonic() + a.burst_on
                while time.monotonic() < end and seen.get("exact", 0) < 1:
                    batch = [items[(i + k) % len(items)] for k in range(a.clients)]; i += a.clients
                    ts = time.monotonic(); r = m.conc_round(a, srv, batch)
                    rounds.append({"t": ts - t0, "ms": sorted(r["ms"])})
                time.sleep(a.burst_off); continue
            batch = [items[(i + k) % len(items)] for k in range(a.clients)]; i += a.clients
            ts = time.monotonic(); r = m.conc_round(a, srv, batch)
            rounds.append({"t": ts - t0, "ms": sorted(r["ms"])})
        total = time.monotonic() - t0
        post = []
        if seen.get("exact", 0) >= 1:
            for k in range(a.post_rounds):
                batch = [items[(i + k * a.clients + j) % len(items)] for j in range(a.clients)]
                post.append(sorted(m.conc_round(a, srv, batch)["ms"]))
    finally:
        done.set(); th.join(); srv.stop()
        import shutil; shutil.rmtree(a.work, ignore_errors=True)
    first = lambda k: next((e["t"] for e in events if e["staging"].get(k, 0) >= 1), None)
    res = {"mode": a.mode, "env": a.env, "ready_s": first("ready"), "companions_s": first("companions"), "exact_s": first("exact"),
           "elapsed_s": total, "post": post, "rounds": rounds, "events": events}
    a.out.write_text(json.dumps(res))
    allms = [x for r in rounds for x in r["ms"]]
    if allms:
        res["mean_ms"] = sum(allms) / len(allms); res["queries"] = len(allms)
        print("window mean ms", round(res["mean_ms"], 1), "queries", len(allms))
    a.out.write_text(json.dumps(res))
    print(json.dumps({k: res[k] for k in ("mode", "ready_s", "companions_s", "exact_s", "elapsed_s")}),
          "rounds", len(rounds), "round p50s", [round(r["ms"][len(r["ms"]) // 2]) for r in rounds][:20])


if __name__ == "__main__":
    main()
