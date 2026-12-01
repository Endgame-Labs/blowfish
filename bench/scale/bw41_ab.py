# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.28.1"]
# ///
"""Round BW41: paired A/B of two servers on the same read-only store, one query at a time, alternating which goes first.

Usage: bw41_ab.py NAMESPACE OUT_JSON BASE_URL:BASE_PID CAND_URL:CAND_PID [--queries 100] [--only a,b]
Both servers see the same requests (the shapes of `bw41_shapes.py`, prewarm slice first). The answers (ids and scores) must be
identical; p50 and p90 (ms) and the servers' CPU ms per query are reported per shape, with the p50 ratio candidate / base.
"""
import argparse, json, os, sys, time
from pathlib import Path
import httpx

sys.path.insert(0, str(Path(__file__).parent))
src = (Path(__file__).parent / "bw41_shapes.py").read_text().split("async def main")[0]
ns = {"__file__": str(Path(__file__).parent / "bw41_shapes.py")}
exec(compile(src, "bw41_shapes", "exec"), ns)


def cpu_seconds(pid):
    f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("namespace"); ap.add_argument("out"); ap.add_argument("base"); ap.add_argument("cand")
    ap.add_argument("--queries", type=int, default=100); ap.add_argument("--only", default="")
    a = ap.parse_args()
    (bu, bp), (cu, cp) = (x.rsplit(":", 1) for x in (a.base, a.cand))
    bu, cu = "http://" + bu, "http://" + cu
    shapes = ns["build"](json.loads(ns["QUERIES"].read_text()), a.queries)
    if a.only:
        shapes = {k: v for k, v in shapes.items() if k in a.only.split(",")}
    res = {}
    with httpx.Client(timeout=600) as client:
        def ask(url, body):
            t = time.perf_counter()
            r = client.post(f"{url}/v2/namespaces/{a.namespace}/query", json=body)
            dt = (time.perf_counter() - t) * 1000
            assert r.status_code == 200, r.text[:300]
            return dt, [[x["id"], x.get("$dist")] for x in r.json()["rows"]]
        for name, sl in shapes.items():
            for body in sl[0][:20]:
                ask(bu, body); ask(cu, body)
            lat = {"b": [], "c": []}
            cpu = {"b": cpu_seconds(bp), "c": cpu_seconds(cp)}
            same = 0
            reqs = sl[1]
            for i, body in enumerate(reqs):
                order = ("b", "c") if i % 2 == 0 else ("c", "b")
                ans = {}
                for w in order:
                    dt, ans[w] = ask(bu if w == "b" else cu, body)
                    lat[w].append(dt)
                same += ans["b"] == ans["c"]
            cpu = {w: 1000 * (cpu_seconds(p) - cpu[w]) / len(reqs) for w, p in (("b", bp), ("c", cp))}
            res[name] = {"identical": f"{same}/{len(reqs)}",
                         "base": [pct(lat["b"], .5), pct(lat["b"], .9), cpu["b"]],
                         "cand": [pct(lat["c"], .5), pct(lat["c"], .9), cpu["c"]],
                         "p50_ratio": pct(lat["c"], .5) / pct(lat["b"], .5)}
            print(name, json.dumps(res[name]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


main()
