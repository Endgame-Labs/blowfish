"""Round H5: BM25 cost per query on a running blowfish, by shape, limit, and client count.

uv run python measure.py QUERIES.json --url URL --ns nq --pid SERVER_PID [--perf /usr/bin/perf]
    [--shapes bm25,boost] [--limits 10,50] [--clients 1,16] [--samples 3] [--reps 5] [--out F.jsonl]

QUERIES.json is a list of query strings (the first 100 NQ test queries). For each cell: one discarded warm-up pass,
then `samples` timed passes of `reps` times the query list, split over the clients (separate processes, one keep-alive
connection each). Reports q/s, server CPU-ms per query (utime + stime from /proc/PID/stat), and, with --perf, retired
instructions and cycles per query (`perf stat -p PID`). The medians are reported. The first client pass at one client
also hashes the ordered ids and `$dist` values of the 100 answers (`digest`).
"""
import argparse, hashlib, http.client, json, multiprocessing as mp, os, signal, statistics, subprocess, sys, tempfile, time
from urllib.parse import urlparse

BOOST_W = 0.05


def body(shape, t, k):
    bm = ["Sum", [["title", "BM25", t], ["text", "BM25", t]]]
    if shape == "boost":
        bm = ["Sum", [bm, ["Product", BOOST_W, ["Attribute", "popularity"]]]]
    return {"rank_by": bm, "limit": k, "include_attributes": ["id"]}


def worker(url, ns, bodies, q, idx):
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    out = []
    for b in bodies:
        c.request("POST", f"/v2/namespaces/{ns}/query", b, {"Content-Type": "application/json"})
        r = c.getresponse()
        d = r.read()
        if r.status != 200:
            raise RuntimeError(d[:300])
        out.append(d)
    q.put((idx, out))


def run_pass(url, ns, prepared, clients):
    q = mp.Queue()
    parts = [prepared[i::clients] for i in range(clients)]
    ps = [mp.Process(target=worker, args=(url, ns, parts[i], q, i)) for i in range(clients)]
    t0 = time.monotonic()
    for p in ps:
        p.start()
    got = dict(q.get() for _ in ps)
    res = [got[i] for i in range(clients)]
    wall = time.monotonic() - t0
    for p in ps:
        p.join()
    # restore query order
    out = [None] * len(prepared)
    for i in range(clients):
        out[i::clients] = res[i]
    return wall, out


def cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def digest(raw):
    h = hashlib.sha256()
    for d in raw:
        rows = json.loads(d)["rows"]
        h.update(json.dumps([[r["id"], r.get("$dist")] for r in rows]).encode())
    return h.hexdigest()[:12]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("queries")
    p.add_argument("--url", required=True)
    p.add_argument("--ns", default="nq")
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--perf")
    p.add_argument("--shapes", default="bm25,boost")
    p.add_argument("--limits", default="10,50")
    p.add_argument("--clients", default="1,16")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default="results.jsonl")
    a = p.parse_args()
    texts = json.load(open(a.queries))
    for shape in a.shapes.split(","):
        for k in map(int, a.limits.split(",")):
            one = [json.dumps(body(shape, t, k)).encode() for t in texts]
            for clients in map(int, a.clients.split(",")):
                prepared = one * a.reps
                _, raw = run_pass(a.url, a.ns, one, clients)  # warm-up (one rep)
                dg = digest(raw)
                qps, cpums, ins, cyc = [], [], [], []
                for _ in range(a.samples):
                    pf = None
                    if a.perf:
                        tf = tempfile.NamedTemporaryFile(delete=False).name
                        pf = subprocess.Popen([a.perf, "stat", "-x,", "-e", "instructions,cycles", "-p", str(a.pid), "-o", tf],
                                              stderr=subprocess.DEVNULL)
                        time.sleep(0.3)
                    c0 = cpu(a.pid)
                    wall, _ = run_pass(a.url, a.ns, prepared, clients)
                    c1 = cpu(a.pid)
                    if pf:
                        pf.send_signal(signal.SIGINT); pf.wait()
                        for line in open(tf):
                            f = line.split(",")
                            if len(f) > 2 and f[2].startswith("instructions"):
                                ins.append(float(f[0]) / len(prepared) / 1e6)
                            if len(f) > 2 and f[2].startswith("cycles"):
                                cyc.append(float(f[0]) / len(prepared) / 1e6)
                        os.unlink(tf)
                    qps.append(len(prepared) / wall)
                    cpums.append((c1 - c0) / len(prepared) * 1000)
                row = {"tag": a.tag, "shape": shape, "limit": k, "clients": clients, "qps": round(statistics.median(qps), 1),
                       "cpu_ms": round(statistics.median(cpums), 2), "digest": dg}
                if ins:
                    row["minstr"] = round(statistics.median(ins), 1)
                    row["mcycles"] = round(statistics.median(cyc), 1)
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
