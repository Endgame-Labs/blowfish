"""Cold queries from object storage: a fresh process, empty caches, the first 100 NQ queries one at a time.

Usage: uv run --group others python -I cold.py ENGINE DATA_DIR --tag TAG [--out F] [engine settings]
  blowfish: --bf-bin BIN --bf-prefix s3://BUCKET/PREFIX/blowfish [--probes N]
  lancedb:  --lance-uri s3://BUCKET/PREFIX/lance [--probes N --refine N]

Per run: drop the OS page cache, wipe the engine's disk cache, start a fresh engine process (blowfish: a server in a
memory-capped cgroup on CPUs 0-5, queried over HTTP from this process on CPUs 6-7; LanceDB: a Python child, in the
same kind of cgroup, that opens the table on S3 and searches in-process), then time:
  - time to the first answer, from just before the process is spawned (so it includes start-up, opening the
    namespace or table, and the first query);
  - p50 and p90 of the 100 queries (the first answer is query 1), and the first-query latency alone;
  - bytes received from the network by the whole machine during the run (the NIC's rx counter; S3 is the only
    remote peer, and these runs have no other traffic), as the bytes read.
Recall@10 against the exact truth is checked for the 100 queries.
"""
import argparse, http.client, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rx_bytes():
    total = 0
    for line in open("/proc/net/dev").read().splitlines()[2:]:
        name, rest = line.split(":")
        if name.strip() != "lo" and not name.strip().startswith(("docker", "veth", "br-")):
            total += int(rest.split()[0])
    return total


def drop_caches():
    subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], check=True)


def summarize(t_first, lat, got, truth, rx):
    pc = lambda x: round(float(np.percentile(lat, x)), 1)
    rec = float(np.mean([len(set(g[:10]) & set(truth[i, :10].tolist())) / 10 for i, g in enumerate(got)]))
    return {"first_answer_ms": round(t_first, 1), "first_query_ms": round(lat[0], 1), "p50_ms": pc(50), "p90_ms": pc(90),
            "p99_ms": pc(99), "queries": len(lat), "recall10_exact": round(rec, 3), "rx_mb": round(rx / 1e6, 1)}


def blowfish(a, q, truth):
    sys.path.insert(0, str(HERE.parent / "nq"))
    os.environ["NQ_ENGINE"] = "blowfish"
    import measure

    port = 18100
    env = ["BLOWFISH_ANN_NPROBE=%d" % a.probes] if a.probes else ["X=1"]
    subprocess.run(["sudo", "systemctl", "stop", "pl-blowfish.scope"], check=False)
    subprocess.run(["sudo", "rm", "-rf", "/mnt/nvme/bfcache"]); os.makedirs("/mnt/nvme/bfcache", exist_ok=True)
    drop_caches(); time.sleep(2)
    cmd = [str(HERE / "capped.sh"), str(a.mem), "0-5", "env", *env, a.bf_bin, "serve", "--listen", f"127.0.0.1:{port}",
           "--storage-url", a.bf_prefix, "--storage-region", "us-west-2", "--cache-disk-dir", "/mnt/nvme/bfcache"]
    rx0 = rx_bytes()
    t0 = time.perf_counter()
    env_ = dict(os.environ, UNIT="pl-blowfish")
    child = subprocess.Popen(cmd, env=env_, stdout=open(os.path.expanduser("~/logs/blowfish-cold.log"), "w"), stderr=subprocess.STDOUT)
    try:
        c = measure.Client(f"http://127.0.0.1:{port}", "nq")
        bodies = [measure.body(v, 10) for v in q[: a.queries]]
        lat, got, t_first = [], [], None
        for i, b in enumerate(bodies):
            while True:
                s = time.perf_counter()
                try:
                    d = c.query(b)
                    break
                except (OSError, http.client.HTTPException, RuntimeError):
                    if time.perf_counter() - t0 > 600:
                        raise
                    c = measure.Client(f"http://127.0.0.1:{port}", "nq"); time.sleep(0.05)
            e = time.perf_counter()
            if t_first is None:
                t_first = (e - t0) * 1000
            lat.append((e - s) * 1000); got.append(measure.ids_of(d))
        rx = rx_bytes() - rx0
    finally:
        subprocess.run(["sudo", "systemctl", "stop", "pl-blowfish.scope"], check=False)
        child.wait()
    return summarize(t_first, lat, got, truth, rx)


def lance_child(a):
    t0 = float(os.environ["COLD_T0"])
    import lancedb

    q = np.load(Path(a.data) / "queries.npy")[: a.queries]
    tbl = lancedb.connect(a.lance_uri, storage_options={"region": "us-west-2"}).open_table("nq")
    out = {"lat": [], "ids": [], "t_first": None}
    for v in q:
        s = time.perf_counter()
        t = tbl.search(v, vector_column_name="vector").distance_type("cosine").nprobes(a.probes).refine_factor(a.refine).limit(10).select(["id"]).to_arrow()
        e = time.perf_counter()
        if out["t_first"] is None:
            out["t_first"] = (time.time() - t0) * 1000
        out["lat"].append((e - s) * 1000); out["ids"].append(t.column("id").to_pylist())
    print("RESULT " + json.dumps(out))


def lancedb(a, q, truth):
    drop_caches(); time.sleep(2)
    rx0 = rx_bytes()
    env = dict(os.environ, COLD_T0=repr(time.time()))
    cmd = [str(HERE / "capped.sh"), str(a.mem), "0-5", sys.executable, "-I", str(Path(__file__).resolve()), "lancedb-child", a.data,
           "--lance-uri", a.lance_uri, "--probes", str(a.probes), "--refine", str(a.refine), "--queries", str(a.queries)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    rx = rx_bytes() - rx0
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    if not line:
        raise RuntimeError(r.stderr[-800:])
    d = json.loads(line[0][7:])
    return summarize(d["t_first"], d["lat"], d["ids"], truth, rx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["blowfish", "lancedb", "lancedb-child"]); p.add_argument("data")
    p.add_argument("--tag", default=""); p.add_argument("--out"); p.add_argument("--queries", type=int, default=100)
    p.add_argument("--mem", type=int, default=24); p.add_argument("--probes", type=int, default=0); p.add_argument("--refine", type=int, default=10)
    p.add_argument("--bf-bin", default=os.path.expanduser("~/src/target/release/blowfish")); p.add_argument("--bf-prefix", default="")
    p.add_argument("--lance-uri", default="")
    a = p.parse_args()
    if a.engine == "lancedb-child":
        return lance_child(a)
    q = np.load(Path(a.data) / "queries.npy"); truth = np.load(Path(a.data) / "truth.npy")
    os.sched_setaffinity(0, {6, 7})
    res = {"engine": a.engine, "tag": a.tag, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "mem_gib": a.mem}
    res.update((blowfish if a.engine == "blowfish" else lancedb)(a, q, truth))
    print(json.dumps(res), flush=True)
    if a.out:
        open(a.out, "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
