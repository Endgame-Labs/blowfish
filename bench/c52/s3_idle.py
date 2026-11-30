"""Round C52 control: is an S3 ranged read slower after an idle gap, with the connection kept alive and no blowfish code?

Reads 64 KB ranges of the fixture's objects with 32 parallel GETs (boto3), the pool kept warm by a HEAD touch every 3 s.
Arms per cycle: hot (the same ranges read 1 s earlier), fresh0 (ranges never read, no gap), idle (the hot ranges again
after --gap seconds), fresh90 (ranges never read, after --gap seconds). Usage: s3_idle.py BUCKET PREFIX [--gap 90] [--cycles 5] [--keepalive none|head|head404|get1|get1one|get404]
Region comes from the environment (AWS_REGION); credentials from the instance role."""
import argparse, concurrent.futures as cf, random, statistics, threading, time
import boto3
from botocore.config import Config

a = argparse.ArgumentParser(); a.add_argument("bucket"); a.add_argument("prefix")
a.add_argument("--gap", type=float, default=90); a.add_argument("--keepalive", default="head", choices=["none", "head", "head404", "get1", "get1one", "get404"]); a.add_argument("--cycles", type=int, default=5); a = a.parse_args()
s3 = boto3.client("s3", config=Config(max_pool_connections=64, retries={"max_attempts": 1}))
objs = [(o["Key"], o["Size"]) for p in s3.get_paginator("list_objects_v2").paginate(Bucket=a.bucket, Prefix=a.prefix)
        for o in p["Contents"] if o["Key"].endswith(".bft") and o["Size"] > 4_000_000]
print(len(objs), "objects"); rnd = random.Random(7); L = 64_000
def ranges(n):
    out = []
    for _ in range(n):
        k, size = rnd.choice(objs); off = rnd.randrange(0, size - L); out.append((k, off))
    return out
def one(r):
    t = time.perf_counter()
    s3.get_object(Bucket=a.bucket, Key=r[0], Range=f"bytes={r[1]}-{r[1] + L - 1}")["Body"].read()
    return (time.perf_counter() - t) * 1000
pool = cf.ThreadPoolExecutor(32)
def wave(rs): return list(pool.map(one, rs))
stop = threading.Event()
def touch(i):
    k = objs[i % len(objs)][0]
    if a.keepalive == "head":
        s3.head_object(Bucket=a.bucket, Key=k)
    elif a.keepalive == "head404":
        try: s3.head_object(Bucket=a.bucket, Key=a.prefix + ".warm")
        except Exception: pass
    elif a.keepalive == "get1one":
        s3.get_object(Bucket=a.bucket, Key=objs[0][0], Range="bytes=0-0")["Body"].read()
    elif a.keepalive == "get404":
        try: s3.get_object(Bucket=a.bucket, Key=a.prefix + ".warm", Range="bytes=0-0")["Body"].read()
        except Exception: pass
    else:
        s3.get_object(Bucket=a.bucket, Key=k, Range="bytes=0-0")["Body"].read()
def keepalive():
    with cf.ThreadPoolExecutor(64) as p:
        while not stop.is_set():
            list(p.map(touch, range(64)))
            stop.wait(3)
if a.keepalive != "none":
    threading.Thread(target=keepalive, daemon=True).start()
import logging, io
buf = io.StringIO(); lg = logging.getLogger("urllib3.connectionpool"); lg.addHandler(logging.StreamHandler(buf)); lg.setLevel(logging.DEBUG)
def new_conns():
    n = buf.getvalue().count("Starting new HTTPS"); buf.truncate(0); buf.seek(0); return n
res = {k: [] for k in ("hot", "fresh0", "idle", "fresh90")}
wave(ranges(32))
for c in range(a.cycles):
    A = ranges(32); wave(A); time.sleep(1); wave(A); time.sleep(1); res["hot"] += wave(A)
    res["fresh0"] += wave(ranges(32))
    new_conns()
    time.sleep(a.gap); res["idle"] += wave(A); nc = new_conns()
    time.sleep(a.gap); res["fresh90"] += wave(ranges(32)); nc2 = new_conns()
    print("cycle", c, {k: round(statistics.median(v)) for k, v in res.items()}, "new connections idle/fresh90:", nc, nc2, flush=True)
stop.set()
for k, v in res.items():
    v.sort(); print("%-8s n=%3d read ms p50 %.1f p90 %.1f mean %.1f" % (k, len(v), v[len(v) // 2], v[int(.9 * (len(v) - 1))], statistics.mean(v)))
