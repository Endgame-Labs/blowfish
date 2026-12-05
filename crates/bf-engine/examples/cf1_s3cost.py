# /// script
# requires-python = ">=3.12"
# dependencies = ["boto3==1.40.0"]
# ///
"""Round CF1: what one S3 GET costs, per request and per byte, from the instance that runs the benchmark.

Usage: cf1_s3cost.py BUCKET PREFIX   (reads the largest objects under PREFIX; writes nothing)

Time a GET of n bytes at a random offset: t(n) = L + n / R, where L is the per-request cost (the time to the
first byte) and R is one stream's transfer rate. Fit L and R from single-stream reads, then repeat at 32 streams
in flight, the way a cold query's wave runs, to see what a stream gets when many share the instance's network.
The break-even gap is L * R: reading that many extra bytes costs what one more request does.
"""
import random, statistics as st, sys, time
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config

bucket, prefix = sys.argv[1], sys.argv[2]
s3 = boto3.client("s3", region_name="us-west-2", config=Config(max_pool_connections=64))
objs = []
for pg in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
    objs += [(o["Key"], o["Size"]) for o in pg.get("Contents", [])]
objs.sort(key=lambda x: -x[1])
objs = objs[:16]
random.seed(7)


def get(job):
    key, size, n = job
    off = random.randrange(0, size - n)
    t = time.perf_counter()
    s3.get_object(Bucket=bucket, Key=key, Range=f"bytes={off}-{off + n - 1}")["Body"].read()
    return (time.perf_counter() - t) * 1e3


def run(n, par, reps):
    jobs = [(k, s, n) for _ in range(reps) for k, s in objs]
    with ThreadPoolExecutor(par) as ex:
        t0 = time.perf_counter()
        lat = list(ex.map(get, jobs))
        wall = time.perf_counter() - t0
    return st.median(lat), len(jobs) * n / wall / 1e6


with ThreadPoolExecutor(32) as ex:
    list(ex.map(get, [(k, s, 100) for k, s in objs * 4]))
single = {}
for n in (4 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20):
    p50, _ = run(n, 1, 3)
    single[n] = p50
    print(f"1 stream  {n >> 10:5d} KiB  p50 {p50:7.1f} ms")
sizes = sorted(single)
n0, n1 = sizes[0], sizes[-1]
rate = (n1 - n0) / ((single[n1] - single[n0]) / 1e3)  # bytes per second, one stream
latency = single[n0] - n0 / rate * 1e3
print(f"fit: L = {latency:.1f} ms per request, R = {rate / 1e6:.1f} MB/s per stream, L*R = {latency / 1e3 * rate / 1024:.0f} KiB")
for par in (8, 32):
    for n in (64 << 10, 512 << 10, 4 << 20):
        p50, mbs = run(n, par, 4)
        print(f"{par:2d} streams {n >> 10:5d} KiB  p50 {p50:7.1f} ms  aggregate {mbs:7.1f} MB/s")
