# /// script
# requires-python = ">=3.12"
# dependencies = ["boto3"]
# ///
"""Time one single-PUT against a concurrent multipart upload of the same bytes (Round W11).

Usage: uv run w11_put_sizes.py BUCKET PREFIX [--reps 12] [--sizes-mib 1,2,4,6,8,10,12,16,24,32]
Run in-region, with nothing else loading the NIC. Multipart uses 5 MiB parts, all in flight at
once, like bf-wal's WAL_PART (create, parts, complete). Prints one JSON line per size with p50 and
p90 milliseconds for each path. Deletes every object it writes.
"""
import json
import os
import statistics
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import boto3
from boto3.s3.transfer import TransferConfig  # noqa: F401  (documenting that we do not use it)

bucket, prefix = sys.argv[1], sys.argv[2].rstrip("/")
opts = dict(zip(sys.argv[3::2], sys.argv[4::2]))
reps = int(opts.get("--reps", 12))
sizes = [int(x) for x in opts.get("--sizes-mib", "1,2,4,6,8,10,12,16,24,32").split(",")]
PART = 5 << 20
s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-west-2"))
pool = ThreadPoolExecutor(32)


def single(key, data):
    t = time.monotonic()
    s3.put_object(Bucket=bucket, Key=key, Body=data)
    return (time.monotonic() - t) * 1000


def multipart(key, data):
    t = time.monotonic()
    up = s3.create_multipart_upload(Bucket=bucket, Key=key)["UploadId"]
    chunks = [data[i:i + PART] for i in range(0, len(data), PART)]
    futs = [pool.submit(s3.upload_part, Bucket=bucket, Key=key, UploadId=up, PartNumber=i + 1, Body=c)
            for i, c in enumerate(chunks)]
    parts = [{"ETag": f.result()["ETag"], "PartNumber": i + 1} for i, f in enumerate(futs)]
    s3.complete_multipart_upload(Bucket=bucket, Key=key, UploadId=up, MultipartUpload={"Parts": parts})
    return (time.monotonic() - t) * 1000


def p(xs, q):
    xs = sorted(xs)
    return xs[int((len(xs) - 1) * q)]


keys = []
try:
    for mib in sizes:
        data = os.urandom(mib << 20)
        a, b = [], []
        for _ in range(reps):  # alternate so drift hits both paths
            for fn, out in ((single, a), (multipart, b)):
                key = f"{prefix}/{uuid.uuid4()}"
                keys.append(key)
                out.append(fn(key, data))
        print(json.dumps({"mib": mib, "single_p50": p(a, .5), "single_p90": p(a, .9),
                          "multi_p50": p(b, .5), "multi_p90": p(b, .9)}), flush=True)
finally:
    for key in keys:
        s3.delete_object(Bucket=bucket, Key=key)
