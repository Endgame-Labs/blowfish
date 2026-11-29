# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Query checks around a bulk load (Round W13): the answers must not depend on how the segments were built.

Usage:
  w13_queries.py during OUT.jsonl STOPFILE CORPUS.f16 [--port 18100] [--namespace w2] [--interval 2.0]
  w13_queries.py after  OUT.json CORPUS.f16 [--port 18100] [--namespace w2]

`during` loops until STOPFILE exists: each round queries the ANN with the vector of one of the first loaded rows
(the loader acknowledged them before any query ran) and records the latency and whether row N came back first
(an exact copy of its own vector is always its nearest neighbor). `after` writes the answers that must be
identical across arms: the Count, an id-range and an id-In filter, and for 40 fixed row vectors the ANN top-10 ids
(excluding the probe rows by a filter). Top-1 and the filters are compared exactly; the top-10 lists are compared
as sets (segment boundaries differ between runs, so the approximate tail can differ).
"""
import http.client
import json
import sys
import time
from pathlib import Path

import numpy as np

mode = sys.argv[1]
out = Path(sys.argv[2])
rest = sys.argv[3:]
stop = Path(rest.pop(0)) if mode == "during" else None
corpus = Path(rest.pop(0))
args = dict(zip(rest[0::2], rest[1::2]))
port, ns = int(args.get("--port", 18100)), args.get("--namespace", "w2")
raw = np.load(corpus, mmap_mode="r")
conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)


def query(body):
    conn.request("POST", f"/v2/namespaces/{ns}/query", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = conn.getresponse()
    data = r.read()
    return r.status, json.loads(data) if data else {}


def ann(row, extra=None):
    body = {"rank_by": ["vector", "ANN", [float(x) for x in raw[row]]], "top_k": 10, "consistency": {"level": "strong"}}
    body.update(extra or {})
    return query(body)


if mode == "during":
    n = 0
    with out.open("w") as f:
        while not stop.exists():
            row = (n * 37) % 4000
            t0 = time.monotonic()
            try:
                status, body = ann(row)
                ids = [r["id"] for r in body.get("rows", [])] if status == 200 else []
            except Exception as e:  # noqa: BLE001
                status, ids = -1, []
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
            ms = (time.monotonic() - t0) * 1000
            f.write(json.dumps({"n": n, "row": row, "status": status, "ms": ms, "top1": ids[:1], "ok": bool(ids) and ids[0] == row, "t": time.time()}) + "\n")
            f.flush()
            n += 1
            time.sleep(float(args.get("--interval", 2.0)))
else:
    res = {}
    res["count"] = query({"aggregate_by": {"n": ["Count"]}, "consistency": {"level": "strong"}})
    res["range"] = query({"rank_by": ["id", "asc"], "filters": ["And", [["id", "Gte", 1000], ["id", "Lt", 1100]]], "limit": {"total": 200}, "consistency": {"level": "strong"}})
    res["in"] = query({"rank_by": ["id", "asc"], "filters": ["id", "In", [0, 5, 4999, 5000, 123456, 2681467]], "limit": {"total": 100}, "consistency": {"level": "strong"}})
    flt = {"filters": ["id", "Lt", 2681468]}
    res["ann"] = {}
    for row in list(range(0, 2681468, 2681468 // 40))[:40]:
        status, body = ann(row, flt)
        res["ann"][str(row)] = [r["id"] for r in body.get("rows", [])] if status == 200 else [status, body]
    out.write_text(json.dumps(res))
