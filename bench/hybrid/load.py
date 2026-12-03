"""Load BEIR NQ into blowfish or turbopuffer: id, f16 vector (cosine), title and text (both BM25), and popularity.

uv run python -I load.py DATA --url http://127.0.0.1:18200 --ns nq [--api-key K] [--subset N] [--batch 5000]

--subset N loads the first N rows plus every row the test qrels judge relevant (ids stay the corpus row numbers).
"""

import argparse
import base64
import http.client
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq

from common import DIM, corpus_files, popularity, subset_mask

SCHEMA = {
    "vector": {"type": f"[{DIM}]f16", "ann": {"distance_metric": "cosine_distance"}},
    "title": {"type": "string", "full_text_search": True},
    "text": {"type": "string", "full_text_search": True},
    "popularity": {"type": "uint"},
}
local = threading.local()


def post(url, path, body, headers):
    u = urlparse(url)
    delay = 0.25
    while True:
        c = getattr(local, "c", None)
        if c is None:
            cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            c = local.c = cls(u.hostname, u.port, timeout=600)
        try:
            c.request("POST", path, body, headers)
            r = c.getresponse()
            data = r.read()
        except (OSError, http.client.HTTPException):
            c.close()
            local.c = None
            time.sleep(delay)
            delay = min(10, delay * 1.5)
            continue
        if r.status in (429, 502, 503, 504) or r.status >= 500:
            time.sleep(delay)
            delay = min(10, delay * 1.5)
            continue
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:500]!r}")
        return json.loads(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--ns", default="nq")
    p.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY"))
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--batch", type=int, default=5000)
    p.add_argument("--inflight", type=int, default=4)
    a = p.parse_args()
    headers = {"Content-Type": "application/json"}
    if a.api_key:
        headers["Authorization"] = f"Bearer {a.api_key}"
    path = f"/v2/namespaces/{a.ns}"
    vecs = np.load(a.data / "corpus.f16", mmap_mode="r")
    keep = subset_mask(a.data, a.subset, len(vecs)) if a.subset else None
    pool, pending, row, sent, t0, first = ThreadPoolExecutor(a.inflight), [], 0, 0, time.monotonic(), True
    for f in corpus_files(a.data):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=a.batch, columns=["title", "text"]):
            n = len(batch)
            idx = np.arange(row, row + n)
            sel = np.arange(n) if keep is None else np.nonzero(keep[row : row + n])[0]
            row += n
            if not len(sel):
                continue
            v = np.asarray(vecs[idx[sel]], dtype="<f4")
            title, text = batch.column("title").to_pylist(), batch.column("text").to_pylist()
            ids = [int(i) for i in idx[sel]]
            cols = {
                "id": ids,
                "vector": [base64.b64encode(x.tobytes()).decode() for x in v],
                "title": [title[j] for j in sel],
                "text": [text[j] for j in sel],
                "popularity": [popularity(i) for i in ids],
            }
            body = {"upsert_columns": cols}
            if first:
                body["schema"], body["distance_metric"] = SCHEMA, "cosine_distance"
                post(a.url, path, json.dumps(body).encode(), headers)
                first = False
            else:
                pending.append(pool.submit(post, a.url, path, json.dumps(body).encode(), headers))
            sent += len(sel)
            while len(pending) >= a.inflight * 2:
                pending.pop(0).result()
            if sent % 100_000 < a.batch:
                el = time.monotonic() - t0
                print(f"{sent} rows {el:.0f}s {sent / el:.0f} rows/s", flush=True)
    for x in pending:
        x.result()
    el = time.monotonic() - t0
    print(json.dumps({"rows": sent, "seconds": round(el, 1), "rows_per_s": round(sent / el)}), flush=True)


if __name__ == "__main__":
    main()
