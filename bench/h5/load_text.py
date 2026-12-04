"""Load BEIR NQ into blowfish as a text-only namespace: id, title and text (both BM25), and popularity.

uv run python load_text.py DATA --url http://127.0.0.1:18200 --ns nq [--batch 5000]

Round H5's store: the same rows and attributes as bench/hybrid/load.py without the vector, so a segment holds
only text. `--vectors` adds the 1,024-dimension f16 vector from DATA/corpus.f16 (the hybrid store).
"""
import argparse, base64, http.client, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hybrid"))
from common import DIM, corpus_files, popularity  # noqa: E402

local = threading.local()


def post(url, path, body):
    u = urlparse(url)
    delay = 0.25
    while True:
        c = getattr(local, "c", None)
        if c is None:
            c = local.c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
        try:
            c.request("POST", path, body, {"Content-Type": "application/json"})
            r = c.getresponse()
            data = r.read()
        except (OSError, http.client.HTTPException):
            c.close(); local.c = None
            time.sleep(delay); delay = min(10, delay * 1.5)
            continue
        if r.status == 429 or r.status >= 500:
            time.sleep(delay); delay = min(10, delay * 1.5)
            continue
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:300]!r}")
        return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--ns", default="nq")
    p.add_argument("--batch", type=int, default=5000)
    p.add_argument("--inflight", type=int, default=4)
    p.add_argument("--vectors", action="store_true")
    a = p.parse_args()
    schema = {
        "title": {"type": "string", "full_text_search": True},
        "text": {"type": "string", "full_text_search": True},
        "popularity": {"type": "uint"},
    }
    if a.vectors:
        schema["vector"] = {"type": f"[{DIM}]f16", "ann": {"distance_metric": "cosine_distance"}}
        vecs = np.load(a.data / "corpus.f16", mmap_mode="r")
    path = f"/v2/namespaces/{a.ns}"
    pool, pending, row, t0, first = ThreadPoolExecutor(a.inflight), [], 0, time.monotonic(), True
    for f in corpus_files(a.data):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=a.batch, columns=["title", "text"]):
            n = len(batch)
            ids = list(range(row, row + n))
            cols = {
                "id": ids,
                "title": batch.column("title").to_pylist(),
                "text": batch.column("text").to_pylist(),
                "popularity": [popularity(i) for i in ids],
            }
            if a.vectors:
                v = np.asarray(vecs[row : row + n], dtype="<f4")
                cols["vector"] = [base64.b64encode(x.tobytes()).decode() for x in v]
            row += n
            body = {"upsert_columns": cols}
            if first:
                body["schema"] = schema
                if a.vectors:
                    body["distance_metric"] = "cosine_distance"
                post(a.url, path, json.dumps(body).encode())
                first = False
            else:
                pending.append(pool.submit(post, a.url, path, json.dumps(body).encode()))
            while len(pending) >= a.inflight * 2:
                pending.pop(0).result()
            if row % 200_000 < a.batch:
                el = time.monotonic() - t0
                print(f"{row} rows {el:.0f}s {row / el:.0f} rows/s", flush=True)
    for x in pending:
        x.result()
    print(json.dumps({"rows": row, "seconds": round(time.monotonic() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
