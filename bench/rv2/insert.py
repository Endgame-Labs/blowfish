"""Round RV2: insert (re-upsert) NQ rows into a running server, for the "inserts after a repack" runs.

Usage: uv run --with numpy python -I insert.py DATA_DIR IDS.ids --count N [--offset K] [--base-url URL] [--namespace nq]
Upserts N of the ids in IDS.ids (little-endian u32, the ids a delete removed), starting at K, with their vectors from the
corpus (base64 f32, as the SDKs send them), 2,000 rows per request.
"""

import argparse
import base64
import http.client
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--base-url", default="http://127.0.0.1:18100")
    p.add_argument("--namespace", default="nq")
    a = p.parse_args()
    corpus = np.load(a.data / "corpus.f16", mmap_mode="r")
    ids = np.fromfile(a.ids, dtype="<u4")[a.offset : a.offset + a.count]
    u = urlparse(a.base_url)
    t0 = time.time()
    for lo in range(0, len(ids), 2000):
        chunk = ids[lo : lo + 2000]
        rows = [
            {"id": int(i), "vector": base64.b64encode(np.asarray(corpus[i], dtype="<f4").tobytes()).decode()}
            for i in chunk
        ]
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
        conn.request("POST", f"/v2/namespaces/{a.namespace}", json.dumps({"upsert_rows": rows}), {"Content-Type": "application/json"})
        r = conn.getresponse()
        body = r.read()
        conn.close()
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {body[:300]!r}")
    print(json.dumps({"inserted": int(len(ids)), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
