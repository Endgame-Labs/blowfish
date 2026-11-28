"""Helpers for adopt.sh (round RA1): write one new row, or save the top 10 of the first N queries.

Usage: uv run python -I adopt_client.py write DATA_DIR BASE_URL
       uv run python -I adopt_client.py query DATA_DIR BASE_URL OUT.json [N]
"""

import base64
import http.client
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


def post(base: str, path: str, body: dict):
    u = urlparse(base)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    conn.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = conn.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"{r.status}: {data[:300]!r}")
    return json.loads(data)


def main():
    mode, data, base = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    path = "/v2/namespaces/nq"
    if mode == "write":
        v = np.asarray(np.load(data / "corpus.f16", mmap_mode="r")[0], dtype="<f4")
        post(base, path, {"upsert_columns": {"id": [9_000_000], "vector": [base64.b64encode(v.tobytes()).decode()]}})
    else:
        out, n = Path(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 500
        queries = np.load(data / "queries.npy", mmap_mode="r")
        ids = []
        for q in queries[:n]:
            r = post(base, path + "/query", {"rank_by": ["vector", "ANN", [float(x) for x in q]], "top_k": 10, "include_attributes": ["id"]})
            ids.append([row["id"] for row in r["rows"]])
        out.write_text(json.dumps(ids))


main()
