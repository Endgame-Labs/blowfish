"""Round RV1: run every NQ query (top_k 100, ids and distances) and write a canonical snapshot.

Usage: uv run --with numpy python -I snap.py DATA_DIR --out FILE.json [--base-url URL] [--live-truth]
Prints recall@10 against `truth.npy` (or `truth_live.npy` with --live-truth) and the SHA-256 of the
canonical ordered (id, dist) rows, so two arms can be compared byte for byte.
"""

import argparse
import hashlib
import http.client
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:18100")
    p.add_argument("--namespace", default="nq")
    p.add_argument("--live-truth", action="store_true")
    a = p.parse_args()
    q = np.load(a.data / "queries.npy")
    truth = np.load(a.data / ("truth_live.npy" if a.live_truth else "truth.npy"))
    u = urlparse(a.base_url)

    def run(i):
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
        body = json.dumps(
            {"rank_by": ["vector", "ANN", [float(x) for x in q[i]]], "top_k": 100, "include_attributes": ["id"]}
        )
        conn.request("POST", f"/v2/namespaces/{a.namespace}/query", body, {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:300]!r}")
        rows = json.loads(data)["rows"]
        return [[row["id"], row["$dist"]] for row in rows]

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(run, range(len(q))))
    canon = json.dumps(got, separators=(",", ":")).encode()
    recall = float(np.mean([len({g[0] for g in got[i][:10]} & set(truth[i, :10].tolist())) / 10 for i in range(len(q))]))
    a.out.write_text(canon.decode())
    print(json.dumps({"queries": len(q), "recall10": round(recall, 6), "sha256": hashlib.sha256(canon).hexdigest()}))


if __name__ == "__main__":
    main()
