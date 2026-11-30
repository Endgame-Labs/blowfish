"""Round RV2: run every NQ query at top_k 100 and print recall@10 and recall@100 against a truth file.

Usage: uv run --with numpy python -I snap.py TRUTH.npy --out FILE.json [--base-url URL] [--namespace nq] [--queries queries.npy]
Also writes the canonical ordered (id, dist) rows, so two arms can be compared byte for byte (sha256 is printed).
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
    p.add_argument("truth", type=Path)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:18100")
    p.add_argument("--namespace", default="nq")
    a = p.parse_args()
    q = np.load(a.queries)
    truth = np.load(a.truth)
    u = urlparse(a.base_url)

    def run(i):
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
        body = json.dumps({"rank_by": ["vector", "ANN", [float(x) for x in q[i]]], "top_k": 100, "include_attributes": ["id"]})
        conn.request("POST", f"/v2/namespaces/{a.namespace}/query", body, {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:300]!r}")
        return [[row["id"], row["$dist"]] for row in json.loads(data)["rows"]]

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(run, range(len(q))))
    canon = json.dumps(got, separators=(",", ":")).encode()
    r10 = np.mean([len({g[0] for g in got[i][:10]} & set(truth[i, :10].tolist())) / 10 for i in range(len(q))])
    r100 = np.mean([len({g[0] for g in got[i][:100]} & set(truth[i, :100].tolist())) / 100 for i in range(len(q))])
    a.out.write_text(canon.decode())
    print(json.dumps({"queries": len(q), "recall10": round(float(r10), 6), "recall100": round(float(r100), 6), "sha256": hashlib.sha256(canon).hexdigest()}))


if __name__ == "__main__":
    main()
