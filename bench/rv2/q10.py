"""Round RV2: 10M queries against a running server, from the scale oracle's 200 held-out queries.

Usage: uv run --with numpy python -I q10.py ORACLE.npz --out FILE.json [--base-url URL] [--namespace wikipedia-10m]
                                          [--passes N] [--cold]
Top 10 ids, one client, keep-alive. Warm: one untimed pass, then N timed passes (default 3). Cold: one timed
pass over a freshly started server (the caller drops the page caches first). Prints recall@10 against the
oracle's exact top 10 (`ann_ids`), p50/p90/p99 in ms over the timed queries, and the SHA-256 of the ordered ids.
"""

import argparse
import hashlib
import http.client
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("oracle", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:18100")
    p.add_argument("--namespace", default="wikipedia-10m")
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--cold", action="store_true")
    a = p.parse_args()
    z = np.load(a.oracle)
    q, truth = z["vector"].astype(np.float32), z["ann_ids"]
    u = urlparse(a.base_url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)

    def run(i):
        body = json.dumps({"rank_by": ["vector", "ANN", q[i].tolist()], "top_k": 10, "include_attributes": ["id"]})
        t0 = time.perf_counter()
        conn.request("POST", f"/v2/namespaces/{a.namespace}/query", body, {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        dt = (time.perf_counter() - t0) * 1000
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:300]!r}")
        return [row["id"] for row in json.loads(data)["rows"]], dt

    if not a.cold:
        for i in range(len(q)):
            run(i)
    times, got = [], None
    for _ in range(1 if a.cold else a.passes):
        got = []
        for i in range(len(q)):
            ids, dt = run(i)
            got.append(ids)
            times.append(dt)
    recall = float(np.mean([len(set(got[i][:10]) & set(truth[i].tolist())) / 10 for i in range(len(q))]))
    t = np.array(times)
    out = {
        "mode": "cold" if a.cold else "warm", "queries": len(t), "recall10": round(recall, 4),
        "p50": round(float(np.percentile(t, 50)), 2), "p90": round(float(np.percentile(t, 90)), 2),
        "p99": round(float(np.percentile(t, 99)), 2), "mean": round(float(t.mean()), 2),
        "sha256": hashlib.sha256(json.dumps(got).encode()).hexdigest()[:16],
    }
    a.out.write_text(json.dumps(out))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
