"""Round RV1: delete a deterministic 40 percent of NQ rows (ids with id % 5 in {0, 1}).

Usage: uv run --with numpy python -I delete.py --base-url URL [--namespace nq] [--rows 2681468]
Rows are the corpus row numbers (`id` is an integer). Batches of 5,000 ids, four in flight.
"""

import argparse
import http.client
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse


def post(base, path, body):
    u = urlparse(base)
    delay = 0.25
    while True:
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
        try:
            conn.request("POST", path, body, {"Content-Type": "application/json"})
            r = conn.getresponse()
            data = r.read()
        except (OSError, http.client.HTTPException):
            time.sleep(delay)
            delay = min(10, delay * 1.5)
            continue
        finally:
            conn.close()
        if r.status == 429 or r.status >= 500:
            time.sleep(delay)
            delay = min(10, delay * 1.5)
            continue
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:500]!r}")
        return json.loads(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:18100")
    p.add_argument("--namespace", default="nq")
    p.add_argument("--rows", type=int, default=2_681_468)
    p.add_argument("--modulus", type=int, default=5)
    p.add_argument("--dead", type=int, default=2, help="delete ids with id %% modulus < dead")
    p.add_argument("--single", action="store_true", help="send every id in one request, so one write group holds the whole delete")
    a = p.parse_args()
    ids = [i for i in range(a.rows) if i % a.modulus < a.dead]
    path = f"/v2/namespaces/{a.namespace}"
    t0 = time.time()
    step = len(ids) if a.single else 5000
    with ThreadPoolExecutor(4) as pool:
        futures = [
            pool.submit(post, a.base_url, path, json.dumps({"deletes": ids[i : i + step]}).encode())
            for i in range(0, len(ids), step)
        ]
        for f in futures:
            f.result()
    print(json.dumps({"deleted": len(ids), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
