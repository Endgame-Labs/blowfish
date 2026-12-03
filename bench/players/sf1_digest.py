"""Round SF1: a digest of every answer to the NQ queries, so two server builds can be compared byte for byte.

Usage: python -I sf1_digest.py DATA_DIR --base-url URL --namespace nq --consistency eventual|strong
Sends every query in DATA_DIR/queries.npy (top_k 10, include_attributes ["id"]) at one client and prints the SHA-256 of the
concatenated (ID, $dist) rows. The performance block is left out because its timings differ on every call.
"""
import argparse, hashlib, http.client, json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("data", type=Path)
p.add_argument("--base-url", default="http://127.0.0.1:18100")
p.add_argument("--namespace", default="nq")
p.add_argument("--consistency", default="eventual")
p.add_argument("--include", default="id", help="id (the include_attributes list [\"id\"]), none, or empty ([])")
p.add_argument("--general", action="store_true", help="add a field the typed path declines, so the general path answers (same rows)")
a = p.parse_args()
u = urlparse(a.base_url)
conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
queries = np.load(a.data / "queries.npy")
digest = hashlib.sha256()
for q in queries:
    b = {"rank_by": ["vector", "ANN", [float(x) for x in q]], "top_k": 10, "consistency": {"level": a.consistency}}
    if a.general:
        b["distance_metric"] = "cosine_distance"
    if a.include == "id":
        b["include_attributes"] = ["id"]
    elif a.include == "empty":
        b["include_attributes"] = []
    conn.request("POST", f"/v2/namespaces/{a.namespace}/query", json.dumps(b), {"content-type": "application/json"})
    r = conn.getresponse()
    body = r.read()
    assert r.status == 200, (r.status, body[:200])
    digest.update(json.dumps(json.loads(body)["rows"], sort_keys=True).encode())
print(json.dumps({"general": a.general, "queries": len(queries), "consistency": a.consistency, "sha256": digest.hexdigest()}))
