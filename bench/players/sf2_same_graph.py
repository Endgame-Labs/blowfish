"""Round SF2 control: on ONE server (so one graph), every request answered twice, by the typed path and by the general path
(a `distance_metric` field makes the typed path decline), and the rows compared byte for byte.

Usage: python sf2_same_graph.py nq|nb1 DATA_DIR --url URL [--n 200]
Prints, per shape and consistency, the number of queries, the number whose row bytes differ, and the SHA-256 of the typed rows.
The `performance` block is left out of the comparison (its timings differ on every call); the rows are the response up to it.
"""
import argparse, hashlib, http.client, json, sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("kind", choices=["nq", "nb1"])
p.add_argument("data", type=Path)
p.add_argument("--url", required=True)
p.add_argument("--n", type=int, default=200)
a = p.parse_args()
u = urlparse(a.url)
conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
queries = np.load(a.data / "queries.npy")[: a.n]
if a.kind == "nq":
    ns, shapes = "nq", [(inc, None) for inc in (["id"], ["title"], ["title", "text"])]
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "filtered"))
    import engines
    ns = "nb1"
    shapes = [(inc, f) for inc in (["id"], ["lang"], ["bucket", "lang"]) for f in ("bucket_lt50", "lang_de", "len50", "bucket_lt10", "all")]


def rows_of(body):
    return body[: body.index(b'],"performance"')]


bad = 0
for include, fname in shapes:
    for consistency in ("eventual", "strong"):
        differ, digest = 0, hashlib.sha256()
        for q in queries:
            b = {"rank_by": ["vector", "ANN", [float(x) for x in q]], "top_k": 10, "include_attributes": include,
                 "consistency": {"level": consistency}}
            if fname and fname != "all":
                b["filters"] = engines.TPUF[fname]
            got = []
            for general in (False, True):
                if general:
                    b["distance_metric"] = "cosine_distance"
                conn.request("POST", f"/v2/namespaces/{ns}/query", json.dumps(b), {"content-type": "application/json"})
                r = conn.getresponse()
                body = r.read()
                assert r.status == 200, (r.status, body[:200])
                got.append(rows_of(body))
            differ += got[0] != got[1]
            digest.update(got[0])
        bad += differ
        print(json.dumps({"kind": a.kind, "include": include, "filter": fname, "consistency": consistency, "queries": len(queries),
                          "differ": differ, "sha256": digest.hexdigest()[:16]}), flush=True)
print("IDENTICAL" if bad == 0 else f"DIFFERENT: {bad}")
