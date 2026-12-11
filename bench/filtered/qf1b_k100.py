"""Round QF1b: recall@K (default 100) of filtered queries, against an exact brute-force truth, for the arm named in
/tmp/qf1_arm on the measurement build (one server, so one graph). Usage: qf1b_k100.py DATA --url U [--k 100] [--n 200]
Prints one JSON line per filter."""
import argparse, http.client, json, sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

import engines

p = argparse.ArgumentParser()
p.add_argument("data", type=Path); p.add_argument("--url", required=True); p.add_argument("--arm", default="")
p.add_argument("--k", type=int, default=100); p.add_argument("--n", type=int, default=200)
p.add_argument("--namespace", default="nb1")
a = p.parse_args()
corpus = np.load(a.data / "corpus.f16", mmap_mode="r")
attrs = np.load(a.data / "attrs.npz")
q = np.load(a.data / "queries.npy")[:: 500 // a.n][: a.n]
qn = q / np.linalg.norm(q, axis=1, keepdims=True)
masks = {"bucket_lt50": attrs["bucket"] < 50, "bucket_lt10": attrs["bucket"] < 10, "lang_de": attrs["lang"] == 1,
         "len50": attrs["len_bucket"] < 50}
scores = np.empty((len(q), len(corpus)), np.float32)
for s in range(0, len(corpus), 50_000):
    blk = np.asarray(corpus[s : s + 50_000], dtype=np.float32)
    blk /= np.linalg.norm(blk, axis=1, keepdims=True)
    scores[:, s : s + len(blk)] = qn @ blk.T
u = urlparse(a.url)
conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
for f, m in masks.items():
    s = np.where(m[None, :], scores, -9.0)
    truth = np.argpartition(-s, a.k, axis=1)[:, : a.k]
    hit = 0
    for i, v in enumerate(q):
        body = {"rank_by": ["vector", "ANN", [float(x) for x in v]], "top_k": a.k, "include_attributes": ["id"],
                "filters": engines.TPUF[f], "consistency": {"level": "eventual"}}
        conn.request("POST", f"/v2/namespaces/{a.namespace}/query", json.dumps(body), {"content-type": "application/json"})
        r = conn.getresponse(); d = json.loads(r.read()); assert r.status == 200, d
        hit += len({int(x["id"]) for x in d["rows"]} & set(truth[i].tolist()))
    print(json.dumps({"arm": a.arm, "filter": f, "k": a.k, "queries": len(q), f"recall{a.k}": round(hit / (a.k * len(q)), 4)}), flush=True)
