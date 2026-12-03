"""Qdrant 1.20: query API with `prefetch` (dense plus server-side BM25 sparse inference, `Qdrant/bm25`) and RRF fusion.

BM25 is one sparse vector over "title text" (Qdrant has no per-field BM25), tokenized and weighted by the server.
The boost shape rescoring uses the formula query over the top 100 BM25 candidates (a formula only rescores what a
prefetch returned), so it is a rerank of the BM25 head, not a full-corpus boost.
"""

import json

from common import BOOST_W, HYBRID_LEG, RRF_K
from engines import HttpClient

EF = 100


class Qdrant:
    def __init__(self, data, url, ns, **_):
        self.data, self.url, self.ns = data, url, ns
        self.headers = {"Content-Type": "application/json"}
        self.threads = False

    def prepare(self, shape, i, k, hydrate, leg=HYBRID_LEG):
        t = self.data.qtext[i]
        v = self.data.q[i].tolist()
        bm = {"text": t, "model": "Qdrant/bm25"}
        dense = {"query": v, "using": "dense", "limit": leg, "params": {"hnsw_ef": EF}}
        sparse = {"query": bm, "using": "bm25", "limit": leg}
        body = {"limit": k, "with_payload": ["title", "text"] if hydrate else False}
        if shape == "bm25":
            body.update(query=bm, using="bm25")
        elif shape == "vector":
            body.update(query=v, using="dense", params={"hnsw_ef": max(EF, k)})
        elif shape == "hybrid":
            body.update(prefetch=[sparse, dense], query={"rrf": {"k": RRF_K}})
        else:
            body.update(
                prefetch=[{"query": bm, "using": "bm25", "limit": 100}],
                query={"formula": {"sum": ["$score", {"mult": [BOOST_W, "popularity"]}]}},
            )
        return json.dumps(body).encode()

    def client(self):
        return _Client(self)


class _Client(HttpClient):
    def __init__(self, e):
        super().__init__(e.url, e.headers)
        self.path = f"/collections/{e.ns}/points/query"

    def run(self, prepared):
        d = json.loads(self.post(self.path, prepared))
        self.server_ms = None
        return [int(p["id"]) for p in d["result"]["points"]]
