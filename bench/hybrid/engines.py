"""Engine adapters. An adapter turns (shape, query index, limit, hydrate) into a prepared request (encoded before the
clock starts) and gives each client process its own connection that runs a prepared request and returns result ids.

Shapes: bm25 (title and text), vector, hybrid (BM25 and vector, 50 candidates each, RRF k=60), boost (BM25 plus
BOOST_W * popularity). `hydrate` asks for title and text as well as the id.
"""

import http.client
import json
import os
from urllib.parse import urlparse

from common import BOOST_W, HYBRID_LEG, RRF_K

EVENTUAL = os.environ.get("HYB_CONSISTENCY") == "eventual"  # blowfish and turbopuffer; the default is strong

SHAPES = ["bm25", "vector", "hybrid", "boost"]


class HttpClient:
    def __init__(self, url, headers):
        u = urlparse(url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        self.conn = cls(u.hostname, u.port, timeout=600)
        self.headers = headers
        self.server_ms = None

    def post(self, path, body: bytes):
        for attempt in (0, 1):
            try:
                self.conn.request("POST", path, body, self.headers)
                r = self.conn.getresponse()
                data = r.read()
                break
            except (OSError, http.client.HTTPException):
                if attempt:
                    raise
                self.conn.close()
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:300]!r}")
        return data


class Turbopuffer:
    """blowfish and hosted turbopuffer: the same request (`multi_query` plus `rerank_by` RRF for hybrid)."""

    def __init__(self, data, url, ns, api_key=None, **_):
        self.data, self.url, self.ns = data, url, ns
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.path = f"/v2/namespaces/{ns}/query"
        self.threads = False

    def _bm25(self, t):
        return ["Sum", [["title", "BM25", t], ["text", "BM25", t]]]

    def _single(self, shape, i, k, hydrate):
        t, v = self.data.qtext[i], self.data.q[i].tolist()
        if shape == "bm25":
            rank = self._bm25(t)
        elif shape == "vector":
            rank = ["vector", "ANN", v]
        else:  # boost
            rank = ["Sum", [self._bm25(t), ["Product", BOOST_W, ["Attribute", "popularity"]]]]
        q = {"rank_by": rank, "limit": k, "include_attributes": ["title", "text"] if hydrate else ["id"]}
        return q

    def prepare(self, shape, i, k, hydrate, leg=HYBRID_LEG):
        if shape != "hybrid":
            q = self._single(shape, i, k, hydrate)
            if EVENTUAL:
                q["consistency"] = {"level": "eventual"}
            return (self.path, json.dumps(q).encode())
        legs = [self._single("bm25", i, leg, hydrate), self._single("vector", i, leg, hydrate)]
        body = {"queries": legs, "rerank_by": ["RRF", {"rank_constant": RRF_K}], "limit": k}
        if EVENTUAL:
            body["consistency"] = {"level": "eventual"}
        return (self.path + "?stainless_overload=multiQuery", json.dumps(body).encode())

    def client(self):
        return _TpufClient(self)


class _TpufClient(HttpClient):
    def __init__(self, e):
        super().__init__(e.url, e.headers)

    def run(self, prepared):
        path, body = prepared
        d = json.loads(self.post(path, body))
        rows = d["results"][0]["rows"] if "results" in d else d["rows"]
        perf = d.get("performance") or (d["results"][0].get("performance") if "results" in d else None) or {}
        self.server_ms = perf.get("server_total_ms")
        return [int(r["id"]) for r in rows]


class OpenSearch:
    """OpenSearch 3.x: BM25 `multi_match` most_fields, k-NN (Faiss HNSW), the `hybrid` query with a score-ranker RRF
    search pipeline, and `function_score` for the boost."""

    def __init__(self, data, url, ns, **_):
        self.data, self.url, self.ns = data, url, ns
        self.headers = {"Content-Type": "application/json"}
        self.threads = False

    def prepare(self, shape, i, k, hydrate, leg=HYBRID_LEG):
        t, v = self.data.qtext[i], self.data.q[i].tolist()
        text = {"multi_match": {"query": t, "fields": ["title", "text"], "type": "most_fields"}}
        knn = {"knn": {"vector": {"vector": v, "k": max(k, 100) if shape == "vector" else leg}}}
        src = ["title", "text"] if hydrate else False
        path = f"/{self.ns}/_search"
        if shape == "bm25":
            q = text
        elif shape == "vector":
            q = {"knn": {"vector": {"vector": v, "k": max(k, 100)}}}
        elif shape == "boost":
            q = {"function_score": {"query": text, "boost_mode": "sum",
                                    "field_value_factor": {"field": "popularity", "factor": BOOST_W, "missing": 0}}}
        else:
            q = {"hybrid": {"queries": [text, {"knn": {"vector": {"vector": v, "k": leg}}}], "pagination_depth": leg}}
            path += "?search_pipeline=rrf"
        body = {"size": k, "query": q, "_source": src, "track_total_hits": False}
        if shape == "vector":
            body["size"] = k
        return (path, json.dumps(body).encode())

    def client(self):
        return _OsClient(self)


class _OsClient(HttpClient):
    def __init__(self, e):
        super().__init__(e.url, e.headers)

    def run(self, prepared):
        path, body = prepared
        d = json.loads(self.post(path, body))
        self.server_ms = d.get("took")
        return [int(h["_id"]) for h in d["hits"]["hits"]]


def make(name, data, **kw):
    if name in ("blowfish", "turbopuffer"):
        return Turbopuffer(data, **kw)
    if name == "opensearch":
        return OpenSearch(data, **kw)
    if name == "qdrant":
        from engines_qdrant import Qdrant
        return Qdrant(data, **kw)
    if name == "lancedb":
        from engines_lance import Lance
        return Lance(data, **kw)
    if name == "paradedb":
        from engines_paradedb import ParadeDB
        return ParadeDB(data, **kw)
    raise SystemExit(f"unknown engine {name}")
