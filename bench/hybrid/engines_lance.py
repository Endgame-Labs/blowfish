"""LanceDB in-process (no HTTP hop; its threads share the engine's CPUs): native full-text index on title and text,
IVF-PQ vector index, and hybrid search with the RRF reranker (K=60). The hybrid query takes `limit` rows from each
leg, so a 50-candidate hybrid is run at limit 50 and cut to the requested limit. No numeric boost: not supported."""

import os

from common import HYBRID_LEG, RRF_K


class Lance:
    def __init__(self, data, url, ns="nq", **o):
        import lancedb

        self.data = data
        self.tbl = lancedb.connect(url).open_table(ns)
        self.probes = int(o.get("probes", 40))
        self.refine = int(o.get("refine", 10))
        self.threads = True

    def prepare(self, shape, i, k, hydrate, leg=HYBRID_LEG):
        if shape == "boost":
            raise NotImplementedError("LanceDB has no numeric boost")
        return (shape, self.data.qtext[i], self.data.q[i], k, hydrate, leg)

    def client(self):
        return self

    server_ms = None

    def run(self, prepared):
        from lancedb.rerankers import RRFReranker

        shape, t, v, k, hydrate, leg = prepared
        cols = ["id", "title", "text"] if hydrate else ["id"]
        tb = self.tbl
        if shape == "vector":
            q = tb.search(v, vector_column_name="vector").distance_type("cosine").nprobes(self.probes).refine_factor(self.refine).limit(k)
        elif shape == "bm25":
            q = tb.search(t, query_type="fts", fts_columns=["title", "text"]).limit(k)
        else:
            q = (tb.search(query_type="hybrid", vector_column_name="vector", fts_columns=["title", "text"])
                 .vector(v).text(t).distance_type("cosine").nprobes(self.probes).refine_factor(self.refine)
                 .rerank(RRFReranker(K=RRF_K)).limit(leg))
        return q.select(cols).to_arrow().column("id").to_pylist()[:k]
