"""Engine adapters for NB1 (filtered vector search): query side, one class per engine.

An adapter is built per client (process or thread). `prep(vec, fname)` encodes a request before the clock starts,
and `run(req)` sends it and returns result row ids (best first). `knob` is the engine's speed/recall setting.
"""

import http.client
import json
import os
import ssl
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

DIM = 1024
LANGS = ["en", "de", "fr", "es", "ru"]
FILTERS = ["len50", "lang_de", "bucket_lt50", "bucket_lt10", "bucket_eq7", "de_bucket_lt50"]
NS_DEFAULT = "nb1"
# Hosted turbopuffer: the regional endpoint with TURBOPUFFER_API_KEY, or pass --url (for example an authenticating proxy).
TPUF_URL = os.environ.get("TURBOPUFFER_URL", "https://gcp-us-central1.turbopuffer.com")


def tpuf_headers():
    return {"Authorization": f"Bearer {os.environ['TURBOPUFFER_API_KEY']}"}

# turbopuffer-style filters (blowfish and turbopuffer)
TPUF = {
    "all": None,  # no filter (Round F2); not in FILTERS, ask for it with `--filters all`
    "len50": ["len_bucket", "Lt", 50],
    "lang_de": ["lang", "Eq", "de"],
    "bucket_lt50": ["bucket", "Lt", 50],
    "bucket_lt10": ["bucket", "Lt", 10],
    "bucket_eq7": ["bucket", "Eq", 7],
    "de_bucket_lt50": ["And", [["lang", "Eq", "de"], ["bucket", "Lt", 50]]],
}
# SQL where clauses (ParadeDB) and LanceDB filters
SQL = {
    "len50": "len_bucket < 50",
    "lang_de": "lang = 'de'",
    "bucket_lt50": "bucket < 50",
    "bucket_lt10": "bucket < 10",
    "bucket_eq7": "bucket = 7",
    "de_bucket_lt50": "lang = 'de' AND bucket < 50",
}
QDRANT = {
    "len50": {"must": [{"key": "len_bucket", "range": {"lt": 50}}]},
    "lang_de": {"must": [{"key": "lang", "match": {"value": "de"}}]},
    "bucket_lt50": {"must": [{"key": "bucket", "range": {"lt": 50}}]},
    "bucket_lt10": {"must": [{"key": "bucket", "range": {"lt": 10}}]},
    "bucket_eq7": {"must": [{"key": "bucket", "match": {"value": 7}}]},
    "de_bucket_lt50": {"must": [{"key": "lang", "match": {"value": "de"}}, {"key": "bucket", "range": {"lt": 50}}]},
}
OPENSEARCH = {
    "len50": {"range": {"len_bucket": {"lt": 50}}},
    "lang_de": {"term": {"lang": "de"}},
    "bucket_lt50": {"range": {"bucket": {"lt": 50}}},
    "bucket_lt10": {"range": {"bucket": {"lt": 10}}},
    "bucket_eq7": {"term": {"bucket": 7}},
    "de_bucket_lt50": {"bool": {"filter": [{"term": {"lang": "de"}}, {"range": {"bucket": {"lt": 50}}}]}},
}
S3V = {
    "len50": {"len_bucket": {"$lt": 50}},
    "lang_de": {"lang": {"$eq": "de"}},
    "bucket_lt50": {"bucket": {"$lt": 50}},
    "bucket_lt10": {"bucket": {"$lt": 10}},
    "bucket_eq7": {"bucket": {"$eq": 7}},
    "de_bucket_lt50": {"$and": [{"lang": {"$eq": "de"}}, {"bucket": {"$lt": 50}}]},
}


def attrs(data: Path):
    z = np.load(data / "attrs.npz")
    return {k: z[k] for k in z.files}


class Http:
    """One keep-alive JSON connection."""

    def __init__(self, base: str, headers=None, timeout=600):
        u = urlparse(base)
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.prefix = u.path.rstrip("/")
        if u.scheme == "https":
            self.conn = http.client.HTTPSConnection(u.hostname, u.port, timeout=timeout, context=ssl.create_default_context())
        else:
            self.conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)

    def call(self, method, path, body=None):
        for attempt in range(3):
            try:
                self.conn.request(method, self.prefix + path, body, self.headers)
                r = self.conn.getresponse()
                data = r.read()
                break
            except (OSError, http.client.HTTPException):
                self.conn.close()
                if attempt == 2:
                    raise
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {data[:300]!r}")
        return data


class Engine:
    name = ""
    inproc = False  # LanceDB runs inside the measuring process, so its clients are threads
    server_ms = None  # the engine's own timing for the last request, when it reports one
    knob = None

    def set_knob(self, knob):
        self.knob = knob

    def close(self):
        pass


class Blowfish(Engine):
    """blowfish and turbopuffer share the wire API. Knob: none (blowfish's nprobe is a server setting)."""

    name = "blowfish"

    def __init__(self, url, ns=NS_DEFAULT, headers=None):
        self.h, self.path = Http(url, headers), f"/v2/namespaces/{ns}/query"

    def prep(self, vec, fname):
        # NB1_INCLUDE: a JSON list of attributes to return (Round SF2); the default is the IDs alone.
        include = json.loads(os.environ.get("NB1_INCLUDE", '["id"]'))
        body = {"rank_by": ["vector", "ANN", [float(x) for x in vec]], "top_k": 10, "include_attributes": include}
        if TPUF[fname] is not None:
            body["filters"] = TPUF[fname]
        if os.environ.get("NB1_CONSISTENCY") == "eventual":  # a diagnostic arm; the main tables use the default (strong)
            body["consistency"] = {"level": "eventual"}
        return json.dumps(body).encode()

    def run(self, req):
        d = json.loads(self.h.call("POST", self.path, req))
        self.server_ms = (d.get("performance") or {}).get("server_total_ms")
        return [int(r["id"]) for r in d["rows"]]


class Turbopuffer(Blowfish):
    name = "turbopuffer"

    def __init__(self, url, ns="blowfish-oracle-nb1-1m"):
        super().__init__(url or TPUF_URL, ns, tpuf_headers() if not url else None)


class Qdrant(Engine):
    name = "qdrant"

    def __init__(self, url, collection="nb1"):
        self.h, self.path, self.knob = Http(url), f"/collections/{collection}/points/search", 64

    def prep(self, vec, fname):
        return json.dumps(
            {"vector": [float(x) for x in vec], "limit": 10, "filter": QDRANT[fname],
             "params": {"hnsw_ef": int(self.knob)}, "with_payload": False}
        ).encode()

    def run(self, req):
        d = json.loads(self.h.call("POST", self.path, req))
        self.server_ms = d.get("time", 0) * 1000
        return [int(r["id"]) for r in d["result"]]


class OpenSearch(Engine):
    """Faiss HNSW (fp16 scalar quantization) with the engine's efficient filtering inside the knn clause. Knob: ef_search."""

    name = "opensearch"

    def __init__(self, url, index="nb1"):
        self.h, self.path, self.knob = Http(url), f"/{index}/_search", 100

    def prep(self, vec, fname):
        return json.dumps(
            {"size": 10, "_source": False, "query": {"knn": {"emb": {
                "vector": [float(x) for x in vec], "k": 10, "filter": OPENSEARCH[fname],
                "method_parameters": {"ef_search": int(self.knob)}}}}}
        ).encode()

    def run(self, req):
        d = json.loads(self.h.call("POST", self.path, req))
        self.server_ms = d.get("took")
        return [int(r["_id"]) for r in d["hits"]["hits"]]


class ParadeDB(Engine):
    """Postgres with pgvector: halfvec HNSW, btree indexes, hnsw.iterative_scan = relaxed_order.
    Knob: (ef_search, max_scan_tuples)."""

    name = "paradedb"

    def __init__(self, dsn):
        import psycopg

        self.conn = psycopg.connect(dsn, autocommit=True)
        self.knob = (100, 20000)
        self._set = None

    def _apply(self):
        if self._set != self.knob:
            ef, mst = self.knob
            for s in ("SET hnsw.iterative_scan = relaxed_order", f"SET hnsw.ef_search = {int(ef)}",
                      f"SET hnsw.max_scan_tuples = {int(mst)}", "SET max_parallel_workers_per_gather = 0"):
                self.conn.execute(s)
            self._set = self.knob

    def prep(self, vec, fname):
        return ("[" + ",".join(f"{float(x):.6g}" for x in vec) + "]",
                f"SELECT id FROM docs WHERE {SQL[fname]} ORDER BY emb <=> %s::halfvec LIMIT 10")

    def run(self, req):
        self._apply()
        v, sql = req
        return [r[0] for r in self.conn.execute(sql, (v,)).fetchall()]


class Lance(Engine):
    """LanceDB in-process: IVF-PQ with scalar indexes, prefilter. Knob: (nprobes, refine_factor)."""

    name = "lancedb"
    inproc = True

    def __init__(self, uri, table="nb1"):
        import lancedb

        self.tbl = lancedb.connect(uri).open_table(table)
        self.knob = (50, 10)

    def prep(self, vec, fname):
        return (np.asarray(vec, dtype=np.float32), fname)

    def run(self, req):
        v, fname = req
        n, r = self.knob
        q = (self.tbl.search(v, vector_column_name="vector").distance_type("cosine").nprobes(n)
             .refine_factor(r).where(SQL[fname], prefilter=True).limit(10).select(["id"]))
        return q.to_arrow().column("id").to_pylist()


class S3Vectors(Engine):
    """Amazon S3 Vectors QueryVectors with a metadata filter. No tuning knob."""

    name = "s3vectors"

    def __init__(self, bucket, index="nb1"):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "s3vectors"))
        import s3v

        self.c = s3v.Client(bucket, index)

    def prep(self, vec, fname):
        return {"queryVector": {"float32": [float(x) for x in vec]}, "topK": 10, "filter": S3V[fname]}

    def run(self, req):
        delay = 0.02
        for _ in range(60):  # the service answers 429 above its request limit; retry with backoff (counted in the time)
            status, out, _ = self.c.call(
                "QueryVectors", {"vectorBucketName": self.c.bucket, "indexName": self.c.index, **req})
            if status != 429:
                break
            time.sleep(delay)
            delay = min(1.0, delay * 1.5)
        if status != 200:
            raise RuntimeError(f"QueryVectors {status}: {str(out)[:300]}")
        return [int(v["key"]) for v in out["vectors"]]


def make(engine: str, a) -> Engine:
    """Build an adapter from CLI args `a` (url, namespace, dsn, uri, bucket)."""
    if engine == "blowfish":
        return Blowfish(a.url, a.namespace)
    if engine == "turbopuffer":
        return Turbopuffer(a.url, a.namespace)
    if engine == "qdrant":
        return Qdrant(a.url, a.namespace)
    if engine == "opensearch":
        return OpenSearch(a.url, a.namespace)
    if engine == "paradedb":
        return ParadeDB(a.dsn)
    if engine == "lancedb":
        return Lance(a.uri, a.namespace)
    if engine == "s3vectors":
        return S3Vectors(a.bucket, a.namespace)
    raise SystemExit(f"unknown engine {engine}")
