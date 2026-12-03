"""Engine adapters for the NB3 tenant benchmark.

Every adapter has: `bm25` (bool), `setup()`, `settle()`, `create_fill(name, base_id, vecs_f16, texts)`,
`query(name, qvec, qtext, kind, k) -> (client_ms, server_ms or None)` (kind `vec` or `bm25`),
`query_ids(name, qvec, k) -> (ids, ms)`, and `delete(name)`.
Document ids are `base_id + i`, the global row number.
"""
import base64
import http.client
import json
import threading
import time
from urllib.parse import urlparse

import numpy as np

SCHEMA = {
    "vector": {"type": "[1024]f16", "ann": {"distance_metric": "cosine_distance"}},
    "text": {"type": "string", "full_text_search": True},
}


class HttpEngine:
    """blowfish or turbopuffer: one namespace per tenant, over the turbopuffer wire protocol."""

    bm25 = True

    def __init__(self, url, key="", metrics="", settle_cap=2400):
        self.settle_cap = settle_cap
        self.metrics = metrics
        self.u = urlparse(url)
        self.key = key
        self.local = threading.local()

    def _conn(self):
        c = getattr(self.local, "c", None)
        if c is None:
            cls = http.client.HTTPSConnection if self.u.scheme == "https" else http.client.HTTPConnection
            c = self.local.c = cls(self.u.hostname, self.u.port, timeout=600)
        return c

    def _req(self, method, path, body=None, retries=8):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        delay = 0.5
        for attempt in range(retries + 1):
            c = self._conn()
            try:
                c.request(method, path, body, h)
                r = c.getresponse()
                data = r.read()
            except (OSError, http.client.HTTPException) as e:
                c.close()
                self.local.c = None
                if attempt == retries:
                    raise RuntimeError(f"transport: {e}") from e
                time.sleep(delay)
                delay = min(10, delay * 2)
                continue
            if r.status in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(delay)
                delay = min(10, delay * 2)
                continue
            if r.status != 200:
                raise RuntimeError(f"{r.status}: {data[:300]!r}")
            return json.loads(data)

    def setup(self):
        pass

    def settle(self):
        cap_s = self.settle_cap
        """blowfish only (--opt metrics=URL): wait until segment building is idle for 60 s."""
        if not self.metrics:
            return None
        import re
        import urllib.request

        def read():
            t = urllib.request.urlopen(self.metrics, timeout=30).read().decode()
            g = lambda n: sum(float(m) for m in re.findall(rf"^{n}(?:{{[^}}]*}})? ([0-9.e+]+)$", t, re.M))
            return g("blowfish_segment_build_rows_total"), g("blowfish_recluster_running")

        t0 = time.monotonic()
        last, still = None, 0
        while time.monotonic() - t0 < cap_s:
            rows, running = read()
            still = still + 1 if (rows == last and running == 0) else 0
            last = rows
            if still >= 6:
                break
            time.sleep(10)
        return {"settle_s": round(time.monotonic() - t0), "segment_rows_built": last}

    def create_fill(self, name, base_id, vecs, texts, batch=1000):
        v32 = np.asarray(vecs, dtype="<f4")
        for s in range(0, len(v32), batch):
            n = min(batch, len(v32) - s)
            cols = {"id": list(range(base_id + s, base_id + s + n)),
                    "vector": [base64.b64encode(x.tobytes()).decode() for x in v32[s : s + n]],
                    "text": texts[s : s + n]}
            body = {"upsert_columns": cols}
            if s == 0:
                body["schema"] = SCHEMA
                body["distance_metric"] = "cosine_distance"
            self._req("POST", f"/v2/namespaces/{name}", json.dumps(body).encode())

    def _body(self, qvec, qtext, kind, k):
        if kind == "bm25":
            rb = ["text", "BM25", qtext]
        else:
            rb = ["vector", "ANN", [float(x) for x in qvec]]
        return json.dumps({"rank_by": rb, "top_k": k, "include_attributes": ["id"]}).encode()

    def query(self, name, qvec, qtext, kind, k):
        b = self._body(qvec, qtext, kind, k)
        t = time.perf_counter()
        r = self._req("POST", f"/v2/namespaces/{name}/query", b, retries=2)
        ms = (time.perf_counter() - t) * 1000
        return ms, (r.get("performance") or {}).get("server_total_ms")

    def query_ids(self, name, qvec, k):
        b = self._body(qvec, "", "vec", k)
        t = time.perf_counter()
        r = self._req("POST", f"/v2/namespaces/{name}/query", b, retries=2)
        return [x["id"] for x in r["rows"]], (time.perf_counter() - t) * 1000

    def delete(self, name):
        self._req("DELETE", f"/v2/namespaces/{name}")


class _Rest:
    """A thread-local requests session with retries on 429 and 5xx."""

    def __init__(self, base):
        import requests

        self.base = base.rstrip("/")
        self.local = threading.local()
        self.requests = requests

    def call(self, method, path, body=None, ok=(200,), retries=6):
        s = getattr(self.local, "s", None)
        if s is None:
            s = self.local.s = self.requests.Session()
        delay = 0.5
        for attempt in range(retries + 1):
            try:
                r = s.request(method, self.base + path, data=body, headers={"Content-Type": "application/json"}, timeout=900)
            except self.requests.RequestException as e:
                if attempt == retries:
                    raise RuntimeError(f"transport: {e}") from e
                time.sleep(delay)
                delay = min(10, delay * 2)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(delay)
                delay = min(10, delay * 2)
                continue
            if r.status_code not in ok:
                raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
            return r.json() if r.content else {}


class QdrantEngine:
    """Qdrant, one collection per tenant (HNSW m 16, ef_construct 100, f16 vectors in RAM). No BM25."""

    bm25 = False

    def __init__(self, a):
        self.rest = _Rest(a.url)
        self.ef = int(a.opts.get("ef", 64))

    def setup(self):
        pass

    def settle(self):
        pass

    def create_fill(self, name, base_id, vecs, texts, batch=500):
        cfg = {"vectors": {"size": 1024, "distance": "Cosine", "datatype": "float16"},
               "hnsw_config": {"m": 16, "ef_construct": 100}}
        self.rest.call("PUT", f"/collections/{name}", json.dumps(cfg).encode())
        v = np.asarray(vecs, dtype=np.float32)
        for s in range(0, len(v), batch):
            n = min(batch, len(v) - s)
            pts = [{"id": base_id + s + i, "vector": v[s + i].tolist()} for i in range(n)]
            self.rest.call("PUT", f"/collections/{name}/points?wait=true", json.dumps({"points": pts}).encode())

    def _q(self, name, qvec, k):
        body = json.dumps({"vector": [float(x) for x in qvec], "limit": k, "params": {"hnsw_ef": self.ef}}).encode()
        return body

    def query(self, name, qvec, qtext, kind, k):
        b = self._q(name, qvec, k)
        t = time.perf_counter()
        r = self.rest.call("POST", f"/collections/{name}/points/search", b, retries=2)
        return (time.perf_counter() - t) * 1000, (r.get("time") or 0) * 1000

    def query_ids(self, name, qvec, k):
        b = self._q(name, qvec, k)
        t = time.perf_counter()
        r = self.rest.call("POST", f"/collections/{name}/points/search", b, retries=2)
        return [x["id"] for x in r["result"]], (time.perf_counter() - t) * 1000

    def delete(self, name):
        self.rest.call("DELETE", f"/collections/{name}")


class QdrantSingleEngine(QdrantEngine):
    """Qdrant's recommended model: one collection, a `tenant_id` payload index with is_tenant, and per-tenant
    HNSW graphs only (payload_m 16, m 0). No BM25."""

    COLL = "tenants"

    def setup(self):
        cfg = {"vectors": {"size": 1024, "distance": "Cosine", "datatype": "float16"},
               "hnsw_config": {"m": 0, "payload_m": 16, "ef_construct": 100}}
        self.rest.call("PUT", f"/collections/{self.COLL}", json.dumps(cfg).encode(), ok=(200, 409))
        idx = {"field_name": "tenant_id", "field_schema": {"type": "keyword", "is_tenant": True}}
        self.rest.call("PUT", f"/collections/{self.COLL}/index?wait=true", json.dumps(idx).encode())

    def create_fill(self, name, base_id, vecs, texts, batch=500):
        v = np.asarray(vecs, dtype=np.float32)
        for s in range(0, len(v), batch):
            n = min(batch, len(v) - s)
            pts = [{"id": base_id + s + i, "vector": v[s + i].tolist(), "payload": {"tenant_id": name}} for i in range(n)]
            self.rest.call("PUT", f"/collections/{self.COLL}/points?wait=true", json.dumps({"points": pts}).encode())

    def _q(self, name, qvec, k):
        return json.dumps({"vector": [float(x) for x in qvec], "limit": k, "params": {"hnsw_ef": self.ef},
                           "filter": {"must": [{"key": "tenant_id", "match": {"value": name}}]}}).encode()

    def query(self, name, qvec, qtext, kind, k):
        b = self._q(name, qvec, k)
        t = time.perf_counter()
        r = self.rest.call("POST", f"/collections/{self.COLL}/points/search", b, retries=2)
        return (time.perf_counter() - t) * 1000, (r.get("time") or 0) * 1000

    def query_ids(self, name, qvec, k):
        b = self._q(name, qvec, k)
        t = time.perf_counter()
        r = self.rest.call("POST", f"/collections/{self.COLL}/points/search", b, retries=2)
        return [x["id"] for x in r["result"]], (time.perf_counter() - t) * 1000

    def delete(self, name):
        body = {"filter": {"must": [{"key": "tenant_id", "match": {"value": name}}]}}
        self.rest.call("POST", f"/collections/{self.COLL}/points/delete?wait=true", json.dumps(body).encode())


class LanceEngine:
    """LanceDB in-process: one table per tenant, a native full-text index on `text`, and no ANN index (every table is
    far below the size where an IVF index pays off, so vector search is an exact flat scan). `--url` is the
    database URI: a local directory or `s3://bucket/prefix`."""

    bm25 = True
    inproc = True

    def __init__(self, a):
        import lancedb

        self.uri = a.url
        self.db = lancedb.connect(self.uri)
        self.tables = {}
        self.lock = threading.Lock()

    def setup(self):
        pass

    def settle(self):
        pass

    def create_fill(self, name, base_id, vecs, texts):
        import pyarrow as pa

        n = len(vecs)
        flat = pa.array(np.asarray(vecs, dtype=np.float16).reshape(-1), type=pa.float16())
        vec = pa.FixedSizeListArray.from_arrays(flat, 1024)
        tbl = pa.table({"id": pa.array(range(base_id, base_id + n), type=pa.int64()), "vector": vec,
                        "text": pa.array(texts)})
        t = self.db.create_table(name, data=tbl)
        t.create_fts_index("text", replace=True)
        with self.lock:
            self.tables[name] = t

    def _t(self, name):
        t = self.tables.get(name)
        if t is None:
            t = self.db.open_table(name)
            self.tables[name] = t
        return t

    def query(self, name, qvec, qtext, kind, k):
        t = self._t(name)
        t0 = time.perf_counter()
        if kind == "bm25":
            t.search(qtext, query_type="fts").select(["id"]).limit(k).to_arrow()
        else:
            t.search(np.asarray(qvec, dtype=np.float32)).metric("cosine").select(["id"]).limit(k).to_arrow()
        return (time.perf_counter() - t0) * 1000, None

    def query_ids(self, name, qvec, k):
        t = self._t(name)
        t0 = time.perf_counter()
        r = t.search(np.asarray(qvec, dtype=np.float32)).metric("cosine").select(["id"]).limit(k).to_arrow()
        return r.column("id").to_pylist(), (time.perf_counter() - t0) * 1000

    def delete(self, name):
        self.tables.pop(name, None)
        self.db.drop_table(name)


class S3VectorsEngine:
    """Amazon S3 Vectors: one index per tenant in one vector bucket (`--url` is the bucket name). Vectors and
    metadata filters only: no text, so no BM25. Limits: 10,000 indexes per vector bucket."""

    bm25 = False

    def __init__(self, a):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "s3vectors"))
        import s3v

        self.s3v = s3v
        self.bucket = a.url
        self.local = threading.local()

    def _c(self):
        c = getattr(self.local, "c", None)
        if c is None:
            c = self.local.c = self.s3v.Client(self.bucket, "x")
        return c

    def setup(self):
        st, out, _ = self._c().call("CreateVectorBucket", {"vectorBucketName": self.bucket})
        if st not in (200, 409):
            raise RuntimeError(f"create bucket: {st} {out}")

    def settle(self):
        pass

    def create_fill(self, name, base_id, vecs, texts, batch=500):
        c = self._c()
        delay = 1.0
        for attempt in range(12):
            st, out, _ = c.call("CreateIndex", {"vectorBucketName": self.bucket, "indexName": name,
                                                "dataType": "float32", "dimension": 1024, "distanceMetric": "cosine"})
            if st == 200 or st not in (429, 500, 503) or attempt == 11:
                break
            time.sleep(delay)
            delay = min(20, delay * 1.7)
        if st != 200:
            raise RuntimeError(f"CreateIndex {st}: {out}")
        v = np.asarray(vecs, dtype=np.float32)
        c.index = name
        for s in range(0, len(v), batch):
            keys = [str(base_id + s + i) for i in range(min(batch, len(v) - s))]
            delay = 0.5
            for attempt in range(8):
                st, out, _ = c.put(keys, v[s : s + len(keys)])
                if st == 200:
                    break
                if st not in (429, 500, 503) or attempt == 7:
                    raise RuntimeError(f"PutVectors {st}: {str(out)[:200]}")
                time.sleep(delay)
                delay = min(10, delay * 2)

    def query(self, name, qvec, qtext, kind, k):
        c = self._c()
        c.index = name
        st, out, dt = c.query([float(x) for x in qvec], k)
        if st != 200:
            raise RuntimeError(f"{st}: {str(out)[:200]}")
        return dt * 1000, None

    def query_ids(self, name, qvec, k):
        c = self._c()
        c.index = name
        st, out, dt = c.query([float(x) for x in qvec], k)
        if st != 200:
            raise RuntimeError(f"{st}: {str(out)[:200]}")
        return [int(x["key"]) for x in out["vectors"]], dt * 1000

    def delete(self, name):
        delay = 1.0
        for attempt in range(12):
            st, out, _ = self._c().call("DeleteIndex", {"vectorBucketName": self.bucket, "indexName": name})
            if st == 200 or st == 404 or st not in (429, 500, 503) or attempt == 11:
                break
            time.sleep(delay)
            delay = min(20, delay * 1.7)
        if st not in (200, 404):
            raise RuntimeError(f"DeleteIndex {st}: {str(out)[:200]}")


class OpenSearchEngine:
    """OpenSearch 3.x, the naive model: one index per tenant (1 shard, 0 replicas, Faiss HNSW m 16 / ef_construction
    100 with fp16 scalar quantization). Needs `cluster.max_shards_per_node` raised above the tenant count."""

    bm25 = True
    SINGLE = False

    def __init__(self, a):
        self.rest = _Rest(a.url)
        self.ef = int(a.opts.get("ef", 100))
        self.shards = int(a.opts.get("shards", 6))
        self.settled = False

    def _mapping(self, shards):
        return {"settings": {"index": {"knn": True, "number_of_shards": shards, "number_of_replicas": 0,
                                       "refresh_interval": "1s", "knn.algo_param.ef_search": self.ef}},
                "mappings": {"properties": {
                    "tenant_id": {"type": "keyword"},
                    "text": {"type": "text"},
                    "vector": {"type": "knn_vector", "dimension": 1024, "data_type": "float",
                               "method": {"name": "hnsw", "engine": "faiss", "space_type": "cosinesimil",
                                          "parameters": {"m": 16, "ef_construction": 100,
                                                         "encoder": {"name": "sq", "parameters": {"bits": 16}}}}}}}}

    def setup(self):
        self.rest.call("PUT", "/_cluster/settings", json.dumps(
            {"persistent": {"cluster.max_shards_per_node": 30000}}).encode())

    def settle(self):
        self.settled = True
        self.rest.call("POST", "/_refresh")

    def _bulk(self, index, name, base_id, vecs, texts, route, batch=500):
        v = np.asarray(vecs, dtype=np.float32)
        for s in range(0, len(v), batch):
            lines = []
            for i in range(min(batch, len(v) - s)):
                meta = {"_index": index, "_id": str(base_id + s + i)}
                if route:
                    meta["routing"] = name
                lines.append(json.dumps({"index": meta}))
                lines.append(json.dumps({"tenant_id": name, "text": texts[s + i], "vector": v[s + i].tolist(),
                                         "id": base_id + s + i}))
            r = self.rest.call("POST", "/_bulk", ("\n".join(lines) + "\n").encode())
            if r.get("errors"):
                bad = next(x for x in r["items"] if "error" in x["index"])
                raise RuntimeError(f"bulk: {str(bad)[:300]}")

    def create_fill(self, name, base_id, vecs, texts):
        self.rest.call("PUT", f"/{name}", json.dumps(self._mapping(1)).encode())
        self._bulk(name, name, base_id, vecs, texts, False)
        self.rest.call("POST", f"/{name}/_refresh")

    def _body(self, name, qvec, qtext, kind, k):
        if kind == "bm25":
            return {"size": k, "_source": False, "query": {"match": {"text": qtext}}}
        return {"size": k, "_source": False, "query": {"knn": {"vector": {"vector": [float(x) for x in qvec], "k": k}}}}

    def _path(self, name):
        return f"/{name}/_search"

    def query(self, name, qvec, qtext, kind, k):
        b = json.dumps(self._body(name, qvec, qtext, kind, k)).encode()
        t = time.perf_counter()
        r = self.rest.call("POST", self._path(name), b, retries=2)
        return (time.perf_counter() - t) * 1000, r.get("took")

    def query_ids(self, name, qvec, k):
        b = json.dumps(self._body(name, qvec, "", "vec", k)).encode()
        t = time.perf_counter()
        r = self.rest.call("POST", self._path(name), b, retries=2)
        return [int(x["_id"]) for x in r["hits"]["hits"]], (time.perf_counter() - t) * 1000

    def delete(self, name):
        self.rest.call("DELETE", f"/{name}")


class OpenSearchSingleEngine(OpenSearchEngine):
    """OpenSearch's recommended multi-tenancy: one shared index, documents routed by tenant (`routing`), a
    `tenant_id` keyword filter inside the k-NN query (Faiss efficient filtering), 6 shards."""

    IDX = "tenants"

    def setup(self):
        self.rest.call("PUT", f"/{self.IDX}", json.dumps(self._mapping(self.shards)).encode())

    def create_fill(self, name, base_id, vecs, texts):
        self._bulk(self.IDX, name, base_id, vecs, texts, True)
        if self.settled:
            self.rest.call("POST", f"/{self.IDX}/_refresh")

    def _body(self, name, qvec, qtext, kind, k):
        f = {"term": {"tenant_id": name}}
        if kind == "bm25":
            return {"size": k, "_source": False,
                    "query": {"bool": {"must": {"match": {"text": qtext}}, "filter": f}}}
        return {"size": k, "_source": False,
                "query": {"knn": {"vector": {"vector": [float(x) for x in qvec], "k": k, "filter": f}}}}

    def _path(self, name):
        return f"/{self.IDX}/_search?routing={name}"

    def delete(self, name):
        body = json.dumps({"query": {"term": {"tenant_id": name}}}).encode()
        self.rest.call("POST", f"/{self.IDX}/_delete_by_query?routing={name}&refresh=true&conflicts=proceed", body)


class ParadeSingleEngine:
    """ParadeDB (Postgres with pgvector and pg_search), the recommended shared-table model: one `docs` table with a
    `tenant_id` column and btree index, a halfvec HNSW index (m 16, ef_construction 64, iterative scan
    relaxed_order), and a pg_search BM25 index. `--url` is the libpq DSN. Indexes are built in settle()."""

    bm25 = True
    SHARED = True

    def __init__(self, a):
        import psycopg

        self.psycopg = psycopg
        self.dsn = a.url
        self.local = threading.local()
        self.ef = int(a.opts.get("ef", 100))

    def _c(self):
        c = getattr(self.local, "c", None)
        if c is None:
            from pgvector.psycopg import register_vector

            c = self.local.c = self.psycopg.connect(self.dsn, autocommit=True)
            register_vector(c)
            c.execute(f"SET hnsw.ef_search = {self.ef}")
            c.execute("SET hnsw.iterative_scan = relaxed_order")
        return c

    def setup(self):
        c = self._c()
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute("CREATE EXTENSION IF NOT EXISTS pg_search")
        c.execute("DROP TABLE IF EXISTS docs")
        c.execute("CREATE TABLE docs (id bigint PRIMARY KEY, tenant_id text NOT NULL, embedding halfvec(1024), text text)")
        c.execute("CREATE INDEX docs_tenant ON docs (tenant_id)")

    def settle(self):
        c = self._c()
        c.execute("SET maintenance_work_mem = '4GB'")
        c.execute("SET max_parallel_maintenance_workers = 6")
        c.execute("CREATE INDEX docs_hnsw ON docs USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)")
        c.execute("CREATE INDEX docs_bm25 ON docs USING bm25 (id, text, tenant_id) WITH (key_field = 'id')")
        c.execute("ANALYZE docs")

    def create_fill(self, name, base_id, vecs, texts):
        from pgvector import HalfVector

        c = self._c()
        v = np.asarray(vecs, dtype=np.float16)
        with c.cursor() as cur:
            with cur.copy("COPY docs (id, tenant_id, embedding, text) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["int8", "text", "halfvec", "text"])
                for i in range(len(v)):
                    cp.write_row((base_id + i, name, HalfVector(v[i].astype(np.float32)), texts[i]))

    def query(self, name, qvec, qtext, kind, k):
        c = self._c()
        t = time.perf_counter()
        if kind == "bm25":
            c.execute("SELECT id FROM docs WHERE text ||| %s AND tenant_id = %s ORDER BY pdb.score(id) DESC LIMIT %s",
                      (qtext, name, k)).fetchall()
        else:
            from pgvector import HalfVector

            c.execute("SELECT id FROM docs WHERE tenant_id = %s ORDER BY embedding <=> %s LIMIT %s",
                      (name, HalfVector(np.asarray(qvec, dtype=np.float32)), k)).fetchall()
        return (time.perf_counter() - t) * 1000, None

    def query_ids(self, name, qvec, k):
        from pgvector import HalfVector

        c = self._c()
        t = time.perf_counter()
        rows = c.execute("SELECT id FROM docs WHERE tenant_id = %s ORDER BY embedding <=> %s LIMIT %s",
                         (name, HalfVector(np.asarray(qvec, dtype=np.float32)), k)).fetchall()
        return [r[0] for r in rows], (time.perf_counter() - t) * 1000

    def delete(self, name):
        self._c().execute("DELETE FROM docs WHERE tenant_id = %s", (name,))


class ParadeEngine(ParadeSingleEngine):
    """ParadeDB, the naive model: one table per tenant, each with its own HNSW and BM25 index. Needs a raised
    `max_locks_per_transaction`; expect catalog and file-count pressure."""

    SHARED = False

    def setup(self):
        c = self._c()
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute("CREATE EXTENSION IF NOT EXISTS pg_search")

    def settle(self):
        self._c().execute("ANALYZE")

    def create_fill(self, name, base_id, vecs, texts):
        from pgvector import HalfVector

        c = self._c()
        c.execute(f'CREATE TABLE "{name}" (id bigint PRIMARY KEY, embedding halfvec(1024), text text)')
        v = np.asarray(vecs, dtype=np.float16)
        with c.cursor() as cur:
            with cur.copy(f'COPY "{name}" (id, embedding, text) FROM STDIN WITH (FORMAT BINARY)') as cp:
                cp.set_types(["int8", "halfvec", "text"])
                for i in range(len(v)):
                    cp.write_row((base_id + i, HalfVector(v[i].astype(np.float32)), texts[i]))
        c.execute(f'CREATE INDEX ON "{name}" USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)')
        c.execute(f'CREATE INDEX ON "{name}" USING bm25 (id, text) WITH (key_field = \'id\')')

    def query(self, name, qvec, qtext, kind, k):
        c = self._c()
        t = time.perf_counter()
        if kind == "bm25":
            c.execute(f'SELECT id FROM "{name}" WHERE text ||| %s ORDER BY pdb.score(id) DESC LIMIT %s', (qtext, k)).fetchall()
        else:
            from pgvector import HalfVector

            c.execute(f'SELECT id FROM "{name}" ORDER BY embedding <=> %s LIMIT %s',
                      (HalfVector(np.asarray(qvec, dtype=np.float32)), k)).fetchall()
        return (time.perf_counter() - t) * 1000, None

    def query_ids(self, name, qvec, k):
        from pgvector import HalfVector

        c = self._c()
        t = time.perf_counter()
        rows = c.execute(f'SELECT id FROM "{name}" ORDER BY embedding <=> %s LIMIT %s',
                         (HalfVector(np.asarray(qvec, dtype=np.float32)), k)).fetchall()
        return [r[0] for r in rows], (time.perf_counter() - t) * 1000

    def delete(self, name):
        self._c().execute(f'DROP TABLE "{name}"')
