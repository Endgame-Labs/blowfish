"""Load the NB1 corpus (1M rows: id, vector, lang, len_bucket, bucket, article) into one engine.

Usage: uv run --group others python load.py ENGINE DATA [--url U] [--namespace N] [--dsn D] [--uri URI] [--bucket B] [--rows N]

Row i of corpus.f16 is document id i in every engine. Each engine's indexes are declared the way its documentation
recommends for filtered search, *before* the vectors go in where the engine builds filter-aware graphs
(Qdrant payload indexes, S3 Vectors filterable metadata).
"""

import argparse
import base64
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import engines

DIM = 1024
LANG_NAMES = np.array(engines.LANGS)


class Data:
    def __init__(self, data: Path, rows=0):
        self.v = np.load(data / "corpus.f16", mmap_mode="r")
        self.a = engines.attrs(data)
        self.n = rows or len(self.v)

    def batches(self, size):
        for s in range(0, self.n, size):
            e = min(s + size, self.n)
            yield s, np.asarray(self.v[s:e], dtype=np.float32), {k: x[s:e] for k, x in self.a.items()}


def timed(msg, t0):
    print(f"{msg} {time.monotonic() - t0:.0f}s", flush=True)


def post_retry(h, path, body):
    delay = 0.25
    while True:
        try:
            return h.call("POST", path, body)
        except RuntimeError as e:
            if str(e).startswith(("429", "5")):
                time.sleep(delay)
                delay = min(10, delay * 1.5)
                continue
            raise
        except OSError:
            time.sleep(delay)


def load_wire(a, d: Data):
    """blowfish and turbopuffer (the same wire API)."""
    local = threading.local()
    path = f"/v2/namespaces/{a.namespace}"
    schema = {
        "vector": {"type": f"[{DIM}]f16", "ann": {"distance_metric": "cosine_distance"}},
        "lang": {"type": "string"}, "len_bucket": {"type": "int"}, "bucket": {"type": "int"}, "article": {"type": "int"},
    }

    def send(body):
        h = getattr(local, "h", None) or (
            engines.Http(a.url) if a.url else engines.Http(engines.TPUF_URL, engines.tpuf_headers()))
        local.h = h
        return post_retry(h, path, json.dumps(body).encode())

    pool, pending, t0, first = ThreadPoolExecutor(4), [], time.monotonic(), True
    for s, v, at in d.batches(5000):
        body = {"upsert_columns": {
            "id": list(range(s, s + len(v))),
            "vector": [base64.b64encode(x.astype("<f4").tobytes()).decode() for x in v],
            "lang": LANG_NAMES[at["lang"]].tolist(), "len_bucket": at["len_bucket"].tolist(),
            "bucket": at["bucket"].tolist(), "article": at["article"].tolist()}}
        if first:
            body["schema"], body["distance_metric"] = schema, "cosine_distance"
            send(body)
            first = False
        else:
            pending.append(pool.submit(send, body))
            while len(pending) >= 8:
                pending.pop(0).result()
        if s % 100_000 == 0:
            timed(f"{s} rows", t0)
    for x in pending:
        x.result()
    timed("loaded", t0)


def load_qdrant(a, d: Data):
    from qdrant_client import QdrantClient, models

    c = QdrantClient(url=a.url, timeout=600, prefer_grpc=False)
    if c.collection_exists(a.namespace):
        c.delete_collection(a.namespace)
    c.create_collection(
        a.namespace,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE, datatype=models.Datatype.FLOAT16),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=1,
                                                      max_segment_size=100_000_000),
    )
    # payload indexes first, so the HNSW build adds filter-aware links
    c.create_payload_index(a.namespace, "lang", models.PayloadSchemaType.KEYWORD)
    for f in ("len_bucket", "bucket"):
        c.create_payload_index(a.namespace, f, models.IntegerIndexParams(
            type=models.IntegerIndexType.INTEGER, lookup=True, range=True))
    t0 = time.monotonic()
    for s, v, at in d.batches(1000):
        payload = [{"lang": LANG_NAMES[l].item(), "len_bucket": int(lb), "bucket": int(b), "article": int(ar)}
                   for l, lb, b, ar in zip(at["lang"], at["len_bucket"], at["bucket"], at["article"])]
        c.upsert(a.namespace, points=models.Batch(ids=list(range(s, s + len(v))), vectors=v.tolist(), payloads=payload),
                 wait=False)
        if s % 100_000 == 0:
            timed(f"{s} rows", t0)
    t1 = time.monotonic()
    c.update_collection(a.namespace, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000))
    while True:
        info = c.get_collection(a.namespace)
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= d.n:
            break
        print(f"indexing: {info.status} {info.indexed_vectors_count} indexed, {info.segments_count} segments", flush=True)
        time.sleep(20)
    timed(f"indexed (segments {info.segments_count}), index time", t1)


def load_opensearch(a, d: Data):
    h = engines.Http(a.url, timeout=7200)
    # HNSW graph builds are single-threaded by default; OpenSearch documents index_thread_qty as the indexing knob.
    h.call("PUT", "/_cluster/settings", json.dumps({"persistent": {"knn.algo_param.index_thread_qty": 6}}).encode())
    try:
        h.call("DELETE", f"/{a.namespace}")
    except RuntimeError:
        pass
    h = engines.Http(a.url, timeout=7200)
    h.call("PUT", f"/{a.namespace}", json.dumps({
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1",
                               "translog": {"durability": "async"}}},
        "mappings": {"properties": {
            "emb": {"type": "knn_vector", "dimension": DIM, "method": {
                "name": "hnsw", "engine": "faiss", "space_type": "cosinesimil",
                "parameters": {"m": 16, "ef_construction": 100, "encoder": {"name": "sq", "parameters": {"bits": 16}}}}},
            "lang": {"type": "keyword"}, "len_bucket": {"type": "integer"}, "bucket": {"type": "integer"},
            "article": {"type": "long", "index": False}}}}).encode())
    local = threading.local()

    def send(lines):
        hh = getattr(local, "h", None) or engines.Http(a.url, {"Content-Type": "application/x-ndjson"})
        local.h = hh
        out = json.loads(hh.call("POST", f"/{a.namespace}/_bulk", lines))
        if out.get("errors"):
            raise RuntimeError(str([i for i in out["items"] if "error" in list(i.values())[0]][:1]))

    t0, pool, pending = time.monotonic(), ThreadPoolExecutor(4), []
    for s, v, at in d.batches(500):
        rows = []
        for i in range(len(v)):
            rows.append(json.dumps({"index": {"_id": str(s + i)}}))
            rows.append(json.dumps({"emb": [round(float(x), 6) for x in v[i]], "lang": LANG_NAMES[at["lang"][i]].item(),
                                    "len_bucket": int(at["len_bucket"][i]), "bucket": int(at["bucket"][i]),
                                    "article": int(at["article"][i])}))
        pending.append(pool.submit(send, ("\n".join(rows) + "\n").encode()))
        while len(pending) >= 8:
            pending.pop(0).result()
        if s % 100_000 == 0:
            timed(f"{s} rows", t0)
    for x in pending:
        x.result()
    timed("bulk done", t0)
    t1 = time.monotonic()
    h.call("POST", f"/{a.namespace}/_refresh")
    h.call("POST", f"/{a.namespace}/_forcemerge?max_num_segments=1&wait_for_completion=true")
    h.call("POST", f"/{a.namespace}/_refresh")
    h.call("GET", f"/_plugins/_knn/warmup/{a.namespace}")
    timed("refresh + force merge to one segment + warmup", t1)


def load_paradedb(a, d: Data):
    import psycopg

    conn = psycopg.connect(a.dsn, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    t0 = time.monotonic()
    if not a.skip_copy:  # --skip-copy resumes after a failed index build: the table is already copied
        conn.execute("DROP TABLE IF EXISTS docs")
        conn.execute("CREATE TABLE docs (id int PRIMARY KEY, lang text, len_bucket smallint, bucket smallint, "
                     "article bigint, emb halfvec(1024))")
        with conn.cursor() as cur, cur.copy("COPY docs (id, lang, len_bucket, bucket, article, emb) FROM STDIN") as cp:
            for s, v, at in d.batches(5000):
                lines = []
                for i in range(len(v)):
                    lines.append(f"{s + i}\t{LANG_NAMES[at['lang'][i]]}\t{at['len_bucket'][i]}\t{at['bucket'][i]}\t"
                                 f"{at['article'][i]}\t[{','.join(f'{x:.6g}' for x in v[i])}]\n")
                cp.write("".join(lines))
                if s % 100_000 == 0:
                    timed(f"{s} rows", t0)
    timed("copied", t0)
    t1 = time.monotonic()
    conn.execute("SET maintenance_work_mem = '4GB'")
    conn.execute("SET max_parallel_maintenance_workers = 5")
    conn.execute("CREATE INDEX docs_hnsw ON docs USING hnsw (emb halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)")
    timed("hnsw built", t1)
    t1 = time.monotonic()
    for sql in ("CREATE INDEX docs_lang ON docs (lang)", "CREATE INDEX docs_len ON docs (len_bucket)",
                "CREATE INDEX docs_bucket ON docs (bucket)", "CREATE INDEX docs_lang_bucket ON docs (lang, bucket)"):
        conn.execute(sql)
    conn.execute("VACUUM ANALYZE docs")
    timed("btree indexes + analyze", t1)


def load_lancedb(a, d: Data):
    """Build locally at --uri (a directory); `aws s3 sync` it to a bucket prefix for the cold S3 runs."""
    import lancedb
    import pyarrow as pa

    schema = pa.schema([("id", pa.int64()), ("vector", pa.list_(pa.float16(), DIM)), ("lang", pa.string()),
                        ("len_bucket", pa.int16()), ("bucket", pa.int16()), ("article", pa.int64())])

    def gen():
        for s, v, at in d.batches(100_000):
            arr = pa.FixedSizeListArray.from_arrays(pa.array(v.astype(np.float16).reshape(-1), pa.float16()), DIM)
            yield pa.record_batch([
                pa.array(np.arange(s, s + len(v), dtype=np.int64)), arr,
                pa.array(LANG_NAMES[at["lang"]].tolist()), pa.array(at["len_bucket"]), pa.array(at["bucket"]),
                pa.array(at["article"])], schema=schema)

    t0 = time.monotonic()
    tbl = lancedb.connect(a.uri).create_table(a.namespace, data=pa.RecordBatchReader.from_batches(schema, gen()),
                                              mode="overwrite")
    timed(f"wrote {tbl.count_rows()} rows", t0)
    t1 = time.monotonic()
    tbl.create_index(metric="cosine", num_partitions=1024, num_sub_vectors=128, vector_column_name="vector",
                     index_type="IVF_PQ")
    timed("IVF_PQ built", t1)
    t1 = time.monotonic()
    tbl.create_scalar_index("lang", index_type="BITMAP")
    tbl.create_scalar_index("len_bucket", index_type="BTREE")
    tbl.create_scalar_index("bucket", index_type="BTREE")
    timed("scalar indexes built", t1)


_S3V = {}


def _s3v_put(job):
    """One PutVectors call of up to 500 vectors, built with orjson (boto3's serializer is too slow for 1,024-d floats)."""
    import s3v

    bucket, index, s, v, at = job
    c = _S3V.get("c") or _S3V.setdefault("c", s3v.Client(bucket, index))
    vecs = [{"key": str(s + i), "data": {"float32": v[i]},
             "metadata": {"lang": LANG_NAMES[at["lang"][i]].item(), "len_bucket": int(at["len_bucket"][i]),
                          "bucket": int(at["bucket"][i]), "article": int(at["article"][i])}} for i in range(len(v))]
    delay = 0.2
    while True:
        try:
            status, out, _ = c.call("PutVectors", {"vectorBucketName": bucket, "indexName": index, "vectors": vecs})
        except Exception:  # noqa: BLE001
            time.sleep(delay)
            delay = min(10, delay * 1.5)
            continue
        if status == 200:
            return len(v)
        if status in (429, 500, 502, 503, 504):
            time.sleep(delay)
            delay = min(10, delay * 1.5)
            continue
        raise RuntimeError(f"PutVectors {status}: {str(out)[:300]}")


def load_s3vectors(a, d: Data):
    import multiprocessing as mp
    import sys

    import boto3

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "s3vectors"))
    s3v = boto3.client("s3vectors", region_name="us-west-2")
    try:
        s3v.create_vector_bucket(vectorBucketName=a.bucket)
    except s3v.exceptions.ConflictException:
        pass
    try:
        s3v.delete_index(vectorBucketName=a.bucket, indexName=a.namespace)
    except Exception:  # noqa: BLE001
        pass
    s3v.create_index(vectorBucketName=a.bucket, indexName=a.namespace, dataType="float32", dimension=DIM,
                     distanceMetric="cosine", metadataConfiguration={"nonFilterableMetadataKeys": ["article"]})
    t0, done = time.monotonic(), 0
    jobs = ((a.bucket, a.namespace, s, v, at) for s, v, at in d.batches(500))
    with mp.get_context("fork").Pool(a.procs) as pool:
        for n in pool.imap_unordered(_s3v_put, jobs):
            done += n
            if done % 50_000 < 500:
                timed(f"{done} rows", t0)
    timed("loaded", t0)


LOADERS = {"blowfish": load_wire, "turbopuffer": load_wire, "qdrant": load_qdrant, "opensearch": load_opensearch,
           "paradedb": load_paradedb, "lancedb": load_lancedb, "s3vectors": load_s3vectors}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=sorted(LOADERS))
    p.add_argument("data", type=Path)
    p.add_argument("--url", default="")
    p.add_argument("--namespace", default=engines.NS_DEFAULT)
    p.add_argument("--dsn", default="")
    p.add_argument("--uri", default="")
    p.add_argument("--bucket", default="")
    p.add_argument("--rows", type=int, default=0)
    p.add_argument("--procs", type=int, default=6)
    p.add_argument("--skip-copy", action="store_true")
    a = p.parse_args()
    LOADERS[a.engine](a, Data(a.data, a.rows))


if __name__ == "__main__":
    main()
