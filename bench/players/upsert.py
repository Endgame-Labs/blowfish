"""Single-batch upsert latency, one engine at a time: 68 rows (1,024-dim vector, about 7 KB of JSON per row, so about
512 KB a batch) written 300 times, sequentially, timed to the engine's durable acknowledgement.

Usage: uv run --group others python -I upsert.py ENGINE --tag TAG [--writes 300] [--rows 68] [--out F]
ENGINE: blowfish (BF_URL), qdrant (QDRANT_URL), opensearch (OS_URL), paradedb (PG_DSN), lancedb (LANCE_DB).

Rows are synthetic and identical across engines (same seeds): id, a unit-norm random vector rounded to 5 decimals,
about 50 words of text, and a category. Request bodies are encoded before the clock starts. The collection is created
empty, with its vector (and, where the engine has them, text) indexes declared up front. Acknowledgement and durability:
- blowfish: the response comes after the write-ahead-log object is written to S3 (3 copies inside S3, synchronous).
- qdrant: `wait=true`; the point is in the write-ahead log (flushed per Qdrant's WAL settings) and the segment.
- opensearch: `_bulk` with the default `refresh=false`; the translog is fsync'd per request (`index.translog.durability=request`).
- paradedb: one multi-row INSERT in autocommit; the commit waits for the WAL flush (`synchronous_commit=on`, `fsync=on`).
- lancedb: `table.add` on local disk writes a new data file and a new table version (a manifest), without an explicit fsync.
"""
import argparse, json, os, random, time
import numpy as np

DIM = 1024


def make_batches(writes, n):
    rng, nprng = random.Random(1), np.random.default_rng(1)
    words = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(3, 9))) for _ in range(20000)]
    for w in range(writes):
        vecs = nprng.standard_normal((n, DIM)).astype("f4")
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        yield [
            {"id": w * n + i, "text": " ".join(rng.choices(words, k=rng.randint(30, 70))), "category": rng.choice("abcd"),
             "vector": [round(float(x), 5) for x in vecs[i]]}
            for i in range(n)
        ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine"); p.add_argument("--tag", default="")
    p.add_argument("--writes", type=int, default=300); p.add_argument("--rows", type=int, default=68)
    p.add_argument("--out")
    a = p.parse_args()
    batches = list(make_batches(a.writes, a.rows))
    e = a.engine
    sizes = [len(json.dumps(b)) for b in batches[:5]]
    ms = []
    if e == "blowfish":
        import httpx

        c = httpx.Client(base_url=os.environ["BF_URL"], timeout=300)
        ns = "upsert-pl1"
        c.delete(f"/v2/namespaces/{ns}")
        schema = {"text": {"type": "string", "full_text_search": True}, "category": "string", "vector": {"type": f"[{DIM}]f32", "ann": True}}
        bodies = []
        for k, b in enumerate(batches):
            body = {"upsert_rows": b}
            if k == 0:
                body.update(distance_metric="cosine_distance", schema=schema)
            bodies.append(json.dumps(body).encode())

        def write(i):
            while True:
                r = c.post(f"/v2/namespaces/{ns}", content=bodies[i], headers={"content-type": "application/json"})
                if r.status_code == 429:
                    time.sleep(0.5); continue
                r.raise_for_status(); return

        cleanup = lambda: c.delete(f"/v2/namespaces/{ns}")
    elif e == "qdrant":
        import httpx

        c = httpx.Client(base_url=os.environ["QDRANT_URL"], timeout=300)
        c.delete("/collections/upsert")
        c.put("/collections/upsert", json={"vectors": {"size": DIM, "distance": "Cosine", "datatype": "float16"},
                                           "hnsw_config": {"m": 16, "ef_construct": 100}}).raise_for_status()
        c.put("/collections/upsert/index", json={"field_name": "text", "field_schema": {"type": "text"}}).raise_for_status()
        c.put("/collections/upsert/index", json={"field_name": "category", "field_schema": "keyword"}).raise_for_status()
        bodies = [json.dumps({"points": [{"id": r["id"], "vector": r["vector"], "payload": {"text": r["text"], "category": r["category"]}} for r in b]}).encode() for b in batches]

        def write(i):
            r = c.put("/collections/upsert/points?wait=true", content=bodies[i], headers={"content-type": "application/json"})
            r.raise_for_status()

        cleanup = lambda: c.delete("/collections/upsert")
    elif e == "opensearch":
        import httpx

        c = httpx.Client(base_url=os.environ["OS_URL"], timeout=300)
        c.delete("/upsert")
        c.put("/upsert", json={"settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
                               "mappings": {"_source": {"excludes": ["vector"]}, "properties": {
                                   "text": {"type": "text"}, "category": {"type": "keyword"},
                                   "vector": {"type": "knn_vector", "dimension": DIM, "method": {"name": "hnsw", "engine": "faiss", "space_type": "cosinesimil",
                                              "parameters": {"m": 16, "ef_construction": 100, "encoder": {"name": "sq", "parameters": {"bits": 16}}}}}}}}).raise_for_status()
        bodies = []
        for b in batches:
            lines = []
            for r in b:
                lines += [json.dumps({"index": {"_id": str(r["id"])}}), json.dumps({k: r[k] for k in ("text", "category", "vector")})]
            bodies.append(("\n".join(lines) + "\n").encode())

        def write(i):
            r = c.post("/upsert/_bulk", content=bodies[i], headers={"content-type": "application/x-ndjson"})
            assert r.status_code == 200, r.text[:500]
            assert not r.json()["errors"], str(r.json()['items'][0]['index']['error'].get('caused_by'))[:600]

        cleanup = lambda: c.delete("/upsert")
    elif e == "paradedb":
        import psycopg

        conn = psycopg.connect(os.environ["PG_DSN"], autocommit=True)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector"); conn.execute("CREATE EXTENSION IF NOT EXISTS pg_search")
        conn.execute("DROP TABLE IF EXISTS upsert")
        conn.execute(f"CREATE TABLE upsert (id bigint PRIMARY KEY, text text, category text, emb halfvec({DIM}))")
        conn.execute("CREATE INDEX upsert_hnsw ON upsert USING hnsw (emb halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)")
        conn.execute("CREATE INDEX upsert_bm25 ON upsert USING bm25 (id, text, category) WITH (key_field='id')")
        sql = "INSERT INTO upsert VALUES " + ",".join(["(%s,%s,%s,%s::halfvec)"] * a.rows)
        params = [[x for r in b for x in (r["id"], r["text"], r["category"], "[" + ",".join(map(str, r["vector"])) + "]")] for b in batches]

        def write(i):
            conn.execute(sql, params[i], prepare=True)

        cleanup = lambda: conn.execute("DROP TABLE upsert")
    elif e == "lancedb":
        import lancedb, pyarrow as pa

        db = lancedb.connect(os.environ["LANCE_DB"])
        schema = pa.schema([("id", pa.int64()), ("text", pa.string()), ("category", pa.string()), ("vector", pa.list_(pa.float16(), DIM))])
        tbl = db.create_table("upsert", schema=schema, mode="overwrite")
        tables = [pa.table({"id": [r["id"] for r in b], "text": [r["text"] for r in b], "category": [r["category"] for r in b],
                            "vector": pa.FixedSizeListArray.from_arrays(pa.array(np.array([r["vector"] for r in b], np.float16).reshape(-1), pa.float16()), DIM)}, schema=schema) for b in batches]

        def write(i):
            tbl.add(tables[i])

        cleanup = lambda: db.drop_table("upsert")
    else:
        raise SystemExit(f"unknown engine {e}")
    for i in range(a.writes):
        t = time.perf_counter()
        write(i)
        ms.append((time.perf_counter() - t) * 1000)
    cleanup()
    pc = lambda x: round(float(np.percentile(ms, x)), 1)
    res = {"engine": e, "tag": a.tag, "writes": a.writes, "rows_per_batch": a.rows, "json_kb": round(sum(sizes) / len(sizes) / 1024),
           "p50_ms": pc(50), "p90_ms": pc(90), "p99_ms": pc(99), "first_ms": round(ms[0], 1), "mean_ms": round(float(np.mean(ms)), 1)}
    print(json.dumps(res), flush=True)
    if a.out:
        open(a.out, "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
