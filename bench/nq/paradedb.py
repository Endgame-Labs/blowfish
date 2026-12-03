"""Load BEIR NQ vectors into a running ParadeDB (Postgres + pgvector + pg_search), and build the HNSW index.

Usage: uv run --group others python -I paradedb.py DATA_DIR --dsn "postgresql://postgres:pw@127.0.0.1:18130/postgres" [--limit N]

The vectors are stored as pgvector `halfvec(1024)` (float16, as in the other engines), loaded with binary COPY, and
indexed with HNSW (`halfvec_cosine_ops`, m 16, ef_construction 64, the pgvector default; Qdrant and OpenSearch use
100, and pgvector documents 64). The index is built after loading, with the parallel build workers the server allows.
Row id is the corpus row number. Measure with `NQ_ENGINE=paradedb PG_EF=64 measure.py ... --base-url <dsn>`.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import psycopg
from pgvector import HalfVector
from pgvector.psycopg import register_vector

DIM = 1024


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--dsn", required=True)
    p.add_argument("--table", default="nq")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--ef-construction", type=int, default=64)
    a = p.parse_args()
    vecs = np.load(a.data / "corpus.f16", mmap_mode="r")
    n = a.limit or len(vecs)
    with psycopg.connect(a.dsn, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(f"DROP TABLE IF EXISTS {a.table}")
        conn.execute(f"CREATE TABLE {a.table} (id bigint PRIMARY KEY, emb halfvec({DIM}))")
        t0 = time.monotonic()
        with conn.cursor() as cur, cur.copy(f"COPY {a.table} (id, emb) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int8", "halfvec"])
            for s in range(0, n, 10_000):
                v = np.asarray(vecs[s : min(n, s + 10_000)], dtype=np.float16)
                for i, row in enumerate(v):
                    copy.write_row((s + i, HalfVector(row)))
                if s % 200_000 == 0:
                    print(f"{s} rows {time.monotonic() - t0:.0f}s", flush=True)
        t1 = time.monotonic()
        print(f"loaded {n} in {t1 - t0:.0f}s", flush=True)
        conn.execute(
            f"CREATE INDEX {a.table}_hnsw ON {a.table} USING hnsw (emb halfvec_cosine_ops) "
            f"WITH (m = {a.m}, ef_construction = {a.ef_construction})"
        )
        t2 = time.monotonic()
        print(f"HNSW built in {t2 - t1:.0f}s", flush=True)
        conn.execute(f"VACUUM ANALYZE {a.table}")
        # Warm: load the heap and the index into shared buffers and the page cache.
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
        conn.execute(f"SELECT pg_prewarm('{a.table}'), pg_prewarm('{a.table}_hnsw')")
        size = conn.execute(f"SELECT pg_size_pretty(pg_table_size('{a.table}')), pg_size_pretty(pg_relation_size('{a.table}_hnsw'))").fetchone()
        print(f"prewarmed in {time.monotonic() - t2:.0f}s; table {size[0]}, index {size[1]}", flush=True)


if __name__ == "__main__":
    main()
