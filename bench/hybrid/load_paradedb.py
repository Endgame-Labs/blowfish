"""Load NQ into ParadeDB with binary COPY, then build the pgvector halfvec HNSW (m 16, ef_construction 64) and the
pg_search BM25 index (title and text). Table docs(id, title, text, popularity, vec halfvec(1024))."""

import argparse
import struct
import time
from pathlib import Path

import numpy as np
import psycopg
import pyarrow.parquet as pq

from common import DIM, corpus_files, popularity, subset_mask


def field(b: bytes) -> bytes:
    return struct.pack(">i", len(b)) + b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--dsn", default="postgresql://postgres:pw@127.0.0.1:5433/postgres")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--batch", type=int, default=5000)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    vecs = np.load(a.data / "corpus.f16", mmap_mode="r")
    keep = subset_mask(a.data, a.subset, len(vecs)) if a.subset else None
    conn = psycopg.connect(a.dsn, autocommit=True)
    conn.execute("DROP TABLE IF EXISTS docs")
    conn.execute(f"CREATE TABLE docs (id int PRIMARY KEY, title text, text text, popularity int, vec halfvec({DIM}))")
    t0, row, sent = time.monotonic(), 0, 0
    hdr = struct.pack(">HH", DIM, 0)
    with conn.cursor() as cur, cur.copy("COPY docs (id, title, text, popularity, vec) FROM STDIN (FORMAT BINARY)") as cp:
        cp.write(b"PGCOPY\n\xff\r\n\0" + struct.pack(">ii", 0, 0))
        for f in corpus_files(a.data):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=a.batch, columns=["title", "text"]):
                n = len(batch)
                sel = range(n) if keep is None else np.nonzero(keep[row : row + n])[0].tolist()
                title, text = batch.column("title").to_pylist(), batch.column("text").to_pylist()
                buf = bytearray()
                for j in sel:
                    i = row + j
                    buf += struct.pack(">h", 5)
                    buf += field(struct.pack(">i", i)) + field(title[j].encode()) + field(text[j].encode())
                    buf += field(struct.pack(">i", popularity(i)))
                    buf += field(hdr + np.asarray(vecs[i], dtype=">f2").tobytes())
                row += n
                sent += len(sel)
                cp.write(bytes(buf))
                if sent % 100_000 < a.batch:
                    print(f"{sent} rows {time.monotonic() - t0:.0f}s", flush=True)
        cp.write(struct.pack(">h", -1))
    t1 = time.monotonic()
    print(f"copied {sent} rows in {t1 - t0:.0f}s", flush=True)
    conn.execute(f"SET max_parallel_maintenance_workers = {a.workers}")
    conn.execute("SET maintenance_work_mem = '8GB'")
    conn.execute("CREATE INDEX docs_bm25 ON docs USING bm25 (id, title, text, popularity) WITH (key_field = 'id')")
    t2 = time.monotonic()
    print(f"bm25 index in {t2 - t1:.0f}s", flush=True)
    conn.execute("CREATE INDEX docs_vec ON docs USING hnsw (vec halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)")
    t3 = time.monotonic()
    print(f"hnsw index in {t3 - t2:.0f}s", flush=True)
    conn.execute("VACUUM ANALYZE docs")
    print(f"vacuum analyze in {time.monotonic() - t3:.0f}s", flush=True)


if __name__ == "__main__":
    main()
