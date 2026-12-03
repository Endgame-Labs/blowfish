"""Build the LanceDB table: id, title, text, popularity, f16 vector; native FTS on title and text; IVF-PQ (1,600
partitions, 128 sub-vectors, cosine). Runs in-process; pin and cap it like a server."""

import argparse
import time
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import DIM, corpus_files, popularity, subset_mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("db", type=Path)
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--partitions", type=int, default=1600)
    a = p.parse_args()
    vecs = np.load(a.data / "corpus.f16", mmap_mode="r")
    keep = subset_mask(a.data, a.subset, len(vecs)) if a.subset else None
    schema = pa.schema([("id", pa.int64()), ("title", pa.string()), ("text", pa.string()), ("popularity", pa.int32()),
                        ("vector", pa.list_(pa.float16(), DIM))])

    def batches():
        row = 0
        for f in corpus_files(a.data):
            for b in pq.ParquetFile(f).iter_batches(batch_size=50_000, columns=["title", "text"]):
                n = len(b)
                sel = np.arange(n) if keep is None else np.nonzero(keep[row : row + n])[0]
                idx = sel + row
                row += n
                if not len(idx):
                    continue
                v = np.ascontiguousarray(vecs[idx])
                arr = pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1), pa.float16()), DIM)
                yield pa.record_batch([
                    pa.array(idx.astype(np.int64)), b.column("title").take(pa.array(sel)), b.column("text").take(pa.array(sel)),
                    pa.array([popularity(int(i)) for i in idx], pa.int32()), arr], schema=schema)

    conn = lancedb.connect(a.db)
    t0 = time.monotonic()
    tbl = conn.create_table("nq", data=pa.RecordBatchReader.from_batches(schema, batches()), mode="overwrite")
    t1 = time.monotonic()
    print(f"wrote {tbl.count_rows()} rows in {t1 - t0:.0f}s", flush=True)
    for col in ("title", "text"):
        tbl.create_fts_index(col, use_tantivy=False, replace=True)
    t2 = time.monotonic()
    print(f"fts indexes in {t2 - t1:.0f}s", flush=True)
    tbl.create_index(metric="cosine", num_partitions=a.partitions, num_sub_vectors=128, vector_column_name="vector", index_type="IVF_PQ")
    print(f"vector index in {time.monotonic() - t2:.0f}s", flush=True)


if __name__ == "__main__":
    main()
