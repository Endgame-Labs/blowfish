"""Load NQ into Qdrant: a dense vector (HNSW m=16, ef_construct=100, cosine), a BM25 sparse vector filled by the
server's `Qdrant/bm25` inference over "title text", title and text payloads, and an indexed popularity payload.

Run one process per shard to use more client CPUs: `--shard 0 --shards 2` creates the collection, waits for every
shard's points, then lets the optimizer index; `--shard 1 --shards 2` only uploads. Vectors are float16 by default;
`--f32` stores float32, because Qdrant's float16 distance is slow on arm64 (see docs)."""

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from qdrant_client import QdrantClient, models

from common import corpus_files, popularity, subset_mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18110")
    p.add_argument("--collection", default="nq")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--f32", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    c = QdrantClient(url=a.url, timeout=600, prefer_grpc=False)
    vecs = np.load(a.data / "corpus.f16", mmap_mode="r")
    keep = subset_mask(a.data, a.subset, len(vecs)) if a.subset else None
    expected = int(keep.sum()) if keep is not None else len(vecs)
    if a.shard == 0:
        if c.collection_exists(a.collection):
            c.delete_collection(a.collection)
        dtype = models.Datatype.FLOAT32 if a.f32 else models.Datatype.FLOAT16
        c.create_collection(
            a.collection,
            vectors_config={"dense": models.VectorParams(size=vecs.shape[1], distance=models.Distance.COSINE, datatype=dtype)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=1, max_segment_size=100_000_000),
        )
        c.create_payload_index(a.collection, "popularity", models.PayloadSchemaType.INTEGER)
    else:
        while not c.collection_exists(a.collection):
            time.sleep(1)
        time.sleep(3)
    t0, row, sent, nb = time.monotonic(), 0, 0, 0
    pool, pending, local = ThreadPoolExecutor(6), [], threading.local()

    def upsert(pts):
        # The client's embedder keeps per-call state, so each thread gets its own client.
        cl = getattr(local, "c", None) or QdrantClient(url=a.url, timeout=600, prefer_grpc=False)
        local.c = cl
        cl.upsert(a.collection, points=pts, wait=False)

    for f in corpus_files(a.data):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=a.batch, columns=["title", "text"]):
            n = len(batch)
            mine = nb % a.shards == a.shard
            nb += 1
            if not mine:
                row += n
                continue
            sel = range(n) if keep is None else np.nonzero(keep[row : row + n])[0].tolist()
            title, text = batch.column("title").to_pylist(), batch.column("text").to_pylist()
            pts = []
            for j in sel:
                i = row + j
                pts.append(models.PointStruct(
                    id=i,
                    vector={"dense": vecs[i].astype(np.float32).tolist(),
                            "bm25": models.Document(text=f"{title[j]} {text[j]}", model="Qdrant/bm25")},
                    payload={"title": title[j], "text": text[j], "popularity": popularity(i)},
                ))
            row += n
            if pts:
                pending.append(pool.submit(upsert, pts))
                sent += len(pts)
                while len(pending) >= 12:
                    pending.pop(0).result()
            if sent % 100_000 < a.batch:
                print(f"{sent} rows {time.monotonic() - t0:.0f}s", flush=True)
    for x in pending:
        x.result()
    print(f"shard {a.shard} uploaded {sent} in {time.monotonic() - t0:.0f}s", flush=True)
    if a.shard:
        return
    while c.count(a.collection, exact=True).count < expected:
        time.sleep(5)
    t1 = time.monotonic()
    c.update_collection(a.collection, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000))
    while True:
        info = c.get_collection(a.collection)
        # The sparse BM25 index counts as indexed long before the dense HNSW graph exists: wait for green.
        if info.status == models.CollectionStatus.GREEN:
            break
        print(f"indexing: {info.status} {info.indexed_vectors_count} indexed, {info.segments_count} segments", flush=True)
        time.sleep(30)
    print(f"indexed in {time.monotonic() - t1:.0f}s; segments {info.segments_count}", flush=True)


if __name__ == "__main__":
    main()
