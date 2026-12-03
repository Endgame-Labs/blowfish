"""Load NQ into OpenSearch 3.x: Faiss HNSW (m 16, ef_construction 100, 16-bit scalar quantization (fp16), cosine), BM25 text
fields, an integer popularity, one shard, and the RRF search pipeline. Then force-merge to one segment."""

import argparse
import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq

from common import DIM, RRF_K, corpus_files, popularity, subset_mask

local = threading.local()


def call(url, method, path, body=None, ndjson=False):
    u = urlparse(url)
    c = getattr(local, "c", None)
    if c is None:
        c = local.c = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.request(method, path, data, {"Content-Type": "application/x-ndjson" if ndjson else "application/json"})
    r = c.getresponse()
    out = r.read()
    if r.status >= 300:
        raise RuntimeError(f"{r.status}: {out[:500]!r}")
    return json.loads(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18120")
    p.add_argument("--index", default="nq")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--batch", type=int, default=1000)
    a = p.parse_args()
    try:
        call(a.url, "DELETE", f"/{a.index}")
    except RuntimeError:
        pass
    call(a.url, "PUT", f"/{a.index}", {
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1",
                               "knn.algo_param.ef_search": 100, "translog.durability": "async"}},
        "mappings": {
            "_source": {"excludes": ["vector"]},
            "properties": {
                "vector": {"type": "knn_vector", "dimension": DIM, "space_type": "cosinesimil", "method": {
                    "name": "hnsw", "engine": "faiss", "parameters": {
                        "m": 16, "ef_construction": 100,
                        "encoder": {"name": "sq", "parameters": {"bits": 16}}}}},
                "title": {"type": "text"}, "text": {"type": "text"}, "popularity": {"type": "integer"},
            },
        },
    })
    call(a.url, "PUT", "/_cluster/settings", {"persistent": {"knn.memory.circuit_breaker.limit": "12gb"}})
    call(a.url, "PUT", "/_search/pipeline/rrf", {"phase_results_processors": [
        {"score-ranker-processor": {"combination": {"technique": "rrf", "rank_constant": RRF_K}}}]})
    vecs = np.load(a.data / "corpus.f16", mmap_mode="r")
    keep = subset_mask(a.data, a.subset, len(vecs)) if a.subset else None
    pool, pending, row, sent, t0 = ThreadPoolExecutor(4), [], 0, 0, time.monotonic()

    def bulk(lines):
        r = call(a.url, "POST", f"/{a.index}/_bulk", "".join(lines).encode(), ndjson=True)
        if r["errors"]:
            raise RuntimeError(str([x for x in r["items"] if "error" in x["index"]][:1]))

    for f in corpus_files(a.data):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=a.batch, columns=["title", "text"]):
            n = len(batch)
            sel = range(n) if keep is None else np.nonzero(keep[row : row + n])[0].tolist()
            title, text = batch.column("title").to_pylist(), batch.column("text").to_pylist()
            lines = []
            for j in sel:
                i = row + j
                lines.append(json.dumps({"index": {"_id": str(i)}}) + "\n")
                lines.append(json.dumps({"vector": vecs[i].astype(np.float32).tolist(), "title": title[j], "text": text[j],
                                         "popularity": popularity(i)}) + "\n")
            row += n
            if lines:
                pending.append(pool.submit(bulk, lines))
                sent += len(lines) // 2
            while len(pending) >= 8:
                pending.pop(0).result()
            if sent % 100_000 < a.batch:
                print(f"{sent} rows {time.monotonic() - t0:.0f}s", flush=True)
    for x in pending:
        x.result()
    t1 = time.monotonic()
    print(f"bulk done {sent} rows in {t1 - t0:.0f}s", flush=True)
    call(a.url, "PUT", f"/{a.index}/_settings", {"index": {"refresh_interval": "1s"}})
    call(a.url, "POST", f"/{a.index}/_refresh")
    call(a.url, "POST", f"/{a.index}/_forcemerge?max_num_segments=1")
    print(f"force-merged in {time.monotonic() - t1:.0f}s", flush=True)
    print(call(a.url, "GET", f"/_cat/segments/{a.index}?format=json"), flush=True)
    # Warm the k-NN graph into native memory once (the documented warmup API).
    call(a.url, "GET", f"/_plugins/_knn/warmup/{a.index}")


if __name__ == "__main__":
    main()
