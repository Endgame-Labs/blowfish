"""Load BEIR NQ vectors into a running OpenSearch for a same-machine baseline, and wait until it is searchable.

Usage: uv run --group others python -I opensearch.py DATA_DIR --url http://127.0.0.1:18120 [--index nq] [--limit N]

Settings follow the OpenSearch k-NN documentation for a memory-resident index: one shard, no replicas, the Faiss
engine with HNSW (m 16, ef_construction 100, as for Qdrant), and the scalar-quantization `sq` encoder with 16 bits (fp16; `bits` replaced `type` in 3.6) (half the
memory of fp32, the same storage as the other engines' float16 vectors), cosine similarity. The vectors are not kept
in `_source`. The refresh interval is -1 while loading; the index is then refreshed, force-merged to one segment, and
the graph is loaded into native memory with the k-NN warm-up API, so queries measure a warm index.
`--mode on_disk` makes the memory-constrained variant (`mode: on_disk`, the default 32x binary quantization with
full-precision rescoring); that is the documented setting for indexes that do not fit in memory.
Document `_id` is the corpus row number, as in blowfish.
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import httpx
import numpy as np

DIM = 1024


def put(c, path, body):
    r = c.put(path, json=body)
    if r.status_code >= 400:
        raise RuntimeError(f"{r.status_code}: {r.text[:600]}")
    return r.json()


def work(args):
    url, index, data, start, stop, batch = args
    vecs = np.load(data / "corpus.f16", mmap_mode="r")
    with httpx.Client(base_url=url, timeout=600) as c:
        for s in range(start, stop, batch):
            e = min(stop, s + batch)
            v = np.asarray(vecs[s:e], dtype=np.float32).tolist()
            lines = []
            for i, row in enumerate(v):
                lines.append(json.dumps({"index": {"_id": str(s + i)}}))
                lines.append(json.dumps({"vector": row}))
            r = c.post(f"/{index}/_bulk", content=("\n".join(lines) + "\n").encode(), headers={"content-type": "application/x-ndjson"})
            r.raise_for_status()
            if r.json()["errors"]:
                raise RuntimeError(str(r.json())[:500])
    return stop - start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18120")
    p.add_argument("--index", default="nq")
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--build-threads", type=int, default=6)
    p.add_argument("--mode", choices=["in_memory", "on_disk"], default="in_memory")
    a = p.parse_args()
    vecs = np.load(a.data / "corpus.f16", mmap_mode="r")
    n = a.limit or len(vecs)
    c = httpx.Client(base_url=a.url, timeout=3600)
    c.delete(f"/{a.index}")
    # Native graph builds use one thread by default; give them the build CPUs (the documented k-NN setting).
    put(c, "/_cluster/settings", {"persistent": {"knn.algo_param.index_thread_qty": a.build_threads}})
    vector = {"type": "knn_vector", "dimension": DIM}
    if a.mode == "on_disk":
        vector.update(space_type="cosinesimil", mode="on_disk", method={"name": "hnsw", "engine": "faiss", "parameters": {"m": 16, "ef_construction": 100}})
    else:
        vector.update(
            method={
                "name": "hnsw", "engine": "faiss", "space_type": "cosinesimil",
                "parameters": {"m": 16, "ef_construction": 100, "encoder": {"name": "sq", "parameters": {"bits": 16}}},
            }
        )
    put(c, f"/{a.index}", {
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"}},
        "mappings": {"_source": {"excludes": ["vector"]}, "properties": {"vector": vector}},
    })
    t0 = time.monotonic()
    chunk = (n + a.procs * 40 - 1) // (a.procs * 40)
    chunk = max(a.batch, chunk // a.batch * a.batch)
    jobs = [(a.url, a.index, a.data, s, min(n, s + chunk), a.batch) for s in range(0, n, chunk)]
    done = 0
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for k in pool.imap_unordered(work, jobs):
            done += k
            print(f"{done} rows {time.monotonic() - t0:.0f}s", flush=True)
    t1 = time.monotonic()
    print(f"uploaded {n} in {t1 - t0:.0f}s", flush=True)
    c.post(f"/{a.index}/_refresh").raise_for_status()
    c.post(f"/{a.index}/_forcemerge", params={"max_num_segments": 1}).raise_for_status()
    t2 = time.monotonic()
    print(f"refreshed and merged to one segment in {t2 - t1:.0f}s", flush=True)
    put(c, f"/{a.index}/_settings", {"index": {"refresh_interval": "1s"}})
    c.get(f"/_plugins/_knn/warmup/{a.index}").raise_for_status()
    print(f"warmed in {time.monotonic() - t2:.0f}s; count", c.get(f"/{a.index}/_count").json()["count"], flush=True)


if __name__ == "__main__":
    main()
