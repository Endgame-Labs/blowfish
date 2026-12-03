"""Qdrant's native BM25 (the `qdrant/bm25` model, run by the server) for bm25.py.

Documents are sent as `{"text": ..., "model": "qdrant/bm25", "options": {...}}` into a sparse vector named `bm25`
with the `idf` modifier, and a query is the same object. Options follow the docs: English stemming and stop words
(the defaults), k 1.2 and b 0.75, and `avg_len` set to the corpus's real mean length in tokens (the default, 256, is
a placeholder; MS MARCO passages average about 56 tokens).
"""
import json
import re
import time

import httpx

AVG_LEN = 56.0
OPTS = {"k": 1.2, "b": 0.75, "avg_len": AVG_LEN}


def query_body(ns, text, k):
    return f"/collections/{ns}/points/query", {"query": {"text": text, "model": "qdrant/bm25", "options": OPTS}, "using": "bm25", "limit": k}


def load(url, ns, rows, batch=1000):
    c = httpx.Client(base_url=url, timeout=600)
    c.delete(f"/collections/{ns}")
    c.put(f"/collections/{ns}", json={"vectors": {}, "sparse_vectors": {"bm25": {"modifier": "idf"}},
                                      "optimizers_config": {"indexing_threshold": 0}}).raise_for_status()
    buf = []

    def flush():
        pts = [{"id": i, "vector": {"bm25": {"text": t, "model": "qdrant/bm25", "options": OPTS}}} for i, t in buf]
        c.put(f"/collections/{ns}/points?wait=true", json={"points": pts}).raise_for_status()
        buf.clear()

    for i, t in rows:
        buf.append((i, t))
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    c.patch(f"/collections/{ns}", json={"optimizers_config": {"indexing_threshold": 20000}}).raise_for_status()
    while True:
        info = c.get(f"/collections/{ns}").json()["result"]
        if info["status"] == "green":
            break
        time.sleep(5)
