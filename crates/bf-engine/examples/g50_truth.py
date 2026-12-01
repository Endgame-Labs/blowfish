# /// script
# dependencies = ["numpy==2.5.4"]
# ///
"""Round G50: exact top-10 truth over the live set of the delta store (the corpus and the new embeddings of
g50_delta.py), for the first 1,000 standard queries (`truth-live.npy`) and for 1,000 freshness-biased queries, each
near a delta row (`fresh-queries.npy`, `fresh-truth.npy`).

Usage: uv run g50_truth.py DATA_DIR
Cosine distance; IDs are corpus row numbers, and 3,000,000 + j for new row j. Writes into DATA_DIR.
"""
import pathlib, sys
import numpy as np

NEW_BASE = 3_000_000
data = pathlib.Path(sys.argv[1])
corpus = np.load(data / "corpus.f16", mmap_mode="r")
fresh = np.load(data / "new_vectors.npy")
n, half = corpus.shape[0], fresh.shape[0]
rng = np.random.default_rng(51)
std = np.load(data / "queries.npy")[:1000].astype(np.float32)
# Freshness-biased: half near a new row, half near a rewritten row (the last `half` IDs).
near_new = rng.choice(half, 500, replace=False)
near_old = n - half + rng.choice(half, 500, replace=False)
base = np.concatenate([fresh[near_new], np.asarray(corpus[near_old], dtype=np.float32)])
noise = rng.normal(0, 0.1, base.shape).astype(np.float32) * np.abs(base).mean()
fq = (base + noise).astype(np.float32)
np.save(data / "fresh-queries.npy", fq)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def top10(queries):
    q = unit(queries)
    best_s = np.full((len(q), 10), -2.0, np.float32)
    best_i = np.zeros((len(q), 10), np.int64)
    chunk = 100_000
    sources = [(0, corpus, None)]
    for start in range(0, n, chunk):
        block = unit(np.asarray(corpus[start:start + chunk], dtype=np.float32))
        sources.append((start, block, np.arange(start, start + len(block))))
    del sources[0]
    sources.append((0, unit(fresh), NEW_BASE + np.arange(len(fresh))))
    for _, block, ids in sources:
        s = q @ block.T
        k = min(10, s.shape[1])
        part = np.argpartition(-s, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(s, part, 1)
        pi = ids[part]
        s_all = np.concatenate([best_s, ps], 1)
        i_all = np.concatenate([best_i, pi], 1)
        order = np.argsort(-s_all, axis=1)[:, :10]
        best_s = np.take_along_axis(s_all, order, 1)
        best_i = np.take_along_axis(i_all, order, 1)
    return best_i


np.save(data / "truth-live.npy", top10(std).astype(np.int32))
np.save(data / "fresh-truth.npy", top10(fq).astype(np.int32))
print("ok")
