"""Round RV1: exact top 100 over the rows left after delete.py, as truth_live.npy.

Usage: uv run --with numpy python -I live_truth.py DATA_DIR [--modulus 5 --dead 2]
Cosine similarity on f32-converted f16 vectors, in 100,000-row blocks, merged to the top 100.
"""

import argparse
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--modulus", type=int, default=5)
    p.add_argument("--dead", type=int, default=2)
    a = p.parse_args()
    corpus = np.load(a.data / "corpus.f16", mmap_mode="r")
    q = np.load(a.data / "queries.npy").astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    best_s = np.full((len(q), 100), -2.0, dtype=np.float32)
    best_i = np.zeros((len(q), 100), dtype=np.int64)
    step = 100_000
    for lo in range(0, len(corpus), step):
        block = np.asarray(corpus[lo : lo + step], dtype=np.float32)
        ids = np.arange(lo, lo + len(block))
        keep = (ids % a.modulus) >= a.dead
        block, ids = block[keep], ids[keep]
        block /= np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)
        s = q @ block.T
        s = np.concatenate([best_s, s], axis=1)
        i = np.concatenate([best_i, np.broadcast_to(ids, (len(q), len(ids)))], axis=1)
        top = np.argpartition(-s, 100, axis=1)[:, :100]
        best_s = np.take_along_axis(s, top, 1)
        best_i = np.take_along_axis(i, top, 1)
    order = np.argsort(-best_s, axis=1)
    np.save(a.data / "truth_live.npy", np.take_along_axis(best_i, order, 1))
    print("wrote", a.data / "truth_live.npy")


if __name__ == "__main__":
    main()
