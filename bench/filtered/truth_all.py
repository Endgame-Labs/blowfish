"""Round F2: exact unfiltered top-10 truth (`truth_all.npy`) for the NB1 corpus and queries, for `--filters all` in measure.py.

Usage: uv run python truth_all.py DATA
"""

import sys
from pathlib import Path

import numpy as np

data = Path(sys.argv[1])
corpus = np.load(data / "corpus.f16", mmap_mode="r")
q = np.load(data / "queries.npy")
qn = q / np.linalg.norm(q, axis=1, keepdims=True)
bs, bi = np.full((len(q), 10), -9.0, np.float32), np.zeros((len(q), 10), np.int32)
B = 50_000
for s in range(0, len(corpus), B):
    blk = np.asarray(corpus[s : s + B], dtype=np.float32)
    blk /= np.linalg.norm(blk, axis=1, keepdims=True)
    sc = np.concatenate([bs, qn @ blk.T], axis=1)
    ids = np.concatenate([bi, np.arange(s, s + len(blk), dtype=np.int32)[None, :].repeat(len(q), 0)], axis=1)
    top = np.argpartition(-sc, 10, axis=1)[:, :10]
    bs, bi = np.take_along_axis(sc, top, 1), np.take_along_axis(ids, top, 1)
o = np.argsort(-bs, axis=1)
np.save(data / "truth_all.npy", np.take_along_axis(bi, o, 1).astype(np.int32))
