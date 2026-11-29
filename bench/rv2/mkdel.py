"""Round RV2: pick the rows to delete and compute the exact live top 100 for every NQ query.

Usage: uv run --with numpy python -I mkdel.py DATA_DIR OUT_DIR TAG uniform MODULUS DEAD
       uv run --with numpy python -I mkdel.py DATA_DIR OUT_DIR TAG clusters GROUPS DELETE_GROUPS [SEED]

uniform: delete ids with id % MODULUS < DEAD.
clusters: GROUPS random corpus rows are centers; every row joins its nearest center (cosine); the rows of
DELETE_GROUPS randomly chosen centers are deleted, so whole regions of the space (and the leaves in them) empty.
Writes OUT_DIR/TAG.ids (little-endian u32 ids, for `rv1_repack delete-file`) and OUT_DIR/TAG.truth.npy (exact
top 100 over the live rows, cosine on f32-converted f16 vectors), and prints the deleted share.
"""

import json
import sys
from pathlib import Path

import numpy as np

STEP = 100_000


def blocks(corpus):
    for lo in range(0, len(corpus), STEP):
        block = np.asarray(corpus[lo : lo + STEP], dtype=np.float32)
        block /= np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)
        yield lo, block


def main():
    data, out, tag, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    out.mkdir(parents=True, exist_ok=True)
    corpus = np.load(data / "corpus.f16", mmap_mode="r")
    n = len(corpus)
    if mode == "uniform":
        modulus, dead = int(sys.argv[5]), int(sys.argv[6])
        alive = (np.arange(n) % modulus) >= dead
    else:
        groups, kill = int(sys.argv[5]), int(sys.argv[6])
        seed = int(sys.argv[7]) if len(sys.argv) > 7 else 7
        rng = np.random.default_rng(seed)
        centers = np.asarray(corpus[np.sort(rng.choice(n, groups, replace=False))], dtype=np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        assign = np.concatenate([np.argmax(b @ centers.T, axis=1) for _, b in blocks(corpus)])
        doomed = rng.choice(groups, kill, replace=False)
        alive = ~np.isin(assign, doomed)
    ids = np.flatnonzero(~alive).astype("<u4")
    (out / f"{tag}.ids").write_bytes(ids.tobytes())
    q = np.load(data / "queries.npy").astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    best_s = np.full((len(q), 100), -2.0, dtype=np.float32)
    best_i = np.zeros((len(q), 100), dtype=np.int64)
    for lo, block in blocks(corpus):
        keep = alive[lo : lo + len(block)]
        block, bid = block[keep], np.arange(lo, lo + len(keep))[keep]
        s = np.concatenate([best_s, q @ block.T], axis=1)
        i = np.concatenate([best_i, np.broadcast_to(bid, (len(q), len(bid)))], axis=1)
        top = np.argpartition(-s, 100, axis=1)[:, :100]
        best_s, best_i = np.take_along_axis(s, top, 1), np.take_along_axis(i, top, 1)
    order = np.argsort(-best_s, axis=1)
    np.save(out / f"{tag}.truth.npy", np.take_along_axis(best_i, order, 1))
    print(json.dumps({"tag": tag, "rows": n, "deleted": int(len(ids)), "share": round(len(ids) / n, 4)}))


if __name__ == "__main__":
    main()
