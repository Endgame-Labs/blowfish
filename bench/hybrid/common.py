"""Shared pieces of the hybrid benchmark: the NQ data, the deterministic popularity attribute, and scoring."""

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DIM = 1024
# Weight of the numeric boost, shape (d): score = BM25(title) + BM25(text) + BOOST_W * popularity.
BOOST_W = 0.05
HYBRID_LEG = 50  # candidates each leg of the hybrid query contributes, as the round's spec says
RRF_K = 60


def popularity(row: int) -> int:
    """A deterministic uint attribute in 0..99 for corpus row `row`."""
    return ((row * 2654435761) & 0xFFFFFFFF) % 100


def corpus_files(data: Path):
    return sorted((data / "raw" / "corpus").glob("*.parquet"))


class Data:
    def __init__(self, path: Path):
        self.path = path
        self.q = np.load(path / "queries.npy")
        ids = (path / "query_ids.txt").read_text().splitlines()
        t = {r["_id"]: r["text"] for r in pq.read_table(path / "raw/queries/test.parquet", columns=["_id", "text"]).to_pylist()}
        self.qtext = [t[i] for i in ids]
        self.qrels = json.loads((path / "qrels.json").read_text())
        truth = path / "truth.npy"
        self.truth = np.load(truth) if truth.exists() else None
        self.subset = json.loads((path / "subset.json").read_text()) if (path / "subset.json").exists() else None

    def vecs(self):
        return np.load(self.path / "corpus.f16", mmap_mode="r")


def subset_mask(data: Path, n: int, total: int):
    """Rows kept in a subset run: the first n rows plus every row any test query judges relevant."""
    keep = np.zeros(total, bool)
    keep[:n] = True
    for rows in json.loads((data / "qrels.json").read_text()).values():
        keep[rows] = True
    return keep


def score(got, qrels, truth=None):
    """nDCG@10 and recall@100 against the qrels (and recall@10 against the exact top 10 when `truth` is given)."""
    ndcg, r100, r10, r10x = [], [], [], []
    for i, ids in enumerate(got):
        if truth is not None:
            r10x.append(len(set(ids[:10]) & set(truth[i, :10].tolist())) / 10)
        rel = set(qrels.get(str(i), []))
        if not rel:
            continue
        dcg = sum(1 / math.log2(k + 2) for k, d in enumerate(ids[:10]) if d in rel)
        idcg = sum(1 / math.log2(k + 2) for k in range(min(10, len(rel))))
        ndcg.append(dcg / idcg)
        r100.append(len(set(ids[:100]) & rel) / len(rel))
        r10.append(len(set(ids[:10]) & rel) / len(rel))
    m = lambda x: round(float(np.mean(x)), 4) if x else None
    out = {"ndcg10": m(ndcg), "recall10_qrels": m(r10), "recall100_qrels": m(r100), "queries": len(got)}
    if truth is not None:
        out["recall10_exact"] = m(r10x)
    return out
