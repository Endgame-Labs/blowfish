"""JR3 offline evaluation: score extractors and fusion forms over cached raw Jev answers (free to run)."""

from __future__ import annotations

import json
import math
import sys

import numpy as np

import common as C
import jr as J

DEV = [("scifact", "dev"), ("nfcorpus", "dev"), ("fiqa", "dev"), ("quora", "dev")]


def load(ds, split, qset, depth=50, tag="plain"):
    return json.loads((C.WORK / "jev" / ds / split / f"{qset}-d{depth}-{tag}.json").read_text())


def extract(ans: dict, kind: str) -> float:
    """One number in [0, 1] from a candidate's raw answers."""
    if kind == "noul":
        return ans["a"]["noul"]
    if kind == "score":
        return ans["a"]["score"] / (len(ans["a"]["probabilities"]) - 1)
    if kind == "choice":
        p = ans["a"]["probabilities"]
        return sum(int(k) * v for k, v in p.items()) / (len(p) - 1) / max(sum(p.values()), 1e-9)
    if kind == "mean":  # mean of every noul answer
        return float(np.mean([v["noul"] for v in ans.values()]))
    raise KeyError(kind)


def rank_desc(x):
    """Average ranks (1 = best), ties share."""
    order = np.argsort(-np.asarray(x), kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    x = np.asarray(x)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def order_docs(ids, s, how, param):
    """ids are in first-stage order; s are scores in [0,1]; returns ids sorted best first."""
    n = len(ids)
    s = np.asarray(s, dtype=float)
    fr = np.arange(n)  # first-stage rank, 0 best
    if how == "raw":  # ties fall to id order (the harness asks rank_by id asc)
        key = (lambda d: int(d)) if all(d.isdigit() for d in ids) else (lambda d: d)  # blowfish orders integer-like ids numerically
        idx = sorted(range(n), key=lambda i: (-s[i], key(ids[i])))
    elif how == "tb":  # bucket the Jev score to param, break ties on first-stage rank
        idx = sorted(range(n), key=lambda i: (-math.floor(s[i] / param + 1e-9), fr[i]))
    elif how == "convex":  # w * jev + (1 - w) * first-stage rank score
        f = 1 - fr / max(n - 1, 1)
        v = param * s + (1 - param) * f
        idx = sorted(range(n), key=lambda i: (-v[i], fr[i]))
    elif how == "rrf":  # param = k
        rj = rank_desc(s)
        v = 1 / (param + rj) + 1 / (param + fr + 1)
        idx = sorted(range(n), key=lambda i: (-v[i], fr[i]))
    elif how == "logit":  # convex on logit(jev) z-score and first-stage rank z-score; param = weight on jev
        z = np.log(np.clip(s, 0.005, 0.995) / (1 - np.clip(s, 0.005, 0.995)))
        z = (z - z.mean()) / (z.std() + 1e-9)
        f = -(fr - fr.mean()) / (fr.std() + 1e-9)
        v = param * z + (1 - param) * f
        idx = sorted(range(n), key=lambda i: (-v[i], fr[i]))
    else:
        raise KeyError(how)
    return [ids[i] for i in idx]


def evaluate(ds, split, data, kind, how="raw", param=None, kinds=None):
    """nDCG@10 per query for one config. `kind` may be a list of extractor kinds whose scores are averaged (data a list then)."""
    qrels = C.load_qrels(ds, C.SPLITS[ds][split])
    datas = data if isinstance(data, list) else [data]
    kinds = kinds if kinds else [kind]
    run = {}
    for q in datas[0]:
        r0 = datas[0][q]
        ids = r0["ids"]
        s = np.mean([[extract(a, k) for a in d[q]["answers"]] for d, k in zip(datas, kinds)], axis=0) if ids else []
        order = order_docs(ids, s, how, param) if ids else []
        full = order + r0["empty"]
        run[q] = {d: float(len(full) - i) for i, d in enumerate(full)}
    m = C.ndcg10(run, qrels, ds, list(datas[0]))
    return m["per_query"]


def first_stage(ds, split, qids):
    cands = J.load_cands(ds, split, __import__("jr3").fs_mode(ds, split))
    qrels = C.load_qrels(ds, C.SPLITS[ds][split])
    return C.ndcg10(C.ranked_run({q: cands[q][:50] for q in qids}), qrels, ds, qids)["per_query"]


def bootstrap(a, b, n=10000, seed=7):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    m = rng.choice(d, (n, len(d))).mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def tpuf_scores(ds, split, name):
    return json.loads((C.WORK / "runs" / ds / split / f"{name}.scores.json").read_text())


def minmax(x):
    x = np.asarray(x, dtype=float)
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def evaluate_tpuf(ds, split, name, how="raw", param=None, norm="minmax"):
    """Fuse a turbopuffer reranker's saved scores with first-stage rank: same forms as Jev (scores normalized per query)."""
    qrels = C.load_qrels(ds, C.SPLITS[ds][split])
    cands = J.load_cands(ds, split, __import__("jr3").fs_mode(ds, split))
    sc = tpuf_scores(ds, split, name)
    run = {}
    for q, rows in sc.items():
        s = {d: v for d, v in rows}
        ids = [d for d in cands[q][:50] if d in s and v_ok(s, d)]
        keep = [d for d in ids if d in s]
        empty = [d for d in cands[q][:50] if d not in keep]
        raw = np.array([s[d] for d in keep])
        # the harness appended empty candidates with scores below every real one; keep them last
        v = minmax(raw) if how != "raw" else raw
        order = order_docs(keep, v, how, param) if keep else []
        full = order + empty
        run[q] = {d: float(len(full) - i) for i, d in enumerate(full)}
    return C.ndcg10(run, qrels, ds, list(sc))["per_query"]


def v_ok(s, d):
    return True
