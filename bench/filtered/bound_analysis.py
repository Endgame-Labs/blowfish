"""Round F1: how many clusters could a triangle-inequality (center distance minus radius) stop rule skip?

Usage: uv run --group others python bound_analysis.py DATA [--k 1560] [--queries 50]

Clusters the corpus (spherical k-means on a sample, then one assignment pass) into leaves of the size blowfish builds, takes
each cluster's radius (the farthest member from its mean), and, for each filter and query, counts the clusters holding an
allowed row whose lower bound `(|q - c| - r)^2` is below the exact k-th filtered distance. Those must be probed by any exact
stop rule; the rest could be skipped. Also reports how many of the nearest clusters (by center distance) hold the true top 10.
"""

import argparse
import json

import numpy as np

import engines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--k", type=int, default=1560)
    p.add_argument("--queries", type=int, default=50)
    a = p.parse_args()
    v = np.load(f"{a.data}/corpus.f16", mmap_mode="r")
    n = len(v)
    at = engines.attrs(__import__("pathlib").Path(a.data))
    rng = np.random.default_rng(1)
    sample = np.asarray(v[np.sort(rng.choice(n, 150_000, replace=False))], dtype=np.float32)
    sample /= np.linalg.norm(sample, axis=1, keepdims=True)
    c = sample[rng.choice(len(sample), a.k, replace=False)].copy()
    for _ in range(6):
        lab = np.argmax(sample @ c.T, axis=1)
        for j in range(a.k):
            m = sample[lab == j]
            if len(m):
                c[j] = m.mean(0)
        c /= np.linalg.norm(c, axis=1, keepdims=True)
    lab = np.empty(n, np.int32)
    for s in range(0, n, 50_000):
        x = np.asarray(v[s:s + 50_000], dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        lab[s:s + len(x)] = np.argmax(x @ c.T, axis=1)
    cen = np.zeros((a.k, 1024), np.float64)
    cnt = np.bincount(lab, minlength=a.k)
    for s in range(0, n, 50_000):
        x = np.asarray(v[s:s + 50_000], dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        np.add.at(cen, lab[s:s + len(x)], x)
    cen = (cen / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    rad = np.zeros(a.k, np.float32)
    for s in range(0, n, 50_000):
        x = np.asarray(v[s:s + 50_000], dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        d = np.linalg.norm(x - cen[lab[s:s + len(x)]], axis=1)
        np.maximum.at(rad, lab[s:s + len(x)], d)
    print(json.dumps({"clusters": a.k, "rows_per_cluster_mean": float(cnt.mean()), "radius_mean": float(rad.mean()),
                      "radius_p10_p90": [float(np.percentile(rad, 10)), float(np.percentile(rad, 90))],
                      "center_norm_mean": float(np.linalg.norm(cen, axis=1).mean())}), flush=True)
    q = np.load(f"{a.data}/queries.npy").astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    masks = {"len50": at["len_bucket"] < 50, "lang_de": at["lang"] == 1, "bucket_lt50": at["bucket"] < 50,
             "bucket_lt10": at["bucket"] < 10, "bucket_eq7": at["bucket"] == 7,
             "de_bucket_lt50": (at["lang"] == 1) & (at["bucket"] < 50), "unfiltered": np.ones(n, bool)}
    step = max(1, len(q) // a.queries)
    for fname, mask in masks.items():
        has = np.zeros(a.k, bool)
        has[np.unique(lab[mask])] = True
        truth = np.load(f"{a.data}/truth_{fname}.npy") if fname != "unfiltered" else None
        keep, need, within = [], [], []
        for i in range(0, len(q), step):
            qi = q[i]
            dc = np.linalg.norm(cen - qi, axis=1)
            lb = np.maximum(dc - rad, 0) ** 2
            if truth is not None:
                ids = truth[i]
            else:
                ids = np.argsort(-(np.asarray(v[:200_000], dtype=np.float32) @ qi))[:10]  # coarse; unfiltered is a reference only
            x = np.asarray(v[np.sort(ids)], dtype=np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            dk = float(np.max(np.sum((x - qi) ** 2, axis=1)))
            live = has
            keep.append(float(np.sum((lb <= dk) & live)) / max(1, live.sum()))
            order = np.argsort(dc)
            rank = np.empty(a.k, int)
            rank[order] = np.arange(a.k)
            need.append(int(max(rank[lab[ids]]) + 1))
            within.append(int(np.sum(live & (lb <= dk))))
        print(json.dumps({"filter": fname, "clusters_with_allowed_rows": int(has.sum()),
                          "share_a_radius_bound_must_probe": round(float(np.mean(keep)), 4),
                          "must_probe_mean": round(float(np.mean(within)), 1),
                          "nearest_by_center_needed_p50_p90": [float(np.percentile(need, 50)), float(np.percentile(need, 90))]}), flush=True)


if __name__ == "__main__":
    main()
