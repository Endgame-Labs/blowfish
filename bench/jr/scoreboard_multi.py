"""JR4 scoreboard for a benchmark made of several subsets (BRIGHT's 12, CQADupStack's 12 forums), reported as ONE benchmark.

    scoreboard_multi.py bright|cqa

The benchmark score is the mean over subsets of each subset's mean nDCG@10 (how BRIGHT and BEIR report them). The paired bootstrap
resamples queries within each subset (10,000 resamples) and recomputes that mean of means. Opponent: voyage-3 (no dev split).
"""
import json
import sys

import numpy as np

import common as C
import fuse as F

OPP = "voyage/rerank-3"
SETS = {"bright": [f"bright-{s}" for s in C.BRIGHT_SUBSETS], "cqa": [f"cqa-{f}" for f in ["android", "english", "gaming", "gis", "mathematica", "physics", "programmers", "stats", "tex", "unix", "webmasters", "wordpress"]]}


def fmt(m, lo, hi):
    return f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})"


def collect(name):
    cols = {k: [] for k in ("first", "jev_raw", "fused", "opp", "opp_fused")}
    per = []
    for ds in SETS[name]:
        data = F.load(ds, "test", "s1", 50, "inst")
        qids = list(data)
        on = f"tpuf-{OPP.replace('/', '_')}-bm25-d50-inst"
        d = {
            "first": F.first_stage(ds, "test", qids), "jev_raw": F.evaluate(ds, "test", data, "noul", "raw"), "fused": F.evaluate(ds, "test", data, "noul", "convex", 0.5),
            "opp": F.evaluate_tpuf(ds, "test", on), "opp_fused": F.evaluate_tpuf(ds, "test", on, "convex", 0.5),
        }
        per.append({k: np.array([d[k][q] for q in qids]) for k in d})
        print(f"  {ds}: n={len(qids)} " + " ".join(f"{k}={per[-1][k].mean():.4f}" for k in d), file=sys.stderr)
    return per


def mom(per, key):
    return float(np.mean([p[key].mean() for p in per]))


def boot(per, a, b, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    diffs = [p[a] - p[b] for p in per]
    ms = np.zeros(n)
    for d in diffs:
        ms += rng.choice(d, (n, len(d))).mean(1)
    ms /= len(diffs)
    return float(np.mean([d.mean() for d in diffs])), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


if __name__ == "__main__":
    name = sys.argv[1]
    per = collect(name)
    nq = sum(len(p["first"]) for p in per)
    r = {k: mom(per, k) for k in per[0]}
    v = lambda t: "**Win**" if t[1] > 0 else "**Loss**" if t[2] < 0 else ("Lead (n.s.)" if t[1] + t[2] > 0 else "Behind (n.s.)")  # noqa: E731
    c = {"fused_vs_opp": boot(per, "fused", "opp"), "fused_vs_oppfused": boot(per, "fused", "opp_fused"), "fused_vs_first": boot(per, "fused", "first"), "jevraw_vs_opp": boot(per, "jev_raw", "opp")}
    print(f"| {name} (mean of {len(per)} subsets) | {nq:,} | {r['first']:.4f} | {r['jev_raw']:.4f} | {r['fused']:.4f} | {OPP} | {r['opp']:.4f} | {fmt(*c['fused_vs_opp'])} | {v(c['fused_vs_opp'])} | "
          f"{r['opp_fused']:.4f} | {fmt(*c['fused_vs_oppfused'])} | {v(c['fused_vs_oppfused'])} | {fmt(*c['fused_vs_first'])} | {fmt(*c['jevraw_vs_opp'])} |")
    print("JSON", json.dumps({"means": r, "ci": c, "queries": nq}))
