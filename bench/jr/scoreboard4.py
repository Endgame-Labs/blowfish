"""JR4 scoreboard: Config B (shipped fused blend, depth 50, prompt s1, E5 task description on both sides), BM25 first stage.

    scoreboard4.py <dataset> [<dataset> ...]      prints one markdown row each (and a JSON line) to stdout

The opponent per dataset is in `opponents.json` under JR_WORK (chosen on dev; the default is voyage-3 when a dataset has no dev split).
CIs are paired bootstraps over queries (10,000 resamples). A win is a 95% CI that excludes 0 (above).
"""

import json
import sys

import numpy as np

import common as C
import fuse as F
import jr as J

DEFAULT_OPP = "voyage/rerank-3"


def fmt(m, lo, hi):
    return f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})"


def verdict(lo, hi):
    return "**Win**" if lo > 0 else "**Loss**" if hi < 0 else ("Lead (n.s.)" if (lo + hi) > 0 else "Behind (n.s.)")


def mrr10(order: dict[str, list[str]], qrels) -> dict[str, float]:
    out = {}
    for q, ids in order.items():
        rel = {d for d, s in qrels.get(q, {}).items() if s > 0}
        out[q] = next((1 / (i + 1) for i, d in enumerate(ids[:10]) if d in rel), 0.0)
    return out


def jev_orders(data, how, param):
    out = {}
    for q, r in data.items():
        s = [F.extract(a, "noul") for a in r["answers"]]
        out[q] = (F.order_docs(r["ids"], s, how, param) if r["ids"] else []) + r["empty"]
    return out


def tpuf_orders(ds, name, cands, how, param):
    out = {}
    for q, rows in F.tpuf_scores(ds, "test", name).items():
        s = dict(rows)
        keep = [d for d in cands[q][:50] if d in s]
        empty = [d for d in cands[q][:50] if d not in s]
        raw = np.array([s[d] for d in keep])
        v = F.minmax(raw) if how != "raw" else raw
        out[q] = (F.order_docs(keep, v, how, param) if keep else []) + empty
    return out


def row(ds, opp):
    data = F.load(ds, "test", "s1", 50, "inst")
    qids = list(data)
    first = F.first_stage(ds, "test", qids)
    raw = F.evaluate(ds, "test", data, "noul", "raw")
    fused = F.evaluate(ds, "test", data, "noul", "convex", 0.5)
    name = f"tpuf-{opp.replace('/', '_')}-bm25-d50-inst"
    o = F.evaluate_tpuf(ds, "test", name)
    of = F.evaluate_tpuf(ds, "test", name, "convex", 0.5)
    g = lambda d: [d[q] for q in qids]  # noqa: E731
    r = {
        "ds": ds, "n": len(qids), "opp": opp, "first": float(np.mean(g(first))), "jev_raw": float(np.mean(g(raw))), "fused": float(np.mean(g(fused))),
        "opp_raw": float(np.mean(g(o))), "opp_fused": float(np.mean(g(of))),
        "fused_vs_opp": F.bootstrap(g(fused), g(o)), "fused_vs_oppfused": F.bootstrap(g(fused), g(of)),
        "fused_vs_first": F.bootstrap(g(fused), g(first)), "jevraw_vs_opp": F.bootstrap(g(raw), g(o)), "fused_vs_jevraw": F.bootstrap(g(fused), g(raw)),
    }
    if ds == "msmarco":  # the official metric is MRR@10
        qrels = C.load_qrels(ds, C.SPLITS[ds]["test"])
        cands = J.load_cands(ds, "test", "bm25")
        fo = jev_orders(data, "convex", 0.5)
        po = tpuf_orders(ds, name, cands, "raw", None)
        pf = tpuf_orders(ds, name, cands, "convex", 0.5)
        m = {k: mrr10(v, qrels) for k, v in {"first": {q: cands[q][:50] for q in qids}, "fused": fo, "opp": po, "oppfused": pf}.items()}
        r["mrr10"] = {k: float(np.mean([v[q] for q in qids])) for k, v in m.items()}
        r["mrr_fused_vs_opp"] = F.bootstrap([m["fused"][q] for q in qids], [m["opp"][q] for q in qids])
    return r


if __name__ == "__main__":
    opps = json.loads((C.WORK / "opponents.json").read_text()) if (C.WORK / "opponents.json").exists() else {}
    for ds in sys.argv[1:]:
        r = row(ds, opps.get(ds, DEFAULT_OPP))
        print(f"| {ds} | {r['n']:,} | {r['first']:.4f} | {r['jev_raw']:.4f} | {r['fused']:.4f} | {r['opp']} | {r['opp_raw']:.4f} | {fmt(*r['fused_vs_opp'])} | {verdict(*r['fused_vs_opp'][1:])} | "
              f"{r['opp_fused']:.4f} | {fmt(*r['fused_vs_oppfused'])} | {verdict(*r['fused_vs_oppfused'][1:])} | {fmt(*r['fused_vs_first'])} | {fmt(*r['jevraw_vs_opp'])} |")
        if "mrr10" in r:
            print("MRR@10", json.dumps(r["mrr10"]), "fused vs opp", fmt(*r["mrr_fused_vs_opp"]))
        print("JSON", json.dumps(r, default=float))
