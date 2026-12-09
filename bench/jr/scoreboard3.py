"""JR3 scoreboard: frozen config (s1, dense top 50, blend 0.5) on the official test splits; paired bootstrap against the dev-chosen opponent."""
import json, sys, numpy as np, common as C, jr as J, fuse as F, jr3

ORDER = ["scifact", "nfcorpus", "fiqa", "arguana", "scidocs", "trec-covid", "webis-touche2020", "quora"]
OPP = {"scifact": "zeroentropy/zerank-2", "nfcorpus": "zeroentropy/zerank-2", "fiqa": "voyage/rerank-3", "quora": "cohere/rerank-v3.5"}
DEFAULT_OPP = "voyage/rerank-3"
TAG = sys.argv[1] if len(sys.argv) > 1 else "plain"  # "inst": the published task description on both sides
if TAG == "inst":
    OPP = {k: v for k, v in OPP.items() if k != "quora"}  # cohere was not run with the instruction (spend): voyage-3 stands in on Quora


def fmt(m, lo, hi): return f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})"


def run(models_extra):
    rows = []
    for ds in ORDER:
        fs = jr3.fs_mode(ds, "test")
        data = F.load(ds, "test", "s1", 50, TAG)
        qids = list(data)
        first = F.first_stage(ds, "test", qids)
        raw = F.evaluate(ds, "test", data, "noul", "raw")
        fused = F.evaluate(ds, "test", data, "noul", "convex", 0.5)
        r = {"ds": ds, "n": len(qids), "fs": np.mean([first[q] for q in qids]), "raw": np.mean([raw[q] for q in qids]), "fused": np.mean([fused[q] for q in qids]), "opps": {}}
        r["fused_vs_raw"] = F.bootstrap([fused[q] for q in qids], [raw[q] for q in qids])
        r["fused_vs_first"] = F.bootstrap([fused[q] for q in qids], [first[q] for q in qids])
        r["raw_vs_first"] = F.bootstrap([raw[q] for q in qids], [first[q] for q in qids])
        models = [OPP.get(ds, DEFAULT_OPP)] + [m for m in models_extra if m != OPP.get(ds, DEFAULT_OPP)]
        for m in models:
            name = f"tpuf-{m.replace('/', '_')}-{fs}-d50" + ("-inst" if TAG == "inst" else "")
            try:
                F.tpuf_scores(ds, "test", name)
            except FileNotFoundError:
                continue
            o = F.evaluate_tpuf(ds, "test", name)
            of = F.evaluate_tpuf(ds, "test", name, "convex", 0.5)
            r["opps"][m] = {"raw": np.mean([o[q] for q in qids]), "fused": np.mean([of[q] for q in qids]),
                            "jev_f_vs_raw": F.bootstrap([fused[q] for q in qids], [o[q] for q in qids]),
                            "jev_f_vs_fused": F.bootstrap([fused[q] for q in qids], [of[q] for q in qids]),
                            "jev_raw_vs_raw": F.bootstrap([raw[q] for q in qids], [o[q] for q in qids])}
        rows.append(r)
    return rows


if __name__ == "__main__":
    rows = run(["voyage/rerank-3", "zeroentropy/zerank-2"])
    json.dump(rows, open(C.WORK / f"scoreboard3-{TAG}.json", "w"), default=float, indent=1)
    for r in rows:
        m = OPP.get(r["ds"], DEFAULT_OPP)
        o = r["opps"].get(m)
        line = f"| {r['ds']} | {r['n']} | {r['fs']:.4f} | {r['raw']:.4f} | {r['fused']:.4f} | {fmt(*r['fused_vs_first'])} |"
        if o:
            line += f" {m} | {o['raw']:.4f} | {fmt(*o['jev_f_vs_raw'])} | {o['fused']:.4f} | {fmt(*o['jev_f_vs_fused'])} |"
        print(line)
    for r in rows:
        for m, o in r["opps"].items():
            print(r["ds"], m, f"raw {o['raw']:.4f} fused {o['fused']:.4f}", "jevF-raw", fmt(*o["jev_f_vs_raw"]), "jevF-fused", fmt(*o["jev_f_vs_fused"]), "jevraw-raw", fmt(*o["jev_raw_vs_raw"]))
