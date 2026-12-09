"""Scoreboard: every test run per dataset, with paired-bootstrap CIs of blowfish + Jev against the dev-chosen opponent.

Usage: scoreboard.py [dataset ...]. Opponent rule: the model that won that dataset's dev split; datasets with no
dev split use the model with the best mean over the dev splits that exist (OPPONENT below, chosen from LOG.md).
"""
import json
import sys

import boot
import common as C
import jr

OPPONENT = {
    "scifact": "zeroentropy_zerank-2", "nfcorpus": "zeroentropy_zerank-2", "fiqa": "voyage_rerank-3",
    "quora": None,  # set from Quora dev once it has run
}
DEFAULT_OPPONENT = "voyage_rerank-3"
TEST_ORDER = ["scifact", "nfcorpus", "fiqa", "arguana", "scidocs", "trec-covid", "webis-touche2020", "quora"]


def first_stage_scores(ds, mode, qrels_ids):
    cands = jr.load_cands(ds, "test", mode)
    qrels = C.load_qrels(ds, C.SPLITS[ds]["test"])
    qids = C.split_queries(ds, "test")
    m = C.ndcg10(C.ranked_run({q: cands.get(q, []) for q in qids}), qrels, ds, qids)
    return m


def main(dss):
    for ds in dss:
        d = C.WORK / "runs" / ds / "test"
        runs = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")}
        bf = next((r for n, r in runs.items() if n.startswith("bf-")), None)
        if not bf:
            continue
        mode = bf["first_stage"]
        fs = first_stage_scores(ds, mode, None)
        opp = (OPPONENT.get(ds) or DEFAULT_OPPONENT)
        print(f"## {ds} ({bf['queries']} queries, first stage {mode}): first stage {fs['ndcg@10']:.4f}, blowfish+Jev {bf['ndcg@10']:.4f}")
        for n, r in sorted(runs.items()):
            if n.startswith("tpuf-"):
                m, lo, hi, nq = boot.paired(bf["per_query"], r["per_query"])
                tag = " <- dev-chosen opponent" if opp in n else ""
                print(f"   {n}: {r['ndcg@10']:.4f}; Jev minus it {m:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}){tag}; p50/p90 {r['p50_ms']:.0f}/{r['p90_ms']:.0f} ms")
        m, lo, hi, _ = boot.paired(bf["per_query"], fs["per_query"])
        print(f"   Jev minus first stage {m:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}); Jev p50/p90 {bf['p50_ms']:.0f}/{bf['p90_ms']:.0f} ms; {bf['tokens_per_query']:.0f} tokens/query")


if __name__ == "__main__":
    main(sys.argv[1:] or TEST_ORDER)
