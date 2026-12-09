import json, common as C
NAME = {"scifact":"SciFact","nfcorpus":"NFCorpus","fiqa":"FiQA-2018","arguana":"ArguAna","scidocs":"SCIDOCS","trec-covid":"TREC-COVID","webis-touche2020":"Touché-2020 (v2)","quora":"Quora"}
SHORT = {"zeroentropy/zerank-2":"zerank-2","voyage/rerank-3":"voyage-3","cohere/rerank-v3.5":"cohere v3.5"}
OPP = {"scifact":"zeroentropy/zerank-2","nfcorpus":"zeroentropy/zerank-2","fiqa":"voyage/rerank-3","quora":"cohere/rerank-v3.5"}
def f(t): return f"{t[0]:+.3f} ({t[1]:+.3f} to {t[2]:+.3f})"
def verdict(t): return "**Win**" if t[1] > 0 else ("**Loss**" if t[2] < 0 else ("Lead (n.s.)" if t[0] > 0 else "Behind (n.s.)"))
for tag in ("plain", "inst"):
    rows = json.load(open(C.WORK / f"scoreboard3-{tag}.json"))
    print(f"\n#### {tag}\n")
    print("| Benchmark | Queries | First stage | Jev alone | blowfish + Jev (fused) | Opponent | Opponent nDCG@10 | Fused minus opponent (95% CI) | Result | Opponent + same fusion | Fused minus opponent fused (95% CI) | Result |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    wins = fwins = 0
    for r in rows:
        m = OPP.get(r["ds"], "voyage/rerank-3")
        if tag == "inst" and r["ds"] == "quora": m = "voyage/rerank-3"
        o = r["opps"][m]
        wins += o["jev_f_vs_raw"][1] > 0; fwins += o["jev_f_vs_fused"][1] > 0
        print(f"| {NAME[r['ds']]} | {r['n']:,} | {r['fs']:.4f}{' (BM25)' if r['ds']=='webis-touche2020' else ''} | {r['raw']:.4f} | {r['fused']:.4f} | {SHORT[m]} | {o['raw']:.4f} | {f(o['jev_f_vs_raw'])} | {verdict(o['jev_f_vs_raw'])} | {o['fused']:.4f} | {f(o['jev_f_vs_fused'])} | {verdict(o['jev_f_vs_fused'])} |")
    n = len(rows)
    print(f"\nwins vs opponent: {wins}; vs fused opponent: {fwins}; means: first {sum(r['fs'] for r in rows)/n:.4f}, jev raw {sum(r['raw'] for r in rows)/n:.4f}, fused {sum(r['fused'] for r in rows)/n:.4f}")
    print("\nFused minus first stage / fused minus Jev alone:")
    for r in rows: print(f"- {NAME[r['ds']]}: {f(r['fused_vs_first'])} / {f(r['fused_vs_raw'])}")
    print("\nBoth opponents:")
    for r in rows:
        for m, o in r["opps"].items(): print(f"- {NAME[r['ds']]} {SHORT[m]}: raw {o['raw']:.4f}, fused {o['fused']:.4f}; Jev fused minus raw {f(o['jev_f_vs_raw'])}, minus fused {f(o['jev_f_vs_fused'])}")
