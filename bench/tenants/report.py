"""Print the NB3 tables (markdown) from results.jsonl files: python report.py results.jsonl [more.jsonl ...]"""
import json
import sys

rows = {}
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        rows.setdefault(r["tag"], {}).setdefault(r["phase"], r)

def g(d, *k, default="-"):
    for x in k:
        if not isinstance(d, dict) or x not in d:
            return default
        d = d[x]
    return d

print("| Run | Tenants loaded | Load s | Failure | RSS GB after load | Open fds | Hot p50/p90 ms | Tail p50/p90 ms | Tail first-touch p50/p90 | qps | recall@10 hot/tail | New tenant 40 rows s | 2,500 rows s | Delete s (medium) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for tag, p in rows.items():
    ld, sn, tr = p.get("load", {}), p.get("snap", {}), p.get("traffic", {})
    rc, nt, dl = p.get("recall", {}), p.get("newtenant", {}), p.get("delete", {})
    fail = g(ld, "failure", default=None)
    ft = [v for k, v in g(tr, "by_class", default={}).items() if k.startswith("tail_first|vec")]
    print("| {} | {} | {} | {} | {} | {} | {}/{} | {}/{} | {} | {} | {}/{} | {} | {} | {} |".format(
        tag, g(ld, "loaded"), (g(ld, "samples", default=[{}])[-1].get("elapsed_s", g(ld, "seconds")) if ld else "-"),
        ("at %s tenants: %s" % (fail["at_tenants"], fail["error"][:60])) if fail else "none",
        round(g(sn, "rss_mb", default=0) / 1024, 1) if sn else "-", g(sn, "open_fds"),
        g(tr, "hot_all", "p50_ms"), g(tr, "hot_all", "p90_ms"), g(tr, "tail_all", "p50_ms"), g(tr, "tail_all", "p90_ms"),
        ("%s/%s" % (ft[0]["p50_ms"], ft[0]["p90_ms"])) if ft else "-", g(tr, "qps"),
        g(rc, "hot_recall10"), g(rc, "tail_recall10"),
        g(nt, "small_40_rows", "create_fill_s"), g(nt, "large_2500_rows", "create_fill_s"),
        g(dl, "medium", "delete_s")))
