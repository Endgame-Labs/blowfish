"""Print the NB3 tables (markdown) from one or more results.jsonl files: python summarize.py FILE..."""
import json
import sys

rows = {}
for arg in sys.argv[1:]:
    f, _, label = arg.partition(":")  # FILE or FILE:LABEL (LABEL replaces the tag)
    for line in open(f):
        r = json.loads(line)
        key = label or r["tag"]
        rows.setdefault(key, {})[r["phase"]] = r
        rows[key].setdefault("_all", []).append(r)


if "tpuf-paced" in rows:  # turbopuffer: traffic from the paced run, everything else from the first run
    rows["tpuf"]["traffic"] = rows.pop("tpuf-paced")["traffic"]


def g(d, *ks, default="n/a"):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


print("| Run | Tenants loaded | Load | RSS after load (GB) | Open fds | Hot p50 / p90 (ms) | Tail p50 / p90 (ms) | recall@10 hot / tail | New tenant 40 rows / 2,500 rows (s) | Delete medium tenant (s) | Query errors |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for tag, p in rows.items():
    ld, sn, tr, rc, nt, dl = (p.get(x, {}) for x in ("load", "snap", "traffic", "recall", "newtenant", "delete"))
    loaded = g(ld, "loaded")
    fail = g(ld, "failure", default=None)
    s = f"{loaded:,}" if isinstance(loaded, int) else "n/a"
    if fail:
        s += f" (failed at {fail['at_tenants']:,})"
    rss = g(sn, "rss_mb")
    rss = f"{rss / 1024:.1f}" if isinstance(rss, int) else "n/a"
    errs = sum(g(tr, "errors", default={}).values()) if tr else "n/a"
    print(f"| {tag} | {s} | {g(ld, 'seconds')} s | {rss} | {g(sn, 'open_fds')} | "
          f"{g(tr, 'hot_all', 'p50_ms')} / {g(tr, 'hot_all', 'p90_ms')} | {g(tr, 'tail_all', 'p50_ms')} / {g(tr, 'tail_all', 'p90_ms')} | "
          f"{g(rc, 'hot_recall10')} / {g(rc, 'tail_recall10')} | {g(nt, 'small_40_rows', 'create_fill_s')} / {g(nt, 'large_2500_rows', 'create_fill_s')} | "
          f"{g(dl, 'medium', 'delete_s')} | {errs} |")
