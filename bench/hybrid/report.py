"""Print markdown tables from results.jsonl files.

python report.py results/blowfish.jsonl results/opensearch.jsonl ...   one table per shape, one row per engine
"""

import json
import sys

SHAPES = ["bm25", "vector", "hybrid", "boost"]
f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"


def rows_of(paths):
    return [json.loads(line) for p in paths for line in open(p)]


def table(rows, shape, with_rows=False, server=False):
    rs = [r for r in rows if r["shape"] == shape]
    if not rs:
        return ""
    head = "| Engine |" + (" Rows |" if with_rows else "")
    head += " nDCG@10 | recall@100 | p50 ms | p90 ms | q/s, 16 clients | Peak RSS GiB | Hydrated p50 / p90 ms | Hydrated q/s |"
    out = [head, "|---|" + ("---|" if with_rows else "") + "---|" * 8]
    for r in rs:
        q, i, h = r["quality"], r["latency_id"], r["latency_hydrated"]
        r100 = q.get("recall100_qrels_leg100", q["recall100_qrels"])
        qps = next(v for k, v in r.items() if k.startswith("qps") and k.endswith("_id"))
        qh = next(v for k, v in r.items() if k.startswith("qps") and k.endswith("_hydrated"))
        rss = max((r.get(k) or 0) for k in ("rss_gib_quality", "rss_gib_id", "rss_gib_hydrated")) or None
        lat = f"{f(i['p50'])} | {f(i['p90'])}"
        if server and "server_p50" in i:
            lat = f"{f(i['p50'])} (server {f(i['server_p50'])}) | {f(i['p90'])} (server {f(i['server_p90'])})"
        cells = [r["engine"]] + ([r["rows"]] if with_rows else [])
        out.append("| " + " | ".join(cells) + f" | {q['ndcg10']:.4f} | {r100:.4f} | {lat} | {f(qps)} | {f(rss, 2)} | "
                   f"{f(h['p50'])} / {f(h['p90'])} | {f(qh)} |")
    return "\n".join(out)


if __name__ == "__main__":
    rows = rows_of(sys.argv[1:])
    for shape in SHAPES:
        t = table(rows, shape, with_rows=True)
        if t:
            print(f"\n### {shape}\n\n{t}")
