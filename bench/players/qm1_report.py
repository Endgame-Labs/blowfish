"""Round QM1: print one line per run of qm1.jsonl, and the paired medians.

python3 qm1_report.py qm1.jsonl [LABEL_PREFIX ...]
Labels look like cold-base-1, cold-c1-2 (mode, arm, repeat). Peak is VmHWM at the end of the run (the build included), steady
is VmRSS after the graph finished and the recall passes ran, and "end" is VmRSS after the last timed pass.
"""
import json
import statistics
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
want = sys.argv[2:]
rows = [r for r in rows if not want or any(r["label"].startswith(w) for w in want)]


def cell(r):
    out = {"label": r["label"]}
    out["peak"] = r["mem_vector_id"]["VmHWM"]
    out["steady"] = r["mem_after_quality"]["VmRSS"]
    out["end"] = r["mem_vector_id"]["VmRSS"]
    for key in ("hybrid_id", "hybrid_hydrated", "vector_id"):
        out[f"{key}_qps"] = r[f"q16_{key}"]["qps"]
        out[f"{key}_p90"] = r[f"latency_{key}"]["p90"]
        out[f"{key}_mi"] = round(r[f"q16_{key}"].get("instr_per_query", 0) / 1e6, 1)
    out["ndcg10"] = r["recall_hybrid"]["ndcg10"]
    out["r100"] = r["recall_hybrid"]["recall100_qrels"]
    out["vec_r10"] = r["recall_vector"].get("recall10_exact")
    out["graph_wait_s"] = r["graph_wait_s"]
    return out


cells = [cell(r) for r in rows]
if cells:
    keys = list(cells[0])
    print("\t".join(keys))
    for c in cells:
        print("\t".join(str(c[k]) for k in keys))
    groups = {}
    for c in cells:
        mode, arm = c["label"].split("-")[:2]
        groups.setdefault((mode, arm), []).append(c)
    print()
    for (mode, arm), cs in sorted(groups.items()):
        med = {k: round(statistics.median(c[k] for c in cs), 3) for k in keys if k != "label"}
        print(mode, arm, len(cs), med)
