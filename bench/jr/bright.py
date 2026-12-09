"""JR4: BRIGHT (xlangai/BRIGHT) as twelve BEIR-layout datasets `bright-<subset>`; one benchmark, scored as the mean over subsets.

    uv run --with pyarrow python bright.py prep      # download the parquet files, write data/bright-<subset>/ and excluded.json
Run it from this directory with JR_WORK set. Every subset's query set is its "examples" split; relevant docs are `gold_ids`;
`excluded_ids` (documents BRIGHT removes from a query's ranking) are dropped from the first-stage results by big.py.
"""
import io, json, os, sys
import httpx
import pyarrow.parquet as pq
import common as C

SUBSETS = ["biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow", "sustainable_living", "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems"]
HF = os.environ.get("JR_HF_URL", "https://huggingface.co") + "/datasets/xlangai/BRIGHT/resolve/main"


def table(kind, s):
    r = httpx.get(f"{HF}/{kind}/{s}-00000-of-00001.parquet", follow_redirects=True, timeout=600)
    r.raise_for_status()
    return pq.read_table(io.BytesIO(r.content)).to_pylist()


for s in SUBSETS:
    d = C.WORK / "data" / f"bright-{s}"
    if (d / "corpus.jsonl").exists():
        continue
    (d / "qrels").mkdir(parents=True, exist_ok=True)
    docs, ex = table("documents", s), table("examples", s)
    with open(d / "corpus.jsonl", "w") as f:
        for r in docs:
            f.write(json.dumps({"_id": r["id"], "title": "", "text": r["content"]}) + "\n")
    excl = {}
    with open(d / "queries.jsonl", "w") as f, open(d / "qrels" / "test.tsv", "w") as g:
        g.write("query-id\tcorpus-id\tscore\n")
        for r in ex:
            q = str(r["id"])
            f.write(json.dumps({"_id": q, "text": r["query"]}) + "\n")
            for gid in r["gold_ids"]:
                g.write(f"{q}\t{gid}\t1\n")
            e = [x for x in (r.get("excluded_ids") or []) if x != "N/A" and x != "-1"]
            if e:
                excl[q] = e
    (d / "excluded.json").write_text(json.dumps(excl))
    print(s, len(docs), "docs", len(ex), "queries", sum(map(len, excl.values())), "excluded", file=sys.stderr)
