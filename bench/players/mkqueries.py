"""Build the MS MARCO query file: the 1,000 dev queries of bench/scale/data/bm25-msmarco.json, with their dev qrels.

Usage: uv run --with pyarrow python -I mkqueries.py WORKLOAD.json OUT.json [N=1000000]  (also writes OUT-mrr.json)
Fetches BEIR's MS MARCO queries and dev qrels from the Hugging Face Hub (public), matches the workload's query text
to a query id, and keeps the relevant passage ids (a passage id is its row number in the Tevatron corpus).
Queries with no dev qrel keep an empty `rel` list; MRR@10 is computed over queries that have a relevant passage
inside the loaded corpus.
"""
import json, sys, urllib.request

HUB = "https://huggingface.co/datasets/BeIR"


def get(url):
    import gzip
    with urllib.request.urlopen(url) as r:
        data = r.read()
    return (gzip.decompress(data) if url.endswith(".gz") else data).decode()


def main():
    work = json.load(open(sys.argv[1]))
    qrels = {}
    for line in get(f"{HUB}/msmarco-qrels/resolve/main/dev.tsv").splitlines()[1:]:
        q, d, s = line.split("\t")
        if int(s) > 0:
            qrels.setdefault(q, []).append(int(d))
    import io
    import pyarrow.parquet as pq

    raw = urllib.request.urlopen(f"{HUB}/msmarco/resolve/main/queries/queries-00000-of-00001.parquet").read()
    t = pq.read_table(io.BytesIO(raw)).to_pylist()
    by_text = {r["text"].strip().lower(): r["_id"] for r in t if r["_id"] in qrels}
    out = []
    for w in work:
        text = w["request"]["rank_by"][2].strip()
        qid = by_text.get(text.lower())
        out.append({"id": w["query_id"], "text": text, "rel": qrels.get(qid, [])})
    json.dump(out, open(sys.argv[2], "w"))
    # MRR@10 query set: every dev query with a relevant passage in the loaded corpus (the first N passages).
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1_000_000
    mrr = [{"id": 100000 + i, "text": r["text"], "rel": [d for d in qrels[r["_id"]] if d < n]}
           for i, r in enumerate(t) if r["_id"] in qrels and any(d < n for d in qrels[r["_id"]])]
    json.dump(mrr, open(sys.argv[2].replace(".json", "-mrr.json"), "w"))
    print(f"{len(mrr)} dev queries have a relevant passage in the first {n}")
    print(f"{len(out)} queries, {sum(1 for o in out if o['rel'])} with dev qrels")


if __name__ == "__main__":
    main()
