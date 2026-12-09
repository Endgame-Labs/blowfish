"""JR4: BM25 first stage on blowfish for corpora over 1M docs (no embeddings), and the candidate-text subset.

    big.py prep-msmarco            # TREC-DL 2019 and 2020 data from the official sources; links the corpus
    big.py ingest <ds>             # stream the corpus into the local blowfish namespace, wait until indexed
    big.py stage <ds> --splits dev test [--limit 100]    # BM25 top 100 per query, scored; also saves candidate texts
    big.py drop <ds>               # delete the namespace (frees disk)

A dataset in `common.NS_OF` shares another dataset's namespace. Candidate files have the layout `jr.py firststage` writes
(`cand/<ds>/<split>-bm25.jsonl`), so the rest of the harness runs unchanged.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

import common as C
import jr as J

DEPTH = 100


def clip(text: str, limit: int = 4000) -> str:
    """The first stage's query: blowfish refuses a full-text query over 8,192 bytes (long BRIGHT posts; 4,000 leaves room, since 8,000 still failed on one query), so cut at a word boundary.
    Both rerankers still get the whole query."""
    b = text.encode()
    return text if len(b) <= limit else b[:limit].decode(errors="ignore").rsplit(" ", 1)[0]


def ns_of(ds: str) -> str:
    return "jr-" + C.NS_OF.get(ds, ds)


def corpus_ds(ds: str) -> str:
    return C.NS_OF.get(ds, ds)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def post(path, body, timeout=600):
    for attempt in range(40):
        try:
            r = httpx.post(f"{C.BF_URL}{path}", json=body, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                log(f"POST {path}: HTTP {r.status_code} {r.text[:120]}")
                time.sleep(min(2**attempt, 20))
                continue
            r.raise_for_status()
            return r.json()
        except httpx.TransportError as e:
            log(f"POST {path}: {e!r}")
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"POST {path} kept failing")


def index_status(ns):
    r = httpx.get(f"{C.BF_URL}/v2/namespaces/{ns}/metadata", timeout=60)
    r.raise_for_status()
    j = r.json()
    return j.get("index", {}), j.get("approx_row_count")


def cmd_ingest(a):
    ds = corpus_ds(a.dataset)
    ns = ns_of(a.dataset)
    path = C.WORK / "data" / ds / "corpus.jsonl"
    t0 = time.time()
    n = 0
    # BEIR ids can pass blowfish's 64-byte limit (DBPedia titles), so a row's id is its line number; ids.txt maps back.
    with open(path) as f, open(C.WORK / "data" / ds / "ids.txt", "w") as g:
        for line in f:
            g.write(str(json.loads(line)["_id"]) + "\n")

    def send(rows, first):
        body = {"upsert_rows": rows}
        if first:
            body["schema"] = {"text": {"type": "string", "full_text_search": True}}
        post(f"/v2/namespaces/{ns}", body)

    # The first batch carries the schema; the rest are sent by a small pool, bounded so the reader cannot run ahead.
    with ThreadPoolExecutor(a.clients) as ex, open(path) as f:
        pending = []
        batch = []
        first = True
        for line in f:
            r = json.loads(line)
            batch.append({"id": n + len(batch), "text": C.doc_text(r.get("title"), r.get("text"))})
            if len(batch) == a.batch:
                if first:
                    send(batch, True)
                    first = False
                else:
                    pending.append(ex.submit(send, batch, False))
                n += len(batch)
                batch = []
                while len(pending) > a.clients * 2:
                    pending.pop(0).result()
                if n % 500_000 < a.batch:
                    log(f"{ds}: {n} rows, {time.time() - t0:.0f}s")
        if batch:
            pending.append(ex.submit(send, batch, first))
            n += len(batch)
        for p in pending:
            p.result()
    log(f"{ds}: loaded {n} rows in {time.time() - t0:.0f}s ({n / (time.time() - t0):.0f}/s); waiting for the index")
    while True:
        idx, rows = index_status(ns)
        if idx.get("status") == "up-to-date":
            break
        time.sleep(10)
    log(f"{ds}: indexed, {rows} rows, {time.time() - t0:.0f}s total")
    C.log_config("big-ingest", {"dataset": ds, "rows": n, "secs": round(time.time() - t0)})


def cmd_stage(a):
    ds = a.dataset
    ns = ns_of(ds)
    queries = C.load_queries(ds)
    beir_ids = (C.WORK / "data" / corpus_ds(ds) / "ids.txt").read_text().split("\n")
    ex_file = C.WORK / "data" / ds / "excluded.json"  # BRIGHT: documents removed from a query's ranking
    excluded = json.loads(ex_file.read_text()) if ex_file.exists() else {}
    out = C.WORK / "cand" / ds
    out.mkdir(parents=True, exist_ok=True)
    need: set[str] = set()
    for which in a.splits:
        qids = C.split_queries(ds, which, a.limit if which == "dev" else None)
        qrels = C.load_qrels(ds, C.SPLITS[ds][which])

        def one(q):
            t = time.perf_counter()
            ex = set(excluded.get(q, ()))
            r = post(f"/v2/namespaces/{ns}/query", {"rank_by": ["text", "BM25", clip(queries[q])], "top_k": min(DEPTH + len(ex), 10000)})
            ids = [d for d in (beir_ids[int(x["id"])] for x in r["rows"]) if d not in ex][:DEPTH]
            return q, ids, (time.perf_counter() - t) * 1000

        with ThreadPoolExecutor(a.clients) as ex:
            res = list(ex.map(one, qids))
        per = {q: ids for q, ids, _ in res}
        m = C.ndcg10(C.ranked_run(per), qrels, ds, qids)
        summary = {"bm25": {k: round(m[k], 4) for k in ("ndcg@10", "recall@100", "queries")}, "p50_ms": round(C.pct([ms for *_, ms in res], 50), 1), "p90_ms": round(C.pct([ms for *_, ms in res], 90), 1)}
        with open(out / f"{which}-bm25.jsonl", "w") as f:
            for q in qids:
                f.write(json.dumps({"qid": q, "ids": per[q]}) + "\n")
        for ids in per.values():
            need.update(ids)
        log(f"{ds} {which} BM25 first stage: {json.dumps(summary)}")
        C.log_config("firststage", {"dataset": ds, "split": which, "queries": len(qids), "mode": "bm25", "depth": DEPTH, "result": summary})
    # Union with any earlier split's candidates, then keep just those docs' texts (so the rest of the harness never loads the corpus).
    for p in out.glob("*-bm25.jsonl"):
        for line in open(p):
            need.update(json.loads(line)["ids"])
    n = 0
    with open(C.WORK / "data" / corpus_ds(ds) / "corpus.jsonl") as f, open(out / "corpus.sub.jsonl", "w") as g:
        for line in f:
            r = json.loads(line)
            if str(r["_id"]) in need:
                g.write(json.dumps({"_id": str(r["_id"]), "text": C.doc_text(r.get("title"), r.get("text"))}) + "\n")
                n += 1
    log(f"{ds}: saved {n} candidate texts")


def cmd_drop(a):
    r = httpx.delete(f"{C.BF_URL}/v2/namespaces/{ns_of(a.dataset)}", timeout=600)
    log("drop", ns_of(a.dataset), r.status_code)


def cmd_prep_msmarco(a):
    """TREC-DL 2019 (BEIR's msmarco test qrels) and 2020 (NIST qrels and the track's queries); each as its own dataset dir."""
    base = C.WORK / "data"
    ms = base / "msmarco"
    allq = {}
    for line in open(ms / "queries.jsonl"):
        r = json.loads(line)
        allq[str(r["_id"])] = r["text"]
    dl20 = base / "msmarco-dl20"
    (dl20 / "qrels").mkdir(parents=True, exist_ok=True)
    q = httpx.get("https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-test2020-queries.tsv.gz", follow_redirects=True, timeout=300)
    q.raise_for_status()
    q20 = dict(l.split("\t", 1) for l in gzip.decompress(q.content).decode().strip().split("\n"))
    qr = httpx.get("https://trec.nist.gov/data/deep/2020qrels-pass.txt", follow_redirects=True, timeout=300)
    qr.raise_for_status()
    with open(dl20 / "qrels" / "test.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for l in qr.text.strip().split("\n"):
            qid, _, did, rel = l.split()
            f.write(f"{qid}\t{did}\t{rel}\n")
    with open(dl20 / "queries.jsonl", "w") as f:
        for k, v in q20.items():
            f.write(json.dumps({"_id": k, "text": v.strip()}) + "\n")
    dl19 = base / "msmarco-dl19"
    (dl19 / "qrels").mkdir(parents=True, exist_ok=True)
    (dl19 / "qrels" / "test.tsv").write_bytes((ms / "qrels" / "test.tsv").read_bytes())
    with open(dl19 / "queries.jsonl", "w") as f:
        ids = {l.split("\t")[0] for l in open(dl19 / "qrels" / "test.tsv").read().strip().split("\n")[1:]}
        for k in sorted(ids):
            f.write(json.dumps({"_id": k, "text": allq[k]}) + "\n")
    for d in (dl19, dl20):
        link = d / "corpus.jsonl"
        if not link.exists():
            link.symlink_to(ms / "corpus.jsonl")
    log("prepared msmarco-dl19 and msmarco-dl20")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    s = sp.add_parser("ingest")
    s.add_argument("dataset")
    s.add_argument("--clients", type=int, default=6)
    s.add_argument("--batch", type=int, default=2000)
    s.set_defaults(fn=cmd_ingest)
    s = sp.add_parser("stage")
    s.add_argument("dataset")
    s.add_argument("--splits", nargs="+", default=["dev", "test"])
    s.add_argument("--limit", type=int, default=100)
    s.add_argument("--clients", type=int, default=8)
    s.set_defaults(fn=cmd_stage)
    s = sp.add_parser("drop")
    s.add_argument("dataset")
    s.set_defaults(fn=cmd_drop)
    s = sp.add_parser("prep-msmarco")
    s.set_defaults(fn=cmd_prep_msmarco)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
