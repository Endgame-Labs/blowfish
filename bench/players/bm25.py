"""BM25 on MS MARCO passages, one engine at a time: load, then measure.

Usage:
  uv run --group others python -I bm25.py load ENGINE CORPUS.jsonl [--limit N]
  uv run --group others python -I bm25.py measure ENGINE --queries Q.json --mrr-queries M.json --truth T.json --tag TAG [--out F]

ENGINE is blowfish, opensearch, paradedb, lancedb, or qdrant. Connection settings come from the environment:
BM25_URL (HTTP engines; blowfish and OpenSearch), BM25_DSN (ParadeDB), BM25_DB (LanceDB directory), and BM25_NS
(namespace, index, or table name; default `msmarco`).

load reads the Tevatron corpus (`{"id": row, "docid": ..., "text": ...}` per line). Document id is the row number.
measure runs: quality over the 1,000 dev queries (overlap@10 against `bm25_truth.py`'s exact BM25, k1 1.2, b 0.75),
MRR@10 over the dev queries whose relevant passage is in the corpus, one warm-up pass, warm latency at one client
(p50, p90), and q/s at 16 clients (separate processes with one keep-alive connection each; threads for LanceDB, which
runs in-process).
"""
import argparse, http.client, json, multiprocessing as mp, os, queue, time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
NS = os.environ.get("BM25_NS", "msmarco")
TOP = 10


class Searcher:
    def __init__(self, engine):
        self.engine = engine
        if engine in ("blowfish", "opensearch", "qdrant"):
            u = urlparse(os.environ["BM25_URL"])
            self.conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
        elif engine == "paradedb":
            import psycopg

            self.conn = psycopg.connect(os.environ["BM25_DSN"], autocommit=True)
        elif engine == "lancedb":
            import lancedb

            self.tbl = lancedb.connect(os.environ["BM25_DB"]).open_table(NS)

    def body(self, text):
        e = self.engine
        if e == "blowfish":
            b = {"rank_by": ["text", "BM25", text], "top_k": TOP, "include_attributes": ["id"]}
            if os.environ.get("BM25_CONSISTENCY") == "eventual":  # the default is strong
                b["consistency"] = {"level": "eventual"}
            return "/v2/namespaces/%s/query" % NS, b
        if e == "opensearch":
            return f"/{NS}/_search", {"size": TOP, "_source": False, "query": {"match": {"text": text}}}
        if e == "qdrant":
            from qdrant_bm25 import query_body

            return query_body(NS, text, TOP)
        return text

    def encode(self, text):
        b = self.body(text)
        if isinstance(b, tuple):
            return b[0], json.dumps(b[1]).encode()
        return b

    def run(self, enc):
        e = self.engine
        if e == "paradedb":
            rows = self.conn.execute(
                f"SELECT id FROM {NS} WHERE text ||| %s ORDER BY pdb.score(id) DESC LIMIT {TOP}", (enc,), prepare=True
            ).fetchall()
            return [r[0] for r in rows]
        if e == "lancedb":
            t = self.tbl.search(enc, query_type="fts").select(["id"]).limit(TOP).to_arrow()
            return t.column("id").to_pylist()
        path, data = enc
        self.conn.request("POST", path, data, {"Content-Type": "application/json"})
        r = self.conn.getresponse()
        raw = r.read()
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {raw[:300]!r}")
        d = json.loads(raw)
        if e == "blowfish":
            return [int(x["id"]) for x in d["rows"]]
        if e == "opensearch":
            return [int(x["_id"]) for x in d["hits"]["hits"]]
        return [int(x["id"]) for x in d["result"]["points"]]


def worker(engine, encs, cpus, start, out):
    try:
        if cpus:
            os.sched_setaffinity(0, cpus)
        s = Searcher(engine)
        s.run(encs[0])
        while time.time() < start:
            time.sleep(0.0005)
        for e in encs:
            s.run(e)
        out.put((True, time.time()))
    except Exception as error:
        out.put((False, repr(error)))


def qps(engine, encs, clients, cpus):
    if engine == "lancedb":
        import threading

        s = [Searcher(engine) for _ in range(clients)]
        barrier = threading.Barrier(clients + 1)

        def run(k):
            barrier.wait()
            for e in encs[k::clients]:
                s[k].run(e)

        ths = [threading.Thread(target=run, args=(k,)) for k in range(clients)]
        [t.start() for t in ths]
        barrier.wait()
        t0 = time.perf_counter()
        [t.join() for t in ths]
        return len(encs) / (time.perf_counter() - t0)
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    start = time.time() + 1.0 + 0.05 * clients
    ps = [ctx.Process(target=worker, args=(engine, encs[k::clients], cpus, start, out)) for k in range(clients)]
    [p.start() for p in ps]
    ends = []
    try:
        while len(ends) < len(ps):
            try:
                ok, v = out.get(timeout=1)
            except queue.Empty:
                continue
            if not ok:
                raise RuntimeError(v)
            ends.append(v)
    finally:
        [p.terminate() for p in ps if p.is_alive()]
        [p.join() for p in ps]
    return len(encs) / (max(ends) - start)


def load_rows(corpus, limit):
    with open(corpus) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                return
            r = json.loads(line)
            yield r["id"], r["text"]


def load(a):
    e, ns = a.engine, NS
    t0 = time.monotonic()
    if e == "blowfish":
        import httpx
        from concurrent.futures import ThreadPoolExecutor

        c = httpx.Client(base_url=os.environ["BM25_URL"], timeout=600)
        schema = {"text": {"type": "string", "full_text_search": True}}
        batches = []
        cur = []
        for i, t in load_rows(a.corpus, a.limit):
            cur.append({"id": i, "text": t})
            if len(cur) == 5000:
                batches.append(cur); cur = []
        if cur:
            batches.append(cur)

        def send(arg):
            k, rows = arg
            body = {"upsert_rows": rows}
            if k == 0:
                body["schema"] = schema
            while True:
                r = c.post(f"/v2/namespaces/{ns}", json=body)
                if r.status_code == 429:
                    time.sleep(0.5); continue
                r.raise_for_status(); return

        send((0, batches[0]))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(send, list(enumerate(batches))[1:]))
    elif e == "opensearch":
        import httpx

        c = httpx.Client(base_url=os.environ["BM25_URL"], timeout=3600)
        c.delete(f"/{ns}")
        c.put(f"/{ns}", json={"settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"}},
                              "mappings": {"properties": {"text": {"type": "text"}}}}).raise_for_status()
        buf = []

        def flush():
            r = c.post(f"/{ns}/_bulk", content=("\n".join(buf) + "\n").encode(), headers={"content-type": "application/x-ndjson"})
            assert r.status_code == 200, r.text[:500]
            assert not r.json()["errors"], str(r.json())[:500]
            buf.clear()

        for i, t in load_rows(a.corpus, a.limit):
            buf += [json.dumps({"index": {"_id": str(i)}}), json.dumps({"text": t})]
            if len(buf) >= 10000:
                flush()
        if buf:
            flush()
        c.post(f"/{ns}/_refresh").raise_for_status()
        c.post(f"/{ns}/_forcemerge", params={"max_num_segments": 1}).raise_for_status()
        c.put(f"/{ns}/_settings", json={"index": {"refresh_interval": "1s"}})
    elif e == "paradedb":
        import psycopg

        with psycopg.connect(os.environ["BM25_DSN"], autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS pg_search")
            conn.execute(f"DROP TABLE IF EXISTS {ns}")
            conn.execute(f"CREATE TABLE {ns} (id bigint PRIMARY KEY, text text)")
            with conn.cursor() as cur, cur.copy(f"COPY {ns} (id, text) FROM STDIN") as copy:
                for i, t in load_rows(a.corpus, a.limit):
                    copy.write_row((i, t))
            t1 = time.monotonic()
            conn.execute(f"CREATE INDEX {ns}_bm25 ON {ns} USING bm25 (id, text) WITH (key_field='id')")
            print(f"bm25 index built in {time.monotonic() - t1:.0f}s", flush=True)
            conn.execute(f"VACUUM ANALYZE {ns}")
    elif e == "lancedb":
        import lancedb, pyarrow as pa

        db = lancedb.connect(os.environ["BM25_DB"])
        ids, texts = [], []
        for i, t in load_rows(a.corpus, a.limit):
            ids.append(i); texts.append(t)
        tbl = db.create_table(ns, data=pa.table({"id": pa.array(ids, pa.int64()), "text": texts}), mode="overwrite")
        t1 = time.monotonic()
        tbl.create_fts_index("text", replace=True)
        print(f"fts index built in {time.monotonic() - t1:.0f}s", flush=True)
    elif e == "qdrant":
        from qdrant_bm25 import load as qload

        qload(os.environ["BM25_URL"], ns, load_rows(a.corpus, a.limit))
    print(f"loaded in {time.monotonic() - t0:.0f}s", flush=True)


def measure(a):
    qs = json.load(open(a.queries))
    mrr_qs = json.load(open(a.mrr_queries))
    truth = json.load(open(a.truth))
    s = Searcher(a.engine)
    res = {"engine": a.engine, "tag": a.tag, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    got = [s.run(s.encode(q["text"])) for q in qs]
    over = [len(set(g) & set(truth[str(q["id"])]["ids"])) / max(1, len(truth[str(q["id"])]["ids"])) for g, q in zip(got, qs) if truth[str(q["id"])]["ids"]]
    res["overlap10_vs_exact"] = round(float(np.mean(over)), 4)
    rr = []
    for q in mrr_qs:
        ids = s.run(s.encode(q["text"]))[:10]
        rel = set(q["rel"])
        rr.append(next((1 / (k + 1) for k, d in enumerate(ids) if d in rel), 0.0))
    res["mrr10"] = round(float(np.mean(rr)), 4)
    res["mrr_queries"] = len(rr)
    encs = [s.encode(q["text"]) for q in qs]
    for e in encs:  # warm-up pass
        s.run(e)
    t = []
    for e in encs:
        t0 = time.perf_counter()
        s.run(e)
        t.append((time.perf_counter() - t0) * 1000)
    res["p50_ms"], res["p90_ms"] = [round(float(np.percentile(t, x)), 1) for x in (50, 90)]
    cpus = {int(x) for x in a.cpus.split(",") if x}
    res["qps16"] = round(qps(a.engine, encs, 16, cpus), 1)
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["load", "measure"])
    p.add_argument("engine", choices=["blowfish", "opensearch", "paradedb", "lancedb", "qdrant"])
    p.add_argument("corpus", nargs="?", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--queries", type=Path); p.add_argument("--mrr-queries", type=Path); p.add_argument("--truth", type=Path)
    p.add_argument("--tag", default=""); p.add_argument("--out", type=Path); p.add_argument("--cpus", default="6,7")
    a = p.parse_args()
    load(a) if a.cmd == "load" else measure(a)


if __name__ == "__main__":
    main()
