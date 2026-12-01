# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.28.1"]
# ///
"""Stream the first N MS MARCO passages into a running scale server (text only, one BM25 attribute).

Usage: uv run msmarco_load.py --base-url http://127.0.0.1:8300 --namespace NS --rows 1000000 [--hub-endpoint URL]
The corpus (Tevatron/msmarco-passage-corpus, corpus.jsonl.gz) is streamed and gunzipped on the fly; nothing is
kept on disk, and the download stops after N rows. Document id is the passage's docid. Writes retry on 429 and
transport errors; the schema rides on the first write. Warning: a writable server indexes, compacts, and collects garbage in EVERY
namespace under its storage prefix, so point it at a prefix that holds only the namespace being loaded. No credentials are read (the Hub endpoint may be a proxy).
"""
import argparse, json, time, zlib
from concurrent.futures import ThreadPoolExecutor

import httpx

PATH = "/datasets/Tevatron/msmarco-passage-corpus/resolve/main/corpus.jsonl.gz"


def lines(client, endpoint):
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    tail = b""
    with client.stream("GET", endpoint + PATH, follow_redirects=True) as r:
        r.raise_for_status()
        for chunk in r.iter_bytes(1 << 20):
            parts = (tail + dec.decompress(chunk)).split(b"\n")
            tail = parts.pop()
            yield from parts


def send(client, url, body):
    delay = 0.25
    while True:
        try:
            r = client.post(url, json=body)
        except httpx.TransportError:
            time.sleep(delay); delay = min(10, delay * 1.5); continue
        if r.status_code == 429:
            time.sleep(delay); delay = min(10, delay * 1.5); continue
        r.raise_for_status()
        return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8300")
    p.add_argument("--hub-endpoint", default="https://huggingface.co")
    p.add_argument("--namespace", required=True)
    p.add_argument("--rows", type=int, default=1_000_000)
    p.add_argument("--batch", type=int, default=5000)
    p.add_argument("--inflight", type=int, default=4)
    p.add_argument("--attrs", choices=["none", "plain", "filterable", "sparse", "bw34", "bw41"], default="none",
                   help="add pop (float, 1000*u^4), ts, cat (id%%8), and pr (uint 0..100, uniform) from a hash of the id; "
                        "'plain' makes them non-filterable, 'filterable' filterable; "
                        "'sparse' is 'plain' plus sparse uint attributes (non-filterable, uniform 0..100, same hash family as pr): "
                        "m1 misses one row in 100,000 (id %% 100000 == 7), m50 half the rows, m90 nine in ten; "
                        "'bw41' is 'filterable' plus uint pr2 (independent of pr) and prn (100 - pr, negatively correlated), both filterable; "
                        "'bw34' is 'sparse' with filterable int columns cat (id%%8) and cat2 ((id//8)%%5), for limit.per, and plain pop, pr, and m*")
    a = p.parse_args()
    url = f"{a.base_url}/v2/namespaces/{a.namespace}"
    pool = ThreadPoolExecutor(a.inflight)
    pending, rows, nbytes, t0, batch = [], 0, 0, time.monotonic(), []
    with httpx.Client(timeout=300) as dl, httpx.Client(timeout=300) as cl:
        def flush(first):
            nonlocal batch
            body = {"upsert_rows": batch}
            if first:
                body["schema"] = {"text": {"type": "string", "full_text_search": True}}
                if a.attrs != "none":
                    f = a.attrs in ("filterable", "bw41")
                    for name, ty in (("pop", "float"), ("ts", "int"), ("cat", "int"), ("pr", "uint")):
                        body["schema"][name] = {"type": ty, "filterable": f or (a.attrs == "bw34" and name == "cat")}
                    if a.attrs == "bw41":
                        for name in ("pr2", "prn"):
                            body["schema"][name] = {"type": "uint", "filterable": True}
                    if a.attrs == "bw34":
                        body["schema"]["cat2"] = {"type": "int", "filterable": True}
                    if a.attrs in ("sparse", "bw34"):
                        for name in ("m1", "m50", "m90"):
                            body["schema"][name] = {"type": "uint", "filterable": False}
            batch = []
            while len(pending) >= a.inflight:
                pending.pop(0).result()
            pending.append(pool.submit(send, cl, url, body))
            if first:
                pending.pop(0).result()
        for line in lines(dl, a.hub_endpoint):
            d = json.loads(line)
            row = {"id": int(d["docid"]), "text": d["text"]}
            if a.attrs != "none":
                h = zlib.crc32(d["docid"].encode()) * 2654435761 % 2**32
                u = (h ^ (h >> 13)) % 1_000_003 / 1_000_003
                row.update(pop=1000 * u ** 4, ts=1_600_000_000 + h % 100_000_000, cat=int(d["docid"]) % 8,
                           pr=zlib.crc32(b"pr" + d["docid"].encode()) % 101)
                if a.attrs == "bw41":
                    row.update(pr2=zlib.crc32(b"pr2" + d["docid"].encode()) % 101, prn=100 - row["pr"])
                if a.attrs == "bw34":
                    row["cat2"] = (int(d["docid"]) // 8) % 5
                if a.attrs in ("sparse", "bw34"):
                    k = d["docid"].encode()
                    v = zlib.crc32(b"m" + k) % 101
                    cover = zlib.crc32(b"c" + k) % 100
                    if int(d["docid"]) % 100_000 != 7:
                        row["m1"] = v
                    if cover < 50:
                        row["m50"] = v
                    if cover % 10 == 3:
                        row["m90"] = v
            batch.append(row)
            nbytes += len(d["text"].encode())
            rows += 1
            if len(batch) == a.batch:
                flush(rows == a.batch)
                if rows % 50_000 == 0:
                    print(json.dumps({"rows": rows, "text_bytes": nbytes, "seconds": round(time.monotonic() - t0)}), flush=True)
            if rows >= a.rows:
                break
        if batch:
            flush(False)
        for f in pending:
            f.result()
    print(json.dumps({"done": True, "rows": rows, "text_bytes": nbytes, "avg_bytes": nbytes / rows,
                      "seconds": round(time.monotonic() - t0)}), flush=True)


if __name__ == "__main__":
    main()
