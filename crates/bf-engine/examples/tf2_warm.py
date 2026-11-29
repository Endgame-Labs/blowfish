# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.28.1"]
# ///
"""Round TF2: warm token-filter latency for one read-only server (BW27's warm cases).

Starts the server on a private copy, prewarms it with unseen tokens, then runs 45 queries per shape, each with
tokens no other query uses, at one client. Queries keep ids below 50,000 so the token filter, not the hydration of millions of rows, is what is timed; they rank by `id` ascending (IDs only).
Usage: tf2_warm.py --config CFG.json --binary BIN --scratch .scratch/dir --label NAME [--words FILE]
Prints one JSON object: per shape p50 and p90 in ms and the ordered-ID hash (equal across builds means the same answers).
"""
import argparse, hashlib, json, os, re, statistics, subprocess, time
from pathlib import Path
import httpx

P = argparse.ArgumentParser()
P.add_argument("--config", type=Path, required=True)
P.add_argument("--binary", required=True)
P.add_argument("--scratch", type=Path, required=True)
P.add_argument("--label", required=True)
P.add_argument("--words", type=Path, required=True, help="text file; its alphabetic words of 5 to 12 letters are the token pool")
P.add_argument("--port", type=int, default=8450)
a = P.parse_args()
cfg = json.loads(a.config.read_text())
work = (a.scratch / a.label).resolve()
work.mkdir(parents=True, exist_ok=False)
(work / "storage.json").write_text(json.dumps({
    "url": cfg["storage_url"], "region": cfg.get("region"), "read_only": True,
    "cache": {"memory_bytes": 8 * 2**30, "disk_bytes": 0, "disk_dir": str(work / "cache"),
              "block_size": 262144, "max_coalesce_blocks": 32, "fetch_concurrency": 512}}))
words = sorted(set(w.lower() for w in re.findall(r"[A-Za-z]{5,12}", a.words.read_text())))
import random
random.Random(27).shuffle(words)
env = dict(os.environ, RAYON_NUM_THREADS="8", BF_DECODED_CACHE_BYTES=str(512 * 2**20))
log = (work / "server.log").open("w")
proc = subprocess.Popen([a.binary, str(work / "storage.json"), f"127.0.0.1:{a.port}"], env=env, stdout=log, stderr=log)
try:
    c = httpx.Client(base_url=f"http://127.0.0.1:{a.port}", timeout=300)
    for _ in range(300):
        try:
            c.get("/").raise_for_status(); break
        except httpx.HTTPError:
            time.sleep(0.1)
    shapes = {
        "all1": ("ContainsAllTokens", 1), "all3": ("ContainsAllTokens", 3), "any3": ("ContainsAnyToken", 3),
    }
    def query(op, text):
        t = time.perf_counter()
        r = c.post(f"/v2/namespaces/{cfg['namespace']}/query", json={
            "filters": ["And", [["id", "Lt", 50000], ["text", op, text]]], "rank_by": ["id", "asc"], "top_k": 10,
            "include_attributes": ["id"], "consistency": {"level": "strong"}})
        r.raise_for_status()
        return (time.perf_counter() - t) * 1000, [row["id"] for row in r.json()["rows"]]
    cursor = 0
    def take(n):
        global cursor
        out = words[cursor:cursor + n]; cursor += n
        return " ".join(out)
    for _ in range(30):  # prewarm: every segment builds or reads what it needs once
        query("ContainsAnyToken", take(3))
    result = {}
    for name, (op, n) in shapes.items():
        times, h = [], hashlib.sha256()
        for _ in range(45):
            ms, ids = query(op, take(n))
            times.append(ms); h.update(json.dumps(ids).encode())
        times.sort()
        result[name] = {"p50": statistics.median(times), "p90": times[int(0.9 * len(times)) - 1], "ids": h.hexdigest()[:16]}
    print(json.dumps(result))
finally:
    proc.terminate()
    proc.wait(timeout=20)
