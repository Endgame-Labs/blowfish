"""Round CF2: the first queries after a start, paired arms, one fresh process each (CF1's driver, plus the open time).

Usage: cf1_first.py WORK BODIES STORAGE_JSON SHAPE COUNT STARTS ARM=BIN [ARM=BIN ...]
  BIN is a `cb1_cold` example binary built from that arm's source. Each round runs every arm once with a new,
  empty disk cache directory under WORK, in the order given, and the next round reverses it (ABBA).
  STORAGE_JSON is the storage config without a disk cache: this script adds a fresh `cache.disk_dir` per run.
Prints one JSON line per run: the time to open the store (`open_ms`), first query, first ten, and cold p50 and p90 in ms, the warm p50, the backend
requests and bytes of the first query and of queries 1 to 10, and the answer digest.
"""
import json, shutil, statistics as st, subprocess, sys
from pathlib import Path

work, bodies, storage, shape, count, starts, *arms = sys.argv[1:]
arms = [a.split("=", 1) for a in arms]
work = Path(work)
base = json.loads(Path(storage).read_text())


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def totals(rows):
    r = b = 0
    for row in rows:
        for q, n in row["backend"].values():
            r += q
            b += n
    return r, b


for rnd in range(int(starts)):
    for arm, binary in arms if rnd % 2 == 0 else arms[::-1]:
        run = work / f"run-{rnd}-{arm}"
        shutil.rmtree(run, ignore_errors=True)
        (run / "cache").mkdir(parents=True)
        cfg = dict(base)
        cfg["cache"] = dict(base.get("cache", {}), disk_dir=str(run / "cache"))
        (run / "storage.json").write_text(json.dumps(cfg))
        out = subprocess.run([binary, str(run / "storage.json"), bodies, shape, count], capture_output=True, text=True, check=True).stdout
        lines = [json.loads(x) for x in out.splitlines()]
        cold = [x for x in lines if x.get("pass") == "cold"]
        warm = [x for x in lines if x.get("pass") == "warm"]
        digest = next(x["digest"] for x in lines if "digest" in x)
        open_ms = next(x["open_ms"] for x in lines if "open_ms" in x)
        ms = [x["ms"] for x in cold]
        r1, b1 = totals(cold[:1])
        r10, b10 = totals(cold[:10])
        print(json.dumps({
            "round": rnd, "arm": arm, "shape": shape, "open_ms": round(open_ms, 1), "first_ms": round(ms[0], 1),
            "open_plus_first_ms": round(open_ms + ms[0], 1), "first10_ms": round(sum(ms[:10]), 1),
            "cold_p50": round(st.median(ms), 1), "cold_p90": round(pct(ms, 0.9), 1),
            "late_p50": round(st.median(ms[40:]), 1) if len(ms) > 40 else None,
            "warm_p50": round(st.median([x["ms"] for x in warm]), 1),
            "first_gets": r1, "first_bytes": b1, "first10_gets": r10, "first10_bytes": b10, "digest": digest,
        }), flush=True)
        shutil.rmtree(run, ignore_errors=True)
