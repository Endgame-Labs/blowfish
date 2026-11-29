"""Sample a running blowfish server once a second: RSS, and the namespace's unindexed bytes and rows.

Usage: python3 w12b_sample.py OUT.jsonl STOPFILE PID [--port 18100] [--namespace w2] [--interval 1.0] [--tail-every N]
`--tail-every N` also reads the unindexed tail every N-th sample (default 0 = never: the metadata call takes a
state snapshot and measurably slows a load, so throughput runs sample RSS only).
Each line: {"t": seconds, "rss_kb": VmRSS, "hwm_kb": VmHWM, "unindexed_bytes": ..., "unindexed_rows": ...}.
Stops when STOPFILE exists. `w12b_peak.py` joins these to find what RSS was at the peak.
"""
import http.client
import json
import sys
import time
from pathlib import Path

out, stop, pid = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
args = dict(zip(sys.argv[4::2], sys.argv[5::2]))
port, ns, interval = int(args.get("--port", 18100)), args.get("--namespace", "w2"), float(args.get("--interval", 1.0))
conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
tail_every = int(args.get("--tail-every", 0))
count = 0
t0 = time.monotonic()


def status():
    vals = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":")
            vals[k] = int(v.split()[0])
    return vals


with out.open("w") as f:
    while not stop.exists():
        row = {"t": round(time.monotonic() - t0, 2)}
        try:
            s = status()
            row["rss_kb"], row["hwm_kb"] = s["VmRSS"], s["VmHWM"]
        except Exception:
            break
        count += 1
        if not tail_every or count % tail_every:
            f.write(json.dumps(row) + "\n")
            f.flush()
            time.sleep(interval)
            continue
        try:
            conn.request("GET", f"/v2/namespaces/{ns}/metadata")
            r = conn.getresponse()
            body = json.loads(r.read())
            idx = body.get("index", {})
            row["unindexed_bytes"] = idx.get("unindexed_bytes", 0)
            row["unindexed_rows"] = idx.get("unindexed_rows", 0)
        except Exception:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        f.write(json.dumps(row) + "\n")
        f.flush()
        time.sleep(interval)
