"""A lone small write every INTERVAL seconds into the namespace a bulk load is filling.

Usage: python3 w11_probe.py OUT.jsonl STOPFILE [--port 18100] [--namespace w2] [--interval 1.0] [--dim 1024] [--after FILE]
With --after, wait until FILE is nonempty first (the load must create the schema before any probe).
Each probe upserts one row (id 100000000 + n, a unit vector, an int attribute) and records its latency and status
(429 is retried after the advertised sleep and counted as an attempt). Stops when STOPFILE exists.
Acknowledged probe rows are listed in OUT so a final count can add them to the loaded rows.
"""
import http.client
import json
import sys
import time
from pathlib import Path

out, stop = Path(sys.argv[1]), Path(sys.argv[2])
args = dict(zip(sys.argv[3::2], sys.argv[4::2]))
port, ns, interval = int(args.get("--port", 18100)), args.get("--namespace", "w2"), float(args.get("--interval", 1.0))
VECTOR = [1.0] + [0.0] * (int(args.get("--dim", 1024)) - 1)
conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
after = Path(args["--after"]) if "--after" in args else None
while after and not stop.exists() and not (after.exists() and after.stat().st_size):
    time.sleep(0.2)
n = 0
with out.open("w") as f:
    while not stop.exists():
        body = json.dumps({"upsert_rows": [{"id": 100_000_000 + n, "vector": VECTOR, "probe": n}]}).encode()
        t0 = time.monotonic()
        attempts = 0
        while True:
            attempts += 1
            conn.request("POST", f"/v2/namespaces/{ns}", body, {"Content-Type": "application/json"})
            r = conn.getresponse()
            data = r.read()
            if r.status == 429:
                time.sleep(float(r.getheader("retry-after-ms", "500")) / 1000)
                continue
            break
        ms = (time.monotonic() - t0) * 1000
        f.write(json.dumps({"n": n, "status": r.status, "ms": ms, "attempts": attempts, "t": time.time(), **({"body": data[:200].decode()} if r.status != 200 else {})}) + "\n")
        f.flush()
        n += 1
        time.sleep(interval)
