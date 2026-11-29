# /// script
# dependencies = []
# ///
"""Round G33: ef sweep on one promoted server with the ef pinned by a switch file.

Usage: g33_sweep.py RUN_DIR PORT PID LABEL OUT.jsonl EF[,EF...] SECONDS
RUN_DIR holds native_drive, fixture/data, and `pin` (the file the server re-reads, set with
BF_G33_PIN=RUN_DIR/pin). For each ef, writes the pin, then runs the native driver (16 connections,
IDs only; a serial quality pass over the first 1,000 queries, then SECONDS of load) at top_k 10 and
top_k 100, and records q/s, p50, p99, recall, and server CPU per query. Deletes the pin when done.
"""
import json, os, subprocess, sys, time
from pathlib import Path

run, port, pid, label, out, efs, seconds = sys.argv[1:]
run = Path(run)
drive = str(run / "native_drive")
try:
    with open(out, "a") as f:
        for ef in efs.split(","):
            (run / "pin").write_text(ef)
            time.sleep(0.8)
            for k in ("10", "100"):
                env = dict(os.environ, NATIVE_DRIVE_ROWS="1000")
                raw = subprocess.run([drive, str(run / "fixture/data"), port, "bf", k, seconds, "0", "", pid],
                                     env=env, capture_output=True, text=True, check=True).stdout
                r = json.loads(raw.strip().splitlines()[-1])
                line = {"arm": label, "ef": int(ef), "k": int(k), "qps": round(r["qps"]),
                        "p50_ms": round(r["p50_ms"], 2), "p99_ms": round(r["p99_ms"], 1),
                        "recall": round(r["recall"], 4), "cpu_us": round(r["server_cpu_us_per_query"])}
                f.write(json.dumps(line) + "\n"); f.flush()
                print(json.dumps(line), flush=True)
finally:
    (run / "pin").unlink(missing_ok=True)
