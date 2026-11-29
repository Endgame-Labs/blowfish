# /// script
# dependencies = []
# ///
"""Round G36: alternate switch arms on one promoted server (the switch is a temporary hook, not in the tree).

Usage: g36_arms.py RUN_DIR PORT PID OUT.jsonl SECONDS EF ARM[,ARM...]
ARM is `SWITCH:K`: the switch file's integer (bit 1 fast vector parse, 2 sync rerank grouping and
checksum-once rows, 4 light query_ids) and the `top_k`. RUN_DIR holds native_drive, fixture/data, and the
files the server re-reads (BF_G36_SWITCH=RUN_DIR/switch, BF_G36_PIN=RUN_DIR/pin). Each arm runs the native
driver (16 connections, IDs only; a serial quality pass over the first ROWS queries (default 1,000),
then SECONDS of load) and records q/s, p50, p99, recall, server CPU per query, and the response SHA-256.
"""
import json, os, subprocess, sys, time
from pathlib import Path

run, port, pid, out, seconds, ef, arms = sys.argv[1:]
run = Path(run)
(run / "pin").write_text(ef)
with open(out, "a") as f:
    for n, arm in enumerate(arms.split(",")):
        switch, k = arm.split(":")
        (run / "switch").write_text(switch)
        time.sleep(0.8)
        env = dict(os.environ, NATIVE_DRIVE_ROWS=os.environ.get("ROWS", "1000"))
        raw = subprocess.run([str(run / "native_drive"), str(run / "fixture/data"), port, "bf", k, seconds,
                              "0", "", pid], env=env, capture_output=True, text=True, check=True).stdout
        r = json.loads(raw.strip().splitlines()[-1])
        line = {"n": n, "ef": int(ef), "switch": int(switch), "k": int(k), "qps": round(r["qps"]),
                "p50_ms": round(r["p50_ms"], 2), "p99_ms": round(r["p99_ms"], 1),
                "recall": round(r["recall"], 4), "cpu_us": round(r["server_cpu_us_per_query"]),
                "sha": r["rows_sha256"][:16]}
        f.write(json.dumps(line) + "\n")
        f.flush()
        print(json.dumps(line), flush=True)
