# /// script
# dependencies = []
# ///
"""Round G32: steady load with recall at intervals, and alternating arms.

Usage: g32_steady.py RUN_DIR OUT.jsonl MINUTES SECONDS LABEL:PID:PORT [LABEL:PID:PORT ...]
RUN_DIR holds native_drive and fixture/data. Each iteration runs the native driver (16 connections,
`top_k` 10, IDs only; a serial quality pass over 1,000 queries, then SECONDS of load) against each
server in turn, so two servers alternate on the same hardware. Each line records the elapsed
minutes, the arm, q/s, p50, p99, recall@10 against the exact top 10, server CPU per query, and
each graph's serving and trial `ef` and `usable` from the status. Stops after MINUTES.
"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

run, out, minutes, seconds, *arms = sys.argv[1:]
run = Path(run)
data = run / "fixture/data"
drive = os.environ.get("DRIVE", str(run / "native_drive"))
rows = os.environ.get("ROWS", "1000")


def graphs(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/_blowfish/v1/status") as r:
        g = json.load(r)["hot_graphs"].get("nq", {})
    return [{"ef": x["calibration"]["ef"], "trial": x["calibration"]["trial_ef"],
             "usable": x["calibration"]["usable"], "ratio": round(x["calibration"]["graph_cost_ratio"], 3),
             "paired": [round(v, 4) for v in x["calibration"]["paired_quality"]]}
            for x in g.get("graphs", []) if x.get("calibration")]


begun = time.monotonic()
with open(out, "a") as f:
    while time.monotonic() - begun < float(minutes) * 60:
        for arm in arms:
            label, pid, port = arm.split(":")
            env = dict(os.environ, NATIVE_DRIVE_ROWS=rows)
            raw = subprocess.run([drive, str(data), port, "bf", "10", seconds, "0", "", pid],
                                 env=env, capture_output=True, text=True, check=True).stdout
            r = json.loads(raw.strip().splitlines()[-1])
            line = {"min": round((time.monotonic() - begun) / 60, 2), "arm": label, "qps": round(r["qps"]),
                    "p50_ms": round(r["p50_ms"], 2), "p99_ms": round(r["p99_ms"], 1),
                    "recall": round(r["recall"], 4), "cpu_us": round(r["server_cpu_us_per_query"]),
                    "graphs": graphs(port)}
            f.write(json.dumps(line) + "\n"); f.flush()
            print(json.dumps(line), flush=True)
