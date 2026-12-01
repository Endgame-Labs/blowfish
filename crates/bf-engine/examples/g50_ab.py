# /// script
# dependencies = []
# ///
"""Round G50: alternating arms on two servers over copies of one delta store, with the fixed per-query work read directly.

Usage: g50_ab.py RUN_DIR OUT.jsonl MINUTES SECONDS LABEL:PID:PORT [LABEL:PID:PORT ...]
RUN_DIR holds native_drive and the data directory (queries.npy and truth-live.npy; set DATA to name it, and
`NATIVE_DRIVE_TRUTH=truth-live.npy` is set here). Each iteration runs the native driver (16 connections, `top_k` 10,
IDs only; a serial quality pass over ROWS queries, then SECONDS of load) against each server in turn. Each line records
the minutes, the arm, q/s, latency, recall@10 against the exact top 10, the server's CPU per query over the timed
window, the graphs' walk and rerank CPU per query (from the status's phase counters, over the whole run including its
quality pass), and so F, the server's CPU per query that is not the walk or the rerank. Also each graph's effort,
`usable`, and whether the plan is stitched.
"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

run, out, minutes, seconds, *arms = sys.argv[1:]
run = Path(run)
data = Path(os.environ.get("DATA", run / "fixture/data"))
drive = os.environ.get("DRIVE", str(run / "native_drive"))
rows = int(os.environ.get("ROWS", "1000"))
k = os.environ.get("K", "10")  # K=100 with TRUTH=truth100-live.npy measures `top_k` 100


def status(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/_blowfish/v1/status") as r:
        return json.load(r)["hot_graphs"].get("nq", {})


def phase_seconds(s):
    return sum(sum(g["calibration"]["phase_cpu_seconds"]) for g in s.get("graphs", []) if g.get("calibration"))


def graphs(s):
    return [{"ef": x["calibration"]["ef"], "trial": x["calibration"]["trial_ef"],
             "usable": x["calibration"]["usable"], "ratio": round(x["calibration"]["graph_cost_ratio"], 3),
             "paired": [round(v, 4) for v in x["calibration"]["paired_quality"]]}
            for x in s.get("graphs", []) if x.get("calibration")]


begun = time.monotonic()
with open(out, "a") as f:
    while time.monotonic() - begun < float(minutes) * 60:
        for arm in arms:
            label, pid, port = arm.split(":")
            before = status(port)
            env = dict(os.environ, NATIVE_DRIVE_ROWS=str(rows), NATIVE_DRIVE_TRUTH=os.environ.get("TRUTH", "truth-live.npy"))
            raw = subprocess.run([drive, str(data), port, "bf", k, seconds, "0", "", pid],
                                 env=env, capture_output=True, text=True, check=True).stdout
            r = json.loads(raw.strip().splitlines()[-1])
            after = status(port)
            queries = rows + r["queries"]
            walk_us = (phase_seconds(after) - phase_seconds(before)) / queries * 1e6
            line = {"min": round((time.monotonic() - begun) / 60, 2), "arm": label, "k": int(k), "qps": round(r["qps"]),
                    "p50_ms": round(r["p50_ms"], 2), "p99_ms": round(r["p99_ms"], 1),
                    "recall": round(r["recall"], 4), "cpu_us": round(r["server_cpu_us_per_query"]),
                    "walk_rerank_us": round(walk_us), "f_us": round(r["server_cpu_us_per_query"] - walk_us),
                    "stitched": [x["tiers"] for x in after.get("stitched", [])], "graphs": graphs(after)}
            f.write(json.dumps(line) + "\n"); f.flush()
            print(json.dumps(line), flush=True)
