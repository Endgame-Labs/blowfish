"""ABBA paired cold starts of cb1_cold: abba.py SHAPE STARTS PREFIX  -> results/SHAPE-*.jsonl"""
import json, os, shutil, statistics as st, subprocess, sys
shape, starts, prefix = sys.argv[1], int(sys.argv[2]), sys.argv[3]
bucket = os.environ["PL_BUCKET"]
out = os.path.expanduser(f"~/results"); os.makedirs(out, exist_ok=True)
order = []
for i in range(starts):
    order += ["ctl", "cand"] if i % 2 == 0 else ["cand", "ctl"]
digests = {}
for n, arm in enumerate(order):
    cache = f"/mnt/nvme/cache-{arm}"; shutil.rmtree(cache, ignore_errors=True); os.makedirs(cache)
    cfg = {"url": f"s3://{bucket}/{prefix}", "region": "us-west-2", "read_only": True,
           "cache": {"memory_bytes": 1 << 30, "disk_bytes": 16 << 30, "disk_dir": cache}}
    json.dump(cfg, open("/mnt/nvme/storage.json", "w"))
    r = subprocess.run(["taskset", "-c", "0-5", f"/mnt/nvme/bin/cb1_cold-{arm}", "/mnt/nvme/storage.json",
                        "/mnt/nvme/bodies.json", shape, "100"], capture_output=True, text=True)
    lines = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{") or l.startswith("[")]
    open(f"{out}/{shape}-{n:03d}-{arm}.jsonl", "w").write(r.stdout)
    print(n, arm, r.returncode, r.stderr[-200:], flush=True)
