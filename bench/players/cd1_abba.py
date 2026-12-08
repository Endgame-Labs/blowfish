"""CD1: paired cold starts of cb1_cold across several arms: cd1_abba.py SHAPE STARTS PREFIX ARM [ARM ...]
-> ~/results/SHAPE-NNN-ARM.jsonl. Start i runs the arms in a rotation of the list, reversed on odd starts
(ABBA for two arms), so every arm sees each position about equally often. Needs PL_BUCKET."""
import json, os, shutil, subprocess, sys
shape, starts, prefix, arms = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
bucket = os.environ["PL_BUCKET"]
out = os.path.expanduser("~/results"); os.makedirs(out, exist_ok=True)
order = []
for i in range(starts):
    r = i % len(arms); seq = arms[r:] + arms[:r]
    order += seq[::-1] if i % 2 else seq
for n, arm in enumerate(order):
    cache = f"/mnt/nvme/cache-{arm}"; shutil.rmtree(cache, ignore_errors=True); os.makedirs(cache)
    cfg = {"url": f"s3://{bucket}/{prefix}", "region": "us-west-2", "read_only": True,
           "cache": {"memory_bytes": 1 << 30, "disk_bytes": 16 << 30, "disk_dir": cache}}
    json.dump(cfg, open("/mnt/nvme/storage.json", "w"))
    r = subprocess.run(["taskset", "-c", "0-5", f"/mnt/nvme/bin/cb1_cold-{arm}", "/mnt/nvme/storage.json",
                        "/mnt/nvme/bodies.json", shape, "100"], capture_output=True, text=True)
    open(f"{out}/{shape}-{n:03d}-{arm}.jsonl", "w").write(r.stdout)
    print(n, arm, r.returncode, r.stderr[-200:], flush=True)
