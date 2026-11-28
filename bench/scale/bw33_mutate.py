# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.28.1"]
# ///
"""Round BW33: overwrite, then delete, sparse attributes on some rows of the msmarco_load.py --attrs sparse namespace.

Usage: bw33_mutate.py BASE_URL NAMESPACE   (a writable server; it indexes in the background)
Step 1 overwrites m1, m50, and m90 on every row with id % 1000 == 3 (a value, so rows that had none gain one).
Step 2 removes the attributes (null) on every row with id % 2000 == 3, and step 3 deletes every row with id % 4001 == 0.
"""
import sys, httpx

base, ns = sys.argv[1:3]
url = f"{base}/v2/namespaces/{ns}"


def post(body):
    r = httpx.post(url, json=body, timeout=300)
    r.raise_for_status()


post({"patch_rows": [{"id": i, "m1": (i * 7) % 101, "m50": (i * 11) % 101, "m90": (i * 13) % 101}
                     for i in range(3, 1_000_000, 1000)]})
post({"patch_rows": [{"id": i, "m1": None, "m50": None, "m90": None} for i in range(3, 1_000_000, 2000)]})
post({"deletes": list(range(4001, 1_000_000, 4001))})
print("mutated")
