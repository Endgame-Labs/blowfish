"""Hash blowfish's answers to the first N NQ queries (ids and order, top 10) so two runs can be compared exactly.

Usage: uv run --group others python -I digest.py DATA_DIR [--base-url URL] [--namespace nq] [--n 1000]
Run it after a warm-up pass so the compiled tier serves; compare the printed sha256 across caps and builds.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nq"))
import numpy as np  # noqa: E402
import measure  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--base-url", default="http://127.0.0.1:18100")
    p.add_argument("--namespace", default="nq")
    p.add_argument("--n", type=int, default=1000)
    a = p.parse_args()
    q = np.load(a.data / "queries.npy")[: a.n]
    c = measure.Client(a.base_url, a.namespace)
    h = hashlib.sha256()
    for v in q:
        ids = measure.ids_of(c.query(measure.body(v, 10)))
        h.update(json.dumps(ids).encode())
    print(json.dumps({"queries": len(q), "sha256": h.hexdigest()}))


if __name__ == "__main__":
    main()
