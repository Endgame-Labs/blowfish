"""Round RB1: drive a cold server at 16 clients from its first request (no 1-client heat pass), for SECONDS, so the exact-vector
tails' staging runs against a saturated foreground, as QM1's harness did. Run from bench/hybrid.
uv run --group others python rb1_sat.py DATA --url URL --seconds N [--clients 16] [--cpus 6,7]"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gc1_drive import Data  # noqa: E402  (first: it puts bench/hybrid on the path)
from engines import make  # noqa: E402
from measure import pin, throughput  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--seconds", type=int, required=True)
    a.add_argument("--ns", default="nq")
    a.add_argument("--clients", type=int, default=16)
    a.add_argument("--cpus", default="6,7")
    a = a.parse_args()
    cpus = {int(x) for x in a.cpus.split(",")}
    pin(cpus)
    data = Data(a.data)
    eng = make("blowfish", data, url=a.url, ns=a.ns, api_key=None)
    burst = [eng.prepare("vector", i % len(data.q), 10, False) for i in range(2000)]
    end = time.time() + a.seconds
    while time.time() < end:
        print("q/s", throughput(eng, burst, a.clients, cpus, seconds=20), flush=True)


if __name__ == "__main__":
    main()
