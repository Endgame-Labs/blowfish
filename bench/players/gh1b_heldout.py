"""Round GH1b: recall of the warm graph on queries the calibration never saw.

The replay's samples log each query's identity hash (`gh1x HASH TRIAL GRAPH IVF`). This recomputes that hash for every query in
queries.npy (SipHash-1-3 with zero keys over the f32 bit patterns, `top_k` 10, and offset 0, the same bytes the Rust
`DefaultHasher` takes), splits the queries into those the replay drew (calibration) and the rest (held out), and prints the
mean recall@10 of the per-query arrays from `gh1b_drive.py perquery` on both halves.

Usage: python gh1b_heldout.py QUERIES.npy SAMPLES.txt LABEL=PQ.npy [LABEL=PQ.npy ...]
"""
import re
import struct
import sys

import numpy as np

M = (1 << 64) - 1


def rotl(x, b):
    return ((x << b) | (x >> (64 - b))) & M


def siphash13(data, k0=0, k1=0):
    v0, v1 = k0 ^ 0x736F6D6570736575, k1 ^ 0x646F72616E646F6D
    v2, v3 = k0 ^ 0x6C7967656E657261, k1 ^ 0x7465646279746573

    def rnd():
        nonlocal v0, v1, v2, v3
        v0 = (v0 + v1) & M; v1 = rotl(v1, 13); v1 ^= v0; v0 = rotl(v0, 32)
        v2 = (v2 + v3) & M; v3 = rotl(v3, 16); v3 ^= v2
        v0 = (v0 + v3) & M; v3 = rotl(v3, 21); v3 ^= v0
        v2 = (v2 + v1) & M; v1 = rotl(v1, 17); v1 ^= v2; v2 = rotl(v2, 32)

    n = len(data)
    for i in range(0, n - n % 8, 8):
        m = struct.unpack_from("<Q", data, i)[0]
        v3 ^= m
        rnd()
        v0 ^= m
    last = (n & 0xFF) << 56
    for j, byte in enumerate(data[n - n % 8:]):
        last |= byte << (8 * j)
    v3 ^= last
    rnd()
    v0 ^= last
    v2 ^= 0xFF
    rnd(); rnd(); rnd()
    return v0 ^ v1 ^ v2 ^ v3


def identity(vec32):
    return siphash13(vec32.astype("<f4").tobytes() + struct.pack("<QQ", 10, 0))


def main():
    q = np.load(sys.argv[1])
    used = {int(m.group(1)) for m in (re.search(r"gh1x (\d+) ", l) for l in open(sys.argv[2])) if m}
    ids = [identity(v.astype(np.float32)) for v in q]
    seen = np.array([h in used for h in ids])
    print(f"queries {len(q)}: {int(seen.sum())} drawn by the replay (calibration), {int((~seen).sum())} held out; "
          f"{len(used) - int(seen.sum())} logged hashes matched no query")
    for arg in sys.argv[3:]:
        label, path = arg.split("=", 1)
        h = np.load(path)
        print(f"{label}: all {h.mean():.4f} | calibration {h[seen].mean():.4f} | held out {h[~seen].mean():.4f}")


if __name__ == "__main__":
    main()
