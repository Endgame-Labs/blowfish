"""Paired bootstrap of nDCG@10 differences between two run files (per-query scores in runs/<ds>/<split>/<name>.json)."""
import json, random, sys
import common as C

def load(ds, split, name):
    return json.loads((C.WORK / "runs" / ds / split / f"{name}.json").read_text())["per_query"]

def paired(a, b, n=10000, seed=7):
    qs = sorted(set(a) & set(b))
    d = [a[q] - b[q] for q in qs]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n)], len(qs)

if __name__ == "__main__":
    # usage: boot.py split nameA nameB ds [ds...]  (A minus B, pooled over the datasets)
    split, na, nb, *dss = sys.argv[1:]
    a, b = {}, {}
    for ds in dss:
        a |= {f"{ds}/{q}": v for q, v in load(ds, split, na).items()}
        b |= {f"{ds}/{q}": v for q, v in load(ds, split, nb).items()}
    m, lo, hi, n = paired(a, b)
    print(f"{na} - {nb} on {','.join(dss)}: {m:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}, {n} queries)")
