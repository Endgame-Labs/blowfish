"""Round GH1b: how often does the effort controller's first decision at beam 60 go each way, when the only thing that changes
is the order the queries arrive in?

A faithful Python port of `warm_graph/effort.rs::Effort::observe`, driven by per-query recall@10 against the exact top 10
(`gh1b_drive.py perquery` at a pinned beam: ef 60 and ef 75, and the IVF baseline). Each trial draws a random order of the
queries (the order a replay reads a bank in), starts the controller where a fresh walk is after its rejection at beam 48
(trial 60, failed bound 48), and feeds it one query at a time until it accepts a serving beam.

Usage: python gh1b_controller_sim.py IVF.npy EF60.npy EF75.npy [TRIALS]
"""
import math
import random
import sys
from collections import Counter, deque

import numpy as np

MIN, START, MAX, FIRST, WINDOW = 32, 48, 4096, 32, 512


def ceil_div(a, b):
    return -(-a // b)


class Effort:
    def __init__(self):
        self.trial, self.serving, self.validated, self.bad = START, None, False, 0
        self.samples = deque()

    def bounds(self, z):
        n = len(self.samples)
        graph = sum(x[0] for x in self.samples) / n
        ivf = sum(x[1] for x in self.samples) / n
        gap = graph - ivf
        var = sum((g - i - gap) ** 2 for g, i in self.samples) / max(n - 1, 1)
        radius = z * math.sqrt((var + 0.25 / n) / n)
        return graph, ivf, gap - radius, gap + radius

    def z(self):
        return 2.4 + 1.1 * (1 - min(len(self.samples), WINDOW) / WINDOW)

    def lower(self):
        if self.bad < MIN:
            return max(self.trial * 4 // 5, MIN)
        if self.trial - self.bad > ceil_div(self.trial, 8):
            return self.bad + (self.trial - self.bad) // 2
        return self.trial

    def proves_parity(self, g, i):
        if not self.validated or g >= 0.999:
            return True
        _, _, lo, _ = self.bounds(1.96)
        return g >= i and lo > -0.002

    def observe(self, graph, ivf):
        before = self.trial
        self.samples.append((min(max(graph, 0), 1), min(max(ivf, 0), 1)))
        if len(self.samples) > WINDOW:
            self.samples.popleft()
        n = len(self.samples)
        if n >= FIRST:
            g, i, lo, up = self.bounds(self.z())
            _, _, slo, sup = self.bounds(1.96)
            band = (sup - slo) / 8
            if up < 0 or (n == WINDOW and g - i < -band):
                self.bad = max(self.bad, self.trial)
                if up < 0 and self.serving == self.trial:
                    self.serving = None
                if self.trial != MAX:
                    if self.serving is not None and self.serving > self.bad:
                        good = self.serving
                        self.trial = good if good - self.bad <= ceil_div(good, 8) else self.bad + (good - self.bad) // 2
                    else:
                        self.trial = min(ceil_div(self.trial * 5, 4), MAX)
            elif lo > 0 or (n == WINDOW and g >= i and self.proves_parity(g, i)):
                self.serving = self.trial
                self.validated = True
                if n == WINDOW and lo > 0:
                    self.bad = 0
                self.trial = self.lower()
        if before != self.trial:
            self.samples.clear()


def main():
    ivf, e60, e75 = (np.load(p) for p in sys.argv[1:4])
    trials = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    arms = {60: e60, 75: e75}
    n = len(ivf)
    print(f"queries {n}: recall@10 ivf {ivf.mean():.4f}, ef60 {e60.mean():.4f} (gap {np.mean(e60 - ivf):+.4f}), ef75 {e75.mean():.4f} (gap {np.mean(e75 - ivf):+.4f})")
    rng = random.Random(1)
    outcomes, samples_used = Counter(), []
    for _ in range(trials):
        order = list(range(n))
        rng.shuffle(order)
        e = Effort()
        e.trial, e.bad = 60, 48
        used = 0
        while e.serving is None and used < 6 * n:
            q = order[used % n]
            arm = arms.get(e.trial)
            if arm is None:
                break
            e.observe(float(arm[q]), float(ivf[q]))
            used += 1
        outcomes[e.serving] += 1
        samples_used.append(used)
    for ef, c in sorted(outcomes.items(), key=lambda kv: str(kv[0])):
        print(f"first accepted beam {ef}: {c / trials:.3f}")
    print(f"mean samples used {np.mean(samples_used):.0f}")


if __name__ == "__main__":
    main()
