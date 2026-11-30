# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Round BW39: the most frequent word bigrams and trigrams of the first passages of an MS MARCO corpus.jsonl.

Usage: bw39_phrases.py CORPUS_JSONL OUT_JSON [--lines 200000] [--bigrams 300] [--trigrams 300]
Writes {"bigrams": [...], "trigrams": [...]}, each phrase distinct, most frequent first.
"""
import argparse, collections, json, re

ap = argparse.ArgumentParser()
ap.add_argument("corpus"); ap.add_argument("out")
ap.add_argument("--lines", type=int, default=200_000)
ap.add_argument("--bigrams", type=int, default=300); ap.add_argument("--trigrams", type=int, default=300)
a = ap.parse_args()
two, three = collections.Counter(), collections.Counter()
with open(a.corpus) as f:
    for i, line in enumerate(f):
        if i == a.lines:
            break
        w = re.findall(r"[a-z0-9]+", json.loads(line)["text"].lower())
        two.update(zip(w, w[1:]))
        three.update(zip(w, w[1:], w[2:]))
top = lambda c, n: [" ".join(k) for k, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]
json.dump({"bigrams": top(two, a.bigrams), "trigrams": top(three, a.trigrams)}, open(a.out, "w"))
