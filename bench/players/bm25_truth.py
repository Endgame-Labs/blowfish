"""Exact BM25 truth for the first N MS MARCO passages and the dev queries, computed independently of any engine.

Usage: uv run --with numpy --with scipy python -I bm25_truth.py CORPUS.jsonl QUERIES.json OUT.json [--k1 1.2] [--b 0.75]

Tokens are lowercase runs of `[a-z0-9]` (the Lucene standard analyzer without stop words, for ASCII text). Score:
sum over the query's distinct terms of idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avglen)), with the Lucene
idf ln(1 + (N - df + 0.5) / (df + 0.5)), k1 1.2, and b 0.75. Writes {query_id: [top 10 doc ids]} plus the top-10
score, so a returned document that ties the 10th score counts as a match.
"""
import argparse, json, re, time
import numpy as np
import scipy.sparse as sp

TOK = re.compile(r"[a-z0-9]+")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus"); p.add_argument("queries"); p.add_argument("out")
    p.add_argument("--k1", type=float, default=1.2); p.add_argument("--b", type=float, default=0.75)
    a = p.parse_args()
    vocab, rows, cols, vals, lens = {}, [], [], [], []
    t0 = time.time()
    with open(a.corpus) as f:
        for i, line in enumerate(f):
            toks = TOK.findall(json.loads(line)["text"].lower())
            lens.append(len(toks))
            counts = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                cols.append(vocab.setdefault(t, len(vocab))); rows.append(i); vals.append(c)
    n = len(lens)
    print(f"tokenized {n} docs, {len(vocab)} terms in {time.time() - t0:.0f}s", flush=True)
    tf = sp.csc_matrix((np.array(vals, np.float32), (np.array(rows, np.int32), np.array(cols, np.int32))), shape=(n, len(vocab)))
    del rows, cols, vals
    dl = np.array(lens, np.float32)
    norm = a.k1 * (1 - a.b + a.b * dl / dl.mean())
    df = np.diff(tf.indptr)
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    out = {}
    for q in json.load(open(a.queries)):
        text = q["text"]
        score = np.zeros(n, np.float32)
        for t in set(TOK.findall(text.lower())):
            j = vocab.get(t)
            if j is None:
                continue
            s, e = tf.indptr[j], tf.indptr[j + 1]
            d, c = tf.indices[s:e], tf.data[s:e]
            score[d] += idf[j] * c * (a.k1 + 1) / (c + norm[d])
        top = np.argsort(-score)[:10]
        out[str(q["id"])] = {"ids": [int(x) for x in top if score[x] > 0], "tenth": float(score[top[-1]]) if score[top[-1]] > 0 else 0.0}
    json.dump(out, open(a.out, "w"))
    print(f"truth for {len(out)} queries in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
