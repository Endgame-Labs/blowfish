"""NB1 data prep: 1M rows (200K each of en, de, fr, es, ru), attributes, held-out queries, and exact filtered truth.

Usage: uv run python -I prepare.py DATA_DIR      (DATA_DIR/raw/<lang>/000{0,1,2}.parquet from download.sh)

Writes into DATA_DIR:
- corpus.f16   (.npy, float16, 1,000,000 x 1,024, language-major; row i is document id i)
- attrs.npz    (lang int8 0..4, len_bucket int16 0..99, bucket int16 0..999, article int64; one entry per row)
- queries.npy  (float32, 500 x 1,024: 100 per language, from shard 0002, whose articles are not in the corpus)
- truth_<filter>.npy (int32, 500 x 10: exact cosine top 10 among rows passing the filter, over the float16 vectors)
Attributes:
- lang: en/de/fr/es/ru, 20% each; len_bucket: the text-length percentile over the corpus, 0..99 (`len_bucket < 50` ~ 50%);
- bucket: crc32 of the article id mod 1000 (uncorrelated with the vectors); article: the numeric article id.
"""

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DIM, PER_LANG, LANGS = 1024, 200_000, ["en", "de", "fr", "es", "ru"]
QUERIES_PER_LANG = 100

# name -> (description, mask function over attrs)
FILTERS = {
    "len50": lambda a: a["len_bucket"] < 50,
    "lang_de": lambda a: a["lang"] == 1,
    "bucket_lt50": lambda a: a["bucket"] < 50,
    "bucket_lt10": lambda a: a["bucket"] < 10,
    "bucket_eq7": lambda a: a["bucket"] == 7,
    "de_bucket_lt50": lambda a: (a["lang"] == 1) & (a["bucket"] < 50),
}


def article_of(i: str) -> int:
    return int(i.split("_")[1])


def bucket_of(article: int) -> int:
    return zlib.crc32(str(article).encode()) % 1000


def read_lang(data: Path, lang: str, shards, limit):
    vecs, lens, arts = [], [], []
    n = 0
    for s in shards:
        for b in pq.ParquetFile(data / "raw" / lang / f"{s}.parquet").iter_batches(
            batch_size=20_000, columns=["_id", "text", "emb"]
        ):
            v = b.column("emb").values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, DIM)
            take = min(len(v), limit - n)
            vecs.append(v[:take].astype(np.float16))
            lens += [len(t) for t in b.column("text").to_pylist()[:take]]
            arts += [article_of(x) for x in b.column("_id").to_pylist()[:take]]
            n += take
            if n >= limit:
                break
        if n >= limit:
            break
    return np.concatenate(vecs), np.array(lens), np.array(arts, dtype=np.int64)


def main(data: Path):
    mm = np.lib.format.open_memmap(data / "corpus.npy.tmp", "w+", np.float16, (PER_LANG * 5, DIM))
    lang, lens, art = [], [], []
    for li, l in enumerate(LANGS):
        v, ln, ar = read_lang(data, l, ["0000", "0001"], PER_LANG)
        assert len(v) == PER_LANG, (l, len(v))
        mm[li * PER_LANG : (li + 1) * PER_LANG] = v
        lang.append(np.full(PER_LANG, li, np.int8)); lens.append(ln); art.append(ar)
        print("corpus", l, flush=True)
    mm.flush(); del mm
    (data / "corpus.npy.tmp").rename(data / "corpus.f16")
    lens, art, lang = np.concatenate(lens), np.concatenate(art), np.concatenate(lang)
    rank = lens.argsort(kind="stable").argsort(kind="stable")
    len_bucket = (rank * 100 // len(lens)).astype(np.int16)
    bucket = np.array([bucket_of(int(a)) for a in art], dtype=np.int16)
    np.savez(data / "attrs.npz", lang=lang, len_bucket=len_bucket, bucket=bucket, article=art)
    # held-out queries: first rows of shard 0002 whose article is not in the corpus, 100 per language
    corpus_arts = set(art.tolist())
    qs = []
    for l in LANGS:
        v, _, ar = read_lang(data, l, ["0002"], 50_000)
        ok = [i for i in range(len(ar)) if int(ar[i]) not in corpus_arts]
        pick = ok[:: max(1, len(ok) // QUERIES_PER_LANG)][:QUERIES_PER_LANG]
        qs.append(v[pick].astype(np.float32))
    q = np.concatenate(qs)
    np.save(data / "queries.npy", q)
    # exact filtered truth (cosine over the float16 vectors, normalized, in float32 blocks)
    corpus = np.load(data / "corpus.f16", mmap_mode="r")
    attrs = {"lang": lang, "len_bucket": len_bucket, "bucket": bucket}
    masks = {k: f(attrs) for k, f in FILTERS.items()}
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    best = {k: (np.full((len(q), 10), -9.0, np.float32), np.zeros((len(q), 10), np.int32)) for k in masks}
    B = 50_000
    for s in range(0, len(corpus), B):
        blk = np.asarray(corpus[s : s + B], dtype=np.float32)
        blk /= np.linalg.norm(blk, axis=1, keepdims=True)
        sim = qn @ blk.T
        for k, m in masks.items():
            mm_ = m[s : s + B]
            if not mm_.any():
                continue
            idx = np.nonzero(mm_)[0]
            sub = sim[:, idx]
            bs, bi = best[k]
            allsc = np.concatenate([bs, sub], axis=1)
            allid = np.concatenate([bi, (idx + s)[None, :].repeat(len(q), 0)], axis=1)
            top = np.argpartition(-allsc, 10, axis=1)[:, :10]
            best[k] = (np.take_along_axis(allsc, top, 1), np.take_along_axis(allid, top, 1))
        print("truth", s, flush=True)
    for k, (sc, ids) in best.items():
        o = np.argsort(-sc, axis=1)
        np.save(data / f"truth_{k}.npy", np.take_along_axis(ids, o, 1).astype(np.int32))
    info = {k: {"rows": int(m.sum()), "fraction": float(m.mean())} for k, m in masks.items()}
    (data / "filters.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
