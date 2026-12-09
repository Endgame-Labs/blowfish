"""JR4: CQADupStack from the BEIR zip as twelve BEIR-layout datasets `cqa-<forum>` (one benchmark: the mean over forums)."""
import io, sys, zipfile
import httpx
import common as C

FORUMS = ["android", "english", "gaming", "gis", "mathematica", "physics", "programmers", "stats", "tex", "unix", "webmasters", "wordpress"]
C.SPLITS.update({f"cqa-{f}": {"dev": None, "test": "test"} for f in FORUMS})
if __name__ == "__main__":
    r = httpx.get(C.BEIR_URL.format("cqadupstack"), follow_redirects=True, timeout=900)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    for m in z.namelist():
        parts = m.split("/")  # cqadupstack/<forum>/{corpus.jsonl,queries.jsonl,qrels/test.tsv}
        if len(parts) < 3 or ".." in m or m.endswith("/") or parts[1] not in FORUMS:
            continue
        dest = C.WORK / "data" / f"cqa-{parts[1]}" / "/".join(parts[2:])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(m))
    print("ok", file=sys.stderr)
