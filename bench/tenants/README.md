# NB3: 10,000 tenants on one node

`prepare.py` builds the dataset from the first 1,000,000 rows of BEIR NQ (Cohere embed-english-v3, 1,024-d f16): 10,000 tenants,
987,288 rows. `tenants.py` runs the phases (`load`, `snap`, `traffic`, `recall`, `newtenant`, `delete`, `cleanup`) against one
engine adapter from `engines.py`. `run.sh` starts an engine pinned to CPUs 0-5 with 24 GiB, runs the harness pinned to CPUs 6-7,
and removes the engine's data. `report.py` prints the tables from `results/nb3-results.jsonl`; `results/nb3-rss-samples.jsonl` has
RSS and open files every 30 s.

```sh
cd bench/tenants
curl -sSL -o raw/corpus/0000.parquet https://huggingface.co/datasets/CohereLabs/beir-embed-english-v3/resolve/main/nq/corpus/0000.parquet  # and queries/test.parquet
uv run python -I prepare.py RAW DATA
BUCKET=my-bucket ./run.sh blowfish --rate 30 --duration 1200      # or qdrant_single, lancedb_local, opensearch_single, paradedb_single, ...
uv run python tenants.py http --url https://api.example.com --key KEY --prefix nb3- --data DATA --out out.jsonl   # turbopuffer
```
