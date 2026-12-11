# Round QF1 raw results

One JSON line per run: recall@10, and the 16-client q/s of each pass. Medians and the paired ratios are in
[docs/benchmarks.md](../../../docs/benchmarks.md), Round QF1; `qf1_agg.py` computes the paired table.

- `qf1.jsonl`: blowfish. Tags `fin-` and `fin3-` are the paired passes (24,000 requests, base then cand), `all2-` is the
  unfiltered re-pair, and `fuse-` the scan single-pass change alone. `base0`, `prof-`, and `fuse-` were taken with the
  older `measure.qps` clock (it reads low at 24,000 requests); `base1` and later use `qf1_drive.py`'s.
- `qf1-cpu.jsonl`: server cycles, instructions, and CPU ms per query (`qf1_cpu.sh`).
- `qf1-qdrant.jsonl`: Qdrant 1.20 at `hnsw_ef` 64, 128, 256, and 512 (`qf1_qdrant.sh`).
- `qf1-sweep.jsonl`: the post-filter and allowed-only walk sweep on `len_bucket < 50` (12,000-request passes).
- `sweep1.jsonl`: the first sweep (allowed-only beam on `len_bucket < 50` and `lang = de`; scan shortlist and screen on
  the two bucket filters), taken with the older clock at 12,000 requests.
- `qf1b.jsonl`, `qf1b-k100.jsonl`, and `qf1b-nq.jsonl` (Round QF1b, run 1: arms `base`, `a` shortlist 15, and `b` screen 1,000 too) and
  `qf1b2.jsonl`, `qf1b2-k100.jsonl`, and `qf1b2-nq.jsonl` (run 2: arms `base`, `a`, and `c`, which ships with shortlist 20): the same-graph passes,
  the recall@100 check, and the warm-NQ filtered recall@10 check. `qf1.jsonl` and `qf1-cpu.jsonl` measured the first candidate,
  which was withdrawn.
