#!/bin/bash
# Round C54 second half: ANN round 3 with the candidate first (cancels the order effect of S3 range warmth), BM25
# cache-cold for both, then the range-decay experiment. Needs B, R, S20, S21 in the environment.
for arm in fresh cachecold warm; do
  for v in cand base; do C50_PORT=8394 ~/src-base/bench/c54/ab.sh $v-r3 ~/server-$v $arm 20; done
done
for v in base cand; do BM25=1 C50_PORT=8394 ~/src-base/bench/c54/ab.sh $v-bm25 ~/server-$v cachecold 20 --strace; done
~/decay.sh ~/probe2 ~/out/decay.jsonl
