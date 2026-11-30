#!/bin/bash
# Round C54: paired 10M ANN arms, baseline then candidate alternately (2 rounds of 20 runs per cell).
# Needs B and R in the environment; binaries are ~/server-base and ~/server-cand.
for round in 1 2; do
  for arm in fresh cachecold warm; do
    for v in base cand; do
      C50_PORT=8394 ~/src-base/bench/c54/ab.sh $v-r$round ~/server-$v $arm 20
    done
  done
done
