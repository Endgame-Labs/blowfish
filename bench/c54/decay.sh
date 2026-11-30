#!/bin/bash
# Round C54 H3c: how long is a range fast after it was read, and does a neighbor of a read range benefit?
# Usage: decay.sh PROBE OUTFILE (needs B, R, S20, S21 in the environment; reads only; about 16 minutes).
# Each condition reads 64 ranges of 64 KiB (one per MiB of a 128 MiB region, 32 at a time, brand-new client)
# the first time, waits GAP seconds, then reads at the same offset plus SHIFT bytes from another new client.
P=$1; O=$2
: > $O
cond() { # label key base gap shift
  ( $P region $B $R $2 $3 64 65536 0 | sed 's/"mode":"region"/"mode":"first-'$1'"/' >> $O
    sleep $4
    $P region $B $R $2 $3 64 65536 $5 | sed 's/"mode":"region"/"mode":"again-'$1'"/' >> $O ) &
}
cond same10 $S20 0 10 0
cond same60 $S20 64 60 0
cond same300 $S20 128 300 0
cond same900 $S21 0 900 0
cond adjacent10 $S21 64 10 65536
cond shift256k10 $S21 128 10 262144
wait
