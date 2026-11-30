#!/bin/bash
# Round C54 H3b: is S3 slower for a key nobody read for a while, and what keeps it fast?
# Usage: warmth.sh PROBE OUTFILE   (needs B, R, S05..S17, MARK in the environment; reads only; about 10 minutes a rep)
# Each condition idles 90 s (touching a key every 3 s, or not), then a brand-new client reads 32 random 64 KiB
# ranges of a key that none of the other conditions touched. Two reps use different slabs.
P=$1; O=$2; G=${GAP:-90}
run() { $P warmth $B $R "$1" "$2" $G $3 $4 >> $O; }
: > $O
for rep in 1 2; do
  if [ $rep = 1 ]; then a=($S05 $S06 $S07 $S08 $S09 $S10 $S11); else a=($S12 $S13 $S14 $S15 $S16 $S17 $S07); fi
  run ${a[0]} ${a[0]} none
  run ${a[1]} ${a[1]} head
  run ${a[2]} ${a[2]} get1
  run ${a[4]} ${a[3]} get1
  run ${a[5]} $MARK get1
  run ${a[6]} ${a[6]} none
done
