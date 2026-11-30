#!/bin/bash
# Round C54 H3: does S3 serve a range faster when another process touched the same object region minutes earlier?
# Usage: h3.sh PROBE BUCKET REGION KEY OUTFILE   (reads only; ~31 minutes)
# Regions are 128 MiB of KEY: A 0-127 (touched 30 min before the read), B 128-255 (5 min), C 256-383 (1 min),
# D 384-511 (control, not touched by this script), E 512-639 (touched 1 min before, read at the same bytes).
# Touch = 4 KiB at the start of each MiB. Read = 64 KiB at +512 KiB in each MiB (E: +0), from a new process.
P=$1; B=$2; R=$3; K=$4; O=$5
t() { $P touch $B $R $K $1 128 >/dev/null; }
r() { $P region $B $R $K $1 128 65536 $2 | sed 's/"mode":"region"/"mode":"h3-'$3'"/' >> $O; }
: > $O
t 0
sleep 1500
t 128
sleep 240
t 256; t 512
sleep 55
r 384 524288 control1
r 0 524288 A30m
r 128 524288 B5m
r 256 524288 C1m
r 512 0 E1msame
r 384 524288 control2
