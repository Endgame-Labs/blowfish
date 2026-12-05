# VX2 worker report

VX2 verified HY1b, GH1c, and the short-bank replay fix together on
`wt/vx1`. The baseline was local main at `9e8cbc4`, which includes SP1
and SF5. The candidate merged that same main ref into `361a07c`.
The changelog merge preserves the SP1 and SF5 entries and consolidates
the graph-build gate, bank replay, and hybrid vector-cache changes.

## Semantics and API

The process-seeded hash supplies query identities and their order in
the bank. Replay advances by cursor through a snapshot of the distinct
entries. The short-bank attempt allowance and end-of-window decision
work with any order. The controller can advance at the last distinct
sample and still requires the parity confidence bound to accept a short
window. The existing bank tests cover deduplication, the bottom-k
sample, and stable ordering for the same finite query set in one
process. The heat tests exercise the production gate, including the
forecast horizon, rate reset, and scoped build-cost estimate.

The merged tests passed. Two scratch mutations isolated the VX1 fixes.
Restoring the old attempt budget failed
`a_small_bank_can_move_through_several_efforts`. Removing the final
short-bank decision failed
`a_complete_short_bank_contributes_evidence_at_its_last_sample`.
The release binaries use the existing HTTP API, storage format, and
settings. The quiet CPU controls lived in disposable diagnostic copies.

## Measurement

One on-demand `m7gd.2xlarge` in us-west-2 served the paired
measurements. Release builds used `target-cpu=neoverse-v1`, fresh
binaries, and verified mtimes and hashes. The servers had CPUs 0–5 and a
24 GiB cap. Clients had CPUs 6–7, and the disk cache used ext4 NVMe.
The NQ heat and CPU pair read the retained ANN fixture at 48 probes.
The hybrid and NB1 stores were rebuilt from the original data with
32 slabs each. Both arms opened the same layouts read-only, and the
rebuilt hybrid query array matched the retained NQ array byte for byte.

## Results

| Workload | M | V | V / M |
|---|---:|---:|---:|
| Eventual vector, IDs, idle | 7,408.0 q/s at ef 60 | 7,290.3 q/s at ef 75 | 0.984× |
| Eventual vector, hydrated, idle | 5,297.9 q/s at ef 60 | 5,178.6 q/s at ef 75 | 0.977× |
| Strong hybrid, hydrated | 132.4 q/s | 274.3 q/s | 2.07× |
| Eventual hybrid, hydrated | 130.9 q/s | 275.4 q/s | 2.10× |

Both vector graphs had finished construction and replay. Their
answer counters advanced by at least 99.8% of requests in each
sample. IDs cleared the 0.98× bar, and hydration missed by 0.25
percentage points at the independently chosen efforts. The hybrid
digests matched ordered IDs, distances, and hydrated data across
all 3,452 queries in both consistency modes and at both leg depths.

Before any graph served, V's active build reached 1,423.3 q/s for IDs
and 1,397.4 q/s hydrated, or 0.969× and 0.989× M's warmed IVF. M went
from 1,468.6 to 1,453.1 q/s and from 1,413.1 to 1,404.2 q/s when its
build started later. The build workers used about 1.9 cores during
open-loop heat and 0.08 to 0.23 cores during the closed-loop bursts
under Linux's idle scheduling class.

NQ reached usable in 585 seconds on V and 803 seconds on M, using
48 probes and a target rate of 600 eventual requests per second.
V began at 91 seconds and M at 343. NB1 reached usable in 350 seconds
on V and 370 seconds on M, with build starts at 70 and 100 seconds.
The NB1 candidate replayed a distinct bank of 500 queries and the
finished graph earned a serving effort of 363, versus 290 on M.

The construction repeat reached 0.990× IDs and 0.991× hydrated
throughput against warmed M, with both builds timed before the graph
served. A temporary M control pinned the same idle finished graph at
each effort. Hydrated throughput fell 4.4% from ef 60 to ef 75. At
matched ef 75, V reached 1.054× for IDs and 1.008× with hydration
versus that control. M's pins each have one six-second sample. The
default hydrated guard still reads 0.977× at the two natural beams.

## Quiet CPU

The 400-q/s pinned runs measured process CPU. Main spent
0.688 CPU-ms/query at ef 60 and 0.713 at ef 75, medians of three.
At ef 75 the candidate spent 0.791 with its bank offer, 0.750 with
hashing alone, and 0.743 with the offer bypassed. These are single
samples from the same candidate graph, with full graph coverage.
The observed offer increment was 0.049 CPU-ms/query, including
0.008 CPU-ms/query for the single-write hash.

Candidate ef 60 used 0.683 CPU-ms/query with hashing alone and
0.713 with the offer bypassed, both at full graph coverage. The
ordinary offer sample measured 1.236 at 98.8% graph coverage,
so its fallback cost leaves the ef 60 offer increment unverified.
The final replacement reached idle at the EC2 cutoff. Its recovered
log ends before a timed sample.

## Validation and release state

The semantic merge is `56b1b38`. Workspace Clippy with all targets
and denied warnings passed. The full default-debug workspace test
at nice 19 and three Cargo jobs passed with **1,095 passed, 0 failed,
and 39 ignored** on the merged runtime. Under shared CPU load, a
repeat hit the slab-repack test's two-minute rebuild polling bound.
The test passed in isolation, and the full suite was retried with
four test threads. The reporting commit changes Markdown only.

Matched-effort hydrated throughput and hybrid quality cleared their
checks. The default hydrated result was 0.977× against the 0.98×
bar, and the clean ef 60 offer estimate remains open. The benchmark
tables are in `docs/benchmarks.md`.

## Teardown

The measurement host ran for 2.96 instance-hours. An initial launch
with no SSH key attached was replaced before measurements and used
102 seconds. Total compute was 2.98 instance-hours, about $1.27.
Both instances, their root volumes, key pairs, security groups,
and the `tmp/vx2/` objects were removed. The retained and staged
object lists matched across the read-only runs. A reboot recovered
the final CPU log after the scheduled shutdown blocked new SSH
logins.
