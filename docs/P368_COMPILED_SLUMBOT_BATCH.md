# P368 tested compiled solver versus Slumbot: 4,000 hands

This experiment evaluates the **existing `ParallelSearchPolicy` and
`ParallelRangeSearch`**, tested in
`hunl-p368-parallel-advanced-search-20261216`, against Slumbot. It does not use
the newer throughput solver. P368 stays frozen and there is no training.

## Fixed design

| Item | Configuration |
| --- | --- |
| Batch job | `hunl-p368-compiled-slumbot-20261216` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Machine | One `c4-standard-24`, 24 vCPUs, 84,000 MiB requested memory, 100 GB boot disk |
| Parallel play | Three simultaneous hands in three independent anonymous sessions |
| Work per session | 1,334 / 1,333 / 1,333 fresh hands; exactly 4,000 in total |
| Pilot | None; every completed hand belongs to the main sample |
| Search per hand | Up to 16 cooperating native software threads per session; all three sessions share the same 24-vCPU affinity set; Torch/BLAS use one thread |
| Decision allowance | 60 seconds, including search finalization and committed P368 fallback |
| Independent watchdog | 75 seconds; stops the benchmark without sending an overdue action |
| Search settings | Original tested 65,536-round ceiling, batch size one, full-range turn/river search |
| Preflop/flop | Frozen P368 blueprint |
| HTTP coordination | One request in flight globally, at least 0.5 seconds between requests, 180-second timeout |
| Retries | No automatic game-request retries, replacement hands or Batch task retries |
| Benchmark allowance | At most 24 hours, including native numerical verification and session startup |
| Total task allowance | 26 hours, including bootstrap/dependencies/download; final 900 seconds reserved for publication |
| Privacy | Anonymous private sessions; no leaderboard registration |

The 4,000-hand target is the requested experimental sample, not a claim about a
provider-wide quota. Parallelism overlaps CPU search across hands while the
single paced transport preserves coordinated request handling.

This revision reduces the machine from 48 to 24 vCPUs while retaining the
tested solver and its 16-thread setting. The operating system schedules the
three native thread pools on the shared CPU set; each session does not have
16 dedicated vCPUs. Startup rejects fewer than 24 available CPUs on Linux,
and each worker records its actual affinity in the report. The 84,000 MiB
memory request leaves operating-system headroom within the machine's 90 GiB.

The completed reference experiment measured approximately 2.19 CPU cores used
on average during candidate decisions and 2.08 GiB peak worker RSS. Those
measurements motivate the smaller allocation, but do not establish equal
throughput under concurrent CPU contention. Completed solver iterations,
decision CPU usage, timing and fallback diagnostics remain available to assess
the changed allocation. This is a resource change, not a new search algorithm;
hardware equivalence has not been established by a matched performance test.

## Provenance and correctness checks

The launcher pins the P368 policy SHA-256, training manifest SHA-256 and Cloud
Storage generations. It stages those three immutable objects under the new
experiment's `inputs/` prefix with create-only uploads. The worker verifies the
training metadata, final recovery/reload markers and policy checksum before
loading it.

The source hashes of the tested solver and its dependencies are checked against
the original completed experiment's source archive. They are checked in the
local preparation source, inside the prepared archive, and again at runtime.
The numerical compiled-backend verification must pass before any live hand.
Its results are saved as `benchmark/backend_verification.json`. Compilation and
verification are outside individual decision clocks but inside the task and
benchmark budgets. This preserves the tested solver's source and settings;
the new code supplies the parallel Slumbot transport, scheduling and reporting.

The saved policy, source archive, job and launch plan are checksummed. Submission
revalidates the bundle and checks for both a duplicate job and a nonempty output
prefix. Earlier experiments remain read-only. There is no automatic launch,
extension, restart, monitoring schedule or public result submission.

## Analysis

The primary outcome is raw winnings in big blinds per 100 hands, with the
uncertainty interval and actual completed sample. This benchmark does not use
duplicated deals: the three anonymous sessions contribute distinct server hands. Historical
scores are unpaired and the opponent version is unverified, so differences from
earlier runs do not by themselves identify a causal search improvement.

The reports include mean, median, minimum, maximum and percentile decision
times, decision timing by street, CPU usage, solver throughput, overall search
and fallback diagnostics, attempted/completed/unresolved hand counts, and worker
shutdown status. Timing from all attempted decisions is distinguished from
timing in completed hands; timeouts are explicitly censored. A stop, transport
failure or unresolved hand produces an incomplete result rather than silently
replacing that hand.

An initial planning estimate is **roughly 8–12 hours plus provisioning/queue
time**. It extrapolates from a different earlier four-worker Slumbot run; this
compiled solver has a different cost profile, and the shared 24-vCPU allocation
has not been timed against Slumbot, so that range is uncertain. CPU contention
can also reduce search work within a fixed decision deadline without extending
that deadline. The implementation does not claim preserved playing strength.
The actual bounds are the 24-hour benchmark and 26-hour total task limits.

## Prepare and submit

Preparation is local and works without activating the training environment:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 -S tools/launch_compiled_slumbot.py \
  --output outputs/cloud-hunl-p368-compiled-slumbot-20261216
```

Once that immutable bundle exists, submit it explicitly:

```bash
python3 -S tools/launch_compiled_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-compiled-slumbot-20261216
```

Do not prepare over an existing local bundle. Submitting a duplicate job or
reusing an occupied cloud output prefix is rejected. A failed partial submission
requires inspection rather than an automatic rerun.

## Download analytical files only

After completion, this command selects only the fixed analytical allowlist from
the prepared plan. It never recursively downloads the experiment prefix and
excludes models, source archives, Batch logs and the larger private action audit.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 -S - <<'PY'
import json
from pathlib import Path
import subprocess

plan = json.loads(Path("outputs/cloud-hunl-p368-compiled-slumbot-20261216/launch.json").read_text())
destination = Path("outputs/hunl-p368-compiled-slumbot-20261216-results")
for name in plan["download_files"]:
    target = destination / name
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gcloud", "storage", "cp", plan["uri"] + "/" + name, str(target)], check=True)
PY
```

If setup failed before an optional analytical file was created, download the
available status and report first and inspect that failure. Do not substitute a
recursive download. Private, token-free `benchmark/hands.jsonl` is retained in
Cloud Storage for a separate audit if needed; it is not in this download set.

Batch releases its worker resources when the single bounded task ends. Result
snapshots and audit data persist in the private bucket. The final cloud status
marker is published after the available data; a final publication failure is
reported as `FAILED_PUBLICATION`, even when play itself finished.
