# P368 card-parallel search against Slumbot

Run: `hunl-p368-card-parallel-slumbot-20261219`.

This private experiment measures P368 with the compiled throughput solver and
full river sweeps, adding parallel evaluation of public river cards. It retains
P368 unchanged on preflop/flop and the existing late-street betting tree, range
model, admission rules and deadline-finalization correction.

## Fixed study design

| Setting | Value |
| --- | --- |
| Opponent and sample | Slumbot, 4,000 main hands, no pilot |
| Hosting | Google Batch, `praxis-citron-391817`, `us-central1` |
| VM | One `c4-standard-48` |
| Concurrent play | Three private anonymous sessions with a shared hand queue |
| Per-decision CPU allocation | 16 vCPUs, disjoint topology-aware affinity groups |
| Native parallelism | One bounded worker team; up to four public-card contexts |
| Decision allowance | 60 seconds, including preprocessing and finalization |
| Independent watchdog | 75 seconds; an unsent overdue action is rejected and play stops |
| Accepted turn policy | 87.5% search + 12.5% P368, independent of sweep count |
| Accepted river policy | 100% search, retaining the existing river certificate |
| Unsupported/late candidate | P368 fallback with the actual played policy committed |
| Iteration ceiling | 1,048,576, shared with the existing combined configuration |
| Budgets | 3h setup + at most 24h scoring + 1h publication; 28h total task cap |

The fixed mixture is an experimental choice. Extra completed sweeps improve the
searched policy without also increasing its deployment weight. Admission and
fallback can still affect the proportion of decisions using search, so the
report records both proposed and actually deployed search.

Planning estimate: roughly **13–15 hours of scoring**, or **14–17 hours overall**,
excluding Batch scheduling. This extrapolates from the previous four-session
run; it is not a measured runtime for the new solver. A cap or interruption
produces an explicitly incomplete result, not a successful 4,000-hand result.

## Native solver change

The new `CardParallelRangeSearch` freezes the current strategies at the start
of a complete turn update. Four card contexts hold independent contiguous
working arrays. A single persistent team distributes card/node/hand work across
the assigned threads; card contexts do not create nested pools.

Per-card contributions are reduced in ascending public-card order, preserving
the existing full-sweep update. A bank switch publishes an update only after
both players and all 48 public candidates have completed. Cancellation leaves
the last completed regrets and averages intact. Private-card conflicts and
chance weighting remain unchanged. River solving retains the existing
alternating CFR+ update dependency.

Memory accounting includes every card context and contribution buffer. The
per-decision memory limit remains 16 GiB. Allocation is not evidence of useful
CPU utilization; both native worker activity and process CPU/wall time are
recorded.

## Checks before any Slumbot hands

1. Verify the P368 checkpoint and metadata, the frozen dependencies, and every
   archived runtime file against the source-integrity manifest.
2. Compile and compare the new kernel with the existing solver at identical
   iteration counts. Check both seats, reductions, complete-sweep accounting,
   cancellation, resumption and bounded worker allocation.
3. Measure three fixed turn positions simultaneously in **12, 16, 16, 12** thread
   phases. Each phase has a fresh policy/cache and a 60-second decision allowance.
   Corresponding positions and exact native input ranges are hashed. Twelve-thread
   affinity groups are whole-core subsets of the corresponding sixteen-thread
   groups. Record paired sweep rates, completed sweeps, latency, CPU use and memory.
4. Validate a final river phase with the production three-by-sixteen layout.

The comparison is diagnostic and does not select the production layout. A valid
twelve-thread P368 fallback is reported rather than causing a speed-related
failure. Sixteen-thread production fixtures must deploy supported search at the
fixed mixture. Numerical, deadline, commitment or resource-accounting failures
stop the job before live play. These checks are engineering fixtures, not pilot
hands or excluded poker observations.

## Private scoring and analysis

Every completed hand belongs to the main sample. A shared atomic reservation
queue distributes work without fixed per-session quotas. HTTP requests remain
serialized and paced across all sessions. Ambiguous/unresolved hands are never
silently retried or replaced; provider or worker failures stop further play and
preserve partial results. No leaderboard login or registration is performed.

The analytical report includes winnings, bb/100 and uncertainty, hand counts,
session results, mean/median/minimum/maximum/p95/p99 decision latency, effective
CPU usage, complete sweep throughput, memory, fallback reasons, deployed
mixtures and shutdown status. Censored decisions and incomplete samples are
identified separately.

The result estimates this agent's absolute performance against Slumbot. It does
not isolate a causal playing-strength effect of sixteen versus twelve threads:
the offline comparison isolates computation, while historical Slumbot runs use
different deals and a different deployment-mixture rule.

## Prepare and submit

Preparation uses only the Python standard library and creates a new immutable
bundle. It neither uploads nor submits a job:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_card_parallel_slumbot.py \
  --run-name hunl-p368-card-parallel-slumbot-20261219 \
  --output outputs/cloud-hunl-p368-card-parallel-slumbot-20261219
```

After preparation, submit that exact bundle:

```bash
python3 tools/launch_card_parallel_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-card-parallel-slumbot-20261219
```

The launcher checks bundle integrity, the remote P368 manifest, job-name
uniqueness and an empty destination prefix. It uses no automatic task retries,
extensions or chat monitoring. Batch releases the worker resources on exit.

`launch.json` records a strict `download_files` allowlist containing reports,
per-hand outcomes, decision metrics, scaling measurements and verification
records. Models, source archives, logs and full action journals are excluded
from analytical downloads. Token-free action journals are preserved separately
in cloud storage for audit.
