# P368 combined search against Slumbot: 4,000 private hands

This experiment evaluates the exact `CombinedSearchPolicy` / `CombinedRangeSearch`
candidate archived in `hunl-p368-combined-search-20261218`: frozen P368 plus
advanced turn/river search, the compiled parallel and throughput-optimised solver,
and the coordinated 48-public-card river sweep. It does not retrain P368 or alter
the solver, the betting tree, the opponent-range model, or the early-street policy.
Source-file checksums and the frozen P368 checkpoint/manifest are verified before
live play. The reference's selected 12-thread solver configuration, 1,048,576-round
ceiling, minimum 64 turn iterations and 60-second decision allowance are retained.

## Compute and duration

- Project `praxis-citron-391817`, region `us-central1`; one Google Batch task on a
  `c4-standard-48`, requesting 48 vCPUs and 180,000 MiB RAM.
- Four independent private Slumbot sessions. Each search receives a disjoint team
  of 12 vCPUs; Torch and BLAS use one thread. The layout duplicates the reference's
  qualified 12-thread team instead of oversubscribing the machine.
- An atomic global queue assigns all 4,000 fresh hands as workers become available.
  There are no static per-worker quotas, replacement hands or pilot hands.
- Offline concurrent qualification gates numerical agreement, valid complete
  sweeps, immutable strategy commitments, cancellation/deadlines and affinity
  before any Slumbot session is opened. Those correctness checks still stop the
  job on failure. Useful solver throughput and historical rate comparisons are
  measured and reported only; they never determine admission. This records
  resource use without claiming that all 48 CPUs will remain busy during
  early-street policy calls or HTTP waits.
- Expected play time **9–11 hours**, approximately **10–12 hours including setup
  and finalisation**, excluding Google Batch queue/provisioning delays. This is a
  planning estimate, not a guarantee or a shortened search budget. The historical
  compiled Slumbot run took 13.12 hours with three sessions, versus four here;
  search occurrence, public-tree complexity and opponent responses can differ.
- Setup must qualify within three hours of task start. Main play has an 18-hour
  cap starting after workers initialise; the inclusive Batch cap is 21 hours,
  with 900 seconds reserved for final publication. The earlier bound always wins.

The unchanged search finalisation reserve stays inside 60 seconds. An independent
75-second watchdog rejects unsent late decisions and stops the benchmark. Global
HTTP concurrency is one, requests are paced at least 0.5 seconds apart, and there
are no automatic game-request retries. Ambiguous provider outcomes stop all
sessions and are reported; they are never silently replaced. No public account
or leaderboard entry is created.

## Prepare and launch

Revision 2 removes the historical-throughput admission threshold at the user's
request. The original `hunl-p368-combined-slumbot-20261218` attempt passed its
functional checks but stopped before playing any live hands because measured
rates were 85–89% of the historical reference, below the former 90% threshold.
The `-r2` run retains those measurements and all correctness checks. The policy,
solver, compute allocation, decision limits and sample size are unchanged.

From the HUNL repository:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_combined_slumbot.py \
  --run-name hunl-p368-combined-slumbot-20261218-r2 \
  --output outputs/cloud-hunl-p368-combined-slumbot-20261218-r2

python3 tools/launch_combined_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-combined-slumbot-20261218-r2
```

The first command is offline and creates an immutable source archive, plan and
Batch specification. Only the second submits paid work. Submission verifies the
prepared files, refuses an existing job or populated destination, and stages
inputs with generation preconditions. Automatic task retries are disabled.
A new run name requires a new output directory; prior benchmark results and the
P368 checkpoint location are protected against overwrite.

## Analysis and interpretation

The main result is raw winnings in bb and bb/100, with its 95% hand-level interval.
The report separates completed-hand statistics from unresolved attempts and
identifies any incomplete sample. Historical Slumbot comparisons remain unpaired
and the opponent's version is not verified.

Decision diagnostics include mean, median, minimum, maximum and tail latency;
search admission/fallbacks; completed learning rounds and useful throughput;
process CPU time/effective cores; worker affinity; and the measured concurrent
resource qualification. A larger CPU allocation is not itself evidence of useful
work or greater playing strength.

The analysis-only allowlist is stored in `launch.json` as `download_files`. It
contains design/report, per-hand results, decision metrics, policy/source checks,
backend and resource preflight results, and cloud status. It excludes model
weights, archives, system logs and full action journals. Token-free action
journals remain in private Cloud Storage for a separate forensic audit if needed.
Batch releases its worker VM when the task finishes. No training VM is changed,
and there is no chat automation or automatic follow-up experiment.
