# P368 combined and river-sweep Slumbot benchmarks

These two private experiments measure the original combined-search agent and its
river-sweep-only counterpart against Slumbot. Each plays **4,000 new main-study
hands, with no pilot**. P368 remains frozen; neither experiment trains a model or
registers a public leaderboard account.

| Variant | Job | Agent |
| --- | --- | --- |
| `combined` | `hunl-p368-combined-slumbot-extension-20261221` | Original P368 + advanced search + compiled parallel solver + throughput optimization + river sweep |
| `river_sweep` | `hunl-p368-river-sweep-slumbot-20261221` | Same agent and search settings, using the original river-sweep turn backend and parallel river backend without throughput optimization |

The combined variant extends the historical
`hunl-p368-combined-slumbot-20261218-r2` sample. It reports the new 4,000 hands
separately and, after checking the historical report and every historical result
against pinned identities, writes a cumulative report for up to 8,000 hands.
The river-sweep variant has no historical pooling.

## What is held fixed

Both agents retain the original P368 preflop/flop policy, betting tree, turn
sweeps over 48 public river-card candidates, original iteration ceilings,
conservative fallback, and deployment weight `N / (N + 64)`. They have the same
60-second inclusive decision allowance and 75-second hard watchdog. These jobs
do **not** introduce fixed deployment weights, card-level parallelism, balanced
flop search or adaptive river stopping. New action-sampling seeds provide fresh
random streams; the search seed remains `20261222`.

The current working tree contains subsequent changes to three files.
Preparation restores `combined_range_search.py`, `combined_kernel.cpp` and
`combined_search_evaluate.py` from the original archived
bytes inside each new source archive. The portable snapshots and their provenance
are under `experiments/frozen/combined-slumbot-20261218-r2/`. Preparation verifies
all original dependency hashes; it does not modify the working-tree solver.
Every runtime source file is additionally recorded in `source_integrity.json`,
which the cloud worker checks before loading P368. The bootstrap checks the whole
archive digest independently.

## Hardware, timing and API use

Both jobs run in project `praxis-citron-391817`, compute region `us-central1`, on
one **`c4-highcpu-48`**. Batch requests 48 vCPUs and **90,000 MiB** from the VM's
96 GiB memory. Four concurrent hands receive disjoint sets of 12 vCPUs, with
single-threaded Torch inference. The existing 16 GiB native-solver bound is not
a total-process memory bound: scoring records process RSS and Linux cgroup
current/peak memory to measure the complete workload.

The expected duration is approximately **10–12 hours per job**, excluding the
Batch queue. This is an estimate from the previous combined run, not a measured
highcpu result; memory bandwidth and the different native backend can change
throughput. Setup is capped at three hours, scoring at eighteen hours, and the
entire task at twenty-one hours. A 900-second publication reserve is included in
that task cap. Slow setup or publication preparation can therefore reduce the
available scoring time. The report distinguishes complete and partial samples.
There are no automatic task or game-request retries.

If Slumbot may have received a request but its response is lost, the
coordinator discards that hand and retires its anonymous session. The other
workers finish their hands. The affected worker starts a fresh session at
its next reservation. It never resends the uncertain request. Only settled hands
count towards the target. A discard frees one place for a fresh deal.
For example, three discards require 8,003 attempts to score 8,000 hands.
The deadline still applies. A rate limit, certificate verification failure, explicit API
rejection or three provider failures without a settled hand stops the run.

A job that reaches its settled target after discards exits successfully
with `COMPLETE_WITH_DISCARDS`. Missing outcomes can still bias the estimate.
Check
`discarded_hands` and `completed_confirmation_hands` in `benchmark/report.json`
or the `benchmark` section of `cloud_status.json`. Each discard records the
operation, worker, ordinal and failure category. Use the global ordinal to
identify an attempt. Local hand numbers restart with each new session, so
the journal also records `session_index` within each worker. Previously
prepared bundles retain the behaviour of their archived code.

All four workers share one serialized HTTP gateway with a minimum 0.5-second
request interval. **Run these two jobs sequentially.** The gateway limit applies
within one job; launching both together would double the aggregate API envelope.
Before writing any cloud objects, the launcher refuses submission if a job from
either new experiment family is still queued, scheduled, running or otherwise
nonterminal. A completed or failed peer permits the next job. There is no
automatic scheduling or monitoring.

Results are written beneath
`gs://praxis-citron-391817-fhp-escher-results/hunl/`. Submission checks that the
bucket is regional `EUROPE-WEST1`; compute remains in `us-central1`. Numerical,
cancellation, legal-policy and deadline checks must pass before live hands.
Fixed-position throughput is recorded diagnostically, with no speed threshold.

## Prepare and run

Run from the HUNL repository. Preparation uses the standard library only and
does not submit a job:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 -S tools/launch_sweep_slumbot.py --variant combined
python3 -S tools/launch_sweep_slumbot.py --variant river_sweep
```

Prepared directories are immutable. If they already exist, use their existing
`launch.json`, `job.json`, `run.sh` and `source.tar.gz` rather than preparing them
again. Submission validates every prepared file, verifies the output bucket,
checks that the Batch job and output prefix do not already exist, verifies the
P368 source identity, and uses create-only uploads. Combined-history reads use
pinned object generations and independently verified sizes and SHA-256 hashes.

Start the combined extension:

```bash
python3 -S tools/launch_sweep_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-combined-slumbot-extension-20261221
```

After that job reaches a terminal state, start the river-sweep benchmark:

```bash
python3 -S tools/launch_sweep_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-river-sweep-slumbot-20261221
```

## Analysis and interpretation

The exact analytical download allowlist is saved in each plan's `download_files`.
It includes the design, report, completed hand results, per-decision timing,
backend/resource preflight, source verification and cloud status. The combined
variant additionally includes historical-source verification and the cumulative
report. Model files, source archives, logs and full action journals are excluded
from that list. Private token-free audit journals remain separately available in
cloud storage.

The new combined result is the primary standalone result. Its cumulative report
adds independent historical hands descriptively; the VM type changed and the
opponent version is unverified. Likewise, comparing these two Slumbot runs is an
unpaired comparison, not a duplicate-deal head-to-head experiment. Report
confidence intervals, completed sample counts, errors, fallback rates, actual
decision timings, useful solver work and memory alongside winnings. A completed
Batch job alone does not establish that all 4,000 hands were played.


## Further 8,000 hands with combined search

Run `hunl-p368-combined-slumbot-extension-8k-20261222` evaluates the same frozen P368
combined agent on 8,000 fresh Slumbot hands. Throughput optimisation and
coordinated river sweeps remain enabled. The four action seeds are 36822101
through 36822104. No network weights change. Allow 18–24 hours for scoring
based on the previous 4,000 hands, plus queue and setup time. The hard task
budget includes three hours for setup, up to 36 hours of scoring and 15 minutes
for publication.

The launcher pins the reports and hand journals from the original 4,000 hands
and the 4,000-hand extension. The fresh report is the primary result.
The descriptive cumulative report uses each of the three cohorts once,
without feeding the previous cumulative report back into the calculation.
Incomplete samples retain their actual settled hand counts.

This extension uses one `n4d-custom-48-32768` VM with 32 GiB of RAM.
Batch requests 28 GiB across four 12-vCPU workers, leaving 4 GiB for
the VM and Batch agent. Compare fixed-position throughput with the C4 runs
because CPU speed affects how many sweeps fit in the 60-second decision budget.

Prepare once from the repository root using the dedicated profile.

```bash
HUNL_COMBINED_EXTENSION=16k python3 -S tools/launch_sweep_slumbot.py --variant combined --output outputs/cloud-hunl-p368-combined-slumbot-extension-8k-20261222-n4d
```

After any other sweep Slumbot job has finished, submit the prepared directory.

```bash
HUNL_COMBINED_EXTENSION=16k python3 -S tools/launch_sweep_slumbot.py --submit-prepared outputs/cloud-hunl-p368-combined-slumbot-extension-8k-20261222-n4d
```

## Continue the interrupted 8,000-hand extension

The original job settled 5,446 of 5,450 attempts. Its first continuation
settled 2,058 of 2,062. The next continuation needs 496 settled hands to
reach 8,000. It uses the same N4D layout, frozen solver and 60-second
decision budget, with fresh action seeds. Allow roughly one to two hours
for play. The 12-hour play cap, three-hour setup cap and 15-minute
publication reserve still apply. The launcher verifies the reports and
hand journals of all four earlier runs before submission.

Prepare the continuation once from the repository root.

```bash
HUNL_COMBINED_EXTENSION=resume-496 python3 -S tools/launch_sweep_slumbot.py --variant combined
```

Submit the prepared continuation once.

```bash
HUNL_COMBINED_EXTENSION=resume-496 python3 -S tools/launch_sweep_slumbot.py --submit-prepared outputs/cloud-hunl-p368-combined-slumbot-extension-8k-20261222-r3
```

The fresh report covers only this continuation. The cumulative report
combines the three extension runs under `resumed_extension` and records
the eight earlier unresolved attempts separately. Reaching 8,000 settled
extension hands brings the descriptive pooled sample to 16,000.

## C4 highcpu replication after 16,000 settled hands

The `c4-return` profile plays **4,000 fresh private Slumbot hands** with the
P368 Combined policy from hands 4,001–8,000, preserving that run's
`c4-highcpu-48`, 90,000 MiB Batch request, four disjoint 12-vCPU worker
sets and 60-second decision budget. Every settled hand counts. There is no
pilot, training, public account or change to the solver. Allow about 9–11
hours for play, plus queueing, setup and publication. The earlier highcpu
benchmark took 9.4 hours including qualification. The scoring and task caps
remain 18 and 21 hours respectively.

The reference is `hunl-p368-combined-slumbot-extension-20261221`. Its source
archive SHA-256 was
`14a2571f8f94f765c68bcefe272353c5568b9acdc726a371ba3d77a0a65f5b01`.
The two archived files under
`experiments/frozen/combined-slumbot-extension-20261221/` restore the
exact agent adapter and preflight. The original 27 implementation hashes,
P368 identity and search configuration remain pinned. The search seed is
20261222. Action sampling uses new streams 36827101–36827104. The coordinator
retains the later provider recovery fix. It never replays an ambiguous request.
Discarded attempts stay visible and only new settled deals replace them.

The standalone score in `benchmark/report.json` is for the fresh sample.
The main contrast in `benchmark/cumulative_report.json` is fresh C4 minus the
8,000 N4D hands, with an independent-hand 95% Welch interval in bb/100.
The second contrast uses only the earlier 4,000 C4 highcpu hands. The file
also contains the pooled highcpu result, descriptive total across all
20,000 hands, full-stack results and worker-level search diagnostics.
The initial 4,000 on C4 standard enter only the overall historical total.
The five historical score journals are verified using the manifest in
`hunl_escher/full_stack_inputs.json`. The eight unsettled historical attempts
are excluded from the score. No cumulative report is reused as an input.
Compare `benchmark/resource_preflight.json` on the same four public test
positions to assess changes in work and action probabilities.

A rebound would support the hardware hypothesis. The matches took place on
different dates, with independent deals, sessions and an unverified Slumbot
version. Neither the observed score nor an interval isolates hardware as the
cause. An incomplete fresh sample is explicitly labelled.

From the repository root, prepare once. Skip preparation if the bundle is
already present.

```bash
HUNL_COMBINED_EXTENSION=c4-return python3 -S tools/launch_sweep_slumbot.py --variant combined
```

Submit only after other Slumbot benchmarks have stopped. The launcher checks
for active Slumbot jobs in the project and region before staging files. It
also checks for duplicate names, an empty output prefix, the regional
europe-west1 destination bucket and the pinned policy and history inputs.

```bash
HUNL_COMBINED_EXTENSION=c4-return python3 -S tools/launch_sweep_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-combined-slumbot-extension-c4-return-20261226
```
