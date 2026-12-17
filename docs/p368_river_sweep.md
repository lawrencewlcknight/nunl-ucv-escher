# P368: coordinated full-river sweeps

This fresh exploratory experiment compares `RiverSweepSearchPolicy` with
`ParallelSearchPolicy` using the frozen P368 checkpoint. The candidate changes
turn solving: each completed sweep evaluates all 48 public river cards in
parallel against one fixed strategy profile, then commits one atomic
linear-CFR update. The control retains serial sampled public-card updates.
Both retain P368 on preflop and flop and use the same current-river solver.
There is no training, pilot, historical pooling, automatic extension or
external benchmark.

This is a separate experiment from both the flop-rollout comparison and the
native-throughput comparison. It tests a different turn update schedule and
admission threshold. It is not a pure implementation-speed comparison, nor
an extension of an earlier sample.

| Setting | Fixed value |
| --- | --- |
| Run | `hunl-p368-river-sweep-search-20261217` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Machine | One standard `c4-standard-24` |
| Requested resources | 24 vCPU, 84,000 MiB memory, 100 GB disk |
| Simultaneous matches | Two, with 12 native solver threads per match |
| Torch / BLAS | One thread per match |
| Main sample | 500 independent duplicate pairs / 1,000 hands |
| Pairing | Same deal with agents swapping seats |
| Seed | `20261219` |
| Primary outcome | Candidate winnings versus control, bb/100 |
| Interval | Two-sided 95% interval over complete duplicate-pair means |
| Decision allowance | 60 seconds including preparation and finalization |
| Outer decision watchdog | 75 seconds; a failure guard |
| Candidate turn batch / minimum | 48 cards / 64 complete full-river sweeps |
| Control turn batch / minimum | One card / 512 sampled updates |
| Shared late iteration ceiling | 1,048,576 |
| Shared average delay / blueprint prior | 16 / 64 iterations |
| Shared solver memory / node limits | 16 GiB / 2,147,483,647 nodes |
| Total task cap | 43,200 seconds / 12 hours, including setup |
| Engineering preflight cap | 1,800 seconds inside the total cap |
| Final publication reserve | 900 seconds inside the total cap |
| Automatic task retries | Zero |

The provisional runtime estimate is **8–10 hours plus provisioning and queue
time**, subject to measured throughput. This is not a completion guarantee.
Setup, dependency installation, checkpoint transfer, compilation, preflight,
play and publication all consume the same 12-hour allowance. Evaluation stops
900 seconds before the hard task limit. A separate process-group timeout
bounds stalled setup. An incomplete sample stays incomplete in its report;
no extra task or extension is launched automatically.

## What a full sweep means

A candidate sweep holds the strategy profile fixed while evaluating the full
48-card public river set in bounded parallel chunks. By default, two card
coordinators share one persistent pool of 12 native workers. Workers cooperate
on card evaluations; they do not run separate adaptive CFR iterations. Card
contributions are averaged in canonical order. Independently owned reduction
buffers are reused to stage the next learning tables; their increments become
visible only after all required work and validation complete, with one
linear-CFR update number for the whole sweep. A deadline or other abort discards unfinished learning;
recomputable caches and attempted-work diagnostics may remain.
All existing private-card compatibility and public-belief semantics remain in
force. Committed probabilities for past actions, including fallback actions,
remain immutable.

After four public cards there are 48 possible public river cards, of which
exactly 44 are compatible with any fixed pair of private two-card hands. The
kernel applies `48/44` inside the chance branch and the outer sweep averages
with `1/48`, yielding the correct `1/44` weight without renormalizing the
private ranges. A fold before chance is averaged once and receives no chance
importance factor.

The candidate's `turn_min_iterations=64` means **64 actual completed full
sweeps**, each containing the 48-card work. It is not a conversion of the
control's 512 sampled updates by dividing by 48. It is a separate admission
threshold that the engineering preflight must qualify before scored play.
Coverage and admission are not convergence guarantees.

The candidate retains the existing average delay of 16 and blueprint prior
of 64. Those values are not silently scaled by the number of cards. A sweep
reduces public-card sampling noise, but it makes only one adaptive update.
There can therefore be fewer opportunities to adapt the strategy within the
same decision time. Keeping the 64-iteration prior can also materially affect
candidate mixtures when only a modest number of sweeps complete. These are
playing-strength risks, not reasons to equate card evaluations with adaptive
updates. The scored comparison is needed to measure their combined effect.

Both arms use the common 1,048,576 late-iteration ceiling instead of the
historical 65,536 ceiling. The control is consequently the compiled parallel
policy under this higher ceiling, not an exact historical replay. Betting-tree
restrictions, fallback behavior and the 60-second decision allowance remain.
Current-river search is identical between arms.

## Required engineering preflight

No scored hand starts unless the preflight returns explicit `PASS`,
`admission_gate_passed=true` and `workers_stopped=true`. It independently checks
the native reference behavior and tests the actual P368 candidate on fixed
turn positions under the intended resource budget. Accepted candidate turn
searches must meet the complete-sweep threshold and full-card coverage;
reported card counts must agree with committed sweeps. The preflight also
checks deadline behavior and immutable action commitments. Its thresholds and
measurements are published in `engineering_preflight.json`.

A failed or missing gate produces `QUALITY_GATE_FAILED` with zero scored
hands. These are engineering positions, not excluded pilot games. A passing
preflight establishes readiness under the tested conditions; it does not
establish convergence, optimal play or improved playing strength. The fixed
production configuration cannot silently change to make a failed gate pass.

The final local preparation test on macOS arm64 completed **81 full sweeps in
59.69 seconds** of measured wall time for one real P368 turn decision, using
12 native threads and two-card chunks. All 48 boards received exactly 81
committed updates (3,888 card evaluations and 7,776 seat evaluations). The
candidate passed its 64-sweep minimum and deployed the expected search
mixture, `81/(81+64) = 0.5586`. The unfinished 82nd sweep was discarded.
Reusing owned reduction buffers for atomic staging followed an earlier
23-sweep result that correctly fell back to P368. These observations establish
local feasibility on one position, not a controlled speedup estimate, playing
strength, or readiness on the Batch host with two concurrent matches.
The production admission gate has not yet been demonstrated on its target
hardware; a failure there must stop the study before scored play.

Candidate and control receive the same match-worker CPU allocation. Two
12-thread workers can use disjoint CPU sets on the Linux host when supported.
Thread counts do not prove sustained core use. Reports distinguish completed
sweeps, card evaluations and adaptive updates, as well as accepted searches,
fallbacks, decision latency, CPU time, memory and completed/partial pairs.
Completed pairs containing fallbacks remain part of the study. Pair intervals
use complete pairs only, and time-censored partial samples are descriptive.
Stopping is determined by the sample target or remaining task time, never by
the score or a significance threshold. Completion requires verified worker
shutdown; missing shutdown verification becomes `FAILED_WORKER_STOP`.

## Prepare locally

Preparation is offline and uses only the standard library. It neither submits
paid compute nor pushes code. It refuses to overwrite an existing bundle.
Freeze the implementation and tests before preparing the final bundle.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 -S tools/launch_river_sweep.py \
  --run-name hunl-p368-river-sweep-search-20261217 \
  --output outputs/cloud-hunl-p368-river-sweep-search-20261217
```

The bundle contains `launch.json`, `job.json`, `run.sh` and an allowlisted
source archive. SHA-256 hashes bind the source, job and plan. Source archives
exclude model files, logs, credentials and compiled binaries; native source
is included for compilation on the worker. The archive must include the
candidate policy, coordinated-sweep solver, evaluator, preflight and cloud
worker along with the control solver and native kernel.

The source is frozen P368, outer iteration 17,331, with policy SHA-256
`7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`
and training-manifest SHA-256
`541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
Generation pins for `continuation.json`, `P368.json` and `P368.pkl` are retained.
The worker verifies checksums, final recovery, the P368 marker and corrected
`objective_mass` policy grouping before loading the inference checkpoint.

## Submit the exact prepared bundle

Submission is a separate explicit action for starting paid compute:

```bash
python3 -S tools/launch_river_sweep.py \
  --submit-prepared outputs/cloud-hunl-p368-river-sweep-search-20261217
```

Submission validates the prepared files, rechecks the pinned remote source,
rejects an existing job or occupied output prefix, and stages inputs with
create-only generation conditions. P368, the original parallel experiment,
its 4,000-hand extension, the throughput experiment and the flop experiment
are protected from output overlap. Inputs and analytical results stay in the
private experiment prefix. Batch releases the single task's worker resources
when it stops; no retry, restart, extension or chat monitor is created.

Analytical snapshots use an explicit allowlist. The completion marker is
uploaded after the snapshot. Final publication failure records
`FAILED_PUBLICATION`; it cannot be reported as successful completion.

## Download analytical files only

Use the launch plan's download allowlist, which excludes model inputs, source
archives, Batch logs and progress journals. Some files may be absent after a
setup failure. Do not recursively download the experiment prefix.

```bash
python3 - <<'PY'
import json
from pathlib import Path
import subprocess

run = 'hunl-p368-river-sweep-search-20261217'
plan = json.loads((Path('outputs') / ('cloud-' + run) / 'launch.json').read_text())
target = Path('outputs') / (run + '-results')
target.mkdir(parents=True, exist_ok=True)
available = set(subprocess.run(
    ['gcloud', 'storage', 'ls', plan['uri'] + '/**'],
    check=True, capture_output=True, text=True,
).stdout.splitlines())
for name in plan['download_files']:
    source = plan['uri'] + '/' + name
    if source not in available:
        print('Not present:', name)
        continue
    destination = target / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['gcloud', 'storage', 'cp', source, str(destination)], check=True)
print('Analytical results:', target.resolve())
PY
```
