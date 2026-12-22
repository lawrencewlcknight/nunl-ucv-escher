# P368 search-informed opponent ranges and discounted turn solving

This single private Google Batch experiment compares the new agent with
`CombinedSearchPolicy` on up to 1,200 independent duplicate pairs (2,400 hands).
Both agents use the same checksum-verified P368 policy, the existing restricted
two-raise tree, the compiled throughput backend and all 48 public river cards
per turn update. P368 remains frozen on every street. Neither agent contacts
Slumbot or GTO Wizard.

## Compute and stopping rules

| Setting | Value |
|---|---|
| Project and Batch location | `praxis-citron-391817`, `us-central1` |
| Regional results bucket | `gs://praxis-citron-391817-fhp-escher-results`, `europe-west1` |
| VM | One on-demand `c4-highcpu-24`, 48 GiB physical, 44,000 MiB Batch request |
| Concurrency | Two processes with disjoint sets of 12 logical CPUs, one decision at a time in each |
| Decision limit | 60 seconds inclusive of construction and finalisation, 75-second fault watchdog |
| Task limit | 40 hours including bootstrap, validation, training, play and reporting |
| Publication reserve | Last 15 minutes of the task |
| Automatic retries, pilot hands and automatic extensions | None |

The task stops early if either quality check fails. The target sample can
also be incomplete if the time budget expires. The task clock starts before
dependency installation. Queueing, VM provisioning and release are separate
from the runtime limit. The limit controls task duration and does not set a
dollar cap on cloud billing.

## Stages

1. **Turn solver audit.** Run the two solvers on 32 independent P368 turn
   positions using identical ranges, alternating which solver goes first.
   Compare the restricted-game NashConv of their average strategies. Each
   best response integrates compatible private hands and uses 44 legal rivers
   per joint holding. The turn action cannot depend on the future river.
   Measure the cost of the audit separately from each 60-second solve.
   Record sweeps and the change in root policy since sweep 32. Stop before
   generating data if any position lacks a valid matched solve of at least
   64 sweeps or if mean candidate NashConv exceeds 110% of the control.
2. **Opponent model.** Generate 1,536 turn and 512 river positions from
   independent P368 self-play deals. Select the street and betting depth in
   advance. One quarter of the positions explicitly require a pot of at least
   20 bb. For each public position, save the Combined teacher's deployed
   distribution for every board-compatible holding, including its P368
   mixture and any fallback. Fit an auxiliary residual network to legal
   action probabilities using range-weighted cross entropy. Features include
   public history, stacks, board, P368 probabilities, both ranges, hand
   strength, blockers and draws. The actual dealt holding is reserved for
   scoring. Separate whole positions within each street and pot-size stratum
   into approximately 80% training, 10% calibration and 10% final validation.
   Freeze the blend selected by calibration Jensen–Shannon divergence.
3. **Validation.** On untouched positions integrate over the teacher's action
   distribution, including folds, and compare the resulting private-hand
   posteriors. Require a 10% reduction in mean Jensen–Shannon divergence,
   positive mean log-probability gain for the dealt holdings and in expectation,
   and at most 5% relative deterioration in mean divergence in large pots.
   Retain the model and training data even if this check stops the study.
4. **Paired play.** Use fresh fixed deal IDs 0–1199, swap the candidate's seat,
   and couple the actions using random streams indexed by seat. Include
   every completed pair, including ties, hands ending before the turn and
   fallback decisions. Report the mean of the two candidate returns per
   pair in bb, multiplied by 100, and a descriptive 95% Student interval
   across pairs. Only after both legs finish does the evaluator compare
   estimated ranges with the control's committed probabilities for the
   observed action across all possible hands. The range audit includes
   non-showdown hands where an update was needed.

## Candidate policy

The opponent likelihood model sees only public information available immediately
before the bet and each hypothetical private holding. It blends its predictions
with P368 on turn and river. It retains P368 for preflop, flop and unsupported
late-street situations. Earlier own actions use immutable committed rows.
The opponent model never receives a live opponent's cards or policy.

The turn kernel implements simultaneous Discounted CFR with exponents
(1.5, 0, 2). Before adding sweep t's regret increments, multiply previous
positive regrets by (t−1)^1.5 / (1 + (t−1)^1.5) and negative regrets by 0.5.
Average with squared weights after the shared 16-sweep delay. Only a
complete two-seat, 48-card sweep publishes an update. Retain N/(N+64)
deployment weighting, the 64-sweep minimum and the standalone river
CFR+ solver with its existing admission check. The control uses linear
turn updates and its existing P368 opponent model.

The result measures the two changes together against Combined. A win does
not establish transfer to other opponents or full-game equilibrium quality.

## Prepare and run

Run from the HUNL repository. Preparation is local and creates a new directory.
Use a fresh run name for any independent run.

```bash
RUN=hunl-p368-range-dcfr-search-20261222
python3 tools/launch_range_dcfr_search.py --run-name "$RUN"
```

The separate submission command verifies the prepared bundle, destination
bucket location, P368 manifest, job name and unused output prefix, then stages
pinned inputs and submits one billable job.

```bash
python3 tools/launch_range_dcfr_search.py --submit-prepared "outputs/cloud-$RUN"
```

Inspect `cloud_status.json` and `report.json` for completion. A successful
Batch exit can include a deliberate quality stop. The final states are
`STOPPED_SOLVER_GATE`, `STOPPED_RANGE_GATE`, `INCOMPLETE_TIMEOUT`,
`INCOMPLETE`, `FAILED` or `COMPLETE`. Check the completed pair count and
worker shutdown flag. Partial pairs never enter the score.

The private `artifacts/` prefix holds 32-position ZIP shards and the calibrated
numeric model. `artifacts.json` records their SHA-256 hashes. Preserve these,
the source archive, launch plan and pair IDs to support a later, separately
authorised extension. The launcher never starts that extension automatically.

### Download the analysis only

```bash
python3 - "$RUN" <<'PY'
from pathlib import Path
import subprocess, sys
from hunl_escher.range_dcfr_cloud import ANALYTICS

run = sys.argv[1]
src = "gs://praxis-citron-391817-fhp-escher-results/hunl/" + run
out = Path("outputs") / (run + "-results")
out.mkdir(parents=True, exist_ok=True)
available = set(subprocess.check_output(
    ["gcloud", "storage", "ls", src + "/"], text=True).splitlines())
files = [src + "/" + name for name in ANALYTICS if src + "/" + name in available]
if not files:
    raise SystemExit("No analytical files published")
subprocess.run(["gcloud", "storage", "cp", *files, str(out)], check=True)
PY
```
