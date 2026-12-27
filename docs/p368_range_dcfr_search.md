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

## Frozen follow-up experiments

All follow-ups reuse the exact P368 checkpoint and the calibrated opponent model
from `hunl-p368-range-dcfr-search-20261222`. The launcher stages the original
object generations within Cloud Storage. The workers check their sizes and
SHA-256 digests, the original quality checks and the 0.875 calibration weight
before play. The auxiliary model stays frozen. There are no pilot hands.

| Study | New play | Machine | Concurrency | Task cap |
| --- | ---: | --- | --- | ---: |
| `extension` | 2,800 seat-swapped pairs (5,600 hands) | `c4-highcpu-24`, 48 GiB | 2 × 12 vCPUs | 56 hours |
| `slumbot` | 4,000 settled private hands | `n4d-custom-48-32768`, 32 GiB | 4 × 12 vCPUs | 21 hours |
| `slumbot-c4` | 4,000 settled private hands | `c4-highcpu-48`, 96 GiB | 4 × 12 vCPUs | 21 hours |
| `slumbot-n4d-8k` | 8,000 additional settled private hands | `n4d-custom-48-32768`, 32 GiB | 4 × 12 vCPUs | 39 h 15 min |

All run in `praxis-citron-391817`, `us-central1`. Submission verifies that
the results bucket is regional `europe-west1`. Task caps cover setup, scoring
and publication. Use one submission per job. The match against Combined can run independently.
The launcher refuses a private benchmark while another Slumbot
job is active in the project and region.

### Extend the match against Combined

Keep the original deal seed and use IDs 1200 through 3999. The original
journal must contain both seats for each ID from 0 through 1199, and its
score must match the original report. The new `main.jsonl` and `report.json`
cover only the fresh sample. `cumulative_report.json` recomputes the estimate
and 95% Student interval from all completed pair returns across both cohorts.
Use the fresh result to assess replication. The original result informed
the decision to extend, so the pooled result is descriptive. Unfinished
pairs receive no score.

### Transfer to Slumbot

The four anonymous sessions share one paced HTTP client. Each decision
retains the original 60-second search allowance including finalisation,
the P368 fallback and a separate 75-second watchdog. An isolated ambiguous
response retires that session. The discarded hand receives no score. A fresh
deal takes its place so the target counts only settled hands. The report
records every discarded attempt. The runner never resends an uncertain action.
For example, three isolated discards require 4,003 attempts to score 4,000 hands.
Rate limits, certificate errors, explicit API rejections and three consecutive
provider failures without settlement stop the benchmark. The deadline still applies.

The preflight requires actual discounted turn search on each worker and
checks the native backend, full 48-card updates, legal actions and
consistency with the strategy committed for range updates.

The opponent model was trained on Combined. Supported late-street actions
use its calibrated predictions. Unsupported situations retain P368, and
off-menu raises retain the original likelihood interpolation with exact
public chip amounts. Inspect `benchmark/report.json` for settled hands,
winnings and uncertainty. `benchmark/decision_times.jsonl` records search use,
solver work and counts of learned, unsupported and off-menu updates.
There is no access to Slumbot's strategy for a direct range accuracy audit.
Do not pool these hands with the Combined match or earlier Slumbot agents.

### Replicate the Range/DCFR match on C4

The `slumbot-c4` study uses one `c4-highcpu-48` with a Batch request of
90,000 MiB (87.9 GiB), matching the earlier Combined C4 layout. The run
has its own results prefix. It does not modify or depend on the N4D outputs.
The launcher checks the benchmark settings against the archived N4D plan
and verifies the solver, scoring, affinity and preflight source files.
The new sessions use action seeds 36827201–36827204. The search seed
remains 20270104. Play has an 18-hour limit within the 21-hour task cap.

Compare the two Range/DCFR scores separately in bb/100 and inspect the
uncertainty on their difference using independent hands. Check the same
public preflight positions, completed sweeps, decision latencies, memory use,
fallback frequency and discarded attempts. Different deals, dates and
sessions limit how much of any difference can be attributed to hardware.

### Extend the N4D Range/DCFR match to 12,000 hands

The `slumbot-n4d-8k` study plays 8,000 fresh hands on the original N4D layout.
Batch requests 28 GiB of the VM's 32 GiB. Four independent sessions use
action seeds 36827301–36827304 with the original search seed of 20270104.
The 60-second decision allowance, trained model, policy, search parameters,
request pacing and handling of interrupted hands are unchanged.

The original 4,000 hands took about 9.4 hours. At the same rate, allow
approximately 19 hours plus queueing and setup. The task allows up to
three hours for setup, 36 hours for play and 15 minutes for publication.
The worker verifies the original N4D report and settled-hand journal by
size and SHA-256 before requesting any hands.

Use `benchmark/report.json` for the fresh result. After the workers stop,
`benchmark/cumulative_report.json` reports both samples separately and
recomputes bb/100 and a 95% Student interval across the settled N4D hands.
The original sample informed the decision to extend, so the pooled estimate
is descriptive. The C4 replication and all Combined runs remain separate.
Check the actual counts, any discards and the completion status before
interpreting either estimate.

### Prepare and submit

Run only the preparation command for the desired study from the repository
root. Skip it if its bundle already exists.

```bash
python3 -S tools/launch_range_dcfr_search.py --study extension
python3 -S tools/launch_range_dcfr_search.py --study slumbot
python3 -S tools/launch_range_dcfr_search.py --study slumbot-c4
python3 -S tools/launch_range_dcfr_search.py --study slumbot-n4d-8k
```

Submit only the desired prepared job. Each command starts a billable task.

```bash
python3 -S tools/launch_range_dcfr_search.py --submit-prepared outputs/cloud-hunl-p368-range-dcfr-extension-20261226
python3 -S tools/launch_range_dcfr_search.py --submit-prepared outputs/cloud-hunl-p368-range-dcfr-slumbot-20261226
python3 -S tools/launch_range_dcfr_search.py --submit-prepared outputs/cloud-hunl-p368-range-dcfr-slumbot-c4-20261226
python3 -S tools/launch_range_dcfr_search.py --submit-prepared outputs/cloud-hunl-p368-range-dcfr-slumbot-n4d-8k-20261227
```

The `download_files` list in each `launch.json` contains the analytical files.
Keep the `benchmark/` subdirectory when downloading the Slumbot results.
