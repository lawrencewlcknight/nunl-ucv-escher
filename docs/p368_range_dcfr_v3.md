# P368 Range/DCFR v3 against Slumbot

Run from the HUNL repository using a Google Cloud CLI account with access to
`praxis-citron-391817`. The launcher is standard-library only.

```bash
python3 -S tools/launch_range_v3.py --start
```

The launcher submits training and attaches a one-off Google Batch controller.
After both submissions the terminal can close and the laptop can be offline.
The controller checks the training job every three minutes. It submits the
private match only after Batch reports success and the selected checkpoint
passes qualification. A failed job or rejected model stops the workflow.
The controller uses a separately billed `e2-small` while waiting and exits
after submission. It does not reserve a scoring VM during training.

Use `--attach` in the original checkout to add the controller to existing
training without starting training. Repeating this command checks for an
existing match or controller. The controller verifies the training job UID,
plan, source archive and checkpoint metadata. The match uses the same source
archive and checks the model digest. No failed jobs are automatically retried.
Omit the flag for offline preparation or use `--train-only` to skip the handoff.

Read the latest controller status, refreshed every 30 minutes while waiting,
with the following command. Check Batch for the current state of each job.

```bash
gcloud storage cat gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-range-dcfr-v3-20261231-handoff-r2/status.json
gcloud batch jobs list --project praxis-citron-391817 --location us-central1 --filter='name:hunl-p368-range-dcfr-v3'
```

| Batch job | Purpose | Hard task limit |
| --- | --- | --- |
| `hunl-p368-range-dcfr-v3-20261231` | Teacher generation, fitting and qualification | 64 h |
| `hunl-p368-range-dcfr-v3-20261231-handoff-r2` | Wait, verify and submit once | 72 h |
| `hunl-p368-range-dcfr-v3-slumbot-20261231` | 8,000 fresh settled hands | 39 h 15 min including up to 36 h of play |

Training and scoring each use one standard `n4d-custom-48-32768` in `us-central1`, with
four disjoint 12-vCPU worker teams, 32 GiB physical RAM and 28 GiB requested
by Batch. These two stages run sequentially. The launcher verifies regional
`europe-west1` storage under
`gs://praxis-citron-391817-fhp-escher-results/hunl/<job-name>/`.

## Training and qualification

P368, the offline preflop table and General v2 are frozen. No Slumbot hands
or Specialist parameters enter training. Each of Combined, Range/DCFR v1 and
General v2 supplies 4,000 full-search targets. These are isolated queries
from public prefixes with P368 modelling previous own actions. Each accepted
query records the deployed action distribution for every compatible holding
within the normal 60-second allowance. Rejected searches are resampled.

* The initial 10,000 positions include 3,000 P368 large-pot positions (20 bb
  or more), 3,000 river and 2,000 turn opportunities to overbet or shove, and
  2,000 check-raise or re-raise opportunities. These counts describe positions
  before the action, without conditioning on which bet the teacher chooses.
* A preliminary ensemble ranks 4,000 fresh prefixes by disagreement about
  opponent holdings after large bets. The last 2,000 searches come from this
  pool with quotas by teacher. The three fits also use the same 8,000
  inexpensive tight, loose and aggressive policy targets.
* Five bootstrapped networks learn residual action logits over General v2.
  Features include current and previous strength, draws, blockers, bet sizes
  and stack-to-pot ratio. Training samples 256 holdings per position with
  importance weights and adds conditional holding log loss on large bets.
* All 12,000 full training targets must finish. Another 512 searches on
  separate P368-generated deals supply 256 calibration and 256 final-test
  positions. Calibration selects the checkpoint (2,000, 6,000 or 12,000)
  and blending weight with the lowest expected posterior Jensen–Shannon
  divergence after large on-menu bets. The untouched test is evaluated once.
  The match requires positive support and divergence no worse than General v2.
  Passing this check does not establish a playing-strength improvement.

The training report, validation scores and artifact hashes are saved at the
training prefix. The three fitted ensembles are retained in `artifacts/`.
The launcher pins the selected generation. Each scoring worker verifies the
model checksum before play.

## Deployment and analysis

The frozen preflop and flop policies, turn DCFR sweeps and river CFR+ solver
remain unchanged. For a shove or a raise increment of at least 75% of the pot
after calling on either late street, v3 adjusts the observed-action likelihood.
The weight decreases with mean total variation between the five posteriors.
Support below 32 effective holdings or disagreement of 0.12 or higher keeps
the General v2 update. Own earlier actions retain their committed probabilities.

Against a supported shove, compute equity for every holding, accounting for
ties and card removal. Each legal pair of hands leaves 44 river cards on
the turn. Call when equity covers the price of calling divided by the final pot.
This is exact conditional on the inferred opponent range. Unsupported shoves
use the ordinary search path. The 60-second budget includes finalisation and
the outer watchdog remains 75 seconds.

The private benchmark has no pilot, historical pooling or interim score-based
stopping. Four sessions share paced requests. The existing coordinator
discards an ambiguous deal and opens a new session without replaying the
request. Rate limits, certificate failures and repeated provider failures stop
play. Inspect `benchmark/report.json` for completed hands, raw bb/100 and
the 95% interval. Use `benchmark/hand_results.jsonl` and
`benchmark/decision_times.jsonl` for returns, latency, fallbacks and
`range_v3` diagnostics. Identify any incomplete sample before interpretation.
