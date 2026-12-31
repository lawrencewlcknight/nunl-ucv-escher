# P368 Range/DCFR v3 against Slumbot

Run from the HUNL repository using a Google Cloud CLI account with access to
`praxis-citron-391817`. The launcher is standard-library only.

```bash
python3 -S tools/launch_range_v3.py --start
```

The launcher submits training, checks its state every three minutes and submits
the private match after qualification. Leave the terminal running until it
prints the match submission. If disconnected, repeat the command in the same
checkout with the same outputs directories. It checks job identity and the
archived plan before reattaching. It never retries failed jobs automatically.

Omit the flag for offline preparation. Use `--train-only` to submit training
and exit, then `--start` to handle the remaining steps. Both stages use the
same archive of committed source. Keep the local launch directories.

| Batch job | Purpose | Hard task limit |
| --- | --- | --- |
| `hunl-p368-range-dcfr-v3-20261231` | Teacher generation, fitting and qualification | 64 h |
| `hunl-p368-range-dcfr-v3-slumbot-20261231` | 8,000 fresh settled hands | 39 h 15 min including up to 36 h of play |

Each stage uses one standard `n4d-custom-48-32768` in `us-central1`, with
four disjoint 12-vCPU worker teams, 32 GiB physical RAM and 28 GiB requested
by Batch. Only one stage runs at a time. The launcher verifies regional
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
