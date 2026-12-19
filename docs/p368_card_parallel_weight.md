# P368 card-parallel turn-weight diagnostic

Run: `hunl-p368-card-parallel-weight-20261219`.

This is a fresh, internal head-to-head comparison of the two turn-search
deployment rules. It isolates a change made for the card-parallel Slumbot run
without changing its search engine. It does not train P368 or contact Slumbot.

## Agents

| Setting | Candidate: `sweep_dependent` | Control: `fixed` |
| --- | --- | --- |
| Turn search weight | `N / (N + 64)` | `0.875` |
| River search weight | `1.0` | `1.0` |
| Preflop and flop | Frozen P368 | Frozen P368 |
| Search engine | Existing card-parallel throughput solver with full river sweeps | Identical |
| Decision allowance | 60 seconds including preprocessing and finalization | Identical |
| Turn admission minimum | 64 complete sweeps and the existing coverage checks | Identical |
| Iteration ceiling | 1,048,576 | Identical |

`N` counts complete two-seat CFR rounds across all 48 public river candidates;
48 card evaluations are one round, not 48 rounds. An accepted turn strategy is
mixed with P368 over its full action menu, including actions omitted from the
search tree. Rejected or interrupted search falls back to P368 and records zero
deployed search weight. Past-action likelihoods retain the actual committed
mixture for all hypothetical holdings.

The rules agree at 448 sweeps. Below that point the fixed rule gives search more
weight; above it the sweep-dependent rule gives search more weight. River
weight remains 100% in both arms to isolate this turn comparison. The native
engine, ranges, action tree, averaging delay, randomization machinery and
deadline correction are unchanged. A 75-second independent watchdog treats a
stuck decision as a failure, rather than extending its search allowance.

## Sample, hardware and stopping

- One Google Batch `c4-standard-48` in `praxis-citron-391817`, `us-central1`.
- Three simultaneous paired matches, each with 16 vCPUs and four parallel card
  contexts. CPU allocations are disjoint and preserve hardware thread siblings;
  both agents within a match use the same allocation.
- Twelve hours of scored play after engineering qualification and all match
  workers are ready. Every completed pair belongs to the main study; no pilot,
  hand-count target, score-based stopping or automatic extension.
- Fresh seed `20261230`. Each independently dealt pair plays the same deck
  twice with seats swapped. Leg execution order alternates. Action randomness
  is paired by seat and separate from deal generation and search randomness.
- At the deadline, in-flight pairs stop. Completed single legs from incomplete
  pairs are retained diagnostically but excluded from the score.
- Sixteen-hour task cap: up to three hours for bootstrap, provenance checks,
  qualification and worker initialization; twelve hours for play; one hour for
  shutdown, summarization and publication. Initialization receives at most
  30 minutes and must fit in the remaining setup allowance. Queue time is extra.
- No automatic job retry. Workers must be confirmed stopped; Batch releases its
  worker VM when the job exits.

Duplicate pairs, rather than individual hands, are the independent observations
for the bb/100 estimate and its descriptive 95% Student interval. Positive scores
favor sweep-dependent weighting. This time-bounded study has a random sample
size and may censor long hands, so it is not a fixed-sample confirmatory test.
It tests weighting against the other agent, not whether either version beats
Slumbot; historical scores are not pooled. After different actions the agents
can reach different positions and ranges: identical deals do not imply
identical subsequent decisions.

## Engineering qualification and analysis

Before scoring, the job verifies pinned P368 provenance and checks:

1. Existing card-parallel numerical and cancellation checks.
2. Identical ranges, tree inputs and unweighted learned strategies at identical
   work counts, including all-hand policy mixtures and omitted blueprint bets.
3. Early-street and river parity, native action validity, and agreement between
   played probabilities and immutable range-update commitments.
4. The production three-by-sixteen layout, completed sweep accounting,
   bounded decisions, safe fallback and worker shutdown.

Qualification uses fixed positions, not excluded pilot hands. There is no
throughput superiority gate and no layout selection using poker winnings.
Production qualification requires the cloud allocation and frozen checkpoint;
the local test suite does not replace it.

Reports include paired winnings, complete and incomplete samples, actual turn
weights and sweep distributions, turns below/at/above the 448-sweep crossover,
fallback counts, rounds per second, CPU seconds per wall second, peak memory,
and mean/median/minimum/maximum decision times by street and agent. A
counterfactual weighting summary evaluates `N/(N+64)` at observed work only;
it is not an estimate of counterfactual winnings.

## Prepare and submit

Preparation is offline and does not load Torch or OpenSpiel. It creates an
immutable source archive, Batch specification and launch record:

```sh
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_card_parallel_weight.py \
  --output outputs/cloud-hunl-p368-card-parallel-weight-20261219
```

Submit that exact prepared bundle when ready:

```sh
python3 tools/launch_card_parallel_weight.py \
  --submit-prepared outputs/cloud-hunl-p368-card-parallel-weight-20261219
```

Submission revalidates the immutable bundle, source object versions, existing
Batch jobs and output prefix. A prepared directory is not overwritten. Existing
experiments and P368 remain untouched.

## Download analytical results only

The launcher records an explicit file allowlist. This downloads the reports and
paired observations without models, source archives, runtime logs or progress
journals:

```sh
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 - <<'PY'
import json
from pathlib import Path
import subprocess

plan = json.loads(Path('outputs/cloud-hunl-p368-card-parallel-weight-20261219/launch.json').read_text())
destination = Path('outputs/hunl-p368-card-parallel-weight-20261219-results')
destination.mkdir(parents=True, exist_ok=True)
for name in plan['download_files']:
    subprocess.run(['gcloud', 'storage', 'cp', plan['uri'] + '/' + name,
                    str(destination / name)], check=True)
PY
```

If qualification or setup fails, later-stage files will be absent. Inspect the
available `cloud_status.json`, `report.json` and preflight evidence first; a
missing report is not evidence of a completed comparison.
