# P200–P368 frozen-policy round robin

This experiment compares the original HUNL average policies at P200, P224,
P248, P272, P296, P320, P344 and P368. It measures whether an earlier policy is
a better base-policy opponent than P368, rather than inferring a ranking from
adjacent training comparisons. There is no training, forward search, external
API play, or pilot. Historical samples are not pooled into this study.

## Fixed design

| Setting | Value |
|---|---|
| Run | `hunl-p200-p368-round-robin-20261219` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Compute | One STANDARD `c4-standard-16`; 100 GB boot disk |
| Evaluation processes | 16; one Torch/inter-op/BLAS thread each |
| Matchups | All 28 distinct pairs of the eight policies |
| Shared deals | 1,000,000 independent deal groups |
| Per matchup | 1,000,000 duplicate pairs / 2,000,000 hands |
| Total target | 56,000,000 hands |
| Main seed | `2026123101` |
| Setup | Up to 1 hour, including bootstrap, source verification and worker initialization |
| Worker initialization | At most 30 minutes and the remaining setup budget |
| Scoring cap | 14 hours, starting only once all workers are ready |
| Finalization reserve | 1 hour for shutdown, reports and publication |
| Total task cap | 16 hours; no automatic retries or extensions |

Planning estimate: approximately **12–14 hours overall**, excluding queue and
provisioning time. Earlier base-policy evaluations imply roughly 10–12 hours
of play at their measured aggregate throughput. A doubling of worker count
does not imply a doubling of speed; simultaneous multithreading and eight
resident policies can affect throughput. The fixed 14-hour scoring cap may
therefore produce an incomplete sample.

All matchups reuse a group's ordered nine cards. For each matchup the policy
seats are swapped while cards remain assigned to their original seats. Action
randomness uses separate streams indexed by seed, group, matchup, leg and
policy identity, so scheduling and betting paths cannot change the deal.
Matchup and leg execution order rotate deterministically between groups.
Each policy sees only its acting-player decision view.

Only groups that finish **all 56 hands** contribute to the primary analysis.
Any terminal hands from a partially completed group remain in the audit
journal, with a separate unscored count. Unreturned batches after forced
shutdown are identified explicitly. Every direct comparison consequently has
the same scored sample size. No interim score changes the target or allocation.
An interrupted or time-limited study is labelled descriptive rather than
reported as the complete pre-specified experiment.

## Checkpoint provenance

`hunl_escher/data/checkpoint_round_robin_sources.json` pins each policy export,
its publication marker, and its completed training manifest by GCS generation,
byte count and SHA256. Sources are:

| Policy | Original run | Iteration |
|---|---|---:|
| P200 | `hunl-p176-plus24-batch-20261126` | 9,844 |
| P224 | `hunl-p200-plus24-batch-20261127` | 10,913 |
| P248 | `hunl-p224-plus72-batch-20261128` | 11,968 |
| P272 | `hunl-p224-plus72-batch-20261128` | 13,017 |
| P296 | `hunl-p224-plus72-batch-20261128` | 14,065 |
| P320 | `hunl-p296-plus72-batch-20261201` | 15,163 |
| P344 | `hunl-p296-plus72-batch-20261201` | 16,258 |
| P368 | `hunl-p296-plus72-batch-20261201` | 17,331 |

These are the same training trajectory and architecture: three 256-wide trunk
layers, 128-wide input branches, the v5 HUNL encoder and seven-action menu.
Production metadata attests to the corrected `objective_mass` policy grouping.
All 24 staged files pass checksums and metadata checks before any policy is
deserialized. Runtime validation also checks exact iteration, active training
time, game, encoder and architecture. All sources are verified again after
play. No full recovery states, replay buffers or optimizers are needed.

## Analysis

The observation for a direct matchup is the mean profit in big blinds over
its two seat-swapped hands. Reports express mean profit as **bb/100 hands**;
positive values favour the first, earlier checkpoint named in the matchup.

- All 28 direct comparisons have ordinary 95% intervals and Bonferroni-adjusted
  intervals with a 95% family target (99.82143% individual coverage).
- The win-rate matrix is antisymmetric. Seven direct comparisons explicitly
  show each earlier policy against P368.
- The league score gives equal weight to the seven opponents. Its standard
  error retains the full 28-dimensional covariance of each shared deal group.
- Ordinary league intervals are descriptive. Conservative simultaneous rank
  bounds propagate the already-adjusted direct intervals, without introducing
  an unbudgeted second hypothesis family. Observed leader and unresolved
  competitors are distinguished.

Student-t intervals are approximate for non-normal poker payoffs; zero observed
variance is not treated as proof of zero uncertainty. At historical pair
variances, a million pairs suggests ordinary half-widths around 3.0–3.4 bb/100
and simultaneous half-widths around 4.8–5.4 bb/100. Close policies may remain
unresolved. Matchup cycles are possible: the best league score need not win
every direct comparison, beat Slumbot, or provide the strongest search blueprint.

## Prepare and submit

Preparation uses only Python's standard library and makes no cloud changes.
It freezes the source archive, job specification, sample design and input pins.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 -S tools/launch_checkpoint_round_robin.py \
  --run-name hunl-p200-p368-round-robin-20261219 \
  --output outputs/cloud-hunl-p200-p368-round-robin-20261219
```

Submit the prepared bundle explicitly:

```bash
python3 -S tools/launch_checkpoint_round_robin.py \
  --submit-prepared outputs/cloud-hunl-p200-p368-round-robin-20261219
```

Submission rejects an existing Batch job or nonempty destination, checks the
prepared archive and specification, validates original generation-pinned source
bytes, and uses create-only Storage writes. The Batch service account needs the
usual access to the Praxis output bucket. Source staging is done by the
submitting identity, so the worker reads only its own staged inputs. Originals
and earlier result prefixes are untouched.

After completion, download only the small analytical files:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S - <<'PY'
from pathlib import Path
import subprocess
from hunl_escher.checkpoint_round_robin_cloud import DOWNLOAD_FILES

run = 'hunl-p200-p368-round-robin-20261219'
source = f'gs://praxis-citron-391817-fhp-escher-results/hunl/{run}'
destination = Path('outputs') / f'{run}-results'
destination.mkdir(parents=True, exist_ok=True)
for name in DOWNLOAD_FILES:
    subprocess.run(['gcloud', 'storage', 'cp', f'{source}/{name}',
                    str(destination / name)], check=True)
print(destination.resolve())
PY
```

The allowlist includes provenance, plan, final report, comparison narrative,
win-rate matrix, league table, cloud status and completion receipt. It excludes
model files, logs, archives and the potentially large raw `paired_scores.jsonl`.
The raw journal is retained privately in Storage for audit or reanalysis. The
completion receipt is published only after the final journal and reports.

## Verification

Focused tests cover source tampering, frozen launch parameters, duplicate launch
protection, statistical signs and covariance, shared-card and RNG invariants,
incomplete-group exclusion, worker errors, deadline shutdown, and a real
spawned-policy smoke. The smoke uses a disjoint seed and is never strength
evidence or part of the production sample.

```bash
python -m pytest -p no:capture \
  tests/test_checkpoint_round_robin.py \
  tests/test_checkpoint_round_robin_sources.py \
  tests/test_checkpoint_round_robin_stats.py \
  tests/test_checkpoint_round_robin_cloud.py \
  tests/test_checkpoint_round_robin_launch.py
```
