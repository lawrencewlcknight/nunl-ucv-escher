# P368 controlled river-search diagnostic

This experiment diagnoses search quality in manageable river games using the
frozen P368 blueprint. It separates the effect of range construction, solver
initialization and computation budget before a further full-hand match. It does
not retrain P368 or call Slumbot or GTO Wizard.

The experiment uses 16 fixed river positions, selected with seed `20261206` from
independent P368 self-play hands. It takes the first playable river with meaningful
action choices, excluding hands that already folded or became all-in.
Every policy in a position uses the same restricted action menu: fold, check or
call, half-pot, pot and all-in, subject to legality and removal of duplicate bet
sizes. At most two raises are allowed; subsequent decisions permit fold or call.
All paths end in a fold or showdown. The blueprint is projected onto this same
menu before comparison. The restriction makes the local game measurable; it does
not establish the value of the policy in unrestricted HUNL.

## Controlled comparisons

| Component | Alternatives |
|---|---|
| Private-hand ranges | P368 likelihoods of the observed public prefix, versus a card-only misspecification control |
| Sampled solver initialization | Legacy behavior, versus retaining the blueprint until the first regret update |
| Sampled budgets | 256, 1,024 and 4,096 iterations |
| Sampled solver seeds | 1729, 2718 and 31415, paired across conditions |
| Reference solver | Vectorized full-tree ordinary CFR at 256, 2,048 and 8,192 iterations |
| Position count | 16, shared by all conditions |

The joint distribution over possible private hands enforces public-card and
private-card conflicts exactly. Neither search nor its best-response calculation
can condition a decision on an opponent's unseen cards. The history-conditioned
ranges use P368's public-action likelihoods. The card-only condition deliberately
omits these likelihoods to measure sensitivity to range misspecification. Both
conditions are scored under the exact history-conditioned distribution. Budget
sweeps record cumulative iterations of the same solver run, rather than summing
the three listed budgets as separate restarts.

The full-tree reference uses ordinary CFR, not CFR+. Its budget sweep supplies
a reference and convergence diagnostic,
not an assertion that the highest-budget solution is an exact equilibrium.
Exact best responses and NashConv are calculated only within each restricted
river game. Comparisons against the projected P368 policy report **conditional
big blinds per river position**, not full-game bb/100, Slumbot performance or
exploitability of the complete HUNL strategy. Solver seeds repeat a position;
they are not additional independent poker positions.

For each searched strategy profile, evaluation replaces the blueprint in seat 0
while keeping seat 1 fixed to P368, then replaces it in seat 1 while keeping seat 0
fixed. The two exact gains relative to blueprint self-play are averaged. These
are comparisons against unchanged P368 in each seat, rather than interpreting
search self-play as an improvement. Seed results are averaged within positions
before descriptive, unadjusted 95% Student-t intervals across positions are
formed. The multiple arms and budgets are diagnostic comparisons; incomplete
cells can favor easier positions and do not support a confirmatory claim.

Read changes against the blueprint alongside restricted-game NashConv, timing,
range sensitivity and convergence across budgets. Stronger local play and lower
restricted-game NashConv would support further testing, but improvement remains
an empirical question. A successful Batch task alone is not evidence that search
improves the model.

Interpret the controls as follows:

- A low-error full-tree solution that improves on P368 while sampled search
  loses points to inadequate sampled solving. Iteration counts are different
  units of work for the two solvers; compare elapsed time and coverage too.
- A positive paired `preserve_minus_legacy` difference supports retaining the
  blueprint while an information set has received only average-policy visits.
- A positive `exact_history_minus_card_only` difference shows sensitivity to
  range misspecification. It does not by itself identify the errors made by
  the original full-game search's opponent model.
- Large residual NashConv or incomplete conditions leave the corresponding
  diagnosis unresolved. Strong river results would justify a subsequent
  full-game search test; they do not establish that flop/turn continuation
  values are accurate.

All planned seeds must complete for a position to enter a condition's summary.
Paired contrasts use only positions present in both conditions. Sixteen positions
are a diagnostic sample, without a guaranteed power or significance claim.

## Frozen source and resource limits

P368 comes from
`gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p296-plus72-batch-20261201`.

| Setting | Fixed value |
|---|---|
| Policy / outer iteration | P368 / 17331 |
| Policy SHA-256 | `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98` |
| Continuation manifest SHA-256 | `541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4` |
| Grouping / policy seed | `objective_mass` / `[20261115, 17331]` |
| Worker VM | `c4-standard-8`, 8 vCPU and 32 GiB RAM |
| Batch task resources | 8 vCPU and 28,000 MiB |
| Parallelism | Eight worker processes, one Torch and BLAS thread each |
| Boot disk | 100 GB Hyperdisk Balanced |
| Diagnostic wall-time budget | Six hours, including model loading, position/range preparation and analysis |
| Batch task hard cap | Eight hours, including dependency setup and final publication |
| Automatic task retries | Zero |
| Analytical publication | Every 120 seconds and on orderly completion or failure |

Only the cloud worker downloads `continuation.json`, `P368.json` and `P368.pkl`.
It verifies completed production training, final recovery verification, corrected
policy grouping, identity metadata and both pinned hashes before loading P368.
Preparation does not download weights. Recovery state and replay buffers are
unnecessary.

The Batch clock starts before dependency setup. If setup takes more than the
reserved time, the available diagnostic time is reduced while preserving a
15-minute final-publication allowance. The experiment keeps partial measurements
and identifies incomplete positions and conditions explicitly. Missing or failed
conditions are not silently discarded. Incomplete and failed runs exit without
automatic retries. VM provisioning is additional to the execution budgets.

Batch releases its managed worker resources when the task terminates. The job
runs independently in Google Batch and needs no chat monitoring automation.

## Prepare and submit

Prepare an immutable bundle locally without creating paid resources:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_river_experiment.py \
  --run-name hunl-p368-river-search-20261206 \
  --output outputs/cloud-hunl-p368-river-search-20261206
```

The bundle records the fixed diagnostic design, P368 identity, source archive,
plan and job hashes. It includes the repaired APT bootstrap from runtime revision
2. A fresh local output directory and Cloud Storage prefix are required.

Submit the prepared bundle explicitly:

```bash
python3 tools/launch_river_experiment.py \
  --submit-prepared outputs/cloud-hunl-p368-river-search-20261206
```

`--execute` optionally combines preparation and submission. Submission validates
the pinned design and hashes, reconstructs the bounded job and commands, rechecks
the source manifest, rejects duplicate Batch jobs and reserves the output prefix
using an object-creation precondition. If submission is interrupted, inspect the
named job and reserved prefix before retrying; never overwrite an existing run.

## Download analysis only

The publication and download allowlist contains exactly these seven files:

| File | Purpose |
|---|---|
| `experiment.json` | Fixed design, source and experiment state |
| `positions.json` | Indexed positions, progress and completeness |
| `measurements.jsonl` | Individual completed condition measurements |
| `summary.json` | Structured results and completion status |
| `summary.md` | Human-readable analytical summary |
| `cloud_status.json` | Worker status and execution budget |
| `source_verification.json` | Verified P368 identity and grouping metadata |

Download these explicit files after completion:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
RUN="hunl-p368-river-search-20261206"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hunl/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST"
gcloud storage cp \
  "$PREFIX/experiment.json" \
  "$PREFIX/positions.json" \
  "$PREFIX/measurements.jsonl" \
  "$PREFIX/summary.json" \
  "$PREFIX/summary.md" \
  "$PREFIX/cloud_status.json" \
  "$PREFIX/source_verification.json" \
  "$DEST/"
```

For an unfinished or setup-failed run, some reports may not exist. Check the
available filenames and download only those in the allowlist. Do not recursively
download the run prefix: immutable launch artifacts and diagnostic logs also
reside there. Policy weights, recovery states, model files and logs are excluded
from the analytical snapshot and the command above. Journal snapshots contain
complete JSON lines only. Final publication failure fails the Batch task, and a
hard host loss can prevent the last upload; read report timestamps together with
the Batch state.
