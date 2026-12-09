# P368 learned portfolio search experiment

This experiment tests whether adding learned bilateral depth-limited search on
preflop and flop improves P368 when both competitors use the same persistent
turn/river solver. P368 remains frozen. The experiment first learns continuation
policies and approximate boundary payoffs offline, validates those artifacts on
independent data, and plays the head-to-head comparison only if the quality gate
passes. It does not play Slumbot, resume P368 training or create a chat monitor.

## What changes between the competitors

| Component | Candidate: portfolio | Control: persistent |
|---|---|---|
| Frozen blueprint | P368, iteration 17,331 | Same P368 |
| Preflop and flop | Full-range local search with learned continuation choices for both players; maturity fallback to blueprint | Blueprint |
| Turn and river | Existing persistent solver | Identical persistent solver |
| Decision allowance | 30 seconds | 30 seconds |
| Independent safety guard | 45 seconds; stop and retain partial evidence if exceeded | Same |

The evaluator checks that all inherited persistent-solver configuration fields
except random seed match. Evaluation uses public `DecisionView` inputs, exact
native bet sizes and only the acting player's private cards. Neither arm receives
the actual opponent cards or undealt board. Independent streams separate deals,
action sampling and search randomness. The continuation payoff model can learn
from both hypothetical holdings in offline rollouts; that does not reveal the
live opponent's holding to the policy.

The offline portfolio contains up to nine continuations per seat, including the
unchanged P368 policy and learned responses to the evolving opposing portfolio.
Both players choose continuations at depth boundaries. Public chance is handled
after the early betting round. A learned low-rank model estimates the resulting
terminal payoff. Full-range, blocker-aware calculations improve update coverage;
they do not make an approximate value model exact.

Independent response and payoff validation is a mandatory gate. A failed gate
produces analytical reports and **no evaluation games**. The manifest pins the
blueprint checksum, the accepted validation outcome and every learned artifact
checksum. The parent process and every evaluation worker reload and verify these
artifacts. Validation must cover every ordered continuation pair on both early
streets with the configured number of independent cells; missing, unexpected or
undersampled strata fail the gate. This is a research implementation inspired by depth-limited solving,
not a reproduction of Modicum's full implementation or a guarantee of stronger
play or lower full-game exploitability.

## Learning and solving procedure

The construction follows the self-generative idea in
[Depth-Limited Solving for Imperfect-Information Games, §§4 and 6.2](https://papers.neurips.cc/paper_files/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf).
That paper generated ten opponent continuations preflop and used biased policies
on the flop. Section 4 also discusses adding player-one continuations to balance
overly conservative responses. Here both seats learn policies for both early
streets; this is an adaptation, not the published Modicum configuration.

Eight generation rounds produce nine policies per seat, including index-zero
P368. Each generation fits boundary utilities for the current library, solves
public early-street games, then trains both new responses against those frozen
solutions and their continuation mixtures. The second response does not train
against the first newly added response. Responses use independent residual
policy networks on the existing private-information-safe P368 features, with
on-policy return learning, a clipped policy-gradient objective, entropy/KL
regularization and persistent Adam state. Every earlier policy remains frozen.

Each response receives 8,192 training hands and 1,024 independent paired checks
against P368 under its teacher. Sixty-four training flop roots and 32 separate
validation roots include systematic coverage of the preflop abstraction's
non-all-in betting histories; validation flop boards are excluded from fitting.
The library gate requires every response to differ from earlier policies by at
least 0.01 mean total variation, every paired 95% lower bound to exceed -1 bb/hand,
and at least half of the response point estimates to be positive. These are
library usefulness checks, not confirmatory claims of better full-game play.

Boundary utilities use two 128-wide neural layers and rank-32 factors indexed
by private hand and continuation choice. Exact card indicators, public history
and vectorized poker features retain hand distinctions and help generalization.
For each boundary the solver integrates both private-hand ranges and both hidden
choices, subtracting card conflicts exactly. It never reveals one player's
choice to the other, chooses a single personality for an entire hand, or replaces
the game with one public position score. All-in utilities are choice-independent.

Payoff fitting collects 16,384 cells per generation and 65,536 final cells, with
four rollouts per cell and a bounded 262,144-row replay. Final validation covers
every ordered continuation pair on both streets: 16 cells per pair/street with
64 independent rollouts each (165,888 rollout hands for the full 9×9 library).
It reports sampling noise separately, checks noise-adjusted RMSE by pair/street
against 1 bb, and checks aggregate/street absolute bias confidence bounds against
0.5 bb. These thresholds are empirical engineering gates. Insufficiently precise
or inaccurate estimates can stop this experiment before head-to-head play.

Live early search traverses the complete current betting round with the seven
blueprint sizes and a two-raise abstraction, including exact observed actions.
Alternating CFR+ updates every compatible holding and boundary-choice table;
independent root subtrees use up to four threads within one decision. Warm-start
regrets are scaled by counterfactual opponent reach. A decision needs at least
64 complete sweeps and a restricted learned-game best-response certificate no
worse than the blueprint. It then blends the result with P368 (maximum search
weight 0.75, prior 64 sweeps). Previous own action probabilities are frozen for
later range updates, including fallback. Observed bet histories outside the
validated library support fall back to P368.

The rollout targets are the fixed portfolio policies. They do not roll out the
expensive persistent solver that will later re-solve in actual play. This model
mismatch, finite factor rank, limited training coverage and restricted betting
tree remain empirical risks; the held-out gates and direct match measure them
but do not prove a full-game safety result. The 48-hour learning budget is a cap,
not a promise that the library will finish or pass validation within that time.

## Fixed cloud and statistical design

| Setting | Value |
|---|---|
| Suggested run name | `hunl-p368-portfolio-search-20261210` |
| Machine | `c4-standard-16`, 56,000 MiB requested memory, 150 GB boot disk |
| Provisioning / retries | Standard, non-Spot; zero automatic retries |
| Evaluation compute | Four processes, four Torch/native/BLAS threads each |
| Offline learning and validation cap | 48 hours |
| Head-to-head cap | 24 hours |
| Whole Batch task cap | 76 hours, including setup and publication |
| Final publication reserve | 900 seconds inside the task cap |
| Excluded pilot | 16 independent groups / 32 hands |
| Confirmation | Frozen after pilot: minimum 500, maximum 10,000 groups |
| Independent observation | Mean return from two seat-swapped hands sharing one deal |
| Main endpoint | Candidate winnings in bb/100 against the control |
| Confidence / planning | Two-sided 95% interval; planned 80% power at 2 bb/100 |
| Evaluation seed | `20261210`; disjoint pilot and confirmation streams |

Pilot variance and throughput determine the frozen confirmation target; pilot
scores do not determine whether to continue. Pilot observations are excluded
from the reported confirmation score. If the pilot observes no applied early
search, the plan uses the fixed minimum when feasible and marks power estimates
unreliable. If early search never applies in the final sample, the report is
`SEARCH_NEVER_APPLIED`, not a successful comparison of the new algorithm.

Only complete two-hand groups enter the confidence interval. Incomplete groups,
worker errors and wall-time truncation are retained separately. A time-limited
sample may select shorter hands, so its interval is descriptive rather than
confirmatory. Estimated power is not guaranteed, especially with a small pilot.
Completed groups are written incrementally to the analytical phase files and
published periodically; interruption reports retain those groups, exclude pilot
groups from the main score, and keep partial groups outside the estimate.
A positive point estimate alone does not establish an improvement; examine the
interval, sample completion, early-search usage and validation evidence together.

The 30-second allowance is cooperative, with an independent 45-second Unix timer
and coordinator watchdog for delayed native calls. Both arms report decision
count, mean, median, minimum, maximum, 95th percentile and counts exceeding 30
and 45 seconds, including summaries by street. Search diagnostics report maturity,
coverage, fallbacks and stop reasons. Individual decision durations remain in
per-group analytical records. These limits are not a hard real-time guarantee;
a safety-guard failure stops the comparison and preserves available partial data.

## Source and retention

P368 comes from
`gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p296-plus72-batch-20261201`.
The expected policy SHA-256 is
`7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`;
the completed continuation manifest SHA-256 is
`541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
The original checkpoint, corrected policy grouping and provenance are verified
before any offline training starts. Source preparation excludes weights, outputs,
logs, compiled shared libraries and credentials; native C++ source is included.

Small analytical reports are synchronized every two minutes and at shutdown.
The status snapshot is captured first and uploaded last, after its report snapshot.
Only complete JSONL records are published. Learned models are uploaded separately
under `learned/`, with their manifest uploaded last, after all listed checksums
have been verified. Model artifacts are excluded from routine analysis downloads.
Cloud storage failures are bounded and surfaced; a missing completion marker is
not evidence that the experiment completed. Batch releases its worker resources
when the task stops. No automatic restart or chat automation is configured.

## Prepare and submit

Preparation is offline and does not submit paid work:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_portfolio_search.py \
  --run-name hunl-p368-portfolio-search-20261210 \
  --output outputs/cloud-hunl-p368-portfolio-search-20261210
```

Inspect `launch.json`, `job.json` and `run.sh` in the prepared directory. The plan
pins training and search configurations, budgets, provenance, analysis allowlist
and hashes. Preparation requires a new local directory. The separate submission
command validates the bundle, source manifest, job name and empty output prefix:

```bash
python3 tools/launch_portfolio_search.py \
  --submit-prepared outputs/cloud-hunl-p368-portfolio-search-20261210
```

Do not submit a second job for an existing run after an ambiguous CLI interruption;
inspect the existing Batch job and cloud launch record first.

## Download analysis only

This allowlist downloads only small report and analysis files. It intentionally
excludes model files, source bundles and logs. Files for a phase that did not run
will be absent; copy failures for those paths should be interpreted alongside
`cloud_status.json` and `report.json`.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
RUN="hunl-p368-portfolio-search-20261210"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hunl/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/training" "$DEST/evaluation"
gcloud storage cp \
  "$PREFIX/cloud_status.json" "$PREFIX/report.json" \
  "$PREFIX/source_verification.json" "$PREFIX/backend_verification.json" \
  "$PREFIX/learned_manifest.json" "$DEST/" --project=clever-overview-399515
gcloud storage cp \
  "$PREFIX/training/training_design.json" "$PREFIX/training/training_report.json" \
  "$PREFIX/training/generation_report.jsonl" "$PREFIX/training/payoff_validation.json" \
  "$PREFIX/training/response_validation.json" "$DEST/training/" \
  --project=clever-overview-399515
gcloud storage cp \
  "$PREFIX/evaluation/design.json" "$PREFIX/evaluation/plan.json" \
  "$PREFIX/evaluation/pilot.json" "$PREFIX/evaluation/pilot.jsonl" \
  "$PREFIX/evaluation/confirmatory.json" "$PREFIX/evaluation/confirmatory.jsonl" \
  "$PREFIX/evaluation/report.json" "$DEST/evaluation/" \
  --project=clever-overview-399515
```

The latest progress snapshot is optional diagnostic analysis and can be copied
separately from `evaluation/progress.json`. The verbose per-decision progress log
is excluded; completed groups already retain individual decision timings.
Avoid recursively copying the entire cloud prefix.
