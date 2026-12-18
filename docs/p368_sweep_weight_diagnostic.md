# P368: separate river-sweep count from deployment weight

This diagnostic separates two changes that occurred together in the combined
search experiment: more completed sweeps and greater reliance on the searched
strategy. The production search agent is unchanged. This is a controlled analysis
of individual turn decisions, not another full-game head-to-head match.

## Fixed design

| Setting | Value |
| --- | --- |
| Blueprint | Frozen, checksum-verified P368 |
| Solver | Existing combined compiled throughput-optimised full-river-sweep solver |
| Independent positions | 48 P368 self-play turn positions, 24 for each acting seat |
| Completed full-sweep budgets | 64, 128, 512 |
| Search deployment weights | 0, 1/2, 2/3, 7/8, 1 |
| Held-out joint deals per position | 4,096, shared by every budget and mixture |
| Continuation | Full-menu P368 play after the root action, for both players |
| Hardware | One `c4-standard-24`, two position workers with twelve native threads each |
| Project and region | `praxis-citron-391817`, `us-central1` |
| Diagnostic wall cap | Twelve hours |
| Per-position cap | 900 seconds |
| Batch task hard limit | Sixteen hours including setup and publication |

Each independent deal stream supplies the first eligible turn decision for its
preassigned acting seat; seats alternate by position ID. Eligibility requires at
least two legal actions and a positive acting stack. A response to an opponent's
all-in is eligible. Positions are chosen without inspecting search results or
poker winnings. Failed or expensive solves are recorded and never replaced with
easier positions. The resulting equally weighted, seat-balanced collection is a
sample of selected P368-reachable turn decisions, not the natural frequency of
all turn decisions in full games.

Both private-hand ranges are reconstructed from the exact frozen P368 action
likelihoods along the public history, with private-card conflicts respected.
The diagnostic uses no positive likelihood floor: an action with probability zero
under P368 does not acquire artificial support. This differs from the production
range floor of `1e-6`; the experiment deliberately isolates solving and deployment
weight under a known P368 action model. It does not test robustness to Slumbot's
strategy or opponent-model misspecification.

For each position, one solver is advanced cumulatively to exactly 64, 128 and 512
completed sweeps, saving its root strategy at each checkpoint. One sweep holds a
strategy fixed while evaluating all 48 public river candidates, applies the
existing blocker and chance corrections, then commits a complete learning update.
The solver's betting tree, averaging delay and other learning settings are held
constant. No partial update enters a saved strategy. These are exact-work
diagnostics: the former 60-second production allowance does not determine the
number of sweeps. Solve time is reported separately, and the 900-second cap can
leave a position incomplete.

The learned policy is blended separately with P368 using each fixed mixture.
There is no iteration-dependent deployment formula, admission substitution, or
fallback silently counted as a requested sweep/mixture cell. A failed solve is
marked incomplete. Weight zero is the same unchanged P368 reference at every
sweep budget.

## Held-out action values

Every legal root action in P368's full action menu is forced in turn for each of
the 4,096 held-out joint deals. Subsequent play uses frozen P368 for both players.
All arms reuse the same blocker-consistent private holdings, future public cards,
and continuation random numbers. No arm samples a different root action and
mistakes action-sampling noise for a policy difference. Root values are averaged
under each holding-specific mixed strategy; actions omitted from the restricted
search tree remain represented in the P368 component of the mixture.

Evaluation holdings and cards are not revealed to the search policy. Search is
computed once from the public position and full ranges, before evaluation.
The held-out random stream is separate from position generation and solver
randomness. Analytical outputs include the position identity, policy and range
hashes, exact completed sweep budgets, conditional policy-value summaries,
Monte Carlo uncertainty, and root-policy changes.

This answers whether extra solving improves the **root action** against the
specified continuation, at unchanged ranges and deployment weight. It does not
change future ranges in one arm, allow repeated searches, or compare strategies
under different follow-up policies.

## Primary comparisons and interpretation

The two prespecified primary comparisons are:

1. **512 minus 128 sweeps at weight 2/3:** more solving while deployment weight is
   unchanged.
2. **Weight 7/8 minus 2/3 at 512 sweeps:** more reliance on exactly the same searched
   strategy.

The 64-sweep level and other weights characterize the response curves. They are
descriptive comparisons, not additional primary tests. The difference in
differences across the two primary factors is also reported.

There is an important mathematical limit: with only one mixed root decision and
all subsequent play fixed, expected value is **affine in the mixture weight**.
If the searched root strategy is better than P368, giving it more weight scales
that advantage; if it is worse, additional weight scales the loss. Consequently,
this diagnostic cannot find an interior optimal mixture, or establish that
repeated high-weight search causes harmful feedback through future inferred
ranges. The reported difference in differences is correspondingly an affine
rescaling of the sweep effect. A later full-game experiment would be required to
test those sequential effects.

All results use **big blinds per selected turn position**, never full-game
bb/100. Positive differences favor the larger sweep budget or weight. Analysis
uses position-paired differences and Student intervals across independent
positions. The 4,096 integration draws are not 4,096 independent poker positions,
and the 48 public rivers are not independent learning observations. The two
primary intervals use Bonferroni adjustment for 95% familywise coverage, alongside
ordinary descriptive 95% intervals.

Only positions with every requested budget and mixture complete enter any main
cell or contrast. This common denominator prevents a difficult subset appearing
only in low-budget estimates. A position's scored factorial is published together
only after its complete held-out payoff panel is available. If scoring is
interrupted, unscored checkpoint counts, hashes and solver diagnostics remain in
the position record, together with missing budgets and failure reasons; they do
not become fallback scores or partial scored cells. If the sample is incomplete, intervals
are labeled descriptive: time limits may favor easier positions. Forty-eight
positions is a bounded diagnostic sample, not a promise of statistical
significance or sufficient power.

## Prepare and submit

Preparation writes a private source archive and immutable Batch plan locally;
it does not submit a job:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_sweep_weight.py \
  --run-name hunl-p368-sweep-weight-20261218 \
  --output outputs/cloud-hunl-p368-sweep-weight-20261218
```

Explicit submission validates the prepared inputs:

```bash
python3 -S tools/launch_sweep_weight.py \
  --submit-prepared outputs/cloud-hunl-p368-sweep-weight-20261218
```

The experiment has no training phase, Slumbot calls, pilot hands, automatic retry,
score-dependent stopping, or chat monitor. Google Batch stops the worker resource
after task exit. The final analytical download allowlist in `launch.json`
excludes model weights, training states, source archives and runtime logs.

## Reports

`summary.json` and `summary.md` report complete and incomplete positions, the shared
denominator, conditional values, the two primary paired comparisons, descriptive
curves, solve time and uncertainty. `measurements.jsonl` and `positions.json`
retain completed analytical cells and partial-work diagnostics. The design and
input hashes in `experiment.json` make the settings and frozen
P368 source auditable. Historical head-to-head scores are contextual evidence and
are never pooled with this conditional diagnostic.
