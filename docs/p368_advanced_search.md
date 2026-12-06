# P368 advanced search versus the bilateral baseline

This experiment evaluates a new search policy built around the same frozen
P368 blueprint as the earlier bilateral experiment. The P368 weights are unchanged;
there is no training, policy refit, Slumbot evaluation or GTO Wizard evaluation.
The new implementation is in `hunl_escher/advanced_search.py`; the original
`ModicumPolicy` remains the control.

The submitted advanced arm keeps P368 unchanged on preflop and flop and applies
full-private-range terminal search on the turn and river. This concentrates the
search budget on positions where every private holding can receive updates,
while avoiding a fresh, sparsely trained early-street strategy. The comparison
arm remains the original bilateral search on **all** streets; both arms face the
same frozen P368 opponent throughout the full hand.

The optional early-street bilateral MCCFR implementation remains available in
code, but `early_search_enabled=False` is pinned for this experiment. It is not
silently substituted into the advanced arm. The complete configurations are
recorded in the launch plan and every evaluation report. This is an adaptation
of published search methods, not an exact reproduction of Modicum or a claim of
Modicum-level playing strength.

## Algorithm and deployment checks

The principal change is **learning across the entire private-hand range on every
solver sweep**. The previous bilateral implementation sampled particular private
deals. A river sweep here updates all 1,081 board-compatible holdings; a turn
sweep updates all 1,128 holdings on the sampled public river branch. Exact card
conflicts remain part of every terminal value. Neither solver receives the live
opponent's private cards.

The river solver uses alternating CFR+ and delayed linear strategy averaging.
Showdown values use rank-group prefix sums and card-conflict subtraction, avoiding
a dense private-hand-pair payoff matrix. Fold and showdown utilities are exact
within the betting tree. The turn solver samples one public river card for the
whole sweep and updates both players against the same frozen strategy profile.
Its signed linear-weighted regret updates use the 48/44 importance correction:
there are 48 public candidate cards but 44 after removing a compatible pair of
private holdings. Sampled regrets are not clipped as if they were exact CFR+
updates. An interrupted pair of traversals commits neither player's updates.

Both solvers use a fold/check-call/half-pot/pot/all-in action abstraction, with at
most two raises per searched street. Calls still play through to actual terminal
outcomes; budget exhaustion does not replace unexplored outcomes with invented
payoffs. Current-street strategies initialize from P368. Regret matching retains
that initial distribution whenever no action has positive cumulative regret.
Future river nodes inside a turn solve initialize uniformly to avoid millions of
neural evaluations before learning begins. This tradeoff is recorded explicitly.

The default decision allowance is 60 seconds, including preprocessing, with at
most 4,096 complete sweeps. Deployment requires:

- River: at least 64 sweeps and a completed exact restricted-game convergence
  check. The average search profile's NashConv must be no worse than the
  restricted blueprint profile's NashConv plus 0.01 big blinds.
- Turn: at least 512 sweeps, all 48 public river cards visited, and at least four
  completed sweeps for every card. This is a coverage requirement, not a proof
  of convergence.
- Any failed maturity check, insufficient budget or structural tree limit uses
  the frozen blueprint. Accepted root strategies retain blueprint weight
  `64 / (completed_sweeps + 64)`; this also preserves some probability on legal
  actions omitted from the search menu.

NashConv is the sum of the two players' best-response gains for the **complete
profile in this restricted river game**. Its best responses respect private
information. It is not full-HUNL exploitability, nor a safety certificate for the
root mixture and later re-solving decisions.

At each real decision the wrapper freezes a complete strategy over hypothetical
holdings, including the exact row used for the actual action. Subsequent own-action
range updates use that frozen strategy, without probability smoothing or later
rewrites. Opponent ranges use the fixed P368 model with an explicit small likelihood
floor. Speculative future search strategies never enter either player's historical
action snapshots. This is consistent with the known opponent in the experiment;
it does not establish robustness to an arbitrary opponent.

An optional early-street implementation provides 169 preflop classes, public-board
strength/draw flop buckets, linear MCCFR, balanced importance-corrected sampling,
and hidden continuation choices for both players at the actual end of the round.
Its four continuations use blueprint/fold/call/raise biases with multiplier five.
However, a local 60-second neural smoke completed only 824 preflop iterations and
failed its coverage check. Consequently `early_search_enabled=false` is fixed in
this experiment: preflop and flop play P368 immediately. Enabling that development
option requires a separately specified experiment and is rejected by this launcher.

## Relationship to the published systems

The terminal late-street horizon follows the direction of
[Modicum, section 6.2](https://papers.neurips.cc/paper_files/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf).
The all-hands traversal and public-card sampling are also motivated by the
[Pluribus supplement, pages 21–24](https://noambrown.com/papers/19-Science-Superhuman_Supp.pdf).
The code is an original implementation with independent numerical checks; it is
not code copied from either published system.

Material differences remain. Search starts at the current public decision, rather
than implementing a safe/nested round-start re-solving gadget. The experiment has
no early-street search, ten learned preflop continuation responses or Modicum
performance guarantee. The betting abstraction is smaller than full HUNL. The
turn solver uses public-chance linear CFR, and the frozen neural blueprint remains
the existing Deep CFR policy. No learned public-belief value network or additional
self-play training has been introduced; those are central additional components
of [ReBeL](https://arxiv.org/abs/2007.13544), not interchangeable search switches.

## Local validation

Tests check blocker-aware terminal values against explicit private-hand matrices,
river values and information-set best responses against the independent dense
river engine, normalized policies, atomic interrupted updates, immutable action
likelihoods, hidden-information boundaries, acceptance gates, matched statistics
and real spawned evaluation workers.

One CPU using a **tiny synthetic uniform neural checkpoint**, in a 50-big-blind
pot, produced the following integration checks. These are neither trained P368
performance results nor predictions of its throughput on GCP.

| Position | Elapsed time | Completed learning | Accepted? |
| --- | ---: | --- | --- |
| Turn | 60.04 s | 1,867 sweeps; all 48 cards, at least 23 visits each | Yes |
| River | 24.38 s | 4,096 sweeps; 4,427,776 root-hand updates | Yes |
| Preflop development option | 60.01 s | 824 sampled iterations; insufficient coverage | No |

In that synthetic river game the exact profile NashConv fell from 67.6086 to
0.00136 big blinds. The checkpoint and neural parameters remained unchanged.
The small excess over 60 seconds is final policy mixing and snapshot bookkeeping
after the solve deadline. The local report is
`outputs/advanced-search-validation/local-smoke.json`; it records the tested
source hashes, environment and pre-selection configuration. The matched P368
evaluation below is still required to establish playing-strength improvement.

## What the evaluation can establish

Each independent observation contains four complete hands:

1. P368 with advanced turn/river search versus frozen P368, with both seats on
   one duplicate deal.
2. Original all-street bilateral search versus frozen P368, with both seats on
   that same deal.

All four hands use the same ordered deck and common per-seat action uniforms.
Search randomness has separate streams and cannot alter the dealing stream.
Which search arm runs first alternates by group ID, independently of results.
The opponent always plays the unchanged blueprint, and every leg receives fresh
search state. This directly measures both the new policy's performance against
P368 and its improvement relative to the bilateral baseline under a matched test.
It does **not** play the two search policies against each other.
Because the new policy changes both the solver and the streets on which search
is used, this is a comparison of complete playing policies. It cannot attribute
any gain to one component without further ablations.

The two predeclared primary estimates are:

- Advanced search minus P368, in big blinds per 100 hands.
- Advanced search's return against P368 minus bilateral search's return against
  P368, also in big blinds per 100 hands.

Uncertainty is calculated across independent four-hand groups, preserving the
correlation between duplicate legs and between search arms. Both primary
intervals have 97.5% confidence, giving a 5% family error rate using Bonferroni.
A positive lower bound for the first supports beating P368; a positive lower
bound for the second supports improvement over bilateral search. The bilateral
arm's own score is also reported for context. Numerical improvement alone is
not treated as conclusive evidence.

A fixed 16-group pilot (64 hands) is excluded from every reported confirmatory
score. Pilot variances and processing speed determine the common sample size,
with the predeclared minimum-sample rule below when no search is observed. Pilot
means never determine whether to proceed or how long to run. The
sample plan is saved before the first confirmatory hand. The target detectable
effect is 2 bb/100 at estimated 80% power for both primary endpoints, with a
minimum of 1,000 and maximum of 10,000 paired groups (4,000–40,000 hands). This
small target may be unaffordable. The plan reports its power limitation,
throughput and detectable effect instead of promising statistical significance.
If the pilot cannot support the minimum within the budget, confirmation does not
start. If the pilot contains no advanced-search decisions, confirmation still runs
the
fixed minimum of 1,000 groups when affordable: sixteen pilot groups may simply
miss useful late-street opportunities. The plan flags unresolved search coverage
and suppresses unreliable power estimates. If the completed confirmatory sample
also contains no advanced-search decisions, the result is marked
`SEARCH_NEVER_APPLIED` and cannot support a search-strength claim.

A hard time limit can leave incomplete groups. Only groups with **both** complete
seat-swapped comparisons enter the paired estimate. Any truncated run is marked
incomplete, with descriptive intervals: shorter hands can finish preferentially,
so the partial sample is not silently treated as the planned confirmatory test.

## Execution and preservation

The prepared Google Batch job uses:

| Setting | Value |
| --- | --- |
| VM | `c4-standard-16` |
| Workers | 16 independent paired groups in parallel |
| Torch/BLAS threads | One per worker |
| Evaluation budget | 24 wall-clock hours, including pilot |
| Batch hard stop | 28 hours, including bootstrap and publication |
| Automatic task retries | Zero |
| Search decision budget | 60 seconds per searched decision: turn/river in advanced, all streets in bilateral |
| Analysis publication | Every 120 seconds and on exit |

The 16 workers evaluate different deals; they do not cooperate on a single search
position. The evaluation is one self-contained Batch task and requires no chat
monitor or locally running process after submission. Batch releases its compute
resources after completion. Results remain in Cloud Storage.

The blueprint is the verified P368 artifact from
`hunl-p296-plus72-batch-20261201`, iteration 17,331:

- Policy SHA-256: `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`.
- Manifest SHA-256: `541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.

The source archive, launch plan and job specification are hashed. Submission
checks the pinned training manifest, rejects an existing Batch job name, and
reserves a fresh output prefix using generation preconditions. The archived
training run and older search experiments are not modified.

## Prepare and submit

Preparation is offline and does not start a paid job. From the HUNL repository:

```bash
python3 tools/launch_advanced_search.py \
  --run-name hunl-p368-advanced-search-20261206 \
  --output outputs/cloud-hunl-p368-advanced-search-20261206
```

Inspect `launch.json` and `job.json`. Submit the prepared immutable bundle:

```bash
python3 tools/launch_advanced_search.py \
  --submit-prepared outputs/cloud-hunl-p368-advanced-search-20261206
```

Use a fresh run name and output directory for any subsequent run or configuration
change. `--submit-prepared` does not rebuild the source archive or accept resource
or configuration overrides.

## Download analytical results only

The following allowlist excludes checkpoint weights, training states, source
archives and logs. Pilot/confirmatory journals contain numerical hand returns and
search diagnostics needed to independently check the analysis.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 - <<'PY'
import json
from pathlib import Path
import subprocess

bundle = Path('outputs/cloud-hunl-p368-advanced-search-20261206')
plan = json.loads((bundle / 'launch.json').read_text())
destination = Path('outputs/hunl-p368-advanced-search-20261206-results')
destination.mkdir(parents=True, exist_ok=True)
for name in plan['download_files']:
    subprocess.run(['gcloud', 'storage', 'cp', plan['uri'] + '/' + name,
                    str(destination / name)], check=True)
PY
```

The command is intended for a completed evaluation. Files for confirmation do
not exist if setup or the pilot stopped the job; in that case inspect
`cloud_status.json`, `report.json`, and any pilot files first.

`report.json` is the main result. `design.json` identifies both algorithms;
`plan.json` records the frozen sample size and power limits; `source_verification.json`
records checkpoint verification. Group journals support paired reanalysis, while
`progress.json` identifies the latest completed work if a run ends early.
