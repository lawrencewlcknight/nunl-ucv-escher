# P368 with and without depth-limited search

This experiment compares the same frozen P368 average policy with and without
paper-derived multi-valued neural rollout search. It is an implementation and
measurement of the search idea, not an exact reproduction of Modicum. Search may
help or hurt this blueprint; neither an improved win rate nor significance is
assumed.

The baseline always queries P368. The search arm uses P368 for its continuation
rollouts and for explicitly reported fallbacks. No training, policy refit,
Slumbot calls or GTO Wizard calls occur in this experiment.
The trained weights remain unchanged.

The revised range bookkeeping distinguishes policies considered during a search
from policies committed to actual play. At a real decision, the committed
strategy covers possible private hands at that public position; a P368 fallback
commits P368 rather than retaining an earlier hypothetical search strategy.
When an action is observed, its likelihood is frozen before the next search, so
a later solve cannot retrospectively change the range update for that action.
Unobserved future positions remain speculative. The launch manifest and
evaluation reports identify this behavior as `belief_policy_revision: 2`.
For an accepted search, the current solve supplies visited hypothetical-hand
rows and P368 supplies unvisited rows; the actually returned row is recorded
explicitly. These counterfactual rows remain an approximate range model. The
correction preserves historical reach bookkeeping without changing how CFR
re-solves the latest opponent action inside its local game. Freezing snapshots
does not require extra neural inference after the decision deadline.

## Experimental design

One independent observation is a duplicate group: two hands with the same ordered
deal and the search player in opposite seats. The group mean is the observation
used for variance and confidence intervals. Pilot and confirmation use distinct
random streams; the sixteen pilot groups are excluded from the reported main
win rate.

Within a group, the two action-randomness streams are tied to physical seats and
reset for the second leg. Each seat consumes one uniform draw per decision, so
matching decisions share randomness while each policy retains its own marginal
action probabilities. Identical stochastic policies therefore cancel exactly
across the swapped legs. Search randomness is independent between legs;
different groups, pilot/confirmation phases, and deal/search/action streams
remain independent. The group-level interval accounts for the within-group
correlation. Coupling never depends on the outcome.

The pilot estimates variance and runtime. Before any confirmation hand, the
runner freezes a sample plan targeting a 2 bb/100 effect, 80% power and a
two-sided 95% interval, subject to a minimum of 1,000 and maximum of 20,000
confirmation groups and the available time. These are planning targets, not a
promise that this effect can be detected. A capped plan is labelled power limited;
an interrupted run is incomplete. If the pilot cannot support the minimum or
never actually applies search, confirmation is not started. There is no stopping
rule based on a favourable main result.

Reports retain complete-group estimates, partial observations, elapsed time,
search coverage, fallback counts and reasons, and search diagnostics. These
matches measure relative performance against this fixed blueprint, not
exploitability or strength against an external opponent.

## Relationship to the paper

The final [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf)
lets the opponent select a continuation at each opponent information set, with
the solving player's continuation fixed to its blueprint. The final-paper flop
choices are the blueprint and fold, check/call, and bet/raise biases with factor
10. Their payoff vectors are evaluated by rollouts. Selection must be shared
across states indistinguishable to the opponent; taking a separate worst value
for every private deal would give the opponent extra information.

The adaptation uses P368 neural inference and exact game transitions instead of
Modicum's card buckets and abstract-leaf lookup tables. It uses the four biased
continuations on the preflop as well; the original preflop used ten self-generated
approximate best responses. A public decision-depth cap bounds betting-tree
growth. When that cap truncates later streets, continuation rollouts remain
necessary, whereas Modicum solved the turn and river to terminal. The current
adapter's range estimates, finite solve budget and fallbacks are additional
approximations. This implementation does not claim the paper's full safe nested
Reach-solving procedure or equilibrium guarantee. Uniform infoset continuation
correction, described as an option in section 4, must not be confused with
independent clipping of each deal's payoff.

The solver uses ordinary external-sampling MCCFR and four continuations at all
depth cutoffs, with a default public decision depth of three. It does not use
Modicum's enhanced later-street CFR+. Root sampling focuses part of its proposal
on the observed hero hand, and path sampling can focus on observed actions;
importance weights correct these proposals back to the intended range and
strategy probabilities. Both retain positive support for alternatives. These
are sampling changes, not permission for the opponent to observe the hero's
cards. Information-set keys contain the player's own cards and public history.
The comparison uses the learner's internal seven-action game interface.
Off-menu observed actions fail closed; this adapter does not implement exact
Modicum action insertion or claim compatibility with arbitrary external native
bet sizes.

The [official supplemental appendix](https://papers.neurips.cc/paper_files/paper/2018/file/34306d99c63613fad5b2a140398c0420-Supplemental.zip)
specifies unsafe nested solving through the first turn solve, followed by safe
Reach solving. It also describes inserting exact opponent actions into a solve
rooted before the observed action, preflop caching, three rollouts per flop leaf,
and later-street CFR+ averaging and regret-discount changes. Those details are
not interchangeable with a generic shallow rollout policy.

No official public Modicum implementation was found in the paper or checked
author publication links. Kevin Wang's
[multi-valued-states-openspiel](https://github.com/VitamintK/multi-valued-states-openspiel)
is an independent MIT-licensed OpenSpiel reference, not the authors' HUNL agent.
Its inspected revision was `f69cccfca883239f847ed3014b73213b2b99d0f5`.

## Verified blueprint

Source: `gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p296-plus72-batch-20261201`.

| Identity | Pinned value |
|---|---|
| Policy | P368 |
| Outer iteration | 17331 |
| Training seed | 20261115 |
| Policy sampling | `objective_mass`, seed `[20261115, 17331]` |
| Policy SHA-256 | `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98` |
| Continuation manifest SHA-256 | `541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4` |

The worker downloads only `continuation.json`, `P368.json`, and `P368.pkl`.
It checks the completed production training state, final reload verification,
both metadata records, corrected grouping and seeds, and the pinned content
hashes before the evaluator loads the policy. Recovery state and replay buffers
are unnecessary. Preparation does not download model weights.

## Resource limits and publication

| Setting | Value |
|---|---|
| Worker VM | `c4-standard-16` |
| Task CPU / memory | 16 vCPU / 60,000 MiB |
| Evaluation workers | 16, each with one Torch thread |
| Search cap | 4,096 sampled iterations or 60 seconds per decision |
| Public decision depth / rollouts | 3 / 3 |
| Minimum root updates | 16; otherwise fall back to P368 |
| Boot disk | 50 GB Hyperdisk Balanced |
| Default task hard cap | 24 hours, including dependency setup and publication |
| Default evaluation cap | 22 hours |
| Smaller selectable budget | 8-hour task / 6-hour evaluation |
| Automatic task retries | Zero |
| Analytics upload interval | 120 seconds, from a separate publisher thread |

Both search variants now use a 60-second decision budget and a 4,096-iteration
ceiling, increased from 20 seconds and 512 iterations. The larger ceiling makes
it less likely that the iteration limit prevents search from using the extra
time. These are experimental computation limits, not Modicum's original
street-specific settings. Range construction and neural inference consume part
of the decision budget; neither limit guarantees convergence.

The overall evaluation and task budgets are unchanged. More computation per
decision may reduce the number of complete duplicate groups and widen the
win-rate interval. The unchanged pilot selects the feasible main sample, subject
to its minimum, and can decline confirmation if that minimum is infeasible.
Interpret the score alongside applied-search frequency, fallback reasons and
completed iterations: a negative result dominated by fallback would not rule
out stronger search with more computation.

The start timestamp is set before dependency setup. A slow setup reduces the
available evaluation time further, preserving a final publication allowance.
Google Batch enforces the task wall cap independently. VM provisioning and
Cloud Storage retention are not part of an evaluation-time estimate or a fixed
billing quote. Batch releases its managed worker resources at termination.

The worker requires a fresh local workspace. Submission rejects an existing job
name and reserves the output prefix using an object-creation precondition.
There is no automatic match restart. Reports are uploaded during play and on
orderly completion or failure; abrupt host loss or hard expiry can prevent the
last upload, so inspect the Batch state along with the latest report timestamp.

Publication uses an explicit analytics allowlist. Policy weights, recovery files
and source are outside the published results tree. The launch itself separately
uploads the immutable source archive and Batch specification, with SHA-256
verification before source extraction. The final status is published after the
analytics snapshot. A final upload failure fails the task.

## Prepare and submit

The original `hunl-p368-search-20261205` job failed during dependency setup,
before loading P368 or playing any hands. The launcher's `umask 077` caused
Google's public signing key to be created without read permission for APT's
`_apt` user. APT reported `NO_PUBKEY C0BA5CE6DC6315A3` and exited with code 100.
Runtime revision 2 explicitly sets mode `0644` on the public keyring and APT
source list, while retaining private permissions for experiment files and
repository-signature verification. Bundles with the affected original bootstrap
are rejected before cloud access; they must be prepared afresh. Keep the failed job and its
storage prefix as historical records, and use a new name for the corrected run.
The bootstrap correction itself leaves the search configuration, P368 identity
and resource limits unchanged.

The initial bootstrap-only replacement bundles ending in `20261206-r1` were
prepared before the range-bookkeeping correction. They are also rejected for
submission. The `20261206-r2` bundles added the range correction, retaining the
original 20-second and 512-iteration limits. They remain valid historical
bundles, but are superseded for this experiment by `20261206-r3`, which uses
60 seconds and 4,096 iterations. Use the fresh `r3` bundles; they include both
`runtime_revision: 2` and `belief_policy_revision: 2`. The P368 weights, pilot,
VM, worker count and overall budgets are unchanged. Keep earlier bundles intact
as launch records.

Prepare a reviewable bundle without creating paid resources:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_search_comparison.py \
  --run-name hunl-p368-search-20261206-r3 \
  --output outputs/cloud-hunl-p368-search-20261206-r3 \
  --max-hours 24
```

`--config path/to/config.json` accepts ModicumConfig fields. The launcher expands
defaults and records the complete configuration in `launch.json` and the job's
worker command. Search time and coverage affect the pilot's feasible sample.
The pinned Debian/Python bootstrap
is shared with the existing continuation jobs.

Submit the prepared bundle explicitly:

```bash
python3 tools/launch_search_comparison.py \
  --submit-prepared outputs/cloud-hunl-p368-search-20261206-r3
```

`--execute` can prepare and submit in one invocation when explicitly desired.
Submission checks source and job digests, regenerates the expected bounded job
specification, rechecks the pinned remote manifest, and reconstructs commands
instead of trusting editable command arrays. If submission is interrupted,
inspect the named job and reserved prefix before taking further action.

## Download analytics only

The small files below are the download allowlist. Some appear only once their
phase has started or finished. Check existence for incomplete runs; absence is
not evidence of completion. Detailed `*.jsonl` journals stay in Cloud Storage
unless separately requested.

```bash
RUN="hunl-p368-search-20261206-r3"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hunl/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
gcloud storage cp "$PREFIX/launch.json" "$PREFIX/cloud_status.json" \
  "$PREFIX/source_metadata.json" "$DEST/"
gcloud storage cp "$PREFIX/evaluation/design.json" "$PREFIX/evaluation/pilot.json" \
  "$PREFIX/evaluation/plan.json" "$PREFIX/evaluation/confirmatory.json" \
  "$PREFIX/evaluation/report.json" "$PREFIX/evaluation/progress.json" "$DEST/evaluation/"
```

Do not recursively download the run prefix: it also holds the launch source
archive, job specification and diagnostic logs. Offline tests use mocked cloud
transfers and synthetic metadata; they do not launch Google Batch jobs.
