# P368 with both-player continuation search versus P368 without search

This separate experiment compares revised depth-limited search against the same
frozen P368 average-policy checkpoint without search. At every search boundary,
**both players** choose from the blueprint, fold-biased, call-biased and
raise-biased continuations. The choices are hidden from the other player and
conditioned only on the chooser's private cards and the public history. The
boundary choices are part of the local imperfect-information game; they are not
independent best responses computed with knowledge of the opponent's cards.
They value the truncated local game rather than permanently commit either live
player to a biased continuation: subsequent real decisions re-solve within the
budget or fall back to P368.

Both search variants use committed-policy range bookkeeping, revision 2.
Hypothetical future strategies remain speculative. Each actual decision records
the strategy committed at that public position for possible private hands,
including P368 whenever play falls back. Observed actions retain their recorded
likelihoods across later searches. This prevents a speculative search strategy
from replacing the probabilities used for an earlier played action.

The bias multiplier remains **10**, matching the existing opponent-only search
experiment. Both current experiments share the same search depth, solver,
rollout count, computation limits, action menu, blueprint and evaluation design.
Their decision limits have both increased to 60 seconds and 4,096 iterations;
the earlier limits were 20 seconds and 512 iterations. This isolates the implemented
search variant between the two current experiments, although the present match
measures revised search against the blueprint rather than directly against the
opponent-only variant. Results from separate matches cannot by themselves
establish that the revised variant is stronger than the previous search variant.

The [Pluribus supplement, p. 24](https://noambrown.com/papers/19-Science-Superhuman_Supp.pdf)
motivates giving both players hidden continuation choices to avoid an overly
defensive search player. Pluribus used a multiplier of five. This experiment is
a bounded neural adaptation, not an exact reproduction of Pluribus or Modicum,
and has no equilibrium or improvement guarantee. The ranges, tree truncation,
MCCFR, unsafe solving and action-abstraction limitations are described in the
[original search specification](p368_search_comparison.md).

## Fixed comparison

| Setting | Value |
|---|---|
| Blueprint, both arms | P368, outer iteration 17331, unchanged weights |
| Blueprint SHA-256 | `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98` |
| Search variant | `continuation_players: both` |
| Boundary menu | Blueprint, fold ×10, call ×10, raise ×10 for each player |
| Search cap | 4,096 sampled iterations or 60 seconds per decision |
| Public decision depth / rollouts | 3 / 3 |
| Minimum root updates | 16; otherwise fall back to P368 |
| VM / parallel evaluation | `c4-standard-16`; 16 workers, one Torch thread each |
| Evaluation / task cap | 22 hours / 24 hours, including setup and final publication |
| Automatic retries | Zero |

One observation is a duplicate group: two hands with the same deal and exchanged
seats. Action randomness is coupled by physical seat, and search randomness is
independent. Sixteen pilot groups (32 hands) estimate variance and runtime and
are excluded from the main win rate. Before confirmation, the runner freezes the
sample size targeting a 2 bb/100 effect, 80% power and a two-sided 95% interval,
subject to 1,000–20,000 groups and the available time. If the minimum is
infeasible or the pilot never applies search, confirmation does not start.
The report distinguishes complete, power-limited and incomplete samples.
More continuation choices may reduce solver progress within the same time cap;
latency, applied-search frequency, fallbacks and solver diagnostics must be read
alongside the win-rate interval. There is no outcome-dependent early stopping.

The larger iteration ceiling makes it less likely that this separate cutoff
prevents search from using the extra time. The 60-second cap includes range
construction and neural inference; it is an experimental allowance, not a
reproduction of Modicum's street-specific budgets or a guarantee of convergence.
With the same overall task budget, extra computation may produce fewer evaluated
groups and wider intervals. A result with frequent fallback remains limited
evidence about the potential of search with more computation.

This job neither trains the model nor calls Slumbot or GTO Wizard. It does not
modify or resume the existing opponent-only search job. Batch releases the
managed worker resources when this job ends. Reports remain in Cloud Storage.

## Prepare and submit

The original `hunl-p368-bilateral-search-20261205` job failed during dependency
setup with APT exit code 100, before loading the policy or playing any hands.
It had the same public-key permission defect as the opponent-only job, described
in the [bootstrap failure note](p368_search_comparison.md#prepare-and-submit).
Runtime revision 2 fixes the permissions; it does not change the experiment's
search settings or budgets. Preserve the failed launch records and prepare the
corrected run under a fresh job name and Cloud Storage prefix.
The bootstrap-only `20261206-r1` bundle predates the committed-policy range fix
and must also be replaced. The `20261206-r2` bundle includes both fixes with the
original 20-second and 512-iteration limits. It remains a valid historical bundle,
but use `20261206-r3` for the current experiment's 60-second and 4,096-iteration
limits. The P368 weights, pilot, VM, worker count and overall resource budgets
are unchanged. Preserve earlier bundles intact as launch records.

Prepare a new bundle locally:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_search_comparison.py \
  --run-name hunl-p368-bilateral-search-20261206-r3 \
  --output outputs/cloud-hunl-p368-bilateral-search-20261206-r3 \
  --continuation-players both \
  --max-hours 24
```

Preparation creates no paid resources and requires a fresh output directory.
The plan records experiment ID `hunl_p368_bilateral_search_comparison_v1`, the
complete search configuration, immutable source and policy identities, and the
bounded Batch specification, including `runtime_revision: 2`. Submission checks
all these identities and `belief_policy_revision: 2`, checks for an existing job
and reserves a separate Cloud Storage prefix. Earlier bundles missing either
fix are preserved but rejected for submission; prepare each variant afresh.
Evaluation reports also record the belief-policy revision.

After inspecting the prepared plan, submit it:

```bash
python3 tools/launch_search_comparison.py \
  --submit-prepared outputs/cloud-hunl-p368-bilateral-search-20261206-r3
```

`--submit-prepared` takes no other options. A conflicting
`--continuation-players` and `--config` value is rejected during preparation.
No monitoring automation is required; the job runs independently on Batch.

## Download analytical results only

These explicit filenames exclude weights, source archives, logs and detailed
hand journals. For an unfinished run, some final reports may not exist yet.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
RUN="hunl-p368-bilateral-search-20261206-r3"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hunl/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
gcloud storage cp "$PREFIX/launch.json" "$PREFIX/cloud_status.json" \
  "$PREFIX/source_metadata.json" "$DEST/"
gcloud storage cp "$PREFIX/evaluation/design.json" "$PREFIX/evaluation/pilot.json" \
  "$PREFIX/evaluation/plan.json" "$PREFIX/evaluation/confirmatory.json" \
  "$PREFIX/evaluation/report.json" "$PREFIX/evaluation/progress.json" "$DEST/evaluation/"
```
