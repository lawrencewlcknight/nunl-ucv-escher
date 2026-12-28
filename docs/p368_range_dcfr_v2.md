# P368 Range/DCFR v2

Does better inference about an opponent's possible cards improve play when the
solver stays fixed? The primary outcome is the general v2 agent's return against
the original Range/DCFR agent. A separate private analysis asks how well an
opponent-specific adjustment predicts historical Slumbot actions.

## Paired comparison

The main study uses 1,200 new deals and plays both seats on each, for 2,400
hands. Each pair shares the deck and the action random streams for each seat.
The order of seats alternates. Include ties, early folds and fallback decisions.
Report the mean of the pair-average returns in bb/100 and a descriptive 95%
Student interval over pairs. This is an exploratory screen. It can miss modest
effects. Timeouts exclude incomplete pairs, which may favour shorter hands.

Both agents play frozen P368 preflop and on the flop. Both use the original
compiled turn solver with discounted CFR (1.5, 0, 2), all 48 public river
cards per sweep, the two-raise tree, 64-sweep admission and N/(N+64) mixture.
River play retains CFR+ and its certificate. Each decision includes range
inference and finalisation within 60 seconds, with a 75-second fault watchdog.
The job verifies the 26 pinned implementation files and the original v1
qualification report and model before training.

After both legs, the evaluator compares v2 and v1 posteriors on the same
observed opponent actions, retaining the candidate's own committed action
probabilities. The reference posterior uses the control's committed rows
for every possible holding, conditioned on the candidate's blockers. Report
mean Jensen–Shannon divergence and dealt-hand log gain by street for updates
actually computed. This audit is conditional on reaching a search decision.

## General model

Generate 4,800 simulated hands from start to settlement. Draw each seat's
style independently and uniformly once per hand from P368, tighter, looser
and more aggressive variants, Combined and Range/DCFR v1. The last two use
their original 60-second search settings. For each decision, record the
distribution actually deployed for each holding, including any fallback.
Training, tuning and evaluation use disjoint whole deals (80%, 10%, 10%).
The number of positions depends on how long the hands last.

The auxiliary network pools a learned representation of possible holdings
under the acting player's range. Two residual blocks feed style-specific
corrections to P368 action logits. Use 128 holdings sampled from the actor
marginal per training position, giving pots of at least 20 bb 1.5 times the
loss weight. Evaluate all compatible holdings at inference. Use the known
P368 rows directly where a teacher's policy is fixed.

Each hypothetical holding starts with uniform style probabilities. Earlier
observations update them within the hand. The public features use a separate
P368 reference range so they can be reproduced from archived betting prefixes.
The actual solver uses our committed rows and the inferred opponent range.
The model sees no future board or opponent cards. A held-out tuning split
selects a blend with P368 early and v1 on neutral features late. The blend
depends on street, facing a bet, pot size and disagreement among styles.
Sparse cells borrow information from their street. Empty cells use the
reference. Evaluate once on separate simulated hands. Report this diagnostic
separately from the post-hand audit against actual v1 commitments.

Exact chip amounts stay in the game history. To score off-menu actions, each
raise anchor with neighbouring integer sizes retains 95% of its probability
at the anchor. Allocate the remaining 5% to those sizes with a normalized
triangular kernel. This is a modelling assumption. It leaves the available
bets and search tree unchanged.

## Private calibration

Only the two original Range/DCFR Slumbot archives enter this offline step.
Use N4D ordinals 0–3199 to fit regularized action-logit intercepts and
hand-strength slopes for each street, bet pressure and pot-size context.
Use ordinals 3200–3999 to select the adjustment scale, including zero.
Freeze the private model before scoring the 4,000 C4 hands. The later
8,000-hand N4D extension remains untouched. There is no live API traffic.

For each hand, multiply the probabilities of the opponent's observed actions
for each possible private holding. Average those products over holdings
compatible with our cards and the public cards. Only the final integration
uses terminal blockers. Each action forecast sees its own prefix. Include
folds and hands with no opponent action, which contribute zero log likelihood.
No winnings or revealed opponent cards enter the fit. Report the change
in mean held-out log likelihood in nats per hand. This measures predictive
fit on historical play. A new live match would be required to measure the
private agent's win rate. The general model is frozen independently and the
paired evaluator rejects private models.

## Resources and launch

One on-demand `c4-highcpu-24` in `praxis-citron-391817`, `us-central1`,
runs two simultaneous matches with disjoint 12-vCPU allocations. Batch
requests 44,000 MiB. The 48-hour task limit includes setup, generation,
fitting, calibration and play. Reserve the last 15 minutes for shutdown and
publication. No pilot, retry or automatic extension. The launcher verifies
the regional results bucket in `europe-west1` before staging inputs and
checks for duplicate jobs and an occupied output prefix.

## Recovery and dependent studies

The original job `hunl-p368-range-dcfr-v2-20261227` stopped during the
post-hand range audit. Both players had released their live inference caches.
The audit now uses a separate oracle and the same frozen P368 blueprint,
retaining the players' committed action probabilities.

Run the following command from the HUNL repository to prepare and validate
all three bundles locally. This step does not submit a job.

```bash
python3 -S tools/launch_range_v2_recovery.py
```

The following command launches the paid recovery and waits locally to
submit both follow-ups. On macOS keep the lid open and the terminal online.

```bash
caffeinate -i python3 -S tools/launch_range_v2_recovery.py --submit
```

* The launcher prepares any absent bundles under
  `outputs/cloud-hunl-p368-range-dcfr-v2-20261227-r2/`. The subdirectories
  are `v2-recovery`, `multi-range` and `continual`. The older bundles point
  to the failed job and remain untouched.
* Recovery uses the new prefix `hunl-p368-range-dcfr-v2-20261227-r2`.
  The worker verifies exact generations and checksums, reloads both saved
  models separately, preserves validation and uses only general v2 in play.
  There is no new fitting, private hand replay or live API traffic.
  Pair IDs 0–7 and 9–15 are retained. Play resumes on ID 8 and IDs 16–1199
  with the original seeds. All 1,200 distinct IDs must pass validation.
* The launcher polls Batch every five minutes for up to 50 hours. After
  success it checks the recovery plan, complete pair counts, model manifest
  and calibration. It then submits multi-range and continual independently.
  Each may use one 24-vCPU VM for up to 16 hours. The wait uses no extra VM.
* If interrupted while waiting, rerun the same command from the same local
  checkout. It recognises matching jobs by their stored launch plans. Conflicting
  plans, failed jobs or occupied prefixes without a job stop submission.

Use the `download_files` list in `launch.json` for analysis. The main files
are `report.json`, `summary.md`, `validation.json`, `private_validation.json`
and `main.jsonl`. The model files live under `artifacts/`. A non-complete
job reports its stage and available sample and exits unsuccessfully.
