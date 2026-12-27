# Offline preflop DCFR versus P368 Range/DCFR v1

The question is whether a precomputed preflop policy improves net winnings
when both seats use the original P368 Range/DCFR v1 postflop implementation.
The control plays P368 preflop. Both players use frozen P368 on the flop,
the original learned opponent model and 48-card discounted turn sweeps,
and the original river CFR+ solver. The comparison includes the consequences
of different preflop actions for later pots, ranges and response frequencies.

## Offline construction

Use 200 bb stacks, the original blinds and the existing seven-action menu.
Merge coincident raises. After the second raise allow folding, calling or a
shove. The tree contains 64 public decisions, 63 folds, 32 all-in showdowns
and 31 distinct non-all-in flop prefixes. Keep separate values even for
histories that reach the same pot. Compute the joint chance distribution
over the 169 starting-hand classes by counting all 1,624,350 ordered,
disjoint private deals. A policy depends on its own class and public history.

1. Price folds exactly. Estimate the signed showdown return on 4,096
   runouts per unordered pair of distinct classes. Reverse the sign on
   exchanging seats and use zero for equal classes by symmetry.
2. Start from P368 projected onto the permitted actions. At each of three
   passes, draw 128 new public positions under the current preflop ranges,
   mixing path frequency with its normalized square root to cover rare pots.
   Use P368 to reach a turn or river decision. Ask v1 for the deployed
   strategy for each compatible holding, including fallback. The positions
   used to fit, tune and check the approximation are disjoint by position ID.
3. Fit a small network to adjust P368 logits using own strategic features,
   public context, preflop range summaries and P368 probabilities. Weight
   examples by the actor's marginal reach. Tune the blend in eighths and
   retain it only when its check-set cross-entropy improves on P368. Until
   then use P368 or the previously accepted fit. If none qualifies in three
   passes, stop before the match. This approximation is used only to price
   continuations. The live match uses the full original postflop solver.
4. For every ordered class pair, sample compatible private cards and four
   disjoint boards per pass. Replay all 31 prefixes with shared cards and
   action uniforms. Subtract the check-down on the same runout, shrink the
   cumulative residual toward combination-weighted row and column estimates
   and add back the separately estimated showdown value. This yields
   10,624,692 training continuations. Noise and approximation error remain.
5. With each set of payoffs fixed, run full-width discounted CFR (1.5, 0, 2)
   for 3,000–10,000, 3,000–20,000 and 4,000–70,000 iterations respectively.
   Carry the previous average policy into the next pass and reset regrets.
   Every 1,000 iterations compute best responses after integrating opponent
   cards. Stop a pass after its minimum once restricted NashConv is at most
   0.002 bb and reach-weighted policy variation is at most 0.002. Record
   whether both targets were met. These criteria apply to the fitted tree.
6. Freeze and reload the final average policy. Check its estimated flop
   contribution on 885,391 additional continuations with fresh private deals
   and boards, shared across histories. This check still uses the fitted
   model. The independent head-to-head result measures actual play.

The candidate commits the policy for all 1,326 possible holdings before any
later range reconstruction. For an unlisted opening between 2 and 5 bb it
interpolates adjacent response tables in log bet size if legal. Other missing
histories revert to P368. The public chip amounts are always preserved.

## Evaluation and budget

Use 600 fresh duplicate pairs, 1,200 hands in total, with no pilot or external
opponent. Each pair uses one deck and shared action streams per seat, with
alternating seat order. Score net candidate bb/100 with a descriptive 95%
Student interval across pair averages. Include ties, folds and fallback.
Exclude and count unfinished pairs. A time cutoff can favour shorter hands.
This screen can miss small effects.

One standard c4-highcpu-24 in us-central1 runs 24 single-vCPU simulation
workers or two 12-thread teams for teacher and match play. Batch requests
44,000 MiB. Each live decision has a 60-second budget including finalization
and a 75-second fault watchdog. The task includes setup and publication in
its 24-hour limit, reserves 15 minutes for shutdown and reporting and has
zero automatic retries. Submit only once. The launcher verifies the regional
europe-west1 bucket, pinned P368 inputs and the v1 model and report.

From the HUNL repository, prepare a bundle only if it does not already exist.

~~~bash
python3 -S tools/launch_range_dcfr_search.py --study offline-preflop
~~~

Submit the validated bundle and check its status.

~~~bash
python3 -S tools/launch_range_dcfr_search.py \
  --submit-prepared outputs/cloud-hunl-p368-offline-preflop-dcfr-20261227

gcloud batch jobs describe hunl-p368-offline-preflop-dcfr-20261227 \
  --project=praxis-citron-391817 --location=us-central1 --format='value(status.state)'
~~~

Use summary.md and report.json for the matched result, seat splits, action
counts and timing. Use validation.json for solver convergence and the pricing
checks. The chart strategy.svg compares button openings and big blind
responses to 2 bb. The strategy.csv file includes all prefixes and conditional
action values in bb under the estimated game. In its chip columns 0 means
fold, 1 check or call and higher numbers the total raise-to amount. The launch
plan's download_files list excludes all binary artifacts, checkpoints and logs.
