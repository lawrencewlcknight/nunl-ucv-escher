# P368 Combined full-stack audit

The study asks where our agent committed a full stack against Slumbot, whether the final commitment explains the loss, and whether Range/DCFR would change the decision. It uses private historical observations. It makes no new Slumbot requests and trains no models.

## Study population and observed results

The [input manifest](../hunl_escher/full_stack_inputs.json) pins the five original cohorts by object generation, size and SHA-256. The coordinator validates each settlement, session, visible hand, action, exact raise size, public history and timing record. Eight unresolved attempts receive no score. The five samples contribute 4,000, 4,000, 5,446, 2,058 and 496 settled hands.

Among 16,000 hands, 52 wins and 77 losses of exactly 200 bb produced −5,000 bb. Other hands returned +1,114 bb. The accounting covers 378 all-in opportunities including all four splits and all folds. It distinguishes first shoves on a street, re-shoves, calls and folds.

For a call closing the betting, folding would lose the amount already invested. The realised incremental return therefore equals the hand result plus our prior contribution. The break-even equity is the call cost divided by the pot after calling. For an unobserved call after a fold we leave its payoff unknown. For our own shoves we retain both called and uncalled hands. Checking has no directly observable counterfactual value. The descriptive 95% bootstrap interval resamples 16,000 hands with replacement 10,000 times, assigning zero change to every non-call. It assumes independent hands and unchanged prior play.

## Conditional replay

The two workers split the 129 cases. Each case stays on one worker, which replays both agents in order. Workers receive only decision prefixes, observed moves, timing diagnostics and identifiers. Future board cards and settlement amounts are absent from each policy query. The coordinator joins outcomes after scoring. Each arm independently commits the strategy it actually returned for every holding and continues down the observed path.

* P368 supplies the frozen reference on every street. Both agents retain P368 on preflop and flop.
* Combined uses the original archived native implementation. At each late decision it targets the historical number of completed iterations subject to 60 seconds. Range/DCFR uses the qualified frozen opponent predictor and discounted turn solver with the same time allowance. The model learned from Combined play. Its calibration against Slumbot is unknown.
* Both engines preserve their normal admission, fallback and finalisation logic. A separate 75-second process alarm guards each choice. Offline diagnostic calculations run after commitment. The original action distributions were not recorded. Matching iteration count, application and available mixture logs is a reproducibility check, with no guarantee of identical probabilities.
* At late decisions the analysis freezes each local average strategy and integrates each root action over opposing holdings and all compatible public rivers. It uses 44 possible rivers per pair of disjoint hands on the turn. Unsearched legal actions remain unvalued. Changing their probability contributes up to 200 bb times the absolute probability change to the uncertainty bound.
* Five ranges cover the P368 likelihood, the learned likelihood and three sensitivity cases. For each observed opposing raise, multiply the P368 odds of the raise by exp(beta × s), with beta equal to 1, 2 or −1. The centred public holding midrank s lies in [−1,1]. It uses preflop equity or the current made hand at that prefix. Remove blockers and normalise. Off-menu amounts keep their original chip values and use the existing likelihood interpolation.
* An independent all-in calculation enumerates every compatible postflop runout, counting ties as half. Preflop it samples 2,048 boards per holding with a fixed seed and reports Monte Carlo standard error. All ranges share the same draws. For our shoves the response model supplies Slumbot's call probability per holding. The three tilted ranges hold the P368 reply model fixed.

The audit screens a common alternative across the evaluated ranges and both available local continuations. It excludes unsupported historical paths and mismatched control budgets from the corresponding comparisons. It allows a preflop or flop comparison with folding when facing a bet, including a 1.96 standard-error allowance for preflop simulation. Only the largest positive minimum margin per hand enters the review total. These margins help prioritise hand inspection. Selection on full-stack outcomes, mixed play, unknown opponent cards and forced later actions preclude a causal estimate of win-rate improvement.

## Google Batch

One standard-provisioned `c4-highcpu-24` in `us-central1` runs two independent workers with twelve vCPUs each. Batch requests 44,000 MiB of 48 GiB. The eight-hour task cap includes setup and publication, with ten minutes reserved for shutdown and publication. Automatic retries are disabled. Submission verifies that the Praxis results bucket is regional in `europe-west1`. All staged inputs remain separate from the analytical files.

From the HUNL repository, prepare once in a fresh directory.

```sh
python3 tools/launch_full_stack_audit.py
```

An existing prepared bundle can be submitted directly after validation.

```sh
python3 tools/launch_full_stack_audit.py \
  --submit-prepared outputs/cloud-hunl-p368-full-stack-audit-20261226
```

The job publishes after reconciliation, approximately every eight cases and at shutdown. Check `status.json` for completion and worker shutdown. A complete replay has 129 cases and 585 decisions, including 113 turns and 70 rivers. Unfinished cases retain their observed data and a null replay. The report lists all missing cases.

To retrieve analytical files only, use the fixed allowlist.

```sh
run=hunl-p368-full-stack-audit-20261226
out="outputs/${run}-results"
mkdir -p "$out"
gcloud storage cp "gs://praxis-citron-391817-fhp-escher-results/hunl/$run/"{status.json,summary.md,report.json,design.json,source_verification.json,progress.json,opportunities.jsonl,cases.jsonl,decisions.jsonl} "$out/"
```

The per-case and decision files contain private poker observations. Keep them in the ignored outputs directory.
