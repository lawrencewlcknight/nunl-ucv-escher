# P368: balanced parallel flop search

This is a new exploratory comparison of `BalancedFlopSearchPolicy` against
`ParallelSearchPolicy`, using frozen P368. The candidate adds flop search with
parallel continuation generation, revised 16-bucket private-hand labels and
stricter branch-support and policy-stability admission. Both arms retain the
same P368 preflop policy and compiled turn/river search. The historical flop,
throughput and river-sweep experiments are separate; their scores are not pooled.
There is no pilot, training, external benchmark or automatic extension.

| Setting | Fixed value |
| --- | --- |
| Run | `hunl-p368-balanced-flop-search-20261218-r2` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Machine | One standard `c4-standard-24` |
| Resources | 24 vCPU, 84,000 MiB memory, 100 GB disk |
| Concurrent matches | Two, each allocated 12 disjoint logical CPUs |
| Candidate rollout workers | Ten persistent child processes per match |
| Native solver threads | Twelve per match; Torch/BLAS use one thread |
| Sample | 500 independent duplicate pairs / 1,000 main-study hands |
| Seed | `20261220` |
| Primary outcome | Candidate winnings against control, bb/100 |
| Interval | Two-sided 95% interval over complete duplicate-pair means |
| Decision allowance / watchdog | 60 / 75 seconds |
| Shared late limits | 1,048,576 rounds, 16 GiB, 2,147,483,647 nodes |
| Total task cap | 64,800 seconds / 18 hours, including all setup |
| Engineering preflight | At most 900 seconds inside the task cap |
| Final publication reserve | 900 seconds inside the task cap |
| Automatic retries | Zero |

The hardware allocation is shared by each match parent and its rollout workers;
ten rollout processes do not grant ten additional CPUs beyond the 12-CPU
allocation. Pool startup occurs before decision clocks, within the task budget.
The pool is reused across hands. Cancellation stops the match process group;
rollout workers also require parent-death cleanup. Completion requires verified
worker shutdown. A software worker count is not evidence of sustained core use.
There is no measured cloud runtime or playing-strength improvement yet, and no guarantee all
1,000 hands fit within the cap. Provisioning and queue time are additional.

## Candidate computation

The candidate keeps the existing restricted flop betting tree, two-raise cap,
bilateral hidden continuation choices and target/proposal importance weights.
Each public solver strategy mixes 50% restricted and renormalized P368 with
50% learned policy; hidden continuation strategies remain unconstrained. Public
action exploration uses a uniform proposal rather than the earlier check/call
bias. The final ESS-shrunk mixture with full P368 is capped at 0.8 search weight,
retaining at least 20% full P368. Omitted betting actions mean the inner 50% floor
does not imply a 40% bound on deviation from full P368.
It uses 24 stratified private-deal draws per frozen-profile minibatch and a
two-trajectory stratified/antithetic continuation pair per requested payoff.
Each trajectory retains the correct marginal distribution; the two trajectories
are deliberately coupled. Independent extra pairs audit payoff uncertainty.
Workers step rollout worlds and encode features in child processes. The parent
dispatches ready inference requests asynchronously instead of waiting for every
worker, while one Torch thread runs the shared frozen P368 model. All workers
generate continuation payoffs for the same frozen solver profile; they do not
independently optimize policies that are later averaged.
One complete minibatch commits one adaptive CFR update. Interrupted batches
cannot publish partial learning. More payoff trajectories are not more learning
rounds. Shared random decks and action uniforms couple comparisons with the aim
of reducing noise while each continuation retains its correct marginal rollout
distribution. Variance reduction depends on the payoff; validation reports
empirical variance ratios rather than assuming a universal improvement.

The revised labels include draw quality, blockers, backdoor patterns and P368
root-action information through deterministic clustering, without model training,
while remaining fixed throughout the current round and hidden continuation
choice. The abstraction contains 16 buckets rather than the original 128,
trading finer distinctions for more support per bucket within the fixed decision
budget. Full P368 retains its original hand features for the fallback and final
mixture. The support and stability gates are unchanged. The P368-based continuation
portfolio does not exactly represent future live turn/river re-solving.
Neither additional sampling nor improved utilization removes that mismatch.

The candidate checks branches with minimum root-reach mass `0.02`, minimum
supported mass `0.7`, and minimum effective sample size `8`. Policy stability is
checked every eight batches over a three-check window with tolerance `0.12`.
Finalization reserves two seconds. These checks supplement existing minimum
learning/support requirements; they are admission rules, not convergence or
full-game safety guarantees. Rejected or unfinished searches fall back to P368.
Past committed action probabilities, including fallback actions, stay immutable.

This comparison changes execution, abstraction and admission together. A score
cannot identify which component caused a difference. Candidate flop computation
also increases total compute per hand despite matched decision allowances.

## Fail-closed engineering gate

Before scored play, `balanced_flop_preflight.run_preflight` must return explicit
`status="PASS"`, `admission_gate_passed=true` and `workers_stopped=true`.
Checks cover the native backends, continuation correctness, fixed-position
candidate admission, shared late-street behavior, deadline cancellation and
shutdown under the intended concurrent allocation. A failed or missing gate
produces `QUALITY_GATE_FAILED` and zero scored hands. Engineering positions are
not excluded pilot games, and passing the gate does not establish strength.
The fixed late-street parity check uses 1,024 completed updates for both agents;
all production support requirements still apply. It must compare accepted search
strategies, not two identical P368 fallbacks.

Reports preserve complete and partial pairs, fallback decisions, worst-branch
support and stability per decision, completed learning work, payoff variability, policy mixtures, timing,
memory and CPU diagnostics. Parent process CPU excludes subprocess work, so
reported rollout-worker CPU is added separately. Cancelled child work can be
underreported and is labeled accordingly. Full branch records are retained in
preflight; scored decisions retain minimum branch coverage/ESS, maximum strategy
change and branch counts. Only complete pairs enter the paired
interval. Time-censored partial samples are descriptive. Sample size never
changes in response to scores, variance or throughput.

## Local validation before preparation

The final 16-bucket asynchronous implementation was checked against the actual
P368 checkpoint on three fixed flops, using one match process on macOS. All three
passed the unchanged admission rules and returned legal, immutably committed
policies inside the 60-second allowance:

| Fixed flop | Decision seconds | Complete minibatches | Weakest consequential-branch supported mass | Maximum strategy TV |
| --- | ---: | ---: | ---: | ---: |
| Dry | 58.023 | 154 | 0.7044 | 0.0432 |
| Connected | 58.013 | 160 | 0.8884 | 0.0533 |
| Paired | 58.015 | 163 | 0.7048 | 0.0599 |

Real-checkpoint adapter checks found zero scalar-versus-parallel payoff error
on their fixed samples, passed all 32 independent IID comparisons, and verified
blocker handling, importance weights and the constrained public-policy update.
Candidate and control also returned identical turn and river action probabilities
after 512 completed updates each in the original local checks. That equality alone
was insufficient: the subsequent cloud preflight, using its pinned seed, exposed
identical turn fallbacks rather than accepted search strategies. All rollout
children stopped. These are engineering checks on selected positions,
not estimates of deployment frequency, cloud throughput or playing strength.
The complete local record, including earlier diagnostic configurations, is saved
in `outputs/balanced-flop-local-validation-20261218.json`. The two-match Linux
preflight remains mandatory; local success does not bypass it.

## December 18 preflight failure and revision 2

The original job `hunl-p368-balanced-flop-search-20261218` stopped before scored
play with `QUALITY_GATE_FAILED`. All six production flop checks passed, the
continuation/backend checks passed, and worker shutdown was verified. The only
failure was the turn portion of the fixed-work candidate/control check.

With preflight seed `2026121807`, 512 sampled updates visited all 48 public river
cards but visited card 45 only three times. The unchanged turn admission rule
requires at least four updates for every card. Both agents correctly fell back,
so the deployment test correctly refused to treat equal fallback probabilities
as evidence that searched policies agree.

Revision 2 increases only this fixed engineering workload to 1,024 updates. The
same seed then samples every card at least 11 times. The revision retains the
60-second decision allowance, 900-second preflight cap, all admission thresholds,
both scored-agent configurations, and the fixed 500-pair target. The launcher
rejects revision-1 prepared bundles and defaults to a fresh `-r2` destination;
the failed run and its reports remain intact.

The real P368 checkpoint reproduced the 512-update coverage fallback locally.
At 1,024 updates both agents accepted turn and river search and returned exactly
equal action probabilities. Measured decision times were 35.26/23.99 seconds on
the turn and 2.22/2.12 seconds on the river (candidate/control). These sequential
macOS checks are recorded in `outputs/balanced-flop-retry-validation-20261218.json`;
the two-worker Linux preflight remains mandatory before scored play. All 91
targeted preflight, cloud-worker and launcher tests passed.

## Offline preparation

The launcher uses only the standard library and works with `python -S`.
Preparation does not submit paid compute and refuses an existing bundle.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_balanced_flop_search.py \
  --run-name hunl-p368-balanced-flop-search-20261218-r2 \
  --output outputs/cloud-hunl-p368-balanced-flop-search-20261218-r2
```

The bundle includes `launch.json`, `job.json`, `run.sh` and an allowlisted source
archive. Source, job and plan SHA-256 hashes are checked before submission.
Model inputs retain the existing P368 policy/manifest hashes and generation
pins. Source archives exclude weights, logs, credentials and compiled binaries.
Both original and balanced-flop modules and native kernels must be present.

Submission is a separate explicit action:

```bash
python3 -S tools/launch_balanced_flop_search.py \
  --submit-prepared outputs/cloud-hunl-p368-balanced-flop-search-20261218-r2
```

Submission revalidates the prepared artifacts and pinned remote manifest,
rejects an existing Batch job or occupied prefix, and stages inputs using
create-only generation conditions. P368 and all named prior experiment outputs
are protected from destination overlap. The shell starts the 18-hour clock
before dependencies and checkpoint setup and includes an independent process
timeout. Batch releases the VM when its sole task ends.

Only names in the plan's `download_files` are approved analytical downloads.
The allowlist excludes progress journals, source archives, Batch logs and model
inputs; do not recursively download the experiment prefix. Final publication
uploads its completion marker after the analytical snapshot. Publication failure
produces `FAILED_PUBLICATION`; missing shutdown verification produces
`FAILED_WORKER_STOP`.
