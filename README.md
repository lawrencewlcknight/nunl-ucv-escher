# HUNL UCV-ESCHER

A clean research repository for training Unbiased Control-Variate ESCHER in
heads-up no-limit Texas Hold'em. The learner is extracted from the efficient
FHP Experiment 36/38 implementation, with **up to 2,500 updates per critic per fit**,
scaled to occupied replay during warm-up.
See [the baseline specification](docs/BASELINE.md) for the choice and evidence.

The [strategic-position evaluation suite](docs/STRATEGIC_AUDIT.md) audits saved
policies offline on 526 fixed positions. It includes exact river action costs,
turn all-in draw equity, blocker/kicker contrasts, checkpoint comparisons and a
locked assessment split. A self-contained HTML report identifies specific costly
decisions; no training or external API is required.

The [P368 range and DCFR experiment](docs/p368_range_dcfr_search.md) tests
search-informed opponent ranges and discounted turn solving against Combined.
Two validation stages precede 1,200 duplicate pairs on a single 24-vCPU VM.

The [Range/DCFR v2 study](docs/p368_range_dcfr_v2.md) tests opponent ranges
inferred across all four streets against frozen Range/DCFR v1. A separate
offline analysis fits a private Slumbot calibration using historical actions.
The [v2 recovery launcher](docs/p368_range_dcfr_v2.md#recovery-and-dependent-studies)
reuses the saved models and completed pairs, then submits the two studies below
once the recovered evaluation has passed verification.

The [multi-range DCFR experiment](docs/p368_multi_range_dcfr.md) tests whether
hedging against several plausible opponent ranges improves general v2. It
compares both agents on the same public paths against four simulated opponents.

The [continual river re-solving study](docs/p368_continual_dcfr.md) compares
general v2 with a river solver that inherits turn strategies and protects
opponent counterfactual values. Each shared turn counts as one observation.

The [offline preflop DCFR experiment](docs/p368_offline_preflop_dcfr.md) replaces
the preflop policy for one player and keeps Range/DCFR v1 fixed after the flop
is dealt. It compares the agents on 600 new deals, reversing seats on each.

The [P368 depth-limited search comparison](docs/p368_search_comparison.md) wraps
the frozen P368 policy with Modicum-style multi-valued continuation search. It
includes private-information tests, paired head-to-head evaluation and a bounded
Google Batch launcher. The neural adaptation and its differences from the
published Modicum agent are documented; improvement remains an empirical question.

The separate [P368 both-player continuation comparison](docs/p368_bilateral_search_comparison.md)
tests revised search against the unchanged P368 blueprint. Both players receive
hidden continuation choices at the depth boundary, with the original multiplier
and computation budget retained. It has its own Batch job and results prefix.

The [P368 controlled river-search diagnostic](docs/p368_river_search_diagnostic.md)
compares range construction, sampled-solver initialization and iteration budgets
against a full-tree CFR reference on 16 restricted terminal river games. Exact
conditional values and restricted-game best responses complement sampled matches.
Its separate eight-worker Batch job uses a six-hour diagnostic budget and does
not modify the trained blueprint or call external opponents.

The [P368 advanced-search experiment](docs/p368_advanced_search.md) adds vectorized
full-range turn/river solving, CFR+ on the river, and consistent committed action
likelihoods. It retains P368 preflop/flop and compares the new policy with the
original bilateral baseline against P368 on matched duplicate deals. Its separate
16-worker Batch job has a 24-hour evaluation budget and downloads analytics only.
Local numerical and integration checks pass; a playing-strength gain remains to
be established by the experiment.

The [P368 original advanced-search replication](docs/P368_ADVANCED_REPLICATION.md)
tests the archived December 6 policy with its original 60-second allowance
against frozen P368 on 64,000 new hands in 32,000 duplicate pairs. Four
`c4-standard-16` Batch tasks in Praxis run 64 workers and aggregate results
automatically. Only a complete fixed sample supports confirmatory inference;
preparing the immutable bundle does not launch compute.

The [P368 learned-portfolio experiment](docs/p368_portfolio_search.md) adds
self-generated bilateral continuation policies and full-range preflop/flop
search to the persistent late-street engine. A standalone Google Batch pipeline
trains and validates the library before comparing it against persistent-only
search; inaccurate continuation estimates prevent the comparison from starting.

The [P368 persistent-search experiment](docs/p368_persistent_search.md) tests
betting-round re-solving, immutable own action commitments, richer native bet
sizes, cached policy priors and a compiled full-range solver. Four compute
threads cooperate on each turn decision. A separate four-worker Google Batch
job plays it directly against corrected advanced search with equal 30-second
decision budgets, a 45-second hard guard and analytical-only result downloads.
Preparing its immutable launch bundle does not submit the job.

The [P368 public-belief learning experiment](docs/p368_rebel_search.md) trains
new auxiliary per-hand value and policy networks using terminal teachers and
search-generated self-play. A full-range CFR-D solver refreshes its boundary
values from both players' changing ranges and retains a sampled iteration's
strategy for public-belief updates. Independent validation gates precede a
direct comparison against corrected advanced search at the same 30-second
decision allowance. P368 remains frozen throughout the standalone Batch job.

The [P368 balanced flop experiment](docs/p368_balanced_flop_search.md) combines
parallel continuation generation, stratified sampling, potential-aware hand
clusters and branch-specific support/stability gates. It compares the candidate
with the existing compiled turn/river agent using fresh duplicate deals.

The [combined-plus-balanced-flop Slumbot experiment](docs/p368_combined_flop_slumbot.md)
reuses the combined-Slumbot benchmark with `CombinedBalancedFlopPolicy`: 4,000
private hands, four sessions on one `c4-standard-48`, and 60-second decisions.
Each session has twelve dedicated CPUs and ten rollout workers sharing its CPU
set. Native, continuation and concurrent-position checks precede live play;
all rollout descendants must stop at completion or interruption. There is no
pilot, retraining, public leaderboard entry or automatic submission.

The [P368 flop-rollout search experiment](docs/p368_flop_search.md) adds sampled
bilateral flop search to the tested compiled turn/river agent. A fixed 1,000-hand
duplicate-deal comparison runs on one `c4-standard-24`, with two matches and
12 solver threads each, 60-second decisions and an 18-hour total cap. Native,
rollout-quality and resource checks must pass before scoring. It has no pilot,
retraining or external opponent calls; preparing its bundle does not launch it.

The [P368 coordinated-river-sweep experiment](docs/p368_river_sweep.md) evaluates
all 48 public river cards against a fixed turn strategy before each atomic
learning update. It compares this agent with the existing sampled compiled
solver over 1,000 hands on one `c4-standard-24`, with two 12-thread matches,
60-second decisions and a 12-hour total cap. A real-P368 engineering gate must
qualify the candidate's complete-sweep admission before any scored hands.
Preflop, flop and current-river play are unchanged; there is no pilot or training.

The [P368 opponent-range robustness experiment](docs/p368_robust_range_slumbot.md)
compares the existing compiled search with opponent-only likelihood tempering
and smoothing against Slumbot. It randomizes 4,000 private hands between the two
agents in balanced blocks, using two 12-thread sessions on one `c4-standard-24`.
Both agents retain 60-second decisions, exact own-action commitments and the
same solver. The inclusive task cap is 16 hours; there is no pilot or training.
Offline source, numerical and range checks must pass before live play.

The [P368 adaptive-river experiment](docs/p368_adaptive_river.md) checks whether
settled river decisions can finish early while retaining full turn budgets.
It compares 1,000 hands in duplicate pairs on one `c4-standard-24`, with two
12-thread matches, 60-second decisions and a 12-hour inclusive cap. Stopping
requires both an all-hand policy-stability check and a certificate of the actual
blueprint-mixed root strategy. Fixed-position correctness checks precede scoring;
there is no pilot, training or automatic submission.

The game uses OpenSpiel 1.6.3's full no-limit engine: two players, a full 52-card
deck, preflop/flop/turn/river, 50/100 blinds, and 20,000-chip stacks reset every hand.
A versioned Python adapter supplies exact chip amounts, public history and
private-card-safe neural inputs. The default learner menu is fold, check/call,
minimum raise, half-pot, pot, double-pot and all-in; illegal and duplicate sizes
are masked. Exact off-menu opponent bets are accepted by the state interface.
See [the game interface specification](docs/GAME_INTERFACE.md) for action IDs,
chip conventions, features, engine limitations and an executable example.

The [v5 strategic encoder](docs/STRATEGIC_FEATURES.md) adds current hand strength,
draws, board texture, blockers and no-limit betting economics while retaining
the exact original information. V4 adds next-card categories, public aggression,
cached preflop equity and critic-only hand comparisons. V5 adds strict current nuts
and explicit preflop equity/call-cost interactions. It uses bounded caches;
training starts fresh, while saved v3/v4 policies remain loadable for inference.

The [network configuration](docs/NETWORK_CONFIGURATION.md) uses 3×256 trunks for
regret and average policy, 2×192 for critics and 2×128 for residual calibration,
with separately sized exact-card, strategic-card and context branches. The six online models total
1.31 million parameters. These defaults require a fresh training run; saved v3/v4
policies with the previous widths remain usable for inference.

Training reuses encoded features within each unchanged game state, keyed by
encoder and observing player. Every action clears the cache; returned arrays
remain independently mutable. Binary suit ordering uses packed bits, inference
uses explicit tensor devices, and frozen-target construction takes contiguous
replay views while preserving final-batch padding and skipping unused fields.
Both Hold'em variants also replace repeated rank sorting with an exact, read-only
8,192-mask lookup (832 KiB per process); tests exhaust all masks and compare
30,000 random hands against the previous sorting operation.
These execution optimisations preserve the feature contract and learning
configuration. `tests/test_training_efficiency.py` compares replay, RNG, model
and Adam states with the previous operations, including production minibatches.
Existing source-fingerprint checks for training continuation still apply. Worker
pipelining and persistent replay-hash caches remain deferred until VM profiling
supports them.

This is a runnable development learner, not a trained competitive model.
Slumbot and GTO Wizard API adapters, inference-only play and offline equivalence
tests are implemented in [the API interface](docs/API_INTERFACE.md). Slumbot has
a small live smoke test; GTO Wizard authenticated read-only access is verified.
The [four-plus-four-hour learning check](docs/LEARNING_EXPERIMENT.md) implements
checkpoint restart, paired head-to-head statistics and isolated external benchmarks.
Production playing strength has not yet been measured.

## Install

For a controlled sampler comparison using saved replay, see the
[policy sampler experiment](docs/POLICY_SAMPLER_EXPERIMENT.md). It refits matched
policies without new self-play, evaluates them locally, and provides a separate
Slumbot follow-up after a positive primary result. Production defaults are unchanged.

The [corrected P32 GTO Wizard experiment](docs/GTO_WIZARD_P32_EXPERIMENT.md)
benchmarks the objective-mass refit with 1,000 excluded pilot hands and 20,000
confirmation hands, reporting AIVAT and raw scores. Its launcher submits a single
Google Cloud Batch task with periodic journal uploads. It requires a completed
corrected refit and never substitutes the original P32 checkpoint.

Use Python 3.10–3.12 (3.12 is the development reference):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,parallel]'
```

Core dependencies are pinned in `pyproject.toml`. The parallel extra adds Ray;
sequential training does not need it. The source repository and copied-file
hashes are recorded in [provenance.json](docs/provenance.json). Upstream attribution
and the original licence-status note remain in [UPSTREAM.md](vr_deep_cfr/UPSTREAM.md).

## Continue training from a checkpoint

Full recovery checkpoints support continued training. Re-run the original
training command with the same output directory and options, add `--resume`, and
set `--iterations` to the desired **total** iteration count. For example, after
training the eight-worker baseline to iteration 100:

```bash
python -m hunl_escher.train --iterations 200 --workers 8 --threads 8 \
  --policy-seconds 21600 --recovery-seconds 21600 \
  --seed 0 --output outputs/baseline-seed0 --resume
```

The runner automatically loads the recovery directory referenced by `latest.json`
and continues at the next iteration. It restores all online/target networks,
Adam states, persistent replay, critic target history, counters, random-number
states (including workers), and recovery/policy scheduling. Fresh regret batches
and temporary caches are rebuilt as they are during uninterrupted training.

Keep the whole run directory: `manifest.json`, `latest.json`, and the latest
`state_*` directory with all its shards. Shards are verified before loading.
Use the same source, configuration, Python/dependency versions, seed, worker
count, thread count and scheduling options. The total iteration limit and the
additional active-time stopping budget may change. If the iteration target has
already been reached, resume performs no further work.

`policy_*.pkl` files are inference exports; they do not contain the replay and
optimizer state required for full training continuation. Every policy export
also produces a full recovery snapshot, subject to latest-only recovery retention.

## Verify and run

```bash
python -m pytest -q
python -m hunl_escher.train --smoke --iterations 2 --output outputs/smoke
python -m hunl_escher.train --smoke --iterations 3 --output outputs/smoke --resume
RUN_RAY_TESTS=1 python -m pytest -q -m ray
```

Smoke reduces replay, minibatch and optimiser budgets; it is not evidence of
playing strength. Tests exercise real OpenSpiel and PyTorch. Ray tests start
real local worker processes and are opt-in.

The inherited learning budget is in
[`hunl_escher/data/baseline.json`](hunl_escher/data/baseline.json).
An explicit training invocation using the original eight-worker arrangement is:

```bash
python -m hunl_escher.train --iterations 100 --workers 8 --threads 8 \
  --policy-seconds 21600 --recovery-seconds 21600 \
  --seed 0 --output outputs/baseline-seed0
```

This is a substantial workload: 10,000 trajectories **per player per iteration**,
large replay buffers, and 20,000 policy updates per policy extraction. Check memory
and throughput on the intended training machine before choosing a long run.
The command uses the current machine and does not submit any cloud jobs.

Automatic recovery checks run every **21,600 wall-clock seconds (six hours)**,
on a fixed grid from run start. A check skips saving if a successful recovery
checkpoint was completed less than **3,600 seconds (one hour)** ago. This includes
recovery snapshots saved alongside policy fits. At exactly one hour, saving is
eligible again. A skipped check advances to the next six-hour slot; it does not
retry when the one-hour window expires. For example, a save at 5.5 hours suppresses
the six-hour check, with the next check at 12 hours.

Checks run after completed iterations, so long iterations can delay them.
Downtime counts as wall time; missed slots cause at most one check on resumption.
The grid, last successful save time and skipped checks survive restart. A skipped
check updates only the small latest-pointer metadata, without rewriting replay.
Policy fitting remains every **21,600 active learner seconds**, excluding policy
fitting, persistence and downtime. Policy-triggered, explicit iteration and final
saves remain unconditional.

`--checkpoint-every N` adds recovery-only saves every N iterations (default 0).
`--policy-every N` adds policy fits every N iterations (production default 0;
smoke default 1). Set `--policy-every 0` for time-only policy scheduling in smoke.
`--recovery-seconds 0` disables timed recovery; `--checkpoint-seconds` is an alias
for `--recovery-seconds`. Policy fits also save full recovery state, including the
selected policy and matching optimizer. The final requested iteration always
fits a policy and saves recovery state. Both schedule clocks survive resume;
recovery-only saves never fit a policy. No background timer interrupts learning.

`--resume` checks
the source fingerprint, runtime, seed, configuration and worker arrangement;
`--iterations` is the desired **total**, not additional iterations. Use trusted
checkpoint files only; their PyTorch/pickle metadata is not an untrusted format.
Only the newest recovery checkpoint is retained. After a new save passes checksum
verification and `latest.json` is updated, all older recovery checkpoints in that
run directory are deleted. Failed saves preserve the previous recovery checkpoint.
Playable `policy_*.pkl` files and metrics are retained separately. Allow room for
the old and new recovery checkpoints during saving. Cloud orchestration remains
future work.

Both Hold'em implementations use 750 regret updates/player, replay-scaled
250–2,500 critic updates and 100–2,000 calibration updates, regret target caching,
and gradient norm clipping at 10. Historical policy reservoirs hold eight million
rows for no-limit and four million for fixed-limit Hold'em.
Policy fitting uses a 5% grouped holdout to select within one 20,000-update fit.
See the [shared training specification](docs/TRAINING_ALIGNMENT.md) for the exact
settings and deliberate game-size differences. These changes require a fresh
training run; previously saved policies remain usable for inference.

## Play and verify the API adapters

```bash
python -m hunl_escher.play --opponent offline --hands 100 --output outputs/offline.jsonl
python -m hunl_escher.play --opponent slumbot --hands 10 --output outputs/slumbot.jsonl
```

The first command makes no network requests. The second plays anonymously with
check/call. Add `--agent checkpoint --checkpoint PATH` to use a saved policy.
For GTO Wizard, set `GTO_WIZARD_API_KEY` securely and use `--opponent gtow`.
Install the `api` extra for the CA-bundle fallback. See the [API guide](docs/API_INTERFACE.md)
for exact units, resumption limits, logs and credential handling.

## Continue P8 for another 24 hours

See the [continuation experiment protocol](docs/CONTINUATION_EXPERIMENT.md) for
full-state recovery, six-hour P14/P20/P26/P32 policies, final reload verification,
five local head-to-head comparisons and a final-policy-only Slumbot benchmark.
The training and Slumbot launchers are separate: the small evaluator can be
started only after verified P32 publication, avoiding an idle paid VM.
Launchers require `--execute` to create cloud resources.

## Layout

| Directory | Purpose |
|---|---|
| `hunl_escher/` | Game, four-street encoder, configuration, CLI and checkpoints |
| `unbiased_escher/` | UCV estimator, structured learners, compact replay, parallel collection |
| `adaptive_escher/` | Persistent frozen-target critic and target cache |
| `vr_deep_cfr/` | Inherited neural cumulative-regret and replay foundations |
| `tests/` | HUNL rules, information boundaries, cache equivalence, resume and actors |
| `docs/` | Baseline evidence, provenance and next implementation steps |

No old FHP experiment runners, results, checkpoints, cloud launchers, evaluation
suite or Git history were copied. The original FHP repository is untouched.

### HUNL P128 external benchmarks

Two separate Google Batch jobs evaluate the verified P128 policy against Slumbot
(20,000 scored hands, no pilot) and GTO Wizard (8,000 total scored
hands, no pilot). See [P128 external benchmarks](docs/P128_EXTERNAL_BENCHMARKS.md)
for the fixed policy identity, timeout safeguards, launch and analysis-only download commands.

### Continue HUNL P128 to P152 on Google Batch

Resume the verified P128 full recovery for 24 additional active hours with the
unchanged corrected trainer. Export P134/P140/P146/P152 and then evaluate P152
against P128 plus all four adjacent comparisons. Use eight workers/eight Torch
threads on `c4-highmem-16`; no external opponents are included. See the
[P128 continuation protocol](docs/P128_PLUS24_BATCH.md) for preparation, submission
and analysis-only download commands.

### Continue HUNL P152 to P176 on Google Batch

Resume the verified P152 full recovery for 24 additional active hours with the
corrected average-policy group sampler. Export P158/P164/P170/P176 and evaluate
P176 against P152 plus all four adjacent comparisons. The archived trainer,
eight workers/eight Torch threads and `c4-highmem-16` resources remain unchanged.
No external opponents are evaluated. See the [P152 continuation protocol](docs/P152_PLUS24_BATCH.md)
for preparation, submission and analysis-only downloads.

### Continue HUNL P176 to P200 on Google Batch

Resume the verified P176 full recovery for 24 additional active hours with the
corrected average-policy group sampler. Export P182/P188/P194/P200 and evaluate
P200 against P176 plus all four adjacent comparisons. Keep the archived trainer,
eight workers/eight Torch threads and `c4-highmem-16` resources unchanged.
No external opponents are evaluated. See the [P176 continuation protocol](docs/P176_PLUS24_BATCH.md)
for preparation, submission and analysis-only downloads.


### HUNL P200: Slumbot benchmark and continuation to P224

Two independent Google Batch jobs use the verified P200 policy at iteration 9844.
The [private Slumbot benchmark](docs/P200_SLUMBOT_BATCH.md) scores 8,000 hands with
no pilot, retaining partial results on failure. The
[P200 continuation](docs/P200_PLUS24_BATCH.md) adds 24 active hours, exports
P206/P212/P218/P224 and runs the primary P224-vs-P200 comparison plus four adjacent
comparisons. Training retains the corrected policy grouping, archived trainer,
eight workers/eight Torch threads and `c4-highmem-16`. Both jobs run autonomously
on GCP; preparation alone submits neither job.

### Continue HUNL P224 to P296 on Google Batch

The [72-hour continuation](docs/P224_PLUS72_BATCH.md) resumes the verified P224
full state and unchanged corrected trainer. It exports twelve six-hour checkpoints
P230 through P296, then evaluates P296 vs P224 and all twelve adjacent pairs.
The larger secondary family uses 99.667% intervals. Resources remain
`c4-highmem-16` with eight collection workers/eight Torch threads; limits are
90 hours for training orchestration, 12 hours for evaluation and 104 hours for the
Batch task. No external benchmark or chat automation is involved.


### Continue HUNL P296 to P368 on Google Batch

The [next 72-hour continuation](docs/P296_PLUS72_BATCH.md) resumes verified P296
at iteration 14065 with the same corrected archived trainer and full learning
state. It exports P302/P308/P314/P320/P326/P332/P338/P344/P350/P356/P362/P368,
then runs P368 vs P296 and all twelve adjacent comparisons. VM resources,
checkpoint cadence and evaluation design match the P224-to-P296 experiment.
No external benchmark or chat automation is included.


### HUNL P368 against Slumbot

The [private P368 Slumbot benchmark](docs/P368_SLUMBOT_BATCH.md) evaluates the
verified P368 policy at iteration 17331 in a separate Google Batch job. It plays
8,000 hands with no pilot, using the same bounded single-client implementation
as P200. Results include raw bb/100 and a 95% confidence interval. Resources are
`c4-standard-2`, one Torch thread, and a 26-hour task limit with zero retries.
Preparation is offline; submission is explicit. No training or chat automation
is involved.

The [corrected 60-second parallel Slumbot experiment](docs/P368_PARALLEL_SLUMBOT_BATCH.md)
evaluates P368 plus advanced search over 8,000 hands using four search workers
on one `c4-standard-16` in Praxis/us-central1. One shared HTTP coordinator
serializes requests across the four private sessions; reports preserve exact
hand accounting and per-decision timings.

The [compiled parallel-solver Slumbot experiment](docs/P368_COMPILED_SLUMBOT_BATCH.md)
plays 4,000 private hands with the unchanged solver and configuration from the
completed P368 parallel-search comparison. Three sessions run concurrently on
one `c4-standard-24`, sharing its 24 vCPUs while retaining 16 native search threads
per session and 60-second decisions. Reports record CPU usage and search work;
equal search throughput to the larger reference machine has not been established.
All hands belong to the main sample; one shared coordinator paces HTTP requests.
Its benchmark/task caps are 24/26 hours, with no retries or automatic launch.

The separate [P368 advanced-search Slumbot experiment](docs/P368_ADVANCED_SLUMBOT_BATCH.md)
plays 8,000 private hands with no pilot using the same frozen P368 plus advanced
turn/river search. At a 30-second cooperative decision deadline it falls back to
P368 and continues playing; a measured decision reaching 45 seconds stops the
benchmark before its action is sent. Existing search maturity gates are preserved.
It records mean, median, minimum and maximum decision times and explicitly
models opponent bets outside the policy menu while retaining their exact amounts
in the game history. A single session
on `c4-standard-4` has a 96-hour evaluation budget and 100-hour Batch hard stop.
Reports include raw bb/100 with a 95% interval, search usage, off-menu likelihood
diagnostics and latency. Preparation and tests make no live poker API calls.

### HUNL P368 with advanced search against GTO Wizard

The [GTO Wizard search benchmark](docs/p368_advanced_gtow.md) plays 8,000 fresh
hands with no pilot using the corrected 60-second advanced-search configuration.
Four isolated hand/search workers play 2,000 hands each on one `c4-standard-16`.
HTTP starts are globally paced at 0.5 seconds, with at most four requests in flight
and one per worker. It reuses the validated GTO action adapter, reserves time for
search finalization, and supervises each decision from a separate process with a 75-second watchdog.
It reports per-hand AIVAT and raw bb/100, uncertainty, search acceptance/fallbacks
and decision timings. One Batch task runs in Praxis/us-central1;
the existing GTO secret remains in its explicitly configured Secret Manager
project. Preparation is offline, and submission is explicit. Use a fresh revision-2
parallel bundle; previous serial launch plans are rejected. The provisional
12–24-hour runtime estimate does not replace the 96-hour benchmark/100-hour task caps.

### Test balanced flop search with the combined P368 solver

The [amended twelve-hour experiment](docs/p368_sweep_isolation.md), retaining
the job name `hunl-p368-sweep-isolation-20261218`, adds tested balanced flop
search to a control with P368, advanced search, the compiled throughput-optimised
parallel solver and river sweeps. Both agents use identical live turn/river
search. One `c4-standard-24` runs two twelve-thread matches with 60-second
decisions and fresh seat-swapped duplicate pairs, with no pilot. The twelve-hour
play clock starts after setup and worker initialisation; shutdown, summary and
publication follow. Revision 2 rejects older prepared plans. Preparation is
offline and submission is explicit.
