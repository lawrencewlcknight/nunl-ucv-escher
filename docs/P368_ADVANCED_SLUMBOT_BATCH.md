# P368 advanced search against Slumbot

This independent Google Cloud Batch benchmark plays the frozen P368 average
policy with advanced search against Slumbot, a 30-second cooperative P368
fallback deadline and a 45-second measured decision stop threshold. Preflop and
flop use the frozen blueprint; turn and river can use search when its existing
iteration, board-coverage and river-certificate checks permit it. Preparation
does not train, refit, call the live poker API, upload a bundle or launch paid
compute. No chat monitor or recurring automation is created.

| Setting | Fixed value |
|---|---|
| Run name | `hunl-p368-advanced-slumbot-20261209` |
| Confirmation / total fresh-hand cap | 8,000 / 8,000 |
| Pilot / separate live smoke | None |
| Session | One private, anonymous, serial session; no leaderboard login |
| Search | Existing advanced-search settings, with `max_decision_seconds=30` |
| Cooperative P368 fallback / experiment stop threshold | 30 seconds / 45 seconds |
| Finish reserve after fallback deadline | 15 seconds |
| Search seed | `20261206` |
| Run seed / main-phase action seed | `3687901` / `3687902`, preserving the existing phase offset |
| Worker | `c4-standard-4`, four vCPUs, one benchmark worker and one Torch thread |
| Requested task memory / disk | 14,000 MiB / 50 GB |
| Provisioning / automatic retries | Standard, non-Spot / zero |
| Benchmark / Batch task cap | 96 / 100 hours |
| Final publication reserve | 900 seconds within the task cap |
| Publication interval | 120 seconds, plus mandatory final publication |

The 8,000-hand ceiling is the requested experimental budget, not a verified
Slumbot daily quota. Every fresh-hand attempt consumes a slot before its POST.
An ambiguous outcome stops play and is reported rather than replaced. There is
no automatic resume or retry of a live game action. Completed terminal hands,
including folds, all contribute to the result; play does not stop based on the
score. The inherited client uses a 180-second request timeout and at least
0.5-second spacing between requests, capped further by the benchmark deadline.

A previous search run with the original 60-second search allowance measured
about 22.4 seconds per hand. At that rate, 8,000 hands require about 50 CPU hours
before HTTP time. The new 30-second internal allowance has not been measured at
scale, and its runtime need not halve. The 96-hour benchmark allowance remains
unchanged; it does not guarantee completion. Setup
time counts against the 100-hour Batch cap, and the worker reduces its available
benchmark time when needed to keep the 900-second publication reserve.

The timer starts at `Agent.choose`, before public-belief and private-hand range
updates. It includes search, committing the strategy used for later range
updates and sampling the final action. HTTP requests, server thinking time and
report/journal writes are excluded. The internal deadline is 30 seconds from
that same start. If it is reached, the policy discards the unfinished search and
commits the frozen P368 fallback for that decision; play continues after the
fallback action is returned. The remaining 15 seconds allow the solver to
unwind, commit the consistent fallback and sample its action. These are
cooperative deadlines in Python/NumPy, not hard real-time interruption: a native
operation can return after the deadline. If the measured full decision reaches
45 seconds, the runner records a limit breach and stops the entire benchmark
before sending the action POST. Such a hand remains explicitly unresolved; it
is never silently dropped or replaced.

## Policy and opponent-history handling

Source: `gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p296-plus72-batch-20261201`.

- P368 iteration: **17331**.
- Policy SHA-256: `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`.
- Completed continuation manifest SHA-256: `541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
- Corrected average-policy sampler: `objective_mass`, seed `[20261115, 17331]`.

The cloud worker downloads only `continuation.json`, `P368.json` and `P368.pkl`
into its private input directory. Existing verification checks the artifact
hashes, completed training/reload state, iteration and corrected grouping before
play. The local preparation bundle contains source code, never policy weights.

Slumbot can choose a raise outside the blueprint action menu. The adapter retains
the exact native bet amount and public history. For opponent range conditioning,
it interpolates frozen-P368 action likelihoods between neighboring legal raises
on the `log1p(raise increment / pot)` scale, clamping beyond menu endpoints. This
is an explicit opponent-model approximation, not evidence about Slumbot's actual
private-hand distribution. It does not round the observed game state or change
the core search algorithm. Our own past actions retain the strategy committed
at the decision, including a blueprint fallback.

## Report and interpretation

The primary result is raw winnings in big blinds per 100 hands, with a two-sided
95% confidence interval and total winnings. The hand is the statistical unit;
these server deals are not paired, duplicated or seat-swapped matches. Eight
thousand hands is a fixed sample budget, not a guarantee of significance.

`benchmark/design.json` records policy identity, complete search configuration,
seeds, sample design, session privacy and the off-menu model. `benchmark/report.json`
records completion status, completed pilot and confirmation counts, reserved
fresh-hand attempts, any unresolved outcome, score/interval and search diagnostics.
Attempt reservation is written before the POST, with the unresolved flag set
until the hand completes; reports also refresh after each completed hand.

Search diagnostics record decisions by street, searched versus fallback decisions,
iterations, nodes, board coverage, rejection/stop reasons, policy change and search
time when emitted by the existing solver. The main `search_diagnostics` includes
all attempted decisions, including an unresolved final hand; the separate
`completed_search_diagnostics` includes completed hands only. Check the reported
`search_diagnostics_scope` when interpreting those totals. Compact
`benchmark/hand_results.jsonl` records each completed hand's return, elapsed time,
decision-latency summary and search diagnostics, allowing score and search usage
to be checked without
downloading the detailed action audit.

Full decision latency is reported in `decision_timing`: count, mean, median,
minimum and maximum seconds, plus the number reaching the 45-second stop threshold and
separate counts of returned and failed decisions.
Here median means the middle observed decision time (the average of the two
middle times for an even sample). It includes failed or interrupted decision
attempts, including those in an unresolved final hand. The separate
`completed_decision_timing` describes decisions in completed hands only.
Empty samples have count zero and null time statistics, not misleading zeros.
`benchmark/decision_times.jsonl` records each individual duration, street,
outcome, limit-breach flag, decision ordinal and hand identifiers, so these
summaries can be independently checked. This small timing file is part of the
analysis allowlist and is published alongside the score reports.

Compare any result with historical P368 Slumbot performance descriptively. The
historical hands are unpaired and the opponent/server version is unverified.
A difference in point estimates is not paired causal proof that advanced search
improved P368, and performance against Slumbot is not an exploitability measure.
Partial samples and unresolved outcomes must stay labelled; their reported
intervals cannot remove bias from missing outcomes.

## Failure handling and retention

The worker snapshots only the explicit analysis files plus
`benchmark/hands.jsonl`, which remains a private cloud audit journal. It captures
status before reports, copies complete journal lines only, uploads the report
snapshot first, and publishes `cloud_status.json` last. This avoids a newer
completion marker being paired with older reports. Logs, source archives and
weights are outside the analysis allowlist. The bootstrap retains its separate
startup log and exit code in the private cloud prefix.

Ordinary failures and SIGTERM unwind the benchmark journal and attempt mandatory
final publication. Storage copies use bounded, idempotent retries; the publisher
join is bounded, and SIGTERM allows at most 900 seconds for worker finalization.
The bootstrap forwards termination to the Python worker and waits for it before
uploading exit logs. A failure before live play leaves an explicit zero-play
report once the worker has initialized. Bootstrap failure before Python starts,
host loss, hard termination or unavailable storage can prevent final publication;
the most recent completed snapshot is then the available evidence. A missing
report or absent final completion status never means a completed evaluation.

Batch releases worker resources at completion or the task limit. Reports and
the audit journal remain in Cloud Storage; no automatic task rerun is configured.

## Prepare, review, and submit once

Prepare locally, without paid work or remote writes:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_advanced_slumbot.py \
  --run-name hunl-p368-advanced-slumbot-20261209 \
  --output outputs/cloud-hunl-p368-advanced-slumbot-20261209
```

Review `launch.json`, `job.json` and `run.sh` in that directory. The plan fixes the
entire search configuration, 30-second fallback deadline, 45-second decision
stop threshold, 8,000-attempt cap,
zero pilot, source hashes,
runtime resources and download allowlist. Its source archive and job hashes are
recorded, and a plan hash protects the remaining metadata. Runtime revision 3
encodes these revised deadlines; older prepared bundles are rejected and must
be recreated before submission. Preparation requires a new local directory.
Changing a local bundle does not alter an already submitted Batch job.

Only the following separate command uploads and submits the paid job:

```bash
python3 tools/launch_advanced_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-advanced-slumbot-20261209
```

Submission reconstructs and checks the exact job and shell script, verifies the
remote P368 manifest, rejects an existing Batch job name, and checks that the
output prefix is empty. Conditional object creation reserves `launch.json`
before source/job upload so another launch cannot overwrite the run. If submission
is interrupted, inspect that job and launch record before any retry. Choose a
new name only for an intentionally separate experiment.

## Download analysis only

Download the small status, verification, design and score files:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
RUN="hunl-p368-advanced-slumbot-20261209"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hunl/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/benchmark"
gcloud storage cp "$PREFIX/cloud_status.json" "$PREFIX/source_verification.json" \
  "$DEST/" --project=clever-overview-399515
gcloud storage cp "$PREFIX/benchmark/design.json" "$PREFIX/benchmark/report.json" \
  "$DEST/benchmark/" --project=clever-overview-399515
```

The compact per-hand and per-decision analysis files are in the same allowlist:

```bash
gcloud storage cp "$PREFIX/benchmark/hand_results.jsonl" \
  "$PREFIX/benchmark/decision_times.jsonl" \
  "$DEST/benchmark/" --project=clever-overview-399515
```

`source_verification.json` can be absent if policy setup failed, and the compact
hand file can be absent before the first completed hand; the timing file can be
absent before the first decision attempt. These commands exclude
models, source bundles, logs and the larger private `hands.jsonl` audit journal.
Do not recursively download the run prefix for routine analysis. Offline tests
exercise the resource/seed/hand contract, tamper rejection, duplicate prevention,
prefix reservation, graceful termination and final publication; they play no live
Slumbot hands.
