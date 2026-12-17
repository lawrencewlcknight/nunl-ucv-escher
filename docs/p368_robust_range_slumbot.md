# P368: conservative opponent ranges against Slumbot

This private randomized study tests whether a less confident interpretation of
Slumbot's previous actions improves the existing compiled P368 search agent.
It does not train or alter P368. Both arms retain the same compiled turn/river
solver, betting tree, private-card blockers, search initialization, 65,536-round
ceiling and fallback rules. Preflop/flop actions remain P368.

The candidate transforms the entire legal-action probability row before the
existing off-menu raise interpolation:

\[
q(a\mid h,H)=0.98\frac{p_{P368}(a\mid h,H)^{2/3}}
 {\sum_{b\in A(H)}p_{P368}(b\mid h,H)^{2/3}}+\frac{0.02}{|A(H)|}.
\]

Temperature 1.5 and uniform smoothing 0.02 are fixed experimental parameters,
not calibrated optima. Only the opponent-action likelihood model changes.
Our own committed action probabilities remain unsmoothed and immutable; public
bet amounts are exact. Broader ranges can also lose useful information, so an
improvement is a hypothesis rather than an expected guarantee.

| Setting | Fixed design |
|---|---|
| Run | `hunl-p368-robust-range-slumbot-20261217` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Machine | One `c4-standard-24`, 24 vCPUs, 84,000 MiB allocation, 100 GB disk |
| Concurrency | Two sessions, 12 cooperating native solver threads each; Torch/BLAS single-threaded |
| Sample | 4,000 total hands; 2,000 per arm; no pilot |
| Assignment | Preassigned balanced shuffled blocks of 20 within each session, 10 hands per arm; assignment reserved before requesting each deal |
| Decision budget | 60 seconds including range inference/search/finalization; independent 75-second watchdog rejects unsent late actions and stops all sessions |
| Task cap | 57,600 seconds (16 hours), including bootstrap, dependency installation, source/checkpoint verification, compilation, preflight, play and publication |
| Preflight | Up to 900 seconds; must pass before any Slumbot HTTP play |
| Publication reserve | Last 900 seconds of the task |
| HTTP | One request in flight globally, minimum 0.5-second request spacing, no automatic game-request retries |
| Policy | Frozen P368, SHA256 `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98` |

Expected runtime is approximately **12–16 hours after the worker starts**, plus
queueing/provisioning. This is an unvalidated planning estimate. The inclusive
16-hour cap can leave fewer than 4,000 completed hands. There are no automatic
retries, replacement hands, extensions, public leaderboard registration or chat
monitors. Batch releases its worker resources on termination.

## Verification and interpretation

The shared solver/interface source files are pinned to the current baseline;
the complete new source archive is hash-bound in the prepared bundle. This is
not an exact replay of a historical hardware configuration: both current arms
use 12 native threads. Old experiment prefixes and P368 source objects are
protected from overwrite. Input object generations and manifest/policy hashes
are verified before use.

Preflight checks the native backend and the range update calculations, including
blockers, off-menu likelihoods, normalization and unchanged own-action
commitments. It uses recorded public histories from the earlier river diagnostic
and simulated known policies. These are engineering diagnostics, not calibrated
Slumbot action-history data and not excluded pilot hands. No Slumbot sessions
start if preflight fails or its workers cannot be confirmed stopped. Candidate
parameters remain fixed for the entire study; no cross-hand model learning is
introduced.

The primary outcome is candidate minus control **raw bb/100**, with uncertainty
respecting the balanced randomization blocks within each session. The server's
deals are not assumed paired. The report also gives each arm's absolute score,
completed counts, range concentration, timing (mean/median/min/max and tail
quantiles), solver work and fallback frequency. All completed hands, including
fallbacks, contribute to raw scores; incomplete blocks and unresolved hands are
identified separately. An interrupted sample is descriptive because treatment
can affect hand durations and thus which hands finish before a wall-clock stop.
The block bootstrap assumes independent or weakly dependent blocks within each
session; it does not protect against arbitrary opponent adaptation across hands.

The earlier planning variance suggested a difference interval around
**±124 bb/100** at 2,000 hands per arm. This is only an approximate planning
calculation: the sample may be inconclusive for moderate strength improvements.
Improved range diagnostics alone would not demonstrate improved playing
strength, and the earlier sensitivity diagnostic did not prove that wrong
Slumbot ranges caused a loss. Historical results are not pooled.

## Prepare and explicitly submit

Preparation is offline and standard-library-only. Run from the HUNL repository:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_robust_range_slumbot.py \
  --run-name hunl-p368-robust-range-slumbot-20261217 \
  --output outputs/cloud-hunl-p368-robust-range-slumbot-20261217
```

After reviewing the prepared `launch.json`, submit it explicitly:

```bash
python3 -S tools/launch_robust_range_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-robust-range-slumbot-20261217
```

Submission revalidates the plan, source archive, job and shell script; checks
for an existing Batch job and nonempty destination; stages generation-pinned
inputs with create-only uploads; and submits one task. Existing bundles cannot
be overwritten. A second attempt requires diagnosis and an explicit new run
name rather than automatic restart.

## Analytical files

`launch.json` contains the exact `download_files` allowlist. It includes the
report, design, per-hand outcomes and assignment blocks, decision timings,
per-arm diagnostics, summaries, source verification and engineering preflight.
The private token-free action journal is separately published for audit, but is
not included in the default analysis download. Weights, archives, model states,
build products and runtime logs are excluded from the analysis allowlist.

The cloud worker writes reports before the final cloud status marker. Missing
worker shutdown confirmation or final publication failure cannot be reported as
successful completion. Partial results remain distinguishable from a complete
4,000-hand study.
Individual storage operations have a 90-second total transfer budget. The HTTP
client's 180-second timeout applies to socket operations; the independent Batch
hard stop remains the final bound if a provider response stalls during cleanup.
