# P368 combined search plus balanced flop against Slumbot

`hunl-p368-combined-flop-slumbot-20261218` copies the combined-Slumbot
benchmark and replaces its playing agent with `CombinedBalancedFlopPolicy`.
This is the candidate configured for revision 2 of
`hunl-p368-sweep-isolation-20261218`: frozen P368, advanced search, the compiled
parallel throughput-optimised solver, coordinated river sweeps, and balanced
flop search. The new job has its own output prefix and preserves earlier runs.

| Setting | Configuration |
| --- | --- |
| Main sample | 4,000 fresh Slumbot hands; no pilot |
| Sessions | Four private anonymous sessions, with a shared dynamic hand queue |
| Hardware | One `c4-standard-48`; 48 vCPUs, 180,000 MiB requested RAM |
| Location | `praxis-citron-391817`, `us-central1` |
| Per-session resources | 12 dedicated vCPUs; 10 rollout workers share that CPU set |
| Decision allowance | 60 seconds including finalisation and fallback |
| Independent malfunction guard | 75 seconds; an unsent late action is rejected |
| Preflop | Frozen P368 |
| Flop | Tested balanced search, with support/stability admission and P368 fallback |
| Turn/river | Identical combined solver settings to the new head-to-head candidate |
| Turn updates | Complete coordinated 48-public-card sweeps; minimum 64 complete rounds |
| Late iteration ceiling | 1,048,576 |
| HTTP | One request in flight globally, paced at least 0.5 seconds apart |
| Retries / replacement hands | None |

The benchmark retains the original exact native-action adapter, immutable
played-action likelihoods, private sessions, request pacing and hand accounting.
The coordinator reserves a unique global hand ordinal before issuing each
new-hand request. Failed or ambiguous attempts are never silently replaced.
An unresolved provider outcome stops all sessions and remains visible in the
report. Nothing is registered on the public leaderboard.

## Candidate and resource handling

The candidate reuses the balanced-flop implementation from the local
head-to-head experiment. It uses potential-aware private-hand buckets,
stratified private deals, paired continuation samples and branch-specific
support, effective-sample-size and strategy-stability checks. A rejected flop
strategy falls back to P368. Turn and river use the existing combined engine,
including its resident buffers, persistent native team and atomic full sweeps.

Flop continuation estimates use four policies: P368 and fold-, call- and
raise-biased variants. They do not call nested combined turn/river search, so
they approximate the actual continuation agent. No network is retrained.
The referenced combined-plus-flop head-to-head bundle is an implementation
reference, not a claim of a completed or successful playing-strength result.

Each of the four session processes owns a disjoint 12-vCPU allocation. Its ten
rollout subprocesses inherit that allocation; flop rollout generation and
late-street native solving occur during different decisions. Torch and BLAS
stay single-threaded. The process pools and both native kernels initialise
before live play. Session processes can spawn children, and shutdown checks
cover the entire owned process group, including interrupted rollout work.

Source and checkpoint hashes, native numerical checks, continuation-estimator
checks, and concurrent real-position qualification must pass before any
Slumbot request. Qualification checks actual flop deployment, valid late
search, action/likelihood consistency, deadlines and descendant cleanup.
Historical throughput remains diagnostic only; no speed threshold is added.

Preflight revision 2 compares normalized P368 reference probabilities with
the unchanged played probabilities. This prevents float32 normalization noise
from rejecting a valid fallback; the comparison tolerance remains `1e-8`.
It is a checker correction only. Earlier prepared bundles must be refreshed
before submission with this launcher.

## Duration and outputs

The original limits remain: setup must finish within three hours of task start;
live play has an 18-hour cap after workers are ready; the entire Batch task has
a 21-hour cap with 15 minutes reserved for final publication. The earlier bound
always applies. There are no automatic extensions or task retries.

Adding flop search can increase time per hand. The old combined-Slumbot
9–11-hour play estimate does not establish the duration of this new candidate.
If 4,000 hands do not finish within the existing limits, the report labels the
sample incomplete and retains all completed hands and unresolved attempts.

The result is raw winnings in big blinds and bb/100, with a hand-level 95%
interval. Historical Slumbot runs are separate, unpaired comparisons with an
unverified opponent version. The analysis does not pool them automatically.
Decision records include mean, median, minimum, maximum and tail latency,
fallbacks, street-specific search diagnostics, branch support/stability,
rollout uncertainty, complete learning rounds and CPU measurements. Reported
rollout-child CPU is distinguished from parent CPU; cancelled or unreported
child work is not treated as zero measured work.

The analytical download allowlist contains reports, per-hand results, timing,
provenance and qualification records. It excludes model files, source archives,
system logs and full action journals. Token-free action journals remain in
private Cloud Storage for separate audit. Batch releases its worker when the
task exits; no chat automation is created.

## Prepare and submit

Preparation uses only the Python standard library and never starts paid work:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_combined_flop_slumbot.py \
  --run-name hunl-p368-combined-flop-slumbot-20261218-r2 \
  --output outputs/cloud-hunl-p368-combined-flop-slumbot-20261218-r2
```

Once the bundle exists, submit it with:

```bash
python3 -S tools/launch_combined_flop_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-combined-flop-slumbot-20261218-r2
```

The launcher refuses an existing job, occupied output prefix or modified prepared
bundle. Prior benchmark prefixes and the P368 source remain protected.
