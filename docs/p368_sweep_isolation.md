# P368 combined search with and without balanced flop search

This amended Google Batch experiment tests whether balanced flop search improves
our combined late-street agent. It retains the requested job name
`hunl-p368-sweep-isolation-20261218`, but **runtime revision 2 replaces the
unlaunched river-sweep isolation design**. It runs twelve hours of scored
head-to-head play on one `c4-standard-24` in `praxis-citron-391817`, `us-central1`.

| Setting | Candidate: `balanced_flop` | Control: `combined` |
| --- | --- | --- |
| Blueprint | Frozen, checksum-verified P368 | Same |
| Policy | `CombinedBalancedFlopPolicy` | `CombinedSearchPolicy` |
| Preflop | P368 without search | Same |
| Flop | Tested balanced flop search, with conservative P368 fallback | P368 without search |
| Turn and river | Advanced search + compiled parallel solver + throughput optimisations + river sweep | Identical engine and settings |
| Turn update | 48 public river candidates evaluated against one frozen strategy profile | Same |
| Decision allowance | 60 seconds including finalisation | Same |
| Malfunction watchdog | 75 seconds; does not extend the playing allowance | Same |
| Late iteration ceiling | 1,048,576 | Same |
| Minimum turn updates | 64 complete sweeps plus existing board-coverage requirements | Same |
| Averaging delay / blueprint prior | 16 / 64 | Same |
| Native memory cap | 16 GiB per match | Same |
| Pilot | None | None |

Both agents use `CombinedRangeSearch`, with resident learning tables, a persistent
native worker team, work-dependent task granularity, coalesced dispatch and
buffer switching. They share the live late-street betting tree, immutable past
action likelihoods, range handling and fallback logic. Each turn sweep applies
the existing private-card conflict masks and chance correction; a legal river
has conditional weight `1/44` for a fixed pair of private holdings. Interrupted
sweeps contribute no partial learning update.

The candidate reuses the tested balanced-flop procedure: parallel continuation
generation, stratified private-hand samples, paired rollouts with common random
numbers, 16 potential-aware hand buckets, and branch-specific support,
effective-sample-size and strategy-stability admission. Poorly supported or
unstable flop strategies retain P368. These checks do not establish convergence.

**Continuation approximation:** flop values still use four continuation choices:
P368 plus fold-, call- and raise-biased policies. They do not run nested combined turn/river searches.
Consequently, they approximate the actual late-street agent; this experiment
tests the existing balanced-flop addition, not a newly trained continuation model.
No network is retrained, and neither agent calls an external poker service.

## Resource allocation and the twelve-hour clock

The allocation is fixed at **two concurrent matches with twelve native threads
per match**. The candidate also has ten persistent rollout worker processes per
match, sharing that match's disjoint CPU set. Rollout generation is used on flop;
late-street native solving takes place on later decisions. This preserves the
balanced-flop allocation already tested on a 24-vCPU VM. Torch and BLAS remain
single-threaded. Child-process CPU measurements are reported separately and
included where available; parent RSS alone is not total process-tree memory.

Before scoring, bounded engineering qualification checks the combined backend,
flop solver and continuation calculations, decision admission, deadlines and
worker cleanup under the fixed allocation. It uses predetermined positions,
not pilot hands or poker winnings to select a configuration. A failed gate
prevents scored play.

The play clock starts after verification, compilation, qualification and all
match workers and rollout pools are ready. Persistent workers receive whole
duplicate pairs from a shared queue. At 43,200 seconds the runner stops assigning
hands, cancels in-flight play, verifies shutdown of match workers and rollout
descendants, summarises results and publishes analytics. There is no completion
extension or automatic retry.

| Phase | Maximum |
| --- | --- |
| Bootstrap, input verification and engineering qualification | Three hours |
| Qualification, within setup | 45 minutes |
| Match-worker initialisation, before play | 30 minutes |
| Scored play | Twelve hours |
| Shutdown, summary and final publication reserve | 30 minutes |
| Batch task hard limit | Sixteen hours |

Setup cannot consume the requested play allowance: expired setup fails before
play begins. Queue and VM provisioning time are additional. Google Batch releases
the worker after exit; results remain in Cloud Storage. There is no automatic
extension or chat monitor.

## Analysis

Seed `20261223` defines fresh deals. Each duplicate pair uses the same deal twice,
swapping seats. Positive scores mean the balanced-flop candidate won against the
combined control. Every completed pair contributes to candidate winnings in
bb/100 and a pair-level 95% Student interval. There is no pilot, fixed hand target
or pooling with historical results. Partial pairs are excluded from the paired
score and retained in accounting and decision diagnostics.

Reports cover completed and unfinished work; decision latency and fallbacks;
full late-street learning updates; public-card evaluations; native work and CPU
use; and flop branch support, strategy stability, rollout uncertainty, rollout
worker CPU use and deployment rates. Because time determines sample size and
can preferentially leave slower pairs unfinished, the achieved-sample interval
is descriptive rather than fixed-sample confirmation of improvement.

## Prepare and submit

The first run stopped before scoring because qualification compared raw
float32 blueprint probabilities with the control's normalized probabilities.
The largest difference was `5.961343452209888e-8`; normalizing the reference
made every control flop row match exactly. Preflight revision 3 normalizes the
reference using the playing agent's existing normalization, while retaining
the `1e-8` comparison tolerance and every other gate. The playing algorithms,
hardware and time budgets are unchanged. The retry uses a separate job and
output prefix; the failed run remains available for audit.

Preparation is offline and uses only the Python standard library. An older
prepared directory must first be preserved under a different name; the launcher
never overwrites existing bundles. Revision 1 plans cannot be submitted with the
amended launcher.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_sweep_isolation.py \
  --run-name hunl-p368-sweep-isolation-20261218-r2 \
  --output outputs/cloud-hunl-p368-sweep-isolation-20261218-r2
```

Submission is a separate explicit operation:

```bash
python3 -S tools/launch_sweep_isolation.py \
  --submit-prepared outputs/cloud-hunl-p368-sweep-isolation-20261218-r2
```

Submission validates the immutable prepared bundle, pinned P368 manifest, unique
job name and empty destination. Input copies use pinned object generations and
create-only writes. Runtime verifies checksums before deserialising P368. Older
experiments and their cloud output prefixes remain protected.

`report.json` and `summary.md` provide the final result. The analytical download
allowlist in `launch.json` includes aggregate and pair records, provenance,
qualification and completion reports. It excludes models, training states,
progress logs, runtime logs and source archives. Final publication uploads the
completion marker after analytical files; an unverified final upload cannot be
reported as successful completion.
