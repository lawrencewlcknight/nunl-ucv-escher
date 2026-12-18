# P368 throughput solver: sampled river updates versus full river sweeps

This separate Google Batch experiment isolates river sweep within the same
throughput-optimised compiled search implementation. It runs **twelve hours of
scored head-to-head play** on one `c4-standard-24` in
`praxis-citron-391817`, `us-central1`.

| Setting | Candidate: `sweep` | Control: `sampled` |
| --- | --- | --- |
| Blueprint | Frozen, checksum-verified P368 | Same |
| Search engine | `SweepIsolationPolicy` using the resident `CombinedRangeSearch` native engine | Same |
| Preflop and flop | P368 without search | Same |
| Turn update | All 48 public river candidates, with the profile frozen throughout the complete sweep | One sampled public river card |
| River solver | Throughput-optimised compiled full-range solver | Same |
| Decision allowance | 60 seconds including finalisation | Same |
| Malfunction watchdog | 75 seconds; does not extend the playing allowance | Same |
| Iteration ceiling | 1,048,576 | Same |
| Minimum turn updates | 64 complete learning updates, plus the existing board-coverage requirements | Same |
| Averaging delay / blueprint prior | 16 / 64 | Same |
| Native memory cap | 16 GiB per match | Same |
| Pilot | None | None |

The two policy configurations differ **only in `batch_size`: 48 versus 1**.
Both use the same resident learning tables, persistent worker team, work-dependent
task granularity, coalesced dispatch, buffer switching and finalisation logic.
Both retain the existing betting tree, immutable committed action likelihoods,
P368 fallback and range handling. This experiment adds no early-street search.

The sampled control's minimum turn admission is 64 updates rather than the 512
used in earlier compiled-control experiments. The common threshold deliberately
removes admission configuration as a second difference between these two arms;
their shared board-coverage requirements still apply. One sweep is one learning
update, not 48 adaptive learning updates. Equal update counts do not imply equal
coverage, computational cost or convergence. Historical scores are not pooled.

Each complete sweep applies the existing private-card conflict masks and chance
correction, giving a legal river its conditional weight of `1/44` for a fixed pair
of private holdings. An interrupted sweep contributes no partial learning update.
The sampled mode uses one uniformly drawn public candidate per update and retains
the corresponding chance correction. The backend qualification checks both modes
before scored play.

## Resource allocation and the twelve-hour clock

The preferred layout is **three concurrent matches with eight native threads
each**. A predeclared fallback is **two matches with twelve threads each**.
Simultaneous-load engineering qualification selects the layout before play using
latency, correctness, support and throughput measurements, never poker winnings.
The preferred allocation must retain at least 90% of the qualified fallback's
update rate on the tested positions for both arms. Both agents receive the same
disjoint CPU set within a match; the selected layout stays fixed throughout play.
Torch and BLAS each remain single-threaded.

The play clock starts only after verification, compilation, qualification and all
match workers are ready. Persistent workers receive whole duplicate pairs from a
shared queue. At 43,200 seconds the runner stops assigning hands, cancels in-flight
play, verifies worker shutdown, summarises the results and publishes analytics.
There is no hand-completion extension or automatic retry.

| Phase | Maximum |
| --- | --- |
| Bootstrap, input verification and engineering qualification | Three hours |
| Qualification, within setup | 45 minutes |
| Match-worker initialisation, before play | 30 minutes |
| Scored play | Twelve hours |
| Shutdown, summary and final publication reserve | 30 minutes |
| Batch task hard limit | Sixteen hours |

Setup cannot consume the requested play allowance: an expired setup fails before
play begins. Queue and VM provisioning time are additional. Google Batch releases
the worker after exit; results remain in Cloud Storage. There is no training,
external poker benchmark, automatic extension or chat monitor.

## Analysis

Seed `20261223` defines fresh deals. Each duplicate pair uses the same deal twice,
swapping the agents' seats. All completed pairs enter the main estimate of
candidate winnings in bb/100 and a pair-level 95% Student interval. There is no
pilot or fixed hand target. Partial pairs are excluded from the paired score but
retained in the accounting and decision diagnostics.

The report identifies completed hands and pairs, unfinished work, fallbacks,
decision latency, complete learning updates, public-card evaluations, CPU use,
native dispatch/commit work and memory. Because time determines sample size and
may preferentially leave slower pairs unfinished, the achieved-sample interval
is descriptive rather than a fixed-sample confirmation of improvement.

## Prepare and submit

Preparation is offline and uses only the Python standard library:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_sweep_isolation.py \
  --run-name hunl-p368-sweep-isolation-20261218 \
  --output outputs/cloud-hunl-p368-sweep-isolation-20261218
```

Submission is a separate explicit operation:

```bash
python3 -S tools/launch_sweep_isolation.py \
  --submit-prepared outputs/cloud-hunl-p368-sweep-isolation-20261218
```

Submission validates the immutable prepared bundle, pinned P368 manifest, unique
job name and empty destination. Input copies use pinned object generations and
create-only writes. Runtime verifies checksums before deserialising P368. Older
experiments and their cloud output prefixes remain protected.

`report.json` and `summary.md` provide the final result. The analytical download
allowlist in `launch.json` includes aggregate and pair records plus provenance,
qualification and completion reports. It excludes models, training states,
progress logs, runtime logs and source archives. Final publication uploads the
completion marker only after analytical files; an unverified final upload cannot
be reported as successful completion.
