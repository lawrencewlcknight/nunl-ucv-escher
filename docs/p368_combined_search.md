# P368 combined throughput and river-sweep search: twelve hours of play

This experiment compares a frozen P368 agent with the existing compiled parallel
late-street solver against an agent that combines the throughput improvements,
coordinated full-river sweeps, and further commit/dispatch optimisations. It runs
on one `c4-standard-24` in `praxis-citron-391817`, `us-central1`.

The scored head-to-head phase lasts **43,200 seconds after all match workers are
ready**. At that deadline the evaluator cancels ongoing play, stops its workers,
reports completed pairs and partial work, uploads analytical results, and exits.
It has no pilot, fixed hand-count target, score-dependent stopping, automatic
extension, training phase, Slumbot assessment, or chat-based monitor.

## Agents and matched settings

| Setting | Candidate | Control |
| --- | --- | --- |
| Agent | `CombinedSearchPolicy` | `ParallelSearchPolicy` |
| Blueprint | Frozen, checksum-verified P368 | Same P368 |
| Preflop and flop | P368 without search | P368 without search |
| Turn | Optimised native solver with one complete coordinated river sweep per learning update | Existing compiled solver with one sampled river card per update |
| River | Optimised native full-range solver | Existing compiled full-range solver |
| Decision allowance | 60 seconds including finalisation | Same |
| Iteration ceiling | 1,048,576 | Same |
| Native allocation per decision | Qualified eight or twelve threads | Same allocation within its match |
| Native memory cap | 16 GiB | Same |
| Torch/BLAS threads | One | Same |
| Betting abstraction and maximum raises | Existing late-street tree; two raises | Same |
| Averaging delay and blueprint prior | 16 and 64 | Same |
| Minimum turn admission | 64 complete sweeps | 512 sampled updates, existing board-coverage checks |

The common iteration ceiling is higher than the original parallel experiment's
65,536 ceiling. It prevents that earlier limit from truncating fast solves. The
candidate remains a new combined agent: earlier throughput and sweep experiments
are contextual evidence, not additional observations in this study.

Both agents retain corrected deadline finalisation and immutable commitment of
past action likelihoods. A timeout or insufficiently supported solution invokes
the validated P368 fallback; fallback hands remain in the main study. A separate
75-second watchdog detects a malfunctioning decision; it does not increase the
60-second playing allowance.

## Candidate engineering

The combined native solver keeps resident learning tables and a persistent worker
team. It switches live and staging regret/average buffers after a valid update,
instead of copying whole tables during commit. It coalesces dispatch and uses task
sizes appropriate to the amount of work, avoiding parallel scheduling for small
operations that do not benefit from it. These are integrated with the complete
river sweep, rather than simply changing the older throughput solver's batch size.

The native loop also reserves time to publish its completed strategy back to
Python: up to two seconds, scaled by table count and bounded by the remaining
allowance. This is inside the same 60-second decision limit, in addition to the
existing policy-finalisation reserve. Repeated publication reuses bank views;
it does not copy learning arrays or publish incomplete updates. Publication time
and its reserved allowance are recorded in the diagnostics.

For a turn with four public cards there are 48 possible next public cards. The
solver holds the current strategy fixed while evaluating every candidate public
river, applies private-card conflict masks, and commits one aggregated update
only when the complete sweep succeeds. Given both private holdings, 44 of those
48 candidates are legal; the existing `48/44` chance correction with the `1/48`
public-card average preserves the corresponding `1/44` conditional chance weight.
An interrupted sweep contributes no partial regret or average-strategy update.
Forty-eight card evaluations count as **one learning round**, not 48 adaptive
rounds. The 64-sweep admission threshold is a support gate, not a convergence
or playing-strength guarantee.

## Efficient allocation and preflight

The preferred layout is three simultaneous matches with eight cooperating native
threads per decision. A second, predeclared layout uses two matches with twelve
threads. Engineering qualification runs identical fixed P368 turn/river positions
under both simultaneous-load layouts before any scored hands are played.

The three-match layout must retain at least 90% of the two-match layout's complete
update rate for each tested position and each arm, pass latency and strategy
commitment checks, and meet candidate sweep admission requirements. A clean loss
of speed or coverage selects the qualified two-match layout. Numerical,
commitment, affinity or shutdown failures prevent scored play. These decisions
use engineering measurements, never poker winnings. The selected layout is then
fixed for the whole scored phase.

CPU allocations keep available physical-core SMT siblings together and give each
match a disjoint equal CPU set. Persistent workers avoid repeated model loading;
a central queue assigns entire duplicate pairs to the next free worker. Idle
CPUs are not dynamically lent between matches, so one agent's resource allowance
does not depend on another match's current street.

The preflight also checks native correctness, cancellation without partial
updates, legal normalized policies, and agreement between actual played action
probabilities and the immutable likelihoods subsequently used for ranges.
Its result is saved in `engineering_preflight.json`.

## Timing and termination

| Phase | Maximum |
| --- | --- |
| Bootstrap, download, verification and engineering qualification | Three hours total |
| Engineering qualification, within setup | 45 minutes |
| Match worker initialization, before play | 30 minutes |
| Scored head-to-head play | Twelve hours |
| Shutdown, summary and final publication reserve | 30 minutes |
| Google Batch task hard limit | Sixteen hours |

The setup clock starts before dependency installation. Setup expiration fails
before play, rather than silently reducing the twelve-hour play allowance.
Compilation and worker initialization are outside each decision's clock and
outside the scored phase. At the play deadline no further hands are started and
in-flight play is cancelled; there is no additional hand-completion grace period.
The remaining time is for shutdown and analysis only. Cloud queue and provisioning
delay are additional to the task duration.

The task has zero automatic retries. After successful fixed-time completion the
report status is `COMPLETE_TIME_BUDGET`, even though the final in-flight pairs may
be incomplete. Evaluation or shutdown failures receive distinct failure statuses.
Final publication failure cannot publish a successful completion marker. Google
Batch releases the task's worker resources after exit; frozen checkpoints and
previous experiment outputs remain in Cloud Storage.

## Analysis and limits

Seed `20261222` defines fresh deals. Every duplicate pair reuses a deal with the
agents' seats exchanged. Complete pairs are the independent units for the mean
candidate winnings in bb/100 and its 95% Student interval. Both hands in a pair
belong together; incomplete pairs are explicitly reported and excluded from the
paired score, while their attempted decisions remain in diagnostics.

The achieved sample size is determined by the twelve-hour clock, not by a power
or significance target. A time boundary may preferentially leave slower hands
unfinished. The resulting completed-pair estimate and interval are exploratory
and descriptive, not a fixed-sample confirmation of improvement. The report must
state actual completed hands/pairs, partial work and all failures. Historical
results are never pooled into this estimate.

Engineering summaries distinguish complete learning rounds from card evaluations
and include throughput, effective CPU use, native dispatch/commit diagnostics,
memory, decision latency, fallback frequency, sweep coverage and iteration-limit
hits. Higher CPU use alone is not the objective: more completed valid learning
work within the same decision allowance is the relevant engineering outcome.

## Prepare and submit

Preparation is offline and uses only the Python standard library:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_combined_search.py \
  --run-name hunl-p368-combined-search-20261218 \
  --output outputs/cloud-hunl-p368-combined-search-20261218
```

Submission is explicit and verifies the prepared plan, source archive, job and
shell script hashes, pinned P368 manifest, job uniqueness and empty destination:

```bash
python3 -S tools/launch_combined_search.py \
  --submit-prepared outputs/cloud-hunl-p368-combined-search-20261218
```

Inputs are copied from immutable Cloud Storage generations into the new run's
prefix using create-only writes. The runtime verifies the manifest and policy
checksums before deserializing P368. The private source archive includes only
allowlisted code/configuration files, with no checkpoints, local logs or secrets.

## Analytical outputs

`report.json` and `summary.md` contain the final comparison. `main.json` contains
aggregate study statistics and `main.jsonl` preserves complete and partial pair
records. The plan/design, source verification, backend verification, engineering
preflight and final cloud status make the run auditable. A dedicated download
allowlist in `launch.json` excludes progress logs, runtime logs, source archives,
model files and full training states. Periodic publication writes newline-safe
journal snapshots; the final cloud status is uploaded after the analytical files.
