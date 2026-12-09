# P368 persistent late-street search

This experiment directly plays a new persistent, richer turn/river search agent
against the advanced-search agent. Both wrap the same frozen P368 checkpoint and
play P368 without search on preflop and flop. There is no training and no external
Slumbot or GTO Wizard evaluation.

## Frozen source and interpretation

- P368 source: `hunl-p296-plus72-batch-20261201`, iteration 17,331.
- Policy SHA-256: `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`.
- Training manifest SHA-256: `541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
- The launcher checks the remote manifest before submission. The worker checks
  the manifest, policy hash, final recovery verification and corrected
  `objective_mass` grouping before loading the frozen policy.

The primary outcome is the candidate's full-game bb/100 **against advanced
search itself**. The earlier advanced experiment compared separate arms against
P368, so its advanced-minus-bilateral contrast was a different estimand. The
historical advanced run allowed 60 seconds per decision; this new experiment
allows both players 30 seconds, and it must not be presented as an exact repeat
of that historical run.

The control is `SlumbotSearchPolicy`, used locally with no Slumbot connection.
That wrapper supplies the explicit log-pot interpolation model for an opponent's
bets outside the seven-action blueprint menu. Both agents receive the shared
advanced-search deadline/finalization correction. Consequently the experiment
estimates the combined new algorithm's improvement over a corrected control,
not an advantage caused by giving one arm a deadline fix.

## Integrated candidate

`PersistentSearchPolicy` accepts only the acting player's `DecisionView`. It
never receives the opponent's actual cards or future deal. It returns native
bet amounts, so a newly introduced bet is played exactly rather than rounded
back to a blueprint action.

1. **Betting-round root.** Reconstruct the beginning of the current turn/river
   betting round. Preserve our actual, immutable all-hand strategy commitments
   at our earlier decisions in that round. The opponent's strategies inside the
   round are free to change during solving. Earlier-round ranges still use the
   frozen blueprint opponent model; this is not arbitrary-opponent inference.
2. **Persistent work.** Keep public tree topology, board payoff kernels,
   batched blueprint predictions and learned policy priors within the hand.
   Re-solving rebases changed ranges and fixed commitments while resetting
   range-dependent regret/average accumulation. Cached policies are useful
   initialization, not a claim that old regrets remain valid in a changed game.
3. **Richer native bets.** Include the blueprint menu's minimum raise and
   double-pot bet along with half-pot, pot and all-in. Replay observed bets at
   their exact native amount, including amounts outside the menu. The voluntary
   two-raise cap remains an abstraction; previously observed actions and frozen
   own commitments must remain representable beyond that cap. Turn lookahead
   permits one bet on each hypothetical river; the actual river is then
   re-solved with the two-raise current-round tree. This explicit size limit
   avoids multiplying the full raise tree across both streets. The limits are
   131,072 public nodes and 2 GiB of regret/default/average tables per solver;
   inference caches and traversal scratch space require additional memory.
4. **Selective refinement.** After securing a mature candidate, consider
   additional one-third-pot, three-quarter-pot and one-and-a-half-pot sizes at
   the current public node. A range-weighted response calculation, rather than
   the live hand alone, decides whether a size exceeds the 0.02 bb admission
   threshold. This admission calculation is exact on the river. Turn admission
   is deferred: choosing a size from one sampled river card would produce an
   optimistic estimate. The default refinement allowance is two seconds and at
   most three candidates. Added actions require fresh solving and a new
   restricted-game certificate before deployment. Otherwise the previously
   certified incumbent is returned and the enlarged tree remains available for
   the next re-solve. Its old certificate refers to the old betting tree only.
5. **Policy initialization.** Future river nodes use cached solved policies or
   batched P368 all-hand predictions rather than uniform strategies. A
   15-iteration policy-based warm start has a separate two-second allowance.
   River initialization uses best-response advantages; turn initialization uses
   sampled on-policy advantages. These are distinct algorithms, not an exact
   reproduction of ReBeL's full training system.
6. **Compiled full-range work.** A C++17 kernel performs batched public-tree
   traversal over private holdings. Turn search evaluates public-card samples
   concurrently using a frozen strategy profile and atomically commits complete
   updates. Public-card importance correction is retained. River uses CFR+;
   sampled turn regrets remain signed. Compilation happens before measured
   decisions and fails explicitly if the native backend cannot be built.

Solver snapshots report completed samples, board coverage, tree/table size,
cache entries, policy reuse and warm-start outcomes. Snapshot sums divided by
their snapshot count are per-decision resource averages; they are not peaks or
counts of unique nodes. Search usage and fallbacks must be inspected alongside
the playing-strength result, especially for large, low-pot turn trees.

The existing iteration, public-board coverage, blueprint-mixture and river
restricted-game certificate protections remain. A local NashConv certificate is
about the restricted game, not full HUNL exploitability. Root mixing, finite bet
menus, approximate opponent ranges and subsequent re-solving do not acquire a
global safety guarantee. This implementation is inspired by Pluribus's unsafe
round-root re-solving and policy warm starts; it is not an exact Pluribus or
ReBeL reproduction.

Sweep counts alone do not establish learning on an observed betting branch
that the re-solved opponent never reaches. The wrapper also checks the joint
range mass along the actual public path and falls back at a zero-reach node.
This does not turn the restricted certificate into a full-game guarantee.

## Time and resource contract

The Batch task uses `c4-standard-16`, 16 vCPUs and 56,000 MiB task memory. Four
spawned evaluator processes each receive four Torch/native threads. A worker
plays one hand at a time, so both opponents have the same per-decision CPU
allocation. Turn solver threads cooperate on one decision rather than merely
playing additional unrelated hands.

Both policies receive a 30-second cooperative decision deadline including
preprocessing. They reserve time to finalize a valid policy; P368 is the fallback
if no acceptable search strategy is available. The evaluator additionally uses
45-second worker alarms and a coordinator watchdog. A violation stops the
experiment, preserves partial analytical data and terminates the worker pool.
Native calls can delay Python signal handling, so the independent coordinator
can terminate an unresponsive worker process. No action whose measured return
time is 45 seconds or more is played.

The evaluation, including pilot, has a 24-hour wall budget. The Batch task has a
28-hour hard cap, no retries, and 15 minutes reserved for final publication.
Setup and compilation reduce the available evaluation budget if necessary.
All worker processes stop when the evaluation completes, fails or reaches its
wall deadline. Batch releases the task's compute resources.

## Statistical design and analysis

An independent observation contains two hands with the same ordered deck and
opposite seats. The candidate's two payoffs are averaged. Both policies see only
information available at their decision. Dealing, each policy's search RNG and
seat-specific action RNGs are separate. Leg order alternates by group ID.

- Fixed excluded pilot: 16 duplicate groups / 32 hands.
- Freeze a confirmation size using only pilot variance and throughput, targeting
  a 2 bb/100 effect with 80% estimated power at two-sided alpha 0.05.
- Allowed confirmation size: 500–10,000 duplicate groups. The planner reserves
  20% of the predicted remaining runtime. If 500 groups are not affordable, it
  publishes an explicit insufficient-time result instead of claiming a test.
- A pilot with no deployed candidate search uses the fixed minimum if affordable
  and makes no pilot-based power claim. Confirmation where candidate search was
  never applied is labeled descriptive.
- No outcome-dependent stopping. Only the frozen sample size, an error, a hard
  decision guard or the wall deadline can end confirmation.
- A complete confirmation receives one primary 95% interval. Incomplete groups
  never enter the estimate; incomplete samples are explicitly descriptive
  because runtime censoring can select shorter hands.

Analytical records contain both players' search/fallback counters and each
measured decision latency. The report gives mean, median, minimum, maximum,
95th percentile, counts exceeding 30/45 seconds, and summaries by street.
Complete-group timings are separated from partial-hand records. The complete
raw decision times are small analytical data, not runtime logs.

## Local validation

The focused solver, policy, evaluator, cloud and existing advanced-search
regression suites passed **147 tests**. These include independent NumPy versus
C++ value/regret checks, exact off-menu replay, fixed all-hand commitments,
transactional deadline handling, within-round tree reuse, zero-reach rejection,
immutable launch plans, and worker/coordinator timeout guards.

The optimized feature and inference path was independently checked against the
original encoder and frozen P368 on eight river boards, including paired,
monotone, straight, quads, full-house and suit-tie cases. All 1,081 compatible
holdings per board had identical card/strategic descriptors and action
probabilities, also after a check or pot bet. This optimization changes
computation, not the checkpoint's policy definition.

On the local machine with four compute threads, a real-P368 100 bb-pot turn
decision returned search in **29.52 seconds**, completing 1,328 full-range
public-card samples with all 48 river cards seen at least 14 times. The following
river returned in **28.62 seconds**, reused ten future policy nodes, and
completed 3,985 fresh sweeps after admitting two extra native sizes. These are
selected-position correctness/latency checks, not playing-strength evidence or
a cloud runtime guarantee. The small, checked-through 2 bb-pot turn stress case
completed only 52 samples across 28 cards in 30 seconds and correctly fell back
under the unchanged maturity requirements. Large low-pot trees remain a
material computation limitation to measure in the full experiment.

Detailed smoke evidence is saved locally in
`outputs/persistent-search-validation-20261209/real_p368_smoke.json`.

## Prepare, inspect and submit

From the HUNL repository, prepare a fresh immutable bundle without submitting:

```bash
python3 tools/launch_persistent_search.py \
  --run-name hunl-p368-persistent-search-20261209 \
  --output outputs/cloud-hunl-p368-persistent-search-20261209
```

The bundle includes `launch.json`, `job.json`, `run.sh` and a checksummed source
archive including the native C++ source. It contains no checkpoints, stored
results, credentials or local compiled binaries. The Python runtime and model
source are pinned. The job compiles the native source on its own Linux worker.

After reviewing the prepared bundle, explicit submission is:

```bash
python3 tools/launch_persistent_search.py \
  --submit-prepared outputs/cloud-hunl-p368-persistent-search-20261209
```

Submission verifies plan/source/job checksums, checks for an existing Batch job
and creates the destination reservation with generation-match zero. It refuses
to overwrite an existing experiment or silently resubmit a costly task. No
scheduler or chat automation is required.

## Analytical downloads only

Reports publish to the experiment prefix every two minutes and at finalization.
`download_files` in the prepared `launch.json` is the authoritative allowlist.
It contains design, frozen sample plan, pilot/confirmation records and summaries,
progress records, final report, cloud status, source verification and native
backend verification. Model files, runtime logs and archives are excluded.

```bash
python3 - <<'PY'
import json
from pathlib import Path
import subprocess

plan = json.loads(Path('outputs/cloud-hunl-p368-persistent-search-20261209/launch.json').read_text())
destination = Path('outputs/hunl-p368-persistent-search-20261209-results')
destination.mkdir(parents=True, exist_ok=True)
for name in plan['download_files']:
    subprocess.run(['gcloud', 'storage', 'cp', plan['uri'] + '/' + name,
                    str(destination / name)], check=True)
PY
```

Some confirmation files do not exist if the job failed during setup or pilot;
inspect `cloud_status.json` and `report.json` first in that case. Stored original
P368 and earlier experiment artifacts are never changed by this experiment.

References: [Pluribus supplement](https://noambrown.com/papers/19-Science-Superhuman_Supp.pdf),
[ReBeL](https://arxiv.org/pdf/2007.13544). The features above are adaptations; an
empirical strength gain is the experiment's hypothesis, not an asserted result.
