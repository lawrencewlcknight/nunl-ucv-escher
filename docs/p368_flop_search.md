# P368: flop search with sampled bilateral continuations

This exploratory experiment tests whether adding flop search improves the
frozen P368 agent with the tested compiled turn/river solver. The candidate is
`FlopSearchPolicy`; the control is `ParallelSearchPolicy`. Both play P368 on
preflop. On turn and river both use the same compiled implementation and
configuration. The candidate's additional flop computation is the experimental
change. There is no model training, Slumbot evaluation, pilot, historical
pooling or automatic extension.

| Setting | Fixed value |
| --- | --- |
| Run | `hunl-p368-flop-rollout-search-20261217` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Machine | One standard `c4-standard-24` |
| Requested resources | 24 vCPU, 84,000 MiB memory, 100 GB disk |
| Simultaneous matches | Two, with 12 cooperating solver threads per decision |
| Torch / BLAS | One thread per match |
| Main sample | 500 independent duplicate pairs / 1,000 hands |
| Pairing | Same deal with agents swapping seats |
| Seed | `20261218` |
| Primary outcome | Candidate winnings versus control, bb/100 |
| Interval | Two-sided 95% interval over complete duplicate-pair means |
| Decision allowance | 60 seconds, including preparation and finalization |
| Outer decision watchdog | 75 seconds; a failure guard |
| Common late limits | 1,048,576 rounds; 16 GiB; 2,147,483,647 nodes |
| Total task cap | 64,800 seconds / 18 hours, including all setup |
| Engineering preflight cap | 1,800 seconds inside the total cap |
| Final publication reserve | 900 seconds inside the total cap |
| Automatic task retries | Zero |

The two match workers use disjoint CPU allocations when supported by the
Linux worker. Candidate and control receive identical allocations within each
match. Software threads are not proof of sustained core use. The preflight
measures both useful completed work and resource use on the actual machine.
The smaller machine was selected to control cost; it does not justify accepting
materially weaker searches without measuring them.

The provisional runtime estimate is **13.5–18 hours plus provisioning and queue
time**. This is not a completion guarantee. Setup, checkpoint transfer,
compilation, preflight, play and publication all consume the same 18-hour
allowance. Evaluation stops 900 seconds before the hard limit. An independent
process-group timeout also bounds stalled setup. If the sample is incomplete,
that remains explicit in the report; no extra task is launched automatically.

## Search being tested

At flop decisions the candidate solves through the remainder of the current
betting round, with the existing restricted betting menu and raise cap. It does
not stop at an arbitrary three-action horizon. The depth limit adds a hidden
continuation choice for each player at that player's information set. Each
seat has four choices: P368, fold-biased, check/call-biased and bet/raise-biased
P368. Biases multiply the relevant action probabilities by five and renormalize.
A continuation is not a single public personality selected for the entire hand.

The solver uses 128 fixed flop hand buckets and sampled private holdings.
Continuation payoffs come from direct sampled turn/river rollouts, with batched
blueprint inference, rather than from a newly trained value network. The
implementation retains private-card conflicts, each player's information,
importance weights and both continuation choices. External public-action
proposals mix the target strategy equally with an exploration distribution
that assigns 80% of its mass to check/call and 20% uniformly across legal
actions. Hidden continuation choices instead use uniform exploration. Exact
target/proposal weights correct the sampled updates. This samples more paths
that reach continuation choices without changing the target strategy deployed
by the agent. Its sampled game is solved
with compiled CFR updates. Native traversal and learning updates cooperate
across solver threads. Continuation world construction, game stepping and
action sampling still execute in Python; neural queries are batched but use
one Torch thread. Each requested payoff uses one fresh sampled continuation.
An independently selected one-in-16 subset receives an extra audit draw for
uncertainty diagnostics; the audit draw does not alter the returned payoff.
This favors more independent private deals over repeated rollout estimates
for every cell. The independent higher-sample preflight validation remains
separate. The implementation therefore does not promise sustained 12-core
utilization. The useful computational unit is a completed learning
update, not merely an attempted traversal or an active thread.

Every accepted flop solve must complete at least 16 frozen-profile learning
minibatches, in addition to meeting the 16 sampled-visit support threshold.
Coverage counts are support diagnostics, not a convergence test. Response and
continuation coverage use each bucket's strongest supported information set;
they do not establish that every reachable branch is well learned. The
preflight checks usable support and rejects inadequate search, while leaving
playing strength to the scored experiment.

The candidate and its late-street engine share committed public beliefs.
Probabilities used for past actions are immutable, including fallback actions;
speculative future policies must not overwrite them. Flop search reserves time
inside the 60-second allowance to finalize a finite candidate. Inadequately
supported or unfinished searches fall back to P368. Completed pairs containing
fallbacks remain in the main study.

The late iteration ceiling is raised **for both arms**, from the historical
65,536 to 1,048,576. The historical cap stopped some fast solves before their
wall-clock allowance. The revised control uses the same compiled code under
this common higher ceiling; it is not an exact replay of the old configuration.
Betting-tree restrictions and the 60-second limit remain in force.

The design follows Modicum's early-street depth limit and uses the bilateral
biased continuation construction described for Pluribus. It is an adaptation,
not a reproduction of either published system or a full-game exploitability
guarantee. P368-based rollout continuations do not exactly model the compiled
late-street search agent used in live play. Sampling noise, abstraction and
this continuation mismatch remain material risks. Giving the candidate flop
search also increases its total computation per hand; matching decision limits
does not equalize total compute.

References: [Depth-Limited Solving for Imperfect-Information Games](https://papers.neurips.cc/paper_files/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf),
[Pluribus supplementary material](https://noambrown.com/papers/19-Science-Superhuman_Supp.pdf).

## Required engineering preflight

Before any scored hand, both native backends must pass reference checks. The
preflight also measures the actual P368 agent on independent fixed flop, turn
and river positions, checking 12 versus 16 threads serially and the intended
two concurrent 12-thread workers. A 24-vCPU VM cannot provide disjoint
16-thread allocations to two workers, so the latter is not treated as a valid
matched-hardware comparison. The production resource choice remains fixed;
preflight cannot silently increase the machine or weaken search requirements.

The preflight checks correctness and usable search coverage, committed output,
deadline behavior, memory and useful throughput. It reports its thresholds and
measurements in `engineering_preflight.json`. A failure stops with
`QUALITY_GATE_FAILED` and **zero scored hands**. These are engineering checks
on fixed positions, not excluded pilot games. A passing preflight establishes
engineering readiness, not improved playing strength.

The main report records pair counts, missing and partial pairs, per-street
acceptance and fallback, search work, coverage, decision latency (including
mean, median, minimum and maximum), CPU time and memory. Pair intervals use
complete duplicate pairs only. All incomplete work remains visible and
wall-clock-censored partial samples are descriptive. The fixed sample does not
stop early for a favorable score or significance threshold.

## Prepare locally

Preparation is offline and uses only the standard library. It neither submits
paid compute nor pushes code. It refuses to overwrite an existing bundle.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 -S tools/launch_flop_search.py \
  --run-name hunl-p368-flop-rollout-search-20261217 \
  --output outputs/cloud-hunl-p368-flop-rollout-search-20261217
```

The bundle contains `launch.json`, `job.json`, `run.sh` and an allowlisted source
archive. SHA-256 hashes bind the source, job and plan. Source archives exclude
model files, logs, credentials and compiled binaries; native C++ source is
included and compiled on the worker.

The source is frozen P368, outer iteration 17,331, with policy SHA-256
`7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`
and training-manifest SHA-256
`541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
Generation pins for `continuation.json`, `P368.json` and `P368.pkl` are retained.
The worker verifies checksums, final recovery, the P368 marker and corrected
`objective_mass` policy grouping before loading the inference checkpoint.

## Submit the exact prepared bundle

Run only when ready to start paid compute:

```bash
python3 -S tools/launch_flop_search.py \
  --submit-prepared outputs/cloud-hunl-p368-flop-rollout-search-20261217
```

Submission validates all prepared artifacts, rechecks the pinned remote source,
rejects an existing job or occupied output prefix, and stages inputs with
create-only generation conditions. Earlier experiments and their source
prefixes are protected. Batch releases worker resources after its sole task;
there is no automatic retry, restart, extension or chat monitor.

Final publication failure is reported as `FAILED_PUBLICATION`. The cloud
completion marker is uploaded after the analytical snapshot. Analytical
reports and paired scores persist in private Cloud Storage.

## Download analytical files only

The launch plan contains an explicit download allowlist. It excludes model
inputs, source archives, Batch logs and progress journals. Some files can be
absent if setup failed. Do not recursively copy the entire prefix.

```bash
python3 - <<'PY'
import json
from pathlib import Path
import subprocess

run = 'hunl-p368-flop-rollout-search-20261217'
plan = json.loads((Path('outputs') / ('cloud-' + run) / 'launch.json').read_text())
target = Path('outputs') / (run + '-results')
target.mkdir(parents=True, exist_ok=True)
available = set(subprocess.run(
    ['gcloud', 'storage', 'ls', plan['uri'] + '/**'],
    check=True, capture_output=True, text=True,
).stdout.splitlines())
for name in plan['download_files']:
    source = plan['uri'] + '/' + name
    if source not in available:
        print('Not present:', name)
        continue
    destination = target / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['gcloud', 'storage', 'cp', source, str(destination)], check=True)
print('Analytical results:', target.resolve())
PY
```
