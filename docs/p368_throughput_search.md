# P368: fresh native-throughput comparison

This exploratory study compares `ThroughputSearchPolicy` with the
existing `ParallelSearchPolicy` using the same frozen P368 policy. It is a new
study of **1,000 duplicate pairs / 2,000 fresh hands**, with seed `20261217`.
There is no pilot, training, historical pooling, external opponent or automatic
extension. The previous parallel-versus-advanced results remain separate.
It replaces the unlaunched 4,000-hand extension. Preparation and submission
are separate operations; creating a local bundle does not launch paid compute.

The candidate changes native execution efficiency. Both arms retain the same
observations, committed ranges, strategic game, restricted betting menu, raise
cap, blueprint initialization, acceptance checks, prior mixture and fallback
semantics. Preflop and flop retain P368. Compilation and numerical verification
happen before play; a failed native build or check stops the experiment.

The candidate keeps learning tables and scratch buffers in native memory,
runs consecutive CFR rounds in C++, and combines strategy calculation and
learning updates with the traversal. Its persistent thread pool distributes
work across both public nodes and private-hand tiles, reducing repeated Python
calls, allocations and thread synchronisation. Public trees are still prepared
lazily. Each turn update still samples one public card from the original chance
stream; an interrupted round cannot publish half of a two-player update.

| Setting | Fixed value |
| --- | --- |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Machine | One standard `c4-standard-48` |
| Resources | 48 vCPU, 168,000 MiB memory, 100 GB disk |
| Simultaneous matches | Three, with 16 cooperating native threads each |
| Torch / BLAS | One thread per match |
| Search | Turn and river only; batch size 1 in both arms |
| Decision allowance | 60 seconds, including preparation and finalization |
| Outer watchdog | 75 seconds; failure guard only |
| Solver limits, both arms | 1,048,576 rounds; 16 GiB; 2,147,483,647 nodes |
| Main sample | 1,000 independent duplicate pairs / 2,000 hands |
| Statistical unit | Duplicate pair, with the agents swapping seats |
| Primary score | Candidate winnings versus control, bb/100 |
| Interval | Two-sided 95% interval over pair means |
| Total task limit | 43,200 seconds, including setup and publication |
| Final publication reserve | 900 seconds inside the 12-hour limit |
| Automatic task retries | Zero |

**The round ceiling changes for both arms:** the original parallel default was
65,536; this comparison gives both implementations 1,048,576 rounds. The higher
common ceiling prevents the old limit from unnecessarily stopping fast river
solves before their 60-second allowance. This is consequently a comparison of
the two implementations under a common raised ceiling. It does not rerun the
old parallel configuration unchanged. Every other configuration value is
identical between the candidate and control; the policy class and native
backend distinguish the arms.

A provisional runtime estimate is **9–11 hours plus provisioning and queue
time**. It is an estimate, not a speedup or completion guarantee. Bootstrap,
dependency installation, policy download, compilation, both backend checks,
main play and final publication all consume the 12-hour task allowance. The
launcher records the start timestamp before bootstrap and also bounds the
runtime process group; there is no additional setup allowance. Evaluation ends
900 seconds before the hard cap to publish analytical results. The VM releases
when its sole task ends; provisioning and queue time precede task execution.

Each native backend must pass reference verification before the first hand.
The candidate verification compares 64 rounds on both turn and river, using
the actual raise cap of two and both one and 16 threads. It requires identical
regret and strategy-sum tables, chance streams and update counts, with tight
numerical checks of final policies and river certificates. It also records
short engineering timing measurements. These measurements and compiler/source
metadata appear in `backend_verification.json`, `engineering_preflight.json`
and the final report. The timing check is local engineering evidence, not a
claim about playing strength or guaranteed cloud speedup.

The paired estimate includes complete pairs only. Partial pairs, missing pairs,
workers that did not stop cleanly, failed decisions, and deadline exhaustion
remain visible. The report distinguishes successful completion from incomplete
or failed work, and time-censored partial samples are descriptive. Neither
statistical significance nor intermediate scores change the fixed sample.
A faster backend can still play worse, and a modest strength difference may
remain inconclusive with this sample.

The report records both arms' decision latency and tail quantiles by street,
process CPU time, CPU/wall ratios, worker affinity and peak memory, preparation,
construction, solve and finalization time, acceptance and fallback reasons,
deadline and structural stops, committed rounds, public-card work, and solver
rounds per solve-second. Process CPU includes the native solver threads;
CPU/wall is a mean effective-core measure, not peak utilization. Computed work
is distinguished from committed learning, and partial-attempt diagnostics do
not enter the complete-pair score. Internal HUNL performance does not establish
an external Slumbot win rate or full-game exploitability.

## Local engineering check

On the development Mac, eight-second solver checks at 16 threads, including
constructor and public-tree preparation time, produced the following results.
They used two fixed synthetic public positions and non-uniform ranges, not
P368 game-play data. Final policy inference and river certification were outside
this timing harness.

| Street | Control rounds | Candidate rounds | Round-rate ratio | Control mean cores | Candidate mean cores |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turn | 287 | 882 | 3.07x | 1.65 | 2.78 |
| River | 4,728 | 14,525 | 3.07x | 2.24 | 3.10 |

The result supports improved throughput without establishing full utilisation
of 16 cores. Separate short, pre-prepared single-thread measurements were
mixed, including a slower turn case. The intended cloud comparison uses
16 threads and records its own numerical preflight and performance metrics.
Local measurements are saved in
`outputs/dev-throughput-verification-20261216/engineering-benchmark.json`,
alongside the timing harness; they are not part of the playing-strength sample.

## Offline preparation

The following commands are instructions for a later explicit run; preparation
alone does not submit paid compute. Preparation uses the standard library and
works without site packages. Runtime uses the pinned Python 3.11.2 Batch image.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 -S tools/launch_throughput_search.py \
  --run-name hunl-p368-throughput-search-20261216 \
  --output outputs/cloud-hunl-p368-throughput-search-20261216
```

The default run name and output are the paths shown above. Preparation refuses
to overwrite an existing local directory and writes `launch.json`, `job.json`,
`run.sh` and the allowlisted source archive. The plan pins all configurations,
resources, sample size, source archive digest, job digest and its own digest.
The source archive contains the candidate and control Python modules, native
C++ sources and any native headers; it excludes weights, logs, caches and
credentials.

The frozen P368 policy is outer iteration 17,331, SHA-256
`7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`.
Its original training manifest SHA-256 is
`541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
The original generation pins for `continuation.json`, `P368.json` and `P368.pkl`
are retained. Runtime requires completed production training, verified final
recovery, the P368 marker and corrected `objective_mass` grouping before
loading the policy. Only the inference checkpoint and two provenance JSON
files are staged into the new prefix.

## Explicit submission of the exact bundle

```bash
python3 tools/launch_throughput_search.py \
  --submit-prepared outputs/cloud-hunl-p368-throughput-search-20261216
```

Submission verifies the prepared source, plan, job and script, rechecks the
pinned remote training manifest, rejects an existing Batch job or occupied
output prefix, and stages inputs with create-only generation conditions.
It rejects destinations overlapping either previous parallel experiment or
the P368 source. It never writes into either earlier run. There are no automatic
launches, retries of the task, restarts, extensions, chat monitors or pushes.
A partial result exits unsuccessfully without retrying, while preserving its
published analytics. Final publication failure is reported as
`FAILED_PUBLICATION`; a completion marker follows the analytical upload.

## Analytical downloads only

The prepared plan's download allowlist excludes model inputs, source archives,
Batch logs and progress journals. Do not recursively download the prefix. Some
files may be absent after setup failure.

```bash
python3 - <<'PY'
import json
from pathlib import Path
import subprocess

run = 'hunl-p368-throughput-search-20261216'
plan = json.loads((Path('outputs') / ('cloud-' + run) / 'launch.json').read_text())
target = Path('outputs') / (run + '-results')
target.mkdir(parents=True, exist_ok=True)
listed = subprocess.run(
    ['gcloud', 'storage', 'ls', plan['uri'] + '/**'],
    check=True, capture_output=True, text=True,
).stdout.splitlines()
available = {line.strip() for line in listed}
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
