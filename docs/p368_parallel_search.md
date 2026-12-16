# P368: compiled parallel search versus corrected advanced search

This is a **12-hour exploratory head-to-head**, not a Slumbot experiment.
It compares two agents using the same frozen P368 policy, full HUNL rules,
turn/river search and the existing restricted betting menu. Preflop and flop
retain P368. The control is the original advanced-search design with corrected
deadline finalisation, rather than the archived deadline defect.

| Setting | Fixed value |
| --- | --- |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Machine | One `c4-standard-48`, standard provisioning |
| Simultaneous matches | Three, with up to 16 cooperating native threads each |
| Torch and BLAS threads | One per match; no nested thread oversubscription |
| Decision allowance | 60 seconds for both agents, including finalisation |
| Outer decision watchdog | 75 seconds; this is a failure guard, not extra search time |
| Pilot phase | None; all hands belong to the main study |
| Main sample | Fixed 864 duplicate pairs / 1,728 hands |
| Statistical unit | Independent duplicate pair, with agents swapping seats |
| Primary score | Candidate winnings against advanced search, bb/100 |
| Interval | Two-sided 95% interval over duplicate-pair means |
| Total task hard stop | 43,200 seconds, including setup, main play and publication |
| Final publication reserve | 900 seconds inside that 12-hour cap |
| Automatic task retries | Zero |

The candidate replaces expensive range-solving operations with compiled code,
parallelises independent public-tree nodes within each traversal, and uses
compact numerical storage and reusable calculations. It retains the strategic
menu, raise cap and blueprint identity. The pinned configuration draws one
public river card per turn update, matching the original sequential learning
schedule. Sixteen native threads cooperate on that traversal; they do not play
sixteen independent hands. Larger frozen-profile public-card batches are
implemented and numerically tested but are not enabled in this experiment:
an engineering timing check showed they sacrifice too many strategy updates
within the decision allowance.

In a 30-second local arm64 check on one synthetic unopened turn position,
with the normal two-raise cap and 16 native threads, batch sizes 1, 4 and 16
completed respectively 1,266, 237 and 59 strategy-update rounds (1,266, 948 and
944 public-card evaluations). This selects an engineering default; it is not
a playing-strength result or a forecast of throughput on the cloud VM.

The candidate allows up to 65,536 learning rounds and a 16 GiB solver-memory
budget; the control retains its original 4,096-round / 32,768-node ceilings.
This is a combined engineering and search-budget candidate, not an isolated
test of thread count. Parallel public-card evaluations must not be counted as
sequential strategy updates when applying acceptance checks.

At startup the native library must compile successfully and pass mathematical
checks against serial reference calculations. There is no silent Python
fallback for a failed native build or verification. Compilation and these
checks are outside measured individual decisions, but inside the total task
budget. The launcher bundles the native C++ sources and installs a compiler.

There is no pilot phase. The original 64 pilot pairs are included in the main
sample, increasing it from 800 to 864 pairs without adding hands or extending
the task budget. Every completed pair contributes to the main estimate from
the start. The algorithm and sample size are fixed before play; results cannot
adapt the sample or trigger stopping on statistical significance.
This sample is small: a modest genuine gain may remain inconclusive.
If time expires, the report explicitly distinguishes complete pairs, partial
work and missing pairs. A time-censored subset is descriptive, not a definitive
strength result. No automatic extension is permitted.

The report includes mean, median, minimum, maximum and tail decision latency,
turn/river search acceptance and fallback reasons, preparation/solving/
finalisation time, solver learning rounds, public-card work and memory/CPU
diagnostics. Diagnostics distinguish computed work from committed learning.
Finalisation preserves the action probabilities actually played for later
range updates, including fallback.

## Prepare without cloud access

Run from the HUNL repository. Preparation uses only the Python standard
library; it does not import OpenSpiel or load model weights. Runtime uses the
pinned Python 3.11.2 environment in the Batch image.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 tools/launch_parallel_search.py \
  --run-name hunl-p368-parallel-advanced-search-20261216 \
  --output outputs/cloud-hunl-p368-parallel-advanced-search-20261216
```

This writes `launch.json`, `job.json`, `run.sh` and an allowlisted source archive.
It does not launch paid compute. The plan pins the policy and training-manifest
checksums, complete configuration, packaged source checksum and Batch job hash.

P368 is outer iteration 17,331, policy SHA-256
`7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`.
The source training manifest SHA-256 is
`541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
Runtime checks require completed production training, verified final recovery,
the correct P368 checkpoint marker and corrected `objective_mass` grouping.
Only the inference policy and two provenance JSON files are staged in Praxis;
full training/recovery state is unnecessary.

## Submit the exact prepared bundle

```bash
python3 tools/launch_parallel_search.py \
  --submit-prepared outputs/cloud-hunl-p368-parallel-advanced-search-20261216
```

Submission verifies the immutable source manifest, checks for an existing Batch
job and nonempty destination, and conditionally creates every staged object.
It refuses overwrites, changed plans, changed archives and duplicate job names.
The submitting user stages generation-pinned P368 inputs from the old project
into the new experiment prefix, so the Batch service account does not need
cross-project model access. No secrets, Slumbot account or GTO service are used.

The VM releases automatically when its sole task finishes. Provisioning and
queue delays occur before the runnable starts and are additional to its
12-hour execution cap. A partial time-limited result is explicitly marked
incomplete and the task exits unsuccessfully; this does not erase its published
analytics or trigger a retry.

## Download only analytical files

After completion, this uses the prepared plan's explicit allowlist. It never
recursively downloads the experiment prefix, its model inputs, source archive,
or Batch logs. A setup failure may not have generated every analytical file.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 - <<'PY'
import json
from pathlib import Path
import subprocess

run = 'hunl-p368-parallel-advanced-search-20261216'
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

Interpret improvement only from the main paired score and its uncertainty.
Faster computation and fewer fallbacks explain implementation behaviour but do
not establish stronger play by themselves. This internal opponent comparison
does not establish a Slumbot win rate or full-game exploitability.
