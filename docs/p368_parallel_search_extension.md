# P368 parallel search: extension to 4,000 hands

**Superseded before launch.** The requested replacement is the fresh
[2,000-hand native-throughput comparison](p368_throughput_search.md).
This document and its prepared bundle are retained for provenance; they are
not the current experiment to submit.

This Batch experiment extends `hunl-p368-parallel-advanced-search-20261216`.
It preserves the completed **864 duplicate pairs / 1,728 hands**, plays **1,136
additional pairs / 2,272 hands**, and produces a pooled **2,000-pair / 4,000-hand**
analysis. It does not replay the original sample or change either agent.

| Setting | Value |
|---|---|
| New job | `hunl-p368-parallel-advanced-4000-20261216` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Comparison | P368 parallel compiled search versus corrected advanced search |
| New pair IDs | 864 through 1999, inclusive |
| Deal/action/search stream | Original seed `20261216`, phase `main`, absolute pair ID |
| Pilot | None; all completed pairs enter the main study |
| Machine | One `c4-standard-48`, standard provisioning |
| Concurrency | Three matches, up to 16 native solver threads per match |
| Torch/BLAS | One thread per match |
| Decisions | 60 seconds including finalisation; 75-second failure guard |
| Total task cap | 12 hours including setup, verification, play, aggregation and publication |
| Publication reserve | 900 seconds inside the 12-hour cap |
| Automatic retries / further extension | None |

The previous sample took 6.72 hours. At the same throughput, 1,136 additional
pairs take approximately **8.8 hours** of evaluation, plus setup/publication and
any Batch provisioning delay. This is an estimate; a run reaching the time cap
publishes an explicitly incomplete result rather than silently extending its
budget or retrying.

## Unchanged agents and preserved evidence

The same frozen P368 policy, exact action handling, decision limits, search
configuration and compiled kernel are retained. The launch and runtime checks
pin all 123 original bundled files except the evaluation orchestration module,
which now accepts an absolute starting pair ID. The original configurations
are also compared before pooling. This changes the sample size, not the search
algorithm or resource allocation.

The original `design.json`, `report.json` and `main.jsonl` are pinned by Cloud
Storage generation, byte count and SHA-256. They are read from the completed
run and copied into the new run's `prior_inputs` prefix with create-only writes.
Before any new play, the worker verifies all 864 original pairs, their policy
identity and report statistics. No model or result is written to the original
run prefix. Reusing or nesting the new output prefix under the old run is
rejected.

The deterministic stream uses the absolute pair ID before generating deals or
actions. New pair IDs are not assigned retrospectively to deals generated from
zero. Both agents swap seats for each deal, retaining the original alternating
execution order.

## Statistical interpretation

The decision to extend was made after inspecting the initial result. Therefore
the pooled result remains **exploratory**. Its nominal 95% Student interval
across pair means has no adjustment for that decision and must not be presented
as a prospectively fixed confirmatory test.

The extension has a fixed target before new play. It does not stop upon reaching
significance or adapt the sample to the observed score. Reports distinguish:

- The original 864 pairs.
- The fresh 1,136 pairs, with their own estimate and interval.
- The pooled 2,000 pairs, with explicit post-hoc extension metadata.

Partial duplicate pairs are retained for operational diagnostics but excluded
from paired score estimates. Missing pairs, worker errors and time censoring
are identified explicitly. More hands improve precision but do not guarantee
a significant result.

## Prepare and submit

Preparation is offline and needs only the Python standard library. It checks
the already-downloaded original analytical files and writes an immutable bundle.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 tools/launch_parallel_search_extension.py \
  --run-name hunl-p368-parallel-advanced-4000-20261216 \
  --output outputs/cloud-hunl-p368-parallel-advanced-4000-20261216
```

Preparation refuses an existing output directory. Once that bundle exists,
submit it explicitly:

```bash
python3 tools/launch_parallel_search_extension.py \
  --submit-prepared outputs/cloud-hunl-p368-parallel-advanced-4000-20261216
```

Submission validates the bundle, original agent sources, P368 manifest and
generation-pinned original analytics, then checks for an existing job or output
prefix. It cannot overwrite a previous experiment. Batch releases the worker
after completion; no chat monitor is created.

## Analysis files

`report.json`, `main.json` and `main.jsonl` describe only the **new pairs**.
`pooled.json` and `pooled.jsonl` describe the combined study and identify each
pair's original/new component. `extension_design.json`, verification files and
the copied `prior/` analytics provide provenance. `cloud_status.json` reports
whether both evaluation and pooling completed.

The launch plan's `download_files` is an explicit analytical-file allowlist.
It excludes policy inputs, archives, runtime logs and progress journals:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 - <<'PY'
import json
from pathlib import Path
import subprocess

run = 'hunl-p368-parallel-advanced-4000-20261216'
plan = json.loads((Path('outputs') / ('cloud-' + run) / 'launch.json').read_text())
target = Path('outputs') / (run + '-results')
available = set(subprocess.run(
    ['gcloud', 'storage', 'ls', plan['uri'] + '/**', '--project', plan['project']],
    check=True, capture_output=True, text=True,
).stdout.splitlines())
missing = []
for name in plan['download_files']:
    source = plan['uri'] + '/' + name
    if source not in available:
        missing.append(name)
        continue
    destination = target / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['gcloud', 'storage', 'cp', source, str(destination),
                    '--project', plan['project']], check=True)
print('Analytical results:', target.resolve())
if missing:
    print('Not present:', ', '.join(missing))
PY
```
