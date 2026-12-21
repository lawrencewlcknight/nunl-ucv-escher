# P368 complete-root search experiment

Run `hunl-p368-full-root-search-20261221` compares a usable full-action-root agent against the current Combined agent. Both use frozen P368, advanced turn/river search, the compiled parallel solver, throughput optimisation and coordinated river sweeps. There is no training or Slumbot play.

The candidate evaluates **every distinct legal P368 action at the current decision**, including minimum raises and double-pot bets when distinct and legal. This applies to all compatible hypothetical private holdings, not only the actual hand. Aliased native bets remain one canonical action. Search may be deployed only after complete root coverage; failure or incomplete work returns and commits the full P368 policy. This removes automatic suppression of unevaluated root actions by the search mixture. It does not guarantee better playing strength.

This is deliberately a root-only expansion. The descendant betting menu and two-raise cap remain the existing approximation. It is neither a complete future game tree nor an enumeration of every integer-chip bet. Existing dynamic deployment weighting, river certification, committed action likelihoods, fallback and deadline finalisation are retained. Preflop and flop remain frozen P368 in both arms.

| Setting | Fixed specification |
|---|---|
| Candidate / control | `FullRootSearchPolicy` / `CombinedSearchPolicy` |
| Play | 12 hours after qualification and both match workers are ready |
| Sample | Dynamic complete duplicate pairs, swapping seats; no pilot or fixed hand target |
| Compute | One `c4-standard-24`, 24 vCPUs, 90 GiB physical RAM; 84,000 MiB Batch allocation |
| Parallelism | Two simultaneous matches; 12 disjoint topology-aware native threads per decision; Torch/BLAS one thread |
| Decision | 60 seconds including finalisation; independent 75-second watchdog |
| Shared search budgets | 1,048,576 ceiling; 64 complete turn sweeps minimum; 48 public river cards per sweep |
| Task cap | 16 hours: up to 3 hours setup, 12 hours play, 1 hour shutdown/summary/publication |
| Worker initialisation | At most 30 minutes, inside the 3-hour setup allowance |
| Compute location | `praxis-citron-391817`, `us-central1` |
| Storage | Regional `europe-west1`; actual bucket location verified before submission |

Every completed duplicate pair contributes to the main study. At the play deadline, in-flight work is cancelled and recorded separately, workers are stopped and verified, results are summarised and allowlisted analytics are published. The primary result is candidate winnings in bb/100 with a pair-based 95% interval. Because play is time-limited, completed-pair intervals are descriptive: unfinished pairs and time censoring remain explicit. Historical experiments are not pooled.

Engineering qualification is not a pilot: it plays no scored hands and changes neither candidate nor parameters. It verifies numerical behaviour, legal complete root coverage, cancellation/fallback and committed policies. Throughput and deployment rates are diagnostic; there is no speed-ratio acceptance gate. A failed or incomplete correctness gate starts no scored play. Preparation and setup do not shorten the 12-hour scoring period.

## Prepare and submit

Preparation is offline and works without importing Torch or OpenSpiel. The output directory must be new. It writes the source archive, per-file source-integrity manifest, immutable launch contract and Batch specification.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_full_root_search.py \
  --run-name hunl-p368-full-root-search-20261221 \
  --output outputs/cloud-hunl-p368-full-root-search-20261221
```

Once prepared, submit exactly that bundle:

```bash
python3 -S tools/launch_full_root_search.py \
  --submit-prepared outputs/cloud-hunl-p368-full-root-search-20261221
```

The launcher verifies the plan and archive hashes, every archived source file, the checkpoint's immutable training-manifest checksum and generations, the output bucket's regional location, absence of the exact Batch job and absence of any output objects. Staging uses create-only generation preconditions. It does not overwrite an existing run, automatically retry a job, launch a monitor, or restart training. The worker independently verifies source bytes and P368 checkpoint provenance before loading weights. Batch releases the worker VM when the task exits; outputs remain in storage.

Dependency installation and downloads have a separate timeout against the original three-hour setup deadline, including a bounded termination grace. Worker initialisation consumes only the remaining setup allowance. The 16-hour task cap excludes queueing and provisioning. A hard timeout is a failure, even if some pairs completed. No performance result is promised in advance.

## Download analysis only

This uses the prepared plan's explicit file allowlist. It never recursively downloads the experiment prefix and does not include models, archives or logs.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 - <<'PY'
import json
from pathlib import Path
import subprocess
plan = json.loads(Path('outputs/cloud-hunl-p368-full-root-search-20261221/launch.json').read_text())
output = Path('outputs/hunl-p368-full-root-search-20261221-results')
output.mkdir(parents=True, exist_ok=True)
for name in plan['download_files']:
    result = subprocess.run(['gcloud', 'storage', 'cp', plan['uri'] + '/' + name,
                             str(output / name)], check=False)
    if result.returncode:
        print('Not available:', name)
PY
```

Optional files can be absent after setup failure. Check `cloud_status.json`, `report.json` and `summary.md` together; publication failure is not reported as successful completion. Inspect completed and incomplete samples, worker shutdown, root coverage, fallback frequency, accepted search weights, learning work, timing and memory diagnostics when interpreting strength.
