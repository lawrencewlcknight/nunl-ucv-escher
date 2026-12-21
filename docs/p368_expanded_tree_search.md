# P368 expanded turn/river tree experiment

Run `hunl-p368-expanded-tree-search-20261221` compares an expanded-tree agent against the current Combined agent. Both use frozen P368, advanced turn/river search, the compiled parallel solver, throughput optimisation and coordinated river sweeps. There is no training or Slumbot play.

The candidate evaluates **every distinct legal canonical P368 action throughout the turn and river tree, below the existing two-raise cap**. This includes minimum raises and double-pot bets when distinct and legal. Coverage applies to all compatible hypothetical private holdings, not only the actual hand. Aliased native bets remain one canonical action. Work must complete before it can affect a played strategy; incomplete or failed search returns and commits P368. The earlier full-root experiment and its prepared artifacts remain unchanged.

The candidate receives **300 seconds per decision and a 32 GiB solver memory-accounting cap**, while the control retains **60 seconds and 16 GiB**. This tests the complete proposed agent: a richer tree with additional compute and memory. It does not isolate the causal effect of action-menu expansion or compare agents at matched compute. More complete search is not guaranteed to increase playing strength.

The existing cap counts **two aggressive actions, including bets and raises, from the searched root on each street**; it resets on a future street. At cap-boundary nodes only fold/check-call remains. It does not mean two additional raises after an initial bet. This cap and uniform initialization of future river strategies are unchanged. This is neither an unlimited future game tree nor an enumeration of every integer-chip bet. Existing dynamic deployment weighting, river certification, committed action likelihoods, conservative fallback and deadline finalisation are retained. Preflop and flop remain frozen P368 in both arms.

| Setting | Fixed specification |
|---|---|
| Candidate / control | `ExpandedTreeSearchPolicy` / `CombinedSearchPolicy` |
| Play | 24 hours after qualification and both match workers are ready |
| Sample | Dynamic complete duplicate pairs, swapping seats; no pilot or fixed hand target |
| Compute | One `c4-standard-24`, 24 vCPUs, 90 GiB physical RAM; 84,000 MiB Batch allocation |
| Parallelism | Two simultaneous matches; 12 disjoint topology-aware native threads per decision; Torch/BLAS one thread |
| Candidate decision | 300 seconds including a 15-second finalisation reserve withheld before tree construction; independent 330-second watchdog |
| Control decision | 60 seconds including finalisation; independent 75-second watchdog |
| Solver memory caps | Candidate 32 GiB; control 16 GiB, with Python/native overhead additional |
| Shared search budgets | 1,048,576 ceiling; 64 complete turn sweeps minimum; 48 public river cards per sweep |
| Task cap | 28 hours: up to 3 hours setup, 24 hours play, 1 hour shutdown/summary/publication |
| Engineering qualification | At most 2 hours, inside the 3-hour setup allowance |
| Worker initialisation | At most 30 minutes, inside the 3-hour setup allowance |
| Compute location | `praxis-citron-391817`, `us-central1` |
| Storage | Regional `europe-west1`; actual bucket location verified before submission |

The initial planning estimate is **about 1,200 hands**, with a provisional **900–1,500 hand range**. This is not a sample-size target or guarantee: the number completed depends on betting paths, search acceptance, solver work and decision latency. Neither stopping nor parameters adapt to observed winnings.

Within a match, the agents make decisions sequentially. Two simultaneous candidate solves have at most 64 GiB of solver-accounted memory in total. Python objects, models, runtime memory and other native allocations are additional; the memory cap is not a whole-process RSS guarantee. Memory diagnostics and fallback remain part of the report.

Every completed duplicate pair contributes to the main study. At the play deadline, in-flight work is cancelled and recorded separately, workers are stopped and verified, results are summarised and allowlisted analytics are published. The primary result is candidate winnings in bb/100 with a pair-based 95% interval. Because play is time-limited, completed-pair intervals are descriptive: unfinished pairs and time censoring remain explicit. Historical experiments are not pooled.

Engineering qualification is not a pilot: it plays no scored hands and changes neither candidate nor parameters. It verifies numerical behaviour, legal action coverage, cancellation/fallback and committed policies. Throughput and deployment rates are diagnostic; there is no speed-ratio acceptance gate. A failed or incomplete correctness gate starts no scored play. Preparation and setup do not shorten the 24-hour scoring period.

## Prepare and submit

Preparation is offline and works without importing Torch or OpenSpiel. The output directory must be new. It writes the source archive, per-file source-integrity manifest, immutable launch contract and Batch specification.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_expanded_tree_search.py \
  --run-name hunl-p368-expanded-tree-search-20261221 \
  --output outputs/cloud-hunl-p368-expanded-tree-search-20261221
```

Once prepared, submit exactly that bundle:

```bash
python3 -S tools/launch_expanded_tree_search.py \
  --submit-prepared outputs/cloud-hunl-p368-expanded-tree-search-20261221
```

The launcher verifies the plan and archive hashes, every archived source file, the checkpoint's immutable training-manifest checksum and generations, the output bucket's regional location, absence of the exact Batch job and absence of any output objects. Staging uses create-only generation preconditions. It does not overwrite an existing run, automatically retry a job, launch a monitor, or restart training. The worker independently verifies source bytes and P368 checkpoint provenance before loading weights. Batch releases the worker VM when the task exits; outputs remain in storage.

Dependency installation and downloads have a separate timeout against the original three-hour setup deadline, including a bounded termination grace. Qualification and worker initialisation consume only the remaining setup allowance. The 28-hour task cap excludes queueing and provisioning. A hard timeout is a failure, even if some pairs completed. No performance result is promised in advance.

## Download analysis only

This uses the prepared plan's explicit file allowlist. It never recursively downloads the experiment prefix and does not include models, archives or logs.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 - <<'PY'
import json
from pathlib import Path
import subprocess
plan = json.loads(Path('outputs/cloud-hunl-p368-expanded-tree-search-20261221/launch.json').read_text())
output = Path('outputs/hunl-p368-expanded-tree-search-20261221-results')
output.mkdir(parents=True, exist_ok=True)
for name in plan['download_files']:
    result = subprocess.run(['gcloud', 'storage', 'cp', plan['uri'] + '/' + name,
                             str(output / name)], check=False)
    if result.returncode:
        print('Not available:', name)
PY
```

Optional files can be absent after setup failure. Check `cloud_status.json`, `report.json` and `summary.md` together; publication failure is not reported as successful completion. Inspect completed and incomplete samples, worker shutdown, action coverage, fallback frequency, accepted search weights, learning work, timing and memory diagnostics when interpreting strength.
