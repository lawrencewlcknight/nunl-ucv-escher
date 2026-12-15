# Four-worker P368 advanced-search benchmark against GTO Wizard

This is an inference-only Google Cloud Batch experiment. It freezes the same
P368 weights and advanced turn/river search used in the corrected 60-second
Slumbot experiment. Four isolated hand and search contexts reuse the existing
GTO Wizard researcher API adapter on one VM.
Preparation is offline; submission is a separate command. No training,
chat schedule, pilot or automatic Batch retry is introduced.

## Fixed design

| Setting | Value |
| --- | --- |
| Suggested run | `hunl-p368-advanced-gtow-parallel-20261214` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Worker VM | One `c4-standard-16`, 50 GB disk; four search subprocesses, one Torch thread each |
| Policy | P368, iteration 17,331; SHA-256 `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98` |
| Game | Heads-up no-limit, 200 BB, 50/100 blinds, stacks reset each hand |
| Sample | 8,000 fresh-hand attempts total: four fixed allocations of 2,000, no pilot |
| HTTP concurrency | At most four requests in flight, one per worker; request starts globally spaced by at least 0.5 seconds |
| Primary outcome | Per-hand server AIVAT, converted from chips to BB; mean bb/100 and 95% Student-t interval |
| Secondary outcome | Raw winnings, bb/100 and 95% interval |
| Search | P368 preflop/flop; advanced full-range turn/river solver |
| Decision allowance | 60 seconds cooperatively, including finalization reserve; committed P368 fallback |
| Independent watchdog | 75 seconds; reject unsent late action, stop, retain incomplete-hand accounting |
| Budgets | At most 96 hours benchmark within a 100-hour Batch task; not a runtime prediction |
| Publication | Every 120 seconds and at exit; Batch releases worker resources |

The 8,000-hand count is the chosen experiment sample, not a claim about a current
daily API quota. The [current benchmark FAQ](https://gtowizard.com/benchmark/)
lists 10,000 hands per day, 25,000 per week and 50,000 per month for each user
and game (checked 14 December 2026). Other use of the same account shares these
quotas; parallel workers do not multiply the allowance. Run this experiment
without other GTO jobs on that key, so account-scoped version metadata is
interpretable. The actual results come only from this run's
terminal hand responses, never the account's historical aggregate.

Plan for **approximately 12–24 hours**, provisionally. The corrected four-worker
Slumbot run (`hunl-p368-advanced-slumbot-fixed-20261213`) completed 6,518 hands
in 9.63 hours before a provider error, equivalent to about 11.8 hours for 8,000 hands at that observed throughput. GTO Wizard can
produce different betting trajectories and HTTP delays; this is an extrapolation,
not a measured GTO runtime. The 96-hour/100-hour limits remain safety bounds.

## Corrections and invariants

- Four independent clients and search subprocesses retain their own hand IDs,
  ranges, committed policies and action seeds. Each worker has a fixed allocation
  of 2,000 hand reservations; cancelled or unresolved attempts are never reassigned.
  The coordinator globally paces actual HTTP starts, including documented busy
  retries, and permits only one outstanding request per worker.
- The new runner explicitly selects **60s / 75s**, avoiding the old serial
  Slumbot wrapper's 30s / 45s defaults. `DEADLINE_FINALIZATION_REVISION=2`
  reserves time *inside* the search allowance to finalize a useful strategy.
  This is the corrected implementation, not the archived historical replica.
- The existing `AdvancedSearchAgent` and its full-range solver are reused. A
  separate parent process enforces the watchdog even if a native computation
  fails to return. A watchdog event is recorded as a censored duration, not a
  fabricated completed decision or zero-return hand.
- Search receives only our hole cards and public observations. The unchanged
  GTO adapter checks the server against OpenSpiel, including position labels,
  street, pot, stacks, actions and raise bounds. Exact observed bet amounts are
  preserved. Only the opponent's hypothetical-hand likelihoods use P368-based
  interpolation between legal raises; this is not knowledge of GTO's policy.
- Own committed action likelihoods are retained within each hand, including
  fallback. Search beliefs are explicitly reset between hands; consecutive
  identical cards/history cannot leak a previous hand's state.
- Every new-hand request is reserved durably before POST. Existing unfinished
  account hands are excluded. Ambiguous starts/outcomes, invalid scores,
  duplicate hand IDs, changed observed engine version or API errors stop the
  run without replacing the missing hand. Explicit provider busy responses
  retain the existing transport's bounded retry policy; uncertain POSTs are
  never blindly replayed.
- Reports include per-worker progress and unresolved attempts as well as
  all-attempt and completed-hand timing/diagnostics, mean,
  median, minimum, maximum, p95/p99, search acceptance/fallback counts, and
  unfinished-hand warnings. Missing hands can bias an incomplete sample.
- Model manifest and policy hashes are checked before any play. Search workers
  receive no API key. The key remains in parent-process memory and is excluded
  from reports. Analytical downloads exclude action logs, weights and archives.

This is an absolute external benchmark. A historical P368 result is an unpaired
comparison with possible engine/version changes, not proof of a causal search
improvement. GTO account/leaderboard totals can mix earlier policies; this code
does not register or rename a leaderboard entry.

## Prepare and submit

Use the repository's supported Python environment (Python 3.10–3.12 with the
project dependencies installed):

Check `python -c 'import sys; print(sys.executable, sys.version)'` first. A shell
alias such as `alias python=/usr/bin/python3` overrides Conda activation and can
select macOS Python 3.9. In that case invoke the environment's interpreter
explicitly for both commands below, for example
`/Users/lawrenceknight/miniconda3/envs/open_spiel/bin/python`. The launcher rejects
unsupported Python versions before loading the poker runtime. No change to the
search implementation or existing Conda environment is needed.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
/Users/lawrenceknight/miniconda3/envs/open_spiel/bin/python tools/launch_advanced_gtow.py \
  --run-name hunl-p368-advanced-gtow-parallel-20261214 \
  --output outputs/cloud-hunl-p368-advanced-gtow-parallel-20261214
```

Inspect the generated `launch.json` and `job.json`. The launcher pins the
source archive, policy, manifest, configuration, resource limits and result
allowlist. It rejects modified bundles, duplicate jobs and reused output
prefixes. Runtime revision 2 rejects every previously prepared serial bundle;
prepare the new parallel run in the fresh directory shown above. It stages only
the three immutable inference inputs into the Praxis run prefix before submission, avoiding cross-project access to model storage
from the VM.

The existing API key lives in Secret Manager in `clever-overview-399515`, secret
`gtowizard-benchmark-api-key`. This is independent of the Batch project. The
runtime service account
`494844078624-compute@developer.gserviceaccount.com` needs
`roles/secretmanager.secretAccessor` **on that secret**. If not already granted,
an administrator can grant it with:

```bash
gcloud secrets add-iam-policy-binding gtowizard-benchmark-api-key \
  --project clever-overview-399515 \
  --member='serviceAccount:494844078624-compute@developer.gserviceaccount.com' \
  --role='roles/secretmanager.secretAccessor'
```

The launcher never changes IAM or copies the secret. A missing permission fails
before live hands and produces a zero-play setup report. A different existing
secret can be selected at preparation with `--secret-project` and `--gto-secret`.
Do not put a literal API key in either argument.

Submit the reviewed immutable bundle:

```bash
/Users/lawrenceknight/miniconda3/envs/open_spiel/bin/python tools/launch_advanced_gtow.py \
  --submit-prepared outputs/cloud-hunl-p368-advanced-gtow-parallel-20261214
```

An unsuccessful submission must be inspected before using a new name. Never
resubmit the same prepared bundle blindly or restart an interrupted benchmark.

## Download analysis only

After completion, download the explicit six-file allowlist. A failed copy
exits rather than silently presenting old local files as fresh results:

```bash
/Users/lawrenceknight/miniconda3/envs/open_spiel/bin/python - <<'PY'
import json
from pathlib import Path
import subprocess
from hunl_escher.advanced_gtow_cloud import ANALYTICS_FILES

plan = json.loads(Path('outputs/cloud-hunl-p368-advanced-gtow-parallel-20261214/launch.json').read_text())
assert plan['download_files'] == list(ANALYTICS_FILES)
output = Path('outputs/hunl-p368-advanced-gtow-parallel-20261214-results')
for name in ANALYTICS_FILES:
    destination = output / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['gcloud', 'storage', 'cp', plan['uri'] + '/' + name,
                    str(destination), '--project', plan['project']], check=True)
PY
```

Full action journals remain in cloud storage for audit and are not part of this
download. No model, replay, source archive or startup log is downloaded.

## Interface references

- [Official researcher API schema](https://researcher.gtowizard.com/openapi.json)
- [Official reference client](https://github.com/gtowizard-ai/researcher-api-client)
- [GTO Wizard benchmark](https://gtowizard.com/benchmark/)

The current schema returns terminal raw winnings and AIVAT in user-perspective
chips. Its action endpoint accepts action and amount, not our policy weights.
Account version checks are metadata checks, not a per-hand engine attestation.
