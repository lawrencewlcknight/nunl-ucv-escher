# P368: adding preflop search to the combined balanced-flop agent

This experiment compares the existing P368 agent with advanced search, the compiled parallel throughput-optimised solver, complete river sweeps and balanced flop search against the identical agent with additional preflop search. P368 remains frozen. The experiment changes preflop decisions only; it does not retrain the blueprint, modify the shared postflop solvers, or contact Slumbot/GTO Wizard.

The implementation is inspired by Modicum's current-round preflop search, but is an adaptation rather than a reproduction of Modicum. It retains four bilateral hidden continuation choices: P368 and fold-, call- and raise-biased versions. It does not claim to reproduce Modicum's ten generated responses or exact continuation play by our postflop search agent. That continuation-model mismatch remains an explicit limitation.

## Fixed study

| Setting | Contract |
| --- | --- |
| Candidate | `PreflopSearchPolicy`: combined balanced-flop agent plus preflop search |
| Control | Unchanged `CombinedBalancedFlopPolicy` |
| Blueprint | Verified P368, iteration 17,331, policy SHA256 `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Hardware | One `c4-standard-24`, two concurrent matches with disjoint 12-CPU sets |
| Inclusive decision limit | 60 seconds for both agents; 75-second hard watchdog |
| Postflop settings | Identical balanced flop, 1,048,576 late-round ceiling, 48 public rivers per complete turn sweep, 64 minimum complete sweeps, prior 64 and average delay 16 |
| Scoring | Exactly 12 hours after preparation, qualification and both match workers are ready |
| Sample | Fresh seat-swapped duplicate deals; no pilot, fixed hand target or score-dependent stopping |
| Main estimate | Candidate bb/100 with a descriptive 95% Student interval over complete duplicate pairs |
| Incomplete work | Cancel at the play deadline; retain partial pairs and decisions in diagnostics, exclude incomplete pairs from scoring |
| Seed | `20261224` |
| Restart / retries | None |

Preflop strategies use the 169 rank/suited starting-hand classes. Sampling, private-hand ranges and payoff accounting retain exact two-card combinations, opponent card conflicts and both players' continuation choices. The search ends at the end of the current preflop betting round. Its restricted action tree keeps fold/check-call, half-pot, pot and all-in choices, with up to two further raises and a 1,024-node structural guard; it is not the full no-limit action space. Reusable offline warm policies and validated payoff estimates are frozen before scoring; unsupported or unstable live search retains P368. A complete prepared strategy that passed the same support/stability requirements may also be reused when the public history, actor, legal action menu and normalized exact-combination beliefs of both players agree within 1e-12. Opening, facing a limp and facing an opening raise can match as first-decision states against the control's P368 preflop policy. The prepared reraised root is an isolated fresh-policy context: after a real earlier action by our agent, its committed strategy and unsmoothed own-action likelihood normally make the beliefs differ. It therefore usually cannot reuse that isolated certificate. Preflight includes a sequential own-commitment rejection check; passing isolated fixtures does not establish production reuse frequency.

At changed beliefs, the prepared counts cannot authorize play: the agent must pass fresh live admission or retain P368. Offline and live learning batches are reported separately. The preparation-batch counter sums each reused certificate's batches and does not represent newly performed or unique offline work; the preparation report records the actual offline solves. This is auxiliary tabular CFR preparation, not new neural-network training. The exact-card cache is deliberately small, so live hit rate is measured rather than presumed; missed cells use fresh rollouts. Cached values use randomized residual correction rather than treating a stored sample mean as exact.

Each match has separate ten-child preflop and ten-child flop rollout pools. Only the pool for the current street performs rollout work; native turn/river search runs in later decision phases inside the same CPU allocation. The 20 resident child processes per match do not provide 20 additional CPUs. Qualification includes both resident pools and their memory footprint; shutdown verifies match parents and rollout descendants.

## Preparation and admission

The task reserves independent budgets:

- Bootstrap, source verification and checkpoint staging: at most 1 hour.
- Offline preflop preparation: at most 4 hours, including held-out continuation validation.
- Engineering qualification: at most 45 minutes.
- Match worker initialization and kernel/pool warmup: at most 30 minutes.
- Scored play: exactly 12 hours.
- Shutdown, summaries and final publication: 30 minutes, with another 15 minutes for bounded preparation-artifact publication.

The Google Batch task cap is **19 hours**; queueing and provisioning are additional. Failure or overrun before play never silently shortens the 12-hour scoring window. Preparation and qualification must explicitly pass, identify the same checkpoint and frozen preparation manifest, and verify their workers stopped before scoring begins. The scored workers revalidate the prepared artifact. A failed gate produces diagnostic reports and zero scored hands.

Qualification tests actual preflop use within the 60-second allowance, distinguishing certified exact-belief preparation reuse from newly admitted live search, including opening, limped, raised and reraised situations. It checks the control against normalized P368 probabilities at preflop, shared postflop behavior at fixed work, payoff validation, resource allocation, deadlines and cleanup. Comparing normalized frozen reference probabilities against the unmodified played row retains the strict tolerance without the old float32 reference-mass mismatch.

Useful measurements include preflop deployment/fallback counts; support, stability and continuation precision; cache use and independent cache checks; preflop and postflop learning rounds; parent/rollout CPU; memory; and decision mean, median, minimum and maximum. Timing includes finalization. An exact-belief reuse can be much faster than 60 seconds; the allowance is a maximum, not a minimum computation requirement. The report distinguishes observed computation from configured worker counts and retains fallback outcomes in the study.

## Prepare and run

Local bundle generation is offline and standard-library-only; this command creates an immutable code/configuration bundle without launching cloud work. The separate four-hour preparation stage runs native solvers and neural inference on Google Batch:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 -S tools/launch_preflop_search.py \
  --run-name hunl-p368-preflop-search-20261218 \
  --output outputs/cloud-hunl-p368-preflop-search-20261218
```

After reviewing the plan, submit that exact bundle:

```bash
python3 -S tools/launch_preflop_search.py \
  --submit-prepared outputs/cloud-hunl-p368-preflop-search-20261218
```

Submission checks pinned P368 object generations and hashes, the full source archive and job definition, an unused destination prefix and absence of the job name. It cannot overwrite a previous experiment. Google Batch owns the VM lifecycle; there is no chat-based monitor or automatic extension.

## Analytical results only

`launch.json` includes an explicit `download_files` allowlist. Use it after the run:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 - <<'PY'
import json
from pathlib import Path
import subprocess
plan = json.loads(Path('outputs/cloud-hunl-p368-preflop-search-20261218/launch.json').read_text())
destination = Path('outputs/hunl-p368-preflop-search-20261218-results')
destination.mkdir(parents=True, exist_ok=True)
for name in plan['download_files']:
    subprocess.run(['gcloud', 'storage', 'cp', plan['uri'] + '/' + name,
                    str(destination / name)], check=True)
PY
```

The frozen preparation artifacts are preserved separately in Cloud Storage under `preparation-artifact/`: create-only uploads, full checksum verification and manifest last. They are excluded from analytical downloads.

The allowlist includes final reports, complete/partial hand journals, preparation and engineering summaries, design and source verification. It excludes model files, raw preparation caches, archives and logs. Some final analysis files may be absent if the run failed before evaluation; download the available failure reports individually in that case.

The achieved hand count is an outcome, not a target. Preflop search adds computation to most hands, so fewer complete pairs may finish than in the balanced-flop study. The fixed-time confidence interval is descriptive: longer hands can be censored at the deadline. No previous experiment's hands are pooled, and a positive first-run estimate does not establish statistical significance or guarantee stronger play against Slumbot.
