# P368 public-belief policy/value search experiment

This experiment trains auxiliary public-belief value and policy networks, then
compares the resulting ReBeL-inspired search player directly against corrected
`AdvancedSearchPolicy`. The P368 blueprint (iteration 17,331) stays frozen.
The complete pipeline runs independently as one bounded Google Batch job; it
creates no chat schedule and runs no Slumbot or GTO Wizard games.

## Comparison

| Component | Candidate: ReBeL-inspired search | Control: corrected advanced search |
|---|---|---|
| Frozen blueprint | P368 | Same P368 |
| Auxiliary model | Learned public-belief policy/value model, validated before play | None |
| Search | Full-range, public-belief-conditioned depth-limited resolving | Existing advanced turn/river search, including deadline/finalization correction |
| Early streets | Search when learned support and maturity requirements permit; fallback otherwise | P368 blueprint |
| Private information | Acting player's hand and public observation only | Same |
| Decision allowance | 30 seconds | 30 seconds |
| Independent safety guard | 45 seconds | Same |

The control is the advanced player, **not** persistent-only search. Its off-menu
opponent-likelihood adapter retains exact public bet amounts while interpolating
blueprint likelihoods for unseen sizes. Both arms share the same P368 checkpoint,
deal distribution, evaluation budget and deadline correction. The experiment
compares complete algorithms; it does not isolate only one architectural change.

The new implementation follows the ReBeL public-belief-state idea: a value or
policy estimate depends on public information and both private-hand ranges.
Training starts from seeded teacher positions and uses staged self-play to extend
its data. Depth-limited solving uses a CFR-D-style continuation update, **not
CFR-AVG**. This is a bounded HUNL research implementation, not the official
ReBeL poker implementation, a reproduction of its training scale, or evidence
that search is already stronger. Approximate continuation values, restricted bet
sizes, finite teacher budgets and limited public-belief coverage remain risks.
The saved training configuration and curriculum report record the actual stages,
accepted teacher data, fitting and held-out checks.

## Learning and belief procedure

The network observes the public cards, exact betting history, legal native
actions, stack/pot information and both 1,326-entry private-hand range vectors.
Its two value heads predict conditional returns in big blinds for every holding.
It never receives either player's actual private cards as privileged input.
Card conflicts are handled exactly, and joint-weighted values are projected to
zero sum. A shared 128-wide GeLU/LayerNorm context encoder and 64-wide hand
encoder feed value and native-action policy heads. Value training uses
pot-normalized Huber loss; policy training uses probability mean-squared error.
Zero-own-reach hands retain counterfactual supervision when compatible opponents
exist. Existing UCV-ESCHER critics and optimizer states are not reused.

The fixed curriculum contains:

1. 128 reachable roots in each of seven street/phase strata. Public trajectories
   mix P368, uniform and check/call behavior and admit additional exact native
   bet sizes. Separate terminal river and turn teachers supply initial labels.
   Each persistent turn teacher also contributes up to 16 descendant policy
   targets, prioritizing concentrated ranges induced by its solved strategies.
2. Frozen stage snapshots supply chance integration, then flop targets, then
   preflop targets. Early labels are bootstrapped, not exact equilibrium values.
3. Three generations of 256 search-guided self-play hands, with one exploring
   seat, expand an 8,192-record replay reservoir. Each fit uses 20 epochs.
   Half the replay capacity is reserved for value-bearing roots, balanced across
   public phases, so numerous policy-only descendants cannot crowd them out.
4. Independent teacher comparison, terminal rollout calibration, policy error
   and support checks on 16 held-out public roots per stratum. Every teacher
   descendant and self-play target is filtered against held-out flop families
   and preflop histories before entering replay.

Teachers require at least 512 complete iterations. River/early strong teachers
have a 120-second cap; terminal turn teachers have a separate 600-second cap
with 45 seconds reserved for target export. A turn target integrates all 48
possible public river-card proposals with exact private-card blocker correction.
Labels from an unfinished or immature teacher are rejected. The per-root caps
remain inside the overall 96-hour training/validation limit.

Each search iteration updates all compatible hands and refreshes leaf values
using **both current realization ranges**. Flop and turn search stop immediately
before the next public card; river search uses terminal utilities. The policy
head initializes every local decision node. Policy-proportional initial regrets
retain that prior beyond the first visit; this is an explicit adaptation, not
the best-response-based initialization of ReBeL Appendix J.

Deployment samples a complete iteration with linear iteration weights and keeps
that same strategy profile for the entire betting round. Both seats' observed
actions update beliefs using this retained profile; later searches cannot
rewrite earlier own commitments. If play leaves the retained tree, a belief is
unsupported, or a solve is immature, P368 takes over for the rest of that hand.
The next hand starts fresh. This prevents a fallback action from silently
creating a fictitious learned-search posterior.

The support envelope is an empirical per-stratum check on public economics,
range concentration and compatible mass. It cannot detect every distribution
shift. Validation uses public roots as independent units and checks each seat's
bias separately; opposing seat errors cannot cancel. Terminal rollout estimates
record their own sampling error and finite search budget. These gates measure
calibration on the sampled distribution, not full-game exploitability.

Primary references: [ReBeL paper, §§5–6 and Appendices I–J](https://arxiv.org/pdf/2007.13544)
and [official Liar's Dice repository](https://github.com/facebookresearch/rebel).
The poker-specific network, game adapter and training pipeline here are new code.

## Validation and artifact boundary

Independent value, policy, rollout and support reports are mandatory analytical
outputs. Held-out checks are separate from fitting data. The training pipeline
must return `READY` and `quality_gate.passed=true` before any evaluation game
starts. A failed or incomplete gate publishes the available reports and ends the
job without a head-to-head result. Gate success is an empirical prerequisite, not
a proof of low exploitability or improved playing strength.

Accepted learned files are checksummed in a manifest tied to the exact P368
blueprint. The coordinator and each evaluation worker reload and validate the
manifest before using the model. Learned weights go to the separate `learned/`
cloud prefix; analytical downloads exclude that prefix, raw training datasets,
model files, logs and archives. P368 itself is never overwritten or retrained.

P368 policy SHA-256:
`7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`.
The source continuation manifest is also pinned by the launcher.

## Cloud and inference design

| Setting | Value |
|---|---|
| Suggested run name | `hunl-p368-rebel-search-20261211` |
| Project / region | `clever-overview-399515` / `europe-west1` |
| Machine | `c4-standard-16`, 56,000 MiB, 150 GB boot disk |
| Provisioning / retries | Standard, zero automatic retries |
| Evaluation compute | Four processes, four Torch/native/BLAS threads each |
| Auxiliary training and validation cap | 96 hours |
| Head-to-head cap | 24 hours |
| Whole task cap | 124 hours, including setup and publication |
| Final publication reserve | 900 seconds inside the whole-task cap |
| Excluded pilot | 16 independent two-hand groups |
| Confirmatory target | Frozen after pilot; 500–10,000 groups |
| Independent observation | Mean of two seat-swapped hands sharing one deal |
| Main endpoint | Candidate winnings against control, in bb/100 |
| Confidence / planning | 95% interval; planned 80% power for 2 bb/100 |
| Seed | `20261211`; independent pilot and confirmation streams |

The runtime figures are limits, not a completion forecast. Teacher generation or
validation may exhaust the 96-hour budget, and a stringent quality gate may reject
the learned models. Training and teacher generation can have different CPU
utilization from the four simultaneous evaluation processes; the experiment does
not claim published ReBeL-scale training throughput.

The excluded pilot freezes sample size using variance and throughput, never the
score. Only completed two-hand groups enter the main estimate. Pilot data and
partial groups remain separate. A time-limited sample can select shorter hands,
so its confidence interval is descriptive. If the candidate never applies
search, the result is `SEARCH_NEVER_APPLIED`, not evidence for the learned solver.

Decision diagnostics include mean, median, minimum, maximum, 95th percentile,
counts above 30 and 45 seconds, and street-level timing. The 30-second budget is
cooperative; delayed native calls are additionally guarded by a Unix timer and a
coordinator watchdog. A 45-second breach stops evaluation and preserves partial
evidence. These safeguards do not provide a hard real-time guarantee.

Completed groups are written incrementally to analytical JSONL files and
published every two minutes. Interrupted reports retain completed observations,
exclude pilot data from the main score, and label incomplete results explicitly.
Final publication is mandatory. Batch releases worker resources when the task
ends; it does not automatically restart the experiment.

## Prepare and submit

Preparation is offline and creates a new directory containing an immutable
source archive, launch manifest, shell script and Batch specification. It does
not create cloud resources:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_rebel_search.py \
  --run-name hunl-p368-rebel-search-20261211 \
  --output outputs/cloud-hunl-p368-rebel-search-20261211
```

After reviewing the prepared experiment, explicit submission is:

```bash
python3 tools/launch_rebel_search.py \
  --submit-prepared outputs/cloud-hunl-p368-rebel-search-20261211
```

Submission checks all prepared hashes and the current pinned experiment contract,
verifies the remote P368 manifest, rejects an existing Batch name or nonempty
output prefix, and conditionally creates the cloud launch record before uploading
the archive and submitting. Do not reuse a previous run name to rerun a failure.

## Download analytical files only

The prepared manifest contains the fixed analytical allowlist. This script copies
only those named files, preserving their subdirectories. Files absent because a
stage has not run are reported and skipped; no wildcard download is used.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 - <<'PY'
import json
from pathlib import Path
import subprocess

bundle = Path('outputs/cloud-hunl-p368-rebel-search-20261211')
plan = json.loads((bundle / 'launch.json').read_text())
destination = Path('outputs/hunl-p368-rebel-search-20261211-results')
for name in plan['download_files']:
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or relative.suffix not in ('.json', '.jsonl'):
        raise ValueError('Unexpected analytical path: ' + name)
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(['gcloud', 'storage', 'cp', plan['uri'] + '/' + name, str(target)])
    if result.returncode:
        print('Not downloaded (check the error above):', name)
print('Analytical destination:', destination.resolve())
PY
```

Read `report.json` and `cloud_status.json` first, followed by the training gates
and `evaluation/report.json`. A Batch terminal state alone does not establish
that the intended training, validation and comparison all completed.
