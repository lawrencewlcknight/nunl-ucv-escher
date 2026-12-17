# P368: adaptive river stopping with protected turn budgets

This fresh exploratory experiment compares the existing compiled parallel
solver with an adaptive river-stopping version, using the frozen P368
checkpoint. The candidate checks whether further river computation still
changes the policy that will actually be played. Turn solving retains its
full allowance and the same sampling, betting tree and acceptance rules.
There is no training, Slumbot evaluation, pilot, historical pooling,
automatic extension or chat monitor.

The river diagnostic motivated this study: mean conditional gain versus P368
changed little between 2,048 and 8,192 iterations, despite falling
restricted-game error. Sixteen diagnostic positions do not establish a
plateau, full-game convergence or equivalent playing strength. This study
measures whether computation can be saved without an observed material loss
against a matched control; a wide confidence interval remains inconclusive.

| Setting | Fixed value |
| --- | --- |
| Run | `hunl-p368-adaptive-river-search-20261217` |
| Project / region | `praxis-citron-391817` / `us-central1` |
| Machine | One standard `c4-standard-24` |
| Resources | 24 vCPU, 84,000 MiB memory, 100 GB disk |
| Simultaneous matches | Two; 12 native solver threads per match |
| Torch / BLAS threads | One per match |
| Main sample | 500 duplicate pairs / 1,000 hands |
| Pairing | Same deal, agents swapping seats |
| Seed | `20261221` |
| Primary strength outcome | Candidate winnings versus control, bb/100 |
| Interval | Two-sided 95% interval across complete duplicate-pair means |
| Decision allowance | 60 seconds including checks and finalization |
| Outer watchdog | 75 seconds, as a failure guard |
| Shared late iteration ceiling | 1,048,576 |
| Shared turn samples | One public river card per update |
| Shared turn admission | At least 512 updates and existing board-coverage requirements |
| Shared turn observation points | 10, 20 and 40 seconds |
| Shared average delay / blueprint prior | 16 / 64 iterations |
| Solver memory / node limits | 16 GiB / 2,147,483,647 nodes |
| Total task cap | 43,200 seconds / 12 hours, including setup |
| Engineering preflight cap | 1,800 seconds inside the total cap |
| Final publication reserve | 900 seconds inside the total cap |
| Automatic retries | Zero |

The provisional estimate is **8–10 hours plus provisioning and queue time**.
It is not a guarantee that all 1,000 hands finish. Bootstrap, dependencies,
checkpoint transfer, compilation, engineering checks, scored play and
publication all consume the same 12-hour allowance. Incomplete samples are
reported explicitly, and no extra job is started automatically.

## Candidate and matched control

Both use `AdaptiveRiverSearchPolicy`; the control has `adaptive_enabled=False`.
This preserves identical observational turn instrumentation. Their serialized
configurations differ only in `adaptive_enabled`. The underlying compiled
solver, P368 weights, ranges, preflop/flop policy, betting tree, turn update
schedule, mixture prior and decision allowance remain shared.

Both receive the common 1,048,576-iteration ceiling instead of the historical
65,536 ceiling. The control therefore represents the existing compiled
algorithm under this documented ceiling and common instrumentation, rather
than an exact replay of the historical configuration.

Candidate river checks begin after 1,024 completed iterations, then 2,048,
4,096 and subsequent doublings. The existing solver is resumed between checks.
Early stopping requires two consecutive qualified checkpoint comparisons:

- Absolute restricted-game NashConv at most **0.01 bb** for the strategy with
  the actual deployed root mixture.
- Maximum root-policy total variation at most **0.01** across all plausible
  private holdings, rather than only the actual cards.
- The existing blueprint-relative acceptance conditions remain satisfied.

The initial snapshot alone cannot establish stability. Difficult or
uncertified rivers keep solving within the 60-second deadline. Checks and
policy finalization consume that same deadline; unfinished learning updates
cannot enter the played strategy.

The blueprint mixture depends on completed iterations, so stopping earlier
also changes how much P368 is retained. The certificate and stability checks
must therefore inspect the published mixture, not just the raw averaged
search strategy. Root actions omitted from the search tree are represented
in the diagnostic certificate using P368 continuation strategies. This
expands diagnostic best-response support without changing the played search
tree. It remains a restricted-game calculation conditional on inferred
ranges, and provides no full-game exploitability guarantee.

The stopping thresholds are predefined engineering choices. They are not
optimized from scored results. The procedure must not stop based on the
actual private hand, current winnings or a statistical-significance threshold.

Saved river time is **not reallocated to earlier turns**. Turns already receive
up to 60 seconds, and a later river cannot supply computation retrospectively.
This experiment tests an efficiency/strength tradeoff. Shared turn snapshots
measure whether strategies continue changing near the deadline and help
identify useful targets for a future explicit allocation scheme.

## Engineering gates and analysis

Before scoring, a bounded engineering preflight checks the actual P368
implementation, incremental-versus-uninterrupted solver behavior, deadline
cancellation and immutable commitments. Its fixed-position longer-budget
comparisons inspect whether early-stopped policies subsequently drift; a
longer solve is a reference, not ground truth. The configuration cannot be
changed automatically to make a failed gate pass.

No scored hand starts without explicit `PASS`, `admission_gate_passed=true`
and `workers_stopped=true`. A missing or failed gate produces
`QUALITY_GATE_FAILED` and zero scored hands. Engineering positions are not
excluded pilot games. They and their measurements are published in
`engineering_preflight.json`.

The reports separate playing strength from engineering outcomes: decision
latency and CPU time by street, completed iterations, adaptive-check cost,
early-stop frequency, residuals, root-policy changes, fallback rates and
complete/partial samples. A 50% reduction in river compute is an engineering
target, not a completion condition or prediction. Two 12-thread workers do
not imply that all 24 cores remain busy.

Duplicate-pair confidence intervals use complete pairs only. Completed pairs
containing fallbacks remain in the main sample; unfinished pairs are retained
as partial diagnostics and never silently counted as independent complete
pairs. A nonsignificant result does not establish equivalence. Completion
requires verified worker shutdown. Publication or shutdown failures cannot
be reported as successful completion.

## Local validation

The new experiment and affected solver regression suite passed **254 tests**.
Two isolated decisions using the SHA-256-verified P368 checkpoint deployed search
and preserved exact immutable action commitments: a river in **58.51 seconds**
(34,069 completed iterations) and a turn in **59.64 seconds** (2,808 updates).
Turn snapshots were recorded at 10, 20, 40 seconds and finalization.

The river did **not** stop early. At its 32,768-update checkpoint, the original
restricted-profile NashConv was approximately 0.000254 bb, while the diagnostic
with all legal root actions and the actual mixture was approximately 0.6092 bb;
maximum all-hand root total variation was approximately 0.4004. This fixed-position
observation shows why the stricter gate can retain the full allowance despite
a small original restricted-game residual. It is not evidence of a full-game
exploitability value, a playing-strength gain, or demonstrated compute savings.
No thresholds were changed in response. Production Linux CPU-affinity and
concurrent-machine preflight remains mandatory at Batch startup.

## Offline preparation and explicit submission

Preparation uses only the standard library, performs no cloud mutation and
refuses to overwrite an existing bundle. Freeze implementation and validation
before preparing the final bundle.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 -S tools/launch_adaptive_river.py \
  --run-name hunl-p368-adaptive-river-search-20261217 \
  --output outputs/cloud-hunl-p368-adaptive-river-search-20261217
```

The source is frozen P368, outer iteration 17,331, with policy SHA-256
`7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`
and training-manifest SHA-256
`541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
Pinned generations for `continuation.json`, `P368.json` and `P368.pkl` are
retained. The worker checks provenance, final recovery verification, the P368
marker and `objective_mass` policy grouping before loading weights.

The prepared source, job and plan are SHA-256 bound. The source archive
includes native source for compilation but excludes models, compiled
binaries, credentials and logs. Submission is a separate explicit action:

```bash
python3 -S tools/launch_adaptive_river.py \
  --submit-prepared outputs/cloud-hunl-p368-adaptive-river-search-20261217
```

Submission revalidates the immutable bundle and pinned remote manifest,
rejects an existing job or occupied output prefix, and copies inputs with
create-only generation conditions. The frozen model and prior parallel,
throughput, flop, sweep and robust-range runs are protected from output
overlap. Batch releases its worker resources when the single task stops.

## Download analytical files only

Use the plan's explicit download allowlist. Model inputs, source archives,
Batch logs and progress journals are excluded. Some files can be absent after
a setup failure; do not recursively download the experiment prefix.

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 - <<'PY'
import json
from pathlib import Path
import subprocess

run = 'hunl-p368-adaptive-river-search-20261217'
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
