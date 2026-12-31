# P368 Range/DCFR v2 against Slumbot

The original two independent, private benchmarks each target **8,000 newly settled hands** with no pilot, training or historical pooling. Separate extensions add 8,000 hands each for [General](#general-agent-extension) and [Specialist](#specialist-agent-extension). The [final pair](#final-4000-hands-per-agent) adds 4,000 more hands per agent.

| Study | Google Batch job | Opponent model |
| --- | --- | --- |
| General | `hunl-p368-range-dcfr-v2-general-slumbot-20261229` | Frozen general v2 predictor |
| Specialist | `hunl-p368-range-dcfr-v2-specialist-slumbot-20261229` | Same predictor with the previously fitted Slumbot calibration at scale 1 |

Both agents use the same offline preflop DCFR table, P368 on the flop, discounted CFR with coordinated sweeps over all 48 public river candidates on the turn, and CFR+ on the river. Search retains its 60-second allowance including finalisation, a 75-second watchdog and the original acceptance and mixture rules. The table interpolates supported open sizes. Unsupported histories return to P368. Range reconstruction retains the action probabilities actually deployed on earlier decisions.

Each job stages the P368 checkpoint, the shared first-generation range model and verification report, the preflop table and exactly one v2 predictor. The general worker has no private offsets. Neither job stages previous match journals. The two jobs use independent action-sampling seeds and server deals.

## Launch the original pair

Run from the HUNL repository with an authenticated Google Cloud CLI.

```sh
python3 -S tools/launch_range_v2_slumbot.py --submit
```

Omit `--submit` for local preparation only. The launcher checks both plans and stages both sets of inputs before submitting the Batch jobs concurrently. Google schedules their VMs independently. You can close the terminal once both submissions are confirmed. The jobs need 96 vCPUs in total when both are running.

Repeat the command from the same checkout to check existing jobs without duplicating them. The launcher verifies the remote plans before reattaching and refuses unrelated active Slumbot jobs. It never retries failed jobs. Individual submissions through the single-job launcher retain the original overlap restriction.

## General agent extension

`hunl-p368-range-dcfr-v2-general-slumbot-8k-20261230` plays **8,000 additional settled hands** against Slumbot. It uses the same general predictor, offline preflop table, P368 checkpoint, search settings, hardware and time limits as the first general match. Four new anonymous sessions start with action seeds 36830101–36830104. The extension uses no Slumbot calibration, training or pilot hands.

From the HUNL repository, prepare the job once. Skip this command if the local bundle already exists.

```sh
python3 -S tools/launch_range_dcfr_search.py --study slumbot-v2-general-8k
```

Submit the prepared extension alone with the following command.

```sh
python3 -S tools/launch_range_dcfr_search.py --submit-prepared outputs/cloud-hunl-p368-range-dcfr-v2-general-slumbot-8k-20261230
```

The launcher checks for active Slumbot jobs and an unused destination. It stages only the original general report and per-hand results as historical data, separate from the policy inputs. The worker checks both files against their original checksums before requesting a deal.

Use `benchmark/report.json` and `benchmark/hand_results.jsonl` for the fresh sample. After worker shutdown, `benchmark/cumulative_report.json` reports both matches separately and pools their individual returns for a descriptive **16,000-hand** estimate and 95% interval. The extension was chosen after seeing the first result. Only settled hands count. Check the discard and completion fields before interpreting a partial run.

## Specialist agent extension

`hunl-p368-range-dcfr-v2-specialist-slumbot-8k-20261230` plays **8,000 additional settled hands** with the same P368 checkpoint, offline preflop table, Slumbot-specific predictor (`private.npz`, calibration scale 1), solver and hardware as the original Specialist match. It uses four fresh action-sampling streams (36830201–36830204). There is no refitting or pilot play.

Prepare the local bundle once. Skip this step if the directory already exists.

```sh
python3 -S tools/launch_range_dcfr_search.py --study slumbot-v2-specialist-8k
```

To submit only the Specialist extension, run the following command. The optional `--alongside-general-extension` flag permits overlap with the existing General extension after comparing its remote launch plan with the validated local bundle. It never starts or restarts General. Omit the flag to require an idle Slumbot queue.

```sh
python3 -S tools/launch_range_dcfr_search.py \
  --submit-prepared outputs/cloud-hunl-p368-range-dcfr-v2-specialist-slumbot-8k-20261230 \
  --alongside-general-extension
```

The primary result in `benchmark/report.json` covers only the new hands. The worker verifies the original Specialist report and per-hand results before play, keeping them separate from policy inputs. After workers stop, `benchmark/cumulative_report.json` reports both Specialist samples and the descriptive 16,000-hand result with a 95% interval. General hands never enter that total. Check completion and discarded hands before drawing conclusions.

## Final 4,000 hands per agent

These two private jobs cover hands 16,001–20,000 in each series. Each uses
the same predictor, calibration, preflop table, P368 checkpoint and search
settings as its previous two matches. The launcher packages the original
v2 Slumbot adapter from the December 30 matches. It checks the adapter and
the underlying solver sources against their SHA-256 digests.

| Agent | Batch job | Fresh action seeds |
| --- | --- | --- |
| General | `hunl-p368-range-dcfr-v2-general-slumbot-4k-20261231` | 36831201–36831204 |
| Specialist | `hunl-p368-range-dcfr-v2-specialist-slumbot-4k-20261231` | 36831301–36831304 |

From the repository root, prepare and check both bundles offline with the
first command. The second command stages the inputs and submits the two
jobs concurrently. Either job can also be submitted individually using
`tools/launch_range_dcfr_search.py --submit-prepared outputs/cloud-<job-name>`.

```bash
python3 -S tools/launch_range_v2_slumbot.py --final-4k
python3 -S tools/launch_range_v2_slumbot.py --final-4k --submit
```

Repeat the paired command to reconnect to existing jobs. A matching live
counterpart can overlap after its remote plan is verified. Other active
Slumbot jobs block submission. Allow these matches to finish before the
separate v3 handoff checks for an idle Slumbot queue.

Each job checks the two earlier reports and their individual hand journals
using pinned generations, sizes and SHA-256 digests. Historical hands stay
outside the policy inputs. No training, calibration updates or pilot play
take place. Only settled hands count. Discarded attempts are recorded.

The primary result in `benchmark/report.json` covers the new 4,000 hands.
After worker shutdown, `benchmark/cumulative_report.json` reports each
sample separately and calculates bb/100 and a descriptive 95% interval
from all individual settled returns for that agent. A full sample requires
8,000 + 8,000 + 4,000 hands. If play stops early, the report records the
actual count and labels the pooled sample incomplete.

## Compute and reporting

Each job runs one `n4d-custom-48-32768` in `praxis-citron-391817`, `us-central1`. The VM has 48 vCPUs and 32 GiB of RAM. Batch requests 28 GiB for the task. Four simultaneous hands each have a dedicated set of 12 vCPUs. Each job independently serialises requests with a minimum 0.5-second interval. At most two requests can be in flight across both jobs. Each job allows up to three hours for setup, 36 hours for play and 15 minutes for publication. The launcher verifies regional `europe-west1` storage before staging.

Preflight checks the preflop table, flop behaviour and committed probabilities, tests native search, and requires each worker to deploy turn DCFR on a fixed position. Ambiguous hands are discarded and replaced with fresh deals. Rate limits, certificate errors or three consecutive provider failures stop play. Preserve discard counts and report any incomplete sample explicitly.

Outputs go to `gs://praxis-citron-391817-fhp-escher-results/hunl/<job-name>/`. Review `benchmark/report.json`, `benchmark/hand_results.jsonl`, `benchmark/decision_times.jsonl` and `benchmark/resource_preflight.json`. Each local launch plan lists the analytical files in `download_files`. Report each agent's raw bb/100 and 95% interval separately. Estimate specialist minus general with independent samples. The matches do not share deals and Slumbot's version is unverified.
