# P368 Range/DCFR v2 against Slumbot

These are two independent, private benchmarks. Each targets **8,000 newly settled hands** with no pilot, training or historical pooling.

| Study | Google Batch job | Opponent model |
| --- | --- | --- |
| General | `hunl-p368-range-dcfr-v2-general-slumbot-20261229` | Frozen general v2 predictor |
| Specialist | `hunl-p368-range-dcfr-v2-specialist-slumbot-20261229` | Same predictor with the previously fitted Slumbot calibration at scale 1 |

Both agents use the same offline preflop DCFR table, P368 on the flop, discounted CFR with coordinated sweeps over all 48 public river candidates on the turn, and CFR+ on the river. Search retains its 60-second allowance including finalisation, a 75-second watchdog and the original acceptance and mixture rules. The table interpolates supported open sizes. Unsupported histories return to P368. Range reconstruction retains the action probabilities actually deployed on earlier decisions.

Each job stages the P368 checkpoint, the shared first-generation range model and verification report, the preflop table and exactly one v2 predictor. The general worker has no private offsets. Neither job stages previous match journals. The two jobs use independent action-sampling seeds and server deals.

## Launch

Run from the HUNL repository with an authenticated Google Cloud CLI.

```sh
python3 -S tools/launch_range_v2_slumbot.py --submit
```

Omit `--submit` for local preparation only. The launcher checks both plans and stages both sets of inputs before submitting the Batch jobs concurrently. Google schedules their VMs independently. You can close the terminal once both submissions are confirmed. The jobs need 96 vCPUs in total when both are running.

Repeat the command from the same checkout to check existing jobs without duplicating them. The launcher verifies the remote plans before reattaching and refuses unrelated active Slumbot jobs. It never retries failed jobs. Individual submissions through the single-job launcher retain the original overlap restriction.

## Compute and reporting

Each job runs one `n4d-custom-48-32768` in `praxis-citron-391817`, `us-central1`. The VM has 48 vCPUs and 32 GiB of RAM. Batch requests 28 GiB for the task. Four simultaneous hands each have a dedicated set of 12 vCPUs. Each job independently serialises requests with a minimum 0.5-second interval. At most two requests can be in flight across both jobs. Each job allows up to three hours for setup, 36 hours for play and 15 minutes for publication. The launcher verifies regional `europe-west1` storage before staging.

Preflight checks the preflop table, flop behaviour and committed probabilities, tests native search, and requires each worker to deploy turn DCFR on a fixed position. Ambiguous hands are discarded and replaced with fresh deals. Rate limits, certificate errors or three consecutive provider failures stop play. Preserve discard counts and report any incomplete sample explicitly.

Outputs go to `gs://praxis-citron-391817-fhp-escher-results/hunl/<job-name>/`. Review `benchmark/report.json`, `benchmark/hand_results.jsonl`, `benchmark/decision_times.jsonl` and `benchmark/resource_preflight.json`. Each local launch plan lists the analytical files in `download_files`. Report each agent's raw bb/100 and 95% interval separately. Estimate specialist minus general with independent samples. The matches do not share deals and Slumbot's version is unverified.
