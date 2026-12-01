# HUNL P296 plus 72 active hours

One autonomous Google Cloud Batch job continues the verified P296 full learning
state to P368. It preserves the corrected average-policy grouping, archived
trainer, network sizes, replay capacities, encoder, action abstraction, training
schedule and random state. There are no Slumbot/GTO calls or chat automations.
Preparation alone does not launch paid work.

## Verified starting point

- Source: `gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p224-plus72-batch-20261128`.
- P296 iteration **14065**, full recovery `training/state_014065`.
- Policy SHA-256: `2a40bdc2a5b090d79a48a85a07424b0e4846cab810fea9f06e7636215e2576a7`.
- Trainer fingerprint: `b4510da50376a69972b2420cd7f5f2d7193291d61fc1624b457b817298b1704b`.
- Archived trainer SHA-256: `323c92b4e35dac18205abee34d78b445c1ad3552e70758b9dd49bff5898a26c1`.
- Recorded active training: **1066091.9855359637 seconds**.
- Average-policy grouping: `objective_mass`, seed `[20261115, 14065]`.

Published source metadata has been checked. Submission rechecks it, and the Batch
worker verifies archive/policy checksums, checks every recovery shard and performs
a full state reload before training. The original P296 run remains intact.
The continuation resumes optimisers, replay, counters and worker random states;
there is no fresh training, metadata migration or baseline-policy refit.

## Checkpoints and evaluation

| Additional active hours | Checkpoint | Adjacent comparison |
|---:|---|---|
| 6 | P302 | P302 vs P296 |
| 12 | P308 | P308 vs P302 |
| 18 | P314 | P314 vs P308 |
| 24 | P320 | P320 vs P314 |
| 30 | P326 | P326 vs P320 |
| 36 | P332 | P332 vs P326 |
| 42 | P338 | P338 vs P332 |
| 48 | P344 | P344 vs P338 |
| 54 | P350 | P350 vs P344 |
| 60 | P356 | P356 vs P350 |
| 66 | P362 | P362 vs P356 |
| 72 | P368 | P368 vs P362 |

Use cumulative targets relative to P296's actual active time, finishing whole
iterations without accumulating twelve stage overshoots. Export each policy and
save, reload-verify and publish its recovery before proceeding. Retain all 13
playable policies and the newest verified full recovery; preserve earlier runs.
The existing six-hour wall-clock recovery schedule, with suppression when a
checkpoint was saved in the previous hour, is unchanged.

After training, eight evaluation workers run **13 comparisons**: the primary
**P368 vs P296** at 95% confidence, then all twelve adjacent comparisons above.
The secondary alpha is **0.04/12 = 0.003333…**, giving approximately **99.667%**
intervals. This retains the previous conservative 4% secondary-family error
budget across the larger family. Secondary improvement claims also require the
primary test to pass. Older 24-hour experiments retain their four 99% comparisons.

Use matched deals with seats exchanged, analysing each two-hand pair as one
observation. Each match retains an excluded 10,000-pair variance pilot; select a
fixed main sample of 100,000–1,000,000 pairs for 80% power at a 10 bb/100 effect.
The stricter secondary alpha can require larger samples. Runtime/sample caps,
failures and incomplete samples remain explicit. These are comparisons within
one training lineage, not exploitability or external-opponent measurements.

## Runtime and resources

- Project `clever-overview-399515`, region `europe-west1`.
- Standard `c4-highmem-16`, 200 GB Hyperdisk Balanced.
- Eight collection workers and eight Torch threads, unchanged.
- Same pinned checkpoint-compatible runtime and archived trainer as P296.
- **72 active training hours**, excluding checkpoint extraction, saving, transfers
  and evaluation; **90-hour training orchestration limit**.
- **12-hour evaluation limit**, scaled for the larger comparison family.
- **103-hour worker timeout; 104-hour Batch task hard stop**.
- Zero automatic retries. A failure does not silently restart the experiment.

The previous 72-hour continuation needed approximately 74.23 wall hours before
evaluation. At similar throughput, allow roughly **76–80 hours overall**. The
larger time limits are ceilings, not intentional waiting or reserved compute;
Batch releases workers when the task finishes. Results and resumable recovery
remain in Cloud Storage. A later continuation can resume the final verified P368
state with its archived trainer.

## Prepare and submit

Prepare a bundle locally:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_continuation_batch.py \
  --baseline-hours 296 --additional-hours 72 \
  --run-name hunl-p296-plus72-batch-20261201 \
  --output outputs/cloud-hunl-p296-plus72-batch-20261201
```

The bundle is prepared locally during implementation. Submit that bundle once:

```bash
python3 tools/launch_continuation_batch.py \
  --submit-prepared outputs/cloud-hunl-p296-plus72-batch-20261201
```

Preparation will refuse an existing local directory. Submission checks the source
archive and production metadata, rejects an existing job name and reserves the
cloud prefix before upload. If submission is interrupted, inspect the named job
and saved submission record before retrying. Do not create a duplicate run.

## Download analysis only

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
RUN="hunl-p296-plus72-batch-20261201"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hunl/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/evaluation"
gcloud storage cp "$PREFIX/continuation.json" "$PREFIX/batch_status.json" \
  "$DEST/" --project=clever-overview-399515
gcloud storage cp "$PREFIX/evaluation/continuation_report.md" \
  "$PREFIX/evaluation/report.json" "$PREFIX/evaluation/design.json" \
  "$DEST/evaluation/" --project=clever-overview-399515
```

These five files include training progress, all 13 comparisons, confidence
intervals, sample sizes and completion flags. No models, recovery states,
source archives or logs are downloaded.

## Validation

159 selected tests passed, including a bounded real twelve-stage P296-to-P368
continuation, checkpoint reloads and all thirteen offline comparisons. The suite
also checks source identity rejection, unchanged archived-state preparation,
secondary error control, Batch resources and success/failure publication.
Older full-continuation smoke cases were not repeated.

Published P296 provenance was verified using six small metadata files. The
prepared archive matches the local source and its Batch script passes shell syntax
validation. The production recovery will be checksum-verified and fully reloaded
on Batch before training. No production model was downloaded locally and no job
was submitted during preparation.
