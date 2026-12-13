# P368 original advanced-search replication

This experiment evaluates the original advanced-search policy from
`hunl-p368-advanced-search-20261206` against the same frozen P368 policy,
using **64,000 new hands arranged as 32,000 duplicate pairs**. The implementation
is prepared locally; the commands below distinguish preparation and read-only
checks from submission of paid compute.

## Policy and fixed protocol

Each pair plays the same deal twice, swapping the search agent's seat. P368's
weights remain frozen on both sides. The search agent retains P368 on preflop
and flop, and uses the archived full-range turn/river solver with its original
60-second decision allowance and fallback behavior. That allowance is
cooperative: original post-solve finalization can take the end-to-end decision
beyond 60 seconds.

The exact December 6 source archive, individual reference files and search
configuration are verified before use. Evaluation workers activate the archived
packages before importing game or policy code, and reject an already-imported
implementation from another location. The new code supplies evaluation,
publication and aggregation around that frozen implementation.

| Setting | Fixed value |
|---|---|
| Primary comparison | Original advanced search versus frozen P368 |
| New duplicate pairs | 32,000 |
| Hands | 64,000 |
| Evaluation seed | `20261213` |
| Shards | Four, with 8,000 pairs / 16,000 hands each |
| Independent statistical observation | Mean return across the two hands in a pair |
| Primary interval | Two-sided 95% Student interval across pair means |
| Pilot or historical observations in analysis | None |
| Stopping rule | Complete all assigned pairs, subject to operational caps |

The sample size is fixed before play. The experiment does not stop when a
result becomes significant, increase its sample after inspecting scores, retry
failed pairs, or pool earlier results. **Statistical significance is not
guaranteed.** Historical variance informed sample planning, but the true effect
and variance may differ.

Using the historical pair variance of 80.8675 BB², 32,000 pairs give about
97.8% estimated power to detect a true +20 BB/100 effect with the planned
two-sided test. Allowing 50% more variance reduces that estimate to about
90.1%. These are planning estimates, not a promised result.

Shard summaries are descriptive. Confirmatory inference requires the complete
prespecified fresh sample, validated identities and journals, stopped workers,
and successful search application. Missing, failed or time-limited shards leave
the pooled result incomplete or erroneous rather than confirmatory. A complete
sample with degenerate variance is also descriptive.

The protocol and its fingerprints are defined in
[`protocol.py`](../experiments/p368_advanced_replication/protocol.py).

## Cloud execution and provenance

| Resource | Configuration |
|---|---|
| Project | `praxis-citron-391817` |
| Batch compute region | `us-central1` (Iowa) |
| Allocation | Four `c4-standard-16` VMs, one task per VM |
| Evaluation workers | 16 per task; 64 concurrently when all tasks are running |
| Threads | One PyTorch/native thread per worker |
| Task resources | 16 vCPUs, 56,000 MiB requested memory, 100 GB Hyperdisk boot disk |
| Evaluation cap | 24 hours per shard |
| Task cap | 28 hours, including bootstrap, publication and aggregation |
| Automatic task retries | Zero |
| Runtime identity | `494844078624-compute@developer.gserviceaccount.com` |
| Existing results bucket | `gs://praxis-citron-391817-fhp-escher-results`, in `europe-west1` |

Compute uses Iowa while storage remains in the existing European bucket; no
new bucket is created. The runtime pins Python 3.11.2, PyTorch 2.7.0+cpu,
NumPy 1.26.4, SciPy 1.13.1 and OpenSpiel 1.6.3.

Submission copies only these three source objects from
`gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p296-plus72-batch-20261201`
to the new run's `inputs/` prefix using server-side Cloud Storage copies:

| Input | Pinned generation | Bytes |
|---|---:|---:|
| `continuation.json` | `1796436101746613` | 111,824 |
| `P368.json` | `1796436099948527` | 7,064 |
| `P368.pkl` | `1796436099295666` | 1,233,680 |

Each worker verifies all three sizes and SHA-256 checksums, then validates
training provenance before deserializing P368. The submitter reads the old
project; runtime workers read the staged copies in Praxis. No training replay
or resumable training checkpoint is needed.

Each shard publishes analytical snapshots about every 120 seconds under
`shards/0` through `shards/3`. After its own evaluation, shard zero waits for
the other shards, downloads the required analytical files, validates their
coverage and fingerprints, and publishes the combined report at the run root.
**Aggregation runs in Batch without a chat monitor or scheduled chat task.**
The task deadline also bounds waiting and aggregation.

Batch releases the VMs and boot disks after their tasks exit. Uploaded results,
staged inputs and launch artifacts remain in Cloud Storage. The original
source experiment is unchanged.

## Prepare, check and submit

Run from the repository. Preparation creates an immutable local bundle and
does not contact Google Cloud:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher

python3 tools/launch_advanced_replication.py \
  --run-name hunl-p368-advanced-replication-20261213 \
  --output outputs/cloud-hunl-p368-advanced-replication-20261213
```

The bundle contains `launch.json`, `job.json`, `run.sh` and `source.tar.gz`.
Review the plan and job specification before submission. An existing output
directory is rejected; subsequent commands use the prepared bundle directly.

This preflight is read-only. It checks project and service-account identity,
enabled APIs, bucket ownership, an existing job with the same name, and pinned
source object generations and sizes:

```bash
python3 tools/launch_advanced_replication.py \
  --check-cloud outputs/cloud-hunl-p368-advanced-replication-20261213
```

Preflight does not change IAM, enable services, create buckets, reserve compute
capacity or guarantee available C4 quota. Submission revalidates the bundle
and repeats these checks. **The following command stages inputs and starts
paid compute:**

```bash
python3 tools/launch_advanced_replication.py \
  --submit-prepared outputs/cloud-hunl-p368-advanced-replication-20261213
```

The run prefix is claimed with create-only writes. Reusing an existing job or
partly staged run is rejected, preventing silent duplicate experiments. Prepare
a fresh run name and bundle if another independent attempt is needed.

## Download and interpret results

After completion, use the analytical-results downloader:

```bash
python3 tools/download_advanced_replication_results.py \
  --launch outputs/cloud-hunl-p368-advanced-replication-20261213/launch.json \
  --output outputs/hunl-p368-advanced-replication-20261213-results
```

The downloader uses an explicit analytical-file allowlist, excluding staged
model inputs, source archives, bootstrap logs and verbose progress journals.
The root `report.json` is the
pooled result; `cloud_status.json` records execution status. Per-shard reports,
designs and pair journals preserve the evidence used by aggregation.

Read the report's status and inference label before interpreting its score.
An interval entirely above zero supports an improvement against frozen P368
in this experiment; an interval crossing zero is inconclusive. This experiment
does not measure performance against Slumbot or establish that an improvement
will transfer to a different opponent.
