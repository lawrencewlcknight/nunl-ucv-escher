# P368 corrected 60-second advanced search against Slumbot

This experiment evaluates the frozen P368 policy with the corrected advanced
turn/river search in 8,000 fresh private Slumbot hands. Four search workers run
on **one `c4-standard-16` VM**, with one Torch/BLAS thread per worker. Four
independent anonymous sessions receive 2,000 hands each. One shared HTTP
coordinator permits only one request in flight and keeps at least 0.5 seconds
between requests globally. This is one 8,000-hand experiment, not four
8,000-hand evaluations.

The source policy is P368 from `hunl-p296-plus72-batch-20261201`, outer iteration
17,331, SHA-256
`7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`.
There is no training, pilot, account login or leaderboard submission. The
existing P368-versus-advanced-search replication is a separate experiment.

## Search and timing

- P368 remains the preflop/flop policy. The existing advanced full-range
  turn/river solver remains the search algorithm.
- Each algorithm decision receives a **60-second cooperative allowance**,
  including preparation, solving and finalization. The corrected solver
  reserves time to finalize inside this allowance rather than rejecting a
  mature result after using the entire deadline.
- If search cannot provide an acceptable candidate in time, it commits the
  P368 fallback correctly to its belief state.
- A separate **75-second process watchdog** bounds a stuck decision. A
  watchdog failure ends the experiment and retains unresolved hand attempts;
  it does not send a late action or replace an inconvenient hand.
- Algorithm time excludes HTTP and queue waiting. Reports retain mean, median,
  minimum, maximum, p95 and p99 decision time, acceptance/fallback diagnostics,
  completed-hand counts, and incomplete-sample information. Interrupted
  decisions are marked censored rather than treated as successful fast calls.

Each session has a fixed action seed and fixed hand allocation, so worker
completion order cannot change which random stream or allocation is used.
Results are pooled by completed hand, not by averaging session averages.
Report the raw bb/100 estimate and its two-sided 95% interval. Comparisons with
previous Slumbot runs are unpaired and do not isolate the deadline correction
from the increased allowance or an unverified opponent-version change.

Parallel sessions do not increase the global request allowance. Slumbot has
not supplied a verified 8,000-hand daily quota; 8,000 is the fixed experimental
sample cap. API errors and ambiguous POST outcomes stop the benchmark without
retrying game actions. Multiple live sessions are an operational dependency,
not a claim of unlimited service support.

## Resources, provenance and stopping

The defaults target project `praxis-citron-391817`, region `us-central1`, service
account `494844078624-compute@developer.gserviceaccount.com`, and private output
prefix:

```text
gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-advanced-slumbot-parallel-20261213
```

The Batch job has one task on one standard (not spot) `c4-standard-16`, 56,000 MiB
requested memory and a 50 GB boot disk. It has zero task retries. The benchmark
cap is 96 hours, inside a 100-hour task limit; setup time reduces the remaining
budget when necessary. A final 15-minute publication reserve is retained.
Batch releases worker resources when the task exits. No chat monitor or
persistent standalone VM is created.

**Planning duration: 18–24 hours.** This extrapolates the previous run's
compute/communication split; it is not a measured parallel throughput result.
Policy-induced changes in hand length, API pacing, setup and worker contention
can extend runtime. Four workers leave CPU and memory headroom on this VM.

The launcher pins the experiment contract, policy/manifest hashes, source
archive hash, job hash and plan hash. Preparing is offline. Submission verifies
the remote P368 manifest, rejects an existing job or occupied output prefix,
and reserves a new prefix using conditional object creation. It stages only
`continuation.json`, `P368.json` and `P368.pkl` (about 1.35 MB total) from pinned
object generations into that prefix's `inputs/` directory before submitting
compute. The worker verifies the manifest and policy hashes before loading.
It cannot silently overwrite another run or change the prepared resource/sample
budget.

## Prepare and submit

From the HUNL repository:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_parallel_slumbot.py
```

This only prepares
`outputs/cloud-hunl-p368-advanced-slumbot-parallel-20261213/`.
Review its `launch.json`, `job.json` and `run.sh`, then explicitly submit:

```bash
python3 tools/launch_parallel_slumbot.py \
  --submit-prepared outputs/cloud-hunl-p368-advanced-slumbot-parallel-20261213
```

A prepared directory cannot be replaced. Use a new `--run-name` and `--output`
for a deliberately separate run. Submission requires the selected account to
access the old P368 source and the Praxis destination. The task service account
needs read/write access to its Praxis experiment prefix; it no longer needs
read access to the older project's bucket.

## December 13 startup repair

`hunl-p368-advanced-slumbot-retry-20261213-132341` failed after 58 seconds,
before requesting any live hands. Its Praxis service account received a 403
when reading the original P368 manifest from the older project's bucket.
Failure-report publication then hit a separate `gcloud --exclude` parsing
error. Runtime revision 2 stages the three inference inputs in Praxis and
uses the corrected exclusion encoding. Regenerate the bundle with a fresh
run name; do not resubmit the old `job.json` or replace its source archive.

## Analytical downloads only

Reports publish every two minutes and at termination. `cloud_status.json` is
uploaded after reports and acts as the completion marker. Publication uses an
explicit allowlist and snapshots only complete JSONL records. The detailed
`benchmark/hands.jsonl` audit stays in private cloud storage and is excluded
from the analysis download set. Model files, source archives and logs are also
excluded.

After the run, download just the six analytical files:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
RUN_NAME=hunl-p368-advanced-slumbot-parallel-20261213
RESULTS_URI="gs://praxis-citron-391817-fhp-escher-results/hunl/$RUN_NAME"
RESULTS_DIR="outputs/$RUN_NAME-results"
mkdir -p "$RESULTS_DIR/benchmark"
for report in benchmark/design.json benchmark/report.json \
  benchmark/hand_results.jsonl benchmark/decision_times.jsonl \
  cloud_status.json source_verification.json; do
  gcloud storage cp "$RESULTS_URI/$report" "$RESULTS_DIR/$report" || break
done
```

A failed setup may have no policy-verification file or hand journals. Its
explicit zero-play report still states that no live hands were requested.
Incomplete runs must be reported at their actual completed-hand sample size;
missing hands are not zero-payoff observations.
