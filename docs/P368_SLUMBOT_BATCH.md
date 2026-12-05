# HUNL P368 against Slumbot

One independent Google Cloud Batch job scores the saved P368 average policy
against Slumbot after the completed P296-to-P368 continuation. The source run
is preserved. There is no chat automation, GTO Wizard evaluation, refitting or
training in this benchmark.

| Setting | Value |
|---|---|
| Job | `hunl-p368-slumbot-20261205` |
| Scored sample / total fresh-hand cap | 8,000 hands |
| Pilot / separate live smoke | None |
| Score | Raw bb/100, two-sided 95% confidence interval |
| Action RNG seed | 3687901 |
| Session | Anonymous, private; no leaderboard login |
| Worker | `c4-standard-2`, one Torch thread |
| Task memory / boot disk | 6 GiB / 30 GB |
| Benchmark / worker / Batch task limits | 24 / 25 / 26 hours |
| Automatic task retries | Zero |

The 8,000-hand ceiling is the requested experimental budget, not a verified
Slumbot daily quota. Each hand can require multiple API calls. This matches the P200 Slumbot sample size; P128 used 20,000 hands.
Use all completed terminal hand returns, including folds, without outcome-based
filtering or early stopping on a favourable score. Statistical significance is not guaranteed. The result
measures performance against Slumbot, not exploitability.

## Analysis and historical comparison

The primary result is P368's raw winnings in big blinds per 100 hands with a
two-sided 95% confidence interval, together with total winnings, completed and
attempted hand counts, and any unresolved outcome. The hand is the statistical
unit; these are independent server deals, not duplicated seat-swapped matches.
Eight thousand hands is a fixed budget, not a guarantee of significance.

When results are downloaded, compare descriptively with the existing P200 result
(-47.3625 bb/100 over 8,000 hands, standard error 21.9176664 bb/100). Estimate the
change as P368 minus P200, with an approximate independent-sample interval using
`1.96 * sqrt(SE_P368**2 + SE_P200**2)`. Do not treat hands as paired or infer an
improvement merely because the point estimate is higher. P128 can be included as
additional historical context. Server versions were not verified, so historical
changes cannot be attributed solely to training. No extra comparison hands are
played, and partial samples must be clearly labelled.

## Verified policy and failure handling

Source: `gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p296-plus72-batch-20261201`.

- P368 iteration: **17331**.
- Policy SHA-256: `7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98`.
- Completed continuation manifest SHA-256: `541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4`.
- Corrected average-policy sampler: `objective_mass`, seed `[20261115, 17331]`.

The worker downloads only `continuation.json`, `P368.json` and `P368.pkl` into
private input storage. Before play, it verifies the pinned hashes, completed
training/reload status, iteration and corrected grouping. It uses the policy's
saved encoder and action menu. Production model files are not downloaded locally
by experiment preparation or included in benchmark output.

This reuses the P128 benchmark implementation with an explicit `--policy-hours
368` selection. It retains the lessons from P32/P56 API failures: a single client,
180-second request timeout, minimum 0.5-second request spacing, and no blind retry
of an ambiguous Slumbot POST. A fresh-hand slot is reserved before the request;
an unresolved hand stops the benchmark rather than being replaced. There is no
automatic restart or extra pilot play. Unknown Slumbot version remains labelled
unverified.

Completed hands are journalled durably. Reports refresh every 25 hands and on
orderly failure; immutable snapshots publish every two minutes, followed by final
publication and a Batch cleanup step. Incomplete samples and unresolved attempts
are reported explicitly. Their intervals do not eliminate possible bias from
missing outcomes. Batch releases worker resources; Cloud Storage retains results.

## Prepare and submit

Prepare locally without launching paid work:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
python3 tools/launch_p128_benchmark.py \
  --policy-hours 368 --provider slumbot \
  --run-name hunl-p368-slumbot-20261205 \
  --output outputs/cloud-hunl-p368-slumbot-20261205
```

The launcher retains its existing filename for compatibility. Submit the prepared
bundle once:

```bash
python3 tools/launch_p128_benchmark.py \
  --submit-prepared outputs/cloud-hunl-p368-slumbot-20261205
```

Submission rechecks the source manifest, local bundle hashes and hand cap, rejects
an existing Batch job name, and reserves the destination prefix before upload.
If submission is interrupted, inspect the named job and its launch record before
retrying. Use a fresh name only for an intentionally separate experiment.

## Download analysis only

These four small files describe the sample, score, intervals and completion state.
They exclude models, source archives, startup logs and detailed hand journals:

```bash
cd /Users/lawrenceknight/Documents/deep_cfr_v3/hunl-ucv-escher
RUN="hunl-p368-slumbot-20261205"
PREFIX="gs://clever-overview-399515-fhp-escher-results/hunl/$RUN"
DEST="outputs/$RUN-results"
mkdir -p "$DEST/benchmark"
gcloud storage cp "$PREFIX/launch.json" "$PREFIX/cloud_status.json" "$DEST/" \
  --project=clever-overview-399515
gcloud storage cp "$PREFIX/benchmark/design.json" "$PREFIX/benchmark/report.json" \
  "$DEST/benchmark/" --project=clever-overview-399515
```

An early setup failure may leave no benchmark report; its absence is not a
completed evaluation. Offline tests cover the P368 selection, zero-pilot budget,
wire protocol, checksum rejection, duplicate-job prevention and publication.
No live poker API calls are used during preparation or testing.
