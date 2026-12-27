# P368 continual river re-solving

Does preserving a turn plan during river search improve general Range/DCFR v2?
The two agents use the same frozen P368 preflop and flop policies, the same
general v2 range estimates and a single shared DCFR turn trajectory. The control
starts each river solve from the existing v2 defaults. The candidate changes only
river solving. No model training or live Slumbot traffic is involved.

## Re-solving

A turn decision must pass the existing v2 checks, including 64 completed sweeps
of all 48 public river cards and timely strategy commitment. At handoff the
worker retains read-only views of both seats' accumulated river strategies
in the last published bank. The turn solver closes and joins its native workers.
A subsequent turn decision supersedes the prior forecast. Fallback invalidates
it. A forecast is never treated as evidence of an action the player took.

The candidate matches the actual public history, chip amounts, board and seat
against the most recent accepted forecast. A missing branch uses ordinary v2.
Re-rooting can expose extra raises under the same two-raise cap. Retain the
inherited action probabilities on their original columns and use v2 defaults
at new descendants and for unsupported holdings. Initialise positive regrets
from the inherited probabilities scaled by one big blind and compatible
opposing reach. Start the average-strategy counters at zero.

At each matched river decision, compute the opponent's best-response value for
each holding against that inherited continuation. Compute these values lazily
for the actual branch using our committed reach, including the P368 mixture
we deployed. Exact blocker accounting excludes conflicting cards. A best
response can depend on the opponent's own cards and public observations only.

The candidate plays a game with two hidden branches of equal initial weight.

* The ordinary branch uses v2's current opponent range.
* The protective branch starts with a uniform range over board-compatible
  holdings, rescaled to the same compatible joint mass. For each holding
  the opponent can enter the game or take its inherited counterfactual value.

Both branches use the same betting strategy. Each alternating CFR+ round
weights the opponent's entering reach by its choice probabilities. An opponent
walk supplies the entering values for every holding. The two regret updates
for the virtual choice and the two players' strategy updates commit together.
An interrupted round changes none of the published strategies. There is no
opt-out action in the actual game.

The 50% protection weight and one-blind initial regret scale are fixed design
choices. Protection is a soft objective within the restricted tree. It cannot
guarantee lower full-game exploitability. The approach adapts ideas from
[DeepStack](https://arxiv.org/abs/1701.01724) and
[Safe and Nested Subgame Solving](https://arxiv.org/abs/1705.02955).

## Measuring a small change

* Collect 192 independent live turn prefixes. Each of four simulated opponents
  contributes 24 positions in each seat. The opponents are frozen Range/DCFR
  v1, general v2 and the aggressive and conservative scripts from the
  [paired evaluation framework](p368_multi_range_dcfr.md). Fresh seeds separate
  these observations from the multi-range experiment.
* Reconstruct the actual compatible hand distribution from the early betting
  history. Play the turn once. Folds and all-ins that end strategic play on
  the turn contribute an exact zero difference.
* At each live river, sample two cards from their blocker-adjusted distribution.
  The two uniform draws differ by half the cumulative probability scale. Each
  has the correct marginal distribution and no card can have mass above 1/44,
  so the cards are distinct. Each river starts with separate copies of the
  frozen commitments and fresh belief caches.
* Compare both agents on the same public continuation sampled from a mixture
  of their path distributions. Integrate compatible private holdings and use
  likelihood ratios and action control variates. Re-solve at later decisions.
  Only the evaluator sees both policies' true probability tables. Alternate
  the order of the two solves. Keep fallback decisions in the estimate.
* Average both river differences within each turn. Separately estimate turn
  reach using 32,768 early deals. Within each seat and opponent stratum multiply
  its paired mean by the estimated turn frequency. Average the eight products
  equally and report bb/100 dealt. The approximate 95% Student interval includes
  reach uncertainty and clusters all cards, holdings and decisions by turn.

A lower endpoint above zero supports a gain against this opponent panel.
A lower endpoint above +2 bb/100 supports a material gain. An upper endpoint
below zero supports a loss. Otherwise the comparison is inconclusive.
A partial sample, absent protection or degenerate variance cannot establish
improvement. The precision report estimates independent follow-up sizes at
80% power. There is no automatic extension.

The report includes inheritance coverage, fallbacks, latency, iterations,
pre-mixture restricted best-response values, positive per-hand concessions,
opt-out frequency and the total variation between deployed and inherited
policies on supported holdings. Large pots are measured separately at turn
and river entry using a 20 bb threshold. These diagnostics are descriptive.
The simulation cannot establish performance against Slumbot.

## Google Batch

The job uses one standard-provisioning `c4-highcpu-24` in `us-central1`.
It requests 44,000 MiB, runs two twelve-thread evaluation workers and uses
24 single-thread workers for the separate reach survey. Both agents have
60 seconds per decision including finalisation and a 75-second fault watchdog.
Allow an estimated 9–13 hours after startup. The 16-hour hard limit includes
setup and 15 minutes reserved for publication. There are no retries or pilots.

The launcher requires successful completion of `hunl-p368-range-dcfr-v2-20261227`.
It checks the pinned plan, teacher and paired sample counts, held-out metrics,
calibration and general model manifest without selecting by the v2 match score.
It checks the regional `europe-west1` bucket before staging exact object
generations. Model files stay in cloud storage and on the worker. The private
calibration and past Slumbot journals are excluded. The VM checks digests,
reloaded weights and numerical fixtures before scoring.

Prepare once from the repository root if a local bundle does not already exist.

~~~bash
python3 -S tools/launch_range_dcfr_search.py --study continual
~~~

Submit the existing bundle with the following command.

~~~bash
python3 -S tools/launch_range_dcfr_search.py \
  --submit-prepared outputs/cloud-hunl-p368-continual-dcfr-20261227 \
  --wait-for-v2
~~~

The optional flag polls locally every five minutes for up to 50 hours.
Keep the terminal open and connected until submission. Waiting provisions
no worker. A failed dependency or a nonempty job prefix stops submission.

Results go to
`gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-continual-dcfr-20261227`.
Read `cloud_status.json`, `summary.md` and `report.json` first. The launch
plan lists the eight analytical files, including detailed turn clusters,
reach counts and numerical checks.
