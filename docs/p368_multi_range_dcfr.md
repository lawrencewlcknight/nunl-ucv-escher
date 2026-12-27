# P368 multi-range DCFR

Does allowing for errors in the inferred opponent range improve the expected
return of general Range/DCFR v2? The primary comparison is the difference
between two agents against the same four simulated opponents. Both agents
use the frozen P368 policy until the turn. Neither agent trains during the
study or makes live Slumbot requests.

## Change to search

The control uses the general v2 estimate throughout. The candidate reconstructs
three additional opponent ranges from the same public history. Two use the
tight and aggressive v2 heads, tilting raise probabilities by hand strength
in opposite directions before normalising over legal actions. The third uses
P368. All three respect the observed chip amount, public cards and opposing
card blockers. The agent's own action probabilities remain fixed as played.

Each solve keeps at least 80% of the central v2 distribution. A regret-matching
selector assigns the remaining 20% across all four distributions, including
the central estimate, to favour scenarios with higher opponent returns. It
acts before private cards are observed. Each scenario is scaled to the same
mass of compatible deals. The solver computes a shared strategy for each
seat. It prices each scenario from the same opponent counterfactual values,
so an iteration needs only one tree traversal per seat per board. This tests
a particular form of robustness within the restricted game. It offers no
full-game exploitability guarantee.

Both agents have 60 seconds per decision including finalisation, a 75-second
watchdog, the same betting tree, 48 public river cards per discounted turn
update and CFR+ on the river. The original minimum of 64 complete sweeps,
deployment mixture, central river check and P368 fallback still apply.
The native solver commits both seats and the selector together. An interrupted
update cannot enter the played strategy.

## Estimating a small change

* Sample 16 independent live turn prefixes per opponent and seat, for 128
  positions. Opponents are Range/DCFR v1, general v2 and two distinct scripted
  versions of P368 that play more aggressively or conservatively. These scripts
  differ from the candidate's internal scenarios. The independent reach survey
  uses 4,096 other deals per opponent and seat, for 32,768 in total.
* Discard the private cards used to reach each position. Reconstruct the
  distribution over compatible hands using the actual early policies.
  Only the evaluator sees both sides' strategy tables. Each agent estimates
  opponent ranges from public observations and its own commitments.
* Sample a shared public continuation from an equal mixture of the two agents'
  path distributions. At each subsequent branch the mixture weights reflect
  the probability of the prefix under each agent. Likelihood ratios stay
  between zero and two. A branch unreachable for one agent contributes zero
  further weight for that agent. Search runs again at later decisions.
* Integrate compatible private holdings, folds, showdowns and called all-ins
  exactly on that path. Apply action and river control variates using the
  expected check-down payoff at matched stakes. Each correction subtracts
  the sampled, probability-adjusted estimate from its conditional expectation
  over all possible next events. The corrections have zero conditional mean.
  Future betting paths are still sampled. This is a custom estimator inspired
  by variance reduction in poker evaluation.
* In each stratum multiply the mean paired gain by the independently estimated
  probability of reaching a live turn. Earlier settlements have zero difference.
  Average the eight products equally and multiply by 100 for bb/100 dealt.
  The approximate two-sided 95% interval incorporates both sources of uncertainty
  and uses the smallest stratum degrees of freedom. The independent unit is
  the original public position. Hands, decisions and river cards within it do
  not increase the sample size.

The screen reports a positive result when the lower endpoint exceeds zero
and flags a material gain if it exceeds +2 bb/100. A negative upper endpoint
indicates deterioration. Intervals spanning zero remain inconclusive. Small
strata and rare high-value paths can make these intervals unreliable.
The result describes this opponent panel and cannot establish a Slumbot win.

The report compares standard errors against unadjusted path estimates and
sampled private settlements on the same public paths. It also gives a planning
estimate for an independent study targeting +5 bb/100 at 80% power. Opponent
breakdowns, losses in pots of at least 20 bb, and results where any alternative
opponent range differs from the central range by at least 0.10 in total
variation are descriptive. No extension launches automatically.

## Run on Google Batch

The launcher requires a successful `hunl-p368-range-dcfr-v2-20261227` run,
its pinned launch plan, all 4,800 teacher deals and 1,200 comparison pairs,
completed validation and a general model with nonzero calibrated support.
It does not select by the v2 match result. It stages the exact object
generations server-side, excludes the private model and archived hands,
and checks file digests and calibration again on the VM. Preflight checks
compare the estimator with direct enumeration, exercise cancellation,
verify equal-range solver equivalence and test the loaded checkpoint.

From the repository root, prepare only if a local bundle is absent.
The preparation command creates a directory and refuses to overwrite it.

~~~bash
python3 -S tools/launch_range_dcfr_search.py --study multi-range
~~~

Submit the prepared bundle once.

~~~bash
python3 -S tools/launch_range_dcfr_search.py \
  --submit-prepared outputs/cloud-hunl-p368-multi-range-dcfr-20261227 \
  --wait-for-v2
~~~

The optional wait polls locally every five minutes for up to 50 hours.
Keep the terminal and network available. No new VM is provisioned while
waiting. Without the flag, the command exits immediately if v2 is active.
An unsuccessful dependency or incomplete model record blocks submission.

One standard-provisioning `c4-highcpu-24` in `us-central1` runs two 12-thread
evaluation workers. The early reach survey uses 24 single-thread workers.
Batch requests 44,000 MiB. Allow roughly 8–12 hours after startup as an
initial estimate. The single 16-hour task limit includes setup and a
15-minute publication reserve. There are no retries or pilot hands.

The launcher checks that the destination bucket is regional `europe-west1`.
The run prefix is
`gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-multi-range-dcfr-20261227`.
Read `cloud_status.json`, `summary.md` and `report.json` first. Detailed
observations are in `positions.jsonl` and `reach.jsonl`. Partial reports
are descriptive because a timeout can favour shorter continuations.
