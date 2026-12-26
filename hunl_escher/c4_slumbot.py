"""Frozen C4 highcpu replication and unpaired historical comparisons.

Only standard-library imports during launch. The comparison runs after scoring
and worker shutdown, outside the decision clock.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean, median

RUN = "hunl-p368-combined-slumbot-extension-c4-return-20261226"
ROOT = "gs://praxis-citron-391817-fhp-escher-results/hunl/"
SOURCE_SHA256 = "14a2571f8f94f765c68bcefe272353c5568b9acdc726a371ba3d77a0a65f5b01"
WRAPPERS = {
    "sweep_slumbot_policy.py": "fb8f602ca350b60a6c7114653ac1858d72e1f1432f719d1fd8e5fc7649d18696",
    "sweep_slumbot_preflight.py": "36678a04c52a28eb974a4bef84c92bc67945044e6a37483ad96a126507d527d6",
}
PINNED_FILES = {
    **{"hunl_escher/" + name: digest for name, digest in WRAPPERS.items()},
    "hunl_escher/full_stack_inputs.json": "5c9f220f177237e1694c1b54b67d14477712e23258f0854f5a4f4dfc7baec0af",
    "pyproject.toml": "89884c4e55412e9878c09b0f35a8250e8284a0739b72663153bec99a3c4c6d12",
}
_manifest = Path(__file__).with_name("full_stack_inputs.json").read_bytes()
if hashlib.sha256(_manifest).hexdigest() != PINNED_FILES["hunl_escher/full_stack_inputs.json"]:
    raise ValueError("The 16000-hand Combined reference changed")
PIN = json.loads(_manifest)
COHORTS = PIN["cohorts"]
HISTORICAL_SEEDS = tuple(first + i for first in (36818101, 36821101, 36822101, 36824101, 36826101)
                         for i in range(4))
ACTION_SEED = 36827101


def filename(cohort):
    return cohort["run"] + ".jsonl"


def validate_design(design):
    expected = dict(variant="combined", machine="c4-highcpu-48", cpu_milli=48000,
        memory_mib=90000, workers=4, native_threads_per_worker=12, torch_threads=1,
        blas_threads=1, cpu_affinity_mode="disjoint_12_vcpu_per_worker",
        pilot_hands=0, total_hand_cap=4000, confirmation_hands=4000,
        private_slumbot_session=True, anonymous_session=True, throughput_gate_enabled=False,
        max_concurrent_http_requests=1, minimum_request_interval_seconds=.5,
        decision_soft_limit_seconds=60, decision_limit_seconds=75,
        policy_class="CombinedSearchPolicy", solver_class="CombinedRangeSearch",
        reference_slumbot_run=COHORTS[1]["run"], search_config=PIN["search_config"],
        worker_seeds=list(range(ACTION_SEED, ACTION_SEED + 4)))
    for key, value in expected.items():
        if design.get(key) != value:
            raise ValueError("C4 replication differs from reference contract: " + key)
    if set(design["worker_seeds"]).intersection(HISTORICAL_SEEDS):
        raise ValueError("Cannot reuse a historical action stream")


def _summary(scores, other=None, *, complete=True):
    from .evaluation_stats import estimate
    if len(scores) < 2:
        return None
    result = estimate(scores, other=other, complete=complete)
    result.update(confirmatory=False, conclusion="descriptive" if complete else "partial_sample")
    return result


def _samples(scores, complete=True):
    return dict(hands=len(scores), total_winnings_bb=sum(scores), complete=complete,
                full_stack_wins=scores.count(200), full_stack_losses=scores.count(-200),
                estimate=_summary(scores, complete=complete))


def _diagnostics(directory, scores, complete):
    """Ignore timings from discarded deals and keep the original worker IDs."""
    with (directory / "hand_results.jsonl").open() as stream:
        hands = {r["ordinal"]: r for r in map(json.loads, stream)}
    if len(hands) != len(scores) or any(r["worker_id"] not in range(4) for r in hands.values()):
        raise ValueError("Inconsistent C4 worker accounting")
    late = []
    with (directory / "decision_times.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["event"] != "decision_result" or row["ordinal"] not in hands:
                continue
            if row["worker_id"] != hands[row["ordinal"]]["worker_id"]:
                raise ValueError("Decision and settlement workers differ")
            if row["street"] >= 2:
                late.append(row)
    def street(worker, st):
        rows = [r for r in late if r["worker_id"] == worker and r["street"] == st]
        return dict(decisions=len(rows), fallbacks=sum(not r["search_applied"] for r in rows),
            mean_effective_cores=mean(r["effective_cores"] for r in rows) if rows else None,
            mean_search_weight=mean(r["deployed_search_mixture"] for r in rows) if rows else None,
            median_completed_iterations=median(r["completed_solver_iterations"] for r in rows) if rows else None,
            max_seconds=max((r["elapsed_seconds"] for r in rows), default=None))
    return [dict(worker_id=w, turn=street(w, 2), river=street(w, 3),
                 **_samples([r["raw_bb"] for r in hands.values() if r["worker_id"] == w],
                            complete=complete)) for w in range(4)]


def compare(directory, history):
    """Reconcile the independent fresh sample and preserve all five prior cohorts."""
    from .sweep_slumbot_analysis import _scores, _sha
    directory, history = Path(directory), Path(history)
    report = json.loads((directory / "report.json").read_text())
    validate_design(report)
    if (report.get("workers_stopped") is not True or report.get("policy_sha256") != PIN["policy_sha256"]
            or any(report["implementation_sha256"].get(name) != digest for name, digest in WRAPPERS.items())):
        raise ValueError("Unverified C4 workers, policy or playing code")
    new_path = directory / "hand_results.jsonl"
    if _sha(new_path) in {c["files"]["hand_results.jsonl"]["sha256"] for c in COHORTS}:
        raise ValueError("Historical hands cannot be submitted as the new C4 sample")
    new = _scores(report, new_path, 4000)
    complete = len(new) == 4000 and report["status"] in ("COMPLETE", "COMPLETE_WITH_DISCARDS")
    historical = []
    for cohort in COHORTS:
        path = history / filename(cohort)
        if _sha(path) != cohort["files"]["hand_results.jsonl"]["sha256"]:
            raise ValueError("Incorrect historical scores for " + cohort["run"])
        with path.open() as stream:
            scores = [row["raw_bb"] for row in map(json.loads, stream)]
        if len(scores) != cohort["hands"] or sum(scores) != cohort["bb"]:
            raise ValueError("Historical totals do not reconcile")
        historical.append(scores)
    prior = sum(historical, [])
    n4d = sum(historical[2:], [])
    attempts = sum(c["attempts"] for c in COHORTS) + report["fresh_hand_attempts"]
    all_scores = prior + new
    result = dict(status="COMPLETE" if complete else "INCOMPLETE_EXTENSION",
        experiment=report["experiment"], variant="combined", new_hands=len(new),
        historical_hands=len(prior), completed_hands=len(all_scores), planned_hands=20000,
        attempts=attempts, unresolved_attempts=attempts-len(all_scores),
        discard_warning="Eight unresolved historical attempts. Any fresh discards are listed in report.json.",
        incomplete_sample_warning=None if complete else "Fresh C4 sample incomplete. Only settled hands counted.",
        fresh_attempts=report["fresh_hand_attempts"], fresh_unresolved=report["fresh_hand_attempts"]-len(new),
        primary_comparison="fresh_minus_n4d", fresh=_samples(new, complete),
        fresh_minus_n4d=_summary(new, n4d, complete=complete),
        fresh_minus_prior_highcpu=_summary(new, historical[1], complete=complete),
        prior_highcpu=_samples(historical[1]), prior_n4d=_samples(n4d),
        all_highcpu=_samples(historical[1]+new, complete),
        historical_runs=[c["run"] for c in COHORTS],
        total_winnings_bb=sum(all_scores), estimate=_summary(all_scores, complete=complete),
        workers=_diagnostics(directory, new, complete), opponent_version_verified=False,
        interval_unit="Independent settled hands. Differences are fresh minus historical in bb/100, Welch 95% intervals.",
        interpretation="The 20000-hand aggregate is descriptive. Hardware, time, private sessions and deals vary together.")
    target = directory / "cumulative_report.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    temporary.replace(target)
    return result
