"""Deployment admission cannot silently become a fallback-only experiment."""
from copy import deepcopy
import random
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.balanced_flop_preflight import (
    FLOP_POSITIONS, LATE_POSITIONS, LATE_PARITY_ITERATIONS, PREFLIGHT_SEED,
    assess_measurements, run_preflight, verify_admission_rules,
)


CONFIG = dict(early_min_updates=16, flop_branch_min_coverage=.7,
              flop_branch_min_ess=8., flop_stability_window=3,
              flop_stability_tolerance=.12)


def measurements():
    result = []
    for phase, workers, specs, arms in (
        ("production", 2, FLOP_POSITIONS, ("balanced_flop",)),
        ("historical_reference", 1, FLOP_POSITIONS[:1], ("historical_flop",)),
        ("late_parity", 2, LATE_POSITIONS, ("balanced_flop", "parallel")),
    ):
        records = []
        for worker in range(workers):
            for spec in specs:
                for arm in arms:
                    diagnostic = dict(searched_decisions=1, late_completed_iterations=LATE_PARITY_ITERATIONS)
                    if spec["street"] == 1:
                        diagnostic.update(flop_searched_decisions=1, flop_fallback_decisions=0,
                            flop_actual_bucket_updates=100, flop_actual_bucket_ess=20., flop_completed_batches=100,
                            flop_branch_coverage_min_sum=.8, flop_branch_ess_min_sum=20.,
                            flop_stability_tv_max_sum=.05, flop_stability_checks=8,
                            flop_rollout_peak_active_workers=10, flop_rollout_worker_tasks=100,
                            flop_rollout_worker_cpu_seconds=100.)
                    records.append(dict(position=spec["name"], street=spec["street"], worker_id=worker,
                        arm=arm, diagnostics=diagnostic, wall_seconds=59.,
                        immutable_actual_commit_verified=True, normalized_legal_policy_verified=True,
                        branch_certificate=dict(support_passed=True, stability_passed=True),
                        probabilities={0: .2, 1: .8}))
        result.append(dict(phase=phase, workers=workers, threads=12, records=records,
                           workers_stopped=True, rollout_cleanup_verified=True, error=None))
    return result


def test_real_layout_and_unchanged_late_policies_qualify():
    result = assess_measurements(measurements(), CONFIG)
    assert result["status"] == "PASS" and result["admission_gate_passed"]
    assert result["accepted_fixed_flops_by_worker"] == {"0": 3, "1": 3}
    assert len(result["late_parity"]) == 4
    assert result["late_parity_iterations"] == LATE_PARITY_ITERATIONS
    assert not result["throughput"]["performance_gate"]


def test_some_conservative_fallbacks_permitted_but_not_fallback_only_worker():
    data = measurements()
    for row in data[0]["records"]:
        if row["position"] != FLOP_POSITIONS[0]["name"]:
            row["diagnostics"].update(flop_searched_decisions=0, flop_fallback_decisions=1)
    assert assess_measurements(data, CONFIG)["status"] == "PASS"
    data[0]["records"][0]["diagnostics"].update(flop_searched_decisions=0, flop_fallback_decisions=1)
    result = assess_measurements(data, CONFIG)
    assert result["status"] == "FAIL"
    assert any("all fixed flop" in reason for reason in result["failures"])


@pytest.mark.parametrize("field,value,reason", [
    ("flop_actual_bucket_updates", 2, "actual-hand"),
    ("flop_branch_coverage_min_sum", .69, "branch support"),
    ("flop_branch_ess_min_sum", float("nan"), "branch ESS"),
    ("flop_actual_bucket_ess", 7.9, "actual-hand ESS"),
    ("flop_stability_checks", 2, "stability checks"),
    ("flop_stability_tv_max_sum", .121, "stabilize"),
    ("flop_stability_tv_max_sum", float("nan"), "stabilize"),
    ("flop_backend_pending_minibatch", 1, "pending"),
    ("stop_finalization_time_limit", 1, "finalization"),
])
def test_accepted_search_must_meet_each_published_gate(field, value, reason):
    data = measurements()
    data[0]["records"][0]["diagnostics"][field] = value
    result = assess_measurements(data, CONFIG)
    assert result["status"] == "FAIL" and not result["admission_gate_passed"]
    assert any(reason in message for message in result["failures"])


@pytest.mark.parametrize("change", ["missing", "child_alive", "parent_alive", "deadline", "commit", "illegal", "error"])
def test_incomplete_or_unverified_measurements_fail_closed(change):
    data = measurements()
    if change == "missing":
        data[0]["records"].pop()
    elif change == "child_alive":
        data[0]["rollout_cleanup_verified"] = False
    elif change == "parent_alive":
        data[0]["workers_stopped"] = False
    elif change == "deadline":
        data[0]["records"][0]["wall_seconds"] = 61.
    elif change == "commit":
        data[0]["records"][0]["immutable_actual_commit_verified"] = False
    elif change == "illegal":
        data[0]["records"][0]["normalized_legal_policy_verified"] = False
    else:
        data[0]["error"] = "worker crashed"
    assert assess_measurements(data, CONFIG)["status"] == "FAIL"


def test_configured_worker_count_does_not_substitute_for_actual_parallel_work():
    data = measurements()
    for row in data[0]["records"]:
        row["diagnostics"]["flop_rollout_peak_active_workers"] = 1
    result = assess_measurements(data, CONFIG)
    assert result["status"] == "FAIL"
    assert any("genuine child-process" in reason for reason in result["failures"])


def test_no_speedup_requirement_or_strategic_outcome_adaptation():
    data = measurements()
    for row in data[0]["records"]:
        row["diagnostics"]["flop_completed_batches"] = 20
        row["winnings_bb"] = -10000
    assert assess_measurements(data, CONFIG)["status"] == "PASS"


def test_branch_weighted_ess_is_not_mistaken_for_per_bucket_threshold():
    data = measurements()
    # 70% of mass can satisfy ESS>=8 while the rest has zero support.
    for row in data[0]["records"]:
        row["diagnostics"]["flop_branch_ess_min_sum"] = 5.6
    assert assess_measurements(data, CONFIG)["status"] == "PASS"


def test_claimed_acceptance_requires_explicit_branch_certificate():
    data = measurements()
    data[0]["records"][0]["branch_certificate"]["support_passed"] = False
    assert assess_measurements(data, CONFIG)["status"] == "FAIL"


@pytest.mark.parametrize("change", ["different_policy", "unfinished", "fallback", "duplicate"])
def test_late_reference_requires_equal_completed_work_and_policy(change):
    data = measurements()
    row = data[2]["records"][0]
    if change == "different_policy":
        row["probabilities"] = {0: .3, 1: .7}
    elif change == "unfinished":
        row["diagnostics"]["late_completed_iterations"] = LATE_PARITY_ITERATIONS - 1
    elif change == "fallback":
        row["diagnostics"]["searched_decisions"] = 0
    else:
        data[2]["records"][1] = deepcopy(row)
    assert assess_measurements(data, CONFIG)["status"] == "FAIL"


def test_late_fixed_work_covers_each_public_card_without_relaxing_played_agent_gates():
    from hunl_escher.balanced_flop_evaluate import default_configurations
    from hunl_escher.parallel_range_search import ParallelRangeSearch
    configurations = default_configurations()
    turn = next(spec for spec in LATE_POSITIONS if spec["street"] == 2)
    board = turn["board"][:4]
    # Use the genuine backend's card scheduler with only tree construction and
    # traversal stubbed out. This regression reproduces the failed cloud gate
    # without spending a minute solving a poker game.
    solver = SimpleNamespace(
        street=2, batch_size=configurations["parallel"]["batch_size"],
        rng=np.random.default_rng(random.Random(PREFLIGHT_SEED).getrandbits(64)),
        board_counts={card: 0 for card in range(52) if card not in board},
        tree_preparation_seconds=0., traversal_seconds=0., _executor=None,
        _pack=lambda card: card, _admit=lambda size: None,
        _working_bytes=lambda item: 0, _pair=lambda item: {}, _check=lambda: None)
    old_counts = None
    for iteration in range(LATE_PARITY_ITERATIONS):
        cards, _ = ParallelRangeSearch._batch(solver)
        for card in set(cards):
            solver.board_counts[card] += 1
        if iteration + 1 == 512:
            old_counts = dict(solver.board_counts)
    assert old_counts is not None
    assert [(card, count) for card, count in old_counts.items() if count < 4] == [(45, 3)]
    assert min(solver.board_counts.values()) == 11
    for config in configurations.values():
        assert config["late_iterations"] == 1048576
        assert config["turn_min_iterations"] == 512
        assert config["late_min_board_samples"] == 48
        assert config["turn_min_updates_per_board"] == 4
        assert config["max_decision_seconds"] == 60.
        assert len(solver.board_counts) >= config["late_min_board_samples"]
        assert min(solver.board_counts.values()) >= config["turn_min_updates_per_board"]


def test_late_fallback_failure_identifies_arm_and_coverage_rejection():
    data = measurements()
    row = next(row for row in data[2]["records"] if row["street"] == 2)
    row["diagnostics"].update(searched_decisions=0, late_rejected_board_coverage=1,
        parallel_backend_turn_distinct_boards=48,
        parallel_backend_turn_boards_at_least_four_sweeps=47)
    result = assess_measurements(data, CONFIG)
    message = next(message for message in result["failures"] if "late reference fell back" in message)
    assert f"worker{row['worker_id']}/{row['position']}/{row['arm']}" in message
    assert "late_rejected_board_coverage" in message
    assert "parallel_backend_turn_boards_at_least_four_sweeps': 47" in message


def test_missing_phase_cannot_silently_omit_comparator():
    assert assess_measurements(measurements()[:2], CONFIG)["status"] == "FAIL"


def test_synthetic_admission_probe_catches_weak_sibling_and_instability():
    result = verify_admission_rules()
    assert result["status"] == "VERIFIED"
    assert result["unsupported_consequential_sibling_rejected"]
    assert result["unstable_strategy_rejected"]


@pytest.mark.parametrize("seconds,threads", [(901., 12), (0., 12), (float("nan"), 12), (900., 16)])
def test_preflight_budget_and_actual_resource_layout_are_bounded(seconds, threads, tmp_path):
    with pytest.raises(ValueError, match="900-second"):
        run_preflight("not-loaded.pkl", tmp_path, max_seconds=seconds, solver_threads=threads)
