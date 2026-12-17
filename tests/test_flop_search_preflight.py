"""Fixed-position gates cannot silently qualify fallback-only or undersized runs."""
from copy import deepcopy

import pytest

from hunl_escher.flop_search_preflight import POSITIONS, assess_measurements, fixed_position


def measurements():
    values = []
    for phase, workers, threads in (("serial12", 1, 12), ("serial16", 1, 16), ("concurrent12", 2, 12)):
        records = []
        for worker in range(workers):
            for spec in POSITIONS:
                diagnostic = dict(searched_decisions=1, late_completed_iterations=10000)
                if spec["street"] == 1:
                    diagnostic.update(flop_searched_decisions=1, flop_actual_bucket_updates=100,
                        flop_completed_batches=100,
                        flop_root_coverage_sum=.8, flop_opponent_response_coverage_sum=.8,
                        flop_continuation_0_coverage_sum=.8, flop_continuation_1_coverage_sum=.8,
                        flop_payoff_mcse_count=1000)
                records.append(dict(position=spec["name"], street=spec["street"], worker_id=worker,
                    diagnostics=diagnostic, wall_seconds=59.5, immutable_actual_commit_verified=True))
        values.append(dict(phase=phase, workers=workers, threads=threads, records=records,
                           workers_stopped=True, error=None))
    return values


CONFIG = dict(early_min_updates=16, early_min_opponent_coverage=.5)


def test_full_real_layout_and_single_reference_pass_resource_gate():
    result = assess_measurements(measurements(), CONFIG)
    assert result["status"] == "PASS"
    assert result["failures"] == []
    assert result["resource_comparisons"]["twelve_vs_sixteen"]["1"]["ratio"] == 1
    assert result["resource_comparisons"]["concurrent12_vs_serial12"]["2"]["ratio"] == 1


@pytest.mark.parametrize("field,value,reason", [
    ("flop_searched_decisions", 0, "deployment"),
    ("flop_actual_bucket_updates", 2, "actual-hand"),
    ("flop_completed_batches", 2, "learning rounds"),
    ("flop_root_coverage_sum", .1, "supported reach"),
    ("flop_opponent_response_coverage_sum", .1, "supported reach"),
    ("flop_continuation_0_coverage_sum", .1, "supported reach"),
    ("flop_continuation_1_coverage_sum", .1, "supported reach"),
    ("flop_payoff_mcse_count", 0, "uncertainty"),
    ("stop_finalization_time_limit", 1, "finalization"),
])
def test_search_acceptance_coverage_uncertainty_and_finalization_are_gated(field, value, reason):
    data = measurements()
    data[0]["records"][0]["diagnostics"][field] = value
    result = assess_measurements(data, CONFIG)
    assert result["status"] == "FAIL"
    assert any(reason in message for message in result["failures"])


def test_material_per_decision_work_loss_not_hidden_by_longer_total_runtime():
    data = measurements()
    for measurement in data:
        if measurement["phase"] != "serial16":
            for record in measurement["records"]:
                record["diagnostics"]["late_completed_iterations"] = 7000
    result = assess_measurements(data, CONFIG)
    assert result["status"] == "FAIL"
    assert result["resource_comparisons"]["twelve_vs_sixteen"]["2"]["ratio"] == pytest.approx(.7)
    assert any("twelve_vs_sixteen/street2" in message for message in result["failures"])


def test_concurrent_contention_is_measured_against_serial_production_threads():
    data = measurements()
    for record in data[2]["records"]:
        record["diagnostics"]["flop_actual_bucket_updates"] = 50
    result = assess_measurements(data, CONFIG)
    assert result["status"] == "FAIL"
    assert result["resource_comparisons"]["concurrent12_vs_serial12"]["1"]["ratio"] == .5


@pytest.mark.parametrize("change", ["missing", "alive", "deadline", "commit", "error"])
def test_incomplete_or_unverified_measurements_fail_closed(change):
    data = measurements()
    if change == "missing":
        data[2]["records"].pop()
    elif change == "alive":
        data[2]["workers_stopped"] = False
    elif change == "deadline":
        data[2]["records"][0]["wall_seconds"] = 61
    elif change == "commit":
        data[2]["records"][0]["immutable_actual_commit_verified"] = False
    else:
        data[2]["error"] = "worker crashed"
    assert assess_measurements(data, CONFIG)["status"] == "FAIL"


def test_fixed_positions_have_valid_distinct_cards_and_requested_streets():
    from hunl_escher.game import load_hunl_game
    game = load_hunl_game()
    for spec in POSITIONS:
        state = fixed_position(game, spec)
        assert state.decision_view().street == spec["street"]
        assert len(state._cards) == len(set(state._cards))
        assert not state.is_terminal() and not state.is_chance_node()
