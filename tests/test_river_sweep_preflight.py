"""Admission qualification requires real 64x48 work and honest fixed-layout evidence."""
from copy import deepcopy
import time
from types import SimpleNamespace

import pytest

from hunl_escher import river_sweep_preflight as preflight


def measurements():
    result = []
    for phase, workers in (("serial12", 1), ("concurrent12", 2)):
        records = []
        for worker in range(workers):
            for spec in preflight.POSITIONS:
                for arm in preflight.ARMS:
                    records.append(dict(position=spec["name"], street=spec["street"], arm=arm,
                        worker_id=worker, cpu_affinity=list(range(worker * 12, (worker + 1) * 12)),
                        wall_seconds=59.5, immutable_actual_commit_verified=True,
                        deployed_search_mixture=.5,
                        diagnostics=dict(searched_decisions=1, late_completed_iterations=64,
                            river_sweep_turn_searched_decisions=1),
                        solver_diagnostics=dict(completed_full_sweeps=64,
                            completed_card_evaluations=3072, completed_seat_evaluations=6144,
                            turn_distinct_boards=48, turn_board_counts={str(i): 64 for i in range(52)
                                if i not in spec["board"][:4]})))
        result.append(dict(phase=phase, workers=workers, threads=12, records=records,
                           workers_stopped=True, error=None))
    return result


def test_complete_matched_layout_passes_without_strength_gate():
    result = preflight.assess_measurements(measurements())
    assert result["status"] == "PASS" and result["measurement_admission_passed"]
    assert result["resource_comparisons"]["river_sweep"]["turn_unpaired"]["concurrent_over_serial"] == 1.


@pytest.mark.parametrize("key,value,reason", [
    ("completed_full_sweeps", 63, "64 complete"),
    ("turn_distinct_boards", 47, "48 board"),
    ("turn_board_counts", {str(i): 64 for i in range(47)}, "48 board"),
    ("turn_board_counts", {str(i): 63 if i == 47 else 64 for i in range(48)}, "48 board"),
    ("completed_card_evaluations", 3071, "public-card"),
    ("completed_seat_evaluations", 6143, "both seats"),
])
def test_partial_or_undersized_sweeps_cannot_qualify(key, value, reason):
    data = measurements()
    data[0]["records"][0]["solver_diagnostics"][key] = value
    result = preflight.assess_measurements(data)
    assert result["status"] == "FAIL"
    assert any(reason in item for item in result["failures"])


@pytest.mark.parametrize("kind", ["missing", "duplicate", "phase", "threads", "overlap", "alive",
                                  "deadline", "nonfinite", "commit", "fallback", "mixture", "finalization"])
def test_bad_measurements_fail_closed(kind):
    data = measurements()
    record = data[1]["records"][0]
    if kind == "missing": data[0]["records"].pop()
    elif kind == "duplicate": data[0]["records"][-1] = deepcopy(data[0]["records"][0])
    elif kind == "phase": data[1]["phase"] = "serial12"
    elif kind == "threads": data[0]["threads"] = 16
    elif kind == "overlap":
        for record in data[1]["records"]: record["cpu_affinity"] = list(range(12))
    elif kind == "alive": data[0]["workers_stopped"] = False
    elif kind == "deadline": record["wall_seconds"] = 60.251
    elif kind == "nonfinite": record["wall_seconds"] = float("nan")
    elif kind == "commit": record["immutable_actual_commit_verified"] = False
    elif kind == "fallback": record["diagnostics"]["searched_decisions"] = 0
    elif kind == "mixture": record["deployed_search_mixture"] = .99
    else: record["diagnostics"]["stop_finalization_time_limit"] = 1
    assert preflight.assess_measurements(data)["status"] == "FAIL"


def test_contention_is_reported_without_parameter_selection_or_score_stopping():
    data = measurements()
    for record in data[0]["records"]:
        record["wall_seconds"] = 29.75
    result = preflight.assess_measurements(data)
    assert result["status"] == "PASS"
    assert result["resource_comparisons"]["river_sweep"]["turn_unpaired"]["concurrent_over_serial"] == .5


def test_contradictory_learning_round_counter_fails_even_with_full_card_coverage():
    data = measurements()
    data[0]["records"][0]["diagnostics"]["late_completed_iterations"] = 32
    result = preflight.assess_measurements(data)
    assert result["status"] == "FAIL"
    assert any("contradict" in failure for failure in result["failures"])


def test_fixed_positions_are_valid_repeatable_own_seed_turns_and_river():
    from hunl_escher.game import load_hunl_game
    assert preflight.POSITIONS == preflight._fixed_specs()
    assert [spec["street"] for spec in preflight.POSITIONS] == [2, 2, 2, 3]
    for spec in preflight.POSITIONS:
        state = preflight.fixed_position(load_hunl_game(), spec)
        assert state.decision_view().street == spec["street"]
        assert len(state._cards) == len(set(state._cards))
        assert not state.is_terminal() and not state.is_chance_node()


@pytest.mark.parametrize("budget", [0., 1800.1, float("inf")])
def test_preflight_budget_cannot_exceed_1800_seconds(tmp_path, budget):
    with pytest.raises(ValueError):
        preflight.run_preflight(tmp_path / "missing.pkl", tmp_path, max_seconds=budget)


@pytest.mark.parametrize("reference_sweeps,expected", [(64, "PASS"), (32, "FAIL")])
def test_orchestration_requires_independent_admission_reference_before_measurements(
        tmp_path, monkeypatch, reference_sweeps, expected):
    checkpoint = tmp_path / "checkpoint.pkl"
    checkpoint.write_bytes(b"frozen checkpoint identity")
    monkeypatch.setattr(preflight.os, "sched_getaffinity", lambda _: set(range(24)), raising=False)
    monkeypatch.setattr(preflight.os, "sched_setaffinity", lambda *args: None, raising=False)
    reference = dict(status="VERIFIED", admission_sweeps=reference_sweeps,
                     cards_per_sweep=48, average_delay=16, comparison_sweeps=256)
    monkeypatch.setattr(preflight, "_verify_backends", lambda cpus, deadline: dict(
        workers_stopped=True, backends={
            "parallel": dict(verification=dict(status="VERIFIED")),
            "river_sweep": dict(verification=dict(status="VERIFIED", admission_reference=reference))}))
    seen = []
    def measure(checkpoint, configurations, **kwargs):
        seen.append(kwargs)
        return next(value for value in measurements() if value["phase"] == kwargs["phase"])
    monkeypatch.setattr(preflight, "_measure", measure)
    result = preflight.run_preflight(checkpoint, tmp_path / "output")
    assert result["status"] == expected
    assert result["admission_gate_passed"] == (expected == "PASS")
    assert result["workers_stopped"]
    assert [value["workers"] for value in seen] == ([1, 2] if expected == "PASS" else [])
    assert all(value["threads"] == 12 and value["seed"] == preflight.PREFLIGHT_SEED for value in seen)
    assert (tmp_path / "output" / "engineering_preflight.json").exists()


def test_worker_publishes_first_failed_record_then_stops_without_more_decisions(monkeypatch):
    allocation = list(range(12))
    monkeypatch.setattr(preflight.os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(preflight.os, "sched_getaffinity", lambda _: allocation, raising=False)
    monkeypatch.setattr(preflight, "_initialize", lambda *args: (None, None))
    record = measurements()[0]["records"][0]
    record["solver_diagnostics"]["completed_full_sweeps"] = 63
    calls, events = [], []
    def decide(*args, **kwargs):
        calls.append(kwargs)
        return deepcopy(record)
    monkeypatch.setattr(preflight, "_decision_record", decide)
    preflight._position_worker("checkpoint", {}, preflight.POSITIONS, allocation, 0, "serial12",
        SimpleNamespace(wait=lambda **kwargs: None), SimpleNamespace(put=events.append),
        time.monotonic() + 1000.)
    assert len(calls) == 1
    assert [event for worker, event, value in events] == ["active", "record", "error"]
    assert events[1][2]["solver_diagnostics"]["completed_full_sweeps"] == 63
    assert "record preserved" in events[2][2]
