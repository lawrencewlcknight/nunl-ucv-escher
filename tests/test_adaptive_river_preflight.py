"""The fixed engineering check is bounded and never selects on playing score."""
from copy import deepcopy
import time
from types import SimpleNamespace

import pytest

from hunl_escher import adaptive_river_preflight as preflight


def measurements():
    result = []
    for phase, workers in (("serial12", 1), ("concurrent12", 2)):
        records = []
        for worker in range(workers):
            for spec in preflight.POSITIONS:
                for arm in preflight.ARMS:
                    record = dict(position=spec["name"], street=spec["street"], arm=arm,
                        worker_id=worker, cpu_affinity=list(range(worker * 12, (worker + 1) * 12)),
                        wall_seconds=59.5, immutable_actual_commit_verified=True,
                        all_hand_commit_available=True,
                        diagnostics=dict(searched_decisions=1, late_completed_iterations=4096,
                            adaptive_early_stop_deployed=int(arm == "adaptive_river" and spec["street"] == 3)),
                        solver_diagnostics={})
                    if arm == "parallel":
                        record["adaptive_vs_fullbudget_reference"] = dict(compatible_holdings=1081,
                            maximum_total_variation=.2, mean_total_variation=.01)
                    records.append(record)
        result.append(dict(phase=phase, workers=workers, threads=12, records=records,
                           workers_stopped=True, error=None))
    return result


def test_complete_matched_layout_passes_without_strength_gate():
    result = preflight.assess_measurements(measurements())
    assert result["status"] == "PASS" and result["measurement_admission_passed"]
    assert result["resource_comparisons"]["adaptive_river"]["turn_unpaired"]["concurrent_over_serial"] == 1.
    assert len(result["longer_budget_root_comparisons"]) == 12


@pytest.mark.parametrize("kind", ["missing", "duplicate", "phase", "threads", "overlap", "alive",
                                  "deadline", "nonfinite", "commit", "fallback", "updates", "finalization",
                                  "control_stopping", "reference", "reference_nan"])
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
    elif kind == "updates": record["diagnostics"]["late_completed_iterations"] = 511
    elif kind == "finalization": record["diagnostics"]["stop_finalization_time_limit"] = 1
    elif kind == "control_stopping": data[1]["records"][1]["diagnostics"]["adaptive_early_stop_deployed"] = 1
    elif kind == "reference": data[1]["records"][1].pop("adaptive_vs_fullbudget_reference")
    else: data[1]["records"][1]["adaptive_vs_fullbudget_reference"]["maximum_total_variation"] = float("nan")
    assert preflight.assess_measurements(data)["status"] == "FAIL"


def test_contention_large_policy_drift_and_no_early_stop_do_not_select_parameters():
    data = measurements()
    for record in data[0]["records"]:
        record["wall_seconds"] = 29.75
        record["diagnostics"]["adaptive_early_stop_deployed"] = 0
        if "adaptive_vs_fullbudget_reference" in record:
            record["adaptive_vs_fullbudget_reference"].update(maximum_total_variation=1., mean_total_variation=.8)
    result = preflight.assess_measurements(data)
    assert result["status"] == "PASS"
    assert result["resource_comparisons"]["adaptive_river"]["turn_unpaired"]["concurrent_over_serial"] == .5


def test_root_comparison_uses_all_hand_rows_and_full_legal_support():
    value = preflight._compare_rows({1: {0: .9, 1: .1}, 2: {0: 0., 1: 1.}},
                                    {1: {0: .8, 1: .2}, 2: {0: .8, 1: .2}})
    assert value["compatible_holdings"] == 2
    assert value["maximum_total_variation"] == pytest.approx(.8)
    assert value["mean_total_variation"] == pytest.approx(.45)
    with pytest.raises(ValueError): preflight._compare_rows({1: {0: 1.}}, {2: {0: 1.}})
    with pytest.raises(ValueError): preflight._compare_rows({1: {0: float("nan")}}, {1: {0: 1.}})


def test_fixed_positions_are_valid_repeatable_distinct_streets():
    from hunl_escher.game import load_hunl_game
    assert preflight.POSITIONS == preflight._fixed_specs()
    assert [spec["street"] for spec in preflight.POSITIONS] == [2, 2, 3, 3]
    for spec in preflight.POSITIONS:
        state = preflight.fixed_position(load_hunl_game(), spec)
        assert state.decision_view().street == spec["street"]
        assert len(state._cards) == len(set(state._cards))
        assert not state.is_terminal() and not state.is_chance_node()


@pytest.mark.parametrize("budget", [0., 1800.1, float("inf")])
def test_preflight_budget_cannot_exceed_1800_seconds(tmp_path, budget):
    with pytest.raises(ValueError):
        preflight.run_preflight(tmp_path / "missing.pkl", tmp_path, max_seconds=budget)


@pytest.mark.parametrize("reference_status,expected", [("VERIFIED", "PASS"), ("MISSING", "FAIL")])
def test_orchestration_requires_incremental_verification_before_measurements(
        tmp_path, monkeypatch, reference_status, expected):
    checkpoint = tmp_path / "checkpoint.pkl"
    checkpoint.write_bytes(b"frozen checkpoint identity")
    monkeypatch.setattr(preflight.os, "sched_getaffinity", lambda _: set(range(24)), raising=False)
    monkeypatch.setattr(preflight.os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(preflight, "_verify_backends", lambda cpus, deadline: dict(
        workers_stopped=True, backend=dict(verification=dict(status="VERIFIED")),
        incremental_verification=dict(status=reference_status)))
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


def test_worker_publishes_failed_record_then_stops_without_more_decisions(monkeypatch):
    allocation = list(range(12))
    monkeypatch.setattr(preflight.os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(preflight.os, "sched_getaffinity", lambda _: allocation, raising=False)
    monkeypatch.setattr(preflight, "_initialize", lambda *args: (None, None))
    record = measurements()[0]["records"][0]
    record["diagnostics"]["searched_decisions"] = 0
    record["_published_rows"] = {1: {0: 1.}}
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
    assert "_published_rows" not in events[1][2]
    assert "record preserved" in events[2][2]


def test_real_compiled_resume_and_deadline_identity():
    result = preflight.verify_incremental_backend()
    assert result["status"] == "VERIFIED" and len(result["checks"]) == 6
    assert result["maximum_absolute_error"] < 1e-10
