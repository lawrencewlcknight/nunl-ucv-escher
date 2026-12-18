"""Admission exercises the live candidate; cleanup/quality failures are closed."""
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import sys
import time
from types import SimpleNamespace

import pytest
import numpy as np

from hunl_escher import combined_flop_slumbot_preflight as preflight
from hunl_escher.combined_flop_slumbot_config import search_configuration


# Connected flop: actual P368 vectors from the 20261218 failed head-to-head
# qualification. Raw float32 softmax mass differs from one by 1.1228e-7.
CLOUD_RAW_BLUEPRINT = {1: .31330740451812744, 2: .329804003238678,
    4: .16714084148406982, 5: .189127117395401, 6: .000620745646301657}
CLOUD_PLAYED_BLUEPRINT = {1: .31330736933916836, 2: .32980396620743846,
    4: .16714082271706737, 5: .1891270961597231, 6: .0006207455766027434}


def qualified_measurement():
    configuration = search_configuration()
    cpus = [list(range(12 * worker, 12 * (worker + 1))) for worker in range(4)]
    records = []
    for worker in range(4):
        for spec in preflight.POSITIONS:
            rounds = 64
            diagnostic = (dict(flop_searched_decisions=1, flop_fallback_decisions=0,
                flop_actual_bucket_updates=64, flop_completed_batches=64,
                flop_branch_coverage_min_sum=1., flop_actual_bucket_ess=32.,
                flop_stability_checks=4, flop_stability_tv_max_sum=.01,
                flop_rollout_peak_active_workers=10, flop_rollout_worker_tasks=100,
                flop_rollout_worker_cpu_seconds=300.) if spec["street"] == 1 else
                dict(searched_decisions=1, late_completed_iterations=rounds))
            records.append(dict(position=spec["name"], street=spec["street"],
                arm="balanced_flop", worker_id=worker, cpu_affinity=cpus[worker],
                wall_seconds=59., cpu_seconds=100., search_seed=configuration["seed"],
                live_adapter_verified=True, normalized_legal_policy_verified=True,
                immutable_actual_commit_verified=True, deployed_search_mixture=.5,
                probabilities={0: .5, 1: .5}, frozen_blueprint_probabilities={0: .5, 1: .5},
                diagnostics=diagnostic, branch_certificate=dict(support_passed=True, stability_passed=True),
                solver_diagnostics=dict(completed_full_sweeps=rounds, turn_distinct_boards=48,
                    turn_board_counts={str(card): rounds for card in range(52) if card not in spec["board"][:4]},
                    completed_card_evaluations=48 * rounds, completed_seat_evaluations=96 * rounds)))
    return dict(records=records, workers=4, threads=12, workers_stopped=True,
        rollout_cleanup_verified=True, error=None), cpus


def test_actual_candidate_must_pass_all_four_teams_without_a_speed_gate():
    measurement, cpus = qualified_measurement()
    report = preflight.assess_measurement(measurement, cpus)
    assert report["status"] == "PASS"
    assert report["admission_gate_passed"]
    assert report["accepted_fixed_flops_by_worker"] == {str(w): 3 for w in range(4)}
    assert report["throughput_gate_enabled"] is False
    assert report["balanced_flop_historical_rate_reference"] is None
    assert all(item["retention"] < .9 for item in report["resource_comparisons"].values())


@pytest.mark.parametrize("defect", ["duplicate", "affinity", "late_partial", "late_fallback",
    "finalization", "unsupported", "stability", "pending", "false_certificate", "wrong_seed",
    "bad_mixture", "timing", "commit", "live_adapter", "legal_policy", "no_parallel",
    "descendants", "parents", "wrong_street", "wrong_arm", "bad_disposition"])
def test_fail_closed_on_candidate_or_lifecycle_defects(defect):
    measurement, cpus = qualified_measurement()
    row = measurement["records"][0]
    if defect == "duplicate":
        measurement["records"][-1] = deepcopy(row)
    elif defect == "affinity":
        row["cpu_affinity"] = cpus[1]
    elif defect == "late_partial":
        measurement["records"][3]["solver_diagnostics"]["completed_card_evaluations"] -= 1
    elif defect == "late_fallback":
        measurement["records"][3]["diagnostics"]["searched_decisions"] = 0
    elif defect == "finalization":
        row["diagnostics"]["stop_finalization_time_limit"] = 1
    elif defect == "unsupported":
        row["diagnostics"]["flop_branch_coverage_min_sum"] = .69
    elif defect == "stability":
        row["diagnostics"]["flop_stability_tv_max_sum"] = .13
    elif defect == "pending":
        row["diagnostics"]["flop_backend_pending_minibatch"] = 1
    elif defect == "false_certificate":
        row["branch_certificate"]["support_passed"] = False
    elif defect == "wrong_seed":
        row["search_seed"] += 1
    elif defect == "bad_mixture":
        row["deployed_search_mixture"] = float("nan")
    elif defect == "timing":
        row["wall_seconds"] = 61.
    elif defect == "commit":
        row["immutable_actual_commit_verified"] = False
    elif defect == "live_adapter":
        row["live_adapter_verified"] = False
    elif defect == "legal_policy":
        row["normalized_legal_policy_verified"] = False
    elif defect == "no_parallel":
        for record in measurement["records"]:
            if record["worker_id"] == 0:
                record["diagnostics"]["flop_rollout_peak_active_workers"] = 1
    elif defect == "descendants":
        measurement["rollout_cleanup_verified"] = False
    elif defect == "parents":
        measurement["workers_stopped"] = False
    elif defect == "wrong_street":
        row["street"] = 0
    elif defect == "wrong_arm":
        row["arm"] = "combined"
    elif defect == "bad_disposition":
        row["diagnostics"]["flop_fallback_decisions"] = 1
    report = preflight.assess_measurement(measurement, cpus)
    assert report["status"] == "FAIL" and not report["admission_gate_passed"]
    assert report["failures"]


def fallback(row):
    row["diagnostics"].update(flop_searched_decisions=0, flop_fallback_decisions=1)
    row["deployed_search_mixture"] = 0.
    row["branch_certificate"] = dict(support_passed=False, stability_passed=False)


def test_clean_flop_fallbacks_allowed_but_not_all_flop_positions():
    measurement, cpus = qualified_measurement()
    for row in measurement["records"]:
        if row["street"] == 1 and row["position"] != preflight.POSITIONS[0]["name"]:
            fallback(row)
    report = preflight.assess_measurement(measurement, cpus)
    assert report["status"] == "PASS"
    assert set(report["accepted_fixed_flops_by_worker"].values()) == {1}
    fallback(measurement["records"][0])
    assert preflight.assess_measurement(measurement, cpus)["status"] == "FAIL"


@pytest.mark.parametrize("defect", ["nonzero_mixture", "wrong_p368"])
def test_failed_admission_requires_the_actual_p368_fallback(defect):
    measurement, cpus = qualified_measurement()
    row = measurement["records"][0]
    fallback(row)
    if defect == "nonzero_mixture":
        row["deployed_search_mixture"] = .1
    else:
        row["probabilities"] = {0: .4, 1: .6}
    assert preflight.assess_measurement(measurement, cpus)["status"] == "FAIL"


def test_real_float32_reference_accepts_identical_normalized_fallback():
    measurement, cpus = qualified_measurement()
    row = measurement['records'][0]
    fallback(row)
    row.update(frozen_blueprint_probabilities={str(k): v for k, v in CLOUD_RAW_BLUEPRINT.items()},
               probabilities=CLOUD_PLAYED_BLUEPRINT.copy())
    unchanged = deepcopy(measurement)
    assert preflight.assess_measurement(measurement, cpus)['status'] == 'PASS'
    assert measurement == unchanged
    assert preflight.PREFLIGHT_REVISION == 2


@pytest.mark.parametrize('defect', ['shifted', 'played_nan', 'played_negative', 'played_mass',
    'played_missing', 'reference_nan', 'reference_negative', 'reference_empty', 'reference_missing'])
def test_fallback_reference_normalization_cannot_hide_invalid_play(defect):
    raw, actual = CLOUD_RAW_BLUEPRINT.copy(), CLOUD_PLAYED_BLUEPRINT.copy()
    if defect == 'shifted': actual[1] += 2e-8; actual[2] -= 2e-8
    elif defect == 'played_nan': actual[1] = float('nan')
    elif defect == 'played_negative': actual[6] = -.001
    elif defect == 'played_mass': actual = raw.copy()
    elif defect == 'played_missing': actual.pop(6)
    elif defect == 'reference_nan': raw[1] = float('nan')
    elif defect == 'reference_negative': raw[6] = -.001
    elif defect == 'reference_empty': raw = {}
    elif defect == 'reference_missing': raw.pop(6)
    measurement, cpus = qualified_measurement()
    row = measurement['records'][0]
    fallback(row)
    row.update(frozen_blueprint_probabilities=raw, probabilities=actual)
    assert preflight.assess_measurement(measurement, cpus)['status'] == 'FAIL'


def mock_admission(monkeypatch, tmp_path):
    checkpoint = tmp_path / "P368.pkl"
    checkpoint.write_bytes(b"fixture")
    measurement, cpus = qualified_measurement()
    monkeypatch.setattr(preflight, "verify_tested_sources", lambda: {"status": "VERIFIED"})
    monkeypatch.setattr(preflight, "allocate_cpu_sets", lambda *a: cpus)
    monkeypatch.setattr(preflight, "_verify_adapters", lambda *a: dict(status="VERIFIED",
        workers_stopped=True, rollout_cleanup_verified=True))
    def measure(path, configuration, allocations, deadline):
        assert configuration == search_configuration()
        assert allocations == cpus
        assert deadline > time.monotonic()
        return measurement
    monkeypatch.setattr(preflight, "_measure", measure)
    return checkpoint, measurement


def test_qualification_persists_provenance_and_full_cleanup(monkeypatch, tmp_path):
    checkpoint, _ = mock_admission(monkeypatch, tmp_path)
    destination = tmp_path / "preflight"
    report = preflight.run_preflight(checkpoint, destination)
    assert report["status"] == "PASS" and report["workers_stopped"]
    assert report["rollout_cleanup_verified"] and report["search_configuration"] == search_configuration()
    assert report["search_seed"] == 20261223
    assert report["fixed_positions_are_not_pilot_hands"]
    assert json.loads((destination / "preflight.json").read_text())["status"] == "PASS"
    with pytest.raises(FileExistsError):
        preflight.run_preflight(checkpoint, destination)


@pytest.mark.parametrize("failure", ["incorrect_payoffs", "children_running", "cleanup_unverified"])
def test_adapter_validation_blocks_all_live_search_on_failure(monkeypatch, tmp_path, failure):
    checkpoint, _ = mock_admission(monkeypatch, tmp_path)
    adapter = dict(status="VERIFIED", workers_stopped=True, rollout_cleanup_verified=True)
    adapter[{"incorrect_payoffs": "status", "children_running": "workers_stopped",
             "cleanup_unverified": "rollout_cleanup_verified"}[failure]] = "FAILED" if failure == "incorrect_payoffs" else False
    monkeypatch.setattr(preflight, "_verify_adapters", lambda *a: adapter)
    monkeypatch.setattr(preflight, "_measure", lambda *a: pytest.fail("Must not begin candidate qualification"))
    report = preflight.run_preflight(checkpoint, tmp_path / "preflight")
    assert report["status"] == "FAIL" and not report["admission_gate_passed"]


def test_position_worker_keeps_production_seed_and_closes_rollout_pool(monkeypatch):
    import torch
    from hunl_escher import balanced_flop_rollouts, combined_range_search, flop_solver
    from hunl_escher import combined_flop_slumbot_policy as adapter
    from hunl_escher.combined_balanced_flop_search import CombinedBalancedFlopConfig
    configuration = search_configuration()
    closed, decisions = [], []
    class FakeAgent:
        action_menu = ("check_call",)
        def __init__(self, **kwargs):
            self.policy = SimpleNamespace(config=CombinedBalancedFlopConfig(**configuration),
                blueprint=SimpleNamespace(feature_encoder=SimpleNamespace(metadata=lambda: {"id": "p368"})))
        def close(self):
            closed.append("agent")
    monkeypatch.setattr(adapter, "CombinedBalancedFlopSearchAgent", FakeAgent)
    monkeypatch.setattr(preflight, "_own_process_group", lambda *a: None)
    monkeypatch.setattr(preflight, "apply_cpu_set", lambda cpus: cpus)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: None)
    monkeypatch.setattr(combined_range_search, "warmup_compiled", lambda: None)
    monkeypatch.setattr(flop_solver, "warmup_compiled", lambda: None)
    monkeypatch.setattr(balanced_flop_rollouts, "get_worker_pool",
        lambda workers, **kwargs: SimpleNamespace(worker_pids=list(range(workers))))
    monkeypatch.setattr(balanced_flop_rollouts, "shutdown_worker_pools", lambda: closed.append("pool") or True)
    def record(agent, spec, **kwargs):
        decisions.append(asdict(agent.policy.config))
        return dict(position=spec["name"])
    monkeypatch.setattr(preflight, "_decision_record", record)
    messages = queue.Queue()
    preflight._position_worker("fixture", configuration, preflight.POSITIONS[:3], list(range(12)),
        0, SimpleNamespace(wait=lambda **kwargs: None), messages, time.monotonic() + 1000., os.getpid())
    assert decisions == [configuration] * 3
    assert closed == ["agent", "agent", "agent", "pool"]
    events = list(messages.queue)
    assert events[-1] == (0, "done", {"rollout_workers_stopped": True})
    assert not any(event == "error" for _, event, _ in events)


@pytest.mark.parametrize("defect", [None, "likelihood", "sampled_action", "callback", "commitment"])
def test_decision_fixture_exercises_live_choose_and_checks_played_policy(monkeypatch, defect):
    from hunl_escher.game import DEFAULT_ACTION_MENU, load_hunl_game
    from hunl_escher.modicum import HANDS, HAND_INDEX
    spec = preflight.LATE_POSITIONS[0]
    game = load_hunl_game(DEFAULT_ACTION_MENU)
    view = preflight.fixed_position(game, spec).decision_view()
    actions = np.flatnonzero(view.legal_mask).tolist()
    probabilities = {action: 1. / len(actions) for action in actions}
    native_probabilities = {view.native_actions[action]: value for action, value in probabilities.items()}
    calls = []
    class Policy:
        config = SimpleNamespace(seed=search_configuration()["seed"])
        blueprint = SimpleNamespace(action_probabilities_from_view=lambda view:
            {action: value * 1.000000112282578 for action, value in probabilities.items()})
        last_rows = [probabilities.copy() for _ in HANDS]
        last_turn_deployed_mixture = 0.
        last_solve_diagnostics = {}
        last_flop_certificate = None
        def action_probabilities_from_view(self, state_view):
            calls.append("policy")
            return probabilities.copy()
        def diagnostics(self):
            return dict(searched_decisions=0)
    policy = Policy()
    policy.beliefs = SimpleNamespace(likelihood=lambda state_view, action:
        np.full(len(HANDS), native_probabilities[action] + (.1 if defect == "likelihood" else 0.)))
    if defect == "commitment":
        policy.last_rows[HAND_INDEX[tuple(sorted(view.hole_cards))]][actions[0]] += .1
    class Agent:
        action_menu = DEFAULT_ACTION_MENU
        on_decision = None
        def choose(self, state_view):
            calls.append("choose")
            self.policy.action_probabilities_from_view(state_view)
            if defect != "callback":
                self.on_decision(dict(outcome="returned", over_limit=False, elapsed_seconds=.01))
            return -1 if defect == "sampled_action" else actions[0]
    agent = Agent()
    agent.policy = policy
    original = policy.action_probabilities_from_view
    if defect:
        with pytest.raises(ValueError):
            preflight._decision_record(agent, spec, worker_id=0)
    else:
        result = preflight._decision_record(agent, spec, worker_id=0)
        assert result["live_adapter_verified"] and result["immutable_actual_commit_verified"]
        assert result["probabilities"] == probabilities and result["selected_action"] == actions[0]
        assert result['frozen_blueprint_probabilities'] == probabilities
        assert result["search_seed"] == search_configuration()["seed"]
    assert calls == ["choose", "policy"]
    assert agent.on_decision is None and policy.action_probabilities_from_view == original


def _fail_after_unregistered_child(checkpoint, configuration, specs, cpus, worker,
                                   barrier, messages, deadline, expected_parent):
    preflight._own_process_group(expected_parent)
    child = os.fork()
    if child == 0:
        time.sleep(60.)
        os._exit(0)
    Path(checkpoint + f".{worker}.pid").write_text(str(child))
    barrier.wait(timeout=10.)
    messages.put((worker, "error", "Initialization failed before child registration"))
    time.sleep(60.)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Batch process-group lifecycle")
def test_initialization_failure_stops_even_unregistered_rollout_descendants(tmp_path):
    from hunl_escher.balanced_flop_preflight import _pid_running
    marker = tmp_path / "fixture"
    measurement = preflight._measure(marker, search_configuration(),
        [list(range(12 * w, 12 * (w + 1))) for w in range(4)], time.monotonic() + 30.,
        worker_target=_fail_after_unregistered_child)
    assert measurement["error"] and measurement["workers_stopped"]
    assert not measurement["rollout_cleanup_verified"]
    children = [int(path.read_text()) for path in tmp_path.glob("fixture.*.pid")]
    assert len(children) == 4 and all(not _pid_running(pid) for pid in children)
