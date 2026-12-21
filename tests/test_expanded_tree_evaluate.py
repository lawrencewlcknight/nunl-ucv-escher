"""The scoring clock excludes startup; stopping is time-based and pair-honest."""
from copy import deepcopy
import json
from queue import Queue
from types import SimpleNamespace

import pytest

from hunl_escher import expanded_tree_evaluate as evaluator
from hunl_escher.combined_affinity import allocate_cpu_sets


def row(index, mean=1., complete=True):
    return dict(group_id=index, phase="main", complete=complete,
        legs_bb=[mean - 1, mean + 1] if complete else [1000.],
        diagnostics={arm: dict(searched_decisions=2, river_sweep_turn_searched_decisions=2,
            parallel_solve_seconds=4., late_completed_iterations=64,
            parallel_public_card_evaluations=3072) for arm in evaluator.ARMS},
        decision_seconds={arm: [2., 2.] for arm in evaluator.ARMS},
        decision_streets={arm: [2, 2] for arm in evaluator.ARMS},
        decision_cpu_seconds={arm: [20., 20.] for arm in evaluator.ARMS},
        decision_solver_diagnostics={arm: [{}, {}] for arm in evaluator.ARMS})


class Clock:
    def __init__(self): self.now = 0.
    def __call__(self): return self.now
    def sleep(self, duration): self.now += duration


class Runner:
    def __init__(self, clock, rows=(), partial=(), error=None, reached=True, initialization=37.):
        self.clock, self.rows, self.partial = clock, list(rows), list(partial)
        self.error, self.reached, self.initialization = error, reached, initialization
        self.closed = False
    def wait_ready(self, timeout):
        assert timeout == 1800
        self.clock.now += self.initialization
        return {"0": dict(pid=123, cpu_affinity=list(range(8)))}
    def collect_until(self, deadline, *, started):
        assert started == self.initialization
        assert deadline - started == 86400
        self.clock.now = deadline
        return dict(rows=self.rows, partial=self.partial, seconds=86400., error=self.error,
            time_budget_reached=self.reached, attempted_groups=len(self.rows) + len(self.partial),
            shutdown_seconds=.1)
    def close(self): self.closed = True


def test_twenty_four_hours_starts_after_readiness_and_is_successful_with_random_sample(tmp_path):
    clock = Clock()
    partial = row(2, complete=False)
    partial["diagnostics"]["expanded_tree"]["river_sweep_turn_fallback_decisions"] = 3
    runner = Runner(clock, [row(0, 1), row(1, 3)], [partial])
    report = evaluator.evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        qualification={}, clock=clock)
    assert report["status"] == "COMPLETE_TIME_BUDGET"
    assert report["initialization_seconds"] == 37
    assert report["play_seconds"] == report["requested_play_seconds"] == 86400
    assert report["elapsed_seconds"] == 86437
    assert report["completed_hands"] == 4 and report["independent_dealt_observations"] == 2
    assert report["completed_unpaired_hands"] == 1
    assert report["result"]["bb_per_100"] == 200
    assert not report["result"]["confirmatory"]
    assert report["inference_label"] == "DESCRIPTIVE_TIME_BOUNDED"
    assert report["plan"]["planned_hands"] is report["plan"]["planned_groups"] is None
    assert "missing_groups" not in report
    assert report["workers_stopped"] and runner.closed
    assert report["attempt_diagnostics"]["search_diagnostics"]["expanded_tree"]["river_sweep_turn_fallback_decisions"] == 3
    assert len((tmp_path / "main.jsonl").read_text().splitlines()) == 3
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert "Incomplete pairs: 1" in (tmp_path / "summary.md").read_text()
    assert not list(tmp_path.glob("pilot*"))


def test_even_huge_score_never_changes_timed_study(tmp_path):
    clock = Clock()
    report = evaluator.evaluate_with_runner(Runner(clock, [row(0, 10000), row(1, 11000)]), tmp_path,
        identity={}, configurations={}, qualification={}, clock=clock)
    assert report["play_seconds"] == 86400
    assert report["status"] == "COMPLETE_TIME_BUDGET"
    assert report["result"]["conclusion"] == "time_bounded_descriptive"
    assert not report["result"]["confirmatory"]


@pytest.mark.parametrize("error,reached", [("worker failed", True), (None, False)])
def test_failure_is_distinct_from_normal_time_completion(tmp_path, error, reached):
    clock = Clock()
    report = evaluator.evaluate_with_runner(Runner(clock, error=error, reached=reached), tmp_path,
        identity={}, configurations={}, qualification={}, clock=clock)
    assert report["status"] == "EVALUATION_ERROR"
    assert report["error"] and report["workers_stopped"]


def test_initialization_failure_stops_workers_and_never_starts_clock(tmp_path):
    clock = Clock()
    class Failed(Runner):
        def wait_ready(self, timeout): raise RuntimeError("checkpoint corrupt")
        def collect_until(self, *args, **kwargs): pytest.fail("must not start scoring")
    report = evaluator.evaluate_with_runner(Failed(clock), tmp_path, identity={}, configurations={},
        qualification={}, clock=clock)
    assert report["status"] == "EVALUATION_ERROR" and "checkpoint corrupt" in report["error"]
    assert report["play_seconds"] == 0 and report["workers_stopped"]


def test_analysis_failure_preserves_raw_rows_and_shutdown_proof(tmp_path):
    clock = Clock()
    malformed = row(0)
    malformed["decision_streets"]["expanded_tree"] = []
    report = evaluator.evaluate_with_runner(Runner(clock, [malformed]), tmp_path,
        identity={}, configurations={}, qualification={}, clock=clock)
    assert report["status"] == "EVALUATION_ERROR" and report["workers_stopped"]
    assert "aligned" in report["analysis_error"]
    assert (tmp_path / "main.jsonl").exists()


def test_parent_interruption_keeps_streamed_scored_pairs_and_inflight_attempts(tmp_path):
    clock = Clock()
    class Interrupted(Runner):
        def collect_until(self, deadline, *, started):
            self.callback("group_complete", row(0, 7.))
            assert len((tmp_path / "main.jsonl").read_text().splitlines()) == 1
            self.callback("leg_progress", row(1, complete=False))
            clock.now += 10
            raise KeyboardInterrupt("stop")
    report = evaluator.evaluate_with_runner(Interrupted(clock), tmp_path,
        identity={}, configurations={}, qualification={}, clock=clock)
    assert report["status"] == "EVALUATION_ERROR" and report["workers_stopped"]
    assert report["completed_hands"] == 2 and report["completed_unpaired_hands"] == 1
    assert len(report["partial_groups"]) == 1 and report["attempted_groups"] == 2
    assert report["play_seconds"] == 10
    assert len((tmp_path / "main.jsonl").read_text().splitlines()) == 2
    assert report["partial_groups"][0]["censoring_reason"] == "parent_interrupted"


def test_partial_pairs_and_duplicate_ids_rejected_from_inference():
    with pytest.raises(ValueError): evaluator.summarize([row(0, complete=False)])
    with pytest.raises(ValueError): evaluator.summarize([row(0), row(0)])



def test_only_declared_time_and_memory_configuration_values_change():
    configurations = evaluator.default_configurations()
    candidate, control = [configurations[arm] for arm in evaluator.ARMS]
    assert {key for key in candidate if candidate[key] != control[key]} == {"max_decision_seconds", "max_memory_bytes"}
    assert candidate["max_decision_seconds"] == 300 and candidate["max_memory_bytes"] == 32 * 1024**3
    assert control["max_decision_seconds"] == 60 and control["max_memory_bytes"] == 16 * 1024**3
    for config in configurations.values():
        assert config["solver_threads"] == 12 and config["batch_size"] == 48
        assert config["turn_min_iterations"] == 64 and config["late_iterations"] == 1048576
        assert config["early_search_enabled"] is False
        assert config["late_prior_iterations"] == 64


def qualification():
    return dict(status="PASS", admission_gate_passed=True, workers_stopped=True,
        checkpoint_sha256="frozen", selected_layout=dict(workers=2, threads=12),
        configurations=evaluator.default_configurations())


def test_qualification_pins_engine_layout_and_checkpoint():
    value = qualification()
    assert evaluator.validate_qualification(value, "frozen")[:2] == (2, 12)
    for key, change in (("workers_stopped", False), ("checkpoint_sha256", "other"),
                        ("selected_layout", dict(workers=3, threads=8))):
        altered = deepcopy(value)
        altered[key] = change
        with pytest.raises(ValueError): evaluator.validate_qualification(altered, "frozen")
    altered = deepcopy(value)
    altered["configurations"]["combined"]["turn_min_iterations"] = 65
    with pytest.raises(ValueError): evaluator.validate_qualification(altered, "frozen")


def test_diagnostics_separate_deployment_and_fallback():
    value = row(0)
    for arm in evaluator.ARMS:
        value["decision_solver_diagnostics"][arm] = [
            dict(late_completed_iterations=64, street_2_searched=1, late_mixture_sum=.5,
                 expanded_tree_coverage_certificates=1, parallel_backend_expanded_tree_covered_hand_rows=1128, parallel_backend_expanded_tree_covered_action_cells=6768),
            dict(late_completed_iterations=20)]
    result = evaluator._diagnostics([value])["tree_menu_comparison"]
    for arm in evaluator.ARMS:
        street = result[arm]["by_street"]["2"]
        assert street["deployed_decisions"] == street["fallback_decisions"] == 1
        assert street["mean_mixture_including_fallback"] == .25
        assert street["deployed_completed_rounds"]["mean"] == 64


def test_remaining_initialization_allowance_is_used(tmp_path):
    clock = Clock()
    class Limited(Runner):
        def wait_ready(self, timeout):
            assert timeout == 123
            self.clock.now += self.initialization
            return {}
    report = evaluator.evaluate_with_runner(Limited(clock), tmp_path, identity={}, configurations={},
        qualification={}, clock=clock, initialization_max_seconds=123)
    assert report["status"] == "COMPLETE_TIME_BUDGET"


def test_readiness_after_setup_deadline_never_starts_scored_play(tmp_path):
    clock = Clock()
    class Late(Runner):
        def wait_ready(self, timeout):
            self.clock.now += timeout + 1
            return {}
        def collect_until(self, *args, **kwargs):
            pytest.fail("Expired setup must not start the study")
    report = evaluator.evaluate_with_runner(Late(clock), tmp_path, identity={}, configurations={},
        qualification={}, clock=clock, initialization_max_seconds=123)
    assert report["status"] == "EVALUATION_ERROR"
    assert report["workers_stopped"] and report["play_seconds"] == 0
    assert "setup allowance" in report["error"]


def test_design_serialization_is_part_of_remaining_setup_budget(tmp_path, monkeypatch):
    clock = Clock()
    write = evaluator._write_json
    def slow_write(path, value):
        write(path, value)
        if path.name == "design.json":
            clock.now += 7
    monkeypatch.setattr(evaluator, "_write_json", slow_write)
    class Limited(Runner):
        def wait_ready(self, timeout):
            assert timeout == 116
            self.initialization = clock.now
            return {}
    report = evaluator.evaluate_with_runner(Limited(clock), tmp_path, identity={}, configurations={},
        qualification={}, clock=clock, initialization_max_seconds=123)
    assert report["status"] == "COMPLETE_TIME_BUDGET"
    assert report["initialization_seconds"] == 7


@pytest.mark.parametrize("seconds", [0, -1, 1801, float("nan"), float("inf")])
def test_invalid_initialization_allowance_is_rejected(tmp_path, seconds):
    with pytest.raises(ValueError):
        evaluator.evaluate_with_runner(Runner(Clock()), tmp_path, identity={}, configurations={},
            qualification={}, initialization_max_seconds=seconds)


def test_real_duplicate_deals_are_swapped_with_same_engine_factory():
    from hunl_escher.game import load_hunl_game
    import time
    seen = []
    class Uniform:
        def reset_hand(self): pass
        def action_probabilities_from_view(self, view, *, decision_deadline=None):
            seen.append((view.player, tuple(view.hole_cards)))
            actions = [i for i, allowed in enumerate(view.legal_mask) if allowed]
            return {i: 1/len(actions) for i in actions}
        def diagnostics(self): return {}
        def close(self): pass
    calls = []
    def factory(arm, game, blueprint, config, seed):
        calls.append((arm, seed))
        return Uniform()
    group = evaluator.duplicate_group(load_hunl_game(), None, evaluator.default_configurations(),
        factory=factory, seed=evaluator.DEFAULT_SEED, phase="main", group_id=0,
        deadline=time.monotonic()+30)
    assert group["complete"] and len(group["legs_bb"]) == 2, group.get("error")
    assert [arm for arm, seed in calls] == list(evaluator.ARMS)*2
    assert seen


@pytest.mark.parametrize("change", [
    {"expanded_tree_coverage_certificates": 0}, {"parallel_backend_expanded_tree_covered_hand_rows": 1},
    {"late_mixture_sum": .875}, {"late_completed_iterations": 63},
])
def test_scored_diagnostics_reject_incomplete_deployment_certificate(change):
    value = row(0)
    record = dict(late_completed_iterations=64, street_2_searched=1, late_mixture_sum=.5,
        expanded_tree_coverage_certificates=1, parallel_backend_expanded_tree_covered_hand_rows=1128,
        parallel_backend_expanded_tree_covered_action_cells=6768)
    record.update(change)
    value["decision_solver_diagnostics"]["expanded_tree"][0] = record
    with pytest.raises(ValueError): evaluator._diagnostics([value])


def test_long_valid_candidate_decisions_do_not_look_like_control_deadline_violations():
    value=row(0)
    value["decision_seconds"]["expanded_tree"]=[295.,280.]
    value["decision_seconds"]["combined"]=[58.,59.]
    diagnostics=evaluator._diagnostics([value])
    assert diagnostics["decision_timing"]["expanded_tree"]["at_or_over_75_seconds"]==2
    for arm in evaluator.ARMS:
        limits=diagnostics["decision_budget_compliance"][arm]
        assert limits["decisions_over_declared_allowance"]==0
        assert limits["decisions_at_or_over_own_hard_guard"]==0
