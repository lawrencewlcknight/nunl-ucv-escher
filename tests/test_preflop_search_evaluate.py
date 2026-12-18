"""The scoring clock excludes startup; stopping is time-based and pair-honest."""
from copy import deepcopy
import json
from queue import Queue
from types import SimpleNamespace

import pytest

from hunl_escher import preflop_search_evaluate as evaluator
from hunl_escher.combined_affinity import allocate_cpu_sets


def row(index, mean=1., complete=True):
    return dict(group_id=index, phase="main", complete=complete,
        legs_bb=[mean - 1, mean + 1] if complete else [1000.],
        diagnostics={arm: dict(searched_decisions=2, flop_searched_decisions=1, preflop_searched_decisions=1 if arm == "preflop" else 0, street_2_searched=2, river_sweep_turn_searched_decisions=2,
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
        assert deadline - started == 43200
        self.clock.now = deadline
        return dict(rows=self.rows, partial=self.partial, seconds=43200., error=self.error,
            time_budget_reached=self.reached, attempted_groups=len(self.rows) + len(self.partial),
            shutdown_seconds=.1)
    def close(self): self.closed = True


def test_twelve_hours_starts_after_readiness_and_is_successful_with_random_sample(tmp_path):
    clock = Clock()
    partial = row(2, complete=False)
    partial["diagnostics"]["preflop"]["river_sweep_turn_fallback_decisions"] = 3
    runner = Runner(clock, [row(0, 1), row(1, 3)], [partial])
    report = evaluator.evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        qualification={}, clock=clock)
    assert report["status"] == "COMPLETE_TIME_BUDGET"
    assert report["initialization_seconds"] == 37
    assert report["play_seconds"] == report["requested_play_seconds"] == 43200
    assert report["elapsed_seconds"] == 43237
    assert report["completed_hands"] == 4 and report["independent_dealt_observations"] == 2
    assert report["completed_unpaired_hands"] == 1
    assert report["result"]["bb_per_100"] == 200
    assert not report["result"]["confirmatory"]
    assert report["inference_label"] == "DESCRIPTIVE_TIME_BOUNDED"
    assert report["plan"]["planned_hands"] is report["plan"]["planned_groups"] is None
    assert "missing_groups" not in report
    assert report["workers_stopped"] and runner.closed
    assert report["attempt_diagnostics"]["search_diagnostics"]["preflop"]["river_sweep_turn_fallback_decisions"] == 3
    assert len((tmp_path / "main.jsonl").read_text().splitlines()) == 3
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert "Incomplete pairs: 1" in (tmp_path / "summary.md").read_text()
    assert not list(tmp_path.glob("pilot*"))


def test_even_huge_score_never_changes_timed_study(tmp_path):
    clock = Clock()
    report = evaluator.evaluate_with_runner(Runner(clock, [row(0, 10000), row(1, 11000)]), tmp_path,
        identity={}, configurations={}, qualification={}, clock=clock)
    assert report["play_seconds"] == 43200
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
    malformed["decision_streets"]["preflop"] = []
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


def topology(tmp_path, n=24):
    for cpu in range(n):
        directory = tmp_path / f"cpu{cpu}" / "topology"
        directory.mkdir(parents=True)
        (directory / "physical_package_id").write_text("0")
        (directory / "core_id").write_text(str(cpu % 12))
    return tmp_path


@pytest.mark.parametrize("workers,threads", [(3, 8), (2, 12)])
def test_cpu_allocations_preserve_nonadjacent_smt_siblings(tmp_path, workers, threads):
    allocations = allocate_cpu_sets(workers, threads, range(24), topology_root=topology(tmp_path))
    assert len(allocations) == workers
    assert sorted(cpu for group in allocations for cpu in group) == list(range(24))
    for group in allocations:
        assert len(group) == threads
        for cpu in group:
            assert (cpu + 12 if cpu < 12 else cpu - 12) in group


def test_topology_missing_or_insufficient_capacity_fails_closed(tmp_path):
    with pytest.raises(RuntimeError, match="topology"):
        allocate_cpu_sets(3, 8, range(24), topology_root=tmp_path)
    with pytest.raises(RuntimeError, match="Insufficient"):
        allocate_cpu_sets(3, 8, range(23), topology_root=tmp_path)


def test_whole_core_allocations_never_split_siblings(tmp_path):
    with pytest.raises(RuntimeError, match="split"):
        allocate_cpu_sets(3, 7, range(24), topology_root=topology(tmp_path))


def make_collector(monkeypatch, clock, on_task):
    runner = object.__new__(evaluator.HeadToHeadRunner)
    runner.workers, runner.seed, runner.available = 1, evaluator.DEFAULT_SEED, {0}
    runner.progress, runner.callback, runner.closed = Queue(), None, False
    runner.processes = {0: SimpleNamespace(exitcode=None)}
    runner.queues = {0: SimpleNamespace(put=lambda task: on_task(runner, task))}
    runner.close = lambda: setattr(runner, "closed", True)
    monkeypatch.setattr(evaluator.time, "monotonic", clock)
    monkeypatch.setattr(evaluator.time, "sleep", clock.sleep)
    return runner


def test_timed_collector_requeues_whole_pairs_then_cancels_inflight(monkeypatch):
    clock = Clock()
    def on_task(runner, task):
        seed, phase, group_id, deadline = task
        value = row(group_id, complete=group_id == 0)
        if group_id == 0:
            value["finished_monotonic"] = clock()
            runner.progress.put((0, "result", value))
        else:
            value["active_decision"] = dict(started_monotonic=clock(), hard_deadline_monotonic=75., arm="preflop")
            runner.progress.put((0, "progress", value))
    runner = make_collector(monkeypatch, clock, on_task)
    result = runner.collect_until(.03, started=0.)
    assert [r["group_id"] for r in result["rows"]] == [0]
    assert [r["group_id"] for r in result["partial"]] == [1]
    assert result["attempted_groups"] == 2 and result["time_budget_reached"]
    assert result["partial"][0]["censoring_reason"] == "fixed_play_deadline"
    assert result["partial"][0]["censored_decision"]["observed_seconds"] > 0
    assert result["error"] is None and runner.closed


def test_final_drain_includes_predeadline_completion_and_excludes_late_completion(monkeypatch):
    clock = Clock()
    state = {}
    def on_task(runner, task): state["runner"] = runner
    runner = make_collector(monkeypatch, clock, on_task)
    def sleep(duration):
        clock.sleep(duration)
        if clock() >= .03:
            value = row(0)
            value["finished_monotonic"] = .029
            runner.progress.put((0, "result", value))
    monkeypatch.setattr(evaluator.time, "sleep", sleep)
    result = runner.collect_until(.03, started=0.)
    assert len(result["rows"]) == 1 and not result["partial"]
    assert result["time_budget_reached"] and runner.closed


def test_postdeadline_completed_pair_is_never_scored(monkeypatch):
    clock = Clock()
    def on_task(runner, task):
        value = row(0)
        value["finished_monotonic"] = .031
        runner.progress.put((0, "result", value))
    runner = make_collector(monkeypatch, clock, on_task)
    result = runner.collect_until(.03, started=0.)
    assert result["rows"] == [] and len(result["partial"]) == 1
    assert result["partial"][0]["completed_after_deadline"]
    assert not result["partial"][0]["complete"]


def test_predeadline_worker_error_stops_play_without_retry(monkeypatch):
    clock = Clock()
    def on_task(runner, task): runner.progress.put((0, "error", "solver failure"))
    runner = make_collector(monkeypatch, clock, on_task)
    result = runner.collect_until(20., started=0.)
    assert "solver failure" in result["error"]
    assert result["attempted_groups"] == 1 and not result["time_budget_reached"]
    assert runner.closed


def test_callback_failure_cannot_remove_an_accepted_pair_from_collection(monkeypatch, tmp_path):
    clock = Clock()
    journal = tmp_path / "main.jsonl"
    def on_task(runner, task):
        value = row(0)
        value["finished_monotonic"] = clock()
        runner.progress.put((0, "result", value))
    runner = make_collector(monkeypatch, clock, on_task)
    def callback(event, value):
        assert event == "group_complete"
        journal.write_text(json.dumps(value) + "\n")
        raise OSError("progress file unavailable")
    runner.callback = callback
    result = runner.collect_until(20., started=0.)
    assert "progress file unavailable" in result["error"]
    assert result["rows"] == [json.loads(journal.read_text())]
    assert result["partial"] == [] and result["attempted_groups"] == 1
    assert runner.closed


def test_production_qualification_must_be_passed_and_use_exact_checkpoint_and_configs(monkeypatch):
    configurations = {"preflop": dict(seed=evaluator.DEFAULT_SEED), "balanced_flop": dict(seed=evaluator.DEFAULT_SEED)}
    monkeypatch.setattr(evaluator, "default_configurations", lambda threads, artifact_directory: deepcopy(configurations))
    qualification = dict(status="PASS", admission_gate_passed=True, workers_stopped=True,
        checkpoint_sha256="abc", selected_layout=dict(workers=2, threads=12), configurations=configurations,
        artifact_directory="/tmp/frozen-preflop", artifact_manifest_sha256="a" * 64)
    assert evaluator.validate_qualification(qualification, "abc") == (2, 12, configurations)
    for key, value in [("status", "FAIL"), ("admission_gate_passed", False), ("workers_stopped", False),
                       ("checkpoint_sha256", "different"), ("selected_layout", dict(workers=4, threads=6)),
                       ("configurations", {})]:
        with pytest.raises(ValueError):
            evaluator.validate_qualification(dict(qualification, **{key: value}), "abc")


def test_qualified_agents_share_all_late_settings_and_only_candidate_adds_flop():
    configurations = evaluator.default_configurations(threads=12)
    candidate, control = configurations["preflop"], configurations["balanced_flop"]
    assert candidate["batch_size"] == control["batch_size"] == 48
    shared = candidate.keys() & control.keys()
    assert all(candidate[name] == control[name] for name in shared if not name.startswith("early_"))
    assert candidate["turn_min_iterations"] == control["turn_min_iterations"] == 64
    assert candidate["late_iterations"] == control["late_iterations"] == 1048576
    assert candidate["max_decision_seconds"] == 60
    assert candidate["solver_threads"] == control["solver_threads"] == 12
    assert candidate["parallel_rollout_workers"] == 10
    with pytest.raises(ValueError, match="twelve-thread"):
        evaluator.default_configurations(threads=8)


def test_per_arm_diagnostics_use_same_compiled_backend_prefix():
    result = evaluator.summarize([row(0), row(1)])
    assert result["comparison_meaningful"]
    for arm in evaluator.ARMS:
        assert result["solver_throughput"][arm]["iterations_per_solver_second"] == 16
        quality = result["river_integration_quality"][arm]
        assert quality["deployed_turn_decisions"] == 4
        assert quality["attempted_turn_decisions"] == 4
        assert quality["fallback_turn_decisions"] == 0
    assert "one CFR round" in result["iteration_scope"]


def test_candidate_must_deploy_flop_search_for_the_comparison_to_be_meaningful():
    value = row(0)
    value["diagnostics"]["preflop"]["preflop_searched_decisions"] = 0
    result = evaluator.summarize([value])
    assert not result["comparison_meaningful"]
    assert "never deployed preflop search" in result["search_coverage_caveat"]


def test_arm_cannot_silently_invoke_wrong_river_integration():
    configurations = evaluator.default_configurations()
    for arm in evaluator.ARMS:
        with pytest.raises(ValueError, match="full river-sweep integration"):
            evaluator.search_factory(arm, None, None, dict(configurations[arm], batch_size=1), 1)
    with pytest.raises(ValueError, match="Unknown search arm"):
        evaluator.search_factory("parallel", None, None, configurations["balanced_flop"], 1)


def test_design_records_identical_admission_and_the_shared_solver(tmp_path):
    clock = Clock()
    evaluator.evaluate_with_runner(Runner(clock), tmp_path, identity={},
        configurations=evaluator.default_configurations(), qualification={}, clock=clock)
    design = json.loads((tmp_path / "design.json").read_text())
    assert design["experiment"] == "hunl_p368_preflop_search_timed_12h_v1"
    assert design["shared_turn_admission_rounds"] == 64
    assert design["budget"]["candidate_turn_minimum_rounds"] == design["budget"]["control_turn_minimum_rounds"] == 64
    assert "same throughput-optimised compiled solver" in design["control"]
    assert "never card-evaluation count" in design["shared_turn_mixture_rule"]
    assert design["plan"]["all_hands_main"] and design["plan"]["pilot_groups"] == 0
    assert design["budget"]["candidate_public_rivers_per_turn_round"] == design["budget"]["control_public_rivers_per_turn_round"] == 48
    assert design["workers"] == 2 and design["native_threads_per_worker"] == 12
    assert design["rollout_workers_per_match"] == 10
    assert "not nested combined search" in design["continuation_model"]
    assert design["isolated_change"] == "preflop search; identical balanced flop and combined turn/river search"


def test_play_start_callback_follows_readiness_and_precedes_first_pair(tmp_path):
    clock, starts = Clock(), []
    def on_play_start(timing):
        assert clock() == 37
        assert timing["play_seconds"] == 43200
        from datetime import datetime
        assert (datetime.fromisoformat(timing["play_deadline_utc"]) -
                datetime.fromisoformat(timing["play_started_utc"])).total_seconds() == 43200
        starts.append(timing)
    class ObservedRunner(Runner):
        def collect_until(self, deadline, *, started):
            assert len(starts) == 1
            return super().collect_until(deadline, started=started)
    report = evaluator.evaluate_with_runner(ObservedRunner(clock), tmp_path,
        identity={}, configurations={}, qualification={}, clock=clock,
        on_play_start=on_play_start)
    assert report["status"] == "COMPLETE_TIME_BUDGET"
    assert report["play_started_utc"] == starts[0]["play_started_utc"]
    assert report["play_deadline_utc"] == starts[0]["play_deadline_utc"]


def test_initialization_failure_never_announces_play_started(tmp_path):
    clock = Clock()
    class Failed(Runner):
        def wait_ready(self, timeout): raise RuntimeError("checkpoint corrupt")
    report = evaluator.evaluate_with_runner(Failed(clock), tmp_path,
        identity={}, configurations={}, qualification={}, clock=clock,
        on_play_start=lambda timing: pytest.fail("No play before worker readiness"))
    assert report["status"] == "EVALUATION_ERROR" and report["workers_stopped"]


def test_both_native_kernels_and_rollout_pool_warm_before_worker_ready(monkeypatch):
    import torch
    from hunl_escher import checkpointing, game, combined_range_search, flop_solver, balanced_flop_rollouts, preflop_rollouts
    events = []
    monkeypatch.setattr(torch, "set_num_threads", lambda value: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda value: None)
    monkeypatch.setattr(checkpointing, "load_checkpoint_payload", lambda _: {"game": {"action_menu": "fixed"}})
    fake_game = SimpleNamespace(action_menu="fixed")
    blueprint = SimpleNamespace(feature_encoder=SimpleNamespace(metadata=lambda: {"version": 3}))
    monkeypatch.setattr(game, "load_hunl_game", lambda menu: fake_game)
    monkeypatch.setattr(checkpointing, "LoadedHUNLPolicy", lambda *args: blueprint)
    monkeypatch.setattr(combined_range_search, "warmup_compiled", lambda: events.append("balanced_flop"))
    monkeypatch.setattr(flop_solver, "warmup_compiled", lambda: events.append("flop"))
    def pool(workers, **kwargs):
        assert workers == 10 and kwargs["action_menu"] == "fixed"
        assert kwargs["feature_encoder_metadata"] == {"version": 3}
        events.append("pool")
    monkeypatch.setattr(balanced_flop_rollouts, "get_worker_pool", pool)
    monkeypatch.setattr(preflop_rollouts, "get_worker_pool", pool)
    monkeypatch.setattr(preflop_rollouts, "shutdown_worker_pools", lambda: events.append("preflop_shutdown"))
    monkeypatch.setattr(balanced_flop_rollouts, "shutdown_worker_pools", lambda: events.append("shutdown"))
    monkeypatch.setattr(evaluator.os, "setsid", lambda: events.append("new_group"))
    monkeypatch.setattr(evaluator, "apply_cpu_set", lambda cpus: tuple(cpus))
    messages = SimpleNamespace(put=lambda message: events.append(message[1]))
    tasks = SimpleNamespace(get=lambda: None)
    evaluator._worker_loop(0, tasks, messages, "checkpoint", {arm: {"parallel_rollout_workers": 10} for arm in evaluator.ARMS},
        cpu_sets=[list(range(12))])
    assert events == ["new_group", "balanced_flop", "flop", "pool", "pool", "ready", "shutdown", "preflop_shutdown"]


def test_initialization_failure_still_closes_rollout_children(monkeypatch):
    from hunl_escher import balanced_flop_rollouts
    events = []
    monkeypatch.setattr(evaluator.os, "setsid", lambda: None)
    monkeypatch.setattr(evaluator, "apply_cpu_set", lambda cpus: cpus)
    def fail(*args): raise RuntimeError("rollout pool startup failed")
    monkeypatch.setattr(evaluator, "_initialize", fail)
    monkeypatch.setattr(balanced_flop_rollouts, "shutdown_worker_pools", lambda: events.append("shutdown"))
    messages = Queue()
    evaluator._worker_loop(0, None, messages, "checkpoint", {}, cpu_sets=[list(range(12))])
    assert messages.get_nowait() == (0, "error", "RuntimeError: rollout pool startup failed")
    assert messages.empty() and events == ["shutdown"]


def test_cancellation_checks_descendants_after_stopping_match_parents(monkeypatch):
    from hunl_escher import balanced_flop_evaluate
    live_groups = {123, 456}
    calls = []
    class Process:
        def __init__(self, pid): self.pid, self.alive, self.exitcode = pid, True, None
        def is_alive(self): return self.alive
        def terminate(self): self.alive, self.exitcode = False, -15
        def kill(self): self.alive, self.exitcode = False, -9
        def join(self, timeout): pass
    runner = object.__new__(evaluator.HeadToHeadRunner)
    runner.closed, runner._rollout_groups_stopped = False, False
    runner.processes = {0: Process(123), 1: Process(456)}
    queue = SimpleNamespace(close=lambda: None, cancel_join_thread=lambda: None)
    runner.queues, runner.progress = {0: queue, 1: queue}, queue
    def killpg(pid, signal):
        assert not any(process.is_alive() for process in runner.processes.values())
        calls.append(pid)
        live_groups.remove(pid)
    monkeypatch.setattr(balanced_flop_evaluate.os, "killpg", killpg)
    monkeypatch.setattr(balanced_flop_evaluate, "_live_group_members", lambda groups: sorted(groups & live_groups))
    runner.close()
    assert runner.workers_stopped and runner._rollout_groups_stopped
    assert calls == [123, 456] and not live_groups
    runner.close()
    assert calls == [123, 456]


def test_balanced_flop_quality_includes_child_cpu_and_keeps_control_name():
    value = row(0)
    value["diagnostics"]["preflop"]["flop_rollout_worker_cpu_seconds"] = 8.
    result = evaluator.summarize([value])
    assert set(result["search_diagnostics"]) == {"preflop", "balanced_flop"}
    assert result["balanced_flop_quality"]["preflop"]["accepted_flop_decisions"] == 1
    usage = result["balanced_flop_resource_usage"]["preflop"]
    assert usage["parent_cpu_seconds"] == 40.
    assert usage["rollout_worker_cpu_seconds"] == 8.
    assert usage["measured_total_cpu_seconds"] == 48.
    assert usage["mean_effective_cores_cpu_over_wall"] == 12.
    assert "separately" in result["cpu_measurement_scope"]
