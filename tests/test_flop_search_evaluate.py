"""Main-only fixed sample, private views, exact actions and process watchdogs."""
from contextlib import nullcontext
from copy import deepcopy
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.flop_search_evaluate import (
    ARMS, DecisionHardLimit, HeadToHeadRunner, decision_guard, duplicate_group,
    evaluate_with_runner, summarize, timing)


def test_real_worker_loads_frozen_policy_plays_pairs_and_writes_final_reports(tmp_path):
    import pickle
    import torch
    from hunl_escher.checkpointing import CHECKPOINT_TYPE, CHECKPOINT_VERSION, sha256_file
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    from hunl_escher.game import load_hunl_game
    from hunl_escher.flop_search_evaluate import default_configurations, run_evaluation
    encoder = HUNLFeatureEncoder()
    model = StructuredHUNLMLP(encoder.policy_layout, [8], 7, branch_width=4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.output.bias[0] = 1000.  # Deterministic preflop completion, no costly search.
    checkpoint = tmp_path / 'synthetic.pkl'
    checkpoint.write_bytes(pickle.dumps(dict(type=CHECKPOINT_TYPE, version=CHECKPOINT_VERSION,
        game=load_hunl_game().definition(), feature_encoder=encoder.metadata(),
        policy_model=model.checkpoint_metadata(), policy_state_dict=model.state_dict())))
    original = sha256_file(checkpoint)
    configurations = default_configurations()
    for config in configurations.values():
        config['solver_threads'] = 1
    output = tmp_path / 'results'
    result = run_evaluation(checkpoint, output, configurations=configurations,
        workers=1, threads=1, pilot_groups=0, main_groups=2, max_seconds=30)
    assert result['status'] == 'COMPLETE', result
    assert result['completed_groups'] == 2 and result['completed_hands'] == 4
    assert result['workers_stopped'] and not result['comparison_meaningful']
    assert result['result']['confirmatory'] is False
    assert sha256_file(checkpoint) == original
    assert json.loads((output / 'report.json').read_text()) == result
    assert not list(output.glob('pilot.*'))
    assert 'pilot' not in result and 'pilot_excluded' not in result
    assert len((output / 'main.jsonl').read_text().splitlines()) == 2


class ToyState:
    def __init__(self): self.cards, self.actions = [], []
    def is_terminal(self): return len(self.actions) == 2
    def is_chance_node(self): return len(self.cards) < 9
    def current_player(self): return len(self.actions)
    def decision_view(self):
        return SimpleNamespace(player=self.current_player(), street=3, native_actions=(1, 175))
    def apply_action(self, action):
        assert self.is_chance_node()
        self.cards.append(action)
    def apply_native_action(self, action):
        if action not in (1, 175): raise ValueError("Illegal native action")
        self.actions.append(action)
    def clone(self): return deepcopy(self)
    def returns(self):
        value = self.cards[0] - self.cards[1] + self.actions[0] - self.actions[1]
        return [value, -value]


class ToyGame:
    def __init__(self): self.states = []
    def max_game_length(self): return 12
    def new_initial_state(self):
        state = ToyState()
        self.states.append(state)
        return state


class Policy:
    def __init__(self, arm, seen, draws=0):
        self.arm, self.seen, self.draws, self.calls = arm, seen, draws, 0
    def reset_hand(self): self.calls = 0
    def diagnostics(self): return {"searched_decisions": self.calls}
    def action_probabilities_from_view(self, view, *, decision_deadline):
        assert not hasattr(view, "cards") and not hasattr(view, "_native")
        self.seen.append((self.arm, view.player, decision_deadline))
        self.calls += 1
        np.random.default_rng(123).random(self.draws)
        return {int(self.arm == "flop"): 1.}


def row(index, mean, phase="main", searched=2):
    return dict(group_id=index, phase=phase, complete=True, legs_bb=[mean - 1, mean + 1],
        mean_bb=mean, diagnostics={arm: {"searched_decisions": searched, **({"flop_searched_decisions": searched} if arm == "flop" else {})} for arm in ARMS},
        decision_seconds={"flop": [1., 3.], "parallel": [2., 4.]},
        decision_streets={arm: [2, 3] for arm in ARMS})


def test_private_views_fresh_agents_exact_native_actions_and_paired_deals():
    game, seen, created = ToyGame(), [], []
    def factory(arm, *args):
        policy = Policy(arm, seen)
        created.append(policy)
        return policy
    result = duplicate_group(game, None, {arm: {} for arm in ARMS}, seed=3,
        phase="main", group_id=0, factory=factory, guard=lambda _: nullcontext())
    assert result["complete"] and result["mean_bb"] == pytest.approx(1.74)
    assert result["flop_seats"] == [0, 1]
    assert game.states[0].cards == game.states[1].cards
    assert game.states[0].actions == [175, 1] and game.states[1].actions == [1, 175]
    assert len(created) == 4 and len({id(p) for p in created}) == 4
    assert result["diagnostics"] == {arm: {"searched_decisions": 2} for arm in ARMS}


def test_independent_deck_and_action_streams_and_alternating_execution_order():
    outputs = []
    for draws in (0, 10000):
        game = ToyGame()
        value = duplicate_group(game, None, {arm: {} for arm in ARMS}, seed=7,
            phase="main", group_id=1, factory=lambda arm, *args: Policy(arm, [], draws),
            guard=lambda _: nullcontext())
        assert value["execution_order"] == [1, 0]
        outputs.append((game.states[0].cards, value["mean_bb"]))
    assert outputs[0] == outputs[1]


def test_continuation_ids_preserve_original_deal_policy_and_action_streams():
    game, seeds = ToyGame(), []
    class MixedPolicy(Policy):
        def action_probabilities_from_view(self, view, *, decision_deadline):
            super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
            return {0: .5, 1: .5}
    def factory(arm, game, blueprint, config, seed):
        seeds.append((arm, seed))
        return MixedPolicy(arm, [])
    value = duplicate_group(game, None, {arm: {} for arm in ARMS}, seed=20261218,
        phase="main", group_id=864, factory=factory, guard=lambda _: nullcontext())
    assert value["complete"]
    streams = np.random.SeedSequence([20261218, 1, 864]).spawn(7)
    expected_deck = np.random.default_rng(streams[0]).permutation(52)[:9].tolist()
    expected_seeds = [(arm, int(streams[1 + 2 * index + seat].generate_state(1, dtype=np.uint64)[0]))
                      for seat in (0, 1) for index, arm in enumerate(ARMS)]
    expected_actions = [1 if np.random.default_rng(streams[5 + actor]).random() < .5 else 175
                        for actor in (0, 1)]
    assert seeds == expected_seeds
    assert all(state.cards == expected_deck and state.actions == expected_actions for state in game.states)


def test_measured_guard_rejects_action_even_when_native_call_delays_signal():
    clock = Clock()
    class Slow(Policy):
        def action_probabilities_from_view(self, *args, **kwargs):
            result = super().action_probabilities_from_view(*args, **kwargs)
            clock.value += 75
            return result
    game = ToyGame()
    result = duplicate_group(game, None, {arm: {} for arm in ARMS}, seed=1, phase="main",
        group_id=0, factory=lambda arm, *args: Slow(arm, []), clock=clock,
        guard=lambda _: nullcontext())
    assert not result["complete"] and "DecisionHardLimit" in result["error"]
    assert game.states[0].actions == []
    assert result["decision_seconds"]["flop"] == [75]


def test_signal_guard_restores_previous_handler():
    import signal
    previous = signal.getsignal(signal.SIGALRM)
    with pytest.raises(DecisionHardLimit):
        with decision_guard(.02): time.sleep(.2)
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0., 0.)


def test_error_preserves_completed_first_leg_and_attempt_diagnostics():
    class Broken(Policy):
        def action_probabilities_from_view(self, *args, **kwargs):
            self.calls += 1
            raise ValueError("bad policy")
    calls = []
    def factory(arm, *args):
        calls.append(arm)
        return Broken(arm, []) if len(calls) > 2 else Policy(arm, [])
    result = duplicate_group(ToyGame(), None, {arm: {} for arm in ARMS}, seed=1,
        phase="main", group_id=0, factory=factory, guard=lambda _: nullcontext())
    assert not result["complete"] and len(result["legs_bb"]) == 1
    assert "bad policy" in result["error"]
    assert result["diagnostics"]["parallel"]["searched_decisions"] == 2


def test_pair_means_are_observations_and_all_results_exploratory():
    result = summarize([row(0, 1), row(1, 3)], complete=True)
    assert result["result"]["bb_per_100"] == 200
    assert result["result"]["standard_error_bb100"] == 100
    assert result["result"]["observations"] == [2]
    assert result["result"]["confidence"] == .95
    assert not result["result"]["confirmatory"] and result["result"]["exploratory"]
    assert result["inference_label"] == "EXPLORATORY_FIXED_SAMPLE"
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([row(0, 1), row(0, 2)], complete=False)
    incomplete = row(0, 1)
    incomplete["complete"] = False
    with pytest.raises(ValueError, match="complete"):
        summarize([incomplete], complete=False)


def test_latency_includes_p99_and_all_guard_counters():
    result = timing([1, 2, 3, 31, 60, 61, 75])
    assert result["median_seconds"] == 31 and result["min_seconds"] == 1
    assert result["max_seconds"] == 75 and result["p99_seconds"] > result["p95_seconds"]
    assert result["over_30_seconds"] == 4 and result["over_60_seconds"] == 2
    assert result["at_or_over_75_seconds"] == 1
    assert timing([])["median_seconds"] is None
    with pytest.raises(ValueError): timing([float("nan")])


def test_memory_gauges_take_maximum_and_cpu_seconds_sum():
    rows = [row(0, 1), row(1, 2)]
    for index, value in enumerate(rows):
        value["diagnostics"]["flop"]["flop_backend_peak_bytes"] = 100 + index
        value["diagnostics"]["flop"]["flop_backend_allocated_bytes"] = 50 + index
        value["diagnostics"]["flop"]["flop_backend_updates"] = 3
        value["decision_cpu_seconds"] = {arm: [2., 3.] for arm in ARMS}
        value["worker_peak_rss_bytes"] = 1000 + index
    result = summarize(rows, complete=True)
    stats = result["search_diagnostics"]["flop"]
    assert stats["flop_backend_peak_bytes"] == 101
    assert stats["flop_backend_allocated_bytes"] == 51
    assert stats["flop_backend_updates"] == 6
    assert result["decision_cpu_seconds"]["flop"] == 10
    assert result["peak_worker_rss_bytes"] == 1001


def test_default_configurations_match_lightweight_cloud_launch_contract():
    from hunl_escher.flop_search_evaluate import default_configurations
    from hunl_escher.flop_search_cloud import policy_configurations
    assert default_configurations() == policy_configurations()


class Clock:
    def __init__(self): self.value = 0.
    def __call__(self): return self.value


class Runner:
    def __init__(self, clock, *, partial=False, searched=2, error=None):
        self.clock, self.partial, self.searched, self.error = clock, partial, searched, error
        self.calls, self.closed = [], False
    def collect(self, phase, count, deadline, *, group_start=0):
        assert phase == "main"
        self.calls.append((phase, count, group_start) if group_start else (phase, count))
        self.clock.value += 2
        count -= int(self.partial)
        rows = [row(i, (-1) ** i, phase, self.searched)
                for i in range(group_start, group_start + count)]
        partial = []
        if self.partial:
            missing = row(group_start + count, 9999, phase)
            missing.update(complete=False, legs_bb=[9999])
            partial.append(missing)
        return dict(rows=rows, partial=partial, seconds=2, error=self.error)
    def close(self): self.closed = True


def test_main_begins_immediately_and_all_completed_pairs_enter_inference(tmp_path):
    for name, searched in (("searched", 2), ("no_search", 0)):
        clock = Clock()
        runner = Runner(clock, searched=searched)
        result = evaluate_with_runner(runner, tmp_path / name, identity={}, configurations={},
            main_groups=4, max_seconds=100, clock=clock)
        assert runner.closed and result["status"] == "COMPLETE"
        assert runner.calls == [("main", 4)]
        assert result["result"]["bb_per_100"] == 0
        assert result["result"]["observations"] == [4]
        assert result["plan"]["all_hands_main"] and not result["plan"]["sample_adaptation"]
        assert result["completed_hands"] == 8 and not result["main"]["result"]["confirmatory"]
        assert not any("pilot" in key for key in result)
        assert not list((tmp_path / name).glob("pilot.*"))
        if not searched:
            assert not result["comparison_meaningful"]
            assert result["result"]["conclusion"] == "search_comparison_not_demonstrated"
        design = json.loads((tmp_path / name / "design.json").read_text())
        assert design["decision_limit_seconds"] == 60 and design["hard_guard_seconds"] == 75
        assert design["experiment"] == "hunl_p368_flop_rollout_search_fresh_1000_v1"


def test_default_main_target_is_500_duplicate_pairs_1000_hands(tmp_path):
    clock = Clock()
    runner = Runner(clock)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        max_seconds=100, clock=clock)
    assert runner.calls == [("main", 500)]
    assert result["completed_groups"] == result["plan"]["planned_groups"] == 500
    assert result["completed_hands"] == result["plan"]["planned_hands"] == 1000
    assert result["result"]["observations"] == [500]
    assert result["seed"] == 20261218
    assert not result["historical_results_pooled"]
    assert result["budget"]["common_iteration_ceiling"] == 1048576
    assert result["budget"]["historical_parallel_iteration_ceiling"] == 65536
    design = json.loads((tmp_path / "design.json").read_text())
    assert design["seed"] == 20261218 and design["budget"] == result["budget"]
    assert design["primary"] == "flop_vs_parallel_direct_bb100"


def test_continuation_plays_only_new_absolute_ids_and_reports_range(tmp_path):
    clock = Clock()
    runner = Runner(clock)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        group_start=864, main_groups=1136, max_seconds=100, clock=clock)
    assert runner.calls == [("main", 1136, 864)]
    assert result["status"] == "COMPLETE" and result["completed_hands"] == 2272
    assert result["result"]["observations"] == [1136]
    assert result["group_start"] == result["plan"]["group_start"] == 864
    assert result["group_stop_exclusive"] == result["plan"]["group_stop_exclusive"] == 2000
    assert result["missing_groups"] == 0 and result["missing_group_ids"] == []
    records = [json.loads(line) for line in (tmp_path / "main.jsonl").read_text().splitlines()]
    assert [record["group_id"] for record in records] == list(range(864, 2000))
    assert json.loads((tmp_path / "design.json").read_text())["plan"] == result["plan"]


def test_incomplete_continuation_uses_absolute_missing_and_partial_ids(tmp_path):
    clock = Clock()
    runner = Runner(clock, partial=True)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        group_start=864, main_groups=4, max_seconds=100, clock=clock)
    assert result["status"] == "INCOMPLETE_TIME_LIMIT"
    assert result["missing_groups"] == 1 and result["missing_group_ids"] == [867]
    assert result["partial_groups"][0]["group_id"] == 867
    assert result["completed_groups"] == 3 and result["result"]["observations"] == [3]
    assert result["inference_label"] == "DESCRIPTIVE_INCOMPLETE"


@pytest.mark.parametrize("group_start", [-1, True, 864.0, "864", None])
def test_invalid_continuation_offset_rejected_before_checkpoint_or_workers(tmp_path, monkeypatch, group_start):
    import hunl_escher.flop_search_evaluate as evaluation
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid continuation offset must not create worker processes")
    monkeypatch.setattr(evaluation, "HeadToHeadRunner", forbidden)
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="group_start"):
        evaluation.run_evaluation(tmp_path / "absent.pkl", output, group_start=group_start)
    assert not output.exists()


@pytest.mark.parametrize("pilot_groups", [1, 64, -1, False, 0.0])
def test_nonzero_or_invalid_pilot_configuration_fails_before_play(tmp_path, pilot_groups):
    runner = Runner(Clock())
    with pytest.raises(ValueError, match="no pilot"):
        evaluate_with_runner(runner, tmp_path, identity={}, configurations={}, pilot_groups=pilot_groups)
    assert runner.calls == [] and not list(tmp_path.iterdir())


def test_public_entrypoint_rejects_pilot_before_loading_checkpoint_or_spawning(tmp_path, monkeypatch):
    import hunl_escher.flop_search_evaluate as evaluation
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid pilot configuration must not create worker processes")
    monkeypatch.setattr(evaluation, "HeadToHeadRunner", forbidden)
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="no pilot"):
        evaluation.run_evaluation(tmp_path / "absent.pkl", output, pilot_groups=64)
    assert not output.exists()


def test_partial_pair_excluded_from_score_but_retained_in_attempt_metrics(tmp_path):
    clock = Clock()
    runner = Runner(clock, partial=True)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        main_groups=4, max_seconds=100, clock=clock)
    assert runner.closed and result["status"] == "INCOMPLETE_TIME_LIMIT"
    assert result["missing_groups"] == 1 and result["completed_hands"] == 6
    assert result["result"]["bb_per_100"] == pytest.approx(100 / 3)
    assert result["search_diagnostics"]["flop"]["searched_decisions"] == 6
    assert result["attempt_diagnostics"]["search_diagnostics"]["flop"]["searched_decisions"] == 8
    assert result["inference_label"] == "DESCRIPTIVE_INCOMPLETE"
    assert result["result"]["conclusion"] == "incomplete_or_degenerate"


def test_worker_error_preserves_main_results_and_report_is_written(tmp_path):
    clock = Clock()
    runner = Runner(clock, error="DecisionHardLimit: native call stuck")
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        main_groups=4, max_seconds=100, clock=clock)
    assert runner.closed and result["status"] == "EVALUATION_ERROR"
    assert runner.calls == [("main", 4)]
    assert result["completed_groups"] == 4 and result["inference_label"] == "DESCRIPTIVE_INCOMPLETE"
    assert "DecisionHardLimit" in result["error"]
    assert (tmp_path / "report.json").exists()


def spawn_toy_worker(worker_id, tasks, messages, checkpoint, configurations):
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    messages.put((worker_id, "ready", None))
    while True:
        task = tasks.get()
        seed, phase, group_id, deadline = task
        if checkpoint == "stuck":
            messages.put((worker_id, "progress", dict(group_id=group_id, phase=phase,
                complete=False, legs_bb=[], active_decision=dict(arm="flop",
                    started_monotonic=time.monotonic() - 76,
                    hard_deadline_monotonic=time.monotonic() - 1))))
            time.sleep(30)
        elif checkpoint == "overall":
            time.sleep(30)
        elif checkpoint == "crash":
            os._exit(3)
        else:
            messages.put((worker_id, "result", row(group_id, group_id, phase)))


def test_spawn_workers_play_main_pairs_then_stopped():
    runner = HeadToHeadRunner("toy", {}, 2, 7, worker_target=spawn_toy_worker)
    try:
        main = runner.collect("main", 4, time.monotonic() + 15)
        assert len(main["rows"]) == 4
        assert not main["error"]
    finally:
        runner.close()
    assert all(not process.is_alive() for process in runner.processes.values())


def test_spawn_workers_schedule_only_absolute_continuation_ids():
    runner = HeadToHeadRunner("toy", {}, 2, 20261218, worker_target=spawn_toy_worker)
    try:
        main = runner.collect("main", 4, time.monotonic() + 15, group_start=864)
        assert [result["group_id"] for result in main["rows"]] == [864, 865, 866, 867]
        assert not main["error"] and not main["partial"]
    finally:
        runner.close()
    assert all(not process.is_alive() for process in runner.processes.values())


def test_watchdog_preserves_absolute_id_of_interrupted_continuation_pair():
    runner = HeadToHeadRunner("stuck", {}, 1, 20261218, worker_target=spawn_toy_worker)
    main = runner.collect("main", 4, time.monotonic() + 15, group_start=864)
    assert runner.closed and "DecisionHardLimit" in main["error"]
    assert not main["rows"] and main["partial"][0]["group_id"] == 864
    assert all(not process.is_alive() for process in runner.processes.values())


@pytest.mark.parametrize("checkpoint,error", [("stuck", "DecisionHardLimit"), ("crash", "exited unexpectedly")])
def test_parent_watchdog_or_dead_process_terminates_without_retry(checkpoint, error):
    runner = HeadToHeadRunner(checkpoint, {}, 1, 7, worker_target=spawn_toy_worker)
    result = runner.collect("main", 2, time.monotonic() + 15)
    assert runner.closed and error in result["error"]
    assert not result["rows"] and len(result["partial"]) == 1
    assert all(not process.is_alive() for process in runner.processes.values())


def test_overall_deadline_terminates_unresponsive_spawn_worker():
    runner = HeadToHeadRunner("overall", {}, 1, 7, worker_target=spawn_toy_worker)
    result = runner.collect("main", 2, time.monotonic() + .1)
    assert runner.closed and not result["rows"]
    assert all(not process.is_alive() for process in runner.processes.values())


def test_per_street_cpu_and_solver_rates_use_aligned_decision_measurements():
    value = row(0, 1)
    value["decision_cpu_seconds"] = {"flop": [8., 30.], "parallel": [4., 12.]}
    value["decision_solver_diagnostics"] = {}
    for arm in ARMS:
        values = [dict(late_completed_iterations=100, **{"parallel_solve_seconds": 1.,
                  "parallel_public_card_evaluations": 10}),
                  dict(late_completed_iterations=400, **{"parallel_solve_seconds": 2.,
                  "parallel_public_card_evaluations": 40})]
        value["decision_solver_diagnostics"][arm] = values
        value["diagnostics"][arm].update(late_completed_iterations=500,
            **{"parallel_solve_seconds": 3., "parallel_public_card_evaluations": 50})
    result = summarize([value], complete=False)
    usage = result["decision_resource_usage_by_street"]["flop"]
    assert usage["2"] == dict(decisions=1, wall_seconds=1., cpu_seconds=8.,
                              mean_effective_cores_cpu_over_wall=8.)
    assert usage["3"]["mean_effective_cores_cpu_over_wall"] == 10.
    assert result["decision_resource_usage"]["flop"]["mean_effective_cores_cpu_over_wall"] == 9.5
    rates = result["solver_throughput_by_street"]["flop"]
    assert rates["2"]["iterations_per_solver_second"] == 100
    assert rates["3"]["iterations_per_solver_second"] == 200
    assert result["solver_throughput"]["flop"]["iterations_per_solver_second"] == pytest.approx(500 / 3)
    assert not any("peak" in key for key in usage["2"])


@pytest.mark.parametrize("field", ["decision_seconds", "decision_cpu_seconds", "decision_solver_diagnostics"])
def test_misaligned_timings_fail_instead_of_silently_truncating(field):
    value = row(0, 1)
    value["decision_cpu_seconds"] = {arm: [1., 2.] for arm in ARMS}
    value["decision_solver_diagnostics"] = {arm: [{}, {}] for arm in ARMS}
    value[field]["flop"].pop()
    with pytest.raises(ValueError, match="aligned"):
        summarize([value], complete=False)


def test_duplicate_group_journals_exactly_aligned_resources_and_diagnostic_deltas():
    result = duplicate_group(ToyGame(), None, {arm: {} for arm in ARMS}, seed=20261218,
        phase="main", group_id=1, factory=lambda arm, *args: Policy(arm, []),
        guard=lambda _: nullcontext())
    for arm in ARMS:
        assert len(result["decision_seconds"][arm]) == len(result["decision_cpu_seconds"][arm]) == 2
        assert result["decision_streets"][arm] == [3, 3]
        assert result["decision_solver_diagnostics"][arm] == [{"searched_decisions": 1}] * 2
    assert result["flop_seats"] == [1, 0]
    assert "parallel_seats" not in result


def test_flop_work_coverage_uncertainty_and_fallback_report_distinct_from_late_rates():
    value = row(0, 1)
    value["decision_streets"]["flop"] = [1, 1]
    first = dict(flop_searched_decisions=1, flop_actual_bucket_updates=30,
        flop_root_coverage_sum=.7, flop_opponent_response_coverage_sum=.6,
        flop_continuation_0_coverage_sum=.8, flop_continuation_1_coverage_sum=.9,
        flop_compute_seconds=10., flop_completed_batches=20, flop_sampled_private_deals=480,
        flop_rollouts=2000, flop_payoff_mcse_sum=6., flop_payoff_mcse_squared_sum=20.,
        flop_payoff_mcse_count=2)
    second = dict(flop_fallback_decisions=1, flop_actual_bucket_updates=10,
        flop_root_coverage_sum=.3, flop_opponent_response_coverage_sum=.1,
        flop_continuation_0_coverage_sum=.2, flop_continuation_1_coverage_sum=.4,
        flop_compute_seconds=10., flop_completed_batches=10, flop_sampled_private_deals=240,
        flop_rollouts=1000, flop_payoff_mcse_sum=2., flop_payoff_mcse_squared_sum=4.,
        flop_payoff_mcse_count=1)
    value["decision_solver_diagnostics"] = {"flop": [first, second], "parallel": [{}, {}]}
    value["diagnostics"]["flop"] = {}
    for record in (first, second):
        for key, number in record.items():
            value["diagnostics"]["flop"][key] = value["diagnostics"]["flop"].get(key, 0) + number
    result = summarize([value], complete=False)
    quality = result["flop_search_quality"]
    assert quality["acceptance_fraction"] == .5
    assert quality["work_rates"]["completed_batches_per_second"] == 1.5
    assert quality["rollout_trajectories"] == 3000
    assert quality["actual_bucket_updates"]["mean"] == 20
    assert quality["reach_mass_coverage"]["root"]["min"] == .3
    assert quality["payoff_mcse_bb"]["mean"] == pytest.approx(8 / 3)
    assert quality["payoff_mcse_bb"]["rms"] == pytest.approx(8**.5)
    # Flop rollouts are not mislabelled as completed late solver iterations.
    assert result["solver_throughput_by_street"]["flop"]["1"]["completed_iterations"] == 0


@pytest.mark.parametrize("probabilities", [{True: 1.}, {1.5: 1.}, {3: 1.},
    {0: float("nan")}, {0: -1.}, {2: 1.}])
def test_invalid_menu_probabilities_fail_before_native_action(probabilities):
    from hunl_escher.flop_search_evaluate import _native_policy
    class Invalid:
        def action_probabilities_from_view(self, *args, **kwargs):
            return probabilities
    view = SimpleNamespace(native_actions=(1, 175, None))
    with pytest.raises(ValueError):
        _native_policy(Invalid(), view, 60.)


def test_duplicate_menu_entries_merge_exact_native_chips_without_rounding():
    from hunl_escher.flop_search_evaluate import _native_policy
    class DuplicateMenu:
        def action_probabilities_from_view(self, *args, **kwargs):
            return {0: .1, 1: .2, 2: .7}
    assert _native_policy(DuplicateMenu(), SimpleNamespace(native_actions=(1, 175, 175)), 60.) == {
        1: .1, 175: pytest.approx(.9)}


def test_incomplete_leg_records_candidate_seat():
    class Broken(Policy):
        def action_probabilities_from_view(self, *args, **kwargs):
            raise RuntimeError("injected")
    result = duplicate_group(ToyGame(), None, {arm: {} for arm in ARMS}, seed=20261218,
        phase="main", group_id=1, factory=lambda arm, *args: Broken(arm, []),
        guard=lambda _: nullcontext())
    assert result["partial_leg"]["candidate_seat"] == 1
    assert "parallel_seat" not in result["partial_leg"]


def test_shutdown_failure_preserves_pairs_and_marks_reports_incomplete(tmp_path):
    class UnstoppedRunner(Runner):
        workers_stopped = False
        def close(self):
            self.closed = True
            raise RuntimeError("injected native worker survived")
    clock = Clock()
    result = evaluate_with_runner(UnstoppedRunner(clock), tmp_path, identity={}, configurations={},
        main_groups=2, max_seconds=100, clock=clock)
    assert result["status"] == "EVALUATION_ERROR" and not result["workers_stopped"]
    assert result["completed_groups"] == 2 and result["result"]["observations"] == [2]
    assert result["inference_label"] == result["main"]["inference_label"] == "DESCRIPTIVE_INCOMPLETE"
    assert "survived" in result["error"]
    assert json.loads((tmp_path / "report.json").read_text()) == result
    assert len((tmp_path / "main.jsonl").read_text().splitlines()) == 2


def test_linux_worker_affinity_is_disjoint_and_verified(monkeypatch):
    from hunl_escher.flop_search_evaluate import _configure_worker_affinity
    current = set(range(48))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: current, raising=False)
    def apply(pid, selected):
        nonlocal current
        current = set(selected)
    monkeypatch.setattr(os, "sched_setaffinity", apply, raising=False)
    configurations = {"parallel": {"solver_threads": 16}}
    allocations = []
    for worker_id in range(3):
        current = set(range(48))
        allocations.append(_configure_worker_affinity(worker_id, configurations))
    assert allocations == [list(range(0, 16)), list(range(16, 32)), list(range(32, 48))]
    current = set(range(32))
    with pytest.raises(RuntimeError, match="Insufficient"):
        _configure_worker_affinity(2, configurations)


@pytest.mark.parametrize("field,value", [("late_iterations", 65536), ("solver_threads", 8),
    ("late_prior_iterations", 32), ("max_decision_seconds", 59)])
def test_unequal_arm_configurations_fail_before_checkpoint_or_workers(tmp_path, monkeypatch, field, value):
    import hunl_escher.flop_search_evaluate as evaluation
    configurations = evaluation.default_configurations()
    configurations["flop"][field] = value
    def forbidden(*args, **kwargs):
        pytest.fail("Mismatched comparison budgets must not spawn workers")
    monkeypatch.setattr(evaluation, "HeadToHeadRunner", forbidden)
    with pytest.raises(ValueError, match="identical shared"):
        evaluation.run_evaluation(tmp_path / "absent.pkl", tmp_path / "results", configurations=configurations)


@pytest.mark.parametrize("setup_seconds", [7., 12.])
def test_checkpoint_hash_and_worker_startup_consume_original_wall_budget(tmp_path, monkeypatch, setup_seconds):
    import hunl_escher.checkpointing as checkpointing
    import hunl_escher.flop_search_evaluate as evaluation
    clock = Clock()
    deadlines = []
    class DeadlineRunner(Runner):
        def collect(self, phase, count, deadline, *, group_start=0):
            deadlines.append(deadline)
            if clock() >= deadline:
                return dict(rows=[], partial=[], seconds=0., error=None)
            return super().collect(phase, count, deadline, group_start=group_start)
    runner = DeadlineRunner(clock)
    def hash_checkpoint(path):
        clock.value += 2.
        return "frozen-checkpoint-sha256"
    def start_workers(*args, **kwargs):
        clock.value += setup_seconds - 2.
        return runner
    monkeypatch.setattr(checkpointing, "sha256_file", hash_checkpoint)
    monkeypatch.setattr(evaluation, "HeadToHeadRunner", start_workers)
    result = evaluation.run_evaluation(tmp_path / "synthetic.pkl", tmp_path,
        main_groups=2, max_seconds=10., clock=clock)
    assert deadlines == [10.]
    assert result["max_seconds"] == 10. and result["workers_stopped"]
    assert json.loads((tmp_path / "design.json").read_text())["max_seconds"] == 10.
    if setup_seconds < 10.:
        assert result["status"] == "COMPLETE" and result["completed_hands"] == 4
        assert result["elapsed_seconds"] == setup_seconds + 2.
    else:
        assert result["status"] == "INCOMPLETE_TIME_LIMIT" and result["completed_hands"] == 0
        assert runner.calls == [] and result["missing_groups"] == 2
        assert result["elapsed_seconds"] == setup_seconds
