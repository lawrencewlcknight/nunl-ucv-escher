"""Fixed pilot exclusion, private views, exact actions and process watchdogs."""
from contextlib import nullcontext
from copy import deepcopy
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.parallel_search_evaluate import (
    ARMS, DecisionHardLimit, HeadToHeadRunner, decision_guard, duplicate_group,
    evaluate_with_runner, summarize, timing)


def test_real_worker_loads_frozen_policy_plays_pairs_and_writes_final_reports(tmp_path):
    import pickle
    import torch
    from hunl_escher.checkpointing import CHECKPOINT_TYPE, CHECKPOINT_VERSION, sha256_file
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    from hunl_escher.game import load_hunl_game
    from hunl_escher.parallel_search_evaluate import default_configurations, run_evaluation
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
    configurations['parallel']['solver_threads'] = 1
    output = tmp_path / 'results'
    result = run_evaluation(checkpoint, output, configurations=configurations,
        workers=1, threads=1, pilot_groups=1, main_groups=2, max_seconds=30)
    assert result['status'] == 'COMPLETE', result
    assert result['completed_groups'] == 2 and result['completed_hands'] == 4
    assert result['workers_stopped'] and not result['comparison_meaningful']
    assert result['result']['confirmatory'] is False
    assert sha256_file(checkpoint) == original
    assert json.loads((output / 'report.json').read_text()) == result
    assert len((output / 'pilot.jsonl').read_text().splitlines()) == 1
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
        return {int(self.arm == "parallel"): 1.}


def row(index, mean, phase="main", searched=2):
    return dict(group_id=index, phase=phase, complete=True, legs_bb=[mean - 1, mean + 1],
        mean_bb=mean, diagnostics={arm: {"searched_decisions": searched} for arm in ARMS},
        decision_seconds={"parallel": [1., 3.], "advanced": [2., 4.]},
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
    assert result["parallel_seats"] == [0, 1]
    assert game.states[0].cards == game.states[1].cards
    assert game.states[0].actions == [175, 1] and game.states[1].actions == [1, 175]
    assert len(created) == 4 and len({id(p) for p in created}) == 4
    assert result["diagnostics"] == {arm: {"searched_decisions": 2} for arm in ARMS}


def test_independent_deck_and_action_streams_and_alternating_execution_order():
    outputs = []
    for draws in (0, 10000):
        game = ToyGame()
        value = duplicate_group(game, None, {arm: {} for arm in ARMS}, seed=7,
            phase="pilot", group_id=1, factory=lambda arm, *args: Policy(arm, [], draws),
            guard=lambda _: nullcontext())
        assert value["execution_order"] == [1, 0]
        outputs.append((game.states[0].cards, value["mean_bb"]))
    assert outputs[0] == outputs[1]


def test_measured_guard_rejects_action_even_when_native_call_delays_signal():
    clock = Clock()
    class Slow(Policy):
        def action_probabilities_from_view(self, *args, **kwargs):
            result = super().action_probabilities_from_view(*args, **kwargs)
            clock.value += 75
            return result
    game = ToyGame()
    result = duplicate_group(game, None, {arm: {} for arm in ARMS}, seed=1, phase="pilot",
        group_id=0, factory=lambda arm, *args: Slow(arm, []), clock=clock,
        guard=lambda _: nullcontext())
    assert not result["complete"] and "DecisionHardLimit" in result["error"]
    assert game.states[0].actions == []
    assert result["decision_seconds"]["parallel"] == [75]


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
    assert result["diagnostics"]["advanced"]["searched_decisions"] == 2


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
        value["diagnostics"]["parallel"]["parallel_backend_peak_bytes"] = 100 + index
        value["diagnostics"]["parallel"]["parallel_backend_allocated_bytes"] = 50 + index
        value["diagnostics"]["parallel"]["parallel_backend_updates"] = 3
        value["decision_cpu_seconds"] = {arm: [2., 3.] for arm in ARMS}
        value["worker_peak_rss_bytes"] = 1000 + index
    result = summarize(rows, complete=True)
    stats = result["search_diagnostics"]["parallel"]
    assert stats["parallel_backend_peak_bytes"] == 101
    assert stats["parallel_backend_allocated_bytes"] == 51
    assert stats["parallel_backend_updates"] == 6
    assert result["decision_cpu_seconds"]["parallel"] == 10
    assert result["peak_worker_rss_bytes"] == 1001


def test_default_configurations_match_lightweight_cloud_launch_contract():
    from hunl_escher.parallel_search_evaluate import default_configurations
    from hunl_escher.parallel_search_cloud import policy_configurations
    assert default_configurations() == policy_configurations()


class Clock:
    def __init__(self): self.value = 0.
    def __call__(self): return self.value


class Runner:
    def __init__(self, clock, *, partial=False, searched=2, error=None, pilot_mean=100):
        self.clock, self.partial, self.searched, self.error = clock, partial, searched, error
        self.calls, self.closed, self.pilot_mean = [], False, pilot_mean
    def collect(self, phase, count, deadline):
        self.calls.append((phase, count))
        self.clock.value += 2
        count -= int(self.partial and phase == "main")
        rows = [row(i, self.pilot_mean if phase == "pilot" else (-1) ** i, phase, self.searched)
                for i in range(count)]
        partial = []
        if self.partial and phase == "main":
            missing = row(count, 9999, phase)
            missing.update(complete=False, legs_bb=[9999])
            partial.append(missing)
        return dict(rows=rows, partial=partial, seconds=2, error=self.error)
    def close(self): self.closed = True


def test_fixed_main_never_adapts_to_pilot_score_variance_or_no_search(tmp_path):
    for name, pilot_mean, searched in (("high", 100000, 2), ("low", -100000, 2), ("no_search", 0, 0)):
        clock = Clock()
        runner = Runner(clock, pilot_mean=pilot_mean, searched=searched)
        result = evaluate_with_runner(runner, tmp_path / name, identity={}, configurations={},
            pilot_groups=2, main_groups=4, max_seconds=100, clock=clock)
        assert runner.closed and result["status"] == "COMPLETE"
        assert runner.calls == [("pilot", 2), ("main", 4)]
        assert result["result"]["bb_per_100"] == 0
        assert result["plan"]["pilot_excluded"] and not result["plan"]["sample_adaptation"]
        assert result["completed_hands"] == 8 and not result["main"]["result"]["confirmatory"]
        if not searched:
            assert result["pilot_no_search_observed"] and not result["comparison_meaningful"]
            assert result["result"]["conclusion"] == "search_comparison_not_demonstrated"
        design = json.loads((tmp_path / name / "design.json").read_text())
        assert design["decision_limit_seconds"] == 60 and design["hard_guard_seconds"] == 75


def test_partial_pair_excluded_from_score_but_retained_in_attempt_metrics(tmp_path):
    clock = Clock()
    runner = Runner(clock, partial=True)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        pilot_groups=2, main_groups=4, max_seconds=100, clock=clock)
    assert runner.closed and result["status"] == "INCOMPLETE_TIME_LIMIT"
    assert result["missing_groups"] == 1 and result["completed_hands"] == 6
    assert result["result"]["bb_per_100"] == pytest.approx(100 / 3)
    assert result["search_diagnostics"]["parallel"]["searched_decisions"] == 6
    assert result["attempt_diagnostics"]["search_diagnostics"]["parallel"]["searched_decisions"] == 8
    assert result["inference_label"] == "DESCRIPTIVE_INCOMPLETE"
    assert result["result"]["conclusion"] == "incomplete_or_degenerate"


def test_worker_error_stops_without_starting_main_and_report_is_written(tmp_path):
    clock = Clock()
    runner = Runner(clock, error="DecisionHardLimit: native call stuck")
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        pilot_groups=2, main_groups=4, max_seconds=100, clock=clock)
    assert runner.closed and result["status"] == "EVALUATION_ERROR"
    assert runner.calls == [("pilot", 2)]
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
                complete=False, legs_bb=[], active_decision=dict(arm="parallel",
                    started_monotonic=time.monotonic() - 76,
                    hard_deadline_monotonic=time.monotonic() - 1))))
            time.sleep(30)
        elif checkpoint == "overall":
            time.sleep(30)
        elif checkpoint == "crash":
            os._exit(3)
        else:
            messages.put((worker_id, "result", row(group_id, group_id, phase)))


def test_spawn_workers_reused_between_pilot_and_main_then_stopped():
    runner = HeadToHeadRunner("toy", {}, 2, 7, worker_target=spawn_toy_worker)
    try:
        pilot = runner.collect("pilot", 2, time.monotonic() + 15)
        main = runner.collect("main", 4, time.monotonic() + 15)
        assert len(pilot["rows"]) == 2 and len(main["rows"]) == 4
        assert not pilot["error"] and not main["error"]
    finally:
        runner.close()
    assert all(not process.is_alive() for process in runner.processes.values())


@pytest.mark.parametrize("checkpoint,error", [("stuck", "DecisionHardLimit"), ("crash", "exited unexpectedly")])
def test_parent_watchdog_or_dead_process_terminates_without_retry(checkpoint, error):
    runner = HeadToHeadRunner(checkpoint, {}, 1, 7, worker_target=spawn_toy_worker)
    result = runner.collect("pilot", 2, time.monotonic() + 15)
    assert runner.closed and error in result["error"]
    assert not result["rows"] and len(result["partial"]) == 1
    assert all(not process.is_alive() for process in runner.processes.values())


def test_overall_deadline_terminates_unresponsive_spawn_worker():
    runner = HeadToHeadRunner("overall", {}, 1, 7, worker_target=spawn_toy_worker)
    result = runner.collect("pilot", 2, time.monotonic() + .1)
    assert runner.closed and not result["rows"]
    assert all(not process.is_alive() for process in runner.processes.values())
