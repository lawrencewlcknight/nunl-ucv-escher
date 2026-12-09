"""Direct native-bet play, information boundary, clustered inference and guards."""
from contextlib import nullcontext
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.portfolio_search_evaluate import (DecisionHardLimit, duplicate_group,
    evaluate_with_runner, summarize, timing)
from hunl_escher.search_evaluate import freeze_plan


class ToyState:
    def __init__(self):
        self.cards, self.actions = [], []
    def is_terminal(self): return len(self.actions) == 2
    def is_chance_node(self): return len(self.cards) < 9
    def current_player(self): return len(self.actions)
    def decision_view(self):
        return SimpleNamespace(actor=self.current_player(), player=self.current_player(),
                               street=3, native_actions=(1, 100))
    def apply_action(self, action):
        assert self.is_chance_node()
        self.cards.append(action)
    def apply_native_action(self, action):
        if action not in (1, 100, 175):
            raise ValueError("Illegal native action")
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
    def __init__(self, arm, seen, *, draws=0):
        self.arm, self.seen, self.calls, self.draws = arm, seen, 0, draws
    def reset_hand(self): self.calls = 0
    def diagnostics(self): return {"early_searched_decisions" if self.arm == "portfolio" else "searched_decisions": self.calls}
    def native_action_probabilities_from_view(self, view, *, decision_deadline):
        assert not hasattr(view, "cards") and not hasattr(view, "_native")
        self.seen.append((self.arm, view.player, decision_deadline))
        self.calls += 1
        np.random.default_rng(123).random(self.draws)
        return {175 if self.arm == "portfolio" else 100: 1.}
    def action_probabilities_from_view(self, view, *, decision_deadline):
        self.seen.append((self.arm, view.player, decision_deadline))
        self.calls += 1
        return {1: 1.}


def row(index, mean, phase="confirmatory", searched=2):
    return dict(group_id=index, phase=phase, complete=True, legs_bb=[mean - 1, mean + 1],
        mean_bb=mean, diagnostics={"portfolio": {"early_searched_decisions": searched}, "persistent": {"searched_decisions": 2}},
        decision_seconds={"portfolio": [1., 3.], "persistent": [2., 4.]},
        decision_streets={"portfolio": [2, 3], "persistent": [2, 3]})


def test_direct_duplicate_native_actions_and_views_only():
    game, seen = ToyGame(), []
    result = duplicate_group(game, object(), {"portfolio": {}, "persistent": {}},
        seed=3, phase="confirmatory", group_id=0,
        factory=lambda arm, *args, **kwargs: Policy(arm, seen), guard=lambda _: nullcontext())
    assert result["complete"] and result["mean_bb"] == pytest.approx(.75)
    assert result["portfolio_seats"] == [0, 1]
    assert game.states[0].cards == game.states[1].cards
    assert game.states[0].actions == [175, 100]
    assert game.states[1].actions == [100, 175]
    assert len(seen) == 4 and {x[0] for x in seen} == {"portfolio", "persistent"}


def test_execution_order_balances_and_rng_consumption_cannot_change_deals():
    outputs = []
    for draws in (0, 10000):
        game = ToyGame()
        value = duplicate_group(game, None, {a: {} for a in ("portfolio", "persistent")},
            seed=7, phase="pilot", group_id=1,
            factory=lambda arm, *args, **kwargs: Policy(arm, [], draws=draws), guard=lambda _: nullcontext())
        assert value["execution_order"] == [1, 0]
        outputs.append((game.states[0].cards, value["mean_bb"]))
    assert outputs[0] == outputs[1]


def test_hard_guard_preserves_partial_sample_and_stops_hand():
    class Slow(Policy):
        def native_action_probabilities_from_view(self, *args, **kwargs):
            raise DecisionHardLimit("native call stuck")
    game, seen = ToyGame(), []
    result = duplicate_group(game, None, {a: {} for a in ("portfolio", "persistent")},
        seed=1, phase="pilot", group_id=0,
        factory=lambda arm, *args, **kwargs: Slow(arm, seen) if arm == "portfolio" else Policy(arm, seen),
        guard=lambda _: nullcontext())
    assert not result["complete"] and "DecisionHardLimit" in result["error"]
    assert len(game.states) == 1 and game.states[0].actions == []
    assert len(result["decision_seconds"]["portfolio"]) == 1


def test_summary_clusters_duplicate_and_excludes_incomplete_groups():
    result = summarize([row(0, 1), row(1, 3)], complete=True)
    assert result["completed_hands"] == 4
    assert result["result"]["bb_per_100"] == 200
    assert result["result"]["standard_error_bb100"] == 100
    assert result["result"]["confidence"] == .95
    assert result["decision_timing"]["portfolio"]["median_seconds"] == 2
    assert result["decision_timing_by_street"]["portfolio"]["3"]["count"] == 2
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([row(0, 1), row(0, 2)], complete=False)
    partial = row(0, 1)
    partial["complete"] = False
    with pytest.raises(ValueError, match="complete"):
        summarize([partial], complete=False)


def test_latency_metrics_and_invalid_data():
    result = timing([1, 2, 3, 31, 45])
    assert result["median_seconds"] == 3 and result["mean_seconds"] == pytest.approx(16.4)
    assert result["min_seconds"] == 1 and result["max_seconds"] == 45
    assert result["over_30_seconds"] == 2 and result["over_45_seconds"] == 1
    assert timing([])["median_seconds"] is None
    with pytest.raises(ValueError): timing([float("nan")])


class Clock:
    def __init__(self): self.value = 0.
    def __call__(self): return self.value


class Runner:
    def __init__(self, clock, *, partial=False, searched=2, error=None):
        self.clock, self.partial, self.searched, self.error = clock, partial, searched, error
        self.calls, self.closed = [], False
    def collect(self, phase, count, deadline):
        self.calls.append((phase, count))
        self.clock.value += 2
        count -= int(self.partial and phase == "confirmatory")
        return dict(rows=[row(i, 100 if phase == "pilot" else (-1) ** i, phase, self.searched)
                          for i in range(count)], partial=[], seconds=2, error=self.error)
    def close(self): self.closed = True


def test_pilot_excluded_confirmation_frozen_and_nested_status_consistent(tmp_path):
    clock = Clock()
    runner = Runner(clock)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        pilot_groups=2, minimum=4, maximum=4, max_seconds=100, clock=clock)
    assert runner.closed and result["status"] == "COMPLETE"
    assert runner.calls == [("pilot", 2), ("confirmatory", 4)]
    assert result["result"]["bb_per_100"] == 0
    assert result["confirmation"]["result"]["confirmatory"]
    assert result["plan"]["pilot_excluded"] and result["completed_hands"] == 8
    assert json.loads((tmp_path / "design.json").read_text())["control"] == "same_persistent_late_street_solver"


def test_incomplete_and_search_never_applied_not_confirmatory(tmp_path):
    for name, partial, searched, expected in (("partial", True, 2, "INCOMPLETE_TIME_LIMIT"),
                                            ("unchanged", False, 0, "SEARCH_NEVER_APPLIED")):
        clock = Clock()
        runner = Runner(clock, partial=partial, searched=searched)
        result = evaluate_with_runner(runner, tmp_path / name, identity={}, configurations={},
            pilot_groups=2, minimum=4, maximum=4, max_seconds=100, clock=clock)
        assert runner.closed and result["status"] == expected
        assert not result["result"]["confirmatory"]
        assert not result["confirmation"]["result"]["confirmatory"]


def test_worker_failure_is_reported_and_cleanup_runs(tmp_path):
    clock = Clock()
    runner = Runner(clock, error="DecisionHardLimit: worker group 0 exceeded 45 seconds")
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        pilot_groups=2, minimum=2, maximum=2, max_seconds=100, clock=clock)
    assert runner.closed and result["status"] == "EVALUATION_ERROR"
    assert "DecisionHardLimit" in result["error"]


@pytest.mark.parametrize("phase", ["pilot", "confirmatory"])
@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_interruption_persists_completed_groups_and_excludes_pilot_and_partial(tmp_path, phase, failure):
    clock = Clock()
    class InterruptedRunner(Runner):
        def collect(self, current_phase, count, deadline):
            if current_phase != phase:
                return super().collect(current_phase, count, deadline)
            clock.value += 2
            for index in range(2):
                self.callback("group_complete", row(index, 1 + index, current_phase))
            partial = dict(row(2, 1000, current_phase), complete=False, legs_bb=[1000])
            self.callback("leg_progress", partial)
            # Data is already in the allowlisted phase file before collect returns.
            written = [json.loads(line) for line in (tmp_path / f"{current_phase}.jsonl").read_text().splitlines()]
            assert len(written) == 2 and all(item["complete"] for item in written)
            raise failure("interrupted collection")
    runner = InterruptedRunner(clock)
    arguments = dict(identity={}, configurations={}, pilot_groups=4,
                     minimum=4, maximum=4, max_seconds=100, clock=clock)
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            evaluate_with_runner(runner, tmp_path, **arguments)
    else:
        evaluate_with_runner(runner, tmp_path, **arguments)
    report = json.loads((tmp_path / "report.json").read_text())
    retained = [json.loads(line) for line in (tmp_path / f"{phase}.jsonl").read_text().splitlines()]
    assert runner.closed and report["workers_stopped"]
    assert report["status"] == ("INTERRUPTED" if failure is KeyboardInterrupt else "EVALUATION_ERROR")
    assert len(retained) == 3 and sum(item["complete"] for item in retained) == 2
    if phase == "pilot":
        assert report["completed_groups"] == 0 and report["result"] is None
        assert report["pilot"]["completed_groups"] == 2
    else:
        assert report["completed_groups"] == 2 and report["completed_hands"] == 4
        assert report["result"]["bb_per_100"] == 150
        assert report["result"]["confirmatory"] is False
        assert report["missing_groups"] == 2


def test_parent_watchdog_detects_native_call_that_cannot_handle_alarm(monkeypatch):
    from queue import Empty
    from hunl_escher import portfolio_search_evaluate as module
    runner = object.__new__(module.HeadToHeadRunner)
    runner.workers, runner.seed, runner.callback = 1, 7, None
    stuck = SimpleNamespace(ready=lambda: False)
    runner.pool = SimpleNamespace(apply_async=lambda *args: stuck)
    partial = dict(group_id=0, phase="pilot", complete=False, legs_bb=[],
                   active_decision=dict(arm="portfolio", started_monotonic=0., hard_deadline_monotonic=45.))
    class Queue:
        def __init__(self): self.done = False
        def get_nowait(self):
            if self.done: raise Empty()
            self.done = True
            return partial
    runner.progress = Queue()
    monkeypatch.setattr(module.time, "monotonic", lambda: 46.)
    result = runner.collect("pilot", 1, deadline=100.)
    assert "DecisionHardLimit" in result["error"]
    assert result["rows"] == [] and result["partial"][0]["error"] == result["error"]


def test_late_solver_mismatch_is_rejected_before_loading_artifacts(tmp_path):
    from hunl_escher import portfolio_search_evaluate as module
    configurations = module.default_configurations()
    configurations["portfolio"]["warm_start_seconds"] += .5
    with pytest.raises(ValueError, match="identical persistent late-street"):
        module.run_evaluation(tmp_path / "missing.pkl", tmp_path / "artifacts",
                              tmp_path / "output", configurations=configurations)


def test_failed_validation_cannot_spawn_game_workers(tmp_path, monkeypatch):
    from hunl_escher import portfolio_search_evaluate as module, checkpointing, game, portfolio_training
    monkeypatch.setattr(checkpointing, "load_checkpoint_payload", lambda _: {"game": {"action_menu": "fixture"}})
    monkeypatch.setattr(game, "load_hunl_game", lambda _: "game")
    monkeypatch.setattr(checkpointing, "LoadedHUNLPolicy", lambda *a: "blueprint")
    def fail(*args):
        raise ValueError("Quality gate rejected")
    monkeypatch.setattr(portfolio_training, "load_validated_artifacts", fail)
    monkeypatch.setattr(module, "HeadToHeadRunner", lambda *a, **k: pytest.fail("Invalid artifacts cannot spawn"))
    with pytest.raises(ValueError, match="Quality gate rejected"):
        module.run_evaluation(tmp_path / "missing.pkl", tmp_path / "artifacts", tmp_path / "output")
