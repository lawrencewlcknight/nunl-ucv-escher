"""Fresh candidate identity, paired inference and complete attempt accounting."""
from contextlib import nullcontext
from copy import deepcopy
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from hunl_escher import balanced_flop_evaluate as evaluation


class ToyState:
    def __init__(self):
        self.cards, self.actions = [], []
    def is_terminal(self): return len(self.actions) == 2
    def is_chance_node(self): return len(self.cards) < 9
    def current_player(self): return len(self.actions)
    def decision_view(self):
        return SimpleNamespace(player=self.current_player(), street=1, native_actions=(1, 175))
    def apply_action(self, action): self.cards.append(action)
    def apply_native_action(self, action):
        assert action in (1, 175)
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


def row(index, mean=1.):
    return dict(group_id=index, phase="main", complete=True, legs_bb=[mean - 1, mean + 1],
        diagnostics={"balanced_flop": {"flop_searched_decisions": 1, "flop_rollout_worker_cpu_seconds": 6.},
                     "parallel": {"searched_decisions": 1}},
        decision_seconds={"balanced_flop": [2.], "parallel": [1.]},
        decision_cpu_seconds={"balanced_flop": [.5], "parallel": [.8]},
        decision_streets={"balanced_flop": [1], "parallel": [3]})


def test_candidate_private_views_duplicate_deals_and_policy_lifecycle():
    game, seen, closed = ToyGame(), [], []
    class Policy:
        def __init__(self, arm): self.arm = arm
        def reset_hand(self): pass
        def diagnostics(self): return {}
        def close(self): closed.append(self.arm)
        def action_probabilities_from_view(self, view, *, decision_deadline):
            assert not hasattr(view, "cards")
            seen.append((self.arm, view.player))
            return {int(self.arm == "balanced_flop"): 1.}
    result = evaluation.duplicate_group(game, None, {arm: {} for arm in evaluation.ARMS},
        seed=20261220, phase="main", group_id=0,
        factory=lambda arm, *args: Policy(arm), guard=lambda _: nullcontext())
    assert result["complete"] and result["mean_bb"] == pytest.approx(1.74)
    assert game.states[0].cards == game.states[1].cards
    assert game.states[0].actions == [175, 1] and game.states[1].actions == [1, 175]
    assert len(closed) == 4
    assert set(result["diagnostics"]) == set(evaluation.ARMS)


def test_summary_keeps_arm_identity_and_adds_child_cpu_once():
    result = evaluation.summarize([row(0), row(1, 2.)], complete=True)
    assert result["comparison_meaningful"] and result["completed_hands"] == 4
    assert set(result["search_diagnostics"]) == {"balanced_flop", "parallel"}
    assert result["balanced_flop_quality"]["accepted_flop_decisions"] == 2
    usage = result["balanced_flop_resource_usage"]
    assert usage["parent_cpu_seconds"] == 1.
    assert usage["rollout_worker_cpu_seconds"] == 12.
    assert usage["mean_effective_cores_cpu_over_wall"] == 3.25
    assert result["result"]["confirmatory"] is False


class Runner:
    def __init__(self, *, partial=False, stopped=True):
        self.partial, self.stopped, self.closed = partial, stopped, False
    @property
    def workers_stopped(self): return self.closed and self.stopped
    def close(self): self.closed = True
    def collect(self, phase, count, deadline):
        assert phase == "main" and count == 2
        if self.partial:
            incomplete = row(1)
            incomplete.update(complete=False, legs_bb=[3.])
            return dict(rows=[row(0)], partial=[incomplete], seconds=1.)
        return dict(rows=[row(0), row(1)], partial=[], seconds=1.)


def test_partial_pairs_remain_visible_without_entering_inference(tmp_path):
    result = evaluation.evaluate_with_runner(Runner(partial=True), tmp_path,
        identity={}, configurations={}, main_groups=2, max_seconds=30.)
    assert result["status"] == "INCOMPLETE_TIME_LIMIT"
    assert result["completed_groups"] == 1 and result["result"] is None
    assert result["missing_groups"] == 1 and len(result["partial_groups"]) == 1
    assert result["attempt_diagnostics"]["balanced_flop_quality"]["accepted_flop_decisions"] == 2
    assert len((tmp_path / "main.jsonl").read_text().splitlines()) == 2
    design = json.loads((tmp_path / "design.json").read_text())
    assert design["candidate"] == "balanced_bilateral_flop_rollout_search"
    assert design["seed"] == 20261220 and design["plan"]["all_hands_main"]


def test_unverified_worker_shutdown_cannot_report_complete(tmp_path):
    result = evaluation.evaluate_with_runner(Runner(stopped=False), tmp_path,
        identity={}, configurations={}, main_groups=2, max_seconds=30.)
    assert result["status"] == "EVALUATION_ERROR" and not result["workers_stopped"]


def test_runtime_configs_match_stdlib_cloud_contract():
    from hunl_escher.balanced_flop_cloud import policy_configurations
    assert evaluation.default_configurations() == policy_configurations()
    assert evaluation.validate_configurations(policy_configurations()) == policy_configurations()
    changed = policy_configurations()
    changed["balanced_flop"]["turn_min_iterations"] += 1
    with pytest.raises(ValueError, match="identical shared"):
        evaluation.validate_configurations(changed)


def _match_with_descendant(worker_id, tasks, messages, checkpoint, configurations):
    os.setsid()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    messages.put((worker_id, "ready", child.pid))
    while True:
        time.sleep(1)


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                   reason="Production shutdown verification uses Linux /proc; macOS sandbox denies orphan-group probes")
def test_match_cancellation_stops_rollout_descendants_after_parent_is_killed():
    runner = evaluation.HeadToHeadRunner("unused", {"parallel": {"solver_threads": 1}},
        workers=1, seed=3, threads=1, worker_target=_match_with_descendant)
    try:
        worker, event, child_pid = runner.progress.get(timeout=10)
        assert (worker, event) == (0, "ready") and child_pid > 0
        parent = runner.processes[0]
        parent.kill()
        parent.join(timeout=2)
        runner.close()
        assert runner.workers_stopped
        assert not evaluation._live_group_members({parent.pid})
    finally:
        runner.close()
