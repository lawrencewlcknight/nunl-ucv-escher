"""Fixed study design and shared gameplay retain honest complete/partial analysis."""
from contextlib import nullcontext
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher import river_sweep_evaluate as evaluator


class ToyState:
    def __init__(self): self.cards, self.actions = [], []
    def is_terminal(self): return len(self.actions) == 2
    def is_chance_node(self): return len(self.cards) < 9
    def current_player(self): return len(self.actions)
    def decision_view(self):
        return SimpleNamespace(player=self.current_player(), street=2, native_actions=(1, 175))
    def apply_action(self, card): self.cards.append(card)
    def apply_native_action(self, action): self.actions.append(action)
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
    def __init__(self, arm): self.arm, self.calls = arm, 0
    def reset_hand(self): self.calls = 0
    def diagnostics(self):
        return dict(searched_decisions=self.calls, river_sweep_turn_searched_decisions=self.calls)
    def action_probabilities_from_view(self, view, *, decision_deadline):
        assert not hasattr(view, "cards")
        self.calls += 1
        return {int(self.arm == "river_sweep"): 1.}


def row(index, mean=1., complete=True):
    diagnostics = {arm: dict(searched_decisions=2, river_sweep_turn_searched_decisions=2,
        parallel_solve_seconds=4., late_completed_iterations=64,
        parallel_public_samples=48, parallel_public_card_evaluations=3072,
        parallel_backend_completed_full_sweeps=64,
        parallel_backend_completed_card_evaluations=3072,
        parallel_backend_completed_seat_evaluations=6144,
        river_sweep_turn_mixture_sum=1., river_sweep_turn_deployed_mixture_sum=1.)
        for arm in evaluator.ARMS}
    return dict(group_id=index, phase="main", complete=complete,
        legs_bb=[mean - 1, mean + 1] if complete else [1000.], diagnostics=diagnostics,
        decision_seconds={arm: [2., 2.] for arm in evaluator.ARMS},
        decision_streets={arm: [2, 2] for arm in evaluator.ARMS},
        decision_cpu_seconds={arm: [20., 20.] for arm in evaluator.ARMS},
        decision_solver_diagnostics={arm: [{}, {}] for arm in evaluator.ARMS})


def test_defaults_fix_fresh_seed_main_count_and_matched_resources():
    configs = evaluator.default_configurations()
    assert evaluator.DEFAULT_MAIN_GROUPS == 500 and evaluator.DEFAULT_PILOT_GROUPS == 0
    assert evaluator.validate_configurations(configs) == configs
    for arm, config in configs.items():
        assert config["seed"] == 20261219
        assert config["max_decision_seconds"] == 60.
        assert config["solver_threads"] == 12
        assert config["late_iterations"] == 1048576
        assert config["late_prior_iterations"] == 64 and config["late_average_delay"] == 16
        assert config["max_memory_bytes"] == 16 * 1024**3
    assert configs["river_sweep"]["batch_size"] == 48
    assert configs["river_sweep"]["turn_min_iterations"] == 64
    assert configs["parallel"]["batch_size"] == 1
    assert configs["parallel"]["turn_min_iterations"] == 512


@pytest.mark.parametrize("arm,key,value", [
    ("parallel", "turn_min_iterations", 64), ("parallel", "batch_size", 48),
    ("river_sweep", "turn_min_iterations", 512), ("river_sweep", "late_prior_iterations", 1),
    ("parallel", "max_decision_seconds", 30.), ("parallel", "late_iterations", 65536),
])
def test_invalid_fixed_configs_rejected(arm, key, value):
    configs = evaluator.default_configurations()
    configs[arm][key] = value
    with pytest.raises(ValueError): evaluator.validate_configurations(configs)


def test_shared_duplicate_engine_uses_candidate_names_private_views_and_fresh_paired_deck():
    game, seeds = ToyGame(), []
    def factory(arm, game, blueprint, config, seed):
        seeds.append((arm, seed))
        return Policy(arm)
    value = evaluator.duplicate_group(game, None, {arm: {} for arm in evaluator.ARMS},
        seed=20261219, phase="main", group_id=0, factory=factory, guard=lambda _: nullcontext())
    assert value["complete"] and value["mean_bb"] == pytest.approx(1.74)
    assert value["river_sweep_seats"] == [0, 1] and "throughput_seats" not in value
    assert game.states[0].cards == game.states[1].cards
    expected = np.random.SeedSequence([20261219, 1, 0]).spawn(7)
    assert game.states[0].cards == np.random.default_rng(expected[0]).permutation(52)[:9].tolist()
    assert [arm for arm, seed in seeds] == list(evaluator.ARMS) * 2


def test_cpu_rounds_and_card_work_are_separate_and_turn_search_is_required():
    value = evaluator.summarize([row(0), row(1)], complete=True)
    assert value["comparison_meaningful"]
    assert value["solver_throughput"]["river_sweep"]["completed_iterations"] == 128
    assert value["solver_throughput"]["river_sweep"]["public_card_evaluations"] == 6144
    assert value["solver_throughput"]["river_sweep"]["solver_wall_seconds"] == 8.
    assert value["decision_resource_usage"]["river_sweep"]["mean_effective_cores_cpu_over_wall"] == 10.
    assert value["river_sweep_quality"]["mean_deployed_learned_policy_weight"] == .5
    rows = [row(0), row(1)]
    for item in rows: item["diagnostics"]["river_sweep"]["river_sweep_turn_searched_decisions"] = 0
    assert not evaluator.summarize(rows, complete=True)["comparison_meaningful"]


class Runner:
    def __init__(self, rows, partial=()): self.rows, self.partial, self.closed = rows, list(partial), False
    def collect(self, phase, count, deadline):
        assert phase == "main"
        return dict(rows=self.rows, partial=self.partial, seconds=1., error=None)
    def close(self): self.closed = True


def test_partial_pair_and_fallbacks_remain_in_attempts_but_not_inference(tmp_path):
    partial = row(2, complete=False)
    partial["diagnostics"]["river_sweep"]["river_sweep_turn_fallback_decisions"] = 3
    runner = Runner([row(0, 1), row(1, 3)], [partial])
    result = evaluator.evaluate_with_runner(runner, tmp_path, identity={}, configurations={}, main_groups=3)
    assert result["status"] == "INCOMPLETE_TIME_LIMIT" and result["completed_hands"] == 4
    assert result["partial_groups"] == [partial]
    assert result["attempt_diagnostics"]["river_sweep_quality"]["fallback_turn_decisions"] == 3
    assert result["river_sweep_quality"]["fallback_turn_decisions"] == 0
    assert len((tmp_path / "main.jsonl").read_text().splitlines()) == 3
    assert json.loads((tmp_path / "report.json").read_text()) == result
    assert not list(tmp_path.glob("pilot*"))


def test_analysis_failure_still_publishes_report_and_raw_rows(tmp_path):
    malformed = row(0)
    malformed["decision_streets"]["river_sweep"] = []
    result = evaluator.evaluate_with_runner(Runner([malformed]), tmp_path,
        identity={}, configurations={}, main_groups=2)
    assert result["status"] == "EVALUATION_ERROR"
    assert result["workers_stopped"] and result["completed_hands"] == 2
    assert "aligned" in result["analysis_error"]
    assert (tmp_path / "report.json").exists() and (tmp_path / "main.jsonl").exists()


@pytest.mark.parametrize("kwargs", [dict(pilot_groups=1), dict(group_start=1), dict(max_seconds=43201)])
def test_no_pilot_continuation_or_cap_extension(tmp_path, kwargs):
    with pytest.raises(ValueError):
        evaluator.evaluate_with_runner(Runner([]), tmp_path, identity={}, configurations={}, **kwargs)


@pytest.mark.parametrize("kwargs", [dict(workers=1), dict(threads=16), dict(seed=20261218), dict(main_groups=1000)])
def test_production_run_rejects_changed_design_before_loading_checkpoint(tmp_path, kwargs):
    with pytest.raises(ValueError, match="production study"):
        evaluator.run_evaluation(tmp_path / "missing.pkl", tmp_path, **kwargs)
