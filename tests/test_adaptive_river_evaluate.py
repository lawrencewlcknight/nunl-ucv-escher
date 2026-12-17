"""Fixed study design and shared gameplay retain honest complete/partial analysis."""
from contextlib import nullcontext
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher import adaptive_river_evaluate as evaluator


class ToyState:
    def __init__(self): self.cards, self.actions = [], []
    def is_terminal(self): return len(self.actions) == 2
    def is_chance_node(self): return len(self.cards) < 9
    def current_player(self): return len(self.actions)
    def decision_view(self):
        return SimpleNamespace(player=self.current_player(), street=3, native_actions=(1, 175))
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
        return dict(searched_decisions=self.calls, adaptive_early_stop_deployed=self.calls)
    def action_probabilities_from_view(self, view, *, decision_deadline):
        assert not hasattr(view, "cards")
        self.calls += 1
        return {int(self.arm == "adaptive_river"): 1.}


def row(index, mean=1., complete=True):
    diagnostics = {arm: dict(searched_decisions=2, adaptive_early_stop_deployed=2 if arm == "adaptive_river" else 0,
        parallel_solve_seconds=4., late_completed_iterations=4096,
        parallel_public_samples=0, parallel_public_card_evaluations=0,
        river_certificate_count=2, river_search_nash_conv_bb_sum=.002,
        adaptive_checkpoint_seconds=.1 if arm == "adaptive_river" else 0.,
        adaptive_checkpoints={"2048": {"checks": 2, "certificates": 2, "comparisons": 2,
            "deployed_nash_conv_bb_sum": .002, "max_root_tv_sum": .02, "seconds": .1}},
        turn_progress={"20": {"count": 2, "comparisons": 2, "max_root_tv_sum": .01,
            "iterations_sum": 2048, "elapsed_seconds_sum": 40.}})
        for arm in evaluator.ARMS}
    return dict(group_id=index, phase="main", complete=complete,
        legs_bb=[mean - 1, mean + 1] if complete else [1000.], diagnostics=diagnostics,
        decision_seconds={arm: [2., 2.] for arm in evaluator.ARMS},
        decision_streets={arm: [3, 3] for arm in evaluator.ARMS},
        decision_cpu_seconds={arm: [20., 20.] for arm in evaluator.ARMS},
        decision_solver_diagnostics={arm: [dict(street_3_searched=1), dict(street_3_searched=1)] for arm in evaluator.ARMS})


def test_defaults_fix_fresh_seed_main_count_and_matched_resources():
    configs = evaluator.default_configurations()
    assert evaluator.DEFAULT_MAIN_GROUPS == 500 and evaluator.DEFAULT_PILOT_GROUPS == 0
    assert evaluator.validate_configurations(configs) == configs
    for arm, config in configs.items():
        assert config["seed"] == 20261221
        assert config["max_decision_seconds"] == 60.
        assert config["solver_threads"] == 12
        assert config["late_iterations"] == 1048576
        assert config["late_prior_iterations"] == 64 and config["late_average_delay"] == 16
        assert config["max_memory_bytes"] == 16 * 1024**3
    assert configs["adaptive_river"]["adaptive_enabled"] is True
    assert configs["parallel"]["adaptive_enabled"] is False
    assert configs["adaptive_river"]["batch_size"] == 1
    assert configs["adaptive_river"]["turn_min_iterations"] == 512
    assert configs["parallel"]["batch_size"] == 1
    assert configs["parallel"]["turn_min_iterations"] == 512


@pytest.mark.parametrize("arm,key,value", [
    ("parallel", "turn_min_iterations", 64), ("parallel", "batch_size", 48),
    ("adaptive_river", "river_max_nash_conv_bb", .1), ("adaptive_river", "late_prior_iterations", 1),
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
        seed=20261221, phase="main", group_id=0, factory=factory, guard=lambda _: nullcontext())
    assert value["complete"] and value["mean_bb"] == pytest.approx(1.74)
    assert value["adaptive_river_seats"] == [0, 1] and "throughput_seats" not in value
    assert game.states[0].cards == game.states[1].cards
    expected = np.random.SeedSequence([20261221, 1, 0]).spawn(7)
    assert game.states[0].cards == np.random.default_rng(expected[0]).permutation(52)[:9].tolist()
    assert [arm for arm, seed in seeds] == list(evaluator.ARMS) * 2


def test_cpu_learning_counts_checks_and_stability_remain_separate():
    value = evaluator.summarize([row(0), row(1)], complete=True)
    assert value["comparison_meaningful"]
    assert value["solver_throughput"]["adaptive_river"]["completed_iterations"] == 8192
    assert value["solver_throughput"]["adaptive_river"]["solver_wall_seconds"] == 8.
    assert value["decision_resource_usage"]["adaptive_river"]["mean_effective_cores_cpu_over_wall"] == 10.
    quality = value["adaptive_river_quality"]["adaptive_river"]
    assert quality["early_stop_fraction"] == 1.
    assert quality["raw_mean_nash_conv_bb"] == .001
    assert quality["adaptive_check_seconds"] == .2
    assert quality["adaptive_checkpoints"]["2048"]["checks"] == 4
    assert quality["turn_progress"]["20"]["count"] == 4
    assert quality["checkpoint_summary"]["2048"]["mean_deployed_nash_conv_bb"] == .001
    assert quality["checkpoint_summary"]["2048"]["mean_maximum_root_tv"] == .01
    assert quality["turn_progress_summary"]["20"]["mean_completed_iterations"] == 1024
    assert quality["turn_progress_summary"]["20"]["mean_elapsed_seconds"] == 20.
    assert value["candidate_over_control_mean_resource_by_street"]["3"]["cpu_seconds"] == 1.
    rows = [row(0), row(1)]
    for item in rows:
        item["decision_streets"]["adaptive_river"] = [2, 2]
    assert not evaluator.summarize(rows, complete=True)["comparison_meaningful"]


class Runner:
    def __init__(self, rows, partial=()): self.rows, self.partial, self.closed = rows, list(partial), False
    def collect(self, phase, count, deadline):
        assert phase == "main"
        return dict(rows=self.rows, partial=self.partial, seconds=1., error=None)
    def close(self): self.closed = True


def test_partial_pair_and_fallbacks_remain_in_attempts_but_not_inference(tmp_path):
    partial = row(2, complete=False)
    partial["diagnostics"]["adaptive_river"]["adaptive_early_stop_deployed"] = 3
    runner = Runner([row(0, 1), row(1, 3)], [partial])
    result = evaluator.evaluate_with_runner(runner, tmp_path, identity={}, configurations={}, main_groups=3)
    assert result["status"] == "INCOMPLETE_TIME_LIMIT" and result["completed_hands"] == 4
    assert result["partial_groups"] == [partial]
    assert result["attempt_diagnostics"]["adaptive_river_quality"]["adaptive_river"]["early_stopped_river_decisions"] == 7
    assert result["adaptive_river_quality"]["adaptive_river"]["early_stopped_river_decisions"] == 4
    assert len((tmp_path / "main.jsonl").read_text().splitlines()) == 3
    assert json.loads((tmp_path / "report.json").read_text()) == result
    assert not list(tmp_path.glob("pilot*"))


def test_analysis_failure_still_publishes_report_and_raw_rows(tmp_path):
    malformed = row(0)
    malformed["decision_streets"]["adaptive_river"] = []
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
