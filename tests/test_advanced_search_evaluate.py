"""Matched four-hand inference, pilot exclusion and bounded worker behavior."""
import json
from pathlib import Path

import numpy as np
import pytest

from hunl_escher.advanced_search_evaluate import (evaluate_with_runner, paired_group,
                                                 plan_from_pilot, summarize)
from test_search_evaluate import Blueprint, FakeClock, Search, ToyGame, row


def pair(index, advanced, bilateral, phase="confirmatory", searched=2):
    return dict(group_id=index, phase=phase, complete=True,
        arms=dict(advanced=row(index, advanced, phase, searched=searched),
                  bilateral=row(index, bilateral, phase, searched=searched)),
        advanced_bb=advanced, bilateral_bb=bilateral,
        improvement_bb=advanced - bilateral)


def test_same_cards_and_action_streams_for_both_search_arms():
    game, created, snapshots = ToyGame(), [], []
    def factory(arm, game, blueprint, config, seed):
        created.append((arm, seed))
        # Arbitrary extra private search RNG consumption cannot change deals or
        # the evaluator's action uniform coupling.
        return Search(seed, {0: .5, 1: .5}, random_draws=100 if arm == "advanced" else 1)
    value = paired_group(game, Blueprint(), {"advanced": {}, "bilateral": {}},
        seed=17, phase="confirmatory", group_id=0, factory=factory, progress=snapshots.append)
    assert value["complete"] and len(game.states) == 4
    assert all(state.cards == game.states[0].cards for state in game.states)
    assert game.states[0].actions == game.states[2].actions
    assert game.states[1].actions == game.states[3].actions
    assert created[0][1] == created[2][1] and created[1][1] == created[3][1]
    assert value["improvement_bb"] == 0
    assert list(snapshots[0]["arms"]) == ["advanced"]
    assert len(snapshots[0]["arms"]["advanced"]["legs_bb"]) == 1


def test_arm_order_alternates_without_changing_rng_identity():
    orders = []
    for i in range(2):
        value = paired_group(ToyGame(), Blueprint(), {"advanced": {}, "bilateral": {}},
            seed=17, phase="pilot", group_id=i,
            factory=lambda arm, g, b, c, s: Search(s))
        orders.append(value["execution_order"])
    assert orders == [["advanced", "bilateral"], ["bilateral", "advanced"]]


def test_paired_contrast_uses_between_group_differences_not_independent_arm_variances():
    rows = [pair(0, 101, 100), pair(1, -97, -100)]
    summary = summarize(rows, complete=True)
    contrast = summary["advanced_minus_bilateral"]
    assert contrast["bb_per_100"] == 200
    assert contrast["standard_error_bb100"] == 100
    assert contrast["observations"] == [2]
    assert contrast["confidence"] == .975
    assert summary["arms"]["advanced"]["result"]["confidence"] == .975
    assert summary["completed_hands"] == 8
    assert summary["family_alpha"] == .05


def test_partial_pair_and_duplicate_ids_never_enter_estimate():
    value = pair(0, 1, 0)
    value["arms"]["bilateral"]["complete"] = False
    with pytest.raises(ValueError, match="fully paired"):
        summarize([value], complete=False)
    with pytest.raises(ValueError, match="Duplicate paired"):
        summarize([pair(0, 1, 0), pair(0, 2, 0)], complete=True)


def test_plan_uses_both_variances_but_neither_pilot_mean():
    original = [pair(i, (-1) ** i, 100 * (-1) ** i, "pilot") for i in range(16)]
    shifted = [pair(i, p["advanced_bb"] + 1000, p["bilateral_bb"] - 1000, "pilot")
               for i, p in enumerate(original)]
    args = dict(seconds=16, remaining=100000, minimum=1000, maximum=10000)
    left = plan_from_pilot(original, **args)
    assert left == plan_from_pilot(shifted, **args)
    assert left["planned_groups"] == max(p["selected"] for p in left["endpoints"].values())
    assert left["planned_hands"] == 4 * left["planned_groups"]
    assert left["endpoints"]["advanced_minus_bilateral"]["pilot_variance_bb2"] > 1000
    assert left["pilot_excluded"] and left["frozen_before_confirmation"]


def test_each_endpoint_power_uses_the_final_common_sample_size():
    from scipy.stats import norm
    rows = [pair(i, (-1) ** i, 100 * (-1) ** i, "pilot") for i in range(16)]
    plan = plan_from_pilot(rows, seconds=16, remaining=100000,
                          minimum=2, maximum=10000, effect_bb100=20.)
    selected = plan["planned_groups"]
    advanced = plan["endpoints"]["advanced_vs_blueprint"]
    assert advanced["pilot_based_selected"] < selected
    assert all(p["selected"] == selected for p in plan["endpoints"].values())
    factor = norm.ppf(1 - .025 / 2) + norm.ppf(.8)
    assert advanced["estimated_detectable_effect_bb100"] == pytest.approx(
        100 * factor * np.sqrt(advanced["pilot_variance_bb2"] / selected))
    noncentrality = .2 * np.sqrt(selected / advanced["pilot_variance_bb2"])
    expected_power = norm.sf(norm.ppf(1 - .025 / 2) - noncentrality) + norm.cdf(
        -norm.ppf(1 - .025 / 2) - noncentrality)
    assert advanced["estimated_power_at_target"] == pytest.approx(expected_power)


class FakeRunner:
    def __init__(self, output, clock, partial=False, searched=2, confirmation_searched=2):
        self.output, self.clock = Path(output), clock
        self.partial, self.searched = partial, searched
        self.confirmation_searched = confirmation_searched
        self.closed, self.calls = False, []

    def collect(self, phase, count, deadline):
        self.calls.append((phase, count))
        self.clock.time += 1
        if phase == "pilot":
            return dict(rows=[pair(i, 1000 + i, -1000 + 2 * i, phase, self.searched)
                              for i in range(count)], partial=[], seconds=1)
        plan = json.loads((self.output / "plan.json").read_text())
        assert plan["frozen_before_confirmation"] and plan["planned_groups"] == count
        return dict(rows=[pair(i, 1 + 2 * i, -2 * i, phase, self.confirmation_searched)
                          for i in range(count - self.partial)],
                    partial=[dict(group_id=count-1, phase=phase, complete=False, arms={})]
                        if self.partial else [], seconds=1)

    def close(self):
        self.closed = True


def test_pilot_is_excluded_and_plan_written_before_confirmation(tmp_path):
    clock = FakeClock()
    runner = FakeRunner(tmp_path, clock)
    result = evaluate_with_runner(runner, tmp_path, identity={"sha256": "fixture"},
        configurations={"advanced": {}, "bilateral": {}}, pilot_groups=2,
        minimum=2, maximum=2, max_seconds=100, clock=clock)
    assert result["status"] == "COMPLETE" and runner.closed
    assert result["pilot"]["arms"]["advanced"]["result"]["bb_per_100"] == 100050
    assert result["arms"]["advanced"]["result"]["bb_per_100"] == 200
    assert result["advanced_minus_bilateral"]["bb_per_100"] == 300
    assert result["completed_hands"] == 8 and result["missing_groups"] == 0
    assert result["workers_stopped"] and result["pilot_excluded"]
    saved = json.loads((tmp_path / "design.json").read_text())
    assert saved["arm_descriptions"]["advanced"] == (
        "Frozen P368 on preflop/flop; full-range terminal search on turn/river")
    assert saved["arm_descriptions"]["bilateral"] == "Original bilateral ModicumPolicy search on all streets"


def test_incomplete_paired_samples_are_explicitly_descriptive(tmp_path):
    clock, runner = FakeClock(), None
    runner = FakeRunner(tmp_path, clock, partial=True)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        pilot_groups=2, minimum=3, maximum=3, max_seconds=100, clock=clock)
    assert runner.closed and result["status"] == "INCOMPLETE_TIME_LIMIT"
    assert result["completed_groups"] == 2 and result["missing_groups"] == 1
    assert result["inference_label"] == "DESCRIPTIVE_INCOMPLETE"
    assert not result["arms"]["advanced"]["result"]["confirmatory"]
    assert not result["advanced_minus_bilateral"]["confirmatory"]


def test_zero_advanced_search_pilot_runs_fixed_minimum_without_power_claim(tmp_path):
    clock = FakeClock()
    runner = FakeRunner(tmp_path, clock, searched=0)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        pilot_groups=2, minimum=2, maximum=8, max_seconds=100, clock=clock)
    assert result["status"] == "COMPLETE"
    assert runner.calls == [("pilot", 2), ("confirmatory", 2)] and runner.closed
    assert result["plan"]["planned_hands"] == 8
    assert result["plan"]["pilot_no_search_observed"]
    assert result["plan"]["power_estimates_unreliable"] and result["plan"]["power_limited"]
    assert all(p["estimated_power_at_target"] is None and p["estimated_detectable_effect_bb100"] is None
               for p in result["plan"]["endpoints"].values())
    assert result["arms"]["advanced"]["result"]["confirmatory"]


def test_no_actual_search_in_completed_confirmation_cannot_claim_search_improvement(tmp_path):
    clock = FakeClock()
    runner = FakeRunner(tmp_path, clock, confirmation_searched=0)
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={},
        pilot_groups=2, minimum=2, maximum=2, max_seconds=100, clock=clock)
    assert result["status"] == "SEARCH_NEVER_APPLIED" and runner.closed
    assert result["completed_groups"] == 2 and result["missing_groups"] == 0
    assert result["no_search_applied_phase"] == "confirmatory"
    assert result["inference_label"] == "DESCRIPTIVE_SEARCH_NEVER_APPLIED"
    assert not result["arms"]["advanced"]["result"]["confirmatory"]
    assert not result["advanced_minus_bilateral"]["confirmatory"]
    assert result["advanced_minus_bilateral"]["conclusion"] == "advanced_search_never_applied"


def test_failed_runner_is_stopped_and_analysis_preserved(tmp_path):
    class Fails:
        def collect(self, *args):
            raise RuntimeError("broken worker")
        def close(self):
            self.closed = True
    runner = Fails()
    result = evaluate_with_runner(runner, tmp_path, identity={}, configurations={})
    assert result["status"] == "EVALUATION_ERROR" and runner.closed
    assert json.loads((tmp_path / "report.json").read_text())["error"] == "RuntimeError: broken worker"


def test_real_spawned_paired_worker_loads_one_frozen_checkpoint_and_stops(tmp_path):
    """Exercise both real policy factories, native play, spawn and row pairing."""
    import pickle
    import time
    from dataclasses import asdict
    import torch
    from hunl_escher.advanced_search import AdvancedSearchConfig
    from hunl_escher.advanced_search_evaluate import PairedRunner
    from hunl_escher.checkpointing import CHECKPOINT_TYPE, CHECKPOINT_VERSION, sha256_file
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    from hunl_escher.game import load_hunl_game
    from hunl_escher.modicum import ModicumConfig
    torch.set_num_threads(1)
    encoder = HUNLFeatureEncoder()
    model = StructuredHUNLMLP(encoder.policy_layout, [8], 7, branch_width=4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    checkpoint = tmp_path / 'synthetic.pkl'
    checkpoint.write_bytes(pickle.dumps(dict(type=CHECKPOINT_TYPE,
        version=CHECKPOINT_VERSION, game=load_hunl_game().definition(),
        feature_encoder=encoder.metadata(), policy_model=model.checkpoint_metadata(),
        policy_state_dict=model.state_dict())))
    original = sha256_file(checkpoint)
    configurations = dict(
        advanced=asdict(AdvancedSearchConfig(max_decision_seconds=.05, early_iterations=2,
                                            late_iterations=2)),
        bilateral=asdict(ModicumConfig(continuation_players='both',
                                       max_decision_seconds=.05, iterations=2)))
    runner = PairedRunner(checkpoint, configurations, workers=1, seed=9)
    try:
        result = runner.collect('confirmatory', 1, time.monotonic() + 90)
    finally:
        runner.close()
    assert result['error'] is None
    assert len(result['rows']) == 1 and result['rows'][0]['complete']
    assert all(len(result['rows'][0]['arms'][arm]['legs_bb']) == 2 for arm in ('advanced', 'bilateral'))
    assert runner.closed and sha256_file(checkpoint) == original
