"""Actual tiny learning pipeline plus independent validation and fail-closed gates."""
from dataclasses import replace
import hashlib
import json
import math
import time

import numpy as np
import pytest
import torch

from hunl_escher import portfolio_training as training
from hunl_escher.continuation_portfolio import Portfolio
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS
from hunl_escher.search_cfr import SearchBudgetExpired


class Uniform:
    def __init__(self, path=None):
        self.checkpoint_path = path
        self.seen = []
    def action_probabilities_from_view(self, view):
        self.seen.append(view)
        actions = [a for a, flag in enumerate(view.legal_mask) if flag]
        return {a: 1. / len(actions) for a in actions}


def small_config(**kwargs):
    return training.PortfolioTrainingConfig(strategies_per_seat=2,
        training_flop_roots=1, validation_flop_roots=1,
        response_episodes=4, response_batch=2, response_validation_pairs=2,
        payoff_training_cells=4, payoff_rollouts_per_cell=2, payoff_final_cells=4,
        payoff_epochs=1, payoff_rank=2, payoff_hidden=8, payoff_replay_rows=16,
        validation_cells_per_pair_street=2, validation_rollouts_per_cell=2,
        solver_seconds=20., solver_iterations=17, solver_min_iterations=17,
        max_raises=1, max_nodes=1024, threads=1, **kwargs)


@pytest.fixture
def trusted_uniform(tmp_path, monkeypatch):
    checkpoint = tmp_path / "uniform.fixture"
    checkpoint.write_bytes(b"not a production checkpoint; deterministic test-only identity")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(training, "benchmark_profile", lambda hours: {"policy_sha256": digest})
    torch.set_num_threads(1)
    return Uniform(checkpoint)


def test_rng_streams_reproduce_and_validation_is_independent():
    original = training.stream(17, 31, 2, 1).integers(2**63, size=5)
    np.testing.assert_array_equal(original, training.stream(17, 31, 2, 1).integers(2**63, size=5))
    for purpose in (12, 41, 51):
        assert not np.array_equal(original, training.stream(17, purpose, 2, 1).integers(2**63, size=5))


def test_response_episode_sampling_is_legal_and_information_safe():
    game, blueprint = load_hunl_game(), Uniform()
    root = game.new_initial_state()
    for c in (0, 1, 2, 3):
        root.apply_native_action(c)
    roots = [(root, np.ones((2, len(HANDS))))]
    portfolio = Portfolio(blueprint, hidden_size=8)
    choice = portfolio.add_response(0)
    class BlueprintTeacher:
        def policy_at(self, context):
            raise KeyError(context)
        def continuation_at(self, boundary, seat):
            assert seat == 1
            return np.ones((len(HANDS), 1))
    observations, actions, rewards, scores, fallback = training.response_episodes(
        game, portfolio, 0, choice, roots, [BlueprintTeacher()], 8,
        training.stream(29, 31), deadline=time.monotonic()+15)
    assert len(observations) == len(actions) == len(rewards)
    assert len(scores) == 8 and np.isfinite(scores).all()
    assert (abs(scores) <= 200).all()
    assert fallback >= 0
    for view, action in zip(observations, actions):
        assert view.actor == 0 and len(view.hole_cards) == 2
        assert not hasattr(view, "opponent_cards") and not hasattr(view, "_cards")
        assert view.legal_mask[action]
    assert blueprint.seen


def test_paired_rollouts_keep_the_deck_fixed_when_action_counts_differ():
    game = load_hunl_game()
    root = game.new_initial_state()
    for card in (0, 1, 2, 3):
        root.apply_native_action(card)
    root.apply_native_action(1)
    root.apply_native_action(1)
    assert root.is_chance_node()
    original = root._cards, root._public_history

    class CheckOrBet:
        def __init__(self):
            self.views = {0: [], 1: []}

        def many(self, views, actor, choice):
            self.views[choice].extend(views)
            # Choice zero checks down. Choice one adds a bet and a response on
            # every street. Neither folds, so both see the full public board.
            return [{2: 1.} if choice == 1 and actor == 0 and view.to_call == 0
                    and view.legal_mask[2] else {1: 1.} for view in views]

    portfolio = CheckOrBet()
    values = training.rollout_batch(game, portfolio, [root, root],
        [(0, 0), (1, 1)], [9184, 9184])
    assert len(portfolio.views[1]) > len(portfolio.views[0])
    for street in (1, 2, 3):
        boards = [{view.board_cards for view in portfolio.views[c] if view.street == street}
                  for c in (0, 1)]
        assert len(boards[0]) == 1 and boards[0] == boards[1]
    assert np.isfinite(values).all()
    assert (root._cards, root._public_history) == original


def test_validation_metrics_count_cells_not_repeated_rollouts_and_gate_each_pair():
    config = small_config()
    cells = [dict(street=street, c0=c0, c1=c1, prediction=0., rollouts=[-1.,1.]*8)
             for street in (0, 1) for c0 in (0, 1) for c1 in (0, 1) for _ in range(2)]
    result = training.validation_metrics(cells, config)
    assert result["passed"] and result["cells"] == 16
    assert result["strata"]["all"]["cells"] == 16
    assert result["coverage"]["complete"]
    bad = [dict(cell, prediction=20., rollouts=[0.,0.]) if
           (cell["street"], cell["c0"], cell["c1"]) == (0, 1, 0) else cell for cell in cells]
    result = training.validation_metrics(bad, config)
    assert not result["passed"]
    assert result["coverage"]["complete"]
    assert result["strata"]["pair_0_1_0"]["noise_adjusted_rmse_bb"] == 20.


def test_missing_pair_cells_fail_closed_and_serialize_without_infinities():
    config = small_config()
    cells = [dict(street=street, c0=c0, c1=c1, prediction=0., rollouts=[0.,0.])
             for street in (0, 1) for c0 in (0, 1) for c1 in (0, 1) for _ in range(2)]
    incomplete = training.validation_metrics(cells[:-1], config)
    assert not incomplete["passed"]
    assert incomplete["coverage"]["incorrect_pair_cell_counts"] == {"pair_1_1_1": 1}
    assert incomplete["strata"]["pair_1_1_1"]["bias_95_upper_absolute_bb"] is None
    json.dumps(incomplete, allow_nan=False)
    missing = training.validation_metrics(cells[:-2], config)
    assert missing["coverage"]["missing_pair_strata"] == ["pair_1_1_1"]
    assert not missing["passed"]
    unexpected = training.validation_metrics(cells + [dict(cells[0], c0=2)] * 2, config)
    assert unexpected["coverage"]["unexpected_pair_strata"] == ["pair_0_2_0"]
    assert not unexpected["passed"]
    with pytest.raises(ValueError, match="Insufficient"):
        replace(config, validation_cells_per_pair_street=1)


def test_quality_gate_failure_reasons_identify_value_and_response_failures():
    config = small_config()
    payoff = dict(passed=False, coverage=dict(complete=True), strata={
        'all': dict(noise_adjusted_rmse_bb=35.24, bias_95_upper_absolute_bb=1.86),
        'street_0': dict(noise_adjusted_rmse_bb=27.76, bias_95_upper_absolute_bb=1.68),
        'street_1': dict(noise_adjusted_rmse_bb=41.39, bias_95_upper_absolute_bb=3.16),
        'pair_1_0_1': dict(noise_adjusted_rmse_bb=50., bias_95_upper_absolute_bb=20.)})
    responses = dict(passed=False, positive_fraction=.25, responses=[
        dict(seat=0, choice=1, nearest_policy_tv=.005, lower=-1.2),
        dict(seat=1, choice=1, nearest_policy_tv=.02, lower=-.5)])
    reasons = training.quality_gate_failure_reasons(payoff, responses, config)
    by_code = {reason['code']: reason for reason in reasons}
    assert set(by_code) == {'payoff_rmse_exceeded', 'payoff_bias_exceeded',
        'response_diversity_below_minimum', 'response_lower_bound_below_minimum',
        'insufficient_positive_responses'}
    rmse = by_code['payoff_rmse_exceeded']
    assert rmse['maximum'] == 1. and rmse['failed_strata'] == 4
    assert rmse['aggregate']['all'] == 35.24
    assert rmse['worst'] == dict(stratum='pair_1_0_1', value=50.)
    assert len(by_code['payoff_bias_exceeded']['failures']) == 3  # No per-pair bias gate.
    assert by_code['response_diversity_below_minimum']['failures'] == [dict(seat=0, choice=1, value=.005)]
    assert by_code['response_lower_bound_below_minimum']['failures'] == [dict(seat=0, choice=1, value=-1.2)]
    json.dumps(reasons, allow_nan=False)


def test_passing_quality_gate_has_no_failure_reasons_and_missing_coverage_is_explained():
    config = small_config()
    payoff = dict(passed=True, coverage=dict(complete=True), strata={
        label: dict(noise_adjusted_rmse_bb=.1, bias_95_upper_absolute_bb=.1)
        for label in ('all', 'street_0', 'street_1')})
    responses = dict(passed=True, positive_fraction=.5, responses=[
        dict(seat=0, choice=1, nearest_policy_tv=.02, lower=-.5)])
    assert training.quality_gate_failure_reasons(payoff, responses, config) == []
    payoff.update(passed=False, coverage=dict(complete=False, missing_pair_strata=['pair_1_1_1']))
    reasons = training.quality_gate_failure_reasons(payoff, responses, config)
    assert len(reasons) == 1
    assert reasons[0]['code'] == 'payoff_coverage_incomplete'
    assert reasons[0]['missing_pair_strata'] == ['pair_1_1_1']


def test_expired_training_preserves_incomplete_status_without_artifact(trusted_uniform, tmp_path):
    result = training.train_portfolio(load_hunl_game(), trusted_uniform, tmp_path / "expired",
                                      small_config(), deadline=time.monotonic()-1)
    assert result["status"] == "INCOMPLETE_TRAINING_TIME_LIMIT"
    assert result["quality_gate"]["passed"] is False
    assert not (tmp_path / "expired/artifacts/manifest.json").exists()
    assert json.loads((tmp_path / "expired/training_report.json").read_text())["status"] == result["status"]


def test_untrusted_blueprint_is_rejected_before_learning(tmp_path):
    with pytest.raises(ValueError, match="pinned frozen P368"):
        training.train_portfolio(load_hunl_game(), Uniform(), tmp_path / "untrusted", small_config())


def test_artifact_loader_checks_all_files_and_enforces_boundary_support(trusted_uniform, tmp_path):
    from hunl_escher.continuation_portfolio import Boundary, LowRankPayoff
    from hunl_escher.range_search import RangeSearchLimit

    root = tmp_path / "loader-fixture"
    portfolio = Portfolio(trusted_uniform, hidden_size=8)
    portfolio.add_response(0)
    portfolio.add_response(1)
    payoff = LowRankPayoff((2, 2), rank=2, hidden_size=8)
    portfolio.save(root / "portfolio")
    payoff.save(root / "payoff")
    state = load_hunl_game().new_initial_state()
    for card in (0, 1, 2, 3):
        state.apply_native_action(card)
    state.apply_native_action(1)
    state.apply_native_action(1)
    preflop = Boundary.from_state(state)
    for card in (4, 5, 6):
        state.apply_native_action(card)
    state.apply_native_action(1)
    state.apply_native_action(1)
    flop = Boundary.from_state(state)
    # This hand-built acceptance bit is solely a loader fixture, never evidence
    # of calibration; the actual learning test below exercises rejection.
    manifest = dict(revision=training.TRAINING_REVISION, quality_gate_passed=True,
        blueprint_sha256=training._hash(trusted_uniform.checkpoint_path), sizes=[2, 2],
        files={str(p.relative_to(root)): training._hash(p) for p in root.rglob('*') if p.is_file()},
        support=training._support([preflop, flop]))
    (root / "manifest.json").write_text(json.dumps(manifest))
    restored, calibrated = training.load_validated_artifacts(root, trusted_uniform)
    assert restored.sizes == (2, 2)
    assert calibrated.factors(preflop)[0].shape == (len(HANDS), 2, 2)
    with pytest.raises(RangeSearchLimit, match="support"):
        calibrated.factors(replace(preflop, contributions=(275, 275)))
    manifest['files'].pop('payoff/arrays.npz')
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="exactly"):
        training.load_validated_artifacts(root, trusted_uniform)


def test_real_tiny_training_runs_generation_and_independent_gate_fails(trusted_uniform, tmp_path):
    # These deliberately tiny fits are not competent production models. Tight
    # empirical thresholds ensure we test honest rejection, never forged READY.
    config = small_config(max_noise_adjusted_rmse_bb=1e-12, max_bias_upper_bb=1e-12)
    output = tmp_path / "tiny"
    result = training.train_portfolio(load_hunl_game(), trusted_uniform, output,
                                      config, deadline=time.monotonic()+90)
    assert result["status"] == "QUALITY_GATE_FAILED"
    assert result["quality_gate"]["passed"] is False
    assert result["failure_reasons"]
    assert result["actual_sizes"] == [2, 2]
    generation = result["generations"][0]
    assert generation["teacher_sizes"] == [1, 1]
    assert [row["training"]["seat"] for row in generation["responses"]] == [0, 1]
    assert all(row["training"]["episodes"] == 4 for row in generation["responses"])
    assert all(row["validation"]["independent_validation"] for row in generation["responses"])
    validation = json.loads((output / "payoff_validation.json").read_text())
    assert validation["ordered_pairs_per_street"] == 4
    assert validation["cells"] == 16 and validation["rollouts"] == 32
    assert validation["coverage"]["complete"]
    assert validation["disjoint_flop_boards"] is True
    manifest = json.loads((output / "artifacts/manifest.json").read_text())
    assert manifest["quality_gate_passed"] is False
    with pytest.raises(ValueError, match="validated P368"):
        training.load_validated_artifacts(output / "artifacts", trusted_uniform)
