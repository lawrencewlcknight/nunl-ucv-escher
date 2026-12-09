"""Learned continuations remain information-safe; range math stays exact."""
from dataclasses import replace
import json
import time

import numpy as np
import pytest
import torch

from hunl_escher.continuation_portfolio import (Boundary, LowRankPayoff, PayoffRow,
    Portfolio, compatible_contract, train_response, _strategic_hand_features,
    PAYOFF_STRATEGIC_FEATURES)
from hunl_escher.game import DecisionView, DEFAULT_ACTION_MENU, load_hunl_game
from hunl_escher.modicum import HAND_ARRAY, HAND_INDEX, HANDS
from hunl_escher.strategic_features import rank_cards


def view(seat=0, holes=(0, 1), board=()):
    return DecisionView(player=seat, actor=seat, street=0 if not board else len(board) - 2,
        hole_cards=holes, board_cards=board, contributions=(100, 100),
        street_contributions=(100, 100), stacks=(19900, 19900), pot=200,
        to_call=0, min_raise_to=200, max_raise_to=20000,
        legal_mask=(0, 1, 1, 0, 0, 0, 1), native_actions=(None, 1, 200, None, None, None, 20000),
        public_history=(0., 0., 0., 0., -.5))


class Blueprint:
    def action_probabilities_from_view(self, observation):
        weights = np.asarray([0., .6, .4, 0., 0., 0., 0.])
        return {action: float(weights[action]) for action, legal in enumerate(observation.legal_mask) if legal}


def boundary(board=(), amount=200):
    return Boundary(board, (0., 0., 0., 0., -.5, -.5), (amount, amount), (amount, amount))


def test_blueprint_is_exact_and_new_response_is_nearby():
    blueprint = Blueprint()
    portfolio = Portfolio(blueprint, hidden_size=16)
    assert portfolio.sizes == (1, 1)
    assert portfolio.probabilities(view(), 0, 0) == blueprint.action_probabilities_from_view(view())
    assert portfolio.probabilities(view(), 0, 0)[6] == 0.
    choice = portfolio.add_response(0)
    response = portfolio.probabilities(view(), 0, choice)
    assert response[1] == pytest.approx(.6, abs=1e-7)
    assert response[2] == pytest.approx(.4, abs=1e-7)
    assert response[6] > 0
    assert sum(response.values()) == pytest.approx(1.)
    assert portfolio.many([view(), view()], 0, choice) == [response, response]
    assert portfolio.many([], 0, choice) == []
    with pytest.raises(ValueError, match="acting seat"):
        portfolio.probabilities(replace(view(), actor=1), 0, choice)
    with pytest.raises(ValueError, match="Unknown"):
        portfolio.probabilities(view(), 1, choice)


def test_response_training_improves_favored_action_and_preserves_other_entries():
    torch.set_num_threads(1)
    portfolio = Portfolio(Blueprint(), hidden_size=16, seed=11)
    choice = portfolio.add_response(0)
    other = portfolio.add_response(1)
    old_other = {k: v.clone() for k, v in portfolio.responses[1][other - 1].state_dict().items()}
    before = portfolio.probabilities(view(), 0, choice)[2]
    observations = [view() for _ in range(64)]
    result = train_response(portfolio, 0, choice, observations, [1, 2] * 32, [-1., 1.] * 32,
                            epochs=25, batch_size=32, lr=.02, seed=8, clip_ratio=None)
    assert result['samples'] == 64 and result['updates'] == 50
    assert np.isfinite(result['loss'])
    assert portfolio.probabilities(view(), 0, choice)[2] > before + .3
    assert portfolio.probabilities(view(), 0, 0) == Blueprint().action_probabilities_from_view(view())
    for key, expected in old_other.items():
        assert torch.equal(portfolio.responses[1][other - 1].state_dict()[key], expected)
    with pytest.raises(ValueError, match="cannot be trained"):
        train_response(portfolio, 0, 0, observations, [1] * 64, [1.] * 64)


def test_response_training_deadline_and_zero_weight_rows():
    portfolio = Portfolio(Blueprint(), hidden_size=8)
    choice = portfolio.add_response(0)
    stats = train_response(portfolio, 0, choice, [view(), view()], [1, 2], [-1., 1.],
                           weights=[0., 1.], deadline=time.monotonic() - 1.)
    assert stats['stopped_deadline'] and stats['updates'] == 0
    assert stats['loss'] is None
    with pytest.raises(ValueError, match="illegal"):
        train_response(portfolio, 0, choice, [view()], [0], [1.])


def test_actual_blueprint_encoder_batches_and_weights_stay_frozen(tmp_path):
    from hunl_escher.features import HUNLFeatureEncoder
    class NeuralBlueprint:
        def __init__(self):
            self.feature_encoder = HUNLFeatureEncoder()
            self.model = torch.nn.Linear(self.feature_encoder.policy_size, 7)
            self._torch = torch

        def action_probabilities_from_view(self, observation):
            with torch.no_grad():
                features = torch.tensor(self.feature_encoder.encode_decision(observation))
                mask = torch.tensor(observation.legal_mask, dtype=torch.bool)
                values = torch.softmax(self.model(features).masked_fill(~mask, -1e21), dim=-1).numpy()
            return {a: float(values[a]) for a, legal in enumerate(observation.legal_mask) if legal}

    blueprint = NeuralBlueprint()
    expected = blueprint.action_probabilities_from_view(view())
    portfolio = Portfolio(blueprint, hidden_size=8)
    choice = portfolio.add_response(0)
    snapshot = {key: value.clone() for key, value in blueprint.model.state_dict().items()}
    assert all(not parameter.requires_grad for parameter in blueprint.model.parameters())
    got = portfolio.many([view(), view()], 0, 0)
    for row in got:
        assert row == pytest.approx(expected, abs=1e-7)
    assert portfolio._oracle.rows == 1  # duplicate infosets share one frozen query
    train_response(portfolio, 0, choice, [view()] * 8, [1, 2] * 4, [-1., 1.] * 4, epochs=1)
    optimizer = portfolio._optimizers[(0, choice)]
    steps = [float(value['step']) for value in optimizer.state.values()]
    train_response(portfolio, 0, choice, [view()] * 8, [1, 2] * 4, [-1., 1.] * 4, epochs=1)
    assert portfolio._optimizers[(0, choice)] is optimizer
    assert all(float(value['step']) > old for value, old in zip(optimizer.state.values(), steps))
    for key, expected_value in snapshot.items():
        assert torch.equal(blueprint.model.state_dict()[key], expected_value)
    portfolio.save(tmp_path)
    Portfolio.load(tmp_path, blueprint)
    with torch.no_grad():
        blueprint.model.bias.add_(.01)
    with pytest.raises(ValueError, match="blueprint/encoder"):
        Portfolio.load(tmp_path, blueprint)


def test_boundary_and_policy_never_read_the_other_private_hand():
    game = load_hunl_game()
    states = []
    for opponent in ((2, 3), (40, 41)):
        state = game.new_initial_state()
        for card in (0, 1, *opponent):
            state.apply_action(card)
        actor = state.current_player()
        # Button is seat zero; ensure own observations are equal before checking.
        assert actor == 0
        states.append(state)
    assert states[0].decision_view(0) == states[1].decision_view(0)
    portfolio = Portfolio(Blueprint(), hidden_size=8)
    choice = portfolio.add_response(0)
    observations = [state.decision_view(0) for state in states]
    # Use a mask-aware blueprint for the actual engine's initial action menu.
    portfolio.blueprint.action_probabilities_from_view = lambda v: {a: 1 / sum(v.legal_mask)
        for a, legal in enumerate(v.legal_mask) if legal}
    assert portfolio.probabilities(observations[0], 0, choice) == portfolio.probabilities(observations[1], 0, choice)
    for state in states:
        state.apply_action(1)
        state.apply_action(1)
    assert Boundary.from_state(states[0]) == Boundary.from_state(states[1])
    descriptor = Boundary.from_state(states[0])
    assert Boundary.from_dict(descriptor.to_dict()) == descriptor
    assert set(descriptor.to_dict()) == {'board_cards', 'public_history', 'contributions', 'street_start', 'action_menu'}
    with pytest.raises(ValueError, match="only its declared"):
        Boundary.from_dict({**descriptor.to_dict(), 'hole_cards': [0, 1]})


@pytest.mark.parametrize('board', [(), (40, 41, 42)])
@pytest.mark.parametrize('player', [0, 1])
def test_full_range_blocker_contraction_matches_brute_force(board, player):
    rng = np.random.default_rng(4)
    own = rng.normal(size=(1326, 3, 5))
    other = rng.normal(size=(1326, 2, 5))
    weights = rng.random((1326, 2))
    got = compatible_contract(own, other, weights, board, player=player)
    valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
    compatible = (valid[:, None] & valid[None, :]
        & (HAND_ARRAY[:, None, 0] != HAND_ARRAY[None, :, 0])
        & (HAND_ARRAY[:, None, 0] != HAND_ARRAY[None, :, 1])
        & (HAND_ARRAY[:, None, 1] != HAND_ARRAY[None, :, 0])
        & (HAND_ARRAY[:, None, 1] != HAND_ARRAY[None, :, 1]))
    weighted_factors = np.einsum('hkr,hk->hr', other, weights)
    expected = np.einsum('hkr,hr->hk', own, compatible @ weighted_factors)
    if player:
        expected *= -1
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-11)
    assert not got[~valid].any()


def test_identical_hand_blockers_are_excluded_not_counted_twice():
    factors = np.ones((1326, 1, 1))
    mass = np.zeros((1326, 1))
    mass[HAND_INDEX[(0, 1)], 0] = 3.
    values = compatible_contract(factors, factors, mass)
    assert values[HAND_INDEX[(0, 1)], 0] == 0
    assert values[HAND_INDEX[(0, 2)], 0] == 0
    assert values[HAND_INDEX[(2, 3)], 0] == 3.
    assert compatible_contract(factors, factors, np.ones(1326))[0, 0] == 1225


def test_payoff_factor_bound_and_choice_expansion_preserve_old_values():
    torch.set_num_threads(1)
    model = LowRankPayoff((2, 3), rank=4, hidden_size=12, seed=17)
    public = boundary((40, 41, 42))
    f0, f1 = model.factors(public)
    assert f0.shape == (1326, 2, 4) and f1.shape == (1326, 3, 4)
    valid = ~np.isin(HAND_ARRAY, public.board_cards).any(axis=1)
    assert not f0[~valid].any() and not f1[~valid].any()
    # Every factor coordinate is bounded by sqrt(200 / rank), so every pair
    # inner product is bounded by 200 without nonlinear postprocessing.
    assert np.max(np.abs(f0)) <= np.sqrt(200 / model.rank)
    assert np.max(np.abs(f1)) <= np.sqrt(200 / model.rank)
    model.resize_choices((4, 5), seed=2)
    expanded = model.factors(public)
    np.testing.assert_array_equal(expanded[0][:, :2], f0)
    np.testing.assert_array_equal(expanded[1][:, :3], f1)
    assert model.calibration['status'] == 'unvalidated'


def test_vectorized_public_strength_features_match_exact_compatible_ranks():
    public_board = (8, 21, 38)
    features = _strategic_hand_features(public_board)
    assert features.shape == (1326, len(PAYOFF_STRATEGIC_FEATURES))
    assert np.isfinite(features).all() and features.min() >= 0 and features.max() <= 1
    assert not features.flags.writeable
    valid = ~np.isin(HAND_ARRAY, public_board).any(axis=1)
    hands = HAND_ARRAY[valid]
    ranks, categories, kickers = rank_cards(np.column_stack((hands, np.tile(public_board, (len(hands), 1)))))
    for local in (0, 100, 300, 600, len(hands) - 1):
        global_index = int(np.flatnonzero(valid)[local])
        compatible = ~np.isin(hands, hands[local]).any(axis=1)
        row = features[global_index]
        assert row[7 + categories[local]] == 1
        np.testing.assert_allclose(row[16:21], kickers[local] / 14.)
        assert row[22] == pytest.approx((ranks[compatible] < ranks[local]).mean(), abs=1e-7)
        assert row[23] == pytest.approx((ranks[compatible] == ranks[local]).mean(), abs=1e-7)
        assert row[24] == pytest.approx(row[22] + .5 * row[23], abs=1e-7)
    assert not features[~valid].any()


def test_all_in_is_policy_independent_in_inference_and_fitting():
    torch.set_num_threads(1)
    model = LowRankPayoff((3, 2), rank=4, hidden_size=8)
    public = boundary(amount=20000)
    for factors in model.factors(public):
        np.testing.assert_array_equal(factors, np.broadcast_to(factors[:, :1], factors.shape))
    rows = [PayoffRow(public, HAND_INDEX[(0, 1)], HAND_INDEX[(2, 3)], c0, c1, 10.)
            for c0 in range(3) for c1 in range(2)]
    np.testing.assert_allclose(model.predict_rows(rows), np.repeat(model.predict_rows(rows[:1]), len(rows)), atol=2e-6)
    model.fit(rows, epochs=4)
    np.testing.assert_allclose(model.predict_rows(rows), np.repeat(model.predict_rows(rows[:1]), len(rows)), atol=2e-6)


def test_payoff_fit_learns_rollout_values_and_checks_deals():
    torch.set_num_threads(1)
    model = LowRankPayoff((2, 2), rank=4, hidden_size=16, seed=4)
    public = boundary()
    rows = [PayoffRow(public, HAND_INDEX[(0, 1)], HAND_INDEX[(2, 3)], c0, c1,
                      float(20 * c0 - 10 * c1)) for c0 in range(2) for c1 in range(2)]
    before = np.sqrt(np.mean((model.predict_rows(rows) - [r.value_bb for r in rows]) ** 2))
    result = model.fit(rows, epochs=160, batch_size=4, lr=.01, seed=7)
    assert result['train_rmse_bb'] < before / 5
    calibrated = model.calibrate(rows)
    assert calibrated['status'] == 'empirical_heldout'
    assert calibrated['samples'] == 4
    assert calibrated['rmse_bb'] < 1
    f0, f1 = model.factors(public)
    for row, value in zip(rows, model.predict_rows(rows)):
        assert f0[row.h0, row.c0] @ f1[row.h1, row.c1] == pytest.approx(value, abs=1e-5)
    with pytest.raises(ValueError, match="blockers"):
        model.fit([replace(rows[0], h1=rows[0].h0)])
    with pytest.raises(ValueError, match="stack bounds"):
        model.fit([replace(rows[0], value_bb=201.)])
    assert model.fit(rows, deadline=time.monotonic() - 1.)['updates'] == 0


def test_safe_numeric_artifacts_roundtrip_and_detect_corruption(tmp_path):
    portfolio = Portfolio(Blueprint(), hidden_size=8)
    choice = portfolio.add_response(0)
    portfolio.add_response(1)
    directory = tmp_path / 'portfolio'
    portfolio.save(directory)
    restored = Portfolio.load(directory, Blueprint())
    assert restored.sizes == (2, 2)
    assert restored.probabilities(view(), 0, choice) == portfolio.probabilities(view(), 0, choice)
    assert {p.suffix for p in directory.iterdir()} == {'.json', '.npz'}
    payoff = LowRankPayoff((2, 2), rank=3, hidden_size=8)
    payoff.save(tmp_path / 'payoff')
    loaded = LowRankPayoff.load(tmp_path / 'payoff')
    for a, b in zip(payoff.factors(boundary()), loaded.factors(boundary())):
        np.testing.assert_array_equal(a, b)
    with (tmp_path / 'payoff' / 'arrays.npz').open('ab') as stream:
        stream.write(b'corruption')
    with pytest.raises(ValueError, match="checksum"):
        LowRankPayoff.load(tmp_path / 'payoff')
