"""PBS information boundaries, conditional utilities, and safe learned heads."""
from dataclasses import replace
import json
import time

import numpy as np
import pytest
import torch

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_ARRAY, HAND_INDEX
from hunl_escher.rebel_belief import (PBS, BeliefTarget, ReBeLBeliefModel,
    blocker_mass, conditional_values)

H = len(HANDS)


def state_at(board=(), *, phase='decision', private=(0, 1, 2, 3)):
    state = load_hunl_game().new_initial_state()
    for card in private:
        state.apply_native_action(card)
    cursor = 0
    while cursor < len(board):
        state.apply_native_action(1)
        state.apply_native_action(1)
        count = 3 if cursor == 0 else 1
        for card in board[cursor:cursor + count]:
            state.apply_native_action(card)
        cursor += count
    if phase == 'chance':
        state.apply_native_action(1)
        state.apply_native_action(1)
    return state


def pbs_at(board=(), *, phase='decision', reach=None):
    return PBS.from_state(state_at(board, phase=phase), np.ones((2, H)) if reach is None else reach)


def test_pbs_invariant_to_hidden_deal_and_range_scale_and_roundtrips():
    board = (8, 21, 38)
    first = PBS.from_state(state_at(board), np.ones((2, H)))
    second = PBS.from_state(state_at(board, private=(4, 5, 6, 7)), np.ones((2, H)))
    assert first == second
    assert first == PBS.from_dict(first.to_dict())
    assert first.board == board and first.phase == 'decision' and first.street == 1
    scaled = first.with_reach(np.array([[17.], [29.]]) * np.ones((2, H)))
    np.testing.assert_allclose(scaled.ranges, first.ranges, rtol=1e-15)
    assert first.reach is first.ranges
    with pytest.raises(ValueError):
        first.ranges[0, 0] = .5
    public = first.to_state(load_hunl_game())
    assert PBS.from_state(public, first.ranges).public_dict() == first.public_dict()
    assert first.decision_view((0, 1)) == public.decision_view(first.actor).__class__(
        **{**public.decision_view(first.actor).__dict__, 'hole_cards': (0, 1)})
    assert first.view(HAND_INDEX[(0, 1)]) == first.decision_view((0, 1))
    assert set(first.public_dict()).isdisjoint({'hole_cards', 'private_cards', 'native_history'})
    with pytest.raises(ValueError, match='unsupported'):
        PBS.from_dict({**first.to_dict(), 'opponent_cards': [2, 3]})


@pytest.mark.parametrize('board', [(), (8, 21, 38), (8, 21, 38, 43)])
def test_before_chance_public_beliefs_do_not_include_future_cards(board):
    state = state_at(board, phase='chance')
    pbs = PBS.from_state(state, np.ones((2, H)))
    assert pbs.phase == 'chance' and pbs.actor == -1
    assert pbs.board == board and pbs.legal_actions == ()
    assert PBS.from_state(pbs.to_state(load_hunl_game()), pbs.ranges).public_dict() == pbs.public_dict()
    with pytest.raises(ValueError, match='no decision'):
        pbs.decision_view(0)
    if not board:
        state.apply_native_action(8)
        with pytest.raises(ValueError, match='visible cards'):
            PBS.from_state(state, np.ones((2, H)))


@pytest.mark.parametrize('board', [(), (8, 21, 38, 43, 48)])
def test_blocker_masses_and_joint_marginals_match_dense_math(board):
    rng = np.random.default_rng(11)
    ranges = rng.random((2, H))
    pbs = pbs_at(board, reach=ranges)
    valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
    compatible = valid[:, None] & valid[None, :]
    for a in (0, 1):
        for b in (0, 1):
            compatible &= HAND_ARRAY[:, None, a] != HAND_ARRAY[None, :, b]
    expected = np.stack((compatible @ pbs.ranges[1], compatible @ pbs.ranges[0]))
    np.testing.assert_allclose(pbs.compatible_mass(), expected, atol=2e-15)
    joint = pbs.ranges[0, :, None] * pbs.ranges[1, None, :] * compatible
    assert pbs.joint_mass == pytest.approx(joint.sum(), abs=1e-14)
    np.testing.assert_allclose(pbs.marginals(), np.stack((joint.sum(1), joint.sum(0))) / joint.sum(), atol=1e-15)
    assert not pbs.ranges[:, ~valid].any()


def test_zero_joint_range_rejected_and_conditional_values_use_unscaled_reach():
    reach = np.zeros((2, H))
    h0, h1 = HAND_INDEX[(0, 1)], HAND_INDEX[(2, 3)]
    reach[0, h0], reach[1, h0] = 3., 4.
    with pytest.raises(ValueError, match='no compatible'):
        pbs_at(reach=reach)
    reach[1, h0], reach[1, h1] = 0., 4.
    mass = np.stack((blocker_mass(reach[1]), blocker_mass(reach[0])))
    conditional = np.stack((np.full(H, 17.), np.full(H, -17.)))
    got = conditional_values(conditional * mass, reach)
    np.testing.assert_array_equal(got[mass > 0], conditional[mass > 0])
    assert not got[mass == 0].any()
    assert got[0, h0] == 17. and got[1, h1] == -17.


def test_range_conditioned_network_values_are_bounded_blocked_and_zero_sum():
    torch.set_num_threads(1)
    pbs = pbs_at((8, 21, 38))
    model = ReBeLBeliefModel(hidden_size=24, hand_hidden=16, seed=19)
    values = model.values(pbs)
    assert values.shape == (2, H) and np.isfinite(values).all()
    assert np.max(np.abs(values)) <= 200.
    assert not values[:, ~pbs.valid].any()
    assert np.sum(values * pbs.marginals()) == pytest.approx(0., abs=2e-5)
    changed = pbs.ranges.copy()
    changed[1] *= np.linspace(.01, 5., H)
    altered = pbs.with_reach(changed)
    assert np.max(np.abs(model.values(altered) - values)) > 1e-3
    batched = model.many_values([pbs, altered])
    np.testing.assert_allclose(batched[0], values, atol=1e-4)
    assert np.sum(batched[1] * altered.marginals()) == pytest.approx(0., abs=2e-5)
    phases = [pbs_at(phase='chance'), pbs_at((8, 21, 38, 43), phase='chance'), pbs_at((8, 21, 38, 43, 48))]
    assert model.many_values(phases).shape == (3, 2, H)


def test_policy_head_supports_dynamic_native_actions_and_validates_legality():
    torch.set_num_threads(1)
    pbs = pbs_at()
    model = ReBeLBeliefModel(hidden_size=24, hand_hidden=16)
    actions = (0, 1, 333, 20000)
    policy = model.policy(pbs, actions)
    assert policy.shape == (H, 4)
    np.testing.assert_allclose(policy.sum(axis=1), 1., atol=2e-7)
    assert (policy > 0).all()
    changed = pbs.ranges.copy()
    changed[0] *= np.linspace(.05, 8., H)
    assert np.max(np.abs(model.policy(pbs.with_reach(changed), actions) - policy)) > 1e-5
    rows = model.many_policy([pbs, pbs], [actions, (0, 1)])
    assert rows[0].shape == (H, 4) and rows[1].shape == (H, 2)
    with pytest.raises(ValueError, match='outside'):
        model.policy(pbs, (1, 101))
    with pytest.raises(ValueError, match='decision PBS'):
        model.policy(pbs_at(phase='chance'), (1,))


def test_value_and_policy_training_improves_and_policy_only_is_supported():
    torch.set_num_threads(1)
    pbs = pbs_at((8, 21, 38))
    model = ReBeLBeliefModel(hidden_size=24, hand_hidden=16, seed=2)
    values = np.stack((np.full(H, 12.), np.full(H, -12.)))
    values[:, ~pbs.valid] = 0
    actions = (1, 200, 20000)
    policy = np.tile([.8, .15, .05], (H, 1))
    policy[~pbs.valid] = 0
    target = BeliefTarget(pbs, values, actions, policy)
    before = model.calibrate([target])['groups']['decision_1']
    report = model.fit([target], epochs=70, batch_size=1, lr=.005, seed=2)
    after = model.calibrate([target])['groups']['decision_1']
    assert report['updates'] == 70 and np.isfinite(report['loss'])
    assert after['value_rmse_bb'] < before['value_rmse_bb'] / 3
    assert after['policy_mse'] < before['policy_mse'] / 5
    assert after['value_rmse_bb'] < 4
    policy_only = BeliefTarget(pbs, policy_actions=actions, policy=policy)
    report = model.fit([], policy_examples=[policy_only], epochs=2, seed=3)
    assert report['updates'] == 2 and report['value_loss'] == 0.
    assert model.fit([target], deadline=time.monotonic() - 1.)['updates'] == 0


def test_zero_own_reach_hands_are_value_supervised():
    torch.set_num_threads(1)
    ranges = np.ones((2, H))
    ranges[0] = 0
    ranges[0, HAND_INDEX[(0, 1)]] = 1
    pbs = pbs_at(reach=ranges)
    zero = np.zeros((2, H))
    changed = zero.copy()
    zero_own = (pbs.ranges[0] == 0) & (pbs.compatible_mass()[0] > 0)
    changed[0, zero_own] = 100.
    first = ReBeLBeliefModel(hidden_size=12, hand_hidden=8, seed=1)
    second = ReBeLBeliefModel(hidden_size=12, hand_hidden=8, seed=1)
    a = first.fit([BeliefTarget(pbs, zero)], epochs=1, lr=1e-12)
    b = second.fit([BeliefTarget(pbs, changed)], epochs=1, lr=1e-12)
    assert abs(a['value_loss'] - b['value_loss']) > 1e-3


def test_unbiased_importance_weighted_value_labels_may_exceed_physical_bound():
    torch.set_num_threads(1)
    pbs = pbs_at(phase='chance')
    model = ReBeLBeliefModel(hidden_size=12, hand_hidden=8)
    sampled_values = np.stack((np.full(H, 250.), np.full(H, -250.)))
    report = model.fit([BeliefTarget(pbs, sampled_values)], epochs=1)
    assert report['updates'] == 1 and np.isfinite(report['value_loss'])
    assert np.max(np.abs(model.values(pbs))) <= 200.
    with pytest.raises(ValueError, match='finite conditional'):
        model.fit([BeliefTarget(pbs, np.full((2, H), np.nan))], epochs=1)


def test_actual_river_showdown_conditional_targets_fit_at_pot_scale():
    from hunl_escher.range_search import HandKernel
    torch.set_num_threads(1)
    pbs = pbs_at((8, 21, 38, 43, 48))
    kernel = HandKernel(pbs.board)
    cf = np.stack([kernel.showdown(pbs.reach[1 - player], player=player,
        spent=pbs.contributions) for player in (0, 1)])
    target_values = conditional_values(cf, pbs.reach, pbs.board)
    assert np.max(abs(target_values)) <= 1. + 1e-10  # each seat invested 100 chips
    assert np.sum(target_values * pbs.marginals()) == pytest.approx(0., abs=1e-12)
    model = ReBeLBeliefModel(hidden_size=24, hand_hidden=16, seed=7)
    target = BeliefTarget(pbs, target_values)
    before = model.calibrate([target])['groups']['decision_3']['value_rmse_bb']
    report = model.fit([target], epochs=100, batch_size=1, lr=.004)
    after = model.calibrate([target])['groups']['decision_3']['value_rmse_bb']
    assert after < before / 10 and after < .5
    assert report['value_scale'] == 'pot'
    assert model.training_metadata['loss_contract']['value_scale'] == 'pot'


def test_safe_network_roundtrip_metadata_contract_and_corruption(tmp_path):
    torch.set_num_threads(1)
    model = ReBeLBeliefModel(hidden_size=16, hand_hidden=8, seed=3)
    model.training_metadata = {'curriculum': 'test', 'updates': 2}
    model.support_metadata = {'decision_0': {'range_ess_min': 10}}
    pbs = pbs_at()
    model.save(tmp_path)
    assert {p.suffix for p in tmp_path.iterdir()} == {'.json', '.npz'}
    loaded = ReBeLBeliefModel.load(tmp_path)
    np.testing.assert_array_equal(loaded.values(pbs), model.values(pbs))
    np.testing.assert_array_equal(loaded.policy(pbs, (0, 1, 333)), model.policy(pbs, (0, 1, 333)))
    assert loaded.training_metadata == model.training_metadata
    assert loaded.support_metadata == model.support_metadata
    metadata = json.loads((tmp_path / 'metadata.json').read_text())
    metadata['value_units'] = 'chip_counterfactual'
    (tmp_path / 'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='contract'):
        ReBeLBeliefModel.load(tmp_path)
    model.save(tmp_path)
    with (tmp_path / 'arrays.npz').open('ab') as handle:
        handle.write(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        ReBeLBeliefModel.load(tmp_path)
