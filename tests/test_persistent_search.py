"""Public street roots, native commitments and frozen-checkpoint boundaries."""
from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_ARRAY, HAND_INDEX, BlueprintOracle, public_context
from hunl_escher.persistent_search import (NativeCommittedBeliefs, PersistentSearchConfig,
    PersistentSearchPolicy, native_probabilities, street_prefix)
from hunl_escher.search_cfr import SearchBudgetExpired


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def position(street=3, holes=((48, 49), (0, 1))):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def test_native_own_size_has_exact_frozen_likelihood_without_interpolation():
    state = position()
    view = state.decision_view()
    assert 275 not in view.native_actions and view.min_raise_to <= 275 <= view.max_raise_to
    beliefs = NativeCommittedBeliefs(state.get_game(), BlueprintOracle(Uniform(), 5000), .1)
    valid = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
    rows = {int(i): {1: .3, 275: .7} for i in valid}
    beliefs.commit_native(view, rows, rows[HAND_INDEX[tuple(sorted(view.hole_cards))]])
    rows[valid[0]][275] = .01
    likelihood = beliefs.likelihood(view, 275)
    np.testing.assert_allclose(likelihood[valid], .7)
    assert not likelihood.flags.writeable
    state.apply_native_action(275)
    beliefs.observe(state.decision_view())
    with pytest.raises(ValueError, match='rewrite'):
        beliefs.commit_native(view, None, {1: 1.})
    np.testing.assert_allclose(beliefs.likelihood(view, 275)[valid], .7)


def test_offmenu_opponent_likelihood_is_explicit_and_replays_exact_size():
    state = position()
    view = state.decision_view()
    beliefs = NativeCommittedBeliefs(state.get_game(), BlueprintOracle(Uniform(), 5000), 1e-6)
    likelihood = beliefs.likelihood(view, 275)
    assert np.isfinite(likelihood).all() and likelihood.sum() > 0
    assert beliefs.diagnostics()['opponent_off_menu_likelihood_events'] == 1
    state.apply_native_action(275)
    replayed, reach = beliefs.at(state.decision_view())
    assert replayed.decision_view().contributions == state.decision_view().contributions
    assert replayed.decision_view().public_history[-1] == 275/20000
    assert np.isfinite(reach).all()


def test_street_root_keeps_all_own_rows_and_leaves_opponent_free():
    state = position()
    first = state.decision_view()
    policy = PersistentSearchPolicy(state.get_game(), Uniform())
    valid = np.flatnonzero(~np.isin(HAND_ARRAY, first.board_cards).any(axis=1))
    rows = {int(i): {1: .4, 275: .6} for i in valid}
    policy.beliefs.commit_native(first, rows, rows[HAND_INDEX[tuple(sorted(first.hole_cards))]])
    state.apply_native_action(275)
    opponent = state.decision_view()
    state.apply_native_action(int(opponent.min_raise_to))
    view = state.decision_view()
    root, reach, fixed, required = policy._root(view)
    assert public_context(root.decision_view()) == public_context(first)
    assert len(root.decision_view().public_history) == street_prefix(view)
    assert set(fixed) == {public_context(first)}
    actions, matrix = fixed[public_context(first)]
    np.testing.assert_allclose(matrix[valid, actions.index(275)], .6)
    assert required[public_context(first)] == {1, 275}
    assert required[public_context(opponent)] == {opponent.min_raise_to}
    # Current-street likelihoods have not already been multiplied into root.
    root_before, reach_before = policy.beliefs.at(view, stop=street_prefix(view))
    np.testing.assert_array_equal(reach, reach_before)


def test_early_streets_are_exact_frozen_blueprint_without_solver(monkeypatch):
    state = position(1)
    policy = PersistentSearchPolicy(state.get_game(), Uniform())
    monkeypatch.setattr(policy, '_solve', lambda *a: pytest.fail('Early search must stay disabled'))
    result = policy.native_action_probabilities(state)
    assert result == native_probabilities(state.decision_view(), Uniform().action_probabilities_from_view(state.decision_view()))
    assert policy.diagnostics()['blueprint_street_decisions'] == 1


def test_fallback_does_not_commit_a_hypothetical_search_policy(monkeypatch):
    state = position()
    policy = PersistentSearchPolicy(state.get_game(), Uniform())
    def expired(*args):
        raise SearchBudgetExpired()
    monkeypatch.setattr(policy, '_solve', expired)
    view = state.decision_view()
    result = policy.native_action_probabilities_from_view(view)
    expected = native_probabilities(view, Uniform().action_probabilities_from_view(view))
    assert result == expected
    actual = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, probability in expected.items():
        assert policy.beliefs.likelihood(view, action)[actual] == pytest.approx(probability)
    assert policy.last_rows is None


@pytest.mark.parametrize('stage', ['solve', 'commit'])
def test_expired_native_candidate_recommits_actual_fallback(monkeypatch, stage):
    state = position()
    policy = PersistentSearchPolicy(state.get_game(), Uniform())
    now = [100.]
    monkeypatch.setattr('hunl_escher.persistent_search.time.monotonic', lambda: now[0])
    def solve(view, deadline):
        rows = {i: {1: .1, 275: .9} for i in np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))}
        if stage == 'solve':
            now[0] = deadline + .1
        return rows
    monkeypatch.setattr(policy, '_solve', solve)
    original = policy.beliefs.commit_native
    def commit(view, rows, actual):
        original(view, rows, actual)
        if stage == 'commit' and rows is not None:
            now[0] = 131.
    monkeypatch.setattr(policy.beliefs, 'commit_native', commit)
    view = state.decision_view()
    result = policy.native_action_probabilities_from_view(view)
    assert 275 not in result
    assert policy.last_rows is None
    assert policy.diagnostics()['fallback_decisions'] == 1
    assert policy.beliefs.likelihood(view, 275).sum() == 0


@pytest.mark.parametrize('kwargs', [{'early_search_enabled': True}, {'threads': 0},
    {'warm_start_seconds': -1}, {'refinement_threshold_bb': float('nan')}])
def test_invalid_persistent_configuration_fails_closed(kwargs):
    with pytest.raises(ValueError):
        PersistentSearchConfig(**kwargs)


def test_refinement_cannot_replace_certified_incumbent_with_immature_new_game(monkeypatch):
    state = position()
    view = state.decision_view()
    context = public_context(view)
    class Solver:
        def __init__(self, *args, **kwargs):
            from hunl_escher.range_search import HandKernel
            kernel = HandKernel(view.board_cards)
            self.iterations = 128
            self.nodes = {context: SimpleNamespace(average_sweeps=1)}
            self.root = SimpleNamespace(history=view.public_history, context=context)
            self.kernels = {tuple(view.board_cards): kernel}
            self.reach = np.tile(kernel.valid, (2, 1)).astype(float)
            self.refined = False
        def warm_start(self, **kwargs):
            pass
        def advance(self, *args, **kwargs):
            return self.diagnostics()
        def diagnostics(self):
            return {'iterations': self.iterations, 'stopped_reason': 'time_limit'}
        def policy_at(self, context):
            assert not self.refined
            return (1, 275), np.tile([.2, .8], (len(HANDS), 1))
        def river_certificate(self, **kwargs):
            assert not self.refined, 'The retained rows belong to the old certified game'
            return {'search_nash_conv_bb': .1, 'blueprint_nash_conv_bb': .2}
        def refine(self, *args, **kwargs):
            self.refined, self.iterations = True, 0
            self.nodes[context].average_sweeps = 0
            return {'status': 'complete', 'admitted': [250], 'candidates': [{}]}
    monkeypatch.setattr('hunl_escher.persistent_range_search.PersistentRangeSearch', Solver)
    policy = PersistentSearchPolicy(state.get_game(), Uniform())
    result = policy.native_action_probabilities(state)
    assert result[275] > .5
    assert 250 not in result
    assert policy.diagnostics()['refinement_retained_certified_incumbent'] == 1
    assert policy.diagnostics()['searched_decisions'] == 1
    assert policy.diagnostics()['solver_snapshot_count'] == 1


def test_turn_does_not_select_extra_bets_from_one_future_card():
    state = position(2)
    policy = PersistentSearchPolicy(state.get_game(), Uniform())
    assert policy._candidates(state.decision_view()) == []


def test_sweep_counts_do_not_accept_observed_branch_with_zero_opponent_reach():
    from hunl_escher.range_search import HandKernel
    state = position()
    before = state.decision_view()
    state.apply_native_action(275)
    view = state.decision_view()
    context = public_context(view)
    kernel = HandKernel(view.board_cards)
    target = SimpleNamespace(context=context, average_sweeps=128)
    root = SimpleNamespace(history=before.public_history, context=public_context(before),
                           player=before.actor, children={275: target})
    solver = SimpleNamespace(root=root, nodes={context: target},
        kernels={tuple(view.board_cards): kernel}, reach=np.tile(kernel.valid, (2, 1)).astype(float),
        policy_at=lambda ctx: ((1, 275), np.tile([1., 0.], (len(HANDS), 1))),
        diagnostics=lambda: {'iterations': 128, 'stopped_reason': 'iteration_budget'})
    policy = PersistentSearchPolicy(state.get_game(), Uniform())
    assert not policy._mature(solver, view, context)
    assert policy.diagnostics()['rejected_zero_public_reach'] == 1


def test_actual_backend_reuses_round_after_exact_observed_bet_without_rewriting_commitment():
    from hunl_escher.persistent_range_search import warmup_compiled
    warmup_compiled()
    state = position()
    view = state.decision_view()
    policy = PersistentSearchPolicy(state.get_game(), Uniform(), PersistentSearchConfig(
        max_decision_seconds=3, late_iterations=4, late_min_iterations=1,
        late_average_delay=0, warm_start_seconds=.1, refinement_seconds=0,
        late_max_raises=1, threads=1))
    try:
        first = policy.native_action_probabilities(state)
        assert first[1] > 0
        original = policy.beliefs.likelihood(view, 1).copy()
        state.apply_native_action(1)
        opponent = state.decision_view()
        assert 275 not in opponent.native_actions
        state.apply_native_action(275)
        second = policy.native_action_probabilities(state)
        assert sum(second.values()) == pytest.approx(1.)
        assert policy.diagnostics()['reused_street_trees'] == 1
        assert 275 in policy.solver.nodes[public_context(opponent)].actions
        np.testing.assert_array_equal(original, policy.beliefs.likelihood(view, 1))
    finally:
        policy.close()
