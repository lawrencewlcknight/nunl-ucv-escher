"""Retained sampled profiles, public-only replay and exact fallback commitment."""
from dataclasses import replace
from types import SimpleNamespace
import sys
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_INDEX, public_context
from hunl_escher.persistent_search import native_probabilities
from hunl_escher.rebel_search import RebelSearchConfig, RebelSearchPolicy, UnsupportedBelief
from hunl_escher.search_cfr import SearchBudgetExpired


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def position(holes=(0, 1, 48, 49)):
    state = load_hunl_game().new_initial_state()
    for card in holes:
        state.apply_native_action(card)
    return state


def search(state):
    return RebelSearchPolicy(state.get_game(), Uniform(), SimpleNamespace(), seed=17,
        config=RebelSearchConfig(threads=1, iterations=64, min_iterations=64))


def profile_tree(root):
    """Two seats' nonuniform exact holding strategies plus the next own node."""
    current = root.clone()
    first = np.column_stack((np.linspace(.1, .9, len(HANDS)), np.linspace(.9, .1, len(HANDS))))
    profiles = {public_context(current.decision_view()): ((1, 275), first)}
    current.apply_native_action(275)
    raise_to = int(current.decision_view().min_raise_to)
    second = np.column_stack((np.linspace(.2, .8, len(HANDS)), np.linspace(.8, .2, len(HANDS))))
    profiles[public_context(current.decision_view())] = ((1, raise_to), second)
    current.apply_native_action(raise_to)
    third = np.tile((.25, .75), (len(HANDS), 1))
    profiles[public_context(current.decision_view())] = ((0, 1), third)
    return profiles, raise_to


def install_solver(monkeypatch, *, expire=None):
    captures = []
    class Solver:
        sampled_iteration = 23
        def __init__(self, game, state, reach, artifact, **kwargs):
            self.profiles, self.raise_to = profile_tree(state)
            self.closed = False
            captures.append(dict(state=state.clone(), reach=reach.copy(), options=kwargs, solver=self))
        def advance(self, count, **kwargs):
            return dict(iterations=64, stopped_reason='iteration_budget')
        def policies(self, *, sampled):
            assert sampled is True
            if expire is not None:
                expire()
            return self.profiles
        def close(self): self.closed = True
    monkeypatch.setitem(sys.modules, 'hunl_escher.rebel_range_search',
                        SimpleNamespace(ReBeLRangeSearch=Solver))
    monkeypatch.setitem(sys.modules, 'hunl_escher.rebel_belief', SimpleNamespace(
        PBS=SimpleNamespace(from_state=lambda state, reach: (state.decision_view(), reach))))
    return captures


def test_same_sampled_profile_controls_both_seats_likelihood_and_immutable_own_rows(monkeypatch):
    captures = install_solver(monkeypatch)
    state = position()
    policy = search(state)
    first_view = state.decision_view()
    result = policy.native_action_probabilities_from_view(first_view)
    expected, raise_to = profile_tree(state)
    context = public_context(first_view)
    assert result[275] == pytest.approx(expected[context][1][HAND_INDEX[tuple(sorted(first_view.hole_cards))], 1])
    # Returned dict and solver source arrays cannot rewrite the committed policy.
    result[275] = 0.
    captures[0]['solver'].profiles[context][1][:] = .5
    assert policy.own_commitments[context][275] != 0.
    assert not policy.profiles[context][1].flags.writeable
    np.testing.assert_array_equal(policy.profiles[context][1], expected[context][1])
    state.apply_native_action(275)
    opponent_context = public_context(state.decision_view())
    state.apply_native_action(raise_to)
    assert policy.native_action_probabilities_from_view(state.decision_view()) == {0: .25, 1: .75}
    assert len(captures) == 1 and captures[0]['solver'].closed
    expected_reach = np.vstack((expected[context][1][:, 1], expected[opponent_context][1][:, 1]))
    expected_reach /= expected_reach.sum(axis=1)[:, None]
    np.testing.assert_allclose(policy.last_reach, expected_reach)
    assert policy.diagnostics()['sampled_profiles'] == 1
    assert policy.diagnostics()['sampled_profile_likelihood_updates'] == 2
    assert policy.diagnostics()['searched_decisions'] == 2


def test_opponent_first_observation_is_exact_and_reconstruction_ignores_actual_opponent_cards(monkeypatch):
    captures = install_solver(monkeypatch)
    outputs = []
    for opponent in ((0, 1), (4, 5)):
        state = position((*opponent, 48, 49))
        first_context = public_context(state.decision_view())
        state.apply_native_action(275)
        view = state.decision_view()
        assert view.actor == 1 and view.hole_cards == (48, 49)
        policy = search(state)
        outputs.append(policy.native_action_probabilities_from_view(view))
        assert captures[-1]['options']['required_actions'] == {first_context: {275}}
        assert tuple(captures[-1]['state']._cards) == (0, 1, 2, 3)
    assert outputs[0] == outputs[1]
    np.testing.assert_array_equal(captures[0]['reach'], captures[1]['reach'])


def test_off_tree_after_commit_disables_search_for_rest_of_hand(monkeypatch):
    captures = install_solver(monkeypatch)
    state = position()
    policy = search(state)
    policy.native_action_probabilities_from_view(state.decision_view())
    state.apply_native_action(275)
    state.apply_native_action(500)  # Legal, but not present in the retained profile.
    view = state.decision_view()
    fallback = native_probabilities(view, Uniform().action_probabilities_from_view(view))
    assert policy.native_action_probabilities_from_view(view) == fallback
    assert policy.disabled and len(captures) == 1
    assert policy.own_commitments[public_context(view)] == fallback
    assert policy.diagnostics()['fallback_unsupported_or_immature'] == 1
    monkeypatch.setattr(policy, '_rows', lambda *a: pytest.fail('Disabled hand must not solve again'))
    assert policy.native_action_probabilities_from_view(view) == fallback


def test_positive_marginals_with_zero_compatible_joint_mass_are_rejected():
    reach = np.zeros((2, len(HANDS)))
    reach[0, HAND_INDEX[(0, 1)]] = 1.
    reach[1, HAND_INDEX[(0, 2)]] = 1.
    with pytest.raises(UnsupportedBelief, match='no compatible'):
        RebelSearchPolicy._normalise_reach(reach, ())
    reach[1] = 0.
    with pytest.raises(UnsupportedBelief, match='zero sampled-profile'):
        RebelSearchPolicy._normalise_reach(reach, ())


def test_expired_sampled_profile_is_never_installed(monkeypatch):
    now = [100.]
    captures = install_solver(monkeypatch, expire=lambda: now.__setitem__(0, 131.))
    monkeypatch.setattr('hunl_escher.rebel_search.time.monotonic', lambda: now[0])
    state = position()
    policy = search(state)
    view = state.decision_view()
    fallback = native_probabilities(view, Uniform().action_probabilities_from_view(view))
    assert policy.native_action_probabilities_from_view(view) == fallback
    assert policy.disabled and not policy.profiles and not policy.round_roots
    assert captures[0]['solver'].closed
    assert policy.diagnostics().get('sampled_profiles', 0) == 0
    assert policy.own_commitments[public_context(view)] == fallback


def test_deadline_after_final_commit_returns_and_remembers_blueprint(monkeypatch):
    install_solver(monkeypatch)
    now = [100.]
    monkeypatch.setattr('hunl_escher.rebel_search.time.monotonic', lambda: now[0])
    state = position()
    policy = search(state)
    class SlowCommit(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            now[0] = 131.
    policy.own_commitments = SlowCommit()
    view = state.decision_view()
    fallback = native_probabilities(view, Uniform().action_probabilities_from_view(view))
    assert policy.native_action_probabilities_from_view(view) == fallback
    assert policy.own_commitments[public_context(view)] == fallback
    assert policy.last_rows is None and policy.disabled
    assert policy.diagnostics()['fallback_finalization_time_limit'] == 1
    assert policy.diagnostics().get('searched_decisions', 0) == 0


def test_cannot_rewrite_an_earlier_own_commitment(monkeypatch):
    install_solver(monkeypatch)
    state = position()
    policy = search(state)
    view = state.decision_view()
    before = policy.native_action_probabilities_from_view(view)
    policy.disabled = True
    with pytest.raises(ValueError, match='already committed'):
        policy.native_action_probabilities_from_view(view)
    assert policy.own_commitments[public_context(view)] == before


@pytest.mark.parametrize('kwargs', [dict(threads=0), dict(max_decision_seconds=float('inf')),
    dict(min_iterations=2000), dict(seed=-1), dict(warm_start_weight=-1)])
def test_invalid_search_configuration(kwargs):
    with pytest.raises(ValueError): RebelSearchConfig(**kwargs)
