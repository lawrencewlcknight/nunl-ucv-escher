"""Fixed mixtures preserve admission, full-menu probabilities and actual beliefs."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.card_parallel_search import CardParallelSearchConfig, CardParallelSearchPolicy
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_INDEX


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def position(street):
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def fake_backend(monkeypatch, view, rounds, certificate=None):
    class Solver:
        instances = []

        def __init__(self, *args, **kwargs):
            self.street = view.street
            self.kwargs, self.closed = kwargs, False
            # Intentionally omit legal blueprint actions to exercise full-menu blending.
            self.actions = (max(a for a, legal in enumerate(view.legal_mask) if legal),)
            self.instances.append(self)

        def advance(self, count, deadline):
            return dict(self.diagnostics(), stopped_reason='time_limit')

        def diagnostics(self):
            return dict(iterations=rounds, turn_distinct_boards=48,
                turn_board_counts={i: rounds for i in range(48)}, public_card_evaluations=48 * rounds)

        def root_policy(self):
            return np.ones((len(HANDS), 1))

        def river_certificate(self, deadline):
            return certificate or dict(search_nash_conv_bb=0., blueprint_nash_conv_bb=1.)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, 'hunl_escher.card_parallel_range_search',
                        SimpleNamespace(CardParallelRangeSearch=Solver))
    return Solver


@pytest.mark.parametrize('rounds', [64, 128, 512, 4096])
@pytest.mark.parametrize('street,weight', [(2, .875), (3, 1.)])
def test_fixed_weight_independent_of_iterations_and_committed_for_all_hands(monkeypatch, rounds, street, weight):
    state = position(street)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, rounds)
    policy = CardParallelSearchPolicy(state.get_game(), Uniform())
    actual = policy.action_probabilities_from_view(view)
    prior = Uniform().action_probabilities_from_view(view)
    assert actual[max(actual)] == pytest.approx((1 - weight) * prior[max(actual)] + weight)
    for action in actual:
        if action != max(actual):
            assert actual[action] == pytest.approx((1 - weight) * prior[action])
    assert policy.diagnostics()['late_mixture_sum'] == weight
    assert backend.instances[0].kwargs['threads'] == 16
    assert backend.instances[0].kwargs['card_workers'] == 4
    assert backend.instances[0].kwargs['batch_size'] == (48 if street == 2 else 1)
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, probability in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
    assert backend.instances[0].closed
    policy.close()


@pytest.mark.parametrize('street', [2, 3])
def test_insufficient_learning_falls_back_to_full_blueprint(monkeypatch, street):
    state = position(street)
    view = state.decision_view()
    fake_backend(monkeypatch, view, 63)
    policy = CardParallelSearchPolicy(state.get_game(), Uniform())
    assert policy.action_probabilities_from_view(view) == Uniform().action_probabilities_from_view(view)
    assert policy.diagnostics().get('searched_decisions', 0) == 0
    assert policy.diagnostics()['card_parallel_' + ('turn' if street == 2 else 'river') + '_fallback_decisions'] == 1
    policy.close()


def test_failed_river_certificate_preserves_blueprint(monkeypatch):
    state = position(3)
    view = state.decision_view()
    fake_backend(monkeypatch, view, 512, dict(search_nash_conv_bb=3., blueprint_nash_conv_bb=1.))
    policy = CardParallelSearchPolicy(state.get_game(), Uniform())
    assert policy.action_probabilities_from_view(view) == Uniform().action_probabilities_from_view(view)
    assert policy.diagnostics()['river_rejected_nash_conv'] == 1
    policy.close()


def test_finalization_timeout_commits_fallback_not_fixed_mixture(monkeypatch):
    state = position(2)
    view = state.decision_view()
    fake_backend(monkeypatch, view, 512)
    policy = CardParallelSearchPolicy(state.get_game(), Uniform())
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    commit = policy.beliefs.commit_rows
    def delayed_commit(view, rows, actual):
        commit(view, rows, actual)
        if rows is not None:
            now[0] = 161.
    monkeypatch.setattr(policy.beliefs, 'commit_rows', delayed_commit)
    actual = policy.action_probabilities_from_view(view)
    assert actual == Uniform().action_probabilities_from_view(view)
    assert policy.last_turn_mixture == .875
    assert policy.last_turn_deployed_mixture == 0
    assert policy.diagnostics()['card_parallel_turn_deployed_mixture_sum'] == 0
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, probability in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
    policy.close()


@pytest.mark.parametrize('street', [0, 1])
def test_early_streets_remain_p368(monkeypatch, street):
    state = position(street)
    policy = CardParallelSearchPolicy(state.get_game(), Uniform())
    monkeypatch.setattr(policy, '_make_range_search', lambda *a, **k: pytest.fail('early search'))
    view = state.decision_view()
    assert policy.action_probabilities_from_view(view) == Uniform().action_probabilities_from_view(view)
    policy.close()


@pytest.mark.parametrize('kwargs', [dict(card_workers=0), dict(card_workers=17),
    dict(card_workers=True), dict(fixed_turn_mixture=0), dict(fixed_turn_mixture=float('nan')),
    dict(fixed_river_mixture=1.1), dict(fixed_river_mixture=True), dict(late_max_mixture=.8)])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        CardParallelSearchConfig(**kwargs)
