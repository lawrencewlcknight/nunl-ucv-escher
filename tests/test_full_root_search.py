"""All-hand root admission and exactly committed full-blueprint fallback."""
from copy import deepcopy
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from hunl_escher.full_root_search import FullRootSearchConfig, FullRootSearchPolicy
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_INDEX, HAND_ARRAY
from hunl_escher.range_search import RangeSearchLimit


class Prior:
    def action_probabilities_from_view(self, view):
        actions = [a for a, legal in enumerate(view.legal_mask) if legal]
        weights = np.asarray([a + 1. for a in actions])
        return dict(zip(actions, weights / weights.sum()))


def position(street):
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def fake_backend(monkeypatch, view, *, rounds=64, reject=False, constructor_error=False,
                 certificate_ok=True):
    class Solver:
        instances = []

        def __init__(self, *args, **kwargs):
            if constructor_error:
                raise RangeSearchLimit('Incomplete full-root construction')
            self.kwargs, self.closed, self.validated = kwargs, False, False
            self.actions = tuple(a for a, legal in enumerate(view.legal_mask) if legal)
            self.instances.append(self)

        def advance(self, count, deadline):
            return dict(self.diagnostics(), stopped_reason='deadline')

        def diagnostics(self):
            return dict(iterations=rounds, turn_distinct_boards=48,
                turn_board_counts={i: rounds for i in range(48)},
                public_card_evaluations=48 * rounds,
                full_root_learning_coverage_valid=self.validated)

        def validate_root_learning(self, blueprint, iterations):
            expected = set(map(int, np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))))
            assert set(blueprint) == expected
            assert all(set(row) == set(self.actions) for row in blueprint.values())
            assert iterations == rounds
            if reject:
                raise RangeSearchLimit('Incomplete full-root learned update coverage')
            self.validated = True

        def root_policy(self):
            rows = np.zeros((len(HANDS), len(self.actions)))
            rows[:, self.actions.index(view.action_menu.index('double_pot'))] = 1.
            return rows

        def river_certificate(self, deadline):
            return dict(search_nash_conv_bb=0. if certificate_ok else 2., blueprint_nash_conv_bb=1.)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, 'hunl_escher.full_root_range_search',
                        SimpleNamespace(FullRootRangeSearch=Solver))
    return Solver


@pytest.mark.parametrize('street', [2, 3])
@pytest.mark.parametrize('rounds,reject,accepted', [(63, False, False), (64, True, False), (64, False, True)])
def test_coverage_and_completed_rounds_control_all_hand_commit(monkeypatch, street, rounds, reject, accepted):
    state = position(street)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, rounds=rounds, reject=reject)
    policy = FullRootSearchPolicy(state.get_game(), Prior())
    actual = policy.action_probabilities_from_view(view)
    prior = Prior().action_probabilities_from_view(view)
    weight = rounds / (rounds + 64) if accepted else 0.
    double = view.action_menu.index('double_pot')
    assert actual[double] == pytest.approx((1 - weight) * prior[double] + weight)
    assert set(actual) == set(prior)
    expected_hands = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
    for action in actual:
        likelihood = policy.beliefs.likelihood(view, view.native_actions[action])
        for index in expected_hands:
            assert likelihood[index] == pytest.approx(actual[action])
    snapshot = deepcopy(policy.last_rows)
    policy.beliefs.observe(view)
    assert policy.last_rows == snapshot
    assert policy.diagnostics().get('full_root_coverage_certificates', 0) == int(accepted)
    assert backend.instances[0].closed
    assert backend.instances[0].kwargs['batch_size'] == (48 if street == 2 else 1)
    assert backend.instances[0].kwargs['threads'] == 12
    policy.close()


def test_incomplete_construction_falls_back_to_complete_blueprint(monkeypatch):
    state = position(2)
    view = state.decision_view()
    fake_backend(monkeypatch, view, constructor_error=True)
    policy = FullRootSearchPolicy(state.get_game(), Prior())
    assert policy.action_probabilities_from_view(view) == Prior().action_probabilities_from_view(view)
    assert policy.diagnostics()['street_2_searched'] == 0
    policy.close()


def test_river_retains_existing_equilibrium_error_admission(monkeypatch):
    state = position(3)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, certificate_ok=False)
    policy = FullRootSearchPolicy(state.get_game(), Prior())
    assert policy.action_probabilities_from_view(view) == Prior().action_probabilities_from_view(view)
    assert not backend.instances[0].validated
    assert policy.diagnostics()['river_rejected_nash_conv'] == 1
    policy.close()


def test_finalization_timeout_replaces_commit_with_full_blueprint(monkeypatch):
    state = position(2)
    view = state.decision_view()
    fake_backend(monkeypatch, view)
    policy = FullRootSearchPolicy(state.get_game(), Prior())
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    commit = policy.beliefs.commit_rows

    def delayed_commit(view, rows, actual):
        commit(view, rows, actual)
        if rows is not None:
            now[0] = 161.

    monkeypatch.setattr(policy.beliefs, 'commit_rows', delayed_commit)
    actual = policy.action_probabilities_from_view(view)
    assert actual == Prior().action_probabilities_from_view(view)
    assert policy.last_rows is None and policy.last_turn_deployed_mixture == 0
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, probability in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
    policy.close()


@pytest.mark.parametrize('street', [0, 1])
def test_early_streets_remain_exact_frozen_policy(monkeypatch, street):
    state = position(street)
    policy = FullRootSearchPolicy(state.get_game(), Prior())
    monkeypatch.setattr(policy, '_make_range_search', lambda *a, **k: pytest.fail('early search'))
    view = state.decision_view()
    assert policy.action_probabilities_from_view(view) == Prior().action_probabilities_from_view(view)
    policy.close()


def test_only_menu_changes_from_combined_defaults():
    from dataclasses import asdict
    from hunl_escher.combined_search import CombinedSearchConfig
    left = asdict(FullRootSearchConfig())
    right = asdict(CombinedSearchConfig(seed=20261231, solver_threads=12))
    assert left == right
    assert left['late_prior_iterations'] == left['turn_min_iterations'] == 64
    assert left['late_max_raises'] == 2 and left['max_decision_seconds'] == 60
