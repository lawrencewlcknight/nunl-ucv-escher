"""Longer inclusive budget, unchanged weighting, and whole-blueprint fallback."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from hunl_escher.combined_search import CombinedSearchConfig
from hunl_escher.expanded_tree_search import ExpandedTreeSearchConfig, ExpandedTreeSearchPolicy
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_ARRAY, HAND_INDEX
from hunl_escher.range_search import RangeSearchLimit


class Prior:
    def action_probabilities_from_view(self, view):
        legal = [a for a, flag in enumerate(view.legal_mask) if flag]
        weights = np.asarray([a+1. for a in legal])
        return dict(zip(legal, weights/weights.sum()))


def position(street):
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def fake_backend(monkeypatch, view, *, rounds=64, reject=False, constructor_error=False, certificate_ok=True):
    class Solver:
        instances = []
        def __init__(self, *args, **kwargs):
            if constructor_error:
                raise RangeSearchLimit('Expanded tree exceeds max_memory_bytes')
            self.kwargs, self.closed, self.validated = kwargs, False, False
            self.actions = tuple(a for a, legal in enumerate(view.legal_mask) if legal)
            self.instances.append(self)

        def advance(self, count, deadline):
            self.advance_deadline = deadline
            return dict(self.diagnostics(), stopped_reason='deadline')

        def diagnostics(self):
            return dict(iterations=rounds, turn_distinct_boards=48,
                turn_board_counts={i: rounds for i in range(48)}, public_card_evaluations=rounds*48,
                expanded_tree_learning_coverage_valid=self.validated)

        def validate_tree_learning(self, blueprint, iterations):
            indices = set(map(int, np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))))
            assert set(blueprint) == indices
            assert all(set(row) == set(self.actions) for row in blueprint.values())
            assert iterations == rounds
            if reject:
                raise RangeSearchLimit('Incomplete expanded-tree future river branches')
            self.validated = True

        def root_policy(self):
            rows = np.zeros((len(HANDS), len(self.actions)))
            rows[:, self.actions.index(view.action_menu.index('double_pot'))] = 1.
            return rows

        def river_certificate(self, deadline):
            return dict(search_nash_conv_bb=0. if certificate_ok else 2., blueprint_nash_conv_bb=1.)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, 'hunl_escher.expanded_tree_range_search',
                        SimpleNamespace(ExpandedTreeRangeSearch=Solver))
    return Solver


@pytest.mark.parametrize('street', [2, 3])
@pytest.mark.parametrize('rounds,reject,accepted', [(63, False, False), (64, True, False), (64, False, True)])
def test_complete_tree_admission_and_all_hand_actual_commit(monkeypatch, street, rounds, reject, accepted):
    state = position(street)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, rounds=rounds, reject=reject)
    policy = ExpandedTreeSearchPolicy(state.get_game(), Prior())
    actual = policy.action_probabilities_from_view(view)
    prior = Prior().action_probabilities_from_view(view)
    weight = rounds/(rounds+64) if accepted else 0.
    double = view.action_menu.index('double_pot')
    assert actual[double] == pytest.approx((1-weight)*prior[double]+weight)
    for action in actual:
        likelihood = policy.beliefs.likelihood(view, view.native_actions[action])
        indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
        np.testing.assert_allclose(likelihood[indices], actual[action], atol=1e-12, rtol=0)
    frozen = deepcopy(policy.last_rows)
    policy.beliefs.observe(view)
    assert policy.last_rows == frozen
    assert policy.diagnostics().get('expanded_tree_coverage_certificates', 0) == int(accepted)
    assert backend.instances[0].closed
    assert backend.instances[0].kwargs['batch_size'] == (48 if street == 2 else 1)
    assert backend.instances[0].kwargs['max_memory_bytes'] == 32*1024**3
    policy.close()


def test_fifteen_second_large_tree_finalization_reserve_is_inside_300_seconds(monkeypatch):
    state = position(2)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view)
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: 100.)
    policy = ExpandedTreeSearchPolicy(state.get_game(), Prior())
    policy.action_probabilities_from_view(view)
    assert backend.instances[0].kwargs['deadline'] == pytest.approx(384.5)
    assert backend.instances[0].advance_deadline == pytest.approx(384.5)
    assert policy.diagnostics()['expanded_tree_finalization_reserve_seconds'] == 15.
    policy.close()


def test_long_construction_cannot_consume_finalization_reserve(monkeypatch):
    state = position(2)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view)
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    constructor = backend.__init__
    def slow_constructor(self, *args, **kwargs):
        constructor(self, *args, **kwargs)
        now[0] = 383.
    monkeypatch.setattr(backend, '__init__', slow_constructor)
    policy = ExpandedTreeSearchPolicy(state.get_game(), Prior())
    policy.action_probabilities_from_view(view)
    assert backend.instances[0].kwargs['deadline'] == pytest.approx(384.5)
    assert backend.instances[0].advance_deadline == pytest.approx(384.5)
    assert policy.diagnostics()['expanded_tree_finalization_reserve_seconds'] == 15.
    policy.close()


def test_insufficient_time_for_full_reserve_skips_construction(monkeypatch):
    state = position(2)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view)
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: 100.)
    policy = ExpandedTreeSearchPolicy(state.get_game(), Prior())
    result = policy.action_probabilities_from_view(view, decision_deadline=110.)
    assert result == Prior().action_probabilities_from_view(view)
    assert not backend.instances
    assert policy.diagnostics()['expanded_tree_rejected_finalization_reserve'] == 1
    policy.close()


def test_finalization_overrun_replaces_full_commit_with_full_p368(monkeypatch):
    state = position(2)
    view = state.decision_view()
    fake_backend(monkeypatch, view)
    policy = ExpandedTreeSearchPolicy(state.get_game(), Prior())
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    commit = policy.beliefs.commit_rows
    def delayed_commit(view, rows, actual):
        commit(view, rows, actual)
        if rows is not None:
            now[0] = 401.
    monkeypatch.setattr(policy.beliefs, 'commit_rows', delayed_commit)
    actual = policy.action_probabilities_from_view(view)
    assert actual == Prior().action_probabilities_from_view(view)
    assert policy.last_rows is None and policy.last_turn_deployed_mixture == 0
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, value in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(value)
    policy.close()


def test_memory_failure_keeps_whole_blueprint(monkeypatch):
    state = position(2)
    view = state.decision_view()
    fake_backend(monkeypatch, view, constructor_error=True)
    policy = ExpandedTreeSearchPolicy(state.get_game(), Prior())
    assert policy.action_probabilities_from_view(view) == Prior().action_probabilities_from_view(view)
    assert policy.diagnostics()['parallel_memory_limit_fallbacks'] == 1
    policy.close()


def test_existing_river_certificate_is_required(monkeypatch):
    state = position(3)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, certificate_ok=False)
    policy = ExpandedTreeSearchPolicy(state.get_game(), Prior())
    assert policy.action_probabilities_from_view(view) == Prior().action_probabilities_from_view(view)
    assert not backend.instances[0].validated
    assert policy.diagnostics()['river_rejected_nash_conv'] == 1
    policy.close()


@pytest.mark.parametrize('street', [0, 1])
def test_preflop_and_flop_still_play_frozen_p368(monkeypatch, street):
    state = position(street)
    policy = ExpandedTreeSearchPolicy(state.get_game(), Prior())
    monkeypatch.setattr(policy, '_make_range_search', lambda *a, **k: pytest.fail('early search'))
    view = state.decision_view()
    assert policy.action_probabilities_from_view(view) == Prior().action_probabilities_from_view(view)
    policy.close()


def test_only_candidate_budget_and_memory_differ_from_shared_combined_parameters():
    candidate = asdict(ExpandedTreeSearchConfig())
    control = asdict(CombinedSearchConfig(seed=20270101, solver_threads=12))
    differences = {key: (candidate[key], control[key]) for key in candidate if candidate[key] != control[key]}
    assert differences == {'max_decision_seconds': (300., 60.), 'max_memory_bytes': (32*1024**3, 16*1024**3)}
    assert candidate['late_max_raises'] == 2
    assert candidate['late_min_iterations'] == candidate['turn_min_iterations'] == 64
    assert candidate['late_prior_iterations'] == 64 and candidate['late_iterations'] == 1048576
