"""Variable-arity root construction, complete-row learning and cancellation."""
from dataclasses import replace
import time

import numpy as np
import pytest

from hunl_escher.full_root_range_search import (FullRootRangeSearch, canonical_root_actions,
                                                verify_backend)
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, public_context
from hunl_escher.range_search import RangeSearchLimit, RESTRICTED_ACTIONS
from hunl_escher.search_cfr import SearchBudgetExpired


class Prior:
    def action_probabilities_from_view(self, view):
        actions = canonical_root_actions(view)
        values = np.asarray([a + 1. for a in actions])
        return dict(zip(actions, values / values.sum()))


def position(street=3, holes=((48, 49), (0, 1))):
    state = load_hunl_game().new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def make(street=3, state=None, reach=None, **kwargs):
    state = position(street) if state is None else state
    reach = np.ones((2, len(HANDS))) if reach is None else reach
    kwargs.setdefault('threads', 2)
    kwargs.setdefault('batch_size', 48 if street == 2 else 1)
    kwargs.setdefault('average_delay', 0)
    kwargs.setdefault('max_raises', 0)
    return FullRootRangeSearch(state.get_game(), state, reach, BlueprintOracle(Prior(), 50000), **kwargs)


def root_blueprint(solver):
    actions = solver.actions
    return {int(index): dict(zip(actions, solver.root.default[index]))
            for index in np.flatnonzero(solver.kernels[solver.board].valid)}


@pytest.mark.parametrize('street', [2, 3])
def test_root_uses_all_canonical_legal_actions_and_descendants_keep_raise_cap(street):
    state = position(street)
    solver = make(street, state=state, max_raises=1)
    try:
        view = state.decision_view()
        assert solver.actions == tuple(a for a, legal in enumerate(view.legal_mask) if legal)
        assert set(solver.root.children) == set(solver.actions)
        assert 'min_raise' in [view.action_menu[a] for a in solver.actions]
        assert 'double_pot' in [view.action_menu[a] for a in solver.actions]
        # Explicit root-vs-descendant tests use the same raise count: expansion
        # depends on public context, never on actual private cards or depth zero.
        raised = state.child(view.action_menu.index('min_raise'))
        later = raised.decision_view()
        assert public_context(later) != solver.full_root_context
        assert solver._legal_search_actions(later, 1) == tuple(
            a for a, legal in enumerate(later.legal_mask)
            if legal and later.native_actions[a] in (0, 1))
        assert all(view.action_menu[a] in RESTRICTED_ACTIONS
                   for node in solver.nodes.values() if node is not solver.root for a in node.actions)
    finally:
        solver.close()


def test_adapter_deduplication_is_respected_and_duplicate_native_action_rejected():
    view = position().decision_view()
    actions = canonical_root_actions(view)
    assert len(actions) == len(set(view.native_actions[a] for a in actions))
    native = list(view.native_actions)
    native[actions[-1]] = native[actions[-2]]
    with pytest.raises(RangeSearchLimit, match='distinct legal native'):
        canonical_root_actions(replace(view, native_actions=tuple(native)))


def test_minimum_alias_and_short_stack_all_in_are_not_duplicated():
    state = position()
    view = state.decision_view()
    # At this checked-down pot the half-pot amount equals the minimum raise.
    # The adapter retains minimum-raise and masks its half-pot alias.
    assert view.legal_mask[view.action_menu.index('min_raise')]
    assert not view.legal_mask[view.action_menu.index('half_pot')]
    state.apply_native_action(19000)
    short = state.decision_view()
    assert short.min_raise_to == short.max_raise_to == 20000
    solver = make(state=state)
    try:
        assert tuple(short.action_menu[a] for a in solver.actions) == ('fold', 'check_call', 'all_in')
        assert solver.full_root_added_actions == ()
        assert solver.root.default.shape == (len(HANDS), 3)
        solver.advance(2)
        assert solver.validate_root_learning(root_blueprint(solver), 2)
    finally:
        solver.close()


def test_all_hypothetical_hands_and_added_columns_receive_learning_even_with_zero_own_reach():
    reach = np.zeros((2, len(HANDS)))
    reach[0, HANDS.index((40, 41))] = 1.
    reach[1, HANDS.index((44, 45))] = .6
    reach[1, HANDS.index((48, 49))] = .4
    solver = make(reach=reach)
    try:
        solver.advance(3)
        valid = solver.kernels[solver.board].valid
        assert solver.validate_root_learning(root_blueprint(solver), 3)
        zero_own = valid & (solver.reach[solver.root.player] == 0)
        assert zero_own.any()
        assert np.count_nonzero(solver.root.regrets[zero_own]) > 0
        for action in solver.full_root_added_actions:
            column = solver.actions.index(action)
            assert np.count_nonzero(solver.root.regrets[zero_own, column]) > 0
        assert np.all(solver.root.strategy_sum[valid].sum(axis=1) > 0)
        np.testing.assert_array_equal(solver.root.strategy_sum[~valid], 0)
        diagnostic = solver.diagnostics()
        assert diagnostic['full_root_learning_coverage_valid']
        assert diagnostic['full_root_learned_action_cells'] == int(valid.sum()) * len(solver.actions)
    finally:
        solver.close()


@pytest.mark.parametrize('corruption', ['missing_action', 'missing_hand', 'missing_blueprint_action',
                                      'missing_average', 'missing_counter'])
def test_incomplete_root_coverage_cannot_be_admitted(corruption):
    solver = make()
    try:
        solver.advance(2)
        blueprint = root_blueprint(solver)
        if corruption == 'missing_action':
            solver.root.children.pop(solver.actions[-1])
        elif corruption == 'missing_hand':
            blueprint.pop(next(iter(blueprint)))
        elif corruption == 'missing_blueprint_action':
            blueprint[next(iter(blueprint))].pop(solver.actions[-1])
        elif corruption == 'missing_average':
            solver.root.strategy_sum[next(iter(blueprint))] = 0
        else:
            solver.root.sweeps -= 1
        with pytest.raises(RangeSearchLimit, match='[Ii]ncomplete'):
            solver.validate_root_learning(blueprint, 2)
    finally:
        solver.close()


@pytest.mark.parametrize('street', [2, 3])
def test_cancelled_full_root_update_does_not_publish_partial_learning(street):
    solver = make(street)
    try:
        solver.advance(2)
        saved = {key: (node.regrets.copy(), node.strategy_sum.copy(), node.sweeps)
                 for key, node in solver.nodes.items()}
        solver._abort_after_card = 48
        result = solver.advance(1)
        assert result['stopped_reason'] == 'deadline' and solver.iterations == 2
        for key, (regrets, sums, count) in saved.items():
            np.testing.assert_array_equal(solver.nodes[key].regrets, regrets)
            np.testing.assert_array_equal(solver.nodes[key].strategy_sum, sums)
            assert solver.nodes[key].sweeps == count
        assert solver.validate_root_learning(root_blueprint(solver), 2)
    finally:
        solver.close()


def test_public_root_strategy_does_not_depend_on_placeholder_private_cards():
    first = make()
    second = make(state=position(holes=((36, 37), (40, 41))))
    try:
        first.advance(3)
        second.advance(3)
        assert first.root_context == second.root_context
        assert first.nodes.keys() == second.nodes.keys()
        np.testing.assert_array_equal(first.root_policy(), second.root_policy())
    finally:
        first.close()
        second.close()


def test_limits_fail_closed_before_deploying_any_partial_root():
    with pytest.raises(RangeSearchLimit, match='max_nodes'):
        make(max_nodes=1)
    with pytest.raises(RangeSearchLimit, match='max_memory_bytes'):
        make(max_memory_bytes=1)
    with pytest.raises(SearchBudgetExpired):
        make(deadline=time.monotonic() - 1)
    with pytest.raises(ValueError, match='48-card'):
        make(2, batch_size=1)


def test_full_root_native_matches_independent_reference_and_cancellation_contract():
    report = verify_backend()
    assert report['status'] == 'VERIFIED'
    assert {row['street'] for row in report['fixtures']} == {2, 3}
    assert all(row['max_learning_error'] < 3e-9 for row in report['fixtures'])
    assert all(row['atomic_cancellation_verified'] for row in report['fixtures'])
