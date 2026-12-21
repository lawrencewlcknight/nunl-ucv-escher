"""Complete capped-menu construction and all-node native publication checks."""
from dataclasses import replace
import time

import numpy as np
import pytest

from hunl_escher.expanded_tree_range_search import ExpandedTreeRangeSearch, intended_actions, verify_backend
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, public_context
from hunl_escher.range_search import RangeSearchLimit
from hunl_escher.search_cfr import SearchBudgetExpired


class Prior:
    def action_probabilities_from_view(self, view):
        actions = [a for a, legal in enumerate(view.legal_mask) if legal]
        weights = np.asarray([a + 1. for a in actions])
        return dict(zip(actions, weights / weights.sum()))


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
    kwargs.setdefault('average_delay', 0)
    kwargs.setdefault('max_raises', 1)
    kwargs.setdefault('batch_size', 48 if street == 2 else 1)
    return ExpandedTreeRangeSearch(state.get_game(), state, reach, BlueprintOracle(Prior(), 50000), **kwargs)


def root_blueprint(solver):
    return {int(index): dict(zip(solver.actions, solver.root.default[index]))
            for index in np.flatnonzero(solver.kernels[solver.board].valid)}


@pytest.mark.parametrize('street', [2, 3])
def test_all_players_future_nodes_expand_until_original_aggressive_action_cap(street):
    state = position(street)
    solver = make(street, state=state, max_raises=2)
    try:
        view = state.decision_view()
        # Checking gives the other seat its own complete menu at depth one.
        checked = state.child(view.action_menu.index('check_call'))
        other = checked.decision_view()
        node = solver.nodes[public_context(other)]
        assert node.player != solver.root.player
        assert node.actions == tuple(a for a, legal in enumerate(other.legal_mask) if legal)
        assert set(node.expanded_added_actions) == {other.action_menu.index('min_raise'), other.action_menu.index('double_pot')}
        assert set(node.children) == set(node.actions)
        # After two aggressive actions, the same explicit cap still applies.
        raised = state.child(view.action_menu.index('min_raise'))
        raised.apply_action(raised.decision_view().action_menu.index('min_raise'))
        capped_view = raised.decision_view()
        capped = solver.nodes[public_context(capped_view)]
        assert capped.expanded_cap_boundary and capped.expanded_raises == 2
        assert all(capped_view.native_actions[a] in (0, 1) for a in capped.actions)
        assert any(legal and capped_view.native_actions[a] >= 2
                   for a, legal in enumerate(capped_view.legal_mask))
    finally:
        solver.close()


def test_future_river_menu_resets_aggressive_cap_and_preserves_uniform_initialization():
    solver = make(2)
    try:
        solver.advance(1)
        rivers = [node for node in solver.nodes.values() if len(node.board) == 5 and node.expanded_raises == 0]
        assert rivers and any(node.expanded_added_actions for node in rivers)
        assert {node.player for node in rivers} == {0, 1}
        for node in rivers:
            valid = solver.kernels[node.board].valid
            np.testing.assert_allclose(node.default[valid], 1 / len(node.actions), atol=1e-15, rtol=0)
        assert solver.validate_tree_learning(root_blueprint(solver), 1)
        d = solver.diagnostics()
        assert d['expanded_tree_complete_action_coverage']
        assert d['expanded_tree_learning_coverage_valid']
        assert d['expanded_tree_registered_public_plans'] == 48
        assert d['expanded_tree_added_future_action_columns'] > 0
        assert d['expanded_tree_cap_boundary_nodes'] > 0
        assert d['expanded_tree_covered_decision_nodes'] == len(solver.nodes)
        assert d['expanded_tree_covered_hand_rows'] > 1128
        assert d['expanded_tree_covered_action_cells'] > d['expanded_tree_covered_hand_rows']
    finally:
        solver.close()


def test_canonical_aliases_and_short_stack_all_in_remain_single_actions():
    state = position()
    view = state.decision_view()
    assert view.legal_mask[2] and not view.legal_mask[3]
    actions = intended_actions(view, 0, 2)
    assert len(actions) == len(set(view.native_actions[a] for a in actions))
    native = list(view.native_actions)
    native[actions[-1]] = native[actions[-2]]
    with pytest.raises(RangeSearchLimit, match='distinct legal'):
        intended_actions(replace(view, native_actions=tuple(native)), 0, 2)
    state.apply_native_action(19000)
    short = state.decision_view()
    assert tuple(short.action_menu[a] for a in intended_actions(short, 0, 2)) == ('fold', 'check_call', 'all_in')


@pytest.mark.parametrize('corruption', ['future_child', 'future_actions', 'future_shape', 'future_updates',
                                      'native_table', 'root_hand', 'root_action'])
def test_missing_future_or_root_coverage_cannot_be_deployed(corruption):
    solver = make()
    try:
        solver.advance(2)
        rows = root_blueprint(solver)
        node = next(node for node in solver.nodes.values() if node is not solver.root)
        if corruption == 'future_child':
            node.children.pop(node.actions[0])
        elif corruption == 'future_actions':
            node.actions = node.actions[:-1]
        elif corruption == 'future_shape':
            node.strategy_sum = node.strategy_sum[:-1]
        elif corruption == 'future_updates':
            node.sweeps -= 1
        elif corruption == 'native_table':
            solver._native_ids.pop(node.context)
        elif corruption == 'root_hand':
            rows.pop(next(iter(rows)))
        else:
            rows[next(iter(rows))].pop(solver.actions[-1])
        with pytest.raises(RangeSearchLimit, match='Incomplete'):
            solver.validate_tree_learning(rows, 2)
    finally:
        solver.close()


@pytest.mark.parametrize('corruption', ['chance_branch', 'public_plan', 'card_updates'])
def test_all_48_future_rivers_must_be_constructed_and_updated(corruption):
    solver = make(2)
    try:
        solver.advance(1)
        if corruption == 'chance_branch':
            chance = solver._expanded_chance_nodes[0]
            chance.children.pop(next(iter(chance.children)))
        elif corruption == 'public_plan':
            solver._native_plans.pop()
        else:
            solver.board_counts[next(iter(solver.board_counts))] = 0
        with pytest.raises(RangeSearchLimit, match='Incomplete'):
            solver.validate_tree_learning(root_blueprint(solver), 1)
    finally:
        solver.close()


@pytest.mark.parametrize('street', [2, 3])
def test_atomic_abort_preserves_every_expanded_information_set(street):
    solver = make(street)
    try:
        solver.advance(2)
        before = {key: (n.regrets.copy(), n.strategy_sum.copy(), n.sweeps) for key, n in solver.nodes.items()}
        solver._abort_after_card = 48
        result = solver.advance(1)
        assert result['stopped_reason'] == 'deadline' and solver.iterations == 2
        for key, (regrets, sums, count) in before.items():
            node = solver.nodes[key]
            np.testing.assert_array_equal(node.regrets, regrets)
            np.testing.assert_array_equal(node.strategy_sum, sums)
            assert node.sweeps == count
        assert solver.validate_tree_learning(root_blueprint(solver), 2)
    finally:
        solver.close()


def test_counterfactual_all_hand_updates_include_zero_own_reach_and_hidden_cards_are_unused():
    reach = np.zeros((2, len(HANDS)))
    reach[0, HANDS.index((40, 41))] = 1.
    reach[1, HANDS.index((44, 45))] = .6
    reach[1, HANDS.index((48, 49))] = .4
    first, second = make(reach=reach), make(reach=reach, state=position(holes=((36, 37), (40, 41))))
    try:
        first.advance(3)
        second.advance(3)
        np.testing.assert_array_equal(first.root_policy(), second.root_policy())
        valid = first.kernels[first.board].valid
        zero = valid & (first.reach[first.root.player] == 0)
        assert zero.any() and np.count_nonzero(first.root.regrets[zero]) > 0
        for action in first.root.expanded_added_actions:
            assert np.count_nonzero(first.root.regrets[zero, first.actions.index(action)]) > 0
        assert first.validate_tree_learning(root_blueprint(first), 3)
    finally:
        first.close()
        second.close()


def test_limits_stop_without_trimming_tree_or_publishing_partial_update():
    with pytest.raises(RangeSearchLimit, match='max_nodes'):
        make(max_nodes=1)
    with pytest.raises(RangeSearchLimit, match='max_memory_bytes'):
        make(max_memory_bytes=1)
    with pytest.raises(SearchBudgetExpired):
        make(deadline=time.monotonic()-1)
    with pytest.raises(ValueError, match='48-card'):
        make(2, batch_size=1)
    solver = make(2)
    try:
        solver.max_nodes = solver.node_count+2
        result = solver.advance(1)
        assert result['stopped_reason'] == 'structural_limit' and solver.iterations == 0
        assert not result['expanded_tree_learning_coverage_valid']
        with pytest.raises(RangeSearchLimit, match='Incomplete'):
            solver.validate_tree_learning(root_blueprint(solver), 0)
    finally:
        solver.close()


def test_native_expanded_tree_matches_independent_reference():
    report = verify_backend()
    assert report['status'] == 'VERIFIED'
    assert {fixture['street'] for fixture in report['fixtures']} == {2, 3}
    assert all(row['max_learning_error'] < 3e-9 for row in report['fixtures'])
    assert all(row['atomic_cancellation_verified'] and row['intended_tree_coverage_verified'] for row in report['fixtures'])
