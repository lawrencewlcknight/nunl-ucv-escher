"""Preflop horizon, exact private representation and independent certificates."""
from dataclasses import replace
import time

import numpy as np
import pytest

from hunl_escher.advanced_search import hand_buckets
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, BlueprintOracle
from hunl_escher.preflop_rollouts import build_tree, PreflopContinuations, shutdown_worker_pools
from hunl_escher.preflop_validation import (
    fixed_position, independent_scalar_payoffs, verify_native_preflop_choices,
    verify_preflop_continuations,
)


class Prior:
    def action_probabilities_from_view(self, view):
        assert len(view.hole_cards) == 2 and not view.board_cards or len(view.board_cards) in (3, 4, 5)
        values = {a: (7. if a == 1 else 1.) for a, legal in enumerate(view.legal_mask) if legal}
        mass = sum(values.values())
        return {a: value / mass for a, value in values.items()}


def tree_for(state):
    labels = hand_buckets(())
    reach = np.ones((2, len(HANDS)))
    view = state.decision_view()
    oracle = BlueprintOracle(Prior(), 100000)
    prior = {i: Prior().action_probabilities_from_view(replace(view, hole_cards=hand))
             for i, hand in enumerate(HANDS)}
    tree = build_tree(state, oracle, reach, labels, prior, deadline=time.monotonic() + 30.)
    return tree, oracle, prior


def test_preflop_tree_preserves_whole_round_and_exact_169_private_classes():
    state = fixed_position(load_hunl_game())
    tree, _, _ = tree_for(state)
    assert len(tree.labels) == 1326 and set(tree.labels) == set(range(169))
    assert tree.nodes[0]['player'] == state.current_player()
    assert len(tree.priors) == sum(node['kind'] == 'decision' for node in tree.nodes)
    assert tree.response_nodes
    assert {node['kind'] for node in tree.nodes} == {'decision', 'boundary', 'terminal', 'rollout'}
    for index, node in enumerate(tree.nodes):
        if node['kind'] in ('boundary', 'rollout'):
            child = state.clone()
            for action in tree.boundaries[node['boundary']]:
                child.apply_action(action)
            assert child.is_chance_node() and len(child._cards) == 4
            assert child._cards == state._cards
        elif node['kind'] == 'decision':
            assert tree.priors[index].shape == (169, len(node['actions']))
            np.testing.assert_allclose(tree.priors[index].sum(axis=1), 1.)
    # Rank/suited labels never replace the actual cards used for rollouts.
    paired_class_sizes = np.bincount(tree.labels)[:13]
    assert np.array_equal(paired_class_sizes, np.full(13, 6))


def test_preflop_tree_rejects_wrong_street_labels_ranges_and_deadline():
    from hunl_escher.search_cfr import SearchBudgetExpired
    state = fixed_position(load_hunl_game())
    _, oracle, prior = tree_for(state)
    args = [state, oracle, np.ones((2, len(HANDS))), hand_buckets(()), prior]
    invalid = list(args)
    invalid[3] = np.zeros(len(HANDS), dtype=int)
    with pytest.raises(ValueError, match='169'):
        build_tree(*invalid, deadline=float('inf'))
    with pytest.raises(ValueError, match='buckets'):
        build_tree(*args, buckets=128, deadline=float('inf'))
    invalid = list(args)
    invalid[2] = np.full((2, len(HANDS)), np.nan)
    with pytest.raises(ValueError, match='reaches'):
        build_tree(*invalid, deadline=float('inf'))
    with pytest.raises(SearchBudgetExpired):
        build_tree(*args, deadline=time.monotonic() - 1.)
    state.apply_action(1)
    state.apply_action(1)
    with pytest.raises(ValueError, match='preflop decision'):
        build_tree(*args, deadline=float('inf'))


def test_independent_scalar_reference_handles_raised_roots_both_choices_and_blockers():
    game = load_hunl_game()
    raise_action = game.action_menu.index('pot')
    first = fixed_position(game, actions=(raise_action,))
    second = fixed_position(game, holes=(2, 3, 44, 45), actions=(raise_action,))
    tree, oracle, _ = tree_for(first)
    boundaries = [next(node['boundary'] for node in tree.nodes if node['kind'] == kind)
                  for kind in ('boundary', 'rollout')]
    requests = np.asarray([[s, boundary, a, b] for s in range(2) for boundary in boundaries
                           for a in range(4) for b in range(4)], dtype=np.int64)
    evaluator = PreflopContinuations(oracle, tree, seed=31, workers=2, uncertainty_stride=1)
    try:
        expected = independent_scalar_payoffs(oracle, tree, [first, second], requests,
                                               seed=31, nonce=3)
        actual = evaluator.evaluate([first, second], requests, nonce=3)
        np.testing.assert_array_equal(actual, expected)
        assert evaluator.rollouts == len(requests) * 4
    finally:
        assert shutdown_worker_pools()


def test_native_169_class_hidden_choice_contract_and_parallel_agreement():
    assert verify_native_preflop_choices()


def test_production_certificate_covers_payoffs_private_representation_and_shutdown():
    result = verify_preflop_continuations(BlueprintOracle(Prior(), 100000), load_hunl_game())
    assert result['status'] == 'VERIFIED', result
    assert result['checks'] and all(result['checks'].values())
    assert result['records'][0]['max_abs_payoff_difference_bb'] == 0.
