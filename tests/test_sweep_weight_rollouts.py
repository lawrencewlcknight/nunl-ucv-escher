"""Public-only, paired held-out root-action scoring for sweep/weight contrasts."""
from dataclasses import replace
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_ARRAY, HAND_INDEX, rebuild_public
from hunl_escher.search_cfr import SearchBudgetExpired
from hunl_escher.sweep_weight_rollouts import (
    SweepWeightRolloutExpired, _draw_deal, _validated_reach,
    evaluate_root_actions, score_root_rows,
)


class UniformOracle:
    def many(self, views):
        return [{action: 1 / sum(view.legal_mask)
                 for action, legal in enumerate(view.legal_mask) if legal}
                for view in views]


class CallOracle:
    def many(self, views):
        return [{1: 1.} for view in views]


def position():
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27))
    while state.is_chance_node() or state.decision_view().street < 2:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    view = state.decision_view()
    reach = np.ones((2, len(HANDS)))
    reach[:, np.isin(HAND_ARRAY, view.board_cards).any(axis=1)] = 0.
    return game, view, reach


def test_joint_sampler_has_exact_blocker_distribution_and_uniform_unused_cards():
    game, view, _ = position()
    holdings = [(0, 1), (2, 3), (0, 4), (5, 6)]
    indices = [HAND_INDEX[hand] for hand in holdings]
    reach = np.zeros((2, len(HANDS)))
    reach[0, indices] = [1, 2, 3, 4]
    reach[1, indices] = [4, 3, 2, 1]
    clean, cdf = _validated_reach(view, reach)
    expected = np.outer(reach[0, indices], reach[1, indices])
    for i, first in enumerate(holdings):
        for j, second in enumerate(holdings):
            if set(first) & set(second):
                expected[i, j] = 0.
    expected /= expected.sum()
    counts = np.zeros((4, 4))
    reverse = {index: offset for offset, index in enumerate(indices)}
    rng = np.random.default_rng(42)
    for _ in range(12000):
        (first, second), deck = _draw_deal(clean, cdf, rng, view.board_cards)
        counts[reverse[first], reverse[second]] += 1
        assert len(deck) == 44 and len(set(deck)) == 44
        assert not set(deck) & set((*HANDS[first], *HANDS[second], *view.board_cards))
    np.testing.assert_allclose(counts / counts.sum(), expected, atol=.012, rtol=0)


def test_all_legal_actions_are_scored_with_batch_invariant_paired_draws():
    game, view, reach = position()
    first = evaluate_root_actions(game, view, reach, UniformOracle(), samples=8, seed=9, batch_size=1)
    second = evaluate_root_actions(game, view, reach, UniformOracle(), samples=8, seed=9, batch_size=5)
    assert first.actions == tuple(i for i, legal in enumerate(view.legal_mask) if legal)
    assert {view.action_menu[a] for a in first.actions} >= {"min_raise", "double_pot"}
    np.testing.assert_array_equal(first.hand_indices, second.hand_indices)
    np.testing.assert_array_equal(first.values_bb, second.values_bb)
    assert first.metadata["draw_sha256"] == second.metadata["draw_sha256"]
    assert first.metadata["status"] == "COMPLETE"
    assert first.metadata["trajectories"] == 8 * len(first.actions)
    assert not first.values_bb.flags.writeable


def test_original_private_cards_are_never_used_and_root_mixing_is_affine():
    game, view, reach = position()
    other = replace(view, hole_cards=(36, 37))
    first = evaluate_root_actions(game, view, reach, CallOracle(), samples=5, seed=13)
    second = evaluate_root_actions(game, other, reach, CallOracle(), samples=5, seed=13)
    np.testing.assert_array_equal(first.hand_indices, second.hand_indices)
    np.testing.assert_array_equal(first.values_bb, second.values_bb)
    assert first.metadata["draw_sha256"] == second.metadata["draw_sha256"]
    assert first.metadata["original_private_cards_used"] is False
    a = np.zeros((len(HANDS), len(first.actions)))
    b = a.copy()
    a[:, 0], b[:, -1] = 1., 1.
    for alpha in (0., .5, .875, 1.):
        np.testing.assert_allclose(score_root_rows(first, (1-alpha)*a + alpha*b),
                                   (1-alpha)*score_root_rows(first, a) + alpha*score_root_rows(first, b),
                                   atol=1e-12)


def test_forced_action_values_match_independent_native_showdowns():
    game, view, reach = position()
    panel = evaluate_root_actions(game, view, reach, CallOracle(), samples=4, seed=27)
    clean, cdf = _validated_reach(view, reach)
    for sample in range(4):
        rng = np.random.default_rng(np.random.SeedSequence([27, sample, 2026121801]))
        holdings, deck = _draw_deal(clean, cdf, rng, view.board_cards)
        for column, action in enumerate(panel.actions):
            state = rebuild_public(game, view.public_history, view.board_cards,
                                   (HANDS[holdings[0]], HANDS[holdings[1]]))
            state.apply_action(action)
            cursor = 0
            while not state.is_terminal():
                if state.is_chance_node():
                    state.apply_native_action(deck[cursor])
                    cursor += 1
                else:
                    state.apply_native_action(1)
            assert panel.values_bb[sample, column] == state.returns()[view.actor] / 100.


def test_public_card_conflicts_and_incompatible_joint_fail():
    _, view, reach = position()
    reach[0, HAND_INDEX[tuple(sorted((view.board_cards[0], 0)))]] = 1.
    with pytest.raises(ValueError, match="public-board"):
        _validated_reach(view, reach)
    reach[:] = 0.
    reach[:, HAND_INDEX[(0, 1)]] = 1.
    with pytest.raises(ValueError, match="no compatible"):
        _validated_reach(view, reach)


def test_deadline_or_incomplete_inference_never_returns_complete_panel():
    game, view, reach = position()
    with pytest.raises(SweepWeightRolloutExpired):
        evaluate_root_actions(game, view, reach, CallOracle(), samples=2, deadline=time.monotonic()-1)

    class Expiring:
        def many(self, views):
            raise SearchBudgetExpired()

    with pytest.raises(SweepWeightRolloutExpired):
        evaluate_root_actions(game, view, reach, Expiring(), samples=2)

    class Missing:
        def many(self, views):
            return []

    with pytest.raises(ValueError, match="wrong number"):
        evaluate_root_actions(game, view, reach, Missing(), samples=2)


def test_illegal_continuation_and_invalid_root_rows_fail():
    game, view, reach = position()

    class Illegal:
        def many(self, views):
            return [{99: 1.} for _ in views]

    with pytest.raises(ValueError, match="illegal"):
        evaluate_root_actions(game, view, reach, Illegal(), samples=2)
    panel = evaluate_root_actions(game, view, reach, CallOracle(), samples=2)
    with pytest.raises(ValueError, match="normalized"):
        score_root_rows(panel, np.zeros((len(HANDS), len(panel.actions))))
