"""Exact public histories, card blockers, and terminal restricted river games."""
import json
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import rebuild_public
from hunl_escher.river_positions import (
    PositionBudgetExpired, PositionBuildError, RESTRICTED_ACTIONS,
    build_position, sample_position,
)


BOARD = (12, 17, 22, 27, 32)
HANDS = ((48, 49), (0, 1), (8, 9), (44, 45), (8, 48))


class Uniform:
    def action_probabilities_from_view(self, view):
        legal = [a for a, flag in enumerate(view.legal_mask) if flag]
        return {a: 1 / len(legal) for a in legal}


def river_state(holes=((48, 49), (0, 1))):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_action(card)
    cursor = 0
    while len(state._cards) < 9:
        if state.is_chance_node():
            state.apply_action(BOARD[cursor])
            cursor += 1
        else:
            state.apply_action(1)
    return state


def nodes(root):
    yield root
    for child in root.children.values():
        yield from nodes(child)


def terminal_paths(root, path=()):
    if root.player == -1:
        yield path, root
    for action, child in root.children.items():
        yield from terminal_paths(child, (*path, action))


def test_uniform_history_matches_card_only_range_and_exact_blockers():
    position = build_position(river_state(), Uniform(), hands=HANDS, max_raises=1)
    np.testing.assert_allclose(position.game.joint, position.card_only_joint)
    assert position.game.joint.sum() == pytest.approx(1)
    for i, first in enumerate(HANDS):
        for j, second in enumerate(HANDS):
            assert bool(position.game.joint[i, j]) == (not bool(set(first) & set(second)))
    assert not position.game.joint.flags.writeable
    assert not position.card_only_joint.flags.writeable
    assert position.metadata["history_actions"] == 6
    assert position.metadata["range_joint_total_variation_from_card_only"] == pytest.approx(0)
    assert all(1 <= n <= len(HANDS) for n in position.metadata["range_marginal_effective_hands"])


def test_history_uses_full_blueprint_menu_and_actor_specific_bayes_factors():
    class HandDependent(Uniform):
        def action_probabilities_from_view(self, view):
            row = super().action_probabilities_from_view(view)
            if len(view.public_history) == 4:
                probability = .8 if 48 in view.hole_cards else .2
                return {a: probability if a == 1 else (1 - probability) / (len(row) - 1)
                        for a in row}
            return row

    position = build_position(river_state(), HandDependent(), hands=HANDS, max_raises=1)
    # Same opponent holding, two disjoint possible P0 holdings: the observed
    # preflop call is four times more likely for the hand containing card 48.
    assert position.game.joint[0, 1] / position.game.joint[2, 1] == pytest.approx(4)
    # P1's action model was uniform, so its compatible holdings remain equal.
    assert position.game.joint[0, 1] / position.game.joint[0, 2] == pytest.approx(1)
    assert position.card_only_joint[0, 1] / position.card_only_joint[2, 1] == pytest.approx(1)
    assert position.metadata["range_joint_total_variation_from_card_only"] > 0


def test_public_position_does_not_depend_on_actual_private_cards():
    first = build_position(river_state(), Uniform(), hands=HANDS, max_raises=1)
    second = build_position(river_state(((36, 37), (40, 41))), Uniform(),
                            hands=HANDS, max_raises=1)
    assert first.metadata == second.metadata
    np.testing.assert_array_equal(first.game.joint, second.game.joint)
    for a, b in zip(nodes(first.game.root), nodes(second.game.root), strict=True):
        assert (a.key, a.player, tuple(a.children)) == (b.key, b.player, tuple(b.children))
        if a.player == -1:
            np.testing.assert_array_equal(a.payoff, b.payoff)
        else:
            np.testing.assert_array_equal(a.blueprint, b.blueprint)
    payload = json.dumps(first.metadata)
    assert "hole" not in payload
    assert "private_hands_per_player" in payload


def test_every_terminal_payoff_matches_native_fold_or_showdown_for_each_valid_pair():
    source = river_state()
    position = build_position(source, Uniform(), hands=HANDS, max_raises=2)
    kinds = set()
    for path, terminal in terminal_paths(position.game.root):
        for i, first in enumerate(HANDS):
            for j, second in enumerate(HANDS):
                if set(first) & set(second):
                    continue
                state = rebuild_public(source.get_game(), source.decision_view().public_history,
                                       BOARD, (first, second))
                for action in path:
                    state.apply_action(action)
                assert state.is_terminal()
                kinds.add("fold" if state._public_history[-1] == -1 else "showdown")
                assert terminal.payoff[i, j] == pytest.approx(state.returns()[0] / 100)
    assert kinds == {"fold", "showdown"}


def test_restricted_policies_renormalize_full_menu_and_stop_after_two_raises():
    class Weighted(Uniform):
        def action_probabilities_from_view(self, view):
            row = super().action_probabilities_from_view(view)
            total = sum(a + 1 for a in row)
            return {a: (a + 1) / total for a in row}

    position = build_position(river_state(), Weighted(), hands=HANDS, max_raises=2)
    menu = position.metadata["action_menu"]

    def check(node, raises=0):
        if node.player == -1:
            return
        actions = tuple(node.children)
        assert actions == tuple(sorted(actions))
        assert all(menu[action] in RESTRICTED_ACTIONS for action in actions)
        if raises == 2:
            assert set(actions) <= {0, 1}
        expected = np.asarray([a + 1 for a in actions], dtype=float)
        expected /= expected.sum()
        np.testing.assert_allclose(node.blueprint, np.tile(expected, (len(HANDS), 1)))
        for action, child in node.children.items():
            check(child, raises + (action not in (0, 1)))

    check(position.game.root)


def test_limits_fail_explicitly_without_approximating_leaves():
    with pytest.raises(PositionBuildError, match="max_nodes"):
        build_position(river_state(), Uniform(), hands=HANDS, max_nodes=1)
    with pytest.raises(PositionBudgetExpired):
        build_position(river_state(), Uniform(), hands=HANDS, deadline=time.monotonic() - 1)
    with pytest.raises(PositionBuildError, match="board-compatible"):
        build_position(river_state(), Uniform(), hands=((12, 48), (0, 1)))


def test_zero_likelihood_history_is_rejected_without_range_floor():
    class NeverCall(Uniform):
        def action_probabilities_from_view(self, view):
            row = super().action_probabilities_from_view(view)
            if len(view.public_history) == 4:
                return {a: float(a == 6) for a in row}
            return row

    with pytest.raises(PositionBuildError, match="zero blueprint probability"):
        build_position(river_state(), NeverCall(), hands=HANDS)


def test_full_domain_has_all_1081_board_compatible_holdings():
    # Restrict raises to keep this coverage test small while exercising the
    # production private-hand domain and its exact compatibility matrix.
    state = river_state()
    state.apply_action(4)
    position = build_position(state, Uniform(), max_raises=0)
    assert len(position.hands) == 1081
    assert position.game.joint.shape == (1081, 1081)
    assert position.metadata["compatible_ordered_deals"] == 1081 * 990
    assert all(not set(hand) & set(BOARD) for hand in position.hands)


def test_sampling_seed_is_position_local_and_metadata_contains_no_live_holes(monkeypatch):
    # Make root construction cheap while retaining genuine full-menu generation.
    import hunl_escher.river_positions as module

    class CallsUntilRiver(Uniform):
        def action_probabilities_from_view(self, view):
            if view.street < 3:
                return {a: float(a == 1) for a, flag in enumerate(view.legal_mask) if flag}
            return super().action_probabilities_from_view(view)

    original = module.build_position

    def small_domain(state, blueprint, **kwargs):
        board = state.decision_view().board_cards
        available = [card for card in range(52) if card not in board]
        kwargs["hands"] = (tuple(available[:2]), tuple(available[2:4]), tuple(available[4:6]))
        return original(state, blueprint, **kwargs)

    monkeypatch.setattr(module, "build_position", small_domain)
    first = sample_position(CallsUntilRiver(), seed=21, position_index=4, max_raises=1)
    other = sample_position(CallsUntilRiver(), seed=21, position_index=5, max_raises=1)
    repeated = sample_position(CallsUntilRiver(), seed=21, position_index=4, max_raises=1)
    assert first.metadata == repeated.metadata
    assert first.metadata["position_seed"] != other.metadata["position_seed"]
    assert first.metadata["attempts"] == 1
    assert "hole_cards" not in json.dumps(first.metadata)
    np.testing.assert_array_equal(first.game.joint, repeated.game.joint)
