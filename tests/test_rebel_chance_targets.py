"""Chance integration retains counterfactual hands outside their own reach."""
import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_INDEX
from hunl_escher.rebel_belief import PBS
from hunl_escher.rebel_training import chance_target
from hunl_escher.strategic_features import rank_cards


def boundary(board=(8, 21, 38), *, all_in=False, incompatible=False):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (0, 1, 2, 3):
        state.apply_native_action(card)
    cursor = 0
    while cursor < len(board):
        state.apply_native_action(1)
        state.apply_native_action(1)
        count = 3 if cursor == 0 else 1
        for card in board[cursor:cursor+count]:
            state.apply_native_action(card)
        cursor += count
    state.apply_native_action(20000 if all_in else 1)
    state.apply_native_action(1)
    reach = np.zeros((2, len(HANDS)))
    reach[0, HAND_INDEX[(0, 1)]] = 1.
    if incompatible:
        reach[0, HAND_INDEX[(4, 5)]] = 1.
        reach[1, HAND_INDEX[(0, 2)]] = 1.
        reach[1, HAND_INDEX[(1, 3)]] = 1.
    else:
        reach[1, HAND_INDEX[(2, 3)]] = 1.
    return game, PBS.from_state(state, reach)


@pytest.mark.parametrize('incompatible', [False, True])
def test_exact_chance_keeps_zero_own_reach_counterfactual_values(incompatible):
    game, pbs = boundary(incompatible=incompatible)
    original = pbs.reach.copy()
    queries = []

    def constant(child):
        queries.append(child)
        values = np.tile([[3.], [-3.]], (1, len(HANDS)))
        values[child.compatible_mass() <= 0] = 0.
        values.setflags(write=False)
        return values

    values, error, info = chance_target(game, pbs, constant,
                                        np.random.default_rng(11), samples=49)
    expected = np.tile([[3.], [-3.]], (1, len(HANDS)))
    expected[pbs.compatible_mass() <= 0] = 0.
    np.testing.assert_allclose(values, expected, atol=1e-13)
    np.testing.assert_array_equal(error, 0.)
    np.testing.assert_array_equal(pbs.reach, original)
    assert info['exact_chance_enumeration']
    assert values[0, HAND_INDEX[(6, 7)]] == pytest.approx(3.)

    if incompatible:
        # Card 4 leaves two positive factors with no compatible joint deal.
        # Separate inputs preserve the relevant ORIGINAL opponent for each
        # seat; replacing both factors would change the target conditionals.
        completed = [child for child in queries if child.board[-1] == 4]
        assert len(completed) == 2
        np.testing.assert_array_equal(completed[0].reach[1], original[1])
        expected_own = original[0].copy()
        expected_own[HAND_INDEX[(4, 5)]] = 0.
        expected_own /= expected_own.sum()
        np.testing.assert_array_equal(completed[1].reach[0], expected_own)
    else:
        # Card 0 removes all reached seat-0 hands but is possible for that
        # seat's zero-reach hypothetical holding (6,7).
        completed = [child for child in queries if child.board[-1] == 0]
        assert len(completed) == 1
        np.testing.assert_array_equal(completed[0].reach[1], original[1])
        assert completed[0].reach[0, HAND_INDEX[(6, 7)]] > 0.


def test_terminal_zero_joint_outcomes_match_fixed_hand_river_enumeration():
    game, pbs = boundary((8, 21, 38, 43), all_in=True)

    def forbidden(_):
        pytest.fail('An all-in river target must use terminal settlements')

    values, error, info = chance_target(game, pbs, forbidden,
                                        np.random.default_rng(12), samples=48)
    for seat, own, other in ((0, (4, 5), (2, 3)), (1, (4, 5), (0, 1))):
        remaining = [card for card in range(52)
                     if card not in (*pbs.board, *own, *other)]
        own_cards = np.asarray([(*own, *pbs.board, card) for card in remaining])
        other_cards = np.asarray([(*other, *pbs.board, card) for card in remaining])
        own_ranks = rank_cards(own_cards)[0]
        other_ranks = rank_cards(other_cards)[0]
        expected = float(np.mean(np.sign(own_ranks.astype(float)-other_ranks)*200.))
        assert values[seat, HAND_INDEX[own]] == pytest.approx(expected, abs=1e-11)
        assert pbs.reach[seat, HAND_INDEX[own]] == 0.
    np.testing.assert_array_equal(error, 0.)
    assert info['all_in'] and info['exact_chance_enumeration']
