"""Independent dense checks for full-range, public-chance terminal solving."""
import copy
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, public_context
from hunl_escher.range_search import HandKernel, RangeSearch, RangeSearchLimit
from hunl_escher.river_positions import build_position
from hunl_escher.river_solver import nash_conv
from hunl_escher.search_cfr import SearchBudgetExpired
from hunl_escher.strategic_features import rank_cards


BOARD = (12, 17, 22, 27, 32)
SMALL_HANDS = ((0, 1), (0, 8), (8, 9), (36, 37), (44, 45), (48, 49))


class Uniform:
    def action_probabilities_from_view(self, view):
        legal = [a for a, flag in enumerate(view.legal_mask) if flag]
        return {a: 1 / len(legal) for a in legal}


def public_state(street=3, holes=((48, 49), (0, 1))):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    cursor = 0
    while len(state._cards) < (9 if street == 3 else 8):
        if state.is_chance_node():
            state.apply_native_action(BOARD[cursor])
            cursor += 1
        else:
            state.apply_action(1)
    return state


def solver(state=None, **kwargs):
    state = public_state() if state is None else state
    return RangeSearch(state.get_game(), state, np.ones((2, len(HANDS))),
                       BlueprintOracle(Uniform(), capacity=50000), **kwargs)


def test_blocker_and_rank_prefix_reductions_equal_independent_dense_payoffs():
    rng = np.random.default_rng(27)
    cards = np.asarray(SMALL_HANDS)
    kernel = HandKernel(BOARD, cards)
    weights = rng.random(len(cards))
    compatible = np.asarray([[not set(a) & set(b) for b in cards] for a in cards])
    np.testing.assert_allclose(kernel.compatible_mass(weights), compatible @ weights, atol=1e-14)
    ranks = rank_cards(np.column_stack((cards, np.tile(BOARD, (len(cards), 1)))))[0]
    spent = (1200, 2800)
    for player in (0, 1):
        own, other = spent[player] / 100., spent[1-player] / 100.
        payoff = np.where(ranks[:, None] > ranks[None, :], other,
                         np.where(ranks[:, None] < ranks[None, :], -own, (other-own)/2))
        np.testing.assert_allclose(kernel.showdown(weights, player=player, spent=spent),
                                   (compatible * payoff) @ weights, atol=1e-12)
    # Deliberately nonzero invalid-board rows must never contribute.
    full = HandKernel(BOARD)
    w = rng.random(len(HANDS))
    w[~full.valid] = 1000
    actual = full.showdown(w, player=0, spent=spent)
    assert np.all(actual[~full.valid] == 0)
    for index in (HAND_INDEX[(0, 1)], HAND_INDEX[(44, 45)]):
        hero = HANDS[index]
        indices = [j for j, hand in enumerate(HANDS)
                   if full.valid[j] and not set(hero) & set(hand)]
        rows = np.asarray([hero, *[HANDS[j] for j in indices]])
        scores = rank_cards(np.column_stack((rows, np.tile(BOARD, (len(rows), 1)))))[0]
        values = np.where(scores[0] > scores[1:], 28., np.where(scores[0] < scores[1:], -12., 8.))
        assert actual[index] == pytest.approx(w[indices] @ values, abs=1e-9)


def test_public_card_importance_recovers_true_44_card_expectation():
    board = BOARD[:4]
    cards = np.asarray(((0, 1), (8, 9)))
    proposals = [c for c in range(52) if c not in board]
    compatible_cards = [c for c in proposals if c not in cards]
    estimate = 0.
    exact = []
    for card in proposals:
        kernel = HandKernel((*board, card), cards)
        estimate += kernel.showdown([0., 1.], player=0, spent=(300, 300))[0] * 48/44 / 48
        if card in compatible_cards:
            ranks = rank_cards(np.column_stack((cards, np.tile((*board, card), (2, 1)))))[0]
            exact.append(float(np.sign(ranks[0] - ranks[1]) * 3))
    assert len(proposals) == 48 and len(compatible_cards) == 44
    assert estimate == pytest.approx(np.mean(exact), abs=1e-12)


def test_live_holes_do_not_influence_tree_strategy_or_turn_sampling():
    first = solver(public_state(2), max_raises=0, average_delay=0, seed=29)
    second = solver(public_state(2, holes=((36, 37), (40, 41))),
                    max_raises=0, average_delay=0, seed=29)
    first.advance(8)
    second.advance(8)
    assert first.actions == second.actions
    np.testing.assert_array_equal(first.root_policy(), second.root_policy())
    assert first.board_counts == second.board_counts
    assert set(first.nodes) == set(second.nodes)
    for key in first.nodes:
        np.testing.assert_array_equal(first.nodes[key].regrets, second.nodes[key].regrets)
    assert first.diagnostics()["root_private_hands"] == 1128
    assert first.diagnostics()["root_hand_updates"] == 8 * 1128
    assert first.diagnostics()["turn_distinct_boards"] > 1


def test_all_river_holdings_update_and_average_only_after_delay():
    search = solver(max_raises=1, average_delay=3)
    before = search.root_policy()
    search.advance(3)
    np.testing.assert_array_equal(search.root_policy(), before)
    search.advance(4)
    assert search.root.sweeps == 7
    assert search.root.average_sweeps == 4
    valid = search.kernels[BOARD].valid
    np.testing.assert_allclose(search.root_policy()[valid].sum(axis=1), 1.)
    assert np.all(search.root_policy()[~valid] == 0)
    assert all(node.sweeps == 7 for node in search.nodes.values())
    assert all(np.all(node.regrets >= 0) for node in search.nodes.values())
    assert search.diagnostics()["root_hand_updates"] == 7 * 1081


def test_signed_turn_regrets_and_sampling_resume_are_deterministic():
    first = solver(public_state(2), max_raises=1, average_delay=0, seed=44)
    second = solver(public_state(2), max_raises=1, average_delay=0, seed=44)
    first.advance(4)
    first.advance(4)
    second.advance(8)
    np.testing.assert_array_equal(first.root_policy(), second.root_policy())
    assert any((node.regrets < 0).any() for node in first.nodes.values())
    assert first.diagnostics()["solver"] == "public_chance_linear_cfr"
    assert first.diagnostics()["chance_importance"] == pytest.approx(48/44)


def test_terminal_abstraction_has_no_rollout_or_nonterminal_leaf():
    search = solver(public_state(2), max_raises=1, average_delay=0)
    search.advance(1)
    def visit(node):
        if node.kind == "terminal":
            assert node.state is None and node.spent is not None
            assert node.folder is not None or len(node.board) == 5
        if node.kind == "decision":
            assert node.children
        for child in node.children.values():
            visit(child)
    visit(search.root)


def test_deadline_discards_both_players_and_rng_state(monkeypatch):
    search = solver(max_raises=1, average_delay=0)
    before = {key: (node.regrets.copy(), node.strategy_sum.copy()) for key, node in search.nodes.items()}
    original_walk = search._walk
    root_calls = 0
    def interrupted(node, player, *args, **kwargs):
        nonlocal root_calls
        if node is search.root:
            root_calls += 1
            if root_calls == 2:
                raise SearchBudgetExpired()
        return original_walk(node, player, *args, **kwargs)
    monkeypatch.setattr(search, "_walk", interrupted)
    state_before = copy.deepcopy(search.rng.bit_generator.state)
    result = search.advance(2)
    assert result["stopped_reason"] == "deadline" and result["iterations"] == 0
    assert search.rng.bit_generator.state == state_before
    for key, (regrets, average) in before.items():
        np.testing.assert_array_equal(search.nodes[key].regrets, regrets)
        np.testing.assert_array_equal(search.nodes[key].strategy_sum, average)


def test_structural_budget_rejects_tree_instead_of_returning_fake_terminal():
    with pytest.raises(RangeSearchLimit, match="max_nodes"):
        solver(max_nodes=1)
    with pytest.raises(SearchBudgetExpired):
        solver(deadline=time.monotonic() - 1)
    turn = solver(public_state(2), max_raises=1, max_nodes=100, average_delay=0)
    result = turn.advance(100)
    assert result["stopped_reason"] == "structural_limit"
    assert result["iterations"] < 100


def test_fixed_policy_and_zero_regret_matching_preserve_initial_rows():
    state = public_state()
    context = public_context(state.decision_view())
    actions = (1, 3, 4, 6)
    rows = np.tile((.7, .2, .1, 0.), (len(HANDS), 1))
    search = solver(state, max_raises=1, average_delay=0,
                    fixed_policies={context: (actions, rows)})
    np.testing.assert_array_equal(search._matching(search.root), search.root.default)
    search.advance(12)
    np.testing.assert_allclose(search.root_policy(), search.root.default)
    assert np.all(search.root.regrets == 0)


def test_river_cfr_plus_converges_against_dense_independent_best_response():
    state = public_state()
    small = tuple(SMALL_HANDS)
    position = build_position(state, Uniform(), hands=small, max_raises=1)
    reach = np.zeros((2, len(HANDS)))
    indices = [HAND_INDEX[hand] for hand in small]
    reach[:, indices] = 1.
    search = RangeSearch(state.get_game(), state, reach, BlueprintOracle(Uniform(), capacity=50000),
                         max_raises=1, average_delay=16)
    baseline = nash_conv(position.game)
    search.advance(400)
    # Match public keys from the independent dense river-tree representation.
    rows = {}
    for node in search.nodes.values():
        key = repr((node.board, node.history))
        rows[key] = search._average(node)[indices]
    after = nash_conv(position.game, rows)
    assert after < baseline * .08
    assert after < .15


def test_interrupted_lazy_tree_build_can_resume_without_partial_nodes(monkeypatch):
    search = solver(public_state(2), max_raises=1, average_delay=0, seed=65)
    fresh = solver(public_state(2), max_raises=1, average_delay=0, seed=65)
    original = search._build
    calls = 0
    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise SearchBudgetExpired()
        return original(*args, **kwargs)
    monkeypatch.setattr(search, "_build", interrupted)
    before_nodes, before_count = set(search.nodes), search.node_count
    assert search.advance(1)["stopped_reason"] == "deadline"
    assert set(search.nodes) == before_nodes and search.node_count == before_count
    monkeypatch.setattr(search, "_build", original)
    search.advance(2)
    fresh.advance(2)
    assert set(search.nodes) == set(fresh.nodes)
    assert search.node_count == fresh.node_count
    assert search.board_counts == fresh.board_counts
    for key in search.nodes:
        np.testing.assert_array_equal(search.nodes[key].regrets, fresh.nodes[key].regrets)
        np.testing.assert_array_equal(search.nodes[key].strategy_sum, fresh.nodes[key].strategy_sum)


def test_nonfinite_complete_sweep_is_rejected_atomically(monkeypatch):
    search = solver(max_raises=1, average_delay=0)
    original = search._walk
    def invalid(node, player, own, opponent, profile, card, pending, chance=1.):
        value = original(node, player, own, opponent, profile, card, pending, chance)
        if node is search.root and pending:
            next(iter(pending.values()))[0][:] = np.nan
        return value
    monkeypatch.setattr(search, "_walk", invalid)
    assert search.advance(1)["stopped_reason"] == "nonfinite_update"
    assert search.iterations == 0
    assert all(not node.regrets.any() and not node.strategy_sum.any() for node in search.nodes.values())


def test_turn_first_sweep_matches_enumerated_private_pairs_and_native_payoffs():
    from hunl_escher.modicum import rebuild_public
    from hunl_escher.range_search import RESTRICTED_ACTIONS
    state = public_state(2)
    reach = np.zeros((2, len(HANDS)))
    indices = [HAND_INDEX[hand] for hand in SMALL_HANDS]
    reach[:, indices] = 1.
    search = RangeSearch(state.get_game(), state, reach, BlueprintOracle(Uniform(), capacity=50000),
                         max_raises=1, average_delay=0, seed=17)
    search.advance(1)
    card = next(card for card, count in search.board_counts.items() if count)
    player = state.current_player()

    def expected(current, raises, holes):
        if current.is_terminal():
            return current.returns()[player] / 100.
        if current.is_chance_node():
            if card in holes[0] or card in holes[1]:
                return 0.
            child = current.clone()
            child.apply_native_action(card)
            return 48/44 * expected(child, 0, holes)
        view = current.decision_view()
        actions = [a for a, flag in enumerate(view.legal_mask) if flag
                   and view.action_menu[a] in RESTRICTED_ACTIONS
                   and (raises < 1 or view.native_actions[a] in (0, 1))]
        return sum(expected(current.child(a), raises + (view.native_actions[a] >= 2), holes)
                   for a in actions) / len(actions)

    for hero_hand, index in zip(SMALL_HANDS, indices):
        action_values = np.zeros(len(search.actions))
        for opponent in SMALL_HANDS:
            if set(hero_hand) & set(opponent):
                continue
            holes = (hero_hand, opponent) if player == 0 else (opponent, hero_hand)
            replay = rebuild_public(state.get_game(), state._public_history, BOARD[:4], holes)
            for column, action in enumerate(search.actions):
                raises = int(replay.decision_view().native_actions[action] >= 2)
                action_values[column] += expected(replay.child(action), raises, holes) / len(SMALL_HANDS)
        np.testing.assert_allclose(search.root.regrets[index], action_values - action_values.mean(),
                                   atol=1e-11)


def test_exact_river_certificate_matches_dense_information_set_best_responses():
    from hunl_escher.river_solver import best_response_values, evaluate
    state = public_state()
    position = build_position(state, Uniform(), hands=SMALL_HANDS, max_raises=1)
    reach = np.zeros((2, len(HANDS)))
    indices = [HAND_INDEX[hand] for hand in SMALL_HANDS]
    # Unequal ranges verify joint normalization rather than a uniform mean.
    reach[0, indices] = (1., 2., 3., 1., 4., 2.)
    reach[1, indices] = (4., 1., 2., 5., 1., 3.)
    from hunl_escher.river_solver import RiverGame
    cards = np.asarray(SMALL_HANDS)
    compatible = np.asarray([[not set(a) & set(b) for b in cards] for a in cards])
    joint = compatible * reach[0, indices, None] * reach[1, indices][None, :]
    dense = RiverGame(position.game.root, joint / joint.sum())
    search = RangeSearch(state.get_game(), state, reach, BlueprintOracle(Uniform(), capacity=50000),
                         max_raises=1, average_delay=8)
    search.advance(90)
    rows = {repr((node.board, node.history)): search._average(node)[indices]
            for node in search.nodes.values()}
    certificate = search.river_certificate(deadline=time.monotonic() + 10)
    assert certificate["status"] == "complete"
    assert certificate["search_expected_p0_bb"] == pytest.approx(evaluate(dense, rows), abs=1e-10)
    np.testing.assert_allclose(certificate["search_best_response_values_bb"],
                               best_response_values(dense, rows), atol=1e-10)
    assert certificate["search_nash_conv_bb"] == pytest.approx(nash_conv(dense, rows), abs=1e-10)
    assert certificate["blueprint_expected_p0_bb"] == pytest.approx(evaluate(dense), abs=1e-10)
    np.testing.assert_allclose(certificate["blueprint_best_response_values_bb"],
                               best_response_values(dense), atol=1e-10)
    assert certificate["blueprint_nash_conv_bb"] == pytest.approx(nash_conv(dense), abs=1e-10)
    assert certificate["search_nash_conv_bb"] < certificate["blueprint_nash_conv_bb"]


def test_river_certificate_has_separate_deadline_and_never_returns_partial_result(monkeypatch):
    search = solver(max_raises=1, average_delay=0)
    search.advance(3)
    # A completed solve deadline must not consume the explicitly reserved
    # certification time; the certificate has its own absolute deadline.
    search.deadline = time.monotonic() - 1
    assert search.river_certificate(time.monotonic() + 5) is not None
    assert search.river_certificate(time.monotonic() - 1) is None
    original = search.kernels[BOARD].showdown
    def slow(*args, **kwargs):
        time.sleep(.002)
        return original(*args, **kwargs)
    monkeypatch.setattr(search.kernels[BOARD], "showdown", slow)
    assert search.river_certificate(time.monotonic() + .001) is None
    with pytest.raises(ValueError, match="river root"):
        solver(public_state(2), max_raises=0).river_certificate()


def test_valid_blueprint_with_only_excluded_raise_rejects_projection_and_falls_back():
    from hunl_escher.advanced_search import AdvancedSearchPolicy
    class MinimumRaiseOnly:
        def action_probabilities_from_view(self, view):
            action = 2 if view.legal_mask[2] else 1
            return {a: float(a == action) for a, legal in enumerate(view.legal_mask) if legal}
    state = public_state()
    blueprint = MinimumRaiseOnly()
    view = state.decision_view()
    assert view.legal_mask[2]
    assert blueprint.action_probabilities_from_view(view)[2] == 1.
    with pytest.raises(RangeSearchLimit, match="zero mass on the restricted menu"):
        RangeSearch(state.get_game(), state, np.ones((2, len(HANDS))),
                    BlueprintOracle(blueprint, capacity=50000))
    policy = AdvancedSearchPolicy(state.get_game(), blueprint)
    actual = policy.action_probabilities(state)
    assert actual == blueprint.action_probabilities_from_view(view)
    assert policy.diagnostics()["late_stop_structural_limit"] == 1
    assert policy.diagnostics()["fallback_decisions"] == 1
