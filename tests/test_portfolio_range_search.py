"""Independent hidden-matrix and public-tree checks for early full-range CFR."""
import time

import numpy as np
import pytest

from hunl_escher.continuation_portfolio import Boundary, compatible_contract
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, public_context
from hunl_escher.portfolio_range_search import BlockerKernel, PortfolioRangeSearch
from hunl_escher.range_search import RangeSearchLimit
from hunl_escher.search_cfr import SearchBudgetExpired


BOARD = (12, 17, 22)


class Uniform:
    def action_probabilities_from_view(self, view):
        legal = [a for a, flag in enumerate(view.legal_mask) if flag]
        return {a: 1. / len(legal) for a in legal}


class MatrixPayoff:
    """A literal independent matrix game, identical at each private deal."""
    def __init__(self, matrix=((3., -1.), (-1., 1.))):
        self.matrix = np.asarray(matrix)
        self.boundaries = []

    def factors(self, boundary):
        self.boundaries.append(boundary)
        matrix = self.matrix
        return (np.tile(matrix, (len(HANDS), 1, 1)),
                np.tile(np.eye(matrix.shape[1]), (len(HANDS), 1, 1)))


def state_at(street=1, holes=((48, 49), (0, 1))):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    if street:
        state.apply_native_action(1)
        state.apply_native_action(1)
        for card in BOARD:
            state.apply_native_action(card)
    return state


def solver(state=None, payoff=None, **kwargs):
    state = state_at() if state is None else state
    return PortfolioRangeSearch(state.get_game(), state, np.ones((2, len(HANDS))),
                                BlueprintOracle(Uniform(), 50000), payoff or MatrixPayoff(),
                                **kwargs)


def test_blocker_contract_matches_independent_dense_hand_choice_tensor():
    rng = np.random.default_rng(731)
    indices = [HAND_INDEX[h] for h in ((0, 1), (0, 8), (8, 9), (36, 37), (44, 45), (12, 13))]
    f0, f1 = rng.normal(size=(len(HANDS), 3, 5)), rng.normal(size=(len(HANDS), 2, 5))
    weights0, weights1 = np.zeros((len(HANDS), 3)), np.zeros((len(HANDS), 2))
    weights0[indices], weights1[indices] = rng.random((len(indices), 3)), rng.random((len(indices), 2))
    valid = ~np.isin(HAND_ARRAY, BOARD).any(axis=1)
    # Deliberately nonzero invalid factors/weights must never enter the value.
    for player, own, other, weights in ((0, f0, f1, weights1), (1, f1, f0, weights0)):
        actual = compatible_contract(own, other, weights, BOARD, player=player)
        for i in indices:
            expected = np.zeros(own.shape[1])
            for j in indices:
                if valid[i] and valid[j] and not set(HANDS[i]) & set(HANDS[j]):
                    expected += (1 if player == 0 else -1) * (own[i] @ other[j].T) @ weights[j]
            np.testing.assert_allclose(actual[i], expected, atol=1e-12)
        assert not actual[~valid].any()
    kernel = BlockerKernel(BOARD)
    mass = kernel.compatible_mass(weights0.sum(axis=1))
    for i in indices:
        expected = sum(weights0[j].sum() for j in indices
                       if valid[i] and valid[j] and not set(HANDS[i]) & set(HANDS[j]))
        assert mass[i] == pytest.approx(expected, abs=1e-13)


def test_bilateral_choices_converge_to_independent_hidden_matrix_equilibrium():
    search = solver(max_raises=0, average_delay=16, warm_start_weight=0.)
    assert len(search.boundaries) == 1
    result = search.advance(400)
    boundary = next(iter(search.boundaries))
    # Equilibrium of [[3,-1],[-1,1]] is (1/3,2/3) for BOTH hidden choices.
    for player in (0, 1):
        rows = search.continuation_at(boundary, player)
        np.testing.assert_allclose(rows[search.kernel.valid, 0], 1/3, atol=.012)
        assert not rows[~search.kernel.valid].any()
    certificate = search.certificate()
    assert certificate["search_nash_conv_bb"] < .04
    assert certificate["blueprint_nash_conv_bb"] == pytest.approx(4.)
    assert certificate["search_expected_p0_bb"] == pytest.approx(1/3, abs=.01)
    assert result["continuation_coverage"] == 1.
    assert result["continuation_hand_updates"] == 2 * 400 * 1176
    assert all(key[0] == "continuation" and len(key) == 3
               for key in search._tables if key not in search.nodes)


def test_continuation_information_sets_can_depend_on_own_private_hand():
    class HandDependentPayoff(MatrixPayoff):
        def factors(self, boundary):
            f0, f1 = super().factors(boundary)
            # For half the holdings own choice zero dominates; for the others
            # choice one dominates. Opponent has no influence on this payoff.
            values = np.where(HAND_ARRAY[:, 0] % 2 == 0, 2., -2.)
            f0 = np.stack((values, -values), axis=1)[:, :, None]
            return f0, np.ones((len(HANDS), 2, 1))
    search = solver(payoff=HandDependentPayoff(), max_raises=0,
                    average_delay=0, warm_start_weight=0.)
    search.advance(12)
    rows = search.continuation_at(search.boundary_descriptors()[0], 0)
    valid = search.kernel.valid
    assert np.all(rows[valid & (HAND_ARRAY[:, 0] % 2 == 0), 0] > .98)
    assert np.all(rows[valid & (HAND_ARRAY[:, 0] % 2 == 1), 1] > .98)


@pytest.mark.parametrize("street", [0, 1])
def test_complete_round_native_tree_cuts_before_next_public_card(street):
    search = solver(state_at(street), max_raises=2)
    seen_depths = []

    def visit(node, depth):
        if node.kind == "boundary":
            assert node.board == (() if street == 0 else BOARD)
            assert node.boundary.board_cards == node.board
            assert not node.children
            seen_depths.append(depth)
        elif node.kind == "terminal":
            assert node.folder in (0, 1)
        else:
            assert node.children
            for child in node.children.values():
                visit(child, depth + 1)

    visit(search.root, 0)
    assert max(seen_depths) > 3  # No old three-public-action cutoff.
    native_menu = tuple(a for a in state_at(street).decision_view().native_actions if a is not None)
    assert search.actions == tuple(sorted(native_menu))
    assert len(search.nodes) < 512 and len(search.boundaries) > 1
    assert all(len(b.board_cards) == (0 if street == 0 else 3) for b in search.boundary_descriptors())


def test_every_valid_hand_and_boundary_updates_even_with_sparse_root_ranges():
    state = state_at()
    reach = np.zeros((2, len(HANDS)))
    reach[0, HAND_INDEX[(0, 1)]] = 1.
    reach[1, HAND_INDEX[(8, 9)]] = 1.
    search = PortfolioRangeSearch(state.get_game(), state, reach, BlueprintOracle(Uniform(), 50000),
                                  MatrixPayoff(), max_raises=1, average_delay=2)
    before = search.root_policy()
    search.advance(2)
    np.testing.assert_array_equal(search.root_policy(), before)
    result = search.advance(2)
    assert all(t.sweeps == 4 and t.average_sweeps == 2 for t in search._tables.values())
    assert result["all_hand_updates"] == len(search._tables) * 4 * 1176
    assert result["root_hand_updates"] == 4 * 1176
    assert len(search.policies()) == len(search.nodes)


def test_live_private_cards_do_not_affect_any_strategy_or_boundary():
    first = solver(state_at(0), max_raises=1, average_delay=0, warm_start_weight=0.)
    second = solver(state_at(0, ((36, 37), (40, 41))), max_raises=1,
                    average_delay=0, warm_start_weight=0.)
    first.advance(4)
    second.advance(4)
    assert first.boundary_descriptors() == second.boundary_descriptors()
    assert set(first._tables) == set(second._tables)
    for key in first._tables:
        np.testing.assert_array_equal(first._tables[key].regrets, second._tables[key].regrets)
        np.testing.assert_array_equal(first._tables[key].strategy_sum, second._tables[key].strategy_sum)


def test_fixed_own_policy_and_observed_off_menu_raises_survive_cap():
    state = state_at(0)
    root_context = public_context(state.decision_view())
    after_raise = state.clone()
    after_raise.apply_native_action(333)
    child_context = public_context(after_raise.decision_view())
    fixed = {root_context: ((333,), np.ones((len(HANDS), 1)))}
    search = solver(state, max_raises=0, average_delay=0, fixed_policies=fixed,
                    required_actions={child_context: (700,)})
    assert 333 in search.actions
    assert 700 in search.nodes[child_context].actions
    search.advance(6)
    actions, rows = search.policy_at(root_context)
    assert np.all(rows[:, actions.index(333)] == 1.)
    assert not search.root.regrets.any()


def test_exact_fold_settlement_and_all_in_choice_independence():
    search = solver(state_at(0), max_raises=1, average_delay=0)
    fold = search.root.children[0]
    expected = -.5 * search.kernel.compatible_mass(search.reach[1])
    np.testing.assert_allclose(search._terminal(fold, 0, search.reach[1]), expected)
    all_in = [node for node in search.boundaries.values() if tuple(node.spent) == (20000, 20000)]
    assert all_in
    for node in all_in:
        for factor in node.factors:
            np.testing.assert_array_equal(factor[:, 0], factor[:, 1])


def test_timeout_and_nonfinite_sweeps_are_atomic(monkeypatch):
    search = solver(max_raises=1, average_delay=0)
    before = {key: (t.regrets.copy(), t.strategy_sum.copy()) for key, t in search._tables.items()}
    original = search._walk

    def interrupted(node, player, *args, **kwargs):
        if node is search.root and player == 1:
            raise SearchBudgetExpired()
        return original(node, player, *args, **kwargs)

    monkeypatch.setattr(search, "_walk", interrupted)
    assert search.advance(2)["stopped_reason"] == "deadline"
    assert search.iterations == 0
    for key, (regrets, average) in before.items():
        np.testing.assert_array_equal(search._tables[key].regrets, regrets)
        np.testing.assert_array_equal(search._tables[key].strategy_sum, average)

    def nonfinite(node, player, own, opponent, profile, pending):
        value = original(node, player, own, opponent, profile, pending)
        if node is search.root and player == 1:
            next(iter(pending.values()))[0][:] = np.nan
        return value

    monkeypatch.setattr(search, "_walk", nonfinite)
    assert search.advance(1)["stopped_reason"] == "nonfinite_update"
    assert search.iterations == 0
    for key, (regrets, average) in before.items():
        np.testing.assert_array_equal(search._tables[key].regrets, regrets)
        np.testing.assert_array_equal(search._tables[key].strategy_sum, average)


def test_structural_limits_and_impossible_joint_beliefs_fail_explicitly():
    with pytest.raises(RangeSearchLimit, match="max_nodes"):
        solver(max_nodes=1)
    with pytest.raises(RangeSearchLimit, match="max_table_bytes"):
        solver(max_table_bytes=10)
    with pytest.raises(SearchBudgetExpired):
        solver(deadline=time.monotonic()-1.)
    state = state_at()
    reach = np.zeros((2, len(HANDS)))
    reach[:, HAND_INDEX[(0, 1)]] = 1.
    with pytest.raises(ValueError, match="no compatible"):
        PortfolioRangeSearch(state.get_game(), state, reach, None, MatrixPayoff())


def test_policy_prior_is_a_real_regret_warm_start_and_certificate_has_own_deadline():
    state = state_at()
    context = public_context(state.decision_view())
    prior = {context: ((1,), np.ones((len(HANDS), 1)))}
    search = solver(state, max_raises=1, average_delay=0,
                    policy_prior=prior, warm_start_weight=13.)
    mass = search.kernel.compatible_mass(search.reach[1-search.root.player])
    np.testing.assert_array_equal(search.root.regrets, search.root.default * 13. * mass[:, None])
    assert search.reused_policy_nodes == 1
    search.advance(2)
    search.deadline = time.monotonic()-1.
    assert search.certificate(time.monotonic()+10.) is not None
    assert search.certificate(time.monotonic()-1.) is None


def test_warm_prior_scales_with_tiny_opponent_public_reach():
    state = state_at()
    context = public_context(state.decision_view())
    actions = tuple(a for a in state.decision_view().native_actions if a is not None)
    probabilities = np.full(len(actions), (1.-1e-8) / (len(actions)-1))
    probabilities[actions.index(1)] = 1e-8
    fixed = {context: (actions, np.tile(probabilities, (len(HANDS), 1)))}
    search = solver(state, max_raises=1, fixed_policies=fixed, warm_start_weight=15.)
    boundary = search.root.children[1].children[1]
    # Player zero's first boundary choice is behind player one's rare check.
    table = boundary.choices[0]
    root_mass = search.kernel.compatible_mass(search.reach[1])
    np.testing.assert_allclose(table.regrets.sum(axis=1), 15. * 1e-8 * root_mass, atol=1e-20)
    assert np.max(table.regrets) < 1.5e-7


def test_parallel_public_subtrees_are_bit_identical_and_executor_is_scoped():
    serial = solver(max_raises=2, average_delay=0, threads=1)
    parallel = solver(max_raises=2, average_delay=0, threads=4)
    serial.advance(5)
    parallel.advance(5)
    assert parallel._executor is None
    for key, table in serial._tables.items():
        np.testing.assert_array_equal(table.regrets, parallel._tables[key].regrets)
        np.testing.assert_array_equal(table.strategy_sum, parallel._tables[key].strategy_sum)
    before = {key: table.regrets.copy() for key, table in parallel._tables.items()}
    assert parallel.advance(3, deadline=time.monotonic()-1.)["iterations"] == 5
    assert parallel._executor is None
    for key, regrets in before.items():
        np.testing.assert_array_equal(parallel._tables[key].regrets, regrets)


@pytest.mark.parametrize("street", [0, 1])
def test_factored_blueprint_matches_complete_v5_network_including_preflop_equity(street):
    import torch
    from dataclasses import replace
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    from hunl_escher.modicum import rebuild_public
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    class Neural:
        pass
    blueprint = Neural()
    blueprint.feature_encoder = HUNLFeatureEncoder()
    blueprint.model = StructuredHUNLMLP(blueprint.feature_encoder.policy_layout, (16, 16), 7,
                                      branch_width=8)
    generator = torch.Generator().manual_seed(941)
    with torch.no_grad():
        for parameter in blueprint.model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * .3)
    blueprint.model.eval()
    blueprint._torch = torch
    try:
        state = state_at(street)
        search = PortfolioRangeSearch(state.get_game(), state, np.ones((2, len(HANDS))),
                    BlueprintOracle(blueprint, 10000), MatrixPayoff(), max_raises=1)
        indices = np.flatnonzero(search.kernel.valid)
        nodes = (search.root, next(n for n in search.nodes.values()
                                  if n.history[-1] > 0))
        for node in nodes:
            public = rebuild_public(state.get_game(), node.history, node.board,
                                    ((48, 49), (0, 1)))
            view = public.decision_view()
            actual = search._factored_blueprint(view, indices)
            chosen = indices[::23]
            expected = search.oracle.many([replace(view, hole_cards=HANDS[i]) for i in chosen])
            for position, row in zip(range(0, len(indices), 23), expected):
                for menu, value in row.items():
                    assert actual[position, menu] == pytest.approx(value, abs=3e-7)
    finally:
        torch.set_num_threads(previous_threads)
