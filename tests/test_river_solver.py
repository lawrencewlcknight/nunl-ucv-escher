"""Exact small-game oracles for the restricted river benchmark solvers."""
from dataclasses import dataclass
from itertools import product
import time

import numpy as np
import pytest

from hunl_escher.river_solver import (
    FullTreeCFR, RiverGame, RiverNode, SampledCFR,
    best_response_values, evaluate, nash_conv,
)
from hunl_escher.search_cfr import ExternalSamplingCFR


def terminal(payoff):
    return RiverNode(-1, payoff=np.asarray(payoff, dtype=float))


def bluff_game(scale=1.0):
    # Strong/weak player 0 can check (+/-1) or bet. Player 1 folds (+1)
    # or calls (+/-2). Equilibrium: strong always bets, weak bets 1/3,
    # player 1 calls 2/3; player 0's value is 1/3.
    call = RiverNode(1, {0: terminal(scale * np.ones((2, 1))),
                         1: terminal(scale * np.array([[2], [-2]]))},
                     blueprint=np.array([[.5, .5]]), key="response")
    root = RiverNode(0, {7: terminal(scale * np.array([[1], [-1]])), 3: call},
                     blueprint=np.full((2, 2), .5), key="root")
    return RiverGame(root, np.full((2, 1), .5))


def sequential_game():
    last = RiverNode(0, {5: terminal([[2, -3], [4, 1]]),
                         8: terminal([[-1, 2], [-2, 3]])},
                     blueprint=np.array([[.8, .2], [.3, .7]]), key="last")
    middle = RiverNode(1, {6: terminal([[1, -1], [2, 0]]), 9: last},
                       blueprint=np.array([[.4, .6], [.7, .3]]), key="middle")
    root = RiverNode(0, {2: terminal([[0, 1], [-1, 2]]), 4: middle},
                     blueprint=np.array([[.6, .4], [.2, .8]]), key="root")
    return RiverGame(root, np.array([[.2, 0], [.3, .5]]))


def brute_best_response(game, player):
    # Enumerate deterministic actions at each OWN information set, not deals.
    infosets = [(key, hand, len(node.children)) for key, node in game.nodes.items()
                if node.player == player for hand in range(game.joint.shape[player])]
    best = -float("inf")
    for actions in product(*(range(count) for _, _, count in infosets)):
        policies = {key: node.blueprint.copy() for key, node in game.nodes.items()}
        for (key, hand, _), action in zip(infosets, actions):
            policies[key][hand] = 0
            policies[key][hand, action] = 1
        best = max(best, evaluate(game, policies) * (1 if player == 0 else -1))
    return best


def test_values_action_order_and_known_equilibrium():
    game = bluff_game()
    assert tuple(game.root.children) == (7, 3)
    assert evaluate(game) == pytest.approx(.25)
    assert best_response_values(game) == pytest.approx((.5, 0))
    assert nash_conv(game) == pytest.approx(.5)
    equilibrium = {"root": np.array([[0, 1], [2 / 3, 1 / 3]]),
                   "response": np.array([[1 / 3, 2 / 3]])}
    assert evaluate(game, equilibrium) == pytest.approx(1 / 3)
    assert best_response_values(game, equilibrium) == pytest.approx((1 / 3, -1 / 3))
    assert nash_conv(game, equilibrium) == pytest.approx(0, abs=1e-14)


def test_best_response_integrates_hidden_cards_instead_of_choosing_per_deal():
    game = RiverGame(RiverNode(0, {0: terminal([[1, -1]]), 1: terminal([[-1, 1]])},
                              blueprint=np.array([[.5, .5]]), key="guess"),
                     np.array([[.5, .5]]))
    assert best_response_values(game) == pytest.approx((0, 0))
    # A clairvoyant maximum per joint pair would incorrectly report +1.
    assert np.sum(game.joint * np.maximum(game.root.children[0].payoff,
                                         game.root.children[1].payoff)) == 1


def test_sequential_best_responses_match_exhaustive_infoset_policies():
    game = sequential_game()
    assert best_response_values(game) == pytest.approx(tuple(brute_best_response(game, p) for p in (0, 1)))
    # Impossible pairs cannot affect expected values or best responses.
    before = evaluate(game), best_response_values(game)
    def poison(node):
        if node.player == -1:
            node.payoff[game.joint == 0] = 1e6
        else:
            for child in node.children.values():
                poison(child)
    poison(game.root)
    assert evaluate(game) == pytest.approx(before[0])
    assert best_response_values(game) == pytest.approx(before[1])


def test_utility_scaling_changes_values_but_not_full_tree_policies():
    plain, scaled = bluff_game(), bluff_game(10)
    assert evaluate(scaled) == pytest.approx(10 * evaluate(plain))
    assert best_response_values(scaled) == pytest.approx(np.array(best_response_values(plain)) * 10)
    assert nash_conv(scaled) == pytest.approx(10 * nash_conv(plain))
    a, b = FullTreeCFR(plain), FullTreeCFR(scaled)
    a.advance(100)
    b.advance(100)
    for key in a.policies():
        np.testing.assert_allclose(a.policies()[key], b.policies()[key], atol=1e-12)


def test_full_tree_first_sweep_matches_hand_calculation():
    solver = FullTreeCFR(bluff_game())
    solver.advance(1)
    np.testing.assert_allclose(solver.regrets["root"], [[-.125, .125], [-.125, .125]])
    np.testing.assert_allclose(solver.regrets["response"], [[-.25, .25]])
    np.testing.assert_allclose(solver.strategy_sum["root"], np.full((2, 2), .5))
    np.testing.assert_allclose(solver.strategy_sum["response"], [[.5, .5]])


@pytest.mark.parametrize("solver_class,iterations,tolerance", [(FullTreeCFR, 3000, .035),
                                                              (SampledCFR, 15000, .06)])
def test_both_solvers_converge_against_exact_best_responses(solver_class, iterations, tolerance):
    game = bluff_game()
    solver = solver_class(game)
    solver.advance(iterations)
    assert nash_conv(game, solver.policies()) < tolerance
    assert evaluate(game, solver.policies()) == pytest.approx(1 / 3, abs=tolerance)
    assert solver.diagnostics()["iterations"] == iterations


@pytest.mark.parametrize("solver_class", [FullTreeCFR, SampledCFR])
def test_resuming_and_expired_deadlines_preserve_completed_sweeps(solver_class):
    game = sequential_game()
    once, resumed = solver_class(game), solver_class(game)
    once.advance(60)
    resumed.advance(23)
    resumed.advance(37)
    for key in once.policies():
        np.testing.assert_array_equal(once.policies()[key], resumed.policies()[key])
    before = resumed.policies()
    resumed.advance(10, deadline=time.monotonic() - 1)
    assert resumed.diagnostics()["iterations"] == 60
    assert resumed.diagnostics()["stopped_reason"] == "time_limit"
    for key in before:
        np.testing.assert_array_equal(before[key], resumed.policies()[key])


def test_sampled_seed_reproducibility_and_blocker_support():
    game = sequential_game()
    a, b = SampledCFR(game, seed=27), SampledCFR(game, seed=27)
    for _ in range(100):
        state, weight = a.solver.root_sampler(a.solver.rng, 0)
        assert game.joint[state.hands] > 0
        assert weight == 1
    # Both start the actual reproducibility test from the same fresh seed.
    a = SampledCFR(game, seed=27)
    a.advance(80)
    b.advance(80)
    for key in a.policies():
        np.testing.assert_array_equal(a.policies()[key], b.policies()[key])
    assert a.diagnostics()["infosets_total"] == 6
    assert a.diagnostics()["infosets_with_regret"] > 0


@dataclass(frozen=True)
class AverageOnlyNode:
    key: str
    selected: int | None = None
    def is_terminal(self): return self.selected is not None
    def is_chance_node(self): return False
    def current_player(self): return 1
    def legal_actions(self): return [0, 1]
    def information_state_string(self, player): return self.key
    def child(self, action): return AverageOnlyNode(self.key, action)
    def returns(self): return (0., 0.)


@pytest.mark.parametrize("preserve,expected", [(False, [.7, .3]), (True, [.9, .1])])
def test_opt_in_preserves_blueprint_across_average_only_visits(preserve, expected):
    solver = ExternalSamplingCFR(
        lambda rng, traverser: (AverageOnlyNode("A" if traverser == 0 else "B"), 1),
        default_policy=lambda state: {0: .9, 1: .1},
        preserve_default_until_regret_update=preserve)
    solver.solve(2)
    assert solver.nodes["A"].regret_updates == 0
    assert solver.nodes["A"].average_updates == 2
    assert list(solver.strategy("A", [0, 1]).values()) == pytest.approx(expected)
    assert list(solver.current_strategy("A", [0, 1]).values()) == pytest.approx([.9, .1] if preserve else [.5, .5])
    # B has had genuine regret updates, so even the opt-in resumes normal RM.
    assert solver.nodes["B"].regret_updates == 2
    assert solver.current_strategy("B", [0, 1]) == {0: .5, 1: .5}


def test_validation_rejects_invalid_distributions_and_shared_public_nodes():
    with pytest.raises(ValueError, match="normalized"):
        RiverGame(terminal([[1]]), np.array([[2.]]))
    shared = terminal([[1]])
    with pytest.raises(ValueError, match="tree"):
        RiverGame(RiverNode(0, {0: shared, 1: shared}, blueprint=np.array([[.5, .5]]), key="x"),
                  np.ones((1, 1)))
    with pytest.raises(ValueError, match="policy"):
        evaluate(bluff_game(), {"root": np.zeros((2, 2))})
