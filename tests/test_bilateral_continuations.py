"""The two continuation choices form a simultaneous imperfect-information game."""
from dataclasses import replace
import random
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import (
    BlueprintOracle, ModicumConfig, ModicumPolicy, SearchContext, SearchState,
    continuation_key,
)
from hunl_escher.search_cfr import ExternalSamplingCFR


class UniformBlueprint:
    def action_probabilities_from_view(self, view):
        legal = [a for a, flag in enumerate(view.legal_mask) if flag]
        return {a: 1 / len(legal) for a in legal}


def poker_state(hands=((48, 49), (0, 1))):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (*hands[0], *hands[1]):
        state.apply_action(card)
    return game, state


def context(hero=0, mode="both"):
    return SearchContext(BlueprintOracle(UniformBlueprint(), 500),
                         ModicumConfig(public_depth=1, rollouts=1,
                                       continuation_players=mode),
                         hero, 0, time.monotonic() + 120, random.Random(9))


def test_continuation_mode_is_explicit_and_legacy_is_default():
    assert ModicumConfig().continuation_players == "opponent"
    assert ModicumConfig(continuation_players="both").continuation_players == "both"
    for mode in (None, "hero", "Both", 2):
        with pytest.raises(ValueError, match="continuation_players"):
            ModicumConfig(continuation_players=mode)


@pytest.mark.parametrize("hero", [0, 1])
def test_both_choices_are_hidden_and_do_not_advance_public_state(hero):
    _, state = poker_state()
    ctx = context(hero)
    root = SearchState(state, ctx, depth=1)
    assert root.current_player() == 0
    assert root.legal_actions() == (0, 1, 2, 3)
    assert not root.is_chance_node()
    children = [root.child(choice) for choice in range(4)]
    assert ctx.rollout_count == 0
    assert len({child.information_state_string(1) for child in children}) == 1
    assert children[0].information_state_string(1) == continuation_key(state, 1)
    for child in children:
        assert child.current_player() == 1
        assert child.legal_actions() == (0, 1, 2, 3)
        assert not child.is_terminal()
        assert not child.is_chance_node()
        assert child.state is state
        assert child.state._public_history == state._public_history
        assert child.state._cards == state._cards


@pytest.mark.parametrize("player", [0, 1])
def test_each_chooser_observes_own_hand_only(player):
    worlds = [poker_state(hands)[1] for hands in (
        ((48, 49), (0, 1)), ((48, 49), (4, 5)), ((44, 45), (0, 1)))]
    nodes = [SearchState(state, context(), depth=1) for state in worlds]
    if player == 1:
        # Differing first choices must also remain hidden from player 1.
        nodes = [node.child(choice) for node, choice in zip(nodes, (0, 1, 3))]
    keys = [node.information_state_string(player) for node in nodes]
    unchanged_other = 1 if player == 0 else 2
    changed_own = 2 if player == 0 else 1
    assert keys[0] == keys[unchanged_other]
    assert keys[0] != keys[changed_own]


@pytest.mark.parametrize("hero", [0, 1])
def test_gadget_evaluates_exactly_after_both_choices_and_preserves_seat_signs(hero):
    _, state = poker_state()
    ctx = context(hero)
    calls = []

    def evaluate(world, choices):
        assert world is state
        calls.append(choices)
        value = 4 * choices[0] - choices[1]
        return value, -value

    ctx.rollout_value = evaluate
    root = SearchState(state, ctx, depth=1)
    for first in range(4):
        second_node = root.child(first)
        for second in range(4):
            before = len(calls)
            terminal = second_node.child(second)
            assert calls[-1] == (first, second)
            assert len(calls) == before + 1
            assert terminal.is_terminal()
            assert terminal.current_player() == -2
            assert terminal.returns() == (4 * first - second, second - 4 * first)
    assert len(calls) == 16


@pytest.mark.parametrize("hero", [0, 1])
def test_rollouts_use_each_seats_chosen_policy_not_searcher_perspective(hero):
    # A deterministic two-decision stand-in isolates rollout policy routing
    # from chance variance, showdown rules, and the tabular solver.
    class RolloutState:
        def __init__(self, actions=()):
            self.actions = actions

        def clone(self):
            return RolloutState(self.actions)

        def is_terminal(self):
            return len(self.actions) == 2

        def is_chance_node(self):
            return False

        def decision_view(self):
            return SimpleNamespace(actor=len(self.actions), native_actions=(0, 1, 200))

        def apply_action(self, action):
            self.actions += (action,)

        def returns(self):
            value = 100 * (10 * self.actions[0] + self.actions[1])
            return value, -value

    ctx = context(hero)
    ctx.oracle = SimpleNamespace(probabilities=lambda view: {0: .1, 1: .2, 2: .7})
    ctx.rng = SimpleNamespace(random=lambda: .4)
    # Uniform .4 draws select fold under fold_x10 and call under call_x10.
    assert ctx.rollout_value(RolloutState(), (1, 2)) == (1, -1)
    assert ctx.rollout_value(RolloutState(), (2, 1)) == (10, -10)
    assert ctx.rollout_value(RolloutState(), (0, 3)) == (22, -22)
    # An integer continues to bias the opponent only, exactly as before.
    expected = (20, -20) if hero == 0 else (2, -2)
    assert ctx.rollout_value(RolloutState(), 1) == expected
    assert ctx.rollout_count == 4


@pytest.mark.parametrize("hero", [0, 1])
def test_mccfr_solves_hidden_continuation_matrix_as_simultaneous_game(hero):
    # The leading 2x2 game has equilibrium row=(5/8,3/8), col=(1/2,1/2),
    # value=1/2. Remaining actions are strictly dominated. If player 1 can
    # observe player 0's choice, the value instead becomes -1.
    payoff = np.asarray([[2, -1, 4, 5], [-2, 3, 5, 4],
                         [-4, -4, 0, 0], [-5, -5, -1, -1]], dtype=float)
    _, state = poker_state()
    ctx = context(hero)
    ctx.check_budget = lambda: None

    def evaluate(world, choices):
        value = payoff[choices]
        return value, -value

    ctx.rollout_value = evaluate
    root = SearchState(state, ctx, depth=1)
    solver = ExternalSamplingCFR(lambda rng, traverser: (root, 1), seed=7301)
    result = solver.solve(20000)
    assert result.iterations_completed == 20000
    assert result.infosets == 2
    p = np.asarray(list(solver.strategy(root.information_state_string(0), range(4)).values()))
    q = np.asarray(list(solver.strategy(root.child(0).information_state_string(1), range(4)).values()))
    assert p[:2] == pytest.approx((5 / 8, 3 / 8), abs=.025)
    assert q[:2] == pytest.approx((.5, .5), abs=.025)
    assert p[2:].sum() < .005
    assert q[2:].sum() < .005
    assert p @ payoff @ q == pytest.approx(.5, abs=.02)
    assert max(payoff @ q) - min(p @ payoff) < .1


def test_bilateral_live_search_cannot_observe_real_opponent_cards():
    game, a = poker_state()
    _, b = poker_state(((48, 49), (4, 5)))
    cfg = ModicumConfig(iterations=8, public_depth=1, rollouts=1,
                        max_decision_seconds=60, minimum_root_visits=1,
                        continuation_players="both")

    class ObservationOnly:
        def __init__(self, state):
            self.view = state.decision_view()

        def decision_view(self):
            return self.view

        def __getattr__(self, name):
            raise AssertionError("Read outside permitted observation: " + name)

    aa, bb = [ModicumPolicy(game, UniformBlueprint(), cfg) for _ in range(2)]
    assert aa.action_probabilities(ObservationOnly(a)) == bb.action_probabilities(ObservationOnly(b))
    assert aa.diagnostics()["searched_decisions"] == 1
    assert aa.diagnostics()["completed_iterations"] == cfg.iterations


@pytest.mark.parametrize("mode", ["opponent", "both"])
def test_all_in_runouts_skip_either_continuation_gadget(mode):
    _, state = poker_state()
    state.apply_action(6)
    state.apply_action(1)
    node = SearchState(state, context(mode=mode), depth=2)
    assert node.is_chance_node()
    assert node.current_player() == -1


def test_bilateral_choices_precede_future_public_cards():
    _, state = poker_state()
    ctx = context()
    ctx.config = replace(ctx.config, public_depth=3)
    root = SearchState(state, ctx)
    cutoff = root.child(1).child(1)
    assert cutoff.state.is_chance_node()
    assert cutoff.state._cards[4:] == ()
    assert not cutoff.is_chance_node()
    assert cutoff.current_player() == 0
    second = cutoff.child(0)
    assert second.current_player() == 1
    assert second.state._cards[4:] == ()
    assert not second.is_chance_node()
