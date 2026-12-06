"""Played strategies, rather than speculative future solves, define ranges."""
import ast
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import (
    BlueprintOracle, HAND_INDEX, ModicumConfig, ModicumPolicy, PublicBeliefs,
    information_key, public_context, rebuild_public,
)
from hunl_escher.search_cfr import SearchBudgetExpired


class UniformBlueprint:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask)
                for a, legal in enumerate(view.legal_mask) if legal}


class FakeSolver:
    """Mutable strategy rows also exercise snapshot ownership."""
    def __init__(self, *rows):
        self.policies = {information_key(view): policy for view, policy in rows}
        self.nodes = {
            key: SimpleNamespace(average_updates=1, regret_updates=1,
                                 legal_actions=tuple(policy))
            for key, policy in self.policies.items()
        }

    def strategy(self, key, legal_actions, **kwargs):
        return self.policies[key]


def initial():
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_action(card)
    return game, state


def uniform(view):
    return UniformBlueprint().action_probabilities_from_view(view)


def favour(view, action, probability):
    legal = tuple(uniform(view))
    return {a: probability if a == action else (1 - probability) / (len(legal) - 1)
            for a in legal}


def new_beliefs(game):
    return PublicBeliefs(game, BlueprintOracle(UniformBlueprint(), 5000), 1e-6)


def observed_probability(beliefs, view, action):
    return beliefs.likelihood(view, view.native_actions[action])[
        HAND_INDEX[tuple(sorted(view.hole_cards))]]


def smoothed(beliefs, view, probability):
    return (1 - beliefs.floor) * probability + beliefs.floor / sum(view.legal_mask)


def test_fallback_replaces_speculative_policy_for_every_private_hand():
    game, state = initial()
    # The second hero decision has all seven actions, matching the regression
    # where the returned all-in probability was 1/7 but range replay used 2/3.
    state.apply_action(2)
    state.apply_action(2)
    view = state.decision_view()
    other = replace(view, hole_cards=(8, 9))
    beliefs = new_beliefs(game)
    beliefs.remember(FakeSolver((view, favour(view, 6, 2 / 3)),
                               (other, favour(other, 6, .9))))
    assert observed_probability(beliefs, view, 6) == pytest.approx(
        smoothed(beliefs, view, 2 / 3))

    returned = uniform(view)
    beliefs.commit(view, returned)
    for candidate in (view, other):
        assert observed_probability(beliefs, candidate, 6) == pytest.approx(1 / 7)

    beliefs.remember(FakeSolver((view, favour(view, 6, .99)),
                               (other, favour(other, 6, .99))))
    beliefs.likelihood_cache.clear()
    for candidate in (view, other):
        assert observed_probability(beliefs, candidate, 6) == pytest.approx(1 / 7)


def test_accepted_search_uses_only_current_solver_and_exact_returned_row():
    game, state = initial()
    view = state.decision_view()
    visited = replace(view, hole_cards=(8, 9))
    unvisited = replace(view, hole_cards=(10, 11))
    beliefs = new_beliefs(game)
    beliefs.remember(FakeSolver((unvisited, favour(unvisited, 6, .95))))
    accepted = FakeSolver((view, favour(view, 6, .9)),
                          (visited, favour(visited, 6, .7)))
    returned = favour(view, 6, .6)
    beliefs.remember(accepted)
    beliefs.commit(view, returned, accepted)

    assert observed_probability(beliefs, view, 6) == pytest.approx(smoothed(beliefs, view, .6))
    assert observed_probability(beliefs, visited, 6) == pytest.approx(smoothed(beliefs, visited, .7))
    assert observed_probability(beliefs, unvisited, 6) == pytest.approx(uniform(unvisited)[6])


def test_observed_action_keeps_snapshot_even_before_any_likelihood_was_computed():
    game, state = initial()
    view = state.decision_view()
    other = replace(view, hole_cards=(8, 9))
    beliefs = new_beliefs(game)
    beliefs.remember(FakeSolver((view, favour(view, 2, .8)),
                               (other, favour(other, 2, .3))))
    state.apply_action(2)
    beliefs.observe(state.decision_view())
    assert public_context(view) in beliefs.observed_policies

    beliefs.remember(FakeSolver((view, favour(view, 2, .1)),
                               (other, favour(other, 2, .9))))
    for candidate, probability in ((view, .8), (other, .3)):
        assert observed_probability(beliefs, candidate, 2) == pytest.approx(
            smoothed(beliefs, candidate, probability))
    # Forcing a fresh calculation also protects against merely retaining a
    # cached likelihood while silently changing the underlying policy model.
    beliefs.likelihood_cache.clear()
    assert observed_probability(beliefs, view, 2) == pytest.approx(smoothed(beliefs, view, .8))


def test_policy_freezes_latest_opponent_action_before_search_can_revise_it(monkeypatch):
    game, state = initial()
    agent = ModicumPolicy(game, UniformBlueprint(), ModicumConfig(max_decision_seconds=30))
    monkeypatch.setattr(agent, "_search", lambda view, deadline, fallback: (fallback, None))
    agent.action_probabilities(state)
    state.apply_action(2)
    opponent = state.decision_view()
    agent.beliefs.remember(FakeSolver((opponent, favour(opponent, 2, .8))))
    state.apply_action(2)

    def search_after_observation(view, deadline, fallback):
        # The normal search root is just before this opponent action, so
        # beliefs.at(view, root_stop) alone would not freeze it in time.
        assert public_context(opponent) in agent.beliefs.observed_policies
        agent.beliefs.remember(FakeSolver((opponent, favour(opponent, 2, .1))))
        return fallback, None

    monkeypatch.setattr(agent, "_search", search_after_observation)
    agent.action_probabilities(state)
    agent.beliefs.likelihood_cache.clear()
    assert observed_probability(agent.beliefs, opponent, 2) == pytest.approx(
        smoothed(agent.beliefs, opponent, .8))


def test_preprocessing_timeout_commits_blueprint_for_actual_and_alternative_hands(monkeypatch):
    game, state = initial()
    view = state.decision_view()
    other = replace(view, hole_cards=(8, 9))
    agent = ModicumPolicy(game, UniformBlueprint(), ModicumConfig(max_decision_seconds=30))
    agent.beliefs.remember(FakeSolver((view, favour(view, 6, .9)),
                                    (other, favour(other, 6, .9))))

    def expire(*args):
        raise SearchBudgetExpired

    monkeypatch.setattr(agent, "_search", expire)
    returned = agent.action_probabilities(state)
    assert returned == uniform(view)
    assert agent.diagnostics()["fallback_decisions"] == 1
    assert agent.oracle.deadline is None
    for candidate in (view, other):
        assert observed_probability(agent.beliefs, candidate, 6) == pytest.approx(returned[6])


def test_current_decision_can_be_recommitted_but_observed_decision_cannot():
    game, state = initial()
    view = state.decision_view()
    beliefs = new_beliefs(game)
    beliefs.commit(view, favour(view, 2, .8))
    assert observed_probability(beliefs, view, 2) == pytest.approx(smoothed(beliefs, view, .8))
    beliefs.commit(view, favour(view, 2, .4))
    assert observed_probability(beliefs, view, 2) == pytest.approx(smoothed(beliefs, view, .4))
    state.apply_action(2)
    beliefs.observe(state.decision_view())
    with pytest.raises(ValueError):
        beliefs.commit(view, favour(view, 2, .9))
    assert observed_probability(beliefs, view, 2) == pytest.approx(smoothed(beliefs, view, .4))


def test_policy_snapshots_own_copies_of_returned_and_solver_rows():
    game, state = initial()
    view = state.decision_view()
    other = replace(view, hole_cards=(8, 9))
    returned = favour(view, 2, .8)
    solver_row = favour(other, 2, .3)
    solver = FakeSolver((other, solver_row))
    beliefs = new_beliefs(game)
    beliefs.commit(view, returned, solver)
    state.apply_action(2)
    beliefs.observe(state.decision_view())
    returned[2] = .1
    solver_row[2] = .9
    assert observed_probability(beliefs, view, 2) == pytest.approx(smoothed(beliefs, view, .8))
    assert observed_probability(beliefs, other, 2) == pytest.approx(smoothed(beliefs, other, .3))


def test_commit_and_observe_do_not_run_private_hand_blueprint_inference():
    class NoInference:
        def check_budget(self):
            pass

        def many(self, views):
            raise AssertionError("Bookkeeping must defer all-hand inference until likelihood is needed")

        def probabilities(self, view):
            raise AssertionError("Bookkeeping must not infer even the actual hand")

    game, state = initial()
    view = state.decision_view()
    beliefs = PublicBeliefs(game, NoInference(), 1e-6)
    beliefs.remember(FakeSolver((view, favour(view, 2, .8))))
    beliefs.commit(view, uniform(view))
    state.apply_action(2)
    beliefs.observe(state.decision_view())
    assert public_context(view) in beliefs.observed_policies


@pytest.mark.parametrize("continuation_players", ["opponent", "both"])
def test_real_search_future_policy_cannot_override_later_played_fallback(continuation_players):
    game, state = initial()
    agent = ModicumPolicy(game, UniformBlueprint(), ModicumConfig(
        iterations=64, public_depth=3, rollouts=1, minimum_root_visits=1,
        max_decision_seconds=60, continuation_players=continuation_players))
    agent.action_probabilities(state)
    assert agent.diagnostics()["searched_decisions"] == 1

    # Select a genuine future hero node whose solved strategy differs from
    # the blueprint, rather than injecting a synthetic remembered policy.
    candidates = []
    for key, policy in agent.beliefs.speculative_policies.items():
        actor, hole, board, history = ast.literal_eval(key)
        if actor == 0 and hole == (48, 49) and len(history) > 4:
            future = rebuild_public(game, history, board, ((48, 49), (0, 1)))
            blueprint = uniform(future.decision_view())
            action = max(blueprint, key=lambda a: abs(policy.get(a, 0) - blueprint[a]))
            difference = abs(policy.get(action, 0) - blueprint[action])
            if difference > 1e-4:
                candidates.append((difference, key, future, action))
    assert candidates, "The real solver must have explored a non-blueprint future policy"
    _, _, future, action = max(candidates, key=lambda row: (row[0], row[1]))

    agent.config = replace(agent.config, iterations=1, minimum_root_visits=100000)
    returned = agent.action_probabilities(future)
    view = future.decision_view()
    assert returned == uniform(view)
    assert agent.diagnostics()["fallback_decisions"] == 1
    assert observed_probability(agent.beliefs, view, action) == pytest.approx(
        smoothed(agent.beliefs, view, returned[action]))
