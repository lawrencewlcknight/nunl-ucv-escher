"""Information integrity and public-range/continuation contracts."""
from dataclasses import replace
import random
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import (
    BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, JointRootSampler,
    ModicumConfig, ModicumPolicy, PublicBeliefs, SearchContext, SearchState,
    biased_continuation, continuation_key, information_key, rebuild_public,
)


class UniformBlueprint:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def initial(hands=((48, 49), (0, 1))):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (*hands[0], *hands[1]):
        state.apply_action(card)
    return game, state


def test_information_sets_hide_other_hand_but_keep_own_hand():
    game, a = initial()
    _, b = initial(((48, 49), (4, 5)))
    _, c = initial(((44, 45), (0, 1)))
    assert information_key(a.decision_view()) == information_key(b.decision_view())
    assert information_key(a.decision_view()) != information_key(c.decision_view())
    assert continuation_key(a, 1) == continuation_key(c, 1)
    assert continuation_key(a, 1) != continuation_key(b, 1)


def test_live_policy_only_reads_actor_observation():
    game, state = initial()

    class ObservationOnly:
        def decision_view(self):
            return state.decision_view()

        def __getattr__(self, name):
            raise AssertionError("Read outside permitted observation: " + name)

    cfg = ModicumConfig(iterations=2, public_depth=1, rollouts=1,
                        max_decision_seconds=30, minimum_root_visits=100)
    agent = ModicumPolicy(game, UniformBlueprint(), cfg)
    result = agent.action_probabilities(ObservationOnly())
    assert result == UniformBlueprint().action_probabilities_from_view(state.decision_view())
    assert agent.diagnostics()["fallback_decisions"] == 1


def test_preprocessing_timeout_returns_blueprint(monkeypatch):
    import hunl_escher.modicum as modicum
    ticks = iter(range(10000))
    monkeypatch.setattr(modicum.time, "monotonic", lambda: next(ticks) * .1)
    game, state = initial()
    agent = ModicumPolicy(game, UniformBlueprint(), ModicumConfig(max_decision_seconds=.001))
    result = agent.action_probabilities(state)
    assert result == UniformBlueprint().action_probabilities_from_view(state.decision_view())
    assert agent.diagnostics()["stop_preprocessing_time_limit"] == 1
    assert agent.diagnostics()["fallback_decisions"] == 1
    assert agent.oracle.deadline is None


def test_same_observation_same_policy_despite_different_actual_opponent_cards():
    game, a = initial()
    _, b = initial(((48, 49), (4, 5)))
    cfg = ModicumConfig(iterations=12, public_depth=1, rollouts=1,
                        max_decision_seconds=60, minimum_root_visits=1)
    pa = ModicumPolicy(game, UniformBlueprint(), cfg).action_probabilities(a)
    pb = ModicumPolicy(game, UniformBlueprint(), cfg).action_probabilities(b)
    assert pa == pb


def test_factor_ten_bias_is_normalised_and_keeps_zeros():
    p = {0: .2, 1: .3, 2: .5, 3: 0}
    native = (0, 1, 200, 20000)
    assert biased_continuation(p, native, 0) == p
    for choice, action in ((1, 0), (2, 1), (3, 2)):
        result = biased_continuation(p, native, choice)
        scale = 1 + 9 * p[action]
        assert result[action] == pytest.approx(10 * p[action] / scale)
        assert sum(result.values()) == pytest.approx(1)
        assert result[3] == 0


def test_range_bayes_conditions_on_actor_action_not_hero_cards():
    class RankDependent:
        def action_probabilities_from_view(self, view):
            legal = [a for a, valid in enumerate(view.legal_mask) if valid]
            call = .8 if 48 in view.hole_cards else .2
            return {a: call if a == 1 else (1 - call) / (len(legal) - 1) for a in legal}

    game, state = initial()
    state.apply_action(1)
    view = state.decision_view()
    oracle = BlueprintOracle(RankDependent(), 5000)
    beliefs = PublicBeliefs(game, oracle, 1e-6)
    _, reach = beliefs.at(view)
    assert reach[0, HAND_INDEX[(0, 48)]] / reach[0, HAND_INDEX[(0, 4)]] == pytest.approx(4, rel=1e-5)
    assert np.ptp(reach[1]) == 0
    _, other = beliefs.at(replace(view, hole_cards=(8, 9)))
    np.testing.assert_array_equal(reach, other)


def test_blockers_and_importance_weights_correct_focused_root_distribution():
    game, state = initial()
    reach = np.ones((2, len(HANDS)))
    sampler = JointRootSampler(game, state, reach, 0, (48, 49), .75)
    # Analytic proposal sum recovers the target, including the rare roots.
    np.testing.assert_allclose(sampler.proposal * (sampler.marginal / sampler.proposal),
                               sampler.marginal, atol=1e-15)
    rng = random.Random(32)
    weights, actual = [], []
    for _ in range(5000):
        sampled, weight = sampler.sample(rng)
        assert len(set(sampled._cards)) == 4
        weights.append(weight)
        actual.append(sampled._cards[:2] == (48, 49))
    assert np.mean(weights) == pytest.approx(1, abs=.06)
    assert np.mean(actual) == pytest.approx(.75, abs=.025)


def test_flop_blockers_and_public_rebuild():
    game, state = initial()
    state.apply_action(1)
    state.apply_action(1)
    for card in (12, 17, 22):
        state.apply_action(card)
    oracle = BlueprintOracle(UniformBlueprint(), 5000)
    public, reach = PublicBeliefs(game, oracle, 1e-6).at(state.decision_view())
    assert np.all(reach[:, np.isin(HAND_ARRAY, (12, 17, 22)).any(axis=1)] == 0)
    sampler = JointRootSampler(game, public, reach, 1, (0, 1), .5)
    sampled, _ = sampler.sample(random.Random(2))
    assert sampled._cards[4:] == (12, 17, 22)
    assert len(set(sampled._cards)) == 7
    assert sampled._public_history == state._public_history
    rebuilt = rebuild_public(game, state._public_history, (12, 17, 22), ((48, 49), (0, 1)))
    assert rebuilt.decision_view() == state.decision_view()


def test_leaf_is_an_opponent_information_set_before_public_chance():
    game, state = initial()
    cfg = ModicumConfig(public_depth=3, rollouts=1)
    ctx = SearchContext(BlueprintOracle(UniformBlueprint(), 500), cfg, 0, 0,
                        time.monotonic() + 30, random.Random(9))
    root = SearchState(state, ctx)
    cutoff = root.child(1).child(1)
    assert cutoff.state.is_chance_node()
    assert not cutoff.is_chance_node()
    assert cutoff.current_player() == 1
    assert cutoff.legal_actions() == (0, 1, 2, 3)
    assert cutoff.state._cards[4:] == ()
    assert cutoff.information_state_string(1) == continuation_key(cutoff.state, 1)
    leaf = cutoff.child(2)
    assert leaf.is_terminal()
    assert sum(leaf.returns()) == 0
    assert abs(leaf.returns()[0]) <= 200


def test_all_in_runout_has_no_spurious_continuation_choice():
    game, state = initial()
    state.apply_action(6)
    state.apply_action(1)
    cfg = ModicumConfig(public_depth=1, rollouts=1)
    ctx = SearchContext(BlueprintOracle(UniformBlueprint(), 500), cfg, 0, 0,
                        time.monotonic() + 30, random.Random(9))
    node = SearchState(state, ctx, depth=2)
    assert node.is_chance_node()
    assert node.current_player() == -1


@pytest.mark.parametrize("kwargs", [{"focus_probability": 1}, {"public_depth": 0},
                                  {"max_decision_seconds": float("nan")}, {"range_floor": 0}])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        ModicumConfig(**kwargs)
