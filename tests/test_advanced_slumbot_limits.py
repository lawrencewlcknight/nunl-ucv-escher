"""A longer private benchmark can reuse timing without changing the old design."""
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from hunl_escher import advanced_slumbot as advanced
from hunl_escher.modicum import public_context
from test_advanced_search import position
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source


@pytest.mark.parametrize("search,hard", [
    (0., 75.), (-1., 75.), (float("nan"), 75.), (float("inf"), 75.),
    (60., 60.), (60., 59.), (60., float("nan")), (60., float("inf")),
])
def test_invalid_limits_are_rejected_before_loading_checkpoint(search, hard):
    with pytest.raises(ValueError, match="seconds"):
        advanced.AdvancedSearchAgent(checkpoint="missing.pkl", search_seconds=search,
                                     decision_limit_seconds=hard)


def test_extended_agent_does_not_change_default_experiment(policy):
    original_design = advanced.experiment_design()
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / "P368.pkl",
                                        search_seconds=60., decision_limit_seconds=75.)
    assert agent.search_seconds == 60.
    assert agent.decision_limit_seconds == 75.
    assert asdict(agent.policy.config) == advanced.search_configuration(60.)
    assert agent.decision_timing() == advanced.empty_decision_timing(75.)
    assert advanced.experiment_design() == original_design
    assert original_design["search_config"]["max_decision_seconds"] == 30.
    assert original_design["decision_limit_seconds"] == 45.


@pytest.mark.parametrize("elapsed", [60., 60.25, 74.99])
def test_sixty_second_fallback_is_committed_and_can_continue(policy, monkeypatch, elapsed):
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / "P368.pkl",
                                        search_seconds=60., decision_limit_seconds=75.)
    view = position(3).decision_view()
    expected = agent.policy.blueprint.action_probabilities_from_view(view)
    clock, sampled, events = [0.], [], []
    monkeypatch.setattr(advanced.time, "monotonic", lambda: clock[0])

    def late_search(view, public, reach, blueprint, deadline):
        assert deadline == 60.
        clock[0] = elapsed
        return {index: {action: float(action == 1) for action in prior}
                for index, prior in blueprint.items()}, True

    def sample(indices, *, p):
        sampled.append(dict(zip(indices, p)))
        return indices[0]

    monkeypatch.setattr(agent.policy, "_late", late_search)
    agent.rng = SimpleNamespace(choice=sample)
    agent.on_decision = events.append
    assert agent.choose(view) in expected
    assert sampled[0] == pytest.approx(expected)
    committed = agent.policy.beliefs.committed_policies[public_context(view)]
    assert dict(committed[tuple(sorted(view.hole_cards))]) == pytest.approx(expected)
    assert agent.diagnostics()["fallback_decisions"] == 1
    assert agent.diagnostics()["stop_finalization_time_limit"] == 1
    assert agent.decision_timing()["limit_seconds"] == 75.
    assert agent.decision_timing()["returned_count"] == 1
    assert agent.decision_timing()["over_limit_count"] == 0
    assert events[0]["outcome"] == "returned"
    assert agent.policy.decision_deadline is None
    agent.reset_hand()
    assert agent.hand_decision_timing() == advanced.empty_decision_timing(75.)
    assert agent.decision_timing()["count"] == 1


@pytest.mark.parametrize("elapsed,rejected", [(74.999, False), (75., True), (75.25, True)])
def test_extended_rejection_boundary_is_inclusive(policy, monkeypatch, elapsed, rejected):
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / "P368.pkl",
                                        search_seconds=60., decision_limit_seconds=75.)
    clock, events = [0.], []
    monkeypatch.setattr(advanced.time, "monotonic", lambda: clock[0])

    def slow(view):
        assert agent.policy.decision_deadline == 60.
        clock[0] = elapsed
        return {1: 1.}

    monkeypatch.setattr(agent.policy, "action_probabilities_from_view", slow)
    agent.on_decision = events.append
    view = SimpleNamespace(legal_mask=(True, True), street=3)
    if rejected:
        with pytest.raises(advanced.DecisionTimeLimitExceeded, match="75-second"):
            agent.choose(view)
    else:
        assert agent.choose(view) == 1
    assert agent.policy.decision_deadline is None
    summary = agent.decision_timing()
    assert summary["over_limit_count"] == summary["failed_count"] == int(rejected)
    assert summary["returned_count"] == int(not rejected)
    assert summary["limit_seconds"] == 75.
    assert events[0]["over_limit"] == rejected


def test_benchmark_budget_remains_stricter_than_sixty_second_allowance(policy, monkeypatch):
    agent = advanced.AdvancedSearchAgent(checkpoint=policy / "P368.pkl", deadline=125.,
                                        search_seconds=60., decision_limit_seconds=75.)
    clock = [100.]
    monkeypatch.setattr(advanced.time, "monotonic", lambda: clock[0])

    def slow(view):
        assert agent.policy.decision_deadline == 125.
        clock[0] = 125.
        return {1: 1.}

    monkeypatch.setattr(agent.policy, "action_probabilities_from_view", slow)
    with pytest.raises(TimeoutError, match="wall budget"):
        agent.choose(SimpleNamespace(legal_mask=(True, True), street=3))
    assert agent.policy.decision_deadline is None
    assert agent.decision_timing()["failed_count"] == 1
    assert agent.decision_timing()["over_limit_count"] == 0
