"""Exact frozen policy routing and unchanged completed-round deployment weights."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.sweep_slumbot_policy import make_search_policy, backend_module
from hunl_escher.sweep_slumbot_config import search_configuration
from hunl_escher.game import load_hunl_game
from hunl_escher.combined_search import CombinedSearchPolicy
from hunl_escher.river_sweep_search import RiverSweepSearchPolicy
from hunl_escher import combined_range_search, river_sweep_range_search
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source


@pytest.mark.parametrize('variant,policy_class,backend', [
    ('combined', CombinedSearchPolicy, combined_range_search),
    ('river_sweep', RiverSweepSearchPolicy, river_sweep_range_search),
])
def test_exact_historical_policy_class_and_original_configuration(variant, policy_class, backend):
    agent = make_search_policy(variant, load_hunl_game(), object())
    try:
        assert type(agent) is policy_class
        assert asdict(agent.config) == search_configuration(variant)
        assert agent._make_range_search.__func__ is policy_class._make_range_search
        assert backend_module(variant) is backend
        assert not agent.config.early_search_enabled
        assert agent.config.batch_size == 48
        assert agent.config.turn_min_iterations == 64
        assert agent.config.solver_threads == 12
        assert not hasattr(agent.config, 'fixed_turn_mixture')
        assert not hasattr(agent.config, 'card_workers')
    finally:
        agent.close()


@pytest.mark.parametrize('variant', ['combined','river_sweep'])
@pytest.mark.parametrize('iterations', [64,128,448,512,1024])
def test_original_dynamic_mixture_is_preserved_for_both_variants(variant,iterations):
    agent = make_search_policy(variant,load_hunl_game(),object())
    prior = {0:{0:.9,1:.1},1:{0:.2,1:.8}}
    learned = np.array([[.1,.9],[.8,.2]])
    solver = SimpleNamespace(root_policy=lambda:learned,actions=(0,1))
    try:
        rows,weight = agent._mixed_root_rows(solver,prior,iterations)
        assert weight == pytest.approx(iterations/(iterations+64))
        for index in prior:
            for action in prior[index]:
                assert rows[index][action] == pytest.approx((1-weight)*prior[index][action]+weight*learned[index,action])
    finally:
        agent.close()


@pytest.mark.parametrize('variant', ['parallel','card_parallel','',None])
def test_unsupported_variant_fails_before_constructing_any_policy(variant):
    with pytest.raises(ValueError):
        make_search_policy(variant,None,None)
    with pytest.raises(ValueError):
        backend_module(variant)


@pytest.mark.parametrize('variant', ['combined', 'river_sweep'])
@pytest.mark.parametrize('elapsed', [60., 60.25, 74.99])
def test_exact_policy_adapter_commits_p368_on_expired_search(
        policy, monkeypatch, variant, elapsed):
    from hunl_escher import advanced_slumbot, sweep_slumbot_policy
    from hunl_escher.modicum import public_context
    from test_advanced_search import position

    monkeypatch.setattr(sweep_slumbot_policy, 'verify_tested_sources', lambda variant: None)
    agent = sweep_slumbot_policy.SweepSearchAgent(
        variant=variant, checkpoint=policy / 'P368.pkl')
    view = position(3).decision_view()
    expected = agent.policy.blueprint.action_probabilities_from_view(view)
    clock, sampled, records = [0.], [], []
    monkeypatch.setattr(advanced_slumbot.time, 'monotonic', lambda: clock[0])

    def late_search(view, public, reach, blueprint, deadline):
        assert deadline == 60.
        clock[0] = elapsed
        return {index: {action: float(action == 1) for action in prior}
                for index, prior in blueprint.items()}, True

    def sample(indices, *, p):
        sampled.append(dict(zip(indices, p)))
        return indices[0]

    monkeypatch.setattr(agent.policy, '_late', late_search)
    agent.rng = SimpleNamespace(choice=sample)
    agent.on_decision = records.append
    try:
        assert agent.choose(view) in expected
        assert sampled[0] == pytest.approx(expected)
        committed = agent.policy.beliefs.committed_policies[public_context(view)]
        assert dict(committed[tuple(sorted(view.hole_cards))]) == pytest.approx(expected)
        assert agent.policy.last_rows is None
        assert agent.diagnostics()['fallback_decisions'] == 1
        assert agent.diagnostics()['stop_finalization_time_limit'] == 1
        assert agent.decision_timing()['returned_count'] == 1
        assert agent.decision_timing()['over_limit_count'] == 0
        assert records[0]['outcome'] == 'returned'
        assert records[0]['variant'] == variant
        assert not records[0]['search_applied']
        assert records[0]['deployed_search_mixture'] == 0.
        assert not records[0]['over_limit']
        assert agent.policy.decision_deadline is None
    finally:
        agent.close()


@pytest.mark.parametrize('variant', ['combined', 'river_sweep'])
@pytest.mark.parametrize('elapsed', [75., 75.25])
def test_exact_policy_adapter_rejects_action_at_independent_stop_limit(
        policy, monkeypatch, variant, elapsed):
    from hunl_escher import advanced_slumbot, sweep_slumbot_policy

    monkeypatch.setattr(sweep_slumbot_policy, 'verify_tested_sources', lambda variant: None)
    agent = sweep_slumbot_policy.SweepSearchAgent(
        variant=variant, checkpoint=policy / 'P368.pkl')
    clock, records = [0.], []
    monkeypatch.setattr(advanced_slumbot.time, 'monotonic', lambda: clock[0])

    def slow(view):
        assert agent.policy.decision_deadline == 60.
        clock[0] = elapsed
        return {1: 1.}

    monkeypatch.setattr(agent.policy, 'action_probabilities_from_view', slow)
    agent.on_decision = records.append
    try:
        with pytest.raises(advanced_slumbot.DecisionTimeLimitExceeded):
            agent.choose(SimpleNamespace(legal_mask=(True, True), street=3))
        assert agent.policy.decision_deadline is None
        timing = agent.decision_timing()
        assert timing['count'] == timing['failed_count'] == timing['over_limit_count'] == 1
        assert timing['returned_count'] == 0
        assert timing['max_seconds'] == elapsed
        assert records[0]['outcome'] == 'decision_limit_exceeded'
        assert records[0]['variant'] == variant
        assert records[0]['over_limit']
    finally:
        agent.close()
