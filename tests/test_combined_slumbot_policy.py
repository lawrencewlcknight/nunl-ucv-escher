"""Exact tested-policy identity and the external action/commitment boundary."""
from dataclasses import asdict
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from hunl_escher import advanced_slumbot as advanced
from hunl_escher import combined_slumbot_config as config
from hunl_escher.combined_slumbot_policy import CombinedSearchAgent
from hunl_escher.combined_search import CombinedSearchConfig, CombinedSearchPolicy
from hunl_escher.modicum import HAND_INDEX, public_context
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source
from test_combined_search import position, fake_backend


def test_config_matches_actually_selected_reference_twelve_thread_agent():
    expected = asdict(CombinedSearchConfig(solver_threads=12))
    assert config.search_configuration() == expected
    assert expected['max_decision_seconds'] == 60
    assert expected['late_iterations'] == 1048576
    assert expected['solver_threads'] == 12
    assert expected['batch_size'] == 48
    assert expected['turn_min_iterations'] == 64
    assert not expected['early_search_enabled']
    design = config.experiment_design()
    assert design['machine'] == 'c4-standard-48'
    assert design['machine_vcpus'] == 48
    assert design['cpu_affinity_mode'] == 'disjoint_12_vcpu_per_worker'
    assert design['total_native_threads'] == 48
    assert design['pilot_hands'] == 0
    assert design['total_hand_cap'] == 4000
    assert not design['hardware_equivalence_verified']
    assert design['throughput_gate_enabled'] is False
    assert design['reference_rate_comparison'] == 'diagnostic_only'
    assert config.verify_tested_sources()['status'] == 'VERIFIED'


def test_changed_tested_source_is_rejected(tmp_path):
    root = Path(config.__file__).parent
    for name in config.TESTED_SOURCE_HASHES:
        shutil.copyfile(root / name, tmp_path / name)
    with (tmp_path / 'combined_kernel.cpp').open('a') as handle:
        handle.write('\n// Changed after the completed experiment.\n')
    with pytest.raises(ValueError, match='combined_kernel.cpp'):
        config.verify_tested_sources(tmp_path)


@pytest.mark.parametrize('kwargs', [dict(kind='random'), dict(search_seconds=30),
    dict(search_seconds=float('nan')), dict(decision_limit_seconds=60),
    dict(decision_limit_seconds=90)])
def test_changed_agent_contract_rejected_before_loading_checkpoint(kwargs):
    with pytest.raises(ValueError):
        CombinedSearchAgent(checkpoint='absent.pkl', **kwargs)


def test_loaded_agent_keeps_exact_original_policy_and_resets_hand(policy):
    previous = advanced.experiment_design()
    agent = CombinedSearchAgent(checkpoint=policy / 'P368.pkl')
    try:
        assert type(agent.policy) is CombinedSearchPolicy
        assert asdict(agent.policy.config) == config.search_configuration()
        events = []
        agent.on_decision = events.append
        view = position(0).decision_view()
        assert view.legal_mask[agent.choose(view)]
        assert agent.policy.beliefs.committed_policies
        before = agent.policy.beliefs
        rng_before = agent.rng.bit_generator.state
        agent.reset_hand()
        assert agent.policy.beliefs is not before
        assert not agent.policy.beliefs.committed_policies
        assert agent.rng.bit_generator.state == rng_before
        assert agent.hand_decision_timing()['count'] == 0
        assert agent.decision_timing()['count'] == 1
        assert events[0]['cpu_seconds'] >= 0
        assert events[0]['effective_cores'] >= 0
        assert advanced.experiment_design() == previous
    finally:
        agent.close()


@pytest.mark.parametrize('elapsed', [60., 60.25, 74.99])
def test_expired_solve_commits_p368_fallback_before_external_action(policy, monkeypatch, elapsed):
    agent = CombinedSearchAgent(checkpoint=policy / 'P368.pkl')
    view = position(3).decision_view()
    expected = agent.policy.blueprint.action_probabilities_from_view(view)
    clock, sampled, events = [0.], [], []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])
    def late(view, public, reach, blueprint, deadline):
        assert deadline == 60.
        clock[0] = elapsed
        return {index: {action: float(action == 1) for action in prior}
                for index, prior in blueprint.items()}, True
    def sample(indices, *, p):
        sampled.append(dict(zip(indices, p)))
        return indices[0]
    monkeypatch.setattr(agent.policy, '_late', late)
    agent.rng = SimpleNamespace(choice=sample)
    agent.on_decision = events.append
    try:
        assert agent.choose(view) in expected
        assert sampled[0] == pytest.approx(expected)
        committed = agent.policy.beliefs.committed_policies[public_context(view)]
        assert dict(committed[tuple(sorted(view.hole_cards))]) == pytest.approx(expected)
        assert agent.diagnostics()['stop_finalization_time_limit'] == 1
        assert agent.diagnostics()['fallback_decisions'] == 1
        assert events[0]['outcome'] == 'returned'
        assert agent.policy.decision_deadline is None
    finally:
        agent.close()


@pytest.mark.parametrize('elapsed,rejected', [(74.999, False), (75., True), (75.25, True)])
def test_guard_rejects_late_action_and_restores_callback(policy, monkeypatch, elapsed, rejected):
    agent = CombinedSearchAgent(checkpoint=policy / 'P368.pkl')
    clock, events = [0.], []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])
    def slow(view):
        assert agent.policy.decision_deadline == 60.
        clock[0] = elapsed
        return {1: 1.}
    monkeypatch.setattr(agent.policy, 'action_probabilities_from_view', slow)
    callback = events.append
    agent.on_decision = callback
    view = SimpleNamespace(legal_mask=(True, True), street=3)
    try:
        if rejected:
            with pytest.raises(advanced.DecisionTimeLimitExceeded, match='75-second'):
                agent.choose(view)
        else:
            assert agent.choose(view) == 1
        assert agent.policy.decision_deadline is None
        assert agent.on_decision is callback
        assert events[0]['outcome'] == ('decision_limit_exceeded' if rejected else 'returned')
        assert events[0]['cpu_seconds'] >= 0
    finally:
        agent.close()


def test_live_adapter_calls_compiled_backend_and_commits_mature_strategy(policy, monkeypatch):
    view = position(2).decision_view()
    backend = fake_backend(monkeypatch, view, rounds=64)
    agent = CombinedSearchAgent(checkpoint=policy / 'P368.pkl')
    events = []
    agent.on_decision = events.append
    try:
        action = agent.choose(view)
        assert view.legal_mask[action]
        solver = backend.instances[0]
        assert solver.kwargs['threads'] == 12
        assert solver.kwargs['batch_size'] == 48
        assert solver.kwargs['max_raises'] == 2
        assert solver.closed
        assert agent.diagnostics()['searched_decisions'] == 1
        assert agent.diagnostics()['late_completed_iterations'] == 64
        committed = agent.policy.beliefs.committed_policies[public_context(view)]
        hand = tuple(sorted(view.hole_cards))
        assert dict(committed[hand]) == pytest.approx(agent.policy.last_rows[HAND_INDEX[hand]])
        assert events[0]['outcome'] == 'returned'
    finally:
        agent.close()
