"""The amendment changes flop play, never the shared combined late solver."""
from dataclasses import asdict
import time

import numpy as np
import pytest

from hunl_escher.balanced_flop_search import BalancedFlopSearchConfig, BalancedFlopSearchPolicy
from hunl_escher.combined_balanced_flop_search import (
    CombinedBalancedFlopConfig, CombinedBalancedFlopPolicy)
from hunl_escher.combined_search import CombinedSearchConfig, CombinedSearchPolicy
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_INDEX, public_context
from hunl_escher.search_cfr import SearchBudgetExpired
from tests.test_combined_search import Uniform, fake_backend, position


def control_config(**kwargs):
    return CombinedSearchConfig(seed=20261223, solver_threads=12, **kwargs)


def test_configuration_retains_both_existing_algorithms_without_a_policy_diamond():
    candidate = asdict(CombinedBalancedFlopConfig())
    control = asdict(control_config())
    # The changed common field belongs only to the added flop abstraction.
    assert {name for name in control if candidate[name] != control[name]} == {'early_buckets'}
    flop = asdict(BalancedFlopSearchConfig())
    for name in flop.keys() - control.keys():
        assert candidate[name] == flop[name]
    assert candidate['parallel_rollout_workers'] == 10
    assert candidate['batch_size'] == 48 and candidate['turn_min_iterations'] == 64
    assert candidate['late_iterations'] == 1048576
    assert candidate['max_decision_seconds'] == 60.
    assert CombinedBalancedFlopPolicy.__bases__ == (CombinedSearchPolicy,)
    assert CombinedBalancedFlopPolicy._early is BalancedFlopSearchPolicy._early
    assert CombinedBalancedFlopPolicy._late is CombinedSearchPolicy._late
    assert CombinedBalancedFlopPolicy._make_range_search is CombinedSearchPolicy._make_range_search


@pytest.mark.parametrize('kwargs', [dict(batch_size=1), dict(turn_min_iterations=63),
    dict(solver_threads=17), dict(solver_threads=8), dict(parallel_rollout_workers=13),
    dict(flop_rollouts=1), dict(flop_branch_min_ess=float('nan')),
    dict(flop_stability_interval=0), dict(early_search_enabled=True)])
def test_invalid_combined_or_balanced_configuration_fails_closed(kwargs):
    with pytest.raises(ValueError):
        CombinedBalancedFlopConfig(**kwargs)


def test_preflop_is_identical_and_flop_randomness_cannot_consume_late_stream(monkeypatch):
    state = position(0)
    candidate = CombinedBalancedFlopPolicy(state.get_game(), Uniform())
    control = CombinedSearchPolicy(state.get_game(), Uniform(), control_config())
    monkeypatch.setattr(candidate, '_early', lambda *a: pytest.fail('preflop search'))
    try:
        assert candidate.action_probabilities(state) == control.action_probabilities(state)
        candidate.flop_rng.random()
        assert candidate.rng.getstate() == control.rng.getstate()
        assert not candidate._search_enabled_for_street(0)
        assert candidate._search_enabled_for_street(1)
        assert not control._search_enabled_for_street(1)
    finally:
        candidate.close()
        control.close()


@pytest.mark.parametrize('street', [2, 3])
def test_identical_fixed_state_combined_native_learning(street):
    """Real native kernels, equal full ranges, seeds and completed updates."""
    state = position(street)
    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    candidate = CombinedBalancedFlopPolicy(state.get_game(), Uniform())
    control = CombinedSearchPolicy(state.get_game(), Uniform(), control_config())
    solvers = []
    try:
        for policy in (candidate, control):
            solver = policy._make_range_search(street, state.get_game(), state, reach,
                BlueprintOracle(Uniform(), 50000), seed=73, threads=2,
                max_raises=0, average_delay=0, batch_size=policy.config.batch_size)
            solvers.append(solver)
            solver.advance(3, deadline=time.monotonic() + 30.)
            assert solver.iterations == 3
        left, right = solvers
        assert left.board_counts == right.board_counts
        assert left.nodes.keys() == right.nodes.keys()
        for key in left.nodes:
            np.testing.assert_allclose(left.nodes[key].regrets, right.nodes[key].regrets, atol=2e-11)
            np.testing.assert_allclose(left.nodes[key].strategy_sum, right.nodes[key].strategy_sum, atol=2e-11)
        np.testing.assert_array_equal(left.root_policy(), right.root_policy())
        assert left.diagnostics()['batch_size'] == (48 if street == 2 else 1)
    finally:
        for solver in solvers:
            solver.close()
        candidate.close()
        control.close()


@pytest.mark.parametrize('street', [2, 3])
@pytest.mark.parametrize('rounds', [63, 64, 128])
def test_same_late_admission_rows_mixture_and_committed_likelihoods(monkeypatch, street, rounds):
    state = position(street)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, rounds)
    candidate = CombinedBalancedFlopPolicy(state.get_game(), Uniform())
    control = CombinedSearchPolicy(state.get_game(), Uniform(), control_config())
    try:
        actual = candidate.action_probabilities(state)
        assert actual == control.action_probabilities(state)
        assert candidate.last_turn_deployed_mixture == control.last_turn_deployed_mixture
        assert candidate.last_solve_diagnostics == control.last_solve_diagnostics
        assert candidate.last_flop_certificate is None
        first, second = backend.instances
        for field in ('seed', 'max_raises', 'max_nodes', 'average_delay', 'future_initialization',
                      'threads', 'batch_size', 'max_memory_bytes'):
            assert first.kwargs[field] == second.kwargs[field]
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        for action, probability in actual.items():
            assert candidate.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
        assert all(instance.closed for instance in backend.instances)
    finally:
        candidate.close()
        control.close()


def test_played_flop_strategy_remains_frozen_when_turn_search_starts(monkeypatch):
    state = position(1)
    view = state.decision_view()
    policy = CombinedBalancedFlopPolicy(state.get_game(), Uniform())
    def supplied(view, public, reach, blueprint, deadline):
        return {index: {action: float(action == 1) for action in row}
                for index, row in blueprint.items()}, True
    monkeypatch.setattr(policy, '_early', supplied)
    try:
        played = policy.action_probabilities(state)
        assert played[1] == 1.
        assert policy.diagnostics()['flop_searched_decisions'] == 1
        beliefs = policy.beliefs
        state.apply_action(1)
        state.apply_action(1)
        state.apply_action(27)
        def late(view, public, reach, blueprint, deadline):
            assert policy.beliefs is beliefs
            assert all(row[1] == 1. for row in beliefs.observed_policies[public_context(original_view)].values())
            return blueprint, False
        original_view = view
        monkeypatch.setattr(policy, '_late', late)
        policy.action_probabilities(state)
        with pytest.raises(ValueError):
            beliefs.commit_rows(view, None, played)
    finally:
        policy.close()


@pytest.mark.parametrize('street', [1, 2])
def test_inclusive_deadline_fallback_commits_actual_blueprint(monkeypatch, street):
    state = position(street)
    view = state.decision_view()
    policy = CombinedBalancedFlopPolicy(state.get_game(), Uniform())
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    if street == 2:
        fake_backend(monkeypatch, view, 64)
    else:
        def supplied(view, public, reach, blueprint, deadline):
            return {index: {action: float(action == 1) for action in row}
                    for index, row in blueprint.items()}, True
        monkeypatch.setattr(policy, '_early', supplied)
    commit = policy.beliefs.commit_rows
    def delayed_commit(view, rows, actual):
        commit(view, rows, actual)
        if rows is not None:
            now[0] = 161.
    monkeypatch.setattr(policy.beliefs, 'commit_rows', delayed_commit)
    try:
        played = policy.action_probabilities(state)
        assert played == Uniform().action_probabilities_from_view(view)
        assert policy.last_rows is None
        if street == 1:
            assert policy.diagnostics()['flop_fallback_decisions'] == 1
        else:
            assert policy.last_turn_deployed_mixture == 0.
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        for action, probability in played.items():
            assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
    finally:
        policy.close()


def test_flop_budget_expiry_preserves_fallback_and_clears_oracle_deadline(monkeypatch):
    state = position(1)
    policy = CombinedBalancedFlopPolicy(state.get_game(), Uniform())
    def expired(*args):
        raise SearchBudgetExpired()
    monkeypatch.setattr(policy, '_early', expired)
    try:
        assert policy.action_probabilities(state) == Uniform().action_probabilities_from_view(state.decision_view())
        assert policy.diagnostics()['flop_fallback_decisions'] == 1
        assert policy.oracle.deadline is None
    finally:
        policy.close()
