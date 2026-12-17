"""Opponent-only inference, frozen history and unchanged external boundaries."""
from dataclasses import asdict, replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher import advanced_slumbot as advanced
from hunl_escher.advanced_search import CommittedBeliefs
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, public_context
from hunl_escher.parallel_search import ParallelBlueprintOracle, ParallelSearchPolicy
from hunl_escher.robust_range_policy import (RobustRangeAgent, RobustRangeCommittedBeliefs,
    RobustRangeSearchPolicy, transform_policy)
from hunl_escher.slumbot_search_policy import SlumbotCommittedBeliefs
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source
from test_slumbot_search_policy import Blueprint, position, interior_raise
from test_parallel_search import fake_backend


def beliefs_for(state, cls=RobustRangeCommittedBeliefs, **kwargs):
    return cls(state.get_game(), BlueprintOracle(Blueprint(), 10000), 1e-6, **kwargs)


def test_formula_normalizes_full_legal_row_before_selection():
    probabilities = {0: .81, 1: .09, 2: .1, 3: 1000.}
    actual = transform_policy(probabilities, (True, True, True, False))
    powers = np.array([.81, .09, .1]) ** (2. / 3.)
    expected = .98 * powers / powers.sum() + .02 / 3
    assert actual == pytest.approx(dict(enumerate(expected)))
    assert set(actual) == {0, 1, 2} and sum(actual.values()) == pytest.approx(1.)
    assert transform_policy({0: 1., 1: 0.}, (True, True)) == {0: .99, 1: .01}


@pytest.mark.parametrize('kwargs', [dict(temperature=0), dict(temperature=-1),
    dict(temperature=float('nan')), dict(temperature=float('inf')),
    dict(temperature=True), dict(smoothing=-.1), dict(smoothing=1),
    dict(smoothing=float('nan')), dict(smoothing=True)])
def test_invalid_model_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        beliefs_for(position(), **kwargs)
    with pytest.raises(ValueError):
        transform_policy({0: 1.}, (True,), **kwargs)


@pytest.mark.parametrize('probabilities,legal', [({0: -1.}, (True,)),
    ({0: float('nan')}, (True,)), ({0: 0.}, (True,)), ({0: 1.}, (False,))])
def test_invalid_legal_rows_rejected(probabilities, legal):
    with pytest.raises(ValueError):
        transform_policy(probabilities, legal)


def test_all_hand_rows_normalized_blocked_and_cached_without_extra_neural_calls():
    state, beliefs = position(1), beliefs_for(position(1))
    view = state.decision_view()
    values = [beliefs.likelihood(view, native) for native, legal in
              zip(view.native_actions, view.legal_mask) if legal]
    matrix = np.column_stack(values)
    valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
    np.testing.assert_allclose(matrix[valid].sum(axis=1), 1., rtol=0, atol=3e-16)
    assert np.all(matrix[~valid] == 0.)
    assert np.all(matrix[valid] >= .02 / sum(view.legal_mask))
    count = beliefs.oracle.rows
    for native, legal in zip(view.native_actions, view.legal_mask):
        if legal:
            result = beliefs.likelihood(view, native)
            assert not result.flags.writeable
            with pytest.raises(ValueError):
                result[0] = 1.
    assert beliefs.oracle.rows == count == valid.sum()
    assert beliefs.diagnostics()['robust_range_contexts'] == 1
    assert beliefs.diagnostics()['robust_range_rows'] == valid.sum()
    cached = beliefs._opponent_rows[public_context(view)]
    assert not cached.flags.writeable
    assert np.all(cached[:, ~np.asarray(view.legal_mask, dtype=bool)] == 0)
    for index in np.flatnonzero(valid)[::113]:
        base = Blueprint().action_probabilities_from_view(replace(view, hole_cards=HANDS[index]))
        expected = transform_policy(base, view.legal_mask)
        assert {a: cached[index, a] for a in expected} == pytest.approx(expected)


@pytest.mark.parametrize('street', [0, 1, 2, 3])
def test_disabled_parameters_are_bitwise_original_on_and_off_menu(street):
    state = position(street)
    original = beliefs_for(state, SlumbotCommittedBeliefs)
    disabled = beliefs_for(state, temperature=1., smoothing=1e-6)
    view = state.decision_view()
    actions = [native for native, legal in zip(view.native_actions, view.legal_mask) if legal]
    actions.append(interior_raise(view)[1])
    for native in actions:
        np.testing.assert_array_equal(disabled.likelihood(view, native), original.likelihood(view, native))
    assert disabled.diagnostics() == original.diagnostics()


def test_own_full_rows_exact_with_zero_floor_and_no_tempering():
    state = position(2)
    view = state.decision_view()
    candidate, original = beliefs_for(state), beliefs_for(state, SlumbotCommittedBeliefs)
    valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
    rows = {int(i): {a: float(a == 1) for a, legal in enumerate(view.legal_mask) if legal}
            for i in np.flatnonzero(valid)}
    actual = rows[HAND_INDEX[tuple(sorted(view.hole_cards))]]
    for beliefs in (candidate, original):
        beliefs.commit_rows(view, rows, actual)
    for native, legal in zip(view.native_actions, view.legal_mask):
        if legal:
            expected = original.likelihood(view, native)
            np.testing.assert_array_equal(candidate.likelihood(view, native), expected)
            assert np.all(expected[~valid] == 0)
            assert np.all(expected[valid] == (native == 1))
    with pytest.raises(ValueError, match='Own off-menu'):
        candidate.likelihood(view, interior_raise(view)[1])
    assert candidate.floor == 1e-6 and not candidate.diagnostics()


def test_partial_own_commit_preserves_actual_row_and_blueprint_for_other_hands():
    state, candidate = position(), beliefs_for(position())
    view = state.decision_view()
    actual = {a: float(a == 1) for a, legal in enumerate(view.legal_mask) if legal}
    candidate.commit_rows(view, None, actual)
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    assert candidate.likelihood(view, 1)[index] == 1.
    other = next(i for i in range(len(HANDS)) if i != index)
    expected = Blueprint().action_probabilities_from_view(replace(view, hole_cards=HANDS[other]))
    assert candidate.likelihood(view, 1)[other] == expected[1]


def test_off_menu_interpolates_tempered_complete_rows_and_preserves_exact_replay():
    state, beliefs = position(), beliefs_for(position())
    view = state.decision_view()
    lower, native, upper = interior_raise(view)
    x = lambda amount: math.log1p((amount - max(view.contributions)) / view.pot)
    weight = (x(native) - x(lower)) / (x(upper) - x(lower))
    expected = (1 - weight) * beliefs.likelihood(view, lower) + weight * beliefs.likelihood(view, upper)
    np.testing.assert_allclose(beliefs.likelihood(view, native), expected, rtol=0, atol=1e-16)
    before = beliefs.oracle.rows
    state.apply_native_action(native)
    rebuilt, reach = beliefs.at(state.decision_view())
    assert rebuilt._public_history == state._public_history
    assert rebuilt.decision_view().contributions == state.decision_view().contributions
    assert beliefs.oracle.rows == before
    assert np.isfinite(reach).all() and (reach >= 0).all()
    assert beliefs.diagnostics()['opponent_off_menu_likelihood_events'] == 1
    assert beliefs.diagnostics()['opponent_off_menu_interpolations'] == 1


def test_off_menu_clamp_preserves_exact_chips():
    state = position(menu=('fold', 'check_call', 'pot', 'all_in'))
    beliefs, view = beliefs_for(state), state.decision_view()
    native = view.min_raise_to
    nearest = min(a for a in view.native_actions if a is not None and a >= 2)
    np.testing.assert_array_equal(beliefs.likelihood(view, native), beliefs.likelihood(view, nearest))
    state.apply_native_action(native)
    rebuilt, _ = beliefs.at(state.decision_view())
    assert rebuilt.decision_view().contributions == state.decision_view().contributions
    assert beliefs.diagnostics()['opponent_off_menu_clamps'] == 1


@pytest.mark.parametrize('native', [True, 0.5, '275', -1, 199999])
def test_invalid_observed_actions_rejected(native):
    with pytest.raises(ValueError):
        beliefs_for(position()).likelihood(position().decision_view(), native)


def test_observed_snapshot_cannot_be_rewritten_and_speculation_is_never_used():
    state, beliefs = position(), beliefs_for(position())
    view, context = state.decision_view(), public_context(state.decision_view())
    row = Blueprint().action_probabilities_from_view(view)
    beliefs.committed_policies[context] = beliefs._freeze({hand: row for hand in HANDS})
    state.apply_native_action(1)
    beliefs.observe(state.decision_view())
    values = beliefs.likelihood(view, 1).copy()
    beliefs.committed_policies[context] = beliefs._freeze({hand: {1: 1.} for hand in HANDS})
    beliefs.likelihood_cache.clear()
    beliefs._opponent_rows.clear()
    beliefs._control_rows.clear()
    np.testing.assert_array_equal(beliefs.likelihood(view, 1), values)
    with pytest.raises(ValueError, match='observed'):
        beliefs.commit_rows(view, None, {1: 1.})
    with pytest.raises(RuntimeError, match='speculative'):
        beliefs.remember(SimpleNamespace())
    fresh = beliefs_for(position())
    fresh._speculative_at = lambda view: pytest.fail('Speculative model consulted')
    fresh.likelihood(view, 1)


def test_likelihood_has_no_actual_hero_private_card_dependency():
    state = position(2)
    view = state.decision_view()
    changed = replace(view, hole_cards=(2, 3))
    first, second = beliefs_for(state), beliefs_for(state)
    np.testing.assert_array_equal(first.likelihood(view, 1), second.likelihood(changed, 1))
    assert public_context(view) == public_context(changed)
    # Holdings containing the actual hero cards are not prematurely removed;
    # joint compatibility is applied downstream, separately from public reach.
    actual = HAND_INDEX[tuple(sorted(view.hole_cards))]
    assert first.likelihood(view, 1)[actual] > 0


def test_expired_transformation_does_not_commit_partial_rows_or_diagnostics(monkeypatch):
    from hunl_escher.search_cfr import SearchBudgetExpired
    state, beliefs = position(), beliefs_for(position())
    expired = [False]
    def check():
        if expired[0]:
            raise SearchBudgetExpired()
    def many(views):
        rows = [Blueprint().action_probabilities_from_view(view) for view in views]
        expired[0] = True
        return rows
    monkeypatch.setattr(beliefs.oracle, 'check_budget', check)
    monkeypatch.setattr(beliefs.oracle, 'many', many)
    with pytest.raises(SearchBudgetExpired):
        beliefs.likelihood(state.decision_view(), 1)
    assert not beliefs._opponent_rows and not beliefs._control_rows
    assert not beliefs.likelihood_cache and not beliefs.diagnostics()
    assert beliefs._likelihood_depth == 0


def test_posterior_diagnostics_match_independent_control_without_extra_inference():
    state = position()
    candidate, control = beliefs_for(state), beliefs_for(state, SlumbotCommittedBeliefs)
    state.apply_native_action(275)
    hero = state.decision_view()
    probabilities = Blueprint().action_probabilities_from_view(hero)
    for beliefs in (candidate, control):
        beliefs.commit_rows(hero, None, probabilities)
    state.apply_native_action(1)
    for card in (12, 17, 22):
        state.apply_native_action(card)
    view = state.decision_view()
    _, candidate_reach = candidate.at(view)
    _, control_reach = control.at(view)
    normalized = lambda r: r / r.sum(axis=1, keepdims=True)
    q, p = normalized(candidate_reach), normalized(control_reach)
    opponent = 1 - view.player
    stats = candidate.last_range_diagnostics
    assert stats['robust_range_opponent_posterior_tv_sum'] == pytest.approx(.5 * np.abs(q[opponent] - p[opponent]).sum())
    assert stats['robust_range_own_posterior_tv_sum'] == pytest.approx(0., abs=1e-15)
    assert stats['robust_range_opponent_control_effective_support_sum'] == pytest.approx(1 / np.square(p[opponent]).sum())
    assert stats['robust_range_opponent_candidate_effective_support_sum'] == pytest.approx(1 / np.square(q[opponent]).sum())
    before = candidate.oracle.rows
    candidate.at(view)
    assert candidate.oracle.rows == before
    assert candidate.diagnostics()['robust_range_posterior_queries'] == 2
    assert candidate._diagnostic_control_reach is None


def test_reset_installs_final_factored_oracle_and_retains_cumulative_diagnostics():
    state = position()
    agent = RobustRangeSearchPolicy(state.get_game(), Blueprint())
    assert isinstance(agent.oracle, ParallelBlueprintOracle)
    assert type(agent.beliefs) is RobustRangeCommittedBeliefs and agent.beliefs.oracle is agent.oracle
    agent.beliefs.likelihood(state.decision_view(), 1)
    before = agent.diagnostics()
    for _ in range(2):
        agent.reset_hand()
        assert type(agent.beliefs) is RobustRangeCommittedBeliefs
        assert agent.beliefs.oracle is agent.oracle
        assert agent.diagnostics() == before
        assert not agent.beliefs._opponent_rows
    agent.close()


@pytest.mark.parametrize('kwargs', [dict(kind='random'), dict(arm='unknown'),
    dict(search_seconds=30), dict(search_seconds=float('nan')),
    dict(decision_limit_seconds=60), dict(decision_limit_seconds=90)])
def test_changed_agent_contract_rejected_before_checkpoint_loading(kwargs):
    with pytest.raises(ValueError):
        RobustRangeAgent(checkpoint='absent.pkl', **kwargs)


@pytest.mark.parametrize('arm', ['candidate', 'control'])
def test_adapter_policy_identity_matched_configuration_and_callback(policy, arm):
    from hunl_escher.robust_range_config import search_configuration
    agent = RobustRangeAgent(checkpoint=policy / 'P368.pkl', arm=arm)
    try:
        expected = RobustRangeSearchPolicy if arm == 'candidate' else ParallelSearchPolicy
        assert type(agent.policy) is expected
        assert asdict(agent.policy.config) == search_configuration()
        assert agent.policy.config.solver_threads == 12
        events = []
        agent.on_decision = events.append
        view = position().decision_view()
        assert view.legal_mask[agent.choose(view)]
        assert events[0]['cpu_seconds'] >= 0 and events[0]['effective_cores'] >= 0
        previous = agent.policy.beliefs
        agent.reset_hand()
        assert agent.policy.beliefs is not previous
        assert agent.hand_decision_timing()['count'] == 0
        assert agent.decision_timing()['count'] == 1
    finally:
        agent.close()


@pytest.mark.parametrize('arm', ['candidate', 'control'])
@pytest.mark.parametrize('elapsed,rejected', [(74.999, False), (75., True)])
def test_common_guard_rejects_late_unsent_action(policy, monkeypatch, arm, elapsed, rejected):
    agent = RobustRangeAgent(checkpoint=policy / 'P368.pkl', arm=arm)
    clock, events = [0.], []
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])
    def slow(view):
        assert agent.policy.decision_deadline == 60.
        clock[0] = elapsed
        return {1: 1.}
    monkeypatch.setattr(agent.policy, 'action_probabilities_from_view', slow)
    callback = events.append
    agent.on_decision = callback
    try:
        view = SimpleNamespace(legal_mask=(True, True), street=3)
        if rejected:
            with pytest.raises(advanced.DecisionTimeLimitExceeded, match='75-second'):
                agent.choose(view)
        else:
            assert agent.choose(view) == 1
        assert agent.on_decision is callback and agent.policy.decision_deadline is None
        assert events[0]['outcome'] == ('decision_limit_exceeded' if rejected else 'returned')
    finally:
        agent.close()


@pytest.mark.parametrize('arm', ['candidate', 'control'])
def test_common_expired_solve_returns_and_commits_blueprint(policy, monkeypatch, arm):
    agent = RobustRangeAgent(checkpoint=policy / 'P368.pkl', arm=arm)
    view, clock, sampled = position(3).decision_view(), [0.], []
    expected = agent.policy.blueprint.action_probabilities_from_view(view)
    monkeypatch.setattr(advanced.time, 'monotonic', lambda: clock[0])
    def late(view, public, reach, blueprint, deadline):
        assert deadline == 60.
        clock[0] = 60.1
        return {index: {a: float(a == 1) for a in row} for index, row in blueprint.items()}, True
    monkeypatch.setattr(agent.policy, '_late', late)
    def sample(indices, *, p):
        sampled.append(dict(zip(indices, p)))
        return indices[0]
    agent.rng = SimpleNamespace(choice=sample)
    try:
        agent.choose(view)
        assert sampled[0] == pytest.approx(expected)
        snapshot = agent.policy.beliefs.committed_policies[public_context(view)]
        assert dict(snapshot[tuple(sorted(view.hole_cards))]) == pytest.approx(expected)
        assert agent.diagnostics()['stop_finalization_time_limit'] == 1
    finally:
        agent.close()


@pytest.mark.parametrize('arm', ['candidate', 'control'])
def test_adapter_uses_same_backend_threads_maturity_and_exact_commit(policy, monkeypatch, arm):
    view = position(2).decision_view()
    backend = fake_backend(monkeypatch, view, iterations=512, public_samples=512)
    agent = RobustRangeAgent(checkpoint=policy / 'P368.pkl', arm=arm)
    try:
        assert view.legal_mask[agent.choose(view)]
        solver = backend.instances[0]
        assert solver.kwargs['threads'] == 12 and solver.kwargs['batch_size'] == 1
        assert solver.closed and agent.diagnostics()['searched_decisions'] == 1
        snapshot = agent.policy.beliefs.committed_policies[public_context(view)]
        for hand, row in snapshot.items():
            assert dict(row) == agent.policy.last_rows[HAND_INDEX[hand]]
    finally:
        agent.close()
