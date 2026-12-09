"""Prior, information integrity, range snapshots and policy integration."""
from dataclasses import replace
import random
import time

import numpy as np
import pytest

from hunl_escher.advanced_search import (AdvancedSearchConfig, AdvancedSearchPolicy,
    CommittedBeliefs, EarlyContext, EarlyState, LinearMCCFR, _bias, balanced_sampler,
    hand_buckets)
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, public_context
from hunl_escher.search_cfr import SearchBudgetExpired


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def position(street=0, holes=((48, 49), (0, 1))):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_action(next(board) if state.is_chance_node() else 1)
    return state


class NoLearningGame:
    def __init__(self, value=None): self.value = value
    def is_terminal(self): return self.value is not None
    def is_chance_node(self): return False
    def current_player(self): return 0
    def legal_actions(self): return (0, 1)
    def information_state_string(self, player): return 'root'
    def child(self, action): return NoLearningGame(0.)
    def returns(self): return self.value, -self.value


def test_zero_regret_learning_never_erases_the_blueprint():
    search = LinearMCCFR(lambda rng, traverser: (NoLearningGame(), 1.),
                        default_policy=lambda state: {0: .9, 1: .1})
    search.solve(10)
    assert search.current_strategy('root', (0, 1)) == {0: .9, 1: .1}
    assert search.strategy('root', (0, 1)) == pytest.approx({0: .9, 1: .1})
    # Ten SIMPLE updates weighted 1,...,10, not ten uniform-weight updates.
    assert sum(search.nodes['root'].strategy_sum) == pytest.approx(55.)
    assert search.nodes['root'].regret_updates == 10


def test_linear_updates_are_atomic_when_second_traversal_times_out():
    calls = 0
    def sample(rng, traverser):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise SearchBudgetExpired()
        return NoLearningGame(), 1.
    search = LinearMCCFR(sample, default_policy=lambda s: {0: .9, 1: .1})
    stats = search.solve(10)
    assert stats.total_iterations == 1 and stats.stopped_reason == 'time_limit'
    assert search.strategy('root', (0, 1)) == pytest.approx({0: .9, 1: .1})
    assert sum(search.nodes['root'].strategy_sum) == pytest.approx(1.)


def test_private_abstraction_is_public_and_suit_invariant():
    preflop = hand_buckets(())
    assert len(np.unique(preflop)) == 169
    assert preflop[HAND_INDEX[(48, 49)]] == preflop[HAND_INDEX[(50, 51)]]
    assert preflop[HAND_INDEX[(44, 48)]] != preflop[HAND_INDEX[(45, 48)]]
    board = (12, 17, 22)
    labels = hand_buckets(board)
    assert labels.min() == -1 and labels.max() < 128
    permutation = (2, 0, 3, 1)
    def permute(card): return 4 * (card // 4) + permutation[card % 4]
    transformed = hand_buckets(tuple(map(permute, board)))
    for i, hand in enumerate(HANDS):
        j = HAND_INDEX[tuple(sorted(map(permute, hand)))]
        assert labels[i] == transformed[j]


def test_balanced_root_proposals_recover_target_mass_for_both_players():
    state = position(1)
    reach = np.random.default_rng(3).random((2, len(HANDS)))
    valid = ~np.isin(HAND_ARRAY, state._cards[4:]).any(axis=1)
    reach[:, ~valid] = 0
    labels = hand_buckets(state._cards[4:])
    for actor in (0, 1):
        sampler = balanced_sampler(state.get_game(), state, reach, actor, labels)
        positive = sampler.proposal > 0
        ratio = np.divide(sampler.marginal, sampler.proposal,
                          out=np.zeros(len(HANDS)), where=positive)
        np.testing.assert_allclose(sampler.proposal * ratio, sampler.marginal, atol=1e-16)
        assert sampler.proposal.sum() == pytest.approx(1.)
        assert np.all(positive[sampler.marginal > 0])
        for _ in range(10):
            sample, weight = sampler.sample(random.Random(_))
            assert len(set(sample._cards)) == len(sample._cards)
            assert weight > 0


def test_hidden_bilateral_continuations_only_at_round_end():
    state = position()
    view = state.decision_view()
    ctx = EarlyContext(BlueprintOracle(Uniform(), 5000), AdvancedSearchConfig(), view,
                       np.ones((2, len(HANDS))), time.monotonic() + 60, 11)
    early = EarlyState(state, ctx)
    # A depth counter alone never cuts off a live betting decision.
    assert not EarlyState(state, ctx, depth=100).cutoff()
    early = early.child(1).child(1)
    assert early.cutoff() and not early.is_chance_node()
    assert early.current_player() == 0 and early.legal_actions() == (0, 1, 2, 3)
    a, b = early.child(0), early.child(3)
    assert a.current_player() == b.current_player() == 1
    assert a.information_state_string(1) == b.information_state_string(1)
    assert not a.is_terminal() and not b.is_terminal()


def test_batched_rollouts_settle_and_common_random_numbers_are_repeatable():
    state = position()
    cfg = AdvancedSearchConfig(early_rollouts=3)
    ctx = EarlyContext(BlueprintOracle(Uniform(), 10000), cfg, state.decision_view(),
                       np.ones((2, len(HANDS))), time.monotonic() + 60, 12)
    boundary = state.child(1).child(1)
    first = ctx.rollout_value(boundary, (0, 0), 7)
    second = ctx.rollout_value(boundary, (0, 0), 7)
    assert first == second and sum(first) == pytest.approx(0.)
    assert ctx.rollout_count == 6 and ctx.inference_batches > 0
    assert _bias({0: .2, 1: .3, 2: .5}, (0, 1, 20000), 1)[0] == pytest.approx(1 / 1.8)


def test_committed_all_hand_model_matches_play_exactly_and_never_rewrites_past():
    state = position()
    view = state.decision_view()
    beliefs = CommittedBeliefs(state.get_game(), BlueprintOracle(Uniform(), 5000), .1)
    rows = {i: {a: (.9 if a == 1 else .1 / (sum(view.legal_mask)-1))
                for a, legal in enumerate(view.legal_mask) if legal} for i in range(len(HANDS))}
    actual = rows[HAND_INDEX[tuple(sorted(view.hole_cards))]]
    beliefs.commit_rows(view, rows, actual)
    # Own action has no added likelihood floor, even with an exaggerated .1
    # opponent floor. Mutating caller dictionaries cannot change the snapshot.
    rows[0][1] = .01
    likelihood = beliefs.likelihood(view, 1)
    np.testing.assert_allclose(likelihood, .9)
    state.apply_action(1)
    beliefs.observe(state.decision_view())
    with pytest.raises(ValueError, match='rewrite'):
        beliefs.commit_rows(view, None, actual)
    with pytest.raises(RuntimeError, match='speculative'):
        beliefs.remember(object())
    assert not beliefs.speculative_policies


def test_budget_fallback_commits_the_blueprint_for_all_hands(monkeypatch):
    state = position()
    policy = AdvancedSearchPolicy(state.get_game(), Uniform(), AdvancedSearchConfig(early_search_enabled=True))
    def expired(*args): raise SearchBudgetExpired()
    monkeypatch.setattr(policy.beliefs, 'at', expired)
    result = policy.action_probabilities(state)
    assert result == Uniform().action_probabilities_from_view(state.decision_view())
    assert policy.oracle.deadline is None
    assert policy.diagnostics()['fallback_decisions'] == 1
    np.testing.assert_allclose(policy.beliefs.likelihood(state.decision_view(), 1), result[1])


def test_early_inadequate_opponent_coverage_is_blueprint_fallback():
    state = position()
    cfg = AdvancedSearchConfig(early_search_enabled=True, early_iterations=2, early_rollouts=1, max_decision_seconds=30.)
    policy = AdvancedSearchPolicy(state.get_game(), Uniform(), cfg)
    result = policy.action_probabilities(state)
    assert result == Uniform().action_probabilities_from_view(state.decision_view())
    assert policy.diagnostics()['early_rejected_coverage'] == 1
    assert policy.diagnostics().get('searched_decisions', 0) == 0


def test_river_policy_only_reads_actor_view_and_commits_counterfactual_rows():
    state = position(3)
    class ObservationOnly:
        def decision_view(self): return state.decision_view()
        def __getattr__(self, name): raise AssertionError('Private state access: ' + name)
    cfg = AdvancedSearchConfig(late_iterations=80, late_min_iterations=32,
                               late_max_raises=1, max_decision_seconds=30.)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform(), cfg)
    result = agent.action_probabilities(ObservationOnly())
    assert sum(result.values()) == pytest.approx(1.)
    assert agent.diagnostics()['searched_decisions'] == 1
    assert agent.diagnostics()['late_all_hand_root_updates'] == 80 * 1081
    snapshot = agent.beliefs.committed_policies[public_context(state.decision_view())]
    assert len(snapshot) == 1081
    for index in (HAND_INDEX[(0, 1)], HAND_INDEX[(48, 49)]):
        assert dict(snapshot[HANDS[index]]) == agent.last_rows[index]
    for action, probability in result.items():
        native = state.decision_view().native_actions[action]
        actual = HAND_INDEX[tuple(sorted(state.decision_view().hole_cards))]
        assert agent.beliefs.likelihood(state.decision_view(), native)[actual] == probability


def test_same_actor_observation_independent_of_live_opponent_hole_cards():
    a, b = position(3), position(3, holes=((44, 45), (0, 1)))
    assert a.decision_view() == b.decision_view()  # Postflop actor is seat 1.
    cfg = AdvancedSearchConfig(late_iterations=70, late_min_iterations=32,
                               late_max_raises=1, max_decision_seconds=30.)
    first = AdvancedSearchPolicy(a.get_game(), Uniform(), cfg).action_probabilities(a)
    second = AdvancedSearchPolicy(b.get_game(), Uniform(), cfg).action_probabilities(b)
    assert first == second


def test_structural_limit_falls_back_without_any_terminal_estimate():
    state = position(3)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform(), AdvancedSearchConfig(late_max_nodes=1))
    assert agent.action_probabilities(state) == Uniform().action_probabilities_from_view(state.decision_view())
    assert agent.diagnostics()['late_stop_structural_limit'] == 1


def test_default_early_streets_play_blueprint_without_search_preprocessing(monkeypatch):
    state = position()
    agent = AdvancedSearchPolicy(state.get_game(), Uniform())
    def must_not_run(*args):
        raise AssertionError('Blueprint-only street unnecessarily rebuilt full ranges')
    monkeypatch.setattr(agent.beliefs, 'at', must_not_run)
    result = agent.action_probabilities(state)
    assert result == Uniform().action_probabilities_from_view(state.decision_view())
    assert agent.diagnostics()['blueprint_street_decisions'] == 1
    assert agent.diagnostics().get('searched_decisions', 0) == 0
    assert agent.diagnostics().get('fallback_decisions', 0) == 0
    np.testing.assert_allclose(agent.beliefs.likelihood(state.decision_view(), 1), result[1])


@pytest.mark.parametrize('delayed_stage', ['observe', 'fallback'])
def test_external_deadline_includes_observation_and_blueprint_fallback(monkeypatch, delayed_stage):
    state = position(3)
    policy = AdvancedSearchPolicy(state.get_game(), Uniform())
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    owner, method = ((policy.beliefs, 'observe') if delayed_stage == 'observe'
                     else (policy.oracle, 'probabilities'))
    original = getattr(owner, method)
    def delayed(view):
        result = original(view)
        now[0] = 103.
        return result
    monkeypatch.setattr(owner, method, delayed)
    def unnecessary_range_work(*args):
        raise AssertionError('Expired caller budget must skip optional range/search work')
    monkeypatch.setattr(policy.beliefs, 'at', unnecessary_range_work)
    view = state.decision_view()
    result = policy.action_probabilities_from_view(view, decision_deadline=102.)
    assert result == Uniform().action_probabilities_from_view(view)
    assert policy.config.max_decision_seconds == 60.
    assert policy.oracle.deadline is None
    assert policy.diagnostics()['stop_preprocessing_time_limit'] == 1
    assert policy.diagnostics()['fallback_decisions'] == 1
    assert dict(policy.beliefs.committed_policies[public_context(view)][tuple(sorted(view.hole_cards))]) == result


@pytest.mark.parametrize('external,expected', [(None, 105.), (110., 105.), (103., 103.)])
def test_external_deadline_only_shortens_the_configured_search_budget(monkeypatch, external, expected):
    state = position(3)
    policy = AdvancedSearchPolicy(state.get_game(), Uniform(), AdvancedSearchConfig(max_decision_seconds=5.))
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: 100.)
    deadlines = []
    def solve(view, public, reach, blueprint, deadline):
        deadlines.append((deadline, policy.oracle.deadline))
        return blueprint, False
    monkeypatch.setattr(policy, '_late', solve)
    policy.action_probabilities_from_view(state.decision_view(), decision_deadline=external)
    assert deadlines == [(expected, expected)]


@pytest.mark.parametrize('delayed_stage', ['rows', 'commit'])
def test_late_finalization_recommits_fallback_without_rewriting_past(monkeypatch, delayed_stage):
    state = position(1)
    policy = AdvancedSearchPolicy(state.get_game(), Uniform())
    previous_view = state.decision_view()
    policy.action_probabilities_from_view(previous_view)
    previous_context = public_context(previous_view)
    previous_snapshot = policy.beliefs.committed_policies[previous_context]
    previous_likelihood = policy.beliefs.likelihood(previous_view, 1).copy()
    state.apply_action(1)
    state.apply_action(1)
    state.apply_action(27)
    view = state.decision_view()
    assert view.actor == previous_view.actor and view.street == 2

    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    def solve(view, public, reach, blueprint, deadline):
        learned = {index: {action: float(action == 1) for action in prior}
                   for index, prior in blueprint.items()}
        if delayed_stage == 'rows':
            now[0] = 103.
        return learned, True
    monkeypatch.setattr(policy, '_late', solve)
    original_commit = policy.beliefs.commit_rows
    def commit(view, rows, actual):
        original_commit(view, rows, actual)
        if delayed_stage == 'commit' and rows is not None:
            now[0] = 103.
    monkeypatch.setattr(policy.beliefs, 'commit_rows', commit)

    result = policy.action_probabilities_from_view(view, decision_deadline=102.)
    assert result == Uniform().action_probabilities_from_view(view)
    assert policy.last_rows is None and policy.oracle.deadline is None
    assert policy.diagnostics()['stop_finalization_time_limit'] == 1
    assert policy.diagnostics()['fallback_decisions'] == 1
    assert not policy.diagnostics().get('searched_decisions')
    actual_hand = tuple(sorted(view.hole_cards))
    assert dict(policy.beliefs.committed_policies[public_context(view)][actual_hand]) == result
    likelihood = policy.beliefs.likelihood(view, 1)
    valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
    np.testing.assert_allclose(likelihood[valid], result[1])
    assert policy.beliefs.observed_policies[previous_context] is previous_snapshot
    np.testing.assert_array_equal(policy.beliefs.likelihood(previous_view, 1), previous_likelihood)
    with pytest.raises(ValueError, match='rewrite'):
        policy.beliefs.commit_rows(previous_view, None, result)


@pytest.mark.parametrize('deadline', [float('nan'), float('inf'), -float('inf')])
def test_external_deadline_must_be_finite_before_any_policy_mutation(deadline):
    state = position()
    policy = AdvancedSearchPolicy(state.get_game(), Uniform())
    with pytest.raises(ValueError, match='finite'):
        policy.action_probabilities_from_view(state.decision_view(), decision_deadline=deadline)
    assert policy.diagnostics() == {} and not policy.beliefs.committed_policies


@pytest.mark.parametrize('certificate,reason', [
    (None, 'river_rejected_certificate_timeout'),
    ({'search_nash_conv_bb': 1., 'blueprint_nash_conv_bb': .1}, 'river_rejected_nash_conv'),
])
def test_river_maturity_gate_commits_blueprint_on_rejection(monkeypatch, certificate, reason):
    from hunl_escher.range_search import RangeSearch
    monkeypatch.setattr(RangeSearch, 'river_certificate', lambda *args, **kwargs: certificate)
    state = position(3)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform(), AdvancedSearchConfig(
        late_iterations=65, late_max_raises=1, max_decision_seconds=30.))
    result = agent.action_probabilities(state)
    assert result == Uniform().action_probabilities_from_view(state.decision_view())
    assert agent.diagnostics()[reason] == 1
    assert agent.diagnostics()['fallback_decisions'] == 1
    np.testing.assert_allclose(agent.beliefs.likelihood(state.decision_view(), 1)[HAND_INDEX[(0, 1)]], result[1])


def test_turn_gate_requires_board_coverage_even_with_many_iterations(monkeypatch):
    from hunl_escher import range_search
    class InadequateCoverage:
        def __init__(self, *args, **kwargs): pass
        def advance(self, *args, **kwargs):
            return {'iterations': 2000, 'stopped_reason': 'deadline',
                    'turn_distinct_boards': 47, 'turn_board_counts': {i: 40 for i in range(47)}}
        def root_policy(self): raise AssertionError('Rejected solver must not deploy')
    monkeypatch.setattr(range_search, 'RangeSearch', InadequateCoverage)
    state = position(2)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform())
    result = agent.action_probabilities(state)
    assert result == Uniform().action_probabilities_from_view(state.decision_view())
    assert agent.diagnostics()['late_rejected_board_coverage'] == 1


def test_solver_numerical_failure_is_explicit_fallback(monkeypatch):
    from hunl_escher import range_search
    class NonfiniteSolver:
        def __init__(self, *args, **kwargs): pass
        def advance(self, *args, **kwargs):
            return {'iterations': 2000, 'stopped_reason': 'nonfinite_update'}
        def root_policy(self): raise AssertionError('Numerically failed solver must not deploy')
    monkeypatch.setattr(range_search, 'RangeSearch', NonfiniteSolver)
    state = position(2)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform())
    assert agent.action_probabilities(state) == Uniform().action_probabilities_from_view(state.decision_view())
    assert agent.diagnostics()['late_rejected_nonfinite'] == 1


def test_mature_turn_budget_stop_can_finalize_before_return_deadline(monkeypatch):
    from hunl_escher import range_search
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    state = position(2)
    view = state.decision_view()
    actions = tuple(i for i, legal in enumerate(view.legal_mask) if legal)
    class MatureSolver:
        def __init__(self, *args, **kwargs):
            self.actions = actions
        def advance(self, iterations, deadline):
            assert deadline < 130.
            now[0] = deadline
            return {'iterations': 600, 'stopped_reason': 'deadline',
                    'turn_distinct_boards': 48, 'turn_board_counts': {i: 12 for i in range(48)}}
        def root_policy(self):
            now[0] += .05
            rows = np.zeros((len(HANDS), len(actions)))
            rows[:, actions.index(1)] = 1.
            return rows
    monkeypatch.setattr(range_search, 'RangeSearch', MatureSolver)
    agent = AdvancedSearchPolicy(state.get_game(), Uniform(), AdvancedSearchConfig(max_decision_seconds=30.))
    result = agent.action_probabilities_from_view(view)
    assert result[1] > .9
    assert agent.diagnostics()['searched_decisions'] == 1
    assert now[0] < 130.
    assert agent.last_rows is not None
