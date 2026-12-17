"""Flop horizon, information integrity, shared beliefs and native integration."""
from dataclasses import asdict, replace
import hashlib
import random
import time

import numpy as np
import pytest

from hunl_escher.advanced_search import hand_buckets
from hunl_escher.flop_rollouts import BatchedContinuations, build_tree
from hunl_escher.flop_search import FlopSearchConfig, FlopSearchPolicy, coverage
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, public_context
from hunl_escher.parallel_search import ParallelSearchConfig, ParallelSearchPolicy
from hunl_escher.search_cfr import SearchBudgetExpired


class Prior:
    def action_probabilities_from_view(self, view):
        values = {a: (7. if a == 1 else 1.) for a, legal in enumerate(view.legal_mask) if legal}
        total = sum(values.values())
        return {a: v / total for a, v in values.items()}


@pytest.mark.parametrize('mass', [1., float('nan'), float('inf'), -.01])
def test_public_proposal_retains_finite_full_support(mass):
    with pytest.raises(ValueError):
        FlopSearchConfig(flop_checkcall_proposal_mass=mass)


def position(street=1, holes=(48, 49, 0, 1)):
    s = load_hunl_game().new_initial_state()
    for card in holes:
        s.apply_action(card)
    deck = iter((12, 17, 22, 27, 32))
    while s.is_chance_node() or s.decision_view().street < street:
        s.apply_action(next(deck) if s.is_chance_node() else 1)
    return s


def tree_for(state):
    labels = hand_buckets(state._cards[4:])
    reach = np.ones((2, len(HANDS)))
    reach[:, labels < 0] = 0.
    view = state.decision_view()
    oracle = BlueprintOracle(Prior(), 100000)
    prior = {int(i): Prior().action_probabilities_from_view(replace(view, hole_cards=HANDS[i]))
             for i in np.flatnonzero(labels >= 0)}
    tree = build_tree(state, oracle, reach, labels, prior, deadline=time.monotonic()+30)
    return tree, oracle


def test_public_tree_reaches_real_flop_boundary_and_exact_fold_or_allin():
    s = position()
    tree, _ = tree_for(s)
    assert tree.nodes[0]['player'] == s.current_player()
    assert len(tree.priors) == sum(n['kind'] == 'decision' for n in tree.nodes)
    assert tree.response_nodes
    assert {n['kind'] for n in tree.nodes} == {'decision', 'boundary', 'terminal', 'rollout'}
    for node in tree.nodes:
        if node['kind'] in ('boundary', 'rollout'):
            child = s.clone()
            for action in tree.boundaries[node['boundary']]:
                child.apply_action(action)
            assert child.is_chance_node() and len(child._cards) == 7
        elif node['kind'] == 'decision':
            np.testing.assert_allclose(tree.priors[tree.nodes.index(node)].sum(axis=1), 1.)


def test_payoffs_batch_duplicate_requests_and_equal_scalar_reference():
    s = position()
    tree, oracle = tree_for(s)
    boundary = next(n['boundary'] for n in tree.nodes if n['kind'] == 'boundary')
    requests = np.asarray([[0, boundary, a, b] for a in range(4) for b in range(4)] + [[0, boundary, 0, 0]])
    evaluator = BatchedContinuations(oracle, tree, seed=19, repetitions=3)
    values = evaluator.evaluate([s], requests, nonce=5)
    assert values[0] == values[-1]
    assert evaluator.rollouts == 16*3 and evaluator.mcse_count == 16
    # Independent sequential execution, using the same documented CRN streams.
    state = s.clone()
    for action in tree.boundaries[boundary]:
        state.apply_action(action)
    identity = (19, 5, 0, boundary, state._cards)
    seed = int.from_bytes(hashlib.blake2b(repr(identity).encode(), digest_size=8).digest(), 'little')
    expected = []
    for c0 in range(4):
        for c1 in range(4):
            repetitions = []
            for child in np.random.SeedSequence(seed).spawn(3):
                streams = child.spawn(3)
                deck = iter(map(int, np.random.default_rng(streams[0]).permutation(
                    [c for c in range(52) if c not in state._cards])))
                rngs = [random.Random(int(v.generate_state(1, dtype=np.uint64)[0])) for v in streams[1:]]
                current = state.clone()
                while not current.is_terminal():
                    if current.is_chance_node():
                        current.apply_action(next(deck))
                        continue
                    view = current.decision_view()
                    probabilities = Prior().action_probabilities_from_view(view)
                    choice = (c0, c1)[view.actor]
                    for a in probabilities:
                        native = view.native_actions[a]
                        if ((choice == 1 and native == 0) or (choice == 2 and native == 1)
                                or (choice == 3 and native >= 2)):
                            probabilities[a] *= 5.
                    mass = sum(probabilities.values())
                    u = rngs[view.actor].random() * mass
                    for a, p in probabilities.items():
                        u -= p
                        if u < 0:
                            current.apply_action(a)
                            break
                repetitions.append(current.returns()[0] / 100.)
            expected.append(np.mean(repetitions))
    np.testing.assert_array_equal(values[:-1], expected)


def test_preflop_and_late_dispatch_share_identical_implementation_and_rng():
    s = position(0)
    cfg = FlopSearchConfig()
    fields = ParallelSearchConfig.__dataclass_fields__
    control = ParallelSearchPolicy(s.get_game(), Prior(), ParallelSearchConfig(
        **{k: v for k, v in asdict(cfg).items() if k in fields}))
    candidate = FlopSearchPolicy(s.get_game(), Prior(), cfg)
    assert candidate._late.__func__ is control._late.__func__
    assert candidate.action_probabilities(s) == control.action_probabilities(s)
    before = candidate.rng.getstate()
    candidate.flop_rng.random()
    assert candidate.rng.getstate() == before == control.rng.getstate()
    assert not candidate._search_enabled_for_street(0)
    assert candidate._search_enabled_for_street(1)


def test_uncertainty_audit_never_changes_the_primary_single_draw_payoff():
    s = position()
    tree, oracle = tree_for(s)
    boundary = next(n['boundary'] for n in tree.nodes if n['kind'] == 'boundary')
    requests = np.asarray([[0, boundary, a, b] for a in range(4) for b in range(4)])
    single = BatchedContinuations(oracle, tree, seed=919, repetitions=1)
    audited = BatchedContinuations(oracle, tree, seed=919, repetitions=1, uncertainty_stride=1)
    expected = single.evaluate([s], requests, nonce=13)
    actual = audited.evaluate([s], requests, nonce=13)
    np.testing.assert_array_equal(actual, expected)
    assert audited.rollouts == 32 and single.rollouts == 16
    assert audited.mcse_count == 16 and single.mcse_count == 0
    assert all(row['samples'] == 1 and row['audit_samples'] == 1 for row in audited.last_estimates.values())


def test_one_shared_belief_history_freezes_flop_action_into_turn(monkeypatch):
    s = position()
    policy = FlopSearchPolicy(s.get_game(), Prior())
    view = s.decision_view()
    def supplied(v, public, reach, blueprint, deadline):
        return {i: {a: float(a == 1) for a in prior} for i, prior in blueprint.items()}, True
    monkeypatch.setattr(policy, '_early', supplied)
    result = policy.action_probabilities(s)
    assert result[1] == 1 and policy.diagnostics()['flop_searched_decisions'] == 1
    beliefs = policy.beliefs
    s.apply_action(1)
    s.apply_action(1)
    s.apply_action(27)
    def late(v, public, reach, blueprint, deadline):
        assert policy.beliefs is beliefs
        snapshot = beliefs.observed_policies[public_context(view)]
        assert all(row[1] == 1 for row in snapshot.values())
        return blueprint, False
    monkeypatch.setattr(policy, '_late', late)
    policy.action_probabilities(s)
    assert policy.beliefs is beliefs
    with pytest.raises(ValueError):
        beliefs.commit_rows(view, None, result)


def test_deadline_fallback_commits_actual_blueprint_not_speculative_rows(monkeypatch):
    s = position()
    policy = FlopSearchPolicy(s.get_game(), Prior())
    def expired(*args):
        raise SearchBudgetExpired()
    monkeypatch.setattr(policy, '_early', expired)
    result = policy.action_probabilities(s)
    assert result == Prior().action_probabilities_from_view(s.decision_view())
    assert policy.diagnostics()['flop_fallback_decisions'] == 1
    snapshot = policy.beliefs.committed_policies[public_context(s.decision_view())]
    assert dict(snapshot[tuple(sorted(s.decision_view().hole_cards))]) == result
    assert policy.oracle.deadline is None


def test_local_native_flop_smoke_cannot_accept_without_mature_coverage():
    s = position()
    policy = FlopSearchPolicy(s.get_game(), Prior(), FlopSearchConfig(
        flop_max_batches=1, flop_samples_per_batch=2, flop_rollouts=1, solver_threads=2,
        max_decision_seconds=30.))
    result = policy.action_probabilities(s)
    assert result == Prior().action_probabilities_from_view(s.decision_view())
    stats = policy.diagnostics()
    assert stats['flop_completed_batches'] == 1
    assert stats['flop_rejected_coverage'] == 1
    assert stats['flop_fallback_decisions'] == 1
    assert stats['flop_rollouts'] > 0


def test_allin_response_has_no_invented_opponent_or_continuation_coverage_requirement():
    s = position()
    s.apply_action(s.get_game().action_menu.index('all_in'))
    tree, _ = tree_for(s)
    assert not tree.response_nodes
    assert not any(node['kind'] == 'boundary' for node in tree.nodes)
    class Supported:
        def counts(self, node):
            assert node == 0
            return dict(regret_updates=np.full(128, 16), average_updates=np.full(128, 16))
    masses, updates = coverage(Supported(), tree, 16)
    assert all(value == pytest.approx(1.) for value in masses.values())
