from collections import deque
from dataclasses import replace
import random
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.balanced_flop_admission import branch_certificate, stability_rows
from hunl_escher.balanced_flop_buckets import potential_features, potential_hand_buckets
from hunl_escher.balanced_flop_search import BalancedFlopSearchConfig, BalancedFlopSearchPolicy, stratified_private_deals
from hunl_escher.flop_rollouts import FlopTree
from hunl_escher.flop_solver import FlopSolver
from hunl_escher.modicum import HANDS, HAND_ARRAY
from hunl_escher.parallel_search import ParallelSearchPolicy
from hunl_escher.search_cfr import SearchBudgetExpired


def test_native_ess_uses_importance_and_clusters_hidden_choice_correlation():
    with FlopSolver([dict(kind='boundary', boundary=0)], {}, buckets=1, threads=2) as solver:
        requests = solver.prepare(np.zeros((2, 2), dtype=np.int32), [1., 3.])
        assert solver.commit(np.zeros(len(requests)))
        for player in (0, 1):
            support = solver.continuation_support(0, player)
            # Player1's four average visits per deal are correlated; effective
            # support is (1+3)^2/(1+9), NOT8 nominal hidden-choice visits.
            np.testing.assert_allclose(support['regret_ess'], [1.6])
            np.testing.assert_allclose(support['average_ess'], [1.6])
        before = solver.continuation_support(0, 1)
        requests = solver.prepare(np.zeros((1, 2), dtype=np.int32), [100.])
        assert not solver.commit(np.zeros(len(requests)), deadline=time.monotonic()-1)
        for key, value in before.items():
            np.testing.assert_array_equal(solver.continuation_support(0, 1)[key], value)


def test_abstraction_uses_private_potential_and_is_independent_of_actual_holding():
    board = (8, 24, 37)
    valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
    prior = {int(i): {1: .8, 4: .2} for i in np.flatnonzero(valid)}
    view = SimpleNamespace(board_cards=board, hole_cards=(48, 49))
    labels = potential_hand_buckets(view, prior)
    assert (labels[~valid] == -1).all()
    assert (labels[valid] >= 0).all() and labels.max() < 128
    assert len(np.unique(labels[valid])) > 80
    other = SimpleNamespace(board_cards=board, hole_cards=(0, 1))
    np.testing.assert_array_equal(labels, potential_hand_buckets(other, prior))
    indices, features = potential_features(board, prior)
    assert features.shape[0] == 1176 and np.isfinite(features).all()
    # Distinct private draw qualities survive the feature map, not only a
    # single Boolean flush-draw feature.
    assert len(np.unique(features[:, 9])) > 3
    with pytest.raises(SearchBudgetExpired):
        potential_hand_buckets(view, prior, deadline=time.monotonic()-1)


class FakeSolver:
    def __init__(self, weak=None):
        self.weak = weak

    def strategy(self, node):
        return np.full((16, 2), .5)

    def counts(self, node):
        values = np.full(16, 0 if node == self.weak else 64)
        return dict(regret_updates=values, average_updates=values)

    def support(self, node):
        values = np.full(16, 0. if node == self.weak else 64.)
        return dict(regret_ess=values, average_ess=values)


def admission_fixture():
    labels = np.arange(len(HANDS)) % 16
    nodes = [dict(kind='decision', player=0, actions=[1, 4], children=[1, 2]),
             dict(kind='decision', player=1, actions=[0, 1], children=[3, 4]),
             dict(kind='decision', player=1, actions=[0, 1], children=[5, 6]),
             *[dict(kind='terminal', value=0.) for _ in range(4)]]
    prior = {n: np.full((16, 2), .5) for n in (0, 1, 2)}
    tree = FlopTree(nodes, prior, {}, [1, 2], labels, (None, None))
    history = [{('node', n): prior[n].copy() for n in prior} for _ in range(4)]
    return tree, history


def test_weak_consequential_sibling_is_not_rescued_by_strong_branch():
    tree, history = admission_fixture()
    cfg = BalancedFlopSearchConfig()
    weak = branch_certificate(FakeSolver(weak=2), tree, np.ones((2, len(HANDS))), cfg, history)
    assert weak['stability_passed']
    assert not weak['support_passed'] and weak['coverage_min'] == 0
    assert next(x for x in weak['branches'] if x['key'] == ['node', 2])['reach_probability'] == .5
    strong = branch_certificate(FakeSolver(), tree, np.ones((2, len(HANDS))), cfg, history)
    assert strong['support_passed'] and strong['stability_passed']


def test_stability_requires_spaced_history_and_rejects_oscillation():
    key = ('node', 0)
    current = {key: np.array([[.5, .5]])}
    assert not stability_rows([current] * 3, current, key)[1]
    noisy = [{key: np.array([[p, 1-p]])} for p in (.1, .9, .1, .9)]
    value, ready = stability_rows(noisy, current, key)
    assert ready and value[0] == pytest.approx(.8)
    stable, ready = stability_rows([current] * 4, current, key)
    assert ready and stable[0] == 0


def test_stratified_private_draws_retain_random_proposal_and_conditional_draws():
    class Sampler:
        def __init__(self, actor): self.actor = actor
        def sample(self, rng): return (self.actor, rng.random(), rng.random()), .75
    samples = stratified_private_deals([Sampler(0), Sampler(1)], 24, random.Random(7), 1)
    for actor in (0, 1):
        values = [s for s, _ in samples if s[0] == actor]
        assert sorted(int(s[1] * 12) for s in values) == list(range(12))
        assert len({s[2] for s in values}) == 12
    assert all(weight == .75 for _, weight in samples)


def test_late_solver_inherited_and_configuration_fail_closed():
    assert BalancedFlopSearchPolicy._late is ParallelSearchPolicy._late
    for args in (dict(flop_rollouts=1), dict(parallel_rollout_workers=24),
                 dict(flop_branch_min_ess=float('nan')), dict(flop_stability_interval=0),
                 dict(flop_branch_min_reach=0.), dict(flop_branch_min_coverage=1.)):
        with pytest.raises(ValueError):
            BalancedFlopSearchConfig(**args)


def test_completed_search_uses_all_hand_rows_and_unqualified_hands_fallback(monkeypatch):
    from hunl_escher import balanced_flop_search as implementation
    from hunl_escher import balanced_flop_rollouts as rollouts
    from tests.test_flop_search import position, Prior
    from hunl_escher.modicum import HAND_INDEX
    state = position()
    view = state.decision_view()
    valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
    labels = np.where(valid, 0, -1)
    prior = {int(i): Prior().action_probabilities_from_view(replace(view, hole_cards=HANDS[i]))
             for i in np.flatnonzero(valid)}
    nodes = [dict(kind='decision', player=view.actor, actions=[1, 4], children=[1, 2]),
             dict(kind='terminal', value=1.), dict(kind='terminal', value=-1.)]
    tree = FlopTree(nodes, {0: np.tile([.8, .2], (16, 1))}, {}, [], labels,
                    (np.ones(len(HANDS))/len(HANDS),) * 2)
    monkeypatch.setattr(implementation, 'potential_hand_buckets', lambda *a, **k: labels)
    monkeypatch.setattr(implementation, 'build_tree', lambda *a, **k: tree)
    monkeypatch.setattr(rollouts, 'get_worker_pool', lambda *a, **k: None)
    class EmptyEvaluator:
        def __init__(self, *a, **k): pass
        def evaluate(self, samples, requests, **kwargs): return np.zeros(len(requests))
    monkeypatch.setattr(rollouts, 'BalancedContinuations', EmptyEvaluator)
    config = BalancedFlopSearchConfig(flop_max_batches=40, solver_threads=2, parallel_rollout_workers=1)
    policy = BalancedFlopSearchPolicy(state.get_game(), Prior(), config)
    reach = np.tile(valid.astype(float), (2, 1))
    rows, applied = policy._early(view, state, reach, prior, time.monotonic()+10)
    assert applied and policy.last_flop_certificate['support_passed']
    assert policy.last_flop_certificate['stability_passed']
    assert all(np.isclose(sum(row.values()), 1.) for row in rows.values())
    assert len(rows) == 1176
    policy.close()
