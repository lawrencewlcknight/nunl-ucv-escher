"""Adaptive admission, full-policy commitments and matched turn budgets."""
from collections import defaultdict
from types import SimpleNamespace
import time

import numpy as np
import pytest

from hunl_escher.adaptive_river_search import (
    AdaptiveRiverSearchConfig, AdaptiveRiverSearchPolicy, root_distance, root_snapshot)
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_INDEX
from hunl_escher.parallel_search import ParallelSearchConfig, ParallelSearchPolicy
from hunl_escher.search_cfr import SearchBudgetExpired


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def position(street=3):
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def policy_stub(**kwargs):
    policy = object.__new__(AdaptiveRiverSearchPolicy)
    policy.config = AdaptiveRiverSearchConfig(**kwargs)
    policy._stats = defaultdict(int)
    policy._checkpoints = defaultdict(dict)
    policy._turn_progress = defaultdict(dict)
    policy._published_certificate = None
    policy._raw_certificate = None
    policy._raw_certificate_iterations = -1
    policy._early_stop = False
    policy._decision_started = None
    return policy


class Solver:
    def __init__(self, *, actions=(1, 4), changing=False, raw=None):
        self.actions = tuple(actions)
        self.iterations = 0
        self.last_stop = 'not_started'
        self.calls = []
        self.raw_calls = []
        self.closed = False
        self.changing = changing
        self.raw = raw

    def advance(self, count, deadline):
        self.calls.append((self.iterations, count, deadline))
        self.iterations += count
        self.last_stop = 'iteration_budget'
        return self.diagnostics()

    def root_policy(self):
        rows = np.full((len(HANDS), len(self.actions)), 1 / len(self.actions))
        if self.changing and self.iterations >= 4096:
            rows[11] = (.9, .1)
        return rows

    def river_certificate(self, deadline):
        self.raw_calls.append((self.iterations, deadline))
        if callable(self.raw):
            return self.raw(self.iterations)
        return self.raw or {'search_nash_conv_bb': 0., 'blueprint_nash_conv_bb': 1.}

    def diagnostics(self):
        return {'iterations': self.iterations, 'stopped_reason': self.last_stop,
                'peak_accounted_memory_bytes': 1234,
                'turn_distinct_boards': 48,
                'turn_board_counts': {i: 10 for i in range(48)}}

    def close(self):
        self.closed = True


def install_certificate(monkeypatch, *, residual=lambda _: 0., callback=None,
                        construction_failure=None):
    class Certificate:
        instances = []
        attempts = 0

        def __init__(self, source, deadline=None, max_memory_bytes=None):
            type(self).attempts += 1
            if construction_failure is not None and construction_failure(type(self).attempts):
                raise SearchBudgetExpired()
            self.source, self.closed, self.rows = source, False, []
            self.memory_cap = max_memory_bytes
            self.instances.append(self)

        def evaluate(self, source, published_rows, deadline=None):
            assert source is self.source
            self.rows.append((source.iterations, published_rows))
            if callback is not None:
                callback(source, published_rows, deadline)
            value = residual(source.iterations)
            return None if value is None else {'deployed_nash_conv_bb': value}

        def close(self):
            self.closed = True
    monkeypatch.setattr('hunl_escher.adaptive_river_certificate.PublishedRiverCertificate', Certificate)
    return Certificate


def test_stops_after_two_stable_comparisons_on_same_live_solver(monkeypatch):
    certificate = install_certificate(monkeypatch)
    policy = policy_stub(late_iterations=65536)
    solver = Solver()
    blueprint = {10: {1: .5, 4: .5}, 11: {1: .5, 4: .5}}
    result = policy._advance_range_search(solver, SimpleNamespace(street=3), blueprint,
                                        time.monotonic() + 60.)
    assert [call[:2] for call in solver.calls] == [(0, 1024), (1024, 1024), (2048, 2048)]
    assert result['iterations'] == 4096 and result['stopped_reason'] == 'adaptive_stable'
    assert policy._early_stop and policy._stats['adaptive_early_stop_admitted'] == 1
    assert len(certificate.instances) == 1
    assert [iteration for iteration, _ in certificate.instances[0].rows] == [1024, 2048, 4096]
    assert policy._checkpoints['1024']['gates_passed'] == 0
    assert policy._checkpoints['2048']['gates_passed'] == 1
    assert policy._checkpoints['4096']['gates_passed'] == 1


def test_other_holding_instability_resets_streak_even_when_one_holding_is_unchanged(monkeypatch):
    install_certificate(monkeypatch)
    policy = policy_stub(late_iterations=16384)
    solver = Solver(changing=True)
    blueprint = {10: {1: .5, 4: .5}, 11: {1: .5, 4: .5}}
    result = policy._advance_range_search(solver, SimpleNamespace(street=3), blueprint,
                                        time.monotonic() + 60.)
    assert result['iterations'] == 16384
    assert policy._checkpoints['4096']['max_root_tv_sum'] > .3
    assert policy._checkpoints['4096']['gates_passed'] == 0
    assert policy._checkpoints['8192']['gates_passed'] == 1
    assert policy._checkpoints['16384']['gates_passed'] == 1


@pytest.mark.parametrize('mode', ['deployed_residual', 'raw_admission'])
def test_no_early_stop_unless_both_deployed_and_original_admission_tests_pass(monkeypatch, mode):
    install_certificate(monkeypatch, residual=lambda _: .02 if mode == 'deployed_residual' else 0.)
    raw = {'search_nash_conv_bb': 2., 'blueprint_nash_conv_bb': 1.} if mode == 'raw_admission' else None
    policy = policy_stub(late_iterations=8192)
    solver = Solver(raw=raw)
    result = policy._advance_range_search(solver, SimpleNamespace(street=3),
                    {10: {1: .5, 4: .5}}, time.monotonic() + 60.)
    assert result['iterations'] == 8192 and result['stopped_reason'] == 'iteration_budget'
    assert not policy._early_stop
    assert all(row['gates_passed'] == 0 for row in policy._checkpoints.values())


@pytest.mark.parametrize('stage', ['raw', 'published'])
def test_failed_certificate_resets_streak_and_learning_resumes(monkeypatch, stage):
    install_certificate(monkeypatch, residual=lambda i: None if stage == 'published' and i == 2048 else 0.)
    raw = lambda i: (None if stage == 'raw' and i == 2048 else
                     {'search_nash_conv_bb': 0., 'blueprint_nash_conv_bb': 1.})
    policy = policy_stub(late_iterations=16384)
    solver = Solver(raw=raw)
    result = policy._advance_range_search(solver, SimpleNamespace(street=3),
                    {10: {1: .5, 4: .5}}, time.monotonic() + 60.)
    assert result['iterations'] == 8192
    assert policy._checkpoints['2048']['timeouts'] == 1
    assert policy._checkpoints['4096']['gates_passed'] == 1
    assert policy._checkpoints['8192']['gates_passed'] == 1
    assert len(solver.calls) == 4


def test_constructor_timeout_is_retried_without_restarting_learning(monkeypatch):
    certificate = install_certificate(monkeypatch, construction_failure=lambda n: n == 1)
    policy = policy_stub(late_iterations=16384)
    solver = Solver()
    result = policy._advance_range_search(solver, SimpleNamespace(street=3),
                    {10: {1: .5, 4: .5}}, time.monotonic() + 60.)
    assert result['iterations'] == 4096
    assert certificate.attempts == 2 and len(certificate.instances) == 1
    assert policy._checkpoints['1024']['timeouts'] == 1
    assert [call[0] for call in solver.calls] == [0, 1024, 2048]


def test_certificate_receives_actual_all_action_mixture_including_omitted_prior(monkeypatch):
    certificate = install_certificate(monkeypatch)
    policy = policy_stub(late_iterations=4096)
    solver = Solver()
    solver.iterations = 1024
    blueprint = {10: {1: .2, 2: .3, 4: .5}, 11: {1: .1, 2: .7, 4: .2}}
    current, passed = policy._checkpoint(solver, blueprint, time.monotonic() + 60., None)
    assert not passed
    rows = certificate.instances[0].rows[0][1]
    weight = 1024 / (1024 + 64)
    assert set(rows) == {10, 11}
    for holding, prior in blueprint.items():
        assert set(rows[holding]) == {1, 2, 4}
        assert rows[holding][2] == pytest.approx((1-weight) * prior[2])
        assert rows[holding][1] == pytest.approx((1-weight) * prior[1] + weight * .5)
    assert current[:2] == ((10, 11), (1, 2, 4))


def test_raw_admission_cache_is_reused_only_at_exact_iteration(monkeypatch):
    install_certificate(monkeypatch)
    policy = policy_stub()
    solver = Solver()
    solver.iterations = 1024
    policy._checkpoint(solver, {10: {1: .5, 4: .5}}, time.monotonic() + 60., None)
    before = len(solver.raw_calls)
    policy._river_admission_certificate(solver, time.monotonic() + 60.)
    assert len(solver.raw_calls) == before
    assert policy._stats['adaptive_admission_certificate_reused'] == 1
    solver.advance(1, deadline=time.monotonic() + 60.)
    policy._river_admission_certificate(solver, time.monotonic() + 60.)
    assert len(solver.raw_calls) == before + 1
    assert solver.raw_calls[-1][0] == 1025


def test_disabled_river_adaptation_retains_single_full_budget_advance(monkeypatch):
    certificate = install_certificate(monkeypatch)
    policy = policy_stub(adaptive_enabled=False, late_iterations=65536)
    solver = Solver()
    deadline = time.monotonic() + 60.
    result = policy._advance_range_search(solver, SimpleNamespace(street=3),
                                         {10: {1: .5, 4: .5}}, deadline)
    assert solver.calls == [(0, 65536, deadline)]
    assert result['iterations'] == 65536
    assert not certificate.instances and not policy._early_stop


def test_turn_probes_and_full_final_deadline_are_identical_in_both_arms(monkeypatch):
    now = [100.]
    monkeypatch.setattr('hunl_escher.adaptive_river_search.time.monotonic', lambda: now[0])
    calls = []
    for enabled in (False, True):
        now[0] = 100.
        policy = policy_stub(adaptive_enabled=enabled, late_iterations=65536)
        policy._decision_started = 100.
        class TimedSolver(Solver):
            def advance(self, count, deadline):
                self.calls.append((self.iterations, count, deadline))
                self.iterations += min(count, 128)
                self.last_stop = 'deadline'
                now[0] = deadline
                return self.diagnostics()
        solver = TimedSolver()
        result = policy._advance_range_search(solver, SimpleNamespace(street=2),
                                {10: {1: .5, 4: .5}}, 159.)
        assert [call[2] for call in solver.calls] == [110., 120., 140., 159.]
        assert result['iterations'] == 512
        assert set(policy._turn_progress) == {'10', '20', '40', 'final'}
        assert policy._turn_progress['final']['count'] == 1
        calls.append(solver.calls)
    assert calls[0] == calls[1]


@pytest.mark.parametrize('street', [0, 1])
def test_early_streets_remain_unchanged_blueprint(monkeypatch, street):
    state = position(street)
    policy = AdaptiveRiverSearchPolicy(state.get_game(), Uniform())
    try:
        monkeypatch.setattr(policy, '_late', lambda *args: pytest.fail('No early-street search'))
        view = state.decision_view()
        assert policy.action_probabilities_from_view(view) == Uniform().action_probabilities_from_view(view)
        assert policy.diagnostics()['blueprint_street_decisions'] == 1
        assert policy.diagnostics()['adaptive_checkpoints'] == {}
    finally:
        policy.close()


@pytest.mark.parametrize('expire_finalization', [False, True])
def test_played_commitments_match_returned_mixture_or_actual_deadline_fallback(monkeypatch, expire_finalization):
    now = [100.]
    monkeypatch.setattr('hunl_escher.adaptive_river_search.time.monotonic', lambda: now[0])
    state = position()
    view = state.decision_view()
    def callback(source, rows, deadline):
        if expire_finalization and source.iterations == 8192:
            now[0] = 161.
    certificate = install_certificate(monkeypatch, callback=callback)
    policy = AdaptiveRiverSearchPolicy(state.get_game(), Uniform(),
                                      AdaptiveRiverSearchConfig(late_iterations=16384))
    actions = tuple(a for a, legal in enumerate(view.legal_mask) if legal and a not in (2, 5))
    solver = Solver(actions=actions)
    monkeypatch.setattr(policy, '_make_range_search', lambda *a, **kw: solver)
    try:
        actual = policy.action_probabilities_from_view(view)
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        assert solver.closed and certificate.instances[0].closed
        if expire_finalization:
            assert actual == Uniform().action_probabilities_from_view(view)
            assert policy.last_rows is None
            assert policy.diagnostics()['adaptive_early_stop_fallback'] == 1
        else:
            assert policy.last_rows[index] == actual
            assert policy.diagnostics()['adaptive_early_stop_deployed'] == 1
            assert policy.diagnostics()['adaptive_admission_certificate_reused'] == 1
            assert actual[2] > 0
        for action, probability in actual.items():
            assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
    finally:
        policy.close()


def test_all_hand_distance_uses_maximum_and_rejects_mismatched_support():
    first = root_snapshot({10: {1: .5, 4: .5}, 11: {1: .5, 4: .5}})
    second = root_snapshot({10: {1: .5, 4: .5}, 11: {1: .9, 4: .1}})
    assert root_distance(first, second) == pytest.approx((.4, .2))
    with pytest.raises(ValueError, match='support'):
        root_distance(first, root_snapshot({10: {1: .5, 4: .5}}))


@pytest.mark.parametrize('kwargs', [
    {'adaptive_enabled': 1}, {'river_first_check': 0}, {'river_check_growth': 1},
    {'river_stability_checks': True}, {'river_max_nash_conv_bb': float('nan')},
    {'river_max_root_tv': 1.1}, {'turn_probe_seconds': (20., 10.)}, {'batch_size': 2},
])
def test_invalid_adaptive_configuration_fails_closed(kwargs):
    with pytest.raises(ValueError):
        AdaptiveRiverSearchConfig(**kwargs)
