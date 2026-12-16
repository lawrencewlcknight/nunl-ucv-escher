"""Strategic identity, observation boundary and honest search-budget accounting."""
from dataclasses import asdict
from types import SimpleNamespace
import sys
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX
from hunl_escher.parallel_search import ParallelSearchConfig
from hunl_escher.throughput_search import (ThroughputSearchConfig, ThroughputSearchPolicy,
                                          COMMON_ITERATION_CEILING)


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


@pytest.mark.parametrize('kwargs', [dict(solver_threads=0), dict(batch_size=True),
    dict(max_memory_bytes=-1), dict(early_search_enabled=True), dict(batch_size=2), dict(solver_threads=17)])
def test_invalid_candidate_configuration_fails_closed(kwargs):
    with pytest.raises(ValueError):
        ThroughputSearchConfig(**kwargs)


def test_preflop_flop_retain_blueprint_and_do_not_build_solver(monkeypatch):
    state = position(1)
    policy = ThroughputSearchPolicy(state.get_game(), Uniform())
    monkeypatch.setattr(policy, '_late', lambda *a: pytest.fail('No early search'))
    view = state.decision_view()
    assert policy.action_probabilities_from_view(view) == Uniform().action_probabilities_from_view(view)
    assert policy.diagnostics()['blueprint_street_decisions'] == 1
    policy.close()


def fake_backend(monkeypatch, view, *, iterations=512, public_samples=8192):
    class Solver:
        instances = []

        def __init__(self, *args, **kwargs):
            self.kwargs, self.closed = kwargs, False
            self.actions = tuple(a for a, legal in enumerate(view.legal_mask) if legal)
            self.instances.append(self)

        def advance(self, count, deadline):
            self.advance_deadline = deadline
            return {'iterations': iterations, 'stopped_reason': 'time_limit',
                    'turn_distinct_boards': 48, 'turn_board_counts': {i: 100 for i in range(48)},
                    'public_card_evaluations': public_samples}

        def root_policy(self):
            rows = np.zeros((len(HANDS), len(self.actions)))
            rows[:, -1] = 1.
            return rows

        def river_certificate(self, deadline):
            return {'search_nash_conv_bb': 0., 'blueprint_nash_conv_bb': 1.}

        def diagnostics(self):
            return {'peak_memory_bytes': 12345}

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, 'hunl_escher.throughput_range_search',
                        SimpleNamespace(ThroughputRangeSearch=Solver))
    return Solver


def test_batch_samples_cannot_manufacture_maturity(monkeypatch):
    state, config = position(2), ThroughputSearchConfig()
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, iterations=32, public_samples=512)
    policy = ThroughputSearchPolicy(state.get_game(), Uniform(), config)
    actual = policy.action_probabilities_from_view(view)
    assert actual == Uniform().action_probabilities_from_view(view)
    assert policy.diagnostics()['late_rejected_iterations'] == 1
    assert policy.diagnostics()['late_completed_iterations'] == 32
    assert policy.diagnostics()['throughput_public_card_evaluations'] == 512
    assert backend.instances[0].closed


def test_matched_strategic_contract_and_immutable_actual_commit(monkeypatch):
    state = position(2)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, public_samples=512)
    policy = ThroughputSearchPolicy(state.get_game(), Uniform())
    outer_deadline = time.monotonic() + 5
    actual = policy.action_probabilities_from_view(view, decision_deadline=outer_deadline)
    solver = backend.instances[0]
    assert solver.kwargs['future_initialization'] == 'uniform'
    assert solver.kwargs['max_raises'] == 2
    assert solver.kwargs['threads'] == 16
    assert solver.kwargs['batch_size'] == 1
    assert solver.advance_deadline < outer_deadline
    assert solver.closed
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    assert policy.last_rows[index] == actual
    assert actual[solver.actions[-1]] == pytest.approx((1 - 512 / 576) / len(solver.actions) + 512 / 576)
    # The committed all-hand action probabilities are the returned strategy,
    # not an unweighted solver strategy.
    for action, value in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(value)
    assert policy.diagnostics()['late_all_hand_root_updates'] == 512 * 1128


@pytest.mark.parametrize('stage', ['solve', 'commit'])
def test_expired_candidate_commits_actual_blueprint_fallback(monkeypatch, stage):
    state = position()
    view = state.decision_view()
    policy = ThroughputSearchPolicy(state.get_game(), Uniform())
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    def solve(view, public, reach, blueprint, deadline):
        rows = {i: {a: float(a == max(row)) for a in row} for i, row in blueprint.items()}
        if stage == 'solve':
            now[0] = 161.
        return rows, True
    monkeypatch.setattr(policy, '_late', solve)
    original = policy.beliefs.commit_rows
    def commit(view, rows, actual):
        original(view, rows, actual)
        if stage == 'commit' and rows is not None:
            now[0] = 161.
    monkeypatch.setattr(policy.beliefs, 'commit_rows', commit)
    actual = policy.action_probabilities_from_view(view)
    assert actual == Uniform().action_probabilities_from_view(view)
    assert policy.last_rows is None
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, value in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(value)




def test_common_configuration_matches_control_except_backend():
    candidate = ThroughputSearchConfig()
    control = ParallelSearchConfig(seed=20261217, late_iterations=COMMON_ITERATION_CEILING)
    assert asdict(candidate) == asdict(control)
    assert candidate.late_iterations == 1048576
    assert candidate.max_decision_seconds == 60
    assert candidate.batch_size == 1


@pytest.mark.parametrize('street', [2, 3])
def test_backend_failure_closes_solver_and_preserves_blueprint(monkeypatch, street):
    state = position(street)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view)
    backend.advance = lambda *a, **k: {'iterations': 1000, 'stopped_reason': 'nonfinite_update'}
    policy = ThroughputSearchPolicy(state.get_game(), Uniform())
    actual = policy.action_probabilities_from_view(view)
    assert actual == Uniform().action_probabilities_from_view(view)
    assert backend.instances[0].closed
    assert policy.diagnostics()['late_rejected_nonfinite'] == 1


@pytest.mark.parametrize('failure', ['timeout', 'worse_certificate'])
def test_river_certificate_rejection_preserves_fallback(monkeypatch, failure):
    state = position(3)
    backend = fake_backend(monkeypatch, state.decision_view())
    backend.river_certificate = lambda *a, **k: (None if failure == 'timeout' else
        {'search_nash_conv_bb': 2., 'blueprint_nash_conv_bb': 1.})
    policy = ThroughputSearchPolicy(state.get_game(), Uniform())
    assert policy.action_probabilities_from_view(state.decision_view()) == Uniform().action_probabilities_from_view(state.decision_view())
    assert backend.instances[0].closed
    assert policy.diagnostics()['fallback_decisions'] == 1


def test_candidate_timing_is_recorded_once_under_candidate_backend(monkeypatch):
    state = position(2)
    fake_backend(monkeypatch, state.decision_view())
    policy = ThroughputSearchPolicy(state.get_game(), Uniform())
    policy.action_probabilities_from_view(state.decision_view())
    stats = policy.diagnostics()
    assert stats['throughput_finalization_seconds'] >= 0
    assert stats['throughput_solve_seconds'] >= 0
    assert not any(key.startswith('parallel_') for key in stats)


def test_real_native_river_search_passes_certificate_and_commits_played_rows():
    from hunl_escher.throughput_range_search import warmup_compiled
    warmup_compiled()
    state = position(3)
    config = ThroughputSearchConfig(max_decision_seconds=10., solver_threads=1,
        late_iterations=64, late_max_raises=1)
    policy = ThroughputSearchPolicy(state.get_game(), Uniform(), config)
    try:
        view = state.decision_view()
        actual = policy.action_probabilities_from_view(view)
        diagnostics = policy.diagnostics()
        assert diagnostics['searched_decisions'] == 1
        assert diagnostics['river_certificate_count'] == 1
        assert diagnostics['late_completed_iterations'] == 64
        assert diagnostics.get('fallback_decisions', 0) == 0
        assert diagnostics['decision_seconds'] < 10.
        assert sum(actual.values()) == pytest.approx(1.)
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        assert policy.last_rows[index] == actual
        for action, probability in actual.items():
            assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
    finally:
        policy.close()
