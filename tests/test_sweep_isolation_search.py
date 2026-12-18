"""One shared policy boundary for the sampled/swept resident comparison."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_INDEX
from hunl_escher.parallel_search import ParallelSearchConfig, ParallelSearchPolicy
from hunl_escher.sweep_isolation_search import SweepIsolationConfig, SweepIsolationPolicy


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def position(street):
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def fake_backend(monkeypatch, view, rounds):
    class Solver:
        instances = []

        def __init__(self, *args, **kwargs):
            self.kwargs, self.closed = kwargs, False
            self.actions = tuple(a for a, legal in enumerate(view.legal_mask) if legal)
            self.instances.append(self)

        def advance(self, count, deadline):
            self.deadline = deadline
            return dict(self.diagnostics(), stopped_reason='time_limit')

        def diagnostics(self):
            counts = {i: rounds if self.kwargs['batch_size'] == 48 else rounds // 48 + int(i < rounds % 48) for i in range(48)}
            return {'iterations': rounds, 'turn_distinct_boards': sum(v > 0 for v in counts.values()),
                    'turn_board_counts': counts,
                    'public_card_evaluations': self.kwargs['batch_size'] * rounds, 'native_live_bank': 'B',
                    'native_commit_copy_bytes': 0, 'native_bank_commits': rounds}

        def root_policy(self):
            rows = np.zeros((len(HANDS), len(self.actions)))
            rows[:, -1] = 1.
            return rows

        def river_certificate(self, deadline):
            return {'search_nash_conv_bb': 0., 'blueprint_nash_conv_bb': 1.}

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, 'hunl_escher.combined_range_search',
                        SimpleNamespace(CombinedRangeSearch=Solver))
    return Solver


@pytest.mark.parametrize('kwargs', [{'batch_size': 47}, {'turn_min_iterations': 63},
    {'solver_threads': 0}, {'solver_threads': 17}, {'early_search_enabled': True}])
def test_invalid_sweep_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        SweepIsolationConfig(**kwargs)


@pytest.mark.parametrize('batch,rounds,accepted', [(48, 63, False), (48, 64, True), (1, 64, False), (1, 192, True)])
def test_complete_rounds_and_coverage_control_admission_and_commit(monkeypatch, batch, rounds, accepted):
    state = position(2)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, rounds)
    policy = SweepIsolationPolicy(state.get_game(), Uniform(), SweepIsolationConfig(batch_size=batch))
    actual = policy.action_probabilities_from_view(view)
    expected_weight = rounds / (rounds + 64) if accepted else 0.
    prior = Uniform().action_probabilities_from_view(view)
    assert policy.last_turn_deployed_mixture == pytest.approx(expected_weight)
    assert policy.diagnostics()['river_sweep_turn_update_rounds'] == rounds
    assert policy.diagnostics()['parallel_public_card_evaluations'] == batch * rounds
    assert sum(policy.last_solve_diagnostics['turn_board_counts'].values()) == batch * rounds
    assert 'parallel_backend_native_live_bank' not in policy.diagnostics()
    assert policy.diagnostics()['parallel_backend_native_commit_copy_bytes'] == 0
    assert actual[max(actual)] == pytest.approx((1 - expected_weight) * prior[max(actual)] + expected_weight)
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, probability in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(probability)
    assert backend.instances[0].closed
    assert backend.instances[0].kwargs['batch_size'] == batch
    assert backend.instances[0].kwargs['threads'] == 8
    policy.close()


@pytest.mark.parametrize('street', [0, 1])
def test_early_streets_remain_exact_blueprint(monkeypatch, street):
    state = position(street)
    policy = SweepIsolationPolicy(state.get_game(), Uniform())
    monkeypatch.setattr(policy, '_make_range_search', lambda *a, **k: pytest.fail('early search'))
    view = state.decision_view()
    assert policy.action_probabilities_from_view(view) == Uniform().action_probabilities_from_view(view)
    assert policy.last_solve_diagnostics == {}
    policy.close()


def test_river_uses_identical_backend_configuration_and_policy(monkeypatch):
    state = position(3)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, 128)
    monkeypatch.setitem(sys.modules, 'hunl_escher.parallel_range_search',
                        SimpleNamespace(ParallelRangeSearch=backend))
    candidate = SweepIsolationPolicy(state.get_game(), Uniform())
    control = SweepIsolationPolicy(state.get_game(), Uniform(), SweepIsolationConfig(batch_size=1))
    left, right = candidate.action_probabilities_from_view(view), control.action_probabilities_from_view(view)
    assert left == right
    first, second = backend.instances
    for field in ('seed', 'max_raises', 'max_nodes', 'average_delay', 'future_initialization',
                  'threads', 'batch_size', 'max_memory_bytes'):
        assert first.kwargs[field] == second.kwargs[field]
    assert first.kwargs['batch_size'] == 1
    assert candidate.last_turn_deployed_mixture == 0
    candidate.close()
    control.close()


def test_candidate_admission_does_not_override_finalization_fallback(monkeypatch):
    state = position(2)
    view = state.decision_view()
    policy = SweepIsolationPolicy(state.get_game(), Uniform())
    fake_backend(monkeypatch, view, 64)
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    commit = policy.beliefs.commit_rows
    def delayed_commit(view, rows, actual):
        commit(view, rows, actual)
        if rows is not None:
            now[0] = 161.
    monkeypatch.setattr(policy.beliefs, 'commit_rows', delayed_commit)
    actual = policy.action_probabilities_from_view(view)
    assert policy.last_turn_mixture == .5
    assert policy.last_turn_deployed_mixture == 0
    assert policy.last_rows is None
    assert actual == Uniform().action_probabilities_from_view(view)
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, value in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(value)
    policy.close()


def test_production_defaults_retain_the_common_decision_allowance_and_high_ceiling():
    config = SweepIsolationConfig()
    assert config.max_decision_seconds == 60.
    assert config.late_iterations == 1048576
    assert config.solver_threads == 8
    assert config.batch_size == 48
    assert config.turn_min_iterations == config.late_min_iterations == 64
    assert config.late_max_raises == 2
    assert config.late_prior_iterations == 64


def test_only_turn_card_integration_differs_between_default_agents():
    from dataclasses import asdict
    swept = asdict(SweepIsolationConfig(batch_size=48))
    sampled = asdict(SweepIsolationConfig(batch_size=1))
    assert {k for k in swept if swept[k] != sampled[k]} == {'batch_size'}
    assert swept['late_min_board_samples'] == 48
    assert swept['turn_min_updates_per_board'] == 4
    # The historical control retains its own admission; no silent redesign.
    from hunl_escher.throughput_search import ThroughputSearchConfig
    assert ThroughputSearchConfig().turn_min_iterations == 512
